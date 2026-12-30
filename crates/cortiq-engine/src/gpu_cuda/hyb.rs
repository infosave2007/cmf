//! The Qwen3.5-family hybrid on CUDA (Qwen3.5 / 3.6 / 3.8 dense: GDN layers
//! between gated full-attention layers with Q/K norms and a partial rotary
//! turn), behind the same token and batch graph contracts the dense arm of
//! `gpu_cuda.rs` serves. The pipeline's MTP rounds, prompt lookup and server
//! run on it unchanged.
//!
//! Two paths:
//! - **small** (a decode step, a speculative verify window, an MTP warm-up:
//!   up to `NMAX` rows): weights read in their codec by `hy_mvn_N`, which
//!   reads a matrix once for all the rows of the window; every row goes
//!   through the arithmetic of a one-row step in the same order, so a verify
//!   window's rows agree to the bit with the decode steps they stand for, and
//!   a greedy answer is the same with drafts and without;
//! - **big** (prompt chunks): each weight expanded to an f16 plane per chunk,
//!   cuBLAS on the tensor cores, attention as two batched GEMMs a KV group.
//!
//! GDN state (the delta-rule matrix and the conv ring) lives on the card per
//! (sequence, layer). A verify window keeps the state it started from and a
//! tape of its rows' inputs; `gdn_spec_restore` puts the start back and
//! replays the accepted rows.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use cortiq_core::CmfModel;

use super::{Buf, Ctx, DevMat, Gemm, KvMirror, Res, State, compile, cs, cu, debug, decline, derr, func, prec};
use crate::gpu::{BatchGraphOutcome, GraphAct, GraphAttn, GraphFfn, GraphLayer, GraphW, SpecTail, TokenGraphOutcome};

const HYB_SRC: &str = include_str!("hyb.cu");

/// The DFlash 2 block on the card, on this arm's kernels.
pub(super) mod dflash;
pub(super) mod dfly;
pub mod drama3;
pub(super) mod dory;
pub(super) mod dory2;
mod dory_kv;
/// DeepSeek-V4.1 on this arm's kernels.
pub(super) mod dsv41;
pub(super) mod glm_loop;
/// Inkling-2-Mini on this arm's kernels.
mod hostpart;
mod hy4_rows;
pub(super) mod inkling;
/// Mistral 5 / NemoChonk (`mistral_large5`) on this arm's kernels.
pub(super) mod nemochonk;
/// Rows of the small path.
pub(super) const NMAX: usize = 16;
/// Rows of a prompt chunk read past a seal (`big` over sealed layers): the far
/// field's mirror keeps room for them after its near rows.
pub(super) const SEAL_ROWS: usize = 1024;
/// A prompt chunk's weight expands to f16 in bands of at most this many bytes
/// (`CMF_HYB_WD_MB`): the gate/up pair of a 27B layer is 356 MB whole.
fn wd_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let cap = *CAP.get_or_init(|| std::env::var("CMF_HYB_WD_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0) << 20);
    match cap {
        0 if crate::gpu::tight_card() => 24 << 20,
        0 => 64 << 20,
        n => n,
    }
}
/// That band for a prompt chunk of `rows` rows: on a card short of room only a long one, which had to find its room, takes
/// the wide band (RTX 3060, a prompt of 10 000: 30.4 s for 32.1).
fn wd_cap_of(rows: usize) -> usize {
    if rows >= 512 && std::env::var("CMF_HYB_WD_MB").is_err() { 64 << 20 } else { wd_cap() }
}
/// Rows of a chunk one attention GEMM pass takes at most (`CMF_HYB_ATT_ROWS`):
/// its score and weight buffers grow with rows x keys.
fn att_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("CMF_HYB_ATT_ROWS").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n >= 16).unwrap_or(128))
}
/// Stages of `CMF_CUDA_PROF=1` on the small path (each closed by a stream
/// sync, so the numbers are the card's).
const HSTAGES: [&str; 12] = [
    "norms", "gdn in", "gdn core", "gdn out", "attn in", "attn core", "attn out", "gate+up", "silu", "down",
    "head", "copies",
];
static HSTAGE_NS: [std::sync::atomic::AtomicU64; 12 * 17] = [const { std::sync::atomic::AtomicU64::new(0) }; 12 * 17];
static HCALLS_N: [std::sync::atomic::AtomicU64; 17] = [const { std::sync::atomic::AtomicU64::new(0) }; 17];
static HCALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
thread_local! {
    /// The row count of the small-path call being timed (`hst`).
    static HROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(1) };
}
/// Small-path graphs recorded and replayed (`CMF_CUDA_DEBUG=1` reports them).
static GRAPH_REC: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GRAPH_RUN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// A routed FFN's parts on the small path (`CMF_CUDA_PROF=1`): router and
/// select, the stream's fix-up (picks read back, missing experts built),
/// the gate/up launch, the down launch — ns summed, and the calls.
static MOE_NS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
/// `stream_fix`'s parts (`CMF_CUDA_PROF=1`): the picks' read-back, the
/// builds' loop, the jobs' write, the builds, and the tables a build wrote.
static FIX_NS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
/// The packed copies' host time (`CMF_CUDA_PROF=1`).
static PUT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn moe_t(c: &Ctx, s: usize, t0: &mut std::time::Instant) -> Res<()> {
    if super::prof_on() {
        c.sync()?;
        MOE_NS[s].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        *t0 = std::time::Instant::now();
    }
    Ok(())
}

/// Stages of the prompt path (`CMF_CUDA_PROF=1`), summed over its chunks.
const BSTAGES: [&str; 8] = ["norms", "expand", "gemm", "gdn glue", "gdn scan", "attention", "act", "copies"];
static BSTAGE_NS: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];
static BROWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn bst(c: &Ctx, s: usize, t0: &std::cell::Cell<std::time::Instant>) -> Res<()> {
    if super::prof_on() {
        c.sync()?;
        BSTAGE_NS[s].fetch_add(t0.get().elapsed().as_nanos() as u64, Ordering::Relaxed);
        t0.set(std::time::Instant::now());
    }
    Ok(())
}

fn hst(c: &Ctx, s: usize, t0: &mut std::time::Instant) -> Res<()> {
    if super::prof_on() {
        c.sync()?;
        let n = HROWS.with(|r| r.get()).min(16);
        HSTAGE_NS[n * 12 + s].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        *t0 = std::time::Instant::now();
    }
    Ok(())
}

/// The small path's stage times, per call (`CMF_CUDA_PROF=1`).
pub(super) fn report() {
    if debug() {
        eprintln!(
            "cuda hybrid graphs: {} recorded, {} replays",
            GRAPH_REC.load(Ordering::Relaxed),
            GRAPH_RUN.load(Ordering::Relaxed)
        );
    }
    let calls = HCALLS.load(Ordering::Relaxed);
    if calls == 0 || !super::prof_on() {
        return;
    }
    eprintln!("cuda hybrid small path: {calls} calls");
    for n in 1..=16 {
        let k = HCALLS_N[n].load(Ordering::Relaxed);
        if k == 0 {
            continue;
        }
        let row: Vec<String> = HSTAGES
            .iter()
            .enumerate()
            .map(|(i, name)| format!("{name} {:.3}", HSTAGE_NS[n * 12 + i].load(Ordering::Relaxed) as f64 / 1e6 / k as f64))
            .collect();
        let tot: f64 = (0..12).map(|i| HSTAGE_NS[n * 12 + i].load(Ordering::Relaxed) as f64 / 1e6 / k as f64).sum();
        eprintln!("  {n:>2} rows, {k} calls, {tot:.2} ms a call: {}", row.join(" | "));
    }
    let mc = MOE_NS[4].load(Ordering::Relaxed);
    if mc > 0 {
        let ms = |i: usize| MOE_NS[i].load(Ordering::Relaxed) as f64 / 1e6 / mc as f64;
        eprintln!("cuda hybrid routed FFN, {mc} calls, ms a call: router+select {:.3} | stream fix {:.3} | gate/up {:.3} | down {:.3}", ms(0), ms(1), ms(2), ms(3));
        let f = |i: usize| FIX_NS[i].load(Ordering::Relaxed) as f64;
        eprintln!(
            "  stream fix, ms a call: read-back {:.3} | builds {:.3} (host {:.3}, of it copies queued {:.3}) | jobs {:.3}; {:.1} builds a call, {:.1} table writes a build",
            f(0) / 1e6 / mc as f64,
            f(1) / 1e6 / mc as f64,
            f(5) / 1e6 / mc as f64,
            PUT_NS.load(Ordering::Relaxed) as f64 / 1e6 / mc as f64,
            f(2) / 1e6 / mc as f64,
            f(3) / mc as f64,
            f(4) / f(3).max(1.0)
        );
    }
    let rows = BROWS.load(Ordering::Relaxed);
    if rows > 0 {
        eprintln!("cuda hybrid prompt path: {rows} rows");
        for (name, ns) in BSTAGES.iter().zip(&BSTAGE_NS) {
            eprintln!("  {name:>10}: {:8.3} ms per 1000 rows", ns.load(Ordering::Relaxed) as f64 / 1e6 / rows as f64 * 1000.0);
        }
    }
}

/// MiniMax M3's SwiGLU-OAI clamp (`inference::swiglu_oai`, α 1.702, β 1).
const OAI_M3_LIMIT: f32 = 7.0;

/// An empty job (no weights, no rows).
fn job_zero() -> HyJob {
    HyJob { w: 0, aux0: 0, aux1: 0, y: 0, res: 0, rows: 0, kind: 0, blk0: 0, ystride: 0, xoff: 0, nr: 0, lim: 0.0, pad: 0, ocf: 0 }
}

/// `struct HyJob` of `hyb.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
struct HyJob {
    w: u64,
    aux0: u64,
    aux1: u64,
    y: u64,
    res: u64,
    rows: i32,
    kind: i32,
    blk0: i32,
    ystride: i32,
    /// Elements into the input planes this job's rows start at (a MoE slot's own input).
    xoff: i32,
    /// > 0: this job's input rows, fewer than the launch's (a grouped expert's).
    nr: i32,
    /// A gate/up pair's clamp (Ripple's SwiGLU limit): the gate cut from
    /// above and the up branch on both sides before the product; 0 = none.
    lim: f32,
    pad: i32,
    /// 0, or the next launch's column field: a gate/up pair's products go out
    /// under it (`put_under`).
    ocf: u64,
}

pub(super) struct HFuncs {
    /// A decode row's weights are prefetched ahead of the dependent-launch wait ([`pf_on`], [`Reads`]).
    pf: bool,
    /// `hy_mmp_{NT}_{TB}_{KS}` by [NT 1, 2, 4 (windows of 4, 8, 16 rows)][TB - 1][KS == 16].
    mmp: [[[cs::CUfunction; 2]; 2]; 3],
    /// One codec's windows, `hy_mmpk_{NT}_{TB}_{KS}_{KD}` by [NT as in
    /// `mmp`][TB - 1][KS == 16][`KDS` index of KD].
    mmpk: [[[[cs::CUfunction; 6]; 2]; 2]; 3],
    /// `hy_mmpkp_1_1_{8,16}_{6,5}`: a decode row's fixed-job launch with its
    /// weights prefetched before the dependent-launch wait (q4tp, int8)
    mmpkp: [[cs::CUfunction; 2]; 2],
    /// A narrow q4tp matrix (fewer tiles than multiprocessors) 32 warps a tile,
    /// one tile a block, at every window size (the sum's order is KS's):
    /// `hy_mmpkp_1_1_32_6` (a decode row, weights before the wait), then
    /// `hy_mmpk_{1,2,4}_1_32_6`
    mmpk32: [cs::CUfunction; 4],
    /// `hy_mmpkg_1_1_16_{6,5}`: a decode row's launch as a resident grid
    /// (its blocks take the launch's places in turn), and the blocks the
    /// device holds of each
    mmpkg: [cs::CUfunction; 2],
    mmpkg_res: [u32; 2],
    /// Compact active-count virtual-block kernels: `[nt][tb-1][ks_idx][kd_idx]` (kd 6 -> 0, kd 1 -> 1).
    mmpkc: [[[[cs::CUfunction; 2]; 2]; 2]; 3],
    /// The grouped experts' launches: `hy_mmp_8_2_8` (32 rows a job), `hy_mmp_16_1_8` (64).
    mmp_g: [cs::CUfunction; 2],
    /// Volta FP16 Tensor Core grouped MoE + multi-GPU job filter kernels.
    moe_gather_h1: cs::CUfunction,
    moe_gather_h1_jobs: cs::CUfunction,
    f32_to_h1_jobs: cs::CUfunction,
    moe_filter_jobs: cs::CUfunction,
    moe_filter_jobs_n: cs::CUfunction,
    moe_filter_jobs_c: cs::CUfunction,
    copy_p2p_u16: cs::CUfunction,
    q24_wmma_g: cs::CUfunction,

    split: cs::CUfunction,
    join: cs::CUfunction,
    expand_p: cs::CUfunction,
    rmsnorm: cs::CUfunction,
    to_half: cs::CUfunction,
    ring: cs::CUfunction,
    scan: cs::CUfunction,
    front: cs::CUfunction,
    out32: cs::CUfunction,
    rmsnorm2: cs::CUfunction,
    conv32: cs::CUfunction,
    prep32: cs::CUfunction,
    gb32: cs::CUfunction,
    rs_scan: cs::CUfunction,
    rs_ring: cs::CUfunction,
    scan4: cs::CUfunction,
    rs_scan4: cs::CUfunction,
    gather: cs::CUfunction,
    argmax: cs::CUfunction,
    silu_pair: cs::CUfunction,
    field_planes: cs::CUfunction,
    field_h1: cs::CUfunction,
    field_h2: cs::CUfunction,
    field_h2_n: cs::CUfunction,
    f32_h2: cs::CUfunction,
    f32_h2_n: cs::CUfunction,
    /// `hy_i8_wmma1_{1,2}_1_{8,16}` (8-row single-plane FP16) for Volta/Turing.
    i8_wmma1: [[cs::CUfunction; 2]; 2],
    /// `hy_i8_wmma_{1,2,4}_1_{8,16}` (22-bit hi+lo FP16 pair) for Volta/Turing.
    i8_wmma: [[cs::CUfunction; 2]; 3],
    /// `hy_i8_wmma_n1_1_{8,16}` (specialized single-row UG=4 FP16 pair) for Volta/Turing.
    i8_wmma_n1: [cs::CUfunction; 2],
    /// Fixed scratch buffers `(o0, o1, sc, elem_cap)` for `hy_field_h2` + `hy_i8_wmma_*` (Volta only).
    wmma_scr: Option<(Buf, Buf, Buf, usize)>,
    /// The integer tiles (`hy_mmi_*` in hyb.cu); None unless `ints_on`.
    ints: Option<IntTiles>,
    route_proj: cs::CUfunction,
    route_put: cs::CUfunction,
    route_score: cs::CUfunction,
    route_sel: cs::CUfunction,
    dash_route: cs::CUfunction,
    dash_close: cs::CUfunction,
    dash_attend: cs::CUfunction,
    /// Ripple's value residual into V's planes.
    vres: cs::CUfunction,
    /// The same as the prompt path's f16 rows.
    vres_half: cs::CUfunction,
    kda_gates: cs::CUfunction,
    kda_scan4: cs::CUfunction,
    mla_lat: cs::CUfunction,
    mla_kv: cs::CUfunction,
    mla_cut: cs::CUfunction,
    vpad: cs::CUfunction,
    repack: cs::CUfunction,
    repack8: cs::CUfunction,
    expand_i8: cs::CUfunction,
    repack1: cs::CUfunction,
    expand_q1: cs::CUfunction,
    repack1t: cs::CUfunction,
    expand_q1t: cs::CUfunction,
    repack2: cs::CUfunction,
    expand_q2: cs::CUfunction,
    repack4t: cs::CUfunction,
    expand_q4g: cs::CUfunction,
    mhc_enter: cs::CUfunction,
    mhc_leave: cs::CUfunction,
    mhc_route: cs::CUfunction,
    mhc_logits: cs::CUfunction,
    mhc_merge: cs::CUfunction,
    mhc_norm_merge: cs::CUfunction,
    mhc_route4: cs::CUfunction,
    mhc_route_ihc: cs::CUfunction,
    mhc_route_ihc_norm: cs::CUfunction,
    engram: cs::CUfunction,
    hy4_put: cs::CUfunction,
    hy4_put_ci: cs::CUfunction,
    hy4_pool: cs::CUfunction,
    hy4_pool_ci: cs::CUfunction,
    rope_rows: cs::CUfunction,
    hy4_attn: cs::CUfunction,
    hy4_out: cs::CUfunction,
    dsa_put: cs::CUfunction,
    dsa_pool: cs::CUfunction,
    dsa_score: cs::CUfunction,
    dsa_select: cs::CUfunction,
    dsa_qlat: cs::CUfunction,
    dsa_attn: cs::CUfunction,
    dsa_out: cs::CUfunction,
    prism_p: cs::CUfunction,
    prism_h: cs::CUfunction,
    qk: cs::CUfunction,
    scores: cs::CUfunction,
    values: cs::CUfunction,
    finish: cs::CUfunction,
    /// `hy_values` and `hy_finish` in one launch.
    values_fin: cs::CUfunction,
    /// `hy_rmsnorm2` writing the next launch's rows under its column fields.
    rmsnorm2f: cs::CUfunction,
    /// `hy_mmpkt_{16_6, 16_5, 32_6}`: a decode row's matvec into the stream with
    /// the next norm behind it (`norm_tail`).
    mmpkt: [cs::CUfunction; 3],
    attn_out: cs::CUfunction,
    softmax_h: cs::CUfunction,
    far_insert: cs::CUfunction,
    far_prep: cs::CUfunction,
    far_prep_b: cs::CUfunction,
    expand_pr: cs::CUfunction,
    far_rows: cs::CUfunction,
    softmax_hf: cs::CUfunction,
    attn_out_f: cs::CUfunction,
    far_insert_n: cs::CUfunction,
    far_gather: cs::CUfunction,
    look_q: cs::CUfunction,
    look_sum: cs::CUfunction,
    look_add: cs::CUfunction,
    moe_router: cs::CUfunction,
    moe_select: cs::CUfunction,
    moe_route1: cs::CUfunction,
    moe_route1_l: cs::CUfunction,
    moe_router4: cs::CUfunction,
    moe_combine: cs::CUfunction,
    moe_compact: cs::CUfunction,
    rows_gather: cs::CUfunction,
    moe_combine_c: cs::CUfunction,
    moe_topk: cs::CUfunction,
    moe_group: cs::CUfunction,
    /// `hy_moe_group` in parallel (E <= 256)
    moe_group2: cs::CUfunction,
    moe_gather: cs::CUfunction,
    moe_gcombine: cs::CUfunction,
    norm_add: cs::CUfunction,
    /// `hy_norm_add` with a row's columns over several blocks.
    norm_add2: cs::CUfunction,
    scale: cs::CUfunction,
    sconv: cs::CUfunction,
    head_gate: cs::CUfunction,
    sconv_h: cs::CUfunction,
    head_gate_h: cs::CUfunction,
    mla_lat_h: cs::CUfunction,
    /// `blr` (NVG): g x of every (matrix, path) slot of a job set.
    blr_z: cs::CUfunction,
    mla_cut_h: cs::CUfunction,
}
unsafe impl Send for HFuncs {}
unsafe impl Sync for HFuncs {}

/// How a model's tile launches read their weights, where that was measured for it; the arithmetic does not depend on it.
#[derive(Clone, Copy)]
struct Reads {
    /// `CMF_HYB_UG`: groups a warp reads ahead.
    groups: usize,
    /// `CMF_HYB_PF`.
    ahead: bool,
}

fn load_funcs(c: &Ctx, hpk: usize, hd: usize) -> Res<HFuncs> {
    load_funcs_as(c, hpk, hd, None)
}

fn load_funcs_as(c: &Ctx, hpk: usize, hd: usize, reads: Option<Reads>) -> Res<HFuncs> {
    if hd % 32 != 0 || hd > 512 || hpk == 0 || hpk > 16 {
        return Err(format!("attention geometry {hpk} heads per KV head x {hd} outside the kernels"));
    }
    // `CMF_HYB_UG=N`: a one-codec decode matvec's groups read ahead per warp
    // (2; 1 on sm_120 — RTX PRO 6000, Inkling decode 199.8 → 202.4 tok/s; the
    // arithmetic does not depend on it)
    let ug_def = reads.map_or(if super::cc_major() == 12 { 1 } else { 2 }, |r| r.groups);
    let ug = std::env::var("CMF_HYB_UG").ok().and_then(|v| v.parse::<usize>().ok()).filter(|u| (1..=8).contains(u)).unwrap_or(ug_def);
    // `CMF_HYB_PF2=1` (a measurement): a one-codec decode matvec prefetches its
    // warps' weights into L2 at the start (G4: 174.2 against 182.4 tok/s off)
    let pf2 = (std::env::var("CMF_HYB_PF2").as_deref() == Ok("1")) as i32;
    // `CMF_HYB_PIPE=1` (a measurement): a decode row's q4tp matvec software-
    // pipelined (the next group's loads in flight; G4: 196.2 against 199.8 off)
    let pipe = (std::env::var("CMF_HYB_PIPE").as_deref() == Ok("1")) as i32;
    // `CMF_HYB_VDOT=0`: Volta and Turing (no bf16 tensor-core shape) run a
    // call of up to four rows by the lanes' own k too, through the emulated mma
    // (on by default below sm_80; a decode row's matvec read 2 of its 8 columns)
    let vdot = (super::cc_major() < 8 && std::env::var("CMF_HYB_VDOT").as_deref() != Ok("0")) as i32;
    // `CMF_HYB_VRAW=0`: there, a q4tp code's value through the bf16 pair (an
    // emulated fma below sm_80) instead of from the word's bits. Both paths
    // scale with exp2f and subtract the zero point before accumulation.
    let vraw = (vdot == 1 && std::env::var("CMF_HYB_VRAW").as_deref() != Ok("0")) as i32;
    // tests: `CMF_HYB_SRC_FILE` compiles a kernel file from disk (a kernel's
    // variants measured without a rebuild)
    #[cfg(test)]
    let src_file = std::env::var("CMF_HYB_SRC_FILE").ok().and_then(|p| std::fs::read_to_string(p).ok());
    #[cfg(not(test))]
    let src_file: Option<String> = None;
    let module = compile(
        src_file.as_deref().unwrap_or(HYB_SRC),
        [format!("-DHPK={hpk}"), format!("-DHD={hd}"), format!("-DMMP_UG={ug}"), format!("-DMMP_PF2={pf2}"), format!("-DMMP_PIPE={pipe}"), format!("-DMMP_VDOT={vdot}"), format!("-DMMP_VRAW={vraw}")]
            .into_iter()
            .chain(cc5().then(|| "-DCC5".to_string()))
            .chain(ints_on().then(|| "-DHY_INT".to_string()))
            .chain((ints_on() && super::cc_major() >= 12).then(|| "-DMMI_KS=4".to_string()))
            .collect(),
        c.arch,
    )?;
    let mut mmp = [[[std::ptr::null_mut(); 2]; 2]; 3];
    for (ni, nt) in [1usize, 2, 4].into_iter().enumerate() {
        for tb in 1..=2usize {
            for (ki, ks) in [8usize, 16].into_iter().enumerate() {
                mmp[ni][tb - 1][ki] = func(module, &format!("hy_mmp_{nt}_{tb}_{ks}"))?;
            }
        }
    }
    let mut mmpk = [[[[std::ptr::null_mut(); 6]; 2]; 2]; 3];
    for (ni, nt) in [1usize, 2, 4].into_iter().enumerate() {
        for tb in 1..=2usize {
            for (ki, ks) in [8usize, 16].into_iter().enumerate() {
                for (di, kd) in KDS.into_iter().enumerate() {
                    mmpk[ni][tb - 1][ki][di] = func(module, &format!("hy_mmpk_{nt}_{tb}_{ks}_{kd}"))?;
                }
            }
        }
    }
    let mut mmpkp = [[std::ptr::null_mut(); 2]; 2];
    for (ki, ks) in [8usize, 16].into_iter().enumerate() {
        for (di, kd) in [6i32, 5].into_iter().enumerate() {
            mmpkp[ki][di] = func(module, &format!("hy_mmpkp_1_1_{ks}_{kd}"))?;
        }
    }
    let mmpkg = [func(module, "hy_mmpkg_1_1_16_6")?, func(module, "hy_mmpkg_1_1_16_5")?];
    let mmpkg_res = [super::resident_blocks(mmpkg[0], 512), super::resident_blocks(mmpkg[1], 512)];
    let mut mmpkc = [[[[std::ptr::null_mut(); 2]; 2]; 2]; 3];
    for (ni, nt) in [1usize, 2, 4].into_iter().enumerate() {
        for tb in 1..=2usize {
            for (ki, ks) in [8usize, 16].into_iter().enumerate() {
                for (di, kd) in [6i32, 1].into_iter().enumerate() {
                    mmpkc[ni][tb - 1][ki][di] = func(module, &format!("hy_mmpkc_{nt}_{tb}_{ks}_{kd}"))?;
                }
            }
        }
    }
    let mmpk32 = [func(module, "hy_mmpkp_1_1_32_6")?, func(module, "hy_mmpk_1_1_32_6")?, func(module, "hy_mmpk_2_1_32_6")?, func(module, "hy_mmpk_4_1_32_6")?];
    Ok(HFuncs {
        pf: reads.filter(|_| std::env::var_os("CMF_HYB_PF").is_none()).map_or_else(tiles_ahead, |r| r.ahead),
        mmp,
        mmpk,
        mmpkp,
        mmpk32,
        mmpkg,
        mmpkg_res,
        mmpkc,
        mmp_g: [func(module, "hy_mmp_8_2_8")?, func(module, "hy_mmp_16_1_8")?],
        moe_gather_h1: func(module, "hy_moe_gather_h1")?,
        moe_gather_h1_jobs: func(module, "hy_moe_gather_h1_jobs")?,
        f32_to_h1_jobs: func(module, "hy_f32_to_h1_jobs")?,
        moe_filter_jobs: func(module, "hy_moe_filter_jobs")?,
        moe_filter_jobs_n: func(module, "hy_moe_filter_jobs_n")?,
        moe_filter_jobs_c: func(module, "hy_moe_filter_jobs_c")?,
        copy_p2p_u16: func(module, "hy_copy_p2p_u16")?,
        q24_wmma_g: func(module, "hy_q24_wmma_g_4_8")?,

        moe_topk: func(module, "hy_moe_topk")?,
        moe_group: func(module, "hy_moe_group")?,
        moe_group2: func(module, "hy_moe_group2")?,
        moe_gather: func(module, "hy_moe_gather")?,
        moe_gcombine: func(module, "hy_moe_gcombine")?,
        split: func(module, "hy_split")?,
        join: func(module, "hy_join")?,
        expand_p: func(module, "hy_expand_p")?,
        rmsnorm: func(module, "hy_rmsnorm")?,
        to_half: func(module, "hy_to_half")?,
        ring: func(module, "hy_gdn_ring")?,
        scan: func(module, "hy_gdn_scan")?,
        front: func(module, "hy_gdn_front")?,
        out32: func(module, "hy_gdn_out32")?,
        rmsnorm2: func(module, "hy_rmsnorm2")?,
        conv32: func(module, "hy_gdn_conv32")?,
        prep32: func(module, "hy_gdn_prep32")?,
        gb32: func(module, "hy_gdn_gb32")?,
        rs_scan: func(module, "hy_gdn_restore_scan")?,
        rs_ring: func(module, "hy_gdn_restore_ring")?,
        scan4: func(module, "hy_gdn_scan4")?,
        rs_scan4: func(module, "hy_gdn_restore_scan4")?,
        gather: func(module, "hy_embed_gather")?,
        argmax: func(module, "hy_argmax")?,
        silu_pair: func(module, "hy_silu_pair_half")?,
        field_planes: func(module, "hy_field_planes")?,
        field_h1: func(module, "hy_field_h1")?,
        field_h2: func(module, "hy_field_h2")?,
        field_h2_n: func(module, "hy_field_h2_n")?,
        f32_h2: func(module, "hy_f32_h2")?,
        f32_h2_n: func(module, "hy_f32_h2_n")?,
        i8_wmma1: [
            [func(module, "hy_i8_wmma1_1_1_8")?, func(module, "hy_i8_wmma1_1_1_16")?],
            [func(module, "hy_i8_wmma1_2_1_8")?, func(module, "hy_i8_wmma1_2_1_16")?],
        ],
        i8_wmma: [
            [func(module, "hy_i8_wmma_1_1_8")?, func(module, "hy_i8_wmma_1_1_16")?],
            [func(module, "hy_i8_wmma_2_1_8")?, func(module, "hy_i8_wmma_2_1_16")?],
            [func(module, "hy_i8_wmma_4_1_8")?, func(module, "hy_i8_wmma_4_1_16")?],
        ],
        i8_wmma_n1: [func(module, "hy_i8_wmma_n1_1_8")?, func(module, "hy_i8_wmma_n1_1_16")?],
        wmma_scr: if super::cc_major() == 7 {
            const CAP: usize = 16 * 65536;
            Some((Buf::new(CAP * 2)?, Buf::new(CAP * 2)?, Buf::new((CAP / 32) * 4)?, CAP))
        } else {
            None
        },
        ints: if ints_on() { Some(IntTiles::load(module, hd)?) } else { None },
        route_proj: func(module, "hy_route_proj")?,
        route_put: func(module, "hy_route_put")?,
        route_score: func(module, "hy_route_score")?,
        route_sel: func(module, "hy_route_sel")?,
        dash_route: func(module, "hy_dash_route")?,
        dash_close: func(module, "hy_dash_close")?,
        dash_attend: func(module, "hy_dash_attend")?,
        vres: func(module, "hy_vres")?,
        vres_half: func(module, "hy_vres_half")?,
        kda_gates: func(module, "hy_kda_gates")?,
        kda_scan4: func(module, "hy_kda_scan4")?,
        mla_lat: func(module, "hy_mla_lat")?,
        mla_kv: func(module, "hy_mla_kv")?,
        mla_cut: func(module, "hy_mla_cut")?,
        vpad: func(module, "hy_vpad")?,
        repack: func(module, "hy_repack")?,
        repack8: func(module, "hy_repack8")?,
        expand_i8: func(module, "hy_expand_i8r")?,
        repack1: func(module, "hy_repack1")?,
        expand_q1: func(module, "hy_expand_q1r")?,
        repack1t: func(module, "hy_repack1t")?,
        expand_q1t: func(module, "hy_expand_q1tr")?,
        repack2: func(module, "hy_repack2")?,
        repack4t: func(module, "hy_repack4t")?,
        mhc_enter: func(module, "hy_mhc_enter")?,
        mhc_leave: func(module, "hy_mhc_leave")?,
        mhc_route: func(module, "hy_mhc_route")?,
        mhc_logits: func(module, "hy_mhc_logits")?,
        mhc_merge: func(module, "hy_mhc_merge")?,
        mhc_norm_merge: func(module, "hy_mhc_norm_merge")?,
        mhc_route4: func(module, "hy_mhc_route_v4")?,
        mhc_route_ihc: func(module, "hy_mhc_route_ihc")?,
        mhc_route_ihc_norm: func(module, "hy_mhc_route_ihc_norm")?,
        engram: func(module, "hy_engram")?,
        hy4_put: func(module, "hy_hy4_put")?,
        hy4_put_ci: func(module, "hy_hy4_put_ci")?,
        hy4_pool: func(module, "hy_hy4_pool")?,
        hy4_pool_ci: func(module, "hy_hy4_pool_ci")?,
        rope_rows: func(module, "hy_rope_rows")?,
        hy4_attn: func(module, "hy_hy4_attn")?,
        hy4_out: func(module, "hy_hy4_out")?,
        dsa_put: func(module, "hy_dsa_put")?,
        dsa_pool: func(module, "hy_dsa_pool")?,
        dsa_score: func(module, "hy_dsa_score")?,
        dsa_select: func(module, "hy_dsa_select")?,
        dsa_qlat: func(module, "hy_dsa_qlat")?,
        dsa_attn: func(module, "hy_dsa_attn")?,
        dsa_out: func(module, "hy_dsa_out")?,
        expand_q4g: func(module, "hy_expand_q4gr")?,
        expand_q2: func(module, "hy_expand_q2r")?,
        prism_p: func(module, "hy_prism_p")?,
        prism_h: func(module, "hy_prism_h")?,
        qk: func(module, "hy_qk")?,
        scores: func(module, "hy_scores")?,
        values: func(module, "hy_values")?,
        finish: func(module, "hy_finish")?,
        values_fin: func(module, "hy_values_fin")?,
        rmsnorm2f: func(module, "hy_rmsnorm2f")?,
        mmpkt: [func(module, "hy_mmpkt_16_6")?, func(module, "hy_mmpkt_16_5")?, func(module, "hy_mmpkt_32_6")?],
        attn_out: func(module, "hy_attn_out")?,
        softmax_h: func(module, "hy_softmax_h")?,
        far_insert: func(module, "hy_far_insert")?,
        far_prep: func(module, "hy_far_prep")?,
        far_prep_b: func(module, "hy_far_prep_b")?,
        expand_pr: func(module, "hy_expand_pr")?,
        far_rows: func(module, "hy_far_rows")?,
        softmax_hf: func(module, "hy_softmax_hf")?,
        attn_out_f: func(module, "hy_attn_out_f")?,
        far_insert_n: func(module, "hy_far_insert_n")?,
        far_gather: func(module, "hy_far_gather")?,
        look_q: func(module, "hy_look_q")?,
        look_sum: func(module, "hy_look_sum")?,
        look_add: func(module, "hy_look_add")?,
        moe_router: func(module, "hy_moe_router")?,
        moe_select: func(module, "hy_moe_select")?,
        moe_route1: func(module, "hy_moe_route1")?,
        moe_route1_l: func(module, "hy_moe_route1_l")?,
        moe_router4: func(module, "hy_moe_router4")?,
        moe_combine: func(module, "hy_moe_combine")?,
        moe_compact: func(module, "hy_moe_compact")?,
        rows_gather: func(module, "hy_rows_gather")?,
        moe_combine_c: func(module, "hy_moe_combine_c")?,
        norm_add: func(module, "hy_norm_add")?,
        norm_add2: func(module, "hy_norm_add2")?,
        scale: func(module, "hy_scale")?,
        sconv: func(module, "hy_sconv")?,
        head_gate: func(module, "hy_head_gate")?,
        sconv_h: func(module, "hy_sconv_h")?,
        head_gate_h: func(module, "hy_head_gate_h")?,
        mla_lat_h: func(module, "hy_mla_lat_h")?,
        mla_cut_h: func(module, "hy_mla_cut_h")?,
        blr_z: func(module, "hy_blr_z")?,
    })
}

/// (matrix, output, residual or 0, output row stride, rows to compute)
type JobSpec<'a> = (&'a DevMat, u64, u64, usize, usize);

/// The codecs with a launch of their own (`hy_mmpk_*`, KD in hyb.cu):
/// q4tp, int8 tiles, q1, ternary, q2tp (both forms), q4_tiled.
const KDS: [i32; 6] = [6, 5, 3, 2, 1, 10];

/// The tile matvec on the int8 tensor cores: a window's rows as block floating point bytes (`hy_field_i2`), then
/// `hy_mmi_{NT}_{KS}_{KD}`.
struct IntTiles {
    field: cs::CUfunction,
    /// By [NT 1, 2, 4][tiles a block 1, 2, 4][KD 6, 5, 1], with the threads of a block each was made for.
    mmi: [[[(cs::CUfunction, u32); 3]; 3]; 3],
    /// The rows as B fragments and their groups' sums, for windows of up to `cap` elements.
    o: Buf,
    sc: Buf,
    cap: usize,
    /// The decode attention over a window's rows at once (`hy_scores_mm`, `hy_values_mm`), heads up to 160 wide.
    attn: Option<[cs::CUfunction; 2]>,
}

impl IntTiles {
    fn load(module: cs::CUmodule, hd: usize) -> Res<Self> {
        const CAP: usize = NMAX * 65536;
        let mut mmi = [[[(std::ptr::null_mut(), 0u32); 3]; 3]; 3];
        for (ni, nt) in [1usize, 2, 4].into_iter().enumerate() {
            for (ti, tb) in [1usize, 2, 4].into_iter().enumerate() {
                for (di, kd) in [6usize, 5, 1].into_iter().enumerate() {
                    let f = func(module, &format!("hy_mmi_{nt}_{tb}_{kd}"))?;
                    let mut threads = 0i32;
                    let r = unsafe { cs::cuFuncGetAttribute(&mut threads, cs::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, f) };
                    curesult(r, "a kernel's threads")?;
                    mmi[ni][ti][di] = (f, threads as u32);
                }
            }
        }
        let attn = if hd <= 160 { Some([func(module, "hy_scores_mm")?, func(module, "hy_values_mm")?]) } else { None };
        Ok(IntTiles { field: func(module, "hy_field_i2")?, mmi, o: Buf::new(CAP * 2)?, sc: Buf::new(CAP / 32 * 8)?, cap: CAP, attn })
    }
}

/// `CMF_HYB_INT=<n>`: windows of `n` rows and more take the integer tiles (`IntTiles`); 0: none.
fn int_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("CMF_HYB_INT").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 0).unwrap_or(usize::MAX))
}

/// A verify of eight rows and more takes the integer tiles.
pub fn int_windows() -> bool {
    super::cc_major() >= 8 && int_rows() <= 8
}

/// The integer tiles are compiled (Ampere and later): some window takes them (`int_rows`).
fn ints_on() -> bool {
    super::cc_major() >= 8 && (cfg!(test) || int_rows() < usize::MAX)
}

/// Tiles a block of the integer launch for a window of `n` rows over tiles of kind `KDS[kd]` (`CMF_HYB_INT_TB`: 1, 2 or
/// 4): the fastest of the three on an RTX 3060, for either layout of the codes, and on an RTX PRO 4000 Blackwell (Muse
/// Glimmer's q2tp, a verify of 8 rows: 28.7, 29.2 and 33.7 ms; of 16: 41.1, 36.8, 41.4).
fn int_tb(n: usize, kd: Option<usize>) -> usize {
    static T: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let forced = *T.get_or_init(|| std::env::var("CMF_HYB_INT_TB").ok().and_then(|v| v.parse().ok()).filter(|t| [1, 2, 4].contains(t)));
    forced.unwrap_or(match (n, kd) {
        (0..=8, _) if super::cc_major() >= 12 => 1,
        _ if super::cc_major() >= 12 => 2,
        (0..=4, Some(4)) if cc5() => 1,
        (0..=8, _) => 2,
        (_, Some(0)) if cc5() => 2,
        _ => 4,
    })
}

/// The `KDS` index of a tile kind (q2tp's affine 9 rides 1, the two-field
/// int8 pair 15 rides 5).
fn kd_of(kind: i32) -> Option<usize> {
    let k = match kind {
        9 => 1,
        15 => 5,
        k => k,
    };
    KDS.iter().position(|&d| d == k)
}

/// One launch's q4tp matrices for the tensor-core kernel: job tables for one
/// and two tiles a block, and the split of the groups (`KS` warps) the
/// arithmetic of every output depends on.
struct MmaSet {
    bufs: [Buf; 2],
    blocks: [u32; 2],
    n: i32,
    /// 16: a matrix of under 16 384 rows (more warps a tile); 8 otherwise.
    ks16: bool,
    /// One tile a block when the launch's matrices are short (K/V).
    tb1: bool,
    /// One tile a block for a one-row call over 12 288 rows or more: the
    /// tail of a launch costs less than half the tiles' parallelism there
    /// (3090: gate/up 801 against 745 GB/s, GDN input 746 / 679, head
    /// 863 / 839; 5120-row matrices keep two). The arithmetic does not
    /// depend on it.
    tb1_n1: bool,
    /// The `KDS` index of the one codec of every job, if they share one.
    kd: Option<usize>,
    /// int8 jobs under a column field: the launch's rows go through the
    /// fields once a call (`hy_field_planes`) instead of once a tile.
    pre: Option<Prescale>,
    /// `blr` (NVG) matrices of the launch, as binary tile matrices after
    /// the tile launch (see `BlrDev`).
    blr: Option<Box<BlrChain>>,
    /// Narrow enough for its fields and the norm behind it to ride in other
    /// launches (`fold_max`).
    fold: bool,
    /// Columns of the input planes the jobs read (their offsets with them).
    xw: usize,
    /// The job table of four tiles a block (the integer tiles) and its blocks.
    four: Option<(Buf, u32)>,
}

/// A launch's rows under its jobs' column fields: each job's region of
/// `fields` (0: none, the rows as they are) x its columns, side by side in
/// rows `width` long, up to `NMAX` rows, two planes.
struct Prescale {
    p0: Buf,
    p1: Buf,
    width: usize,
    /// (field(s) or 0, fields, columns, region at)
    ents: Vec<(u64, usize, usize, usize)>,
    /// The regions as `struct HyFold` records, a two-field entry as two.
    tab: Buf,
    regions: usize,
}

/// `struct HyFold` of `hyb.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
struct HyFold {
    cf: u64,
    at: i32,
    pad: i32,
}

/// `struct HyTail` of `hyb.cu`: the norm a matvec's last block adds.
#[repr(C)]
#[derive(Clone, Copy)]
struct HyTail {
    h: u64,
    w: u64,
    fe: u64,
    q0: u64,
    q1: u64,
    cnt: u64,
    n: i32,
    nfe: i32,
    eps: f32,
    gemma: i32,
}

/// The widest matrix (its shorter side) and attention output of the small path
/// whose column fields, sums and norms ride in their neighbours' launches. A
/// narrow model gains on an A100 (SLM4ALL-v1 q8_2f, 576 wide: 481 -> 212
/// launches, 2.3 -> 2.0 ms a token), a wide one loses (MiniCPM5-2B q8_2f: 144
/// tok/s apart, 135 folded). `CMF_CUDA_FOLD=0`: none, `1`: any width. The
/// arithmetic is the same.
fn fold_max() -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| match std::env::var("CMF_CUDA_FOLD").as_deref() {
        Ok("0") => 0,
        Ok("1") => usize::MAX,
        _ => 1024,
    })
}

/// A `blr` (NVG) weight on the card as binary tile matrices of the q1
/// kernels (kind 3): per path a V' block (its latents, the rank rounded up
/// to 32, over d_in; group scales l_p[k], 0 on the padding rows) applied to
/// g_p x, then U' (the output rows over all the blocks' latents; group
/// scales h_p[i]). A gate/up pair keeps both matrices' blocks, gate first,
/// and one interleaved U' whose gate rows weigh only gate latents and up
/// rows only up latents (scale 0 elsewhere). `W` is never formed.
struct BlrDev {
    /// (V' block, the g of its path)
    v: Vec<(Arc<DevMat>, Vec<f32>)>,
    u: Arc<DevMat>,
}

/// The parts of every `blr` weight on the card, by the device pointer of
/// its handle (`DevMat` kind 11, a pair 12): the job sets look them up.
static BLR_DEV: std::sync::Mutex<Option<std::collections::HashMap<u64, Arc<BlrDev>>>> = std::sync::Mutex::new(None);

fn blr_dev_of(m: &DevMat) -> Res<Arc<BlrDev>> {
    BLR_DEV.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|t| t.get(&m.w.ptr).cloned()).ok_or_else(|| "a blr job over a weight with no parts on the card".into())
}

/// One `blr` payload read as q1 tile bytes (a group: f16 scale, 4 bytes of
/// signs, LSB first: the payload's own bit order).
struct BlrParts<'a> {
    b: &'a [u8],
    h: cortiq_core::blr::BlrHeader,
    /// the rank rounded up to 32 (U' groups never straddle two paths)
    rp: usize,
}

impl<'a> BlrParts<'a> {
    fn new(b: &'a [u8], shape: &[usize]) -> Res<Self> {
        let h = cortiq_core::blr::validate_blr(shape, b)?;
        if h.d_in % 32 != 0 {
            return Err(format!("blr d_in {} is not a multiple of 32", h.d_in));
        }
        let rp = h.rank.div_ceil(32) * 32;
        Ok(BlrParts { b, h, rp })
    }

    fn latents(&self) -> usize {
        self.h.paths * self.rp
    }

    fn f16(&self, at: usize) -> [u8; 2] {
        [self.b[at], self.b[at + 1]]
    }

    /// V' of path `p`: rp rows over d_in.
    fn v_q1(&self, p: usize) -> Vec<u8> {
        let o = cortiq_core::blr::blr_path_offsets(&self.h, p);
        let (din, gpr) = (self.h.d_in, self.h.d_in / 32);
        let mut out = vec![0u8; self.rp * gpr * 6];
        for k in 0..self.h.rank {
            let sc = self.f16(o.l + 2 * k);
            let row = o.v + k * (din / 8);
            for g in 0..gpr {
                let at = (k * gpr + g) * 6;
                out[at..at + 2].copy_from_slice(&sc);
                out[at + 2..at + 6].copy_from_slice(&self.b[row + 4 * g..row + 4 * g + 4]);
            }
        }
        out
    }

    fn g(&self, p: usize) -> Vec<f32> {
        cortiq_core::blr::blr_f16s(self.b, cortiq_core::blr::blr_path_offsets(&self.h, p).g, self.h.d_in)
    }

    /// Output row `i` of U' into `dst` (one row of q1 groups) from latent
    /// column `at` on: each path's rp latents under scale h_p[i], the
    /// padding latents' bits 0 (their latents are 0).
    fn u_row(&self, i: usize, dst: &mut [u8], at: usize) {
        let r = self.h.rank;
        for p in 0..self.h.paths {
            let o = cortiq_core::blr::blr_path_offsets(&self.h, p);
            let sc = self.f16(o.h + 2 * i);
            let row = o.u + i * (r / 8);
            for g in 0..self.rp / 32 {
                let gi = (at + p * self.rp) / 32 + g;
                dst[gi * 6..gi * 6 + 2].copy_from_slice(&sc);
                for q in 0..4 {
                    if 32 * g + 8 * q < r {
                        dst[gi * 6 + 2 + q] = self.b[row + 4 * g + q];
                    }
                }
            }
        }
    }
}

/// A `blr` weight (one payload) or a gate/up pair (two) as `BlrDev`, with
/// the bytes it holds on the card.
fn blr_dev(c: &Ctx, fx: &HFuncs, payloads: &[(&[u8], &[usize])]) -> Res<(BlrDev, u64)> {
    let parts = payloads.iter().map(|&(b, sh)| BlrParts::new(b, sh)).collect::<Res<Vec<_>>>()?;
    let (rows, cols) = (parts[0].h.d_out, parts[0].h.d_in);
    if parts.iter().any(|p| p.h.d_out != rows || p.h.d_in != cols) {
        return Err("a blr pair of two shapes".into());
    }
    let mut held = 0u64;
    let mut v = Vec::new();
    for pt in &parts {
        for p in 0..pt.h.paths {
            let (w, sc) = repack1_on_card(c, fx, &[&pt.v_q1(p)], pt.rp, pt.rp, cols)?;
            held += w.bytes as u64;
            v.push((Arc::new(DevMat { kind: 3, rows: pt.rp, cols, held: w.bytes as u64, w: Arc::new(w), aux0: Some(sc), aux1: None }), pt.g(p)));
        }
    }
    let lat: usize = parts.iter().map(|p| p.latents()).sum();
    let gpr = lat / 32;
    let mut srcs = Vec::with_capacity(parts.len());
    let mut at = 0;
    for pt in &parts {
        let mut buf = vec![0u8; rows * gpr * 6];
        for i in 0..rows {
            pt.u_row(i, &mut buf[i * gpr * 6..(i + 1) * gpr * 6], at);
        }
        at += pt.latents();
        srcs.push(buf);
    }
    let src: Vec<&[u8]> = srcs.iter().map(|b| &b[..]).collect();
    let urows = rows * parts.len();
    let (w, sc) = repack1_on_card(c, fx, &src, rows, urows, lat)?;
    held += w.bytes as u64;
    let u = Arc::new(DevMat { kind: 3, rows: urows, cols: lat, held: w.bytes as u64, w: Arc::new(w), aux0: Some(sc), aux1: None });
    Ok((BlrDev { v, u }, held))
}

/// `BlrDev` behind a handle `DevMat` of `kind` (11 a matrix, 12 a pair).
fn blr_handle(dev: BlrDev, kind: u8, rows: usize, cols: usize, held: u64) -> Res<DevMat> {
    let id = Buf::new(64)?;
    BLR_DEV.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(id.ptr, Arc::new(dev));
    Ok(DevMat { kind, rows, cols, held, w: Arc::new(id), aux0: None, aux1: None })
}

/// A job set's `blr` matrices (they share its input x): g x into z for
/// every (matrix, path) slot, the V' blocks in one tile launch into the
/// latents, the latents as planes, then each matrix's U' into the job's
/// output.
struct BlrChain {
    din: usize,
    slots: usize,
    g: Buf,
    z: (Buf, Buf),
    v_set: MmaSet,
    /// latents f32 [NMAX][tw] and as planes
    t: Buf,
    tp: (Buf, Buf),
    tw: usize,
    /// (set, its latent columns)
    u_sets: Vec<(MmaSet, usize)>,
    /// the parts the tile jobs point into
    _devs: Vec<Arc<BlrDev>>,
}

fn blr_chain(jobs: &[JobSpec], kind: i32) -> Res<BlrChain> {
    let devs = jobs.iter().map(|(m, ..)| blr_dev_of(m)).collect::<Res<Vec<_>>>()?;
    let din = jobs[0].0.cols;
    if jobs.iter().any(|(m, ..)| m.cols != din) {
        return Err("blr jobs of one set over inputs of two widths".into());
    }
    let mut g = Vec::new();
    let (mut vl, mut vx) = (Vec::new(), Vec::new());
    let mut lat_at = Vec::with_capacity(devs.len());
    let (mut slot, mut tw) = (0usize, 0usize);
    for d in &devs {
        lat_at.push(tw);
        for (vm, gp) in &d.v {
            g.extend_from_slice(gp);
            vl.push((vm.clone(), tw));
            vx.push((slot * din) as i32);
            slot += 1;
            tw += vm.rows;
        }
    }
    let t = Buf::new(NMAX * tw * 4 + 64)?;
    let v_list: Vec<JobSpec> = vl.iter().map(|(m, at)| (&**m, t.ptr + (*at * 4) as u64, 0u64, tw, m.rows)).collect();
    let v_set = mmaset_core(&v_list, 6, Some(&vx), 0.0, 0)?;
    let mut u_sets = Vec::with_capacity(devs.len());
    for (k, (d, &(_, y, res, ystride, rows))) in devs.iter().zip(jobs).enumerate() {
        let u = &*d.u;
        u_sets.push((mmaset_core(&[(u, y, res, ystride, rows.min(u.rows))], kind, Some(&[lat_at[k] as i32]), 0.0, 0)?, u.cols));
    }
    let plane = || Buf::new(NMAX * tw * 2 + 64);
    let zplane = || Buf::new(NMAX * slot * din * 2 + 64);
    Ok(BlrChain { din, slots: slot, g: Buf::from_slice(&g)?, z: (zplane()?, zplane()?), v_set, t, tp: (plane()?, plane()?), tw, u_sets, _devs: devs })
}

impl BlrChain {
    unsafe fn run(&self, c: &Ctx, fx: &HFuncs, p: &Planes, n: usize) -> Res<()> {
        if n > NMAX {
            return Err(format!("a blr launch of {n} rows"));
        }
        let (xs_i, din_i, sl_i) = (p.stride as i32, self.din as i32, self.slots as i32);
        let tot = (self.slots * self.din) as u64;
        unsafe {
            c.launch(fx.blr_z, (tot.div_ceil(256) as u32, n as u32), 256, 0, kargs!(p.p0, p.p1, p.p2, xs_i, self.g.ptr, din_i, sl_i, self.z.0.ptr, self.z.1.ptr))?;
            let zp = Planes { p0: self.z.0.ptr, p1: self.z.1.ptr, p2: self.z.1.ptr, stride: self.slots * self.din };
            self.v_set.run(c, fx, &zp, self.din, n)?;
            let tp = Planes { p0: self.tp.0.ptr, p1: self.tp.1.ptr, p2: self.tp.1.ptr, stride: self.tw };
            split(c, fx, &tp, self.t.ptr, self.tw, self.tw, n)?;
            for (u, cols) in &self.u_sets {
                u.run(c, fx, &tp, *cols, n)?;
            }
        }
        Ok(())
    }
}

fn mmaset(list: &[JobSpec]) -> Res<MmaSet> {
    mmaset_kind(list, 6)
}

/// One gate/up pair (see `hmat_pair`) whose output is silu(gate) * up,
/// written as the two bf16 planes `p0`, `p1` (`pstride` a row).
fn mmaset_pair(m: &DevMat, p0: u64, p1: u64, pstride: usize) -> Res<MmaSet> {
    mmaset_kind(&[(m, p0, p1, pstride, m.rows)], 6 | 0x100)
}

/// A gate/up pair into the planes `p0`, `p1`, its products under the next
/// matrix's column field `ocf` (0: as they are).
fn mmaset_pair_under(m: &DevMat, p0: u64, p1: u64, pstride: usize, kind: i32, lim: f32, ocf: u64) -> Res<MmaSet> {
    let t = std::time::Instant::now();
    let r = mmaset_kind_(&[(m, p0, p1, pstride, m.rows)], kind, lim, ocf);
    SETS_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    r
}

fn mmaset_kind(list: &[JobSpec], kind: i32) -> Res<MmaSet> {
    mmaset_kind_lim(list, kind, 0.0)
}

/// [`mmaset_kind`] whose gate/up pairs clamp at `lim` (0: none).
fn mmaset_kind_lim(list: &[JobSpec], kind: i32, lim: f32) -> Res<MmaSet> {
    let t = std::time::Instant::now();
    let r = mmaset_kind_(list, kind, lim, 0);
    SETS_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    r
}

fn mmaset_kind_(all: &[JobSpec], kind: i32, lim: f32, ocf: u64) -> Res<MmaSet> {
    // `blr` matrices run as their own chain of binary tile launches
    let blr_jobs: Vec<JobSpec> = all.iter().filter(|(m, ..)| matches!(m.kind, 11 | 12)).copied().collect();
    let list: Vec<JobSpec> = all.iter().filter(|(m, ..)| !matches!(m.kind, 11 | 12)).copied().collect();
    let mut set = mmaset_core(&list, kind, None, lim, ocf)?;
    if !blr_jobs.is_empty() {
        if lim > 0.0 || ocf != 0 {
            return Err("a clamped gate/up pair over blr matrices".into());
        }
        set.blr = Some(Box::new(blr_chain(&blr_jobs, kind)?));
    }
    Ok(set)
}

/// The tile jobs of `list`; `xoffs`: each job's offset into the input
/// planes (a blr chain's slots), else 0 (or the prescaled region).
/// `ocf`: the next launch's column field, a pair's products written under it.
fn mmaset_core(list: &[JobSpec], kind: i32, xoffs: Option<&[i32]>, lim: f32, ocf: u64) -> Res<MmaSet> {
    if list.iter().any(|(m, ..)| !matches!(m.kind, 1 | 2 | 3 | 5 | 6 | 9 | 10 | 15) || m.cols % 32 != 0) {
        return Err("a tensor-core job over a matrix that is not repacked (q4tp, q2tp, int8, q1 or ternary tiles)".into());
    }
    let max_rows = list.iter().map(|&(_, _, _, _, r)| r).max().unwrap_or(0);
    // a q8_2f job (one field; a pair's two) puts the whole launch on
    // prescaled rows: A5000, one row, 34816 x 5120 under one field 312 us,
    // none 263, a pair's two 404
    let fields_of = |m: &DevMat| if matches!(m.kind, 5 | 15) && m.aux0.is_some() { if m.kind == 15 { 2 } else { 1 } } else { 0 };
    let pre = if list.iter().any(|(m, ..)| fields_of(m) > 0) {
        let mut at = 0usize;
        let ents: Vec<_> = list
            .iter()
            .map(|(m, ..)| {
                let e = (m.aux0(), fields_of(m), m.cols, at);
                at += fields_of(m).max(1) * m.cols;
                e
            })
            .collect();
        let mut tab = Vec::new();
        for &(cf, fields, cols, at) in &ents {
            for f in 0..fields.max(1) {
                tab.push(HyFold { cf: if fields == 0 { 0 } else { cf + (f * cols * 4) as u64 }, at: (at + f * cols) as i32, pad: 0 });
            }
        }
        Some(Prescale { p0: Buf::new(NMAX * at * 2 + 64)?, p1: Buf::new(NMAX * at * 2 + 64)?, width: at, ents, regions: tab.len(), tab: Buf::from_slice(&tab)? })
    } else {
        None
    };
    let mut bufs = Vec::with_capacity(2);
    let mut blocks = [0u32; 2];
    let mut four = None;
    for tb in [1usize, 2, 4] {
        let mut jobs = Vec::with_capacity(list.len());
        let mut blk = 0u32;
        for (i, &(m, y, res, ystride, rows)) in list.iter().enumerate() {
            jobs.push(HyJob {
                w: m.w.ptr,
                aux0: m.aux0(),
                aux1: m.aux1(),
                y,
                res,
                rows: rows as i32,
                // the codec from the matrix (q4tp 6, int8 tiles 5 / 15 two
                // fields, q1 tiles 3, ternary 2, q2tp 1 / 9 affine), the
                // epilogue bits from the call, 0x800 prescaled rows
                kind: (m.kind as i32) | (kind & !0xFF) | if pre.is_some() { 0x800 } else { 0 },
                blk0: blk as i32,
                ystride: ystride as i32,
                xoff: pre.as_ref().map_or_else(|| xoffs.map_or(0, |x| x[i]), |p| p.ents[i].3 as i32),
                nr: 0,
                lim,
                pad: 0,
                ocf,
            });
            blk += rows.div_ceil(16).div_ceil(tb) as u32;
        }
        if tb == 4 {
            // (only the integer tiles read it)
            four = if int_rows() <= NMAX || cfg!(test) { Some((Buf::from_slice(&jobs)?, blk)) } else { None };
            continue;
        }
        blocks[tb - 1] = blk;
        bufs.push(Buf::from_slice(&jobs)?);
    }
    let b1 = bufs.pop().unwrap();
    let b0 = bufs.pop().unwrap();
    let total_rows: usize = list.iter().map(|&(_, _, _, _, r)| r).sum();
    let xw = list.iter().enumerate().map(|(i, (m, ..))| m.cols + xoffs.map_or(0, |x| x[i] as usize)).max().unwrap_or(0);
    let fold = max_rows.min(list.iter().map(|(m, ..)| m.cols).max().unwrap_or(0)) <= fold_max();
    let kd = list
        .first()
        .and_then(|(m, ..)| kd_of(m.kind as i32))
        .filter(|&d| list.iter().all(|(m, ..)| kd_of(m.kind as i32) == Some(d)));
    // KS 16 under 4096 rows: one codec's decode row on an A5000 (q1 / q4tp,
    // us at KS 8 against 16): 5120 x 17408 49.8 / 52.7, 78.5 / 86.7;
    // 10240 x 5120 25.5 / 27.8, 48.9 / 53.2; 2048 x 2048 4.9 / 4.3, 5.9 / 5.4
    // (the all-codec loop's 16 384 came from a 3090)
    Ok(MmaSet { bufs: [b0, b1], blocks, n: list.len() as i32, ks16: max_rows < 4096, tb1: max_rows <= 2048, tb1_n1: total_rows >= 12288, kd, pre, blr: None, fold, xw, four })
}

/// The row planes a tensor-core launch reads: two bf16 parts of each f32
/// (`put3` in hyb.cu), `stride` elements a row.
#[derive(Clone, Copy)]
struct Planes {
    p0: u64,
    p1: u64,
    p2: u64,
    stride: usize,
}

impl MmaSet {
    fn has_blr(&self) -> bool {
        self.blr.is_some()
    }

    /// Where a producer may write this set's rows straight under its column
    /// fields (`hy_rmsnorm2f`); then [`Self::run_under`] reads them.
    fn folds(&self) -> Option<&Prescale> {
        self.pre.as_ref().filter(|_| self.fold && self.n > 0 && self.blr.is_none())
    }

    /// The column field of a set of one matrix under one field: its rows may
    /// come under it in the caller's own planes.
    fn one_field(&self) -> Option<u64> {
        self.folds().filter(|p| p.ents.len() == 1 && p.ents[0].1 == 1).map(|p| p.ents[0].0)
    }

    /// The set over rows already under its fields, with the next norm behind
    /// the launch when `tail` is given (a decode row; see [`Self::tail_fn`]).
    unsafe fn run_under(&self, c: &Ctx, fx: &HFuncs, p: &Planes, cols: usize, n: usize, tail: u64) -> Res<()> {
        unsafe { self.run_tiles(c, fx, p, cols, n, true, tail, wmma_mode()) }
    }

    /// The set's decode-row kernel with a norm behind it, when it has one.
    fn tail_fn(&self, fx: &HFuncs) -> Option<(cs::CUfunction, usize)> {
        if self.n == 0 || self.blr.is_some() || !self.fold || !fx.pf || decode_ks().is_some() {
            return None;
        }
        if self.kd == Some(0) && ks32_on() && super::sm_count() > 0 && self.blocks[0] < super::sm_count() {
            return Some((fx.mmpkt[2], 32));
        }
        self.kd.filter(|&d| d < 2 && self.ks16).map(|d| (fx.mmpkt[d], 16))
    }

    /// The window's rows of x (as split planes) through every matrix.
    unsafe fn run(&self, c: &Ctx, fx: &HFuncs, p: &Planes, cols: usize, n: usize) -> Res<()> {
        unsafe { self.run_at(c, fx, p, cols, n, wmma_mode()) }
    }

    /// Direct f32 -> Volta exact FP16-pair WMMA path (skips `hy_split` round-trip when eligible).
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_f32(&self, c: &Ctx, fx: &HFuncs, x_f32: u64, xstride: usize, cols: usize, n: usize, fallback: &Planes) -> Res<()> {
        let wm = wmma_mode();
        let wm_hit = wm == 4 || wm == 1 || (wm == 3 && n >= 2);
        let fast = wm == 4 && n >= 5;
        if self.n > 0 && self.blr.is_none() && wm_hit && !fast && self.kd == Some(1) && n <= 16 {
            if let Some((o0, o1, sc, cap)) = &fx.wmma_scr {
                let width = self.pre.as_ref().map_or(xstride, |pr| pr.width);
                if width % 32 == 0 && n * width <= *cap {
                    let k16 = match decode_ks() {
                        Some(k) if n <= NMAX => k == 16,
                        _ => self.ks16,
                    };
                    let ks = if k16 { 16 } else { 8 };
                    let (xs_i, n_i) = (xstride as i32, n as i32);
                    if let Some(pre) = &self.pre {
                        let os_i = pre.width as i32;
                        let cols0 = pre.ents.first().map_or(0, |e| e.2);
                        if pre.regions > 1 && cols0 > 0 && cols0 % 32 == 0 && pre.ents.iter().all(|&(_, _, cj, _)| cj == cols0) {
                            let (nreg_i, c_i) = (pre.regions as i32, cols0 as i32);
                            let warps = (n * pre.regions * (cols0 / 32)) as u32;
                            unsafe {
                                c.launch(fx.f32_h2_n, (warps.div_ceil(8), 1), 256, 0, kargs!(x_f32, xs_i, pre.tab.ptr, nreg_i, c_i, n_i, o0.ptr, o1.ptr, os_i, sc.ptr))?;
                            }
                        } else {
                            for &(cf, fields, cols_j, at) in &pre.ents {
                                let (f_i, c_i, at_i) = (fields as i32, cols_j as i32, at as i32);
                                let warps = (n * fields.max(1) * (cols_j / 32)) as u32;
                                unsafe {
                                    c.launch(fx.f32_h2, (warps.div_ceil(8), 1), 256, 0, kargs!(x_f32, xs_i, cf, f_i, c_i, n_i, o0.ptr, o1.ptr, os_i, at_i, sc.ptr))?;
                                }
                            }
                        }
                    } else {
                        let (w_i, z_i, nul) = (width as i32, 0i32, 0u64);
                        let warps = (n * (width / 32)) as u32;
                        unsafe {
                            c.launch(fx.f32_h2, (warps.div_ceil(8), 1), 256, 0, kargs!(x_f32, xs_i, nul, z_i, w_i, n_i, o0.ptr, o1.ptr, w_i, z_i, sc.ptr))?;
                        }
                    }
                    let (nj, w_i, cols_i) = (self.n, width as i32, cols as i32);
                    return unsafe {
                        if n == 1 && wmma_n1_on() {
                            c.launch(fx.i8_wmma_n1[k16 as usize], (self.blocks[0], 1), (32 * ks) as u32, 0, kargs!(self.bufs[0].ptr, nj, o0.ptr, o1.ptr, sc.ptr, cols_i))
                        } else {
                            c.launch(fx.i8_wmma[nt_of(n)][k16 as usize], (self.blocks[0], 1), (32 * ks) as u32, 0, kargs!(self.bufs[0].ptr, nj, o0.ptr, o1.ptr, sc.ptr, w_i, n_i, cols_i))
                        }
                    };
                }
            }
        }
        unsafe {
            split(c, fx, fallback, x_f32, xstride, cols, n)?;
            self.run(c, fx, fallback, cols, n)
        }
    }

    /// [`Self::run`] with Volta's int8 kernels chosen by the caller (`wm` as in [`wmma_mode`], 0: none).
    unsafe fn run_at(&self, c: &Ctx, fx: &HFuncs, p: &Planes, cols: usize, n: usize, wm: u8) -> Res<()> {
        if self.n > 0 {
            unsafe { self.run_tiles(c, fx, p, cols, n, false, 0, wm)? };
        }
        if let Some(ch) = &self.blr {
            unsafe { ch.run(c, fx, p, n)? };
        }
        Ok(())
    }

    /// Whether the integer tiles can take a window of `n` rows of this set.
    fn takes_int(&self, fx: &HFuncs, n: usize) -> bool {
        let width = self.pre.as_ref().map_or(self.xw, |p| p.width);
        fx.ints.as_ref().is_some_and(|t| n <= NMAX && width % 32 == 0 && n.next_multiple_of(4) * width <= t.cap) && matches!(self.kd, Some(0 | 1 | 4))
    }

    /// The set through the integer tiles: its rows into bytes (`under`: they are under the column fields already),
    /// then one launch of `tb` tiles a block. An output depends neither on `tb` nor on the window's size.
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_int(&self, c: &Ctx, fx: &HFuncs, p: &Planes, cols: usize, n: usize, under: bool, tb: usize) -> Res<()> {
        let t = fx.ints.as_ref().ok_or("no integer tiles on this card")?;
        let (ps_i, n_i) = (p.stride as i32, n as i32);
        let width = self.pre.as_ref().map_or(self.xw, |p| p.width);
        let field = |cf: u64, fields: usize, cols_j: usize, at: usize| {
            let (f_i, c_i, w_i, at_i) = (fields as i32, cols_j as i32, width as i32, at as i32);
            let warps = (n * fields.max(1) * (cols_j / 32)) as u32;
            unsafe { c.launch(t.field, (warps.div_ceil(8), 1), 256, 0, kargs!(p.p0, p.p1, ps_i, cf, f_i, c_i, n_i, t.o.ptr, w_i, at_i, t.sc.ptr)) }
        };
        match &self.pre {
            Some(pre) if !under => {
                for &(cf, fields, cols_j, at) in &pre.ents {
                    field(cf, fields, cols_j, at)?;
                }
            }
            _ => field(0, 0, width, 0)?,
        }
        let di = match self.kd {
            Some(0) => 0,
            Some(1) => 1,
            _ => 2,
        };
        let (jobs, blocks, ti) = match (tb, &self.four) {
            (4, Some((b, n))) => (b.ptr, *n, 2),
            (1, _) => (self.bufs[0].ptr, self.blocks[0], 0),
            _ => (self.bufs[1].ptr, self.blocks[1], 1),
        };
        let (nj, w_i, cols_i) = (self.n, width as i32, cols as i32);
        let (f, threads) = t.mmi[nt_of(n)][ti][di];
        unsafe { c.launch(f, (blocks, 1), threads, 0, kargs!(jobs, nj, t.o.ptr, t.sc.ptr, w_i, n_i, cols_i)) }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_tiles(&self, c: &Ctx, fx: &HFuncs, p: &Planes, cols: usize, n: usize, under: bool, tail: u64, wm: u8) -> Res<()> {
        // one codec's decode row takes one tile a block at any height (A5000,
        // q4tp 5120 x 17408: 76.7 against 80.5 us; 10240 x 5120 49.3 / 56.3)
        // a narrow q4tp matrix: 32 warps a tile at any window size, so a verify
        // row sums as a decode row (`CMF_HYB_KS32=0` off)
        let narrow = n <= NMAX && self.kd == Some(0) && decode_ks().is_none() && ks32_on() && super::sm_count() > 0 && self.blocks[0] < super::sm_count();
        let tb = if narrow || self.tb1 || (n == 1 && (self.tb1_n1 || self.kd.is_some())) { 1 } else { 2 };
        let k16 = match decode_ks() {
            Some(k) if self.kd.is_some() && n <= NMAX => k == 16,
            _ => self.ks16,
        };
        let ks = if narrow { 32 } else if k16 { 16 } else { 8 };
        if tail == 0 && n >= int_rows() && self.takes_int(fx, n) {
            return unsafe { self.run_int(c, fx, p, cols, n, under, int_tb(n, self.kd)) };
        }
        let wm_hit = wm == 4 || wm == 2 || wm == 1 || (wm == 3 && n >= 2);
        if wm_hit && self.kd == Some(1) && tail == 0 && n <= 16 {
            if let Some((o0, o1, sc, cap)) = &fx.wmma_scr {
                let width = self.pre.as_ref().map_or(p.stride, |pr| pr.width);
                if width % 32 == 0 && n * width <= *cap {
                    let fast = wm == 2 || (wm == 4 && n >= 5);
                    if !under {
                        if let Some(pre) = &self.pre {
                            let (ps_i, n_i, os_i) = (p.stride as i32, n as i32, pre.width as i32);
                            let cols0 = pre.ents.first().map_or(0, |e| e.2);
                            if !fast && pre.regions > 1 && cols0 > 0 && cols0 % 32 == 0 && pre.ents.iter().all(|&(_, _, cj, _)| cj == cols0) {
                                let (nreg_i, c_i) = (pre.regions as i32, cols0 as i32);
                                let warps = (n * pre.regions * (cols0 / 32)) as u32;
                                unsafe {
                                    c.launch(fx.field_h2_n, (warps.div_ceil(8), 1), 256, 0, kargs!(p.p0, p.p1, ps_i, pre.tab.ptr, nreg_i, c_i, n_i, o0.ptr, o1.ptr, os_i, sc.ptr))?;
                                }
                            } else {
                                for &(cf, fields, cols_j, at) in &pre.ents {
                                    let (f_i, c_i, at_i) = (fields as i32, cols_j as i32, at as i32);
                                    let warps = (n * fields.max(1) * (cols_j / 32)) as u32;
                                    unsafe {
                                        if fast {
                                            c.launch(fx.field_h1, (warps.div_ceil(8), 1), 256, 0, kargs!(p.p0, p.p1, ps_i, cf, f_i, c_i, n_i, o0.ptr, os_i, at_i, sc.ptr))?;
                                        } else {
                                            c.launch(fx.field_h2, (warps.div_ceil(8), 1), 256, 0, kargs!(p.p0, p.p1, ps_i, cf, f_i, c_i, n_i, o0.ptr, o1.ptr, os_i, at_i, sc.ptr))?;
                                        }
                                    }
                                }
                            }
                        } else {
                            let (ps_i, n_i, w_i, z_i) = (p.stride as i32, n as i32, width as i32, 0i32);
                            let nul = 0u64;
                            let warps = (n * (width / 32)) as u32;
                            unsafe {
                                if fast {
                                    c.launch(fx.field_h1, (warps.div_ceil(8), 1), 256, 0, kargs!(p.p0, p.p1, ps_i, nul, z_i, w_i, n_i, o0.ptr, w_i, z_i, sc.ptr))?;
                                } else {
                                    c.launch(fx.field_h2, (warps.div_ceil(8), 1), 256, 0, kargs!(p.p0, p.p1, ps_i, nul, z_i, w_i, n_i, o0.ptr, o1.ptr, w_i, z_i, sc.ptr))?;
                                }
                            }
                        }
                    } else {
                        let (ps_i, n_i, w_i, z_i) = (p.stride as i32, n as i32, width as i32, 0i32);
                        let nul = 0u64;
                        let warps = (n * (width / 32)) as u32;
                        unsafe {
                            if fast {
                                c.launch(fx.field_h1, (warps.div_ceil(8), 1), 256, 0, kargs!(p.p0, p.p1, ps_i, nul, z_i, w_i, n_i, o0.ptr, w_i, z_i, sc.ptr))?;
                            } else {
                                c.launch(fx.field_h2, (warps.div_ceil(8), 1), 256, 0, kargs!(p.p0, p.p1, ps_i, nul, z_i, w_i, n_i, o0.ptr, o1.ptr, w_i, z_i, sc.ptr))?;
                            }
                        }
                    }
                    let (nj, xs_i, n_i, cols_i) = (self.n, width as i32, n as i32, cols as i32);
                    return unsafe {
                        if fast {
                            c.launch(fx.i8_wmma1[(n > 8) as usize][k16 as usize], (self.blocks[0], 1), (32 * ks) as u32, 0, kargs!(self.bufs[0].ptr, nj, o0.ptr, sc.ptr, xs_i, n_i, cols_i))
                        } else if n == 1 && wmma_n1_on() {
                            c.launch(fx.i8_wmma_n1[k16 as usize], (self.blocks[0], 1), (32 * ks) as u32, 0, kargs!(self.bufs[0].ptr, nj, o0.ptr, o1.ptr, sc.ptr, cols_i))
                        } else {
                            c.launch(fx.i8_wmma[nt_of(n)][k16 as usize], (self.blocks[0], 1), (32 * ks) as u32, 0, kargs!(self.bufs[0].ptr, nj, o0.ptr, o1.ptr, sc.ptr, xs_i, n_i, cols_i))
                        }
                    };
                }
            }
        }
        let f = match self.kd {
            Some(_) if narrow => fx.mmpk32[if n == 1 && fx.pf { 0 } else { 1 + nt_of(n) }],
            // q4tp / int8 (KDS 0 / 1): the weights ahead of the wait
            Some(d) if n == 1 && tb == 1 && d < 2 && fx.pf => fx.mmpkp[k16 as usize][d],
            Some(d) => fx.mmpk[nt_of(n)][tb - 1][k16 as usize][d],
            None => fx.mmp[nt_of(n)][tb - 1][k16 as usize],
        };
        // the rows under the fields first, every job's region
        let (x0, x1, xs) = match &self.pre {
            Some(pre) if !under => {
                if n > NMAX {
                    return Err(format!("a prescaled tile launch of {n} rows"));
                }
                let (ps_i, n_i, os_i) = (p.stride as i32, n as i32, pre.width as i32);
                for &(cf, fields, cols_j, at) in &pre.ents {
                    let (f_i, c_i, at_i) = (fields as i32, cols_j as i32, at as i32);
                    let tot = (n * fields.max(1) * cols_j) as u64;
                    unsafe {
                        c.launch(fx.field_planes, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(p.p0, p.p1, ps_i, cf, f_i, c_i, n_i, pre.p0.ptr, pre.p1.ptr, os_i, at_i))?;
                    }
                }
                (pre.p0.ptr, pre.p1.ptr, pre.width)
            }
            _ => (p.p0, p.p1, p.stride),
        };
        let (nj, xs_i, n_i, cols_i) = (self.n, xs as i32, n as i32, cols as i32);
        if tail != 0 {
            let (f, ks) = self.tail_fn(fx).filter(|_| n == 1).ok_or("a norm behind a launch without the kernel for it")?;
            return unsafe { c.launch(f, (self.blocks[0], 1), (32 * ks) as u32, 0, kargs!(self.bufs[0].ptr, nj, x0, x1, x1, xs_i, n_i, cols_i, tail)) };
        }
        unsafe { c.launch(f, (self.blocks[tb - 1], 1), (32 * ks) as u32, 0, kargs!(self.bufs[tb - 1].ptr, nj, x0, x1, x1, xs_i, n_i, cols_i)) }
    }
}

/// `CMF_HYB_WMMA=0|auto|fast|1|all|exact|exact2`: Volta FP16 Tensor Core kernels for
/// int8/q8_2f tile sets (`exact` = default on sm_70: 22-bit hi+lo pair for rows 1..=16;
/// `auto` = the pair for rows 1..=4, 8-row single-plane power-of-two scaled FP16 (11 bits) for
/// rows 5..=16; `fast`/`1`/`all` = single-plane rows 1..=16; `exact2` = rows 2..=16; `0` = off).
fn wmma_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("CMF_HYB_WMMA").as_deref() {
        Ok("0") => 0,
        Ok("exact") => 1,
        Ok("exact2") => 3,
        Ok("fast") | Ok("1") | Ok("all") => 2,
        Ok("auto") => 4,
        _ => u8::from(super::cc_major() == 7),
    })
}

/// `CMF_HYB_WMMA_N1=0`: disable the specialized `n == 1` UG=4 Volta WMMA kernel.
fn wmma_n1_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_HYB_WMMA_N1").as_deref() != Ok("0"))
}

/// `CMF_HYB_ROUTE1=0`: disable the fused `hy_moe_route1` single-launch MoE router+select.
fn route1_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_HYB_ROUTE1").as_deref() != Ok("0"))
}

/// `CMF_HYB_KS=8|16` (a measurement): the warps a tile of a one-codec decode
/// matvec splits its columns over (the sum's order follows it).
pub(super) fn decode_ks() -> Option<usize> {
    static K: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *K.get_or_init(|| std::env::var("CMF_HYB_KS").ok().and_then(|v| v.parse().ok()).filter(|&k| k == 8 || k == 16))
}

/// `CMF_HYB_KS32=0`: a narrow matrix's decode row 16 warps a tile, not 32.
fn ks32_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_HYB_KS32").as_deref() != Ok("0"))
}

/// `CMF_HYB_PF=0|1`: a decode row's matrix-set matvec with its weights
/// prefetched ahead of the dependent-launch wait (default ON on Ampere+).
fn pf_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("CMF_HYB_PF").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => super::cc_major() >= 8,
    })
}

/// [`pf_on`] for the tile sets. Off on an A100: a decode row of Muse Glimmer 1.5 took 100 us a matrix set with the
/// prefetch against 81 without (there is no early launch on it to hide the wait behind).
fn tiles_ahead() -> bool {
    pf_on() && (!super::cc_80() || std::env::var_os("CMF_HYB_PF").is_some())
}

/// The tile launch of a window of `n` rows (at most 16): n tiles of 4 rows.
fn nt_of(n: usize) -> usize {
    debug_assert!(n <= 16, "a tile window of {n} rows");
    if n <= 4 { 0 } else if n <= 8 { 1 } else { 2 }
}

/// x [n][xstride] f32 into the planes, the first `cols` columns (for an
/// input no kernel of this arm writes as planes itself).
unsafe fn split(c: &Ctx, fx: &HFuncs, p: &Planes, x: u64, xstride: usize, cols: usize, n: usize) -> Res<()> {
    let (xs_i, cols_i, os_i, n_i) = (xstride as i32, cols as i32, p.stride as i32, n as i32);
    let tot = (n * cols) as u64;
    unsafe { c.launch(fx.split, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(x, xs_i, cols_i, p.p0, p.p1, p.p2, os_i, n_i)) }
}

/// A q4tp tensor in the tensor-core layout (see `hyb.cu`), on the host: the
/// reference `hy_repack` is tested against. The nibbles as
/// [tile][group][lane] pairs of words, the codes [tile][group][16 rows], each
/// row's ladder as its two numbers (lo, step). Rows are padded to a multiple
/// of 16 with zero weights.
#[cfg(test)]
fn repack_q4tp(bytes: &[u8], rows: usize, cols: usize) -> Res<(Vec<u32>, Vec<u8>, Vec<f32>)> {
    repack_rows(&[(bytes, rows)], rows, cols, &|r| (0, r))
}

/// `repack_q4tp` over rows drawn from several q4tp payloads of one width:
/// logical row r is row `map(r).1` of payload `srcs[map(r).0]` (a payload
/// and its row count).
#[cfg(test)]
fn repack_rows(srcs: &[(&[u8], usize)], rows: usize, cols: usize, map: &(dyn Fn(usize) -> (usize, usize) + Sync)) -> Res<(Vec<u32>, Vec<u8>, Vec<f32>)> {
    use cortiq_core::quant::{GROUP_SIZE, f16_to_f32, q4tp_code, q4tp_sections};
    if cols % GROUP_SIZE != 0 {
        return Err("q4tp width not a multiple of 32".into());
    }
    let gpr = cols / GROUP_SIZE;
    // per payload: (nibble plane, params, codes, code stride)
    let mut planes = Vec::with_capacity(srcs.len());
    for &(bytes, srows) in srcs {
        let (params_off, codes_off, stride) = q4tp_sections(srows, cols);
        if bytes.len() < codes_off + srows * stride {
            return Err("q4tp payload shorter than its planes".into());
        }
        planes.push((&bytes[..params_off], &bytes[params_off..params_off + srows * 4], &bytes[codes_off..], stride, srows));
    }
    for r in 0..rows {
        let (i, sr) = map(r);
        if i >= planes.len() || sr >= planes[i].4 {
            return Err("repack: a row past its payload".into());
        }
    }
    let ntile = rows.div_ceil(16);
    let mut nib = vec![0u32; ntile * gpr * 64];
    let mut codes = vec![0u8; ntile * gpr * 16];
    // a row's ladder is exp2(lo + code * step) (q4tp_ladder's rungs, up to
    // rounding): the kernels take its two numbers
    let mut lad = vec![0f32; rows * 2];
    for r in 0..rows {
        let (i, sr) = map(r);
        let p = planes[i].1;
        lad[r * 2] = f16_to_f32(u16::from_le_bytes([p[sr * 4], p[sr * 4 + 1]]));
        lad[r * 2 + 1] = f16_to_f32(u16::from_le_bytes([p[sr * 4 + 2], p[sr * 4 + 3]]));
    }
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 32);
    let per = ntile.div_ceil(threads).max(1);
    let planes = &planes;
    std::thread::scope(|sc| {
        for (ci, (nch, cch)) in nib.chunks_mut(per * gpr * 64).zip(codes.chunks_mut(per * gpr * 16)).enumerate() {
            sc.spawn(move || {
                let t0 = ci * per;
                // the tile's 16 rows: their nibble planes and code rows
                let mut rsrc: [Option<(&[u8], &[u8])>; 16] = [None; 16];
                for (ti, (tn, tc)) in nch.chunks_mut(gpr * 64).zip(cch.chunks_mut(gpr * 16)).enumerate() {
                    let t = t0 + ti;
                    for (i, slot) in rsrc.iter_mut().enumerate() {
                        let r = t * 16 + i;
                        *slot = (r < rows).then(|| {
                            let (pi, sr) = map(r);
                            let (nbp, _, cp, stride, _) = planes[pi];
                            (&nbp[sr * gpr * 16..(sr + 1) * gpr * 16], &cp[sr * stride..(sr + 1) * stride])
                        });
                    }
                    for g in 0..gpr {
                        // the group's four words of each of the 16 rows (a
                        // missing row: nibbles 8, a zero weight)
                        let mut w = [[0x8888_8888u32; 4]; 16];
                        for (i, row) in rsrc.iter().enumerate() {
                            if let Some((nb, _)) = row {
                                let b = &nb[g * 16..g * 16 + 16];
                                for q in 0..4 {
                                    w[i][q] = u32::from_le_bytes([b[q * 4], b[q * 4 + 1], b[q * 4 + 2], b[q * 4 + 3]]);
                                }
                            }
                        }
                        for l in 0..32 {
                            let (gid, tig) = (l >> 2, l & 3);
                            for s in 0..2 {
                                let mut x = 0u32;
                                for m in 0..4 {
                                    // a_m: row gid (+8 for odd m), k = 16s + 2tig (+8 for m >= 2):
                                    // word 2s + (m >> 1) of the row, its byte tig
                                    let byte = (w[gid + (m & 1) * 8][2 * s + (m >> 1)] >> (8 * tig)) & 0xFF;
                                    x |= (byte & 0xF) << (4 * m);
                                    x |= (byte >> 4) << (4 * m + 16);
                                }
                                tn[(g * 32 + l) * 2 + s] = x;
                            }
                        }
                        for (i, row) in rsrc.iter().enumerate() {
                            tc[g * 16 + i] = row.map_or(0, |(_, cr)| q4tp_code(cr, g) as u8);
                        }
                    }
                }
            });
        }
    });
    Ok((nib, codes, lad))
}

/// `count` GEMMs of one shape: A and B f16 (A transposed when `ta`), C f32,
/// f32 accumulation; operand i sits `stride_*` elements after i - 1.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_batched_h(
    c: &Ctx,
    ta: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: u64,
    lda: usize,
    stride_a: usize,
    b: u64,
    ldb: usize,
    stride_b: usize,
    cptr: u64,
    ldc: usize,
    stride_c: usize,
    count: usize,
) -> Res<()> {
    use super::bl;
    let op = |t| if t { bl::cublasOperation_t::CUBLAS_OP_T } else { bl::cublasOperation_t::CUBLAS_OP_N };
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
            a as *const c_void,
            bl::cudaDataType::CUDA_R_16F,
            lda as i32,
            stride_a as i64,
            b as *const c_void,
            bl::cudaDataType::CUDA_R_16F,
            ldb as i32,
            stride_b as i64,
            std::ptr::from_ref(&beta).cast(),
            cptr as *mut c_void,
            bl::cudaDataType::CUDA_R_32F,
            ldc as i32,
            stride_c as i64,
            count as i32,
            bl::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            bl::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        )
    };
    if st as u32 != 0 {
        return Err(format!("cuBLAS f16 batched gemm {count} x {m}x{n}x{k}: {st:?}"));
    }
    Ok(())
}

/// A q4tp matrix (one payload, or the gate/up pair of two) uploaded as it
/// is stored and repacked on the card (`hy_repack`): (nibbles, codes, row
/// params) of `rows` logical rows.
fn repack_on_card(c: &Ctx, fx: &HFuncs, srcs: &[&[u8]], src_rows: usize, rows: usize, cols: usize) -> Res<(Buf, Buf, Buf)> {
    repack_from_on_card(c, fx, srcs, src_rows, 0, rows, cols)
}

/// The same of the payloads' rows from `from` on (a multiple of 8 for a pair).
fn repack_from_on_card(c: &Ctx, fx: &HFuncs, srcs: &[&[u8]], src_rows: usize, from: usize, rows: usize, cols: usize) -> Res<(Buf, Buf, Buf)> {
    use cortiq_core::quant::{GROUP_SIZE, f16_to_f32, q4tp_sections};
    if cols % GROUP_SIZE != 0 || srcs.is_empty() || srcs.len() > 2 {
        return Err("repack: a q4tp payload (or a pair) 32 columns wide".into());
    }
    let pair = srcs.len() == 2;
    let gpr = cols / GROUP_SIZE;
    let (params_off, codes_off, stride) = q4tp_sections(src_rows, cols);
    for b in srcs {
        if b.len() < codes_off + src_rows * stride {
            return Err("q4tp payload shorter than its planes".into());
        }
    }
    let map = |r: usize| -> (usize, usize) { if pair { (((r & 15) >= 8) as usize, (r >> 4) * 8 + (r & 7)) } else { (0, r) } };
    // the payload rows it reads
    let upto = (from + rows.div_ceil(srcs.len()).next_multiple_of(if pair { 8 } else { 1 })).min(src_rows);
    if from + rows.div_ceil(srcs.len()) > src_rows {
        return Err("repack: rows past the payload's".into());
    }
    let mut lad = vec![0f32; rows * 2];
    for r in 0..rows {
        let (i, sr) = map(r);
        let sr = from + sr;
        let p = &srcs[i][params_off + sr * 4..params_off + sr * 4 + 4];
        lad[r * 2] = f16_to_f32(u16::from_le_bytes([p[0], p[1]]));
        lad[r * 2 + 1] = f16_to_f32(u16::from_le_bytes([p[2], p[3]]));
    }
    // the stored planes on the card for the kernel's reads
    let up = |b: &[u8]| -> Res<(Buf, Buf)> {
        let row = params_off / src_rows;
        Ok((staged(&b[from * row..upto * row])?, staged(&b[codes_off + from * stride..codes_off + upto * stride])?))
    };
    let (na, ca) = up(srcs[0])?;
    let second = if pair { Some(up(srcs[1])?) } else { None };
    let (nb_p, cb_p) = second.as_ref().map_or((na.ptr, ca.ptr), |(n, c)| (n.ptr, c.ptr));
    let ntile = rows.div_ceil(16);
    let (t, cc, ld) = mat_planes(ntile * gpr * 64 * 4, ntile * gpr * cc_bytes(), &lad)?;
    let (stride_i, pair_i, rows_i, cols_i) = (stride as i32, pair as i32, rows as i32, cols as i32);
    let threads = (ntile * gpr * 32) as u64;
    unsafe {
        c.launch(fx.repack, (threads.div_ceil(256) as u32, 1), 256, 0, kargs!(na.ptr, ca.ptr, nb_p, cb_p, stride_i, pair_i, t.ptr, cc.ptr, rows_i, cols_i))?;
    }
    // the stored planes are freed on return: the repack must be done
    c.sync()?;
    stage_reset();
    Ok((t, cc, ld))
}

/// Reset the active `STAGE` buffer's bump offset to 0 after a repack sync so the next matrix reuses it.
fn stage_reset() {
    STAGE.with(|x| {
        let (p, cap, _) = x.get();
        if p != 0 {
            x.set((p, cap, 0));
        }
    });
}

thread_local! {
    /// A plan build's weight arena (`build`): base, capacity, used. Matrices
    /// come out of it while it has room, so the card's rounding of each
    /// allocation (to 2 MiB) costs once instead of once a matrix.
    static ARENA: std::cell::Cell<(u64, usize, usize)> = const { std::cell::Cell::new((0, 0, 0)) };
    /// The build's overflow in mapped host memory (its device address,
    /// capacity, used): what the card has no room for, routed experts first.
    /// The kernels read it over the bus.
    static ARENA_HOST: std::cell::Cell<(u64, usize, usize)> = const { std::cell::Cell::new((0, 0, 0)) };
    /// What the routed experts may still take of the device arena.
    static ARENA_EXP_DEV: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    /// Initial capacity reserved for routed experts on Card 0 (for proportional striping).
    static ARENA_EXP_INIT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// A routed expert's matrices are being built.
    static EXPERT_MAT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Peer-card expert arenas for the active plan build: (base ptr, cap, used).
    static ARENA_PEERS: std::cell::RefCell<Vec<(u64, usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Logical index of the expert currently being built (for round-robin striping across cards).
    static EXPERT_SLOT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Optional pinned card index (0 = Card 0, 1.. = peer) so an expert's gate/up and down stay on one card.
    static EXPERT_PIN: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// The expert stream's staging block (base, capacity, used): a build's
    /// raw planes land there instead of an allocation each, freed after.
    static STAGE: std::cell::Cell<(u64, usize, usize)> = const { std::cell::Cell::new((0, 0, 0)) };
}

/// A repack's raw planes on the card: in the stream's staging block when one
/// is set and has room (a view; the repack syncs before it returns), else
/// an allocation of their own.
fn staged(data: &[u8]) -> Res<Buf> {
    if let Some(b) = arena_take(&STAGE, data.len() + 64) {
        unsafe { put_sync(b.ptr, data)? };
        return Ok(b);
    }
    upload(data)
}

/// Host bytes in card memory of their own (64 spare bytes, as
/// `Buf::from_slice`), a VMM block's by its address.
fn upload(data: &[u8]) -> Res<Buf> {
    if !in_vmm(data) {
        return Buf::from_slice(data);
    }
    let b = Buf::new(data.len() + 64)?;
    unsafe { put_sync(b.ptr, data)? };
    Ok(b)
}

/// The VMM host blocks alive (address, size): the copies from and into them
/// go by their address (`cuMemcpy`, unified addressing), which the driver
/// serves by DMA, instead of `cuMemcpyHtoD`'s host-side read of what it takes
/// for pageable memory.
static VMM_BLOCKS: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());

fn in_vmm(data: &[u8]) -> bool {
    let p = data.as_ptr() as usize;
    VMM_BLOCKS.lock().is_ok_and(|v| v.iter().any(|&(a, n)| p >= a && p + data.len() <= a + n))
}

/// Host bytes (a VMM block's among them) to card memory, landed on return.
///
/// # Safety
/// `dst` must hold `data.len()` bytes.
unsafe fn put_sync(dst: u64, data: &[u8]) -> Res<()> {
    if !in_vmm(data) {
        return unsafe { super::htod(dst, data) };
    }
    let rc = unsafe { cs::cuMemcpy(dst, data.as_ptr() as u64, data.len()) };
    if rc != cs::cudaError_enum::CUDA_SUCCESS {
        return Err(format!("copy from VMM host memory: {rc:?}"));
    }
    unsafe { cu::stream::synchronize(std::ptr::null_mut()).map_err(derr) }
}

/// Host bytes to card memory, queued on `stream` (a VMM block by its address).
///
/// # Safety
/// `dst` must hold `data.len()` bytes; `data` must stay until the copy is done.
unsafe fn put_async(dst: u64, data: &[u8], stream: cs::CUstream) -> Res<()> {
    if !in_vmm(data) {
        return unsafe { cu::memcpy_htod_async(dst, data, stream).map_err(derr) };
    }
    let rc = unsafe { cs::cuMemcpyAsync(dst, data.as_ptr() as u64, data.len(), stream) };
    if rc == cs::cudaError_enum::CUDA_SUCCESS { Ok(()) } else { Err(format!("copy from VMM host memory: {rc:?}")) }
}

/// Card memory to host bytes, queued on `stream` (a VMM block by its address).
///
/// # Safety
/// `src` must hold `data.len()` bytes; `data` must stay until the copy is done.
unsafe fn get_async(data: &mut [u8], src: u64, stream: cs::CUstream) -> Res<()> {
    if !in_vmm(data) {
        return unsafe { cu::memcpy_dtoh_async(data, src, stream).map_err(derr) };
    }
    let rc = unsafe { cs::cuMemcpyAsync(data.as_mut_ptr() as u64, src, data.len(), stream) };
    if rc == cs::cudaError_enum::CUDA_SUCCESS { Ok(()) } else { Err(format!("copy into VMM host memory: {rc:?}")) }
}

/// Mapped, pinned host memory (`cuMemHostAlloc`, PORTABLE | DEVICEMAP, or
/// the driver's VMM allocations at a host location): a plan's weights past
/// the card's room, read by the kernels over the bus, and the RAM tier.
pub(super) struct HostArena {
    host: *mut std::ffi::c_void,
    dev: u64,
    len: usize,
    /// A VMM block's handle and mapped size (`new_vmm`): the host and the
    /// card see it at one address.
    vmm: Option<(u64, usize)>,
}

// SAFETY: the block is owned by the state and freed once, on drop.
unsafe impl Send for HostArena {}
unsafe impl Sync for HostArena {}

impl HostArena {
    fn new(len: usize) -> Res<Self> {
        let host = unsafe { cu::malloc_host(len, 0x01 | 0x02) }.map_err(|e| format!("mapped host memory of {len} bytes: {e:?}"))?;
        let mut dev: cs::CUdeviceptr = 0;
        // SAFETY: `host` came from cuMemHostAlloc with DEVICEMAP
        let rc = unsafe { cs::cuMemHostGetDevicePointer_v2(&mut dev, host, 0) };
        if rc != cs::cudaError_enum::CUDA_SUCCESS || dev == 0 {
            let _ = unsafe { cu::free_host(host) };
            return Err(format!("mapped host memory: no device address ({rc:?})"));
        }
        Ok(Self { host, dev, len, vmm: None })
    }

    /// Host memory from the driver's VMM allocations (`cuMemCreate` at a host
    /// location), mapped for this context's card and for the host at one
    /// address. A container's limit may not count it where it counts
    /// `cuMemHostAlloc`'s pages (`host_kind`).
    fn new_vmm(len: usize) -> Res<Self> {
        use cs::cudaError_enum::CUDA_SUCCESS as OK;
        let ck = |rc: cs::CUresult, what: &str| if rc == OK { Ok(()) } else { Err(format!("VMM host memory of {len} bytes: {what} ({rc:?})")) };
        // SAFETY: plain-data structs of the driver API, zero a valid default
        let mut prop: cs::CUmemAllocationProp = unsafe { std::mem::zeroed() };
        prop.type_ = cs::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type_ = cs::CUmemLocationType::CU_MEM_LOCATION_TYPE_HOST;
        prop.location.id = 0;
        let mut gran = 0usize;
        ck(unsafe { cs::cuMemGetAllocationGranularity(&mut gran, &prop, cs::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM) }, "granularity")?;
        let size = len.max(1).next_multiple_of(gran.max(4096));
        let mut h: cs::CUmemGenericAllocationHandle = 0;
        ck(unsafe { cs::cuMemCreate(&mut h, size, &prop, 0) }, "create")?;
        let mut va: cs::CUdeviceptr = 0;
        if let Err(e) = ck(unsafe { cs::cuMemAddressReserve(&mut va, size, 0, 0, 0) }, "address") {
            unsafe { cs::cuMemRelease(h) };
            return Err(e);
        }
        let undo = |mapped: bool| unsafe {
            if mapped {
                cs::cuMemUnmap(va, size);
            }
            cs::cuMemAddressFree(va, size);
            cs::cuMemRelease(h);
        };
        if let Err(e) = ck(unsafe { cs::cuMemMap(va, size, 0, h, 0) }, "map") {
            undo(false);
            return Err(e);
        }
        let mut card: cs::CUdevice = 0;
        if let Err(e) = ck(unsafe { cs::cuCtxGetDevice(&mut card) }, "device") {
            undo(true);
            return Err(e);
        }
        let desc = |type_, id| cs::CUmemAccessDesc { location: cs::CUmemLocation { type_, id }, flags: cs::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE };
        let acc = [desc(cs::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE, card), desc(cs::CUmemLocationType::CU_MEM_LOCATION_TYPE_HOST, 0)];
        if let Err(e) = ck(unsafe { cs::cuMemSetAccess(va, size, acc.as_ptr(), acc.len()) }, "access") {
            undo(true);
            return Err(e);
        }
        if let Ok(mut v) = VMM_BLOCKS.lock() {
            v.push((va as usize, size));
        }
        Ok(Self { host: va as *mut std::ffi::c_void, dev: va, len, vmm: Some((h, size)) })
    }

    /// A large block (the RAM tier, a plan's weights past the card): VMM host
    /// memory when the container's limit counts page-locked memory and not
    /// that, else `cuMemHostAlloc`.
    fn big(len: usize) -> Res<Self> {
        if host_kind() == HostKind::Vmm {
            match Self::new_vmm(len) {
                Ok(a) => return Ok(a),
                Err(e) => tracing::warn!("cuda hybrid: {e}; page-locked memory instead"),
            }
        }
        Self::new(len)
    }

    fn holds(&self, ptr: u64) -> bool {
        ptr >= self.dev && ptr < self.dev + self.len as u64
    }

    /// An initialized range with no concurrent writes (including DMA).
    fn host_read(&self, off: usize, len: usize) -> Option<&[u8]> {
        // SAFETY: readers of a raw tier share immutable expert payloads.
        (off.checked_add(len)? <= self.len).then(|| unsafe { std::slice::from_raw_parts((self.host as *const u8).add(off), len) })
    }

    /// The block's host side, `[off, off + len)` (callers keep ranges apart).
    #[allow(clippy::mut_from_ref)]
    fn host_mut(&self, off: usize, len: usize) -> Option<&mut [u8]> {
        // SAFETY: inside the allocation; the tier hands each range to one writer
        (off + len <= self.len).then(|| unsafe { std::slice::from_raw_parts_mut((self.host as *mut u8).add(off), len) })
    }
}

/// Dense gate/up pairs past the card's memory (a 12 GB card under a 30B file and its drafter): they wait in page-locked
/// host memory and take turns in a few card slots, the next ones copied on a stream of their own while the layers before
/// them run. An RTX 3060 copies Muse Glimmer's 2-bit pair (71 MiB) in 3.1 ms, about what the layers between two of them
/// take; read by the kernels where it lay, the same memory came over the bus at 10 GB/s with the card waiting.
/// `CMF_HYB_DENSE_SLOT=<slots>` (0: they are read that way).
pub(super) struct PairSlot {
    stream: cs::CUstream,
    slots: Vec<TurnSlot>,
    host: HostArena,
    /// By turn: the pair's key in `pairs`, its place in `host` and its bytes. Turn `k` is slot `k % slots`'.
    pairs: Vec<((u64, usize, usize), usize, usize)>,
    /// The processor takes the last channels of every pair here.
    part: Option<hostpart::HostPart>,
    /// By turn: those channels for the prompt path, their place in `host` and bytes. They go into the pair's slot after
    /// the first ones.
    tails: Vec<(DevMat, usize, usize)>,
}

struct TurnSlot {
    buf: Buf,
    /// The slot's last copy has landed; its last reader is through.
    ready: cs::CUevent,
    free: cs::CUevent,
    /// The turn whose copy was queued last.
    cur: std::sync::atomic::AtomicUsize,
}

// SAFETY: driven under the state's lock; the handles are the context's.
unsafe impl Send for PairSlot {}
unsafe impl Sync for PairSlot {}

/// A gate/up pair that takes turns: its layer, its bytes, and of its channels those the card runs with their bytes
/// (all of them, or the processor takes the rest: `hostpart`).
#[derive(Clone, Copy)]
struct Turned {
    li: usize,
    whole: usize,
    on: usize,
    bytes: usize,
}

/// Slots of a plan's pairs past the card.
fn dense_slots() -> usize {
    std::env::var("CMF_HYB_DENSE_SLOT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2)
}

impl PairSlot {
    fn new(slots: usize, bytes: usize, host: usize) -> Res<Self> {
        let mut s = Self { stream: std::ptr::null_mut(), slots: Vec::new(), host: HostArena::big(host)?, pairs: Vec::new(), part: None, tails: Vec::new() };
        // SAFETY: plain handle creation in the current context (stream: non-blocking; events: no timing)
        unsafe {
            curesult(cs::cuStreamCreate(&mut s.stream, 1), "a stream for the pairs past the card")?;
            for _ in 0..slots {
                let (mut ready, mut free) = (std::ptr::null_mut(), std::ptr::null_mut());
                let buf = Buf::direct(bytes)?;
                curesult(cs::cuEventCreate(&mut ready, 2), "event")?;
                curesult(cs::cuEventCreate(&mut free, 2), "event")?;
                s.slots.push(TurnSlot { buf, ready, free, cur: std::sync::atomic::AtomicUsize::new(usize::MAX) });
            }
        }
        Ok(s)
    }

    fn turn(&self, key: &(u64, usize, usize)) -> Option<usize> {
        self.pairs.iter().position(|p| p.0 == *key)
    }

    fn slot(&self, k: usize) -> &TurnSlot {
        &self.slots[k % self.slots.len()]
    }

    fn fetch(&self, k: usize) -> Res<()> {
        let ((_, off, bytes), s) = (self.pairs[k], self.slot(k));
        self.copy(s, off, bytes)?;
        s.cur.store(k, Ordering::Relaxed);
        Ok(())
    }

    fn copy(&self, s: &TurnSlot, off: usize, bytes: usize) -> Res<()> {
        s.cur.store(usize::MAX, Ordering::Relaxed);
        // SAFETY: both ranges are live, `bytes` long; the slot's readers so far are through at `free`
        unsafe {
            curesult(cs::cuStreamWaitEvent(self.stream, s.free, 0), "wait for the slot")?;
            curesult(cs::cuMemcpyHtoDAsync_v2(s.buf.ptr, self.host.host.cast::<u8>().add(off).cast(), bytes, self.stream), "a pair to its slot")?;
            curesult(cs::cuEventRecord(s.ready, self.stream), "event")
        }
    }

    /// Pair `k`'s first channels are through: the launches after this read its last ones in the slot.
    fn take_tail(&self, c: &Ctx, k: usize) -> Res<&DevMat> {
        let ((m, off, bytes), s) = (&self.tails[k], self.slot(k));
        c.record_event(s.free)?;
        self.copy(s, *off, *bytes)?;
        c.wait_event(s.ready)?;
        Ok(m)
    }

    /// The launches after this on the main stream read pair `k` in its slot.
    fn take(&self, c: &Ctx, k: usize) -> Res<()> {
        let s = self.slot(k);
        if s.cur.load(Ordering::Relaxed) != k {
            c.record_event(s.free)?;
            self.fetch(k)?;
        }
        c.wait_event(s.ready)
    }

    /// Pair `k`'s launches are queued: the copy of the slot's next pair (of the next pass, past the last) waits for them.
    fn give(&self, c: &Ctx, k: usize) -> Res<()> {
        let n = self.slots.len();
        c.record_event(self.slot(k).free)?;
        if HOLD.with(|h| h.get()) {
            return Ok(());
        }
        let next = if k + n < self.pairs.len() { k + n } else { k % n };
        if next != k { self.fetch(next) } else { Ok(()) }
    }
}

impl Drop for PairSlot {
    fn drop(&mut self) {
        // SAFETY: the handles are this struct's own
        unsafe {
            if !self.stream.is_null() {
                let _ = cs::cuStreamSynchronize(self.stream);
                let _ = cs::cuStreamDestroy_v2(self.stream);
            }
            for s in &self.slots {
                let _ = cs::cuEventDestroy_v2(s.ready);
                let _ = cs::cuEventDestroy_v2(s.free);
            }
        }
    }
}

/// The card memory a plan leaves to the K/V mirrors, the rows, cuBLAS and the
/// repack's staging: an eighth of the card, at least 1 and at most 3 GiB
/// (`CMF_HYB_RESERVE_MB`). A fixed 3 GiB left an 8 GB card 4.7 GB for weights
/// and slots: Apex-35B q4tp decoded at 34.3 tokens/s there, Vulkan 63.9 (its
/// budget is the card's weights, about nine tenths of it).
/// The K/V mirrors of a stack's DSA layers at their bound: the mirror stops
/// at `topk` rows (past them the indexer selects, `admit`), sized to that at
/// once as a hint sizes a mirror, f16 K and V `nh` heads `rope + nope` wide.
/// The plan's reserve holds them beside the slots: GLM-5.3's 11 take 1.7 GB,
/// and on an A40 the slots filled its prompt fell to the host at row 1536 (the
/// mirrors' growth) or 512 (the prompt path's scratch beside them).
fn dsa_mirror_bytes(layers: &[GraphLayer]) -> usize {
    layers
        .iter()
        .map(|l| match &l.attn {
            GraphAttn::Mla { nh, rope, nope, dsa: Some(d), .. } => (d.topk + (d.topk / 8).max(256)) * nh * (rope + nope) * 4,
            GraphAttn::Mla { nh, rope, nope, hy: Some(crate::gpu::GraphMlaHy { indexer: Some(ix), .. }), .. } => {
                let topk = ix.group_topk * ix.ratio;
                (topk + (topk / 8).max(256)) * nh * (rope + nope) * 4
            }
            _ => 0,
        })
        .sum()
}

/// The mirrors of a stack's block-routed layers (Maxwell) at `rows`
/// positions, with a mirror's slack: f16 keys and values of every KV group
/// and the f16 index key, a row a position. Every position stays on the
/// card (100 KB a token over 45 layers), so the plan's reserve holds the
/// context's rows beside the slots: at the plain eighth of the card a 24 GB
/// card filled with the experts sent a prompt of a few thousand tokens to
/// the host.
fn route_mirror_bytes(layers: &[GraphLayer], rows: usize) -> usize {
    let rows = rows + (rows / 8).max(256);
    layers
        .iter()
        .map(|l| match &l.attn {
            GraphAttn::Full { geom: Some(g), .. } if g.route.is_some() => rows * (2 * g.nkv * g.hd + g.hd) * 2,
            _ => 0,
        })
        .sum()
}

/// Whether the sliding layers of a model's plan keep only their window of K/V
/// rows on the card (`AttnL::win_mirror`): measured for Aion's 21 window
/// layers, and for Flint's 35 (window 513), whose whole history took 71 % of
/// the K/V for rows no query reads. Muse Glimmer's 39 (window 2048) beside 13
/// full ones.
fn win_mirror_arch(model: &CmfModel) -> bool {
    matches!(model.header.arch.arch_name.as_str(), "aion_instruct" | "flint" | "muse_glimmer")
}

/// The K/V mirrors of a plain stack (full attention layers without a block
/// route, beside fixed-state mixers): (bytes a position with a full layer's
/// growth slack of an eighth, bytes of the sliding layers whose mirror keeps
/// its window and a prompt chunk). f16 keys and values. None for a stack with
/// MLA or block-routed layers, whose mirrors the plan counts by themselves.
fn plain_mirror_bytes(layers: &[GraphLayer], nkv: usize, hd: usize, win: bool) -> Option<(usize, usize)> {
    let (mut per, mut fixed) = (0usize, 0usize);
    for l in layers {
        match &l.attn {
            GraphAttn::Full { geom, .. } => {
                if geom.as_ref().is_some_and(|g| g.route.is_some()) {
                    return None;
                }
                let (lnkv, lhd) = geom.as_ref().map_or((nkv, hd), |g| (g.nkv, g.hd));
                let row = 2 * lnkv * lhd * 2;
                match geom.as_ref().and_then(|g| g.window).filter(|&w| win && w > 0) {
                    Some(w) => fixed += (w + 512) * row,
                    None => per += row + row / 8,
                }
            }
            GraphAttn::Mla { .. } => return None,
            _ => {}
        }
    }
    Some((per, fixed))
}

/// Positions the card must hold beside every weight before a plain stack's
/// plan keeps them all there instead of spilling routed experts to the host.
const WEIGHTS_FIRST_ROWS: usize = 8192;

fn card_reserve() -> usize {
    if let Some(mb) = std::env::var("CMF_HYB_RESERVE_MB").ok().and_then(|v| v.parse::<usize>().ok()) {
        return mb << 20;
    }
    if crate::gpu::tight_card() {
        // (`tight_reserve` by the rows, where the stack's mirrors can be counted)
        return 360 << 20;
    }
    (super::card_total() / 8).clamp(1 << 30, 3 << 30)
}

/// Bytes still needed outside the hybrid arena for the vocabulary head:
/// (device allocation, charge at State::mat's weight-budget gate). A prompt
/// without logits must leave room for the token plan's head as well.
fn head_room(model: &CmfModel, st: &State, lm: Option<usize>, q8_tc: bool) -> (usize, u64) {
    use cortiq_core::TensorDtype as D;
    let Some(i) = lm.or_else(|| ["lm_head.weight", "model.embed_tokens.weight"].iter().find_map(|n| model.tensor_index(n))) else {
        return (0, 0);
    };
    let Some(e) = model.tensors.get(i) else { return (0, 0) };
    let key = (model.uid(), i);
    match (e.dtype, e.shape.as_slice()) {
        (D::Q8_2f | D::Q8Row, &[r, c]) if !q8_tc => {
            // Head::Dense uses State::mats, not the tensor-core tile cache.
            // dev_mat allocates the full rows, both f32 scale planes and
            // three Buf::from_slice pads, but charges the CMF payload.
            if st.mats.contains_key(&key) {
                (0, 0)
            } else {
                (r * c + 4 * (r + c) + 3 * 64, e.nbytes)
            }
        }
        _ if lm.is_some() || st.hyb.mats.contains_key(&key) => (0, 0),
        (D::Q8_2f | D::Q8Row, &[r, c]) => (i8_layout(r, c, 1).2, 0),
        _ => (model.entry_bytes(e).len() * 11 / 10, 0),
    }
}

/// The physical reserve already includes the later head. Independently,
/// State::mat checks resident file bytes against vram_budget, whose default
/// reserve (2 GiB) can exceed card_reserve on small cards. Honor both, not
/// their sum. A plan with no pending dense head keeps the old slot count.
fn stream_room(free: usize, keep: usize, held: u64, budget: u64, later_head: u64) -> usize {
    let room = free.saturating_sub(keep);
    if later_head == 0 {
        return room;
    }
    let allowed = budget.saturating_sub(held).saturating_sub(later_head);
    room.min(usize::try_from(allowed).unwrap_or(usize::MAX))
}

/// Use the part of the flat reserve above a GiB of working space for
/// media first. Count only the excess against the expert arena. Warm
/// audio/TTS caches have already reduced the driver's free-byte figure.
fn omni_extra(flat: usize, missing: usize) -> usize {
    missing.saturating_sub(flat.saturating_sub(1 << 30))
}

/// Camera rows accumulate for the whole call. The first GiB of working
/// space covers a short context; fixed expert slots must leave room for
/// the mirrors and the two prompt buffers to grow beyond it. As in big(),
/// scores are f32, probabilities f16, and a pass never splits below 64.
fn omni_context_growth(rows: usize, per: usize, nh: usize, block: usize, cached: (usize, usize)) -> usize {
    let scores = |n: usize| {
        let row = n * nh * 4;
        row.saturating_mul(block).min(400 << 20).max(row * block.min(64))
    };
    let base = scores(WEIGHTS_FIRST_ROWS);
    let peak = scores(rows);
    rows.saturating_sub(WEIGHTS_FIRST_ROWS) * per
        + peak.saturating_sub(base.max(cached.0))
        + (peak / 2).saturating_sub((base / 2).max(cached.1))
}

/// What the weights leave on a card short of room (`gpu::tight_card`) for `rows` positions: the K/V mirrors, the decode
/// attention's scores and partial sums, a prompt chunk's scratch (`TIGHT_CHUNK` rows: a fixed part and its scores) and
/// 96 MiB the driver rounds up (the mirrors: 84 of Muse Glimmer's) or keeps (it refuses 16 MiB with 65 free: 80 more
/// where the scratch leaves none of its own). A flat 360 MiB held 2 000 positions of Muse Glimmer's: past them the head found no place, and
/// the stack ran on the host at 2 tok/s.
fn tight_reserve((per, fixed): (usize, usize), rows: usize, nh: usize, hd: usize) -> usize {
    // (key rows a block of the decode attention: `book`)
    let (chunk, rb) = if int_rows() <= NMAX { (32 << 20, 256) } else { ((176 << 20) + rows * crate::gpu::TIGHT_CHUNK * nh * 3, 64) };
    fixed + rows * (per + NMAX * nh * 4 + NMAX * nh * hd * 4 / rb) + chunk + (96 << 20)
}

/// Positions such a plan leaves room for when a call reaches row `upto` (`hint`: the whole prompt's rows): 4096 and up in
/// steps of as many, an eighth to spare. A call past them builds the plan again (`turns_drop`).
fn tight_rows(model: &CmfModel, upto: usize, hint: usize) -> usize {
    let need = upto.max(hint);
    let named = if std::env::var("CMF_MAX_SEQ").is_ok() { crate::gpu::context_cap(model) } else { 0 };
    (need + need / 8).next_multiple_of(4096).max(4096).max(named)
}

/// The row whose K/V a call to row `upto` really holds: once every layer without a window of its own is a far field's
/// (`sealed`), none but the near rows stay on the card: the window, the sinks and the exact rows (`--o1 turbo`'s), with
/// room for a prompt chunk after them.
fn rows_kept(layers: &[GraphLayer], sealed: &[bool], upto: usize) -> usize {
    let mut far = false;
    for (l, &s) in layers.iter().zip(sealed) {
        if matches!(&l.attn, GraphAttn::Full { geom, .. } if geom.as_ref().is_none_or(|g| g.window.is_none())) {
            if !s {
                return upto;
            }
            far = true;
        }
    }
    if far { upto.min(2048 + crate::dory::EXACT_FIT_ROWS_CUDA + SEAL_ROWS) } else { upto }
}

/// The rotated queries a far field's seal reads (`super::QCAP`), of a prompt chunk that goes through the small path a
/// window at a time: one row in the stride, in one buffer for the chunk.
struct QTrace {
    layer: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    stride: usize,
    /// The chunk's first kept position.
    from: usize,
    floats: usize,
    buf: Buf,
}

impl QTrace {
    /// None: the layer's queries are not asked for, or the chunk (`b` rows from `pos0`) keeps none of them.
    fn new(pl: &HLayer, layer: usize, pos0: usize, b: usize) -> Res<Option<Self>> {
        let Mix::Attn(a) = &pl.mix else { return Ok(None) };
        let Some(stride) = super::QCAP.with(|q| q.borrow().as_ref().filter(|q| q.layers.contains(&layer)).map(|q| q.stride.max(1))) else { return Ok(None) };
        let from = pos0.next_multiple_of(stride);
        if from >= pos0 + b {
            return Ok(None);
        }
        let floats = (pos0 + b - from).div_ceil(stride) * a.nh * a.hd;
        Ok(Some(QTrace { layer, nh: a.nh, nkv: a.nkv, hd: a.hd, stride, from, floats, buf: Buf::new(floats * 4)? }))
    }

    /// The window of `n` rows from `pos` has just run: `qg` holds its queries.
    unsafe fn note(&self, c: &Ctx, qg: u64, pos: usize, n: usize) -> Res<()> {
        let first = pos.next_multiple_of(self.stride) - pos;
        if first >= n {
            return Ok(());
        }
        let rows = (n - first).div_ceil(self.stride);
        let to = self.buf.ptr + ((pos + first - self.from) / self.stride * self.nh * self.hd * 4) as u64;
        let (nh_i, nkv_i, hd_i, n_i, first_i, stride_i) = (self.nh as i32, self.nkv as i32, self.hd as i32, n as i32, first as i32, self.stride as i32);
        unsafe { c.launch(c.f.q_rows_strided, (rows as u32, 1), 256, 0, kargs!(qg, to, nh_i, nkv_i, hd_i, n_i, first_i, stride_i)) }
    }

    fn done(self) {
        super::QCAP.with(|q| {
            if let Some(q) = q.borrow_mut().as_mut() {
                q.bufs.push((self.layer, self.floats, self.buf));
            }
        });
    }
}

/// A model's weights off the card, but for the head (its launches and the drafter's hold it): their plan, with pairs
/// that take turns, left too few positions. False: the head lies in one block with them.
fn turns_drop(c: &Ctx, st: &mut State, model: &CmfModel) -> Res<bool> {
    let uid = model.uid();
    if !st.hyb.pair_slots.contains_key(&uid) {
        return Ok(false);
    }
    weights_drop(c, st, uid, ["lm_head.weight", "model.embed_tokens.weight"].iter().find_map(|n| model.tensor_index(n)))
}

/// Before a long prompt on a card short of room: the trunk's weights, its head and the drafter's (`beside`, whose block
/// the caller has let go) off the card, so the prompt is read as the first one was: through the prompt path, its buffers
/// in the place of the head and the drafter. False: the head is not there, so that place is free already.
pub(super) fn prompt_room(c: &Ctx, st: &mut State, trunk: &CmfModel, beside: u64) -> Res<bool> {
    let uid = trunk.uid();
    let head = ["lm_head.weight", "model.embed_tokens.weight"].iter().find_map(|n| trunk.tensor_index(n));
    if head.is_none_or(|h| !st.hyb.mats.contains_key(&(uid, h))) {
        return Ok(false);
    }
    weights_drop(c, st, uid, None)?;
    weights_drop(c, st, beside, None)
}

/// A model's matrices, pairs and plans off the card, but for the matrix `head`. False: that one lies in one block with
/// others, and nothing went.
fn weights_drop(c: &Ctx, st: &mut State, uid: u64, head: Option<usize>) -> Res<bool> {
    let holds = |a: &Buf, p: u64| p >= a.ptr && p < a.ptr + a.bytes as u64;
    let gone: Vec<u64> = st.hyb.mats.iter().filter(|(k, _)| k.0 == uid && Some(k.1) != head).map(|(_, m)| m.w.ptr).chain(st.hyb.pairs.iter().filter(|(k, _)| k.0 == uid).map(|(_, m)| m.w.ptr)).collect();
    let kept = head.and_then(|h| st.hyb.mats.get(&(uid, h))).map(|m| m.w.ptr);
    if kept.is_some_and(|h| st.hyb.arenas.iter().any(|a| holds(a, h) && gone.iter().any(|&p| holds(a, p)))) {
        return Ok(false);
    }
    c.sync()?;
    let slots = st.hyb.pair_slots.remove(&uid);
    let in_slot = |k: &(u64, usize, usize)| slots.as_ref().is_some_and(|s| s.turn(k).is_some());
    let held: u64 = st.hyb.mats.iter().filter(|(k, _)| k.0 == uid && Some(k.1) != head).map(|(_, m)| card_held(st, m.w.ptr, m.held)).sum::<u64>()
        + st.hyb.pairs.iter().filter(|(k, _)| k.0 == uid && !in_slot(k)).map(|(_, m)| card_held(st, m.w.ptr, m.held)).sum::<u64>()
        + slots.iter().flat_map(|s| &s.slots).map(|s| s.buf.bytes as u64).sum::<u64>();
    let h = &mut st.hyb;
    h.plans.retain(|k, _| k.0 != uid);
    h.rowsets.retain(|k, _| k.0 != uid || Some(k.1) == head);
    h.mats.retain(|k, _| k.0 != uid || Some(k.1) == head);
    h.pairs.retain(|k, _| k.0 != uid);
    h.arenas.retain(|a| !gone.iter().any(|&p| holds(a, p)));
    c.resident.fetch_sub(held.min(c.resident.load(Ordering::Relaxed)), Ordering::Relaxed);
    Ok(true)
}

/// Host memory a pinned overflow may take: the container's limit less what it
/// uses (cgroup v2 or v1), and the host's MemAvailable, the smaller. Pinned
/// pages count against the limit and cannot be reclaimed, so a spill past it
/// would end in the OOM killer instead of a declined plan.
fn host_room() -> usize {
    let read = |p: &str| std::fs::read_to_string(p).ok().and_then(|s| s.trim().parse::<u64>().ok());
    if host_kind() != HostKind::Counted {
        // the driver's blocks are not the container's pages
        let mut room = u64::MAX;
        if let Ok(mi) = std::fs::read_to_string("/proc/meminfo") {
            if let Some(kb) = mi.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<u64>().ok()) {
                room = kb << 10;
            }
        }
        return room.min(usize::MAX as u64) as usize;
    }
    // the file cache in the usage (the model's own mapped pages among it) gives way
    let cache = |p: &str, keys: &[&str]| -> u64 {
        std::fs::read_to_string(p)
            .ok()
            .and_then(|s| s.lines().find_map(|l| keys.iter().find_map(|k| l.strip_prefix(k).and_then(|v| v.trim().parse::<u64>().ok()))))
            .unwrap_or(0)
    };
    let mut room = u64::MAX;
    for (lim, used, stat, keys) in [
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.stat", &["file "][..]),
        (
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
            "/sys/fs/cgroup/memory/memory.stat",
            &["total_cache ", "cache "][..],
        ),
    ] {
        if let (Some(l), Some(u)) = (read(lim), read(used)) {
            if l < (1 << 60) {
                room = room.min(l.saturating_sub(u.saturating_sub(cache(stat, keys))));
            }
        }
    }
    if let Ok(mi) = std::fs::read_to_string("/proc/meminfo") {
        if let Some(kb) = mi.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<u64>().ok()) {
            room = room.min(kb << 10);
        }
    }
    room.min(usize::MAX as u64) as usize
}

/// The container's memory in use less its page cache (the active and inactive
/// file pages), when it has a limit (cgroup v2, else v1). A probe's charge
/// shows in it even when the container sits at its limit and the charge
/// evicts as much cache instead of growing the usage (an A40 pod after a
/// 68 GB file was read: +1 MB for 256 MB of page-locked memory, which then
/// took the RAM tier past the limit).
fn cgroup_usage() -> Option<u64> {
    let read = |p: &str| std::fs::read_to_string(p).ok();
    let num = |p: &str| read(p).and_then(|v| v.trim().parse::<u64>().ok());
    let field = |s: &Option<String>, k: &str| -> u64 {
        s.as_deref().and_then(|m| m.lines().find_map(|l| l.strip_prefix(k).and_then(|v| v.trim().parse::<u64>().ok()))).unwrap_or(0)
    };
    let (used, stat, keys) = if num("/sys/fs/cgroup/memory.max").is_some_and(|l| l < 1 << 60) {
        (num("/sys/fs/cgroup/memory.current")?, read("/sys/fs/cgroup/memory.stat"), ["active_file ", "inactive_file "])
    } else if num("/sys/fs/cgroup/memory/memory.limit_in_bytes").is_some_and(|l| l < 1 << 60) {
        (num("/sys/fs/cgroup/memory/memory.usage_in_bytes")?, read("/sys/fs/cgroup/memory/memory.stat"), ["total_active_file ", "total_inactive_file "])
    } else {
        return None;
    };
    Some(used.saturating_sub(keys.iter().map(|k| field(&stat, k)).sum::<u64>()))
}

/// Which host memory the container's limit leaves out, as it leaves out the
/// driver's GPU-visible system memory under Vulkan.
#[derive(Clone, Copy, PartialEq, Eq)]
enum HostKind {
    /// Both kinds count against it (or no container): `cuMemHostAlloc`
    /// within the limit's room.
    Counted,
    /// `cuMemHostAlloc`'s page-locked pages fall outside it.
    Pinned,
    /// Page-locked pages count, VMM host allocations (`cuMemCreate`) do not:
    /// the large blocks come from those.
    Vmm,
}

/// The container's usage growth for 256 MB of each kind, allocated and
/// written (under a quarter of it: outside the limit). Then the host's room
/// is MemAvailable, not the limit, and the RAM tier can hold every expert of
/// a file larger than the container: on an A40 pod's 46 GB container
/// `cuMemHostAlloc` counted (+256 MB) and VMM host memory did not (+1 MB).
/// `Counted` outside a container (the room is MemAvailable anyway) and
/// whenever a probe cannot run; `CMF_HYB_PINNED_PROBE=0` skips them. Measured
/// once.
fn host_kind() -> HostKind {
    static KIND: std::sync::OnceLock<HostKind> = std::sync::OnceLock::new();
    *KIND.get_or_init(|| {
        if std::env::var("CMF_HYB_PINNED_PROBE").as_deref() == Ok("0") {
            return HostKind::Counted;
        }
        if cgroup_usage().is_none() {
            return HostKind::Counted;
        }
        const PROBE: usize = 256 << 20;
        let grew = |make: fn(usize) -> Res<HostArena>| -> Option<u64> {
            let before = cgroup_usage()?;
            let a = make(PROBE).ok()?;
            let h = a.host_mut(0, PROBE)?;
            for p in h.chunks_mut(4096) {
                p[0] = 1;
            }
            let after = cgroup_usage()?;
            drop(a);
            Some(after.saturating_sub(before))
        };
        let out = |g: Option<u64>| g.is_some_and(|g| g < (PROBE as u64) / 4);
        let mb = |g: Option<u64>| g.map_or("-".to_string(), |g| format!("+{} MB", g >> 20));
        // the VMM block before the page-locked one: the latter's freed pages
        // may stay in the usage a while
        let vmm = grew(HostArena::new_vmm);
        let pinned = grew(HostArena::new);
        // VMM first: outside the limit, it is right whatever the page-locked
        // probe read
        let kind = if out(vmm) {
            HostKind::Vmm
        } else if out(pinned) {
            HostKind::Pinned
        } else {
            HostKind::Counted
        };
        tracing::info!(
            "cuda hybrid: for 256 MB the container's usage less its page cache grew {} (page-locked) and {} (VMM host memory): {}",
            mb(pinned),
            mb(vmm),
            match kind {
                HostKind::Counted => "the host tier stays within its limit",
                HostKind::Pinned => "page-locked memory falls outside its limit",
                HostKind::Vmm => "the RAM tier and the host arenas take VMM host memory, outside its limit",
            }
        );
        kind
    })
}

/// True when `ptr` lies inside one of the active build's peer-card expert arenas.
fn in_peer_arena(ptr: u64) -> bool {
    ARENA_PEERS.with(|v| v.borrow().iter().any(|&(p, cap, _)| p != 0 && ptr >= p && ptr < p + cap as u64))
}

/// Upload an f32 slice synchronously to either the current card (`htod`) or a P2P peer arena (`cuMemcpy`).
///
/// # Safety
/// `dst` must hold `size_of_val(data)` bytes.
unsafe fn put_f32_sync(dst: u64, data: &[f32]) -> Res<()> {
    if !in_peer_arena(dst) {
        return unsafe { super::htod(dst, data) };
    }
    let rc = unsafe { cs::cuMemcpy(dst, data.as_ptr() as u64, std::mem::size_of_val(data)) };
    if rc != cs::cudaError_enum::CUDA_SUCCESS {
        return Err(format!("copy into peer expert arena: {rc:?}"));
    }
    unsafe { cu::stream::synchronize(std::ptr::null_mut()).map_err(derr) }
}

/// A resident expert arena living on a P2P peer card (accessed over NVLink/PCIe P2P).
struct PeerArena {
    c: &'static Ctx,
    ptr: u64,
    bytes: usize,
}

impl PeerArena {
    fn new(c: &'static Ctx, bytes: usize) -> Res<Self> {
        let _on = super::CardGuard::enter(c);
        let b = Buf::new(bytes)?;
        let ptr = b.ptr;
        std::mem::forget(b);
        Ok(Self { c, ptr, bytes })
    }

    fn holds(&self, w: u64) -> bool {
        w >= self.ptr && w < self.ptr + self.bytes as u64
    }
}

impl Drop for PeerArena {
    fn drop(&mut self) {
        let _on = super::CardGuard::enter(self.c);
        unsafe {
            let _ = cu::free_sync(self.ptr);
        }
    }
}

/// The card memory a matrix takes: none when it lives in a plan's mapped
/// host arena or on a P2P peer card (the budget gates count the primary card).
fn card_held(st: &State, w: u64, held: u64) -> u64 {
    if st.hyb.host_arenas.iter().any(|h| h.holds(w)) || st.hyb.peer_arenas.iter().any(|p| p.holds(w)) {
        0
    } else {
        held
    }
}

impl Drop for HostArena {
    fn drop(&mut self) {
        match self.vmm {
            Some((h, size)) => unsafe {
                if let Ok(mut v) = VMM_BLOCKS.lock() {
                    v.retain(|&(a, _)| a != self.dev as usize);
                }
                cs::cuMemUnmap(self.dev, size);
                cs::cuMemAddressFree(self.dev, size);
                cs::cuMemRelease(h);
            },
            None => {
                let _ = unsafe { cu::free_host(self.host) };
            }
        }
    }
}

fn arena_take(a: &'static std::thread::LocalKey<std::cell::Cell<(u64, usize, usize)>>, bytes: usize) -> Option<Buf> {
    a.with(|a| {
        let (p, cap, used) = a.get();
        if p == 0 || used + bytes > cap {
            return None;
        }
        a.set((p, cap, used + bytes.next_multiple_of(256)));
        Some(Buf { ptr: p + used as u64, bytes, owned: false, slab: None })
    })
}

/// Offsets of the code and ladder planes in `mat_planes`.
fn plane_offsets(t_bytes: usize, cc_bytes: usize) -> (usize, usize) {
    let cc = t_bytes.next_multiple_of(256);
    (cc, (cc + cc_bytes).next_multiple_of(256))
}

/// The tiles' rung codes (five bits) are packed, ten bytes a group instead of a byte a row (hyb.cu `CC5`): 0.3 GB of a
/// 30B file and its drafter on a card that is short of room (`gpu::tight_card`; `CMF_HYB_CC5=0|1`), 3 % of GLM-5.4's
/// experts (`gpu::packed_codes`). One layout a process.
fn cc5() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_HYB_CC5").map_or_else(|_| crate::gpu::tight_card() || crate::gpu::packed_codes(), |v| v.trim() == "1"))
}

/// Bytes of a tile group's rung codes.
fn cc_bytes() -> usize {
    if cc5() { 10 } else { 16 }
}

/// The bytes `mat_planes` takes for a rows x cols q4tp matrix.
fn planes_bytes(rows: usize, cols: usize) -> usize {
    let tiles = rows.div_ceil(16) * (cols / 32);
    let (_, lad_at) = plane_offsets(tiles * 256, tiles * cc_bytes());
    (lad_at + rows * 8 + 64).next_multiple_of(256)
}

/// The bytes tensor `idx` of the file takes as card tiles of rows x cols (`fields`: the column fields of an int8 one).
fn laid_bytes(model: &CmfModel, idx: usize, rows: usize, cols: usize, fields: usize) -> usize {
    use cortiq_core::TensorDtype as D;
    match model.tensors.get(idx).map(|e| e.dtype) {
        Some(D::Q1) => q1_layout(rows, cols).1,
        Some(D::Q1T) => q1_layout_of(rows, cols, true).1,
        Some(D::Q2TiledP) => q2_bytes(rows, cols),
        Some(D::Q4Tiled) => low_layout(rows, cols, 10).1,
        Some(D::Q8_2f | D::Q8Row) => i8_layout(rows, cols, fields).2,
        _ => planes_bytes(rows, cols),
    }
}

/// Active parallel MoE execution state on a P2P peer card.
struct PeerGrouped {
    gu_a: u64,
    dn_a: u64,
    jmax: usize,
    xe: u64,
    xe_bytes: usize,
    src: u64,
    src_bytes: usize,
    xg0: u64,
    xg_sc: u64,
    xg_elems: usize,
    qq0: u64,
    qq1: u64,
    qq_bytes: usize,
    qq_h1: u64,
    qq_sc: u64,
    h1_elems: usize,
}

impl PeerGrouped {
    fn free_all(&mut self) {
        for p in [
            &mut self.gu_a, &mut self.dn_a,
            &mut self.xe, &mut self.src,
            &mut self.xg0, &mut self.xg_sc,
            &mut self.qq0, &mut self.qq1,
            &mut self.qq_h1, &mut self.qq_sc,
        ] {
            if *p != 0 {
                unsafe { let _ = cu::free_sync(*p); }
                *p = 0;
            }
        }
        self.jmax = 0;
        self.xe_bytes = 0;
        self.src_bytes = 0;
        self.xg_elems = 0;
        self.qq_bytes = 0;
        self.h1_elems = 0;
    }

    fn ensure(&mut self, jmax: usize, b: usize, nk: usize, ehid: usize, inter: usize, want_wmma: bool) -> Res<()> {
        let jbytes = jmax * std::mem::size_of::<HyJob>();
        if jmax > self.jmax {
            if self.gu_a != 0 { unsafe { let _ = cu::free_sync(self.gu_a); } }
            if self.dn_a != 0 { unsafe { let _ = cu::free_sync(self.dn_a); } }
            let ga = Buf::new(jbytes)?;
            let da = Buf::new(jbytes)?;
            self.gu_a = ga.ptr;
            self.dn_a = da.ptr;
            std::mem::forget(ga);
            std::mem::forget(da);
            self.jmax = jmax;
        }
        if want_wmma {
            let xeb = b * ehid * 4;
            if xeb > self.xe_bytes {
                if self.xe != 0 { unsafe { let _ = cu::free_sync(self.xe); } }
                let buf = Buf::new(xeb)?;
                self.xe = buf.ptr;
                std::mem::forget(buf);
                self.xe_bytes = xeb;
            }
            let srcb = nk * 4;
            if srcb > self.src_bytes {
                if self.src != 0 { unsafe { let _ = cu::free_sync(self.src); } }
                let buf = Buf::new(srcb)?;
                self.src = buf.ptr;
                std::mem::forget(buf);
                self.src_bytes = srcb;
            }
            let xge = nk * ehid;
            if xge > self.xg_elems {
                if self.xg0 != 0 { unsafe { let _ = cu::free_sync(self.xg0); } }
                if self.xg_sc != 0 { unsafe { let _ = cu::free_sync(self.xg_sc); } }
                let g0 = Buf::new(xge * 2)?;
                let gs = Buf::new((xge / 32).max(1) * 4)?;
                self.xg0 = g0.ptr;
                self.xg_sc = gs.ptr;
                std::mem::forget(g0);
                std::mem::forget(gs);
                self.xg_elems = xge;
            }
        }
        let qbytes = nk * inter * if want_wmma { 4 } else { 2 };
        if qbytes > self.qq_bytes {
            if self.qq0 != 0 { unsafe { let _ = cu::free_sync(self.qq0); } }
            if self.qq1 != 0 { unsafe { let _ = cu::free_sync(self.qq1); } }
            let q0 = Buf::new(qbytes)?;
            self.qq0 = q0.ptr;
            std::mem::forget(q0);
            if !want_wmma {
                let q1 = Buf::new(qbytes)?;
                self.qq1 = q1.ptr;
                std::mem::forget(q1);
            } else {
                self.qq1 = 0;
            }
            self.qq_bytes = qbytes;
        } else if !want_wmma && self.qq1 == 0 {
            let q1 = Buf::new(self.qq_bytes)?;
            self.qq1 = q1.ptr;
            std::mem::forget(q1);
        }
        if want_wmma {
            let elems = nk * inter;
            if elems > self.h1_elems {
                if self.qq_h1 != 0 { unsafe { let _ = cu::free_sync(self.qq_h1); } }
                if self.qq_sc != 0 { unsafe { let _ = cu::free_sync(self.qq_sc); } }
                let h1 = Buf::new(elems * 2)?;
                let sc = Buf::new((elems / 32).max(1) * 4)?;
                self.qq_h1 = h1.ptr;
                self.qq_sc = sc.ptr;
                std::mem::forget(h1);
                std::mem::forget(sc);
                self.h1_elems = elems;
            }
        }
        Ok(())
    }
}

struct PeerExec {
    pc: &'static Ctx,
    c0_ctx: cs::CUcontext,
    arena_lo: u64,
    arena_hi: u64,
    fx: Arc<HFuncs>,
    ev_go: cs::CUevent,
    ev_done: cs::CUevent,
    gu_a: u64,
    dn_a: u64,
    qq0: u64,
    qq1: u64,
    xp0: u64,
    xp1: u64,
    xp_bytes: usize,
    act_cnt: u64,
    grouped: std::sync::Mutex<PeerGrouped>,
}

unsafe impl Send for PeerExec {}
unsafe impl Sync for PeerExec {}

impl PeerExec {
    fn new(c0: &Ctx, pc: &'static Ctx, arena_lo: u64, arena_hi: u64, hpk: usize, hd: usize, smax: usize, qq_bytes: usize, xp_bytes: usize) -> Res<Self> {
        let mut ev_go: cs::CUevent = std::ptr::null_mut();
        let rc = unsafe { cs::cuEventCreate(&mut ev_go, cs::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
        if rc != cs::cudaError_enum::CUDA_SUCCESS {
            return Err(format!("peer ev_go create: {rc:?}"));
        }
        let res = (|| -> Res<(Arc<HFuncs>, cs::CUevent, u64, u64, u64, u64, u64, u64, u64)> {
            let _on = super::CardGuard::enter(pc);
            let fx = {
                let mut pst = pc.st.lock().unwrap();
                match pst.hyb.funcs.get(&(hpk, hd)) {
                    Some(f) => f.clone(),
                    None => {
                        let f = Arc::new(load_funcs(pc, hpk, hd)?);
                        pst.hyb.funcs.insert((hpk, hd), f.clone());
                        f
                    }
                }
            };
            let mut ev_done: cs::CUevent = std::ptr::null_mut();
            let rc = unsafe { cs::cuEventCreate(&mut ev_done, cs::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) };
            if rc != cs::cudaError_enum::CUDA_SUCCESS {
                return Err(format!("peer ev_done create: {rc:?}"));
            }
            let jbytes = smax * std::mem::size_of::<HyJob>();
            let gu = Buf::new(jbytes)?;
            let dn = Buf::new(jbytes)?;
            let q0 = Buf::new(qq_bytes)?;
            let q1 = Buf::new(qq_bytes)?;
            let x0 = Buf::new(xp_bytes)?;
            let x1 = Buf::new(xp_bytes)?;
            let ac = Buf::new(4)?;
            let (gu_p, dn_p, q0_p, q1_p, x0_p, x1_p, ac_p) = (gu.ptr, dn.ptr, q0.ptr, q1.ptr, x0.ptr, x1.ptr, ac.ptr);
            std::mem::forget(gu);
            std::mem::forget(dn);
            std::mem::forget(q0);
            std::mem::forget(q1);
            std::mem::forget(x0);
            std::mem::forget(x1);
            std::mem::forget(ac);
            Ok((fx, ev_done, gu_p, dn_p, q0_p, q1_p, x0_p, x1_p, ac_p))
        })();
        let (fx, ev_done, gu_a, dn_a, qq0, qq1, xp0, xp1, act_cnt) = match res {
            Ok(v) => v,
            Err(e) => {
                unsafe { let _ = cs::cuEventDestroy_v2(ev_go); }
                return Err(e);
            }
        };
        Ok(Self {
            pc,
            c0_ctx: c0.cuctx,
            arena_lo,
            arena_hi,
            fx,
            ev_go,
            ev_done,
            gu_a,
            dn_a,
            qq0,
            qq1,
            xp0,
            xp1,
            xp_bytes,
            act_cnt,
            grouped: std::sync::Mutex::new(PeerGrouped {
                gu_a: 0,
                dn_a: 0,
                jmax: 0,
                xe: 0,
                xe_bytes: 0,
                src: 0,
                src_bytes: 0,
                xg0: 0,
                xg_sc: 0,
                xg_elems: 0,
                qq0: 0,
                qq1: 0,
                qq_bytes: 0,
                qq_h1: 0,
                qq_sc: 0,
                h1_elems: 0,
            }),
        })
    }
}

impl Drop for PeerExec {
    fn drop(&mut self) {
        unsafe {
            if cu::ctx::set_current(self.c0_ctx).is_ok() {
                let _ = cs::cuEventDestroy_v2(self.ev_go);
            }
        }
        let _on = super::CardGuard::enter(self.pc);
        unsafe {
            let _ = cs::cuEventDestroy_v2(self.ev_done);
            for p in [self.gu_a, self.dn_a, self.qq0, self.qq1, self.xp0, self.xp1, self.act_cnt] {
                if p != 0 {
                    let _ = cu::free_sync(p);
                }
            }
        }
        if let Ok(mut g) = self.grouped.lock() {
            g.free_all();
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct HyFilterCard {
    dst_gu: u64,
    dst_dn: u64,
    arena_lo: u64,
    arena_hi: u64,
    qq0_new: u64,
    qq1_new: u64,
    dst_cnt: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct HyFilterPack {
    c: [HyFilterCard; 8],
}

fn moe_ks() -> usize {
    static K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("CMF_HYB_MOE_KS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&k| k == 8 || k == 16)
            .unwrap_or(if super::cc_major() == 7 { 8 } else { 16 })
    })
}

fn peer_exec_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_HYB_PEER_EXEC").as_deref() != Ok("0"))
}

fn moe_wmma_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("CMF_HYB_MOE_WMMA").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => super::cc_major() == 7,
    })
}

/// Closes the build's arenas (their memory stays with `st.hyb`).
struct ArenaEnd;

impl Drop for ArenaEnd {
    fn drop(&mut self) {
        ARENA.with(|x| x.set((0, 0, 0)));
        ARENA_HOST.with(|x| x.set((0, 0, 0)));
        ARENA_EXP_DEV.with(|x| x.set(usize::MAX));
        ARENA_EXP_INIT.with(|x| x.set(0));
        EXPERT_MAT.with(|x| x.set(false));
        ARENA_PEERS.with(|p| p.borrow_mut().clear());
        EXPERT_SLOT.with(|x| x.set(0));
        EXPERT_PIN.with(|x| x.set(None));
        STAGE.with(|x| x.set((0, 0, 0)));
    }
}

/// The layers of `list` (their pair's bytes beside) get their gate/up pair built in the slot and kept in host memory: every
/// job table that names one of them points into the slot (`PairSlot`).
fn pairs_to_host(c: &Ctx, st: &mut State, model: &Arc<CmfModel>, layers: &[GraphLayer], hidden: usize, slot: usize, list: &[Turned]) -> Res<()> {
    // the bytes of the channels the processor takes (none where they would not go into the slot)
    let rest = |p: &Turned| {
        let GraphFfn::Dense { gate, up, .. } = &layers[p.li].ffn else { return 0 };
        let inter = rows_of(model, gate).unwrap_or(0).min(rows_of(model, up).unwrap_or(0));
        let bytes = if p.on < inter { laid_bytes(model, gate.idx, 2 * (inter - p.on), hidden, 2) } else { 0 };
        if bytes <= p.bytes { bytes } else { 0 }
    };
    let mut s = PairSlot::new(dense_slots(), slot, list.iter().map(|p| p.bytes + rest(p)).sum())?;
    let (arena, host) = (ARENA.with(|x| x.get()), ARENA_HOST.with(|x| x.get()));
    let mut at = 0;
    for p @ &Turned { li, on, bytes, .. } in list {
        let GraphFfn::Dense { gate, up, .. } = &layers[li].ffn else { return Err("a slot for a layer without a dense pair".into()) };
        let held = c.resident.load(Ordering::Relaxed);
        ARENA_HOST.with(|x| x.set((0, 0, 0)));
        let to = s.slot(s.pairs.len()).buf.ptr;
        ARENA.with(|x| x.set((to, slot, 0)));
        let inter = rows_of(model, gate).ok_or("an FFN without its width")?;
        let m = if on < inter { pair_lead(c, st, model, gate, up, inter, on, hidden) } else { hmat_pair(c, st, model, gate, up, inter, hidden) };
        if on < inter && s.part.as_ref().map_or(on, |p| p.on) != on {
            return Err("pairs of different widths with the processor's part".into());
        }
        if on < inter && s.part.is_none() {
            s.part = Some(hostpart::HostPart::new(model, on, inter, hidden)?);
            tracing::info!("cuda hybrid: the processor takes {} of their {inter} channels", inter - on);
        }
        let laid = |m: &DevMat, at: usize, bytes: usize| -> Res<()> {
            if m.w.ptr != to {
                return Err("a gate/up pair past its slot".into());
            }
            c.sync()?;
            // SAFETY: `bytes` of the slot into the pair's own part of the host block
            curesult(unsafe { cs::cuMemcpyDtoH_v2(s.host.host.cast::<u8>().add(at).cast(), to, bytes) }, "a pair to host memory")
        };
        let mut tail = None;
        let done = m.and_then(|m| {
            laid(&m, at, bytes)?;
            let n = rest(p);
            if n > 0 {
                ARENA.with(|x| x.set((to, slot, 0)));
                let m = pair_tail(c, st, model, gate, up, inter, on, hidden)?;
                laid(&m, at + bytes, n)?;
                tail = Some((m, at + bytes, n));
            }
            Ok(())
        });
        ARENA.with(|x| x.set(arena));
        ARENA_HOST.with(|x| x.set(host));
        done?;
        // a slot counts once
        c.resident.store(held + if s.pairs.len() < s.slots.len() { slot as u64 } else { 0 }, Ordering::Relaxed);
        s.pairs.push(((model.uid(), gate.idx, up.idx), at, bytes));
        at += bytes;
        if let Some(t) = tail {
            at += t.2;
            s.tails.push(t);
        }
    }
    st.hyb.pair_slots.insert(model.uid(), Arc::new(s));
    Ok(())
}

/// One allocation for the matrices built while the guard lives: the driver rounds each of its own up to 2 MiB, and the
/// repack's staging leaves holes between them.
fn arena_open(st: &mut State, bytes: usize) -> Res<ArenaEnd> {
    let a = Buf::direct(bytes)?;
    ARENA.with(|x| x.set((a.ptr, bytes, 0)));
    st.hyb.arenas.push(a);
    Ok(ArenaEnd)
}

/// A plan build's arena is open: it was sized against the card's free memory
/// (the overflow in mapped host memory), so the per-matrix budget gates stand aside.
fn arena_active() -> bool {
    ARENA.with(|a| a.get().1 > 0) || ARENA_HOST.with(|a| a.get().1 > 0) || !ARENA_PEERS.with(|p| p.borrow().is_empty())
}

/// Pick the card (0 = Card 0, 1.. = peer) with the highest remaining expert capacity fraction
/// that can hold `need` bytes, breaking ties round-robin from `ei % k`.
fn pick_expert_card(ei: usize, need: usize) -> Option<usize> {
    let n_peers = ARENA_PEERS.with(|p| p.borrow().len());
    if n_peers == 0 {
        return None;
    }
    let k = 1 + n_peers;
    let start = ei % k;
    let mut best: Option<(usize, usize, usize)> = None; // (idx, rem, cap)
    for off in 0..k {
        let idx = (start + off) % k;
        let (rem, cap) = if idx == 0 {
            (ARENA_EXP_DEV.with(|x| x.get()), ARENA_EXP_INIT.with(|x| x.get()))
        } else {
            ARENA_PEERS.with(|p| {
                let peers = p.borrow();
                let (ptr, cap_p, used_p) = peers[idx - 1];
                if ptr != 0 { (cap_p.saturating_sub(used_p), cap_p) } else { (0, 0) }
            })
        };
        if cap == 0 || rem < need {
            continue;
        }
        let better = match best {
            None => true,
            Some((_, best_rem, best_cap)) => (rem as u128) * (best_cap as u128) > (best_rem as u128) * (cap as u128),
        };
        if better {
            best = Some((idx, rem, cap));
        }
    }
    best.map(|(idx, _, _)| idx)
}

fn arena_view(bytes: usize) -> Option<Buf> {
    let b = bytes.next_multiple_of(256);
    let expert = EXPERT_MAT.with(|e| e.get());
    if expert {
        let n_peers = ARENA_PEERS.with(|p| p.borrow().len());
        if n_peers > 0 {
            let k = 1 + n_peers;
            let pin = EXPERT_PIN.with(|x| x.get());
            let try_card = |idx: usize| -> Option<Buf> {
                if idx == 0 {
                    if ARENA_EXP_DEV.with(|x| x.get()) >= b {
                        if let Some(v) = arena_take(&ARENA, bytes) {
                            ARENA_EXP_DEV.with(|x| x.set(x.get().saturating_sub(b)));
                            return Some(v);
                        }
                    }
                    None
                } else {
                    ARENA_PEERS.with(|p| {
                        let mut peers = p.borrow_mut();
                        let (ptr, cap, used) = &mut peers[idx - 1];
                        if *ptr != 0 && *used + bytes <= *cap {
                            let prev = *used;
                            *used += b;
                            Some(Buf { ptr: *ptr + prev as u64, bytes, owned: false, slab: None })
                        } else {
                            None
                        }
                    })
                }
            };
            if let Some(idx) = pin {
                if let Some(v) = try_card(idx) {
                    return Some(v);
                }
            } else {
                let slot = EXPERT_SLOT.with(|x| x.get());
                if let Some(idx) = pick_expert_card(slot, b) {
                    if let Some(v) = try_card(idx) {
                        return Some(v);
                    }
                }
                let start = slot % k;
                for off in 0..k {
                    if let Some(v) = try_card((start + off) % k) {
                        return Some(v);
                    }
                }
            }
            return arena_take(&ARENA_HOST, bytes);
        }
    }
    if !expert || ARENA_EXP_DEV.with(|x| x.get()) >= b {
        if let Some(v) = arena_take(&ARENA, bytes) {
            if expert {
                ARENA_EXP_DEV.with(|x| x.set(x.get().saturating_sub(b)));
            }
            return Some(v);
        }
    }
    arena_take(&ARENA_HOST, bytes)
}

/// A repacked matrix's three planes (tiles, rung codes, ladders) in one
/// allocation (the plan's arena when it has room): the tiles hold it, the
/// other two are views into it.
fn mat_planes(t_bytes: usize, cc_bytes: usize, lad: &[f32]) -> Res<(Buf, Buf, Buf)> {
    let (cc_at, lad_at) = plane_offsets(t_bytes, cc_bytes);
    let lad_bytes = std::mem::size_of_val(lad) + 64;
    let all = match arena_view(lad_at + lad_bytes) {
        Some(v) => v,
        None => Buf::new(lad_at + lad_bytes)?,
    };
    let (cc, ld) = (all.view(cc_at, cc_bytes), all.view(lad_at, lad_bytes));
    unsafe { put_f32_sync(ld.ptr, lad) }?;
    Ok((all, cc, ld))
}

/// `repack_on_card` for the leading `rows` rows of one q4tp payload, its
/// three sections given apart (nibbles, ladders, codes of those rows), so
/// they go to the card straight from the file's pages.
fn repack_rows_on_card(c: &Ctx, fx: &HFuncs, nib: &[u8], params: &[u8], codes: &[u8], stride: usize, rows: usize, cols: usize) -> Res<(Buf, Buf, Buf)> {
    use cortiq_core::quant::{GROUP_SIZE, f16_to_f32};
    let gpr = cols / GROUP_SIZE;
    if cols % GROUP_SIZE != 0 || nib.len() < rows * gpr * 16 || params.len() < rows * 4 || codes.len() < rows * stride {
        return Err("repack: q4tp sections shorter than their rows".into());
    }
    let mut lad = vec![0f32; rows * 2];
    for r in 0..rows {
        let p = &params[r * 4..r * 4 + 4];
        lad[r * 2] = f16_to_f32(u16::from_le_bytes([p[0], p[1]]));
        lad[r * 2 + 1] = f16_to_f32(u16::from_le_bytes([p[2], p[3]]));
    }
    let (na, ca) = (Buf::from_slice(&nib[..rows * gpr * 16])?, Buf::from_slice(&codes[..rows * stride])?);
    let ntile = rows.div_ceil(16);
    let (t, cc, ld) = mat_planes(ntile * gpr * 64 * 4, ntile * gpr * cc_bytes(), &lad)?;
    let (stride_i, pair_i, rows_i, cols_i) = (stride as i32, 0i32, rows as i32, cols as i32);
    let threads = (ntile * gpr * 32) as u64;
    unsafe {
        c.launch(fx.repack, (threads.div_ceil(256) as u32, 1), 256, 0, kargs!(na.ptr, ca.ptr, na.ptr, ca.ptr, stride_i, pair_i, t.ptr, cc.ptr, rows_i, cols_i))?;
    }
    c.sync()?;
    Ok((t, cc, ld))
}

/// A q8_2f / q8_row payload's planes: (int8 body, f16 row scales, f16
/// column field — none for q8_row).
fn q8_parts(dtype: cortiq_core::TensorDtype, bytes: &[u8], rows: usize, cols: usize) -> Res<(&[u8], &[u8], Option<&[u8]>)> {
    let body = rows * cols;
    let field = dtype == cortiq_core::TensorDtype::Q8_2f;
    if bytes.len() < body + rows * 2 + if field { cols * 2 } else { 0 } {
        return Err("q8 payload shorter than its planes".into());
    }
    Ok((&bytes[..body], &bytes[body..body + rows * 2], field.then(|| &bytes[body + rows * 2..body + rows * 2 + cols * 2])))
}

/// Where an int8-tile matrix's three parts sit in its one allocation:
/// (row scales at, column field at, bytes in all); `fields` column fields
/// (two: a q8_2f gate/up pair's, gate then up).
fn i8_layout(rows: usize, cols: usize, fields: usize) -> (usize, usize, usize) {
    let rs_at = (rows.div_ceil(16) * (cols / 32) * 512).next_multiple_of(256);
    let cf_at = (rs_at + rows * 4).next_multiple_of(256);
    (rs_at, cf_at, (cf_at + fields * cols * 4 + 64).next_multiple_of(256))
}

/// int8 matrices (one, or a gate/up pair laid out as `hy_repack` lays a
/// q4tp pair) as int8 tiles of the tensor-core kernel (kind 5,
/// `hy_repack8`): the bodies go to the card and are tiled there, the f16
/// row scales (pair rows mapped) and the column field as f32 beside them.
/// A q8_2f pair keeps both fields, gate then up (kind 15: a tile's up rows
/// read the input under the up field). (tiles, row scales, column fields
/// — none for q8_row) in one allocation.
fn repack8_on_card(c: &Ctx, fx: &HFuncs, srcs: &[(&[u8], &[u8], Option<&[u8]>)], rows: usize, cols: usize) -> Res<(Buf, Buf, Option<Buf>)> {
    use cortiq_core::quant::f16_to_f32;
    if cols % 32 != 0 || srcs.is_empty() || srcs.len() > 2 {
        return Err("repack: an int8 matrix (or a pair) 32 columns wide".into());
    }
    let pair = srcs.len() == 2;
    if pair && srcs[0].2.is_some() != srcs[1].2.is_some() {
        return Err("a gate/up pair of a q8_2f and a q8_row matrix".into());
    }
    let f16 = |b: &[u8], i: usize| f16_to_f32(u16::from_le_bytes([b[2 * i], b[2 * i + 1]]));
    let rs: Vec<f32> = (0..rows)
        .map(|r| if pair { f16(srcs[((r & 15) >= 8) as usize].1, (r >> 4) * 8 + (r & 7)) } else { f16(srcs[0].1, r) })
        .collect();
    let cf: Option<Vec<f32>> = srcs[0].2.map(|_| srcs.iter().flat_map(|s| (0..cols).map(|k| f16(s.2.unwrap(), k))).collect());
    let fields = cf.as_ref().map_or(1, |v| v.len() / cols);
    let (rs_at, cf_at, bytes) = i8_layout(rows, cols, fields);
    let all = match arena_view(bytes) {
        Some(v) => v,
        None => Buf::new(bytes)?,
    };
    let rsb = all.view(rs_at, rows * 4);
    unsafe { put_f32_sync(rsb.ptr, &rs) }?;
    let cfb = match &cf {
        Some(v) => {
            let b = all.view(cf_at, v.len() * 4);
            unsafe { put_f32_sync(b.ptr, v) }?;
            Some(b)
        }
        None => None,
    };
    // the bodies go up in pieces of whole tiles: a head of a gigabyte beside the
    // layers would not fit a 12 GB card twice
    let per = if pair { 8 } else { 16 };
    let tiles = ((16 << 20) / (16 * cols)).max(1);
    for t0 in (0..rows.div_ceil(16)).step_by(tiles) {
        let n = rows.min((t0 + tiles) * 16) - t0 * 16;
        let part = |b: &[u8]| {
            let (from, all) = (t0 * per * cols, b.len());
            staged(&b[from.min(all)..((t0 + tiles) * per * cols).min(all)])
        };
        let ba = part(srcs[0].0)?;
        let bb = if pair { Some(part(srcs[1].0)?) } else { None };
        let bb_p = bb.as_ref().map_or(ba.ptr, |b| b.ptr);
        let (pair_i, rows_i, cols_i) = (pair as i32, n as i32, cols as i32);
        let at = all.ptr + (t0 * (cols / 32) * 512) as u64;
        let threads = (n.div_ceil(16) * (cols / 32) * 32) as u64;
        unsafe {
            c.launch(fx.repack8, (threads.div_ceil(256) as u32, 1), 256, 0, kargs!(ba.ptr, bb_p, pair_i, at, rows_i, cols_i))?;
        }
        // the piece is freed here
        c.sync()?;
        stage_reset();
    }
    Ok((all, rsb, cfb))
}

/// Where a q1-tile matrix's scales sit in its one allocation: (scales at,
/// bytes in all). `ternary`: two-bit codes, 4 bytes a lane instead of 2.
fn q1_layout_of(rows: usize, cols: usize, ternary: bool) -> (usize, usize) {
    low_layout(rows, cols, if ternary { 2 } else { 3 })
}

/// A per-group-scale tile kind's sizes: (bytes a lane a group, bytes a
/// source group tile) — q1 (3), q1t (2), q4_tiled (10).
fn low_sizes(kind: u8) -> (usize, usize) {
    use cortiq_core::quant::{Q1_TILE, Q1T_TILE, Q4_TILE};
    match kind {
        2 => (4, Q1T_TILE),
        10 => (8, Q4_TILE),
        _ => (2, Q1_TILE),
    }
}

/// (scales at, bytes in all) of a per-group-scale tile matrix of `kind`.
fn low_layout(rows: usize, cols: usize, kind: u8) -> (usize, usize) {
    let tg = rows.div_ceil(16) * (cols / 32);
    let s_at = (tg * 32 * low_sizes(kind).0).next_multiple_of(256);
    (s_at, (s_at + tg * 32 + 64).next_multiple_of(256))
}

fn q1_layout(rows: usize, cols: usize) -> (usize, usize) {
    q1_layout_of(rows, cols, false)
}

/// A q1t payload's ternary tiles, `None` when it carries outlier rows (the
/// overlay after the tiles: `[u32 row_ptr[rows + 1]]` then the entries).
fn q1t_base(bytes: &[u8], rows: usize, cols: usize) -> Option<&[u8]> {
    let base = rows * (cols / 32) * cortiq_core::quant::Q1T_TILE;
    if bytes.len() < base {
        return None;
    }
    let rest = &bytes[base..];
    let clean = rest.len() <= (rows + 1) * 4 && rest.chunks_exact(4).all(|w| w == [0, 0, 0, 0]);
    clean.then_some(&bytes[..base])
}

/// q1 matrices (one, or a gate/up pair laid out as `hy_repack` lays a q4tp
/// pair) as q1 tiles of the tensor-core kernel (kind 3, `hy_repack1`): the
/// payloads go to the card and are tiled there. (tiles, scales) in one
/// allocation.
fn repack1_on_card(c: &Ctx, fx: &HFuncs, srcs: &[&[u8]], src_rows: usize, rows: usize, cols: usize) -> Res<(Buf, Buf)> {
    repack1x_on_card(c, fx, srcs, src_rows, rows, cols, 3)
}

/// `repack1_on_card` for a per-group-scale tile `kind`: q1 (3), q1t (2,
/// `hy_repack1t`; the payloads without their empty overlay) or q4_tiled (10,
/// `hy_repack4t`).
fn repack1x_on_card(c: &Ctx, fx: &HFuncs, srcs: &[&[u8]], src_rows: usize, rows: usize, cols: usize, kind: u8) -> Res<(Buf, Buf)> {
    if cols % 32 != 0 || srcs.is_empty() || srcs.len() > 2 {
        return Err("repack: a q1 matrix (or a pair) 32 columns wide".into());
    }
    let need = src_rows * (cols / 32) * low_sizes(kind).1;
    if srcs.iter().any(|b| b.len() < need) {
        return Err("q1 payload shorter than its tiles".into());
    }
    let (s_at, bytes) = low_layout(rows, cols, kind);
    let all = match arena_view(bytes) {
        Some(v) => v,
        None => Buf::new(bytes)?,
    };
    let tg = rows.div_ceil(16) * (cols / 32);
    let sv = all.view(s_at, tg * 32);
    let a = upload(&srcs[0][..need])?;
    let b = if srcs.len() == 2 { Some(upload(&srcs[1][..need])?) } else { None };
    let b_p = b.as_ref().map_or(a.ptr, |x| x.ptr);
    let (pair_i, rows_i, cols_i) = (b.is_some() as i32, rows as i32, cols as i32);
    let threads = (tg * 32) as u64;
    let f = match kind {
        2 => fx.repack1t,
        10 => fx.repack4t,
        _ => fx.repack1,
    };
    unsafe {
        c.launch(f, (threads.div_ceil(256) as u32, 1), 256, 0, kargs!(a.ptr, b_p, pair_i, all.ptr, sv.ptr, rows_i, cols_i))?;
    }
    // the payloads are freed on return
    c.sync()?;
    Ok((all, sv))
}

/// The bytes `repack2_on_card` takes for a rows x cols q2tp matrix.
pub(super) fn q2_bytes(rows: usize, cols: usize) -> usize {
    let tg = rows.div_ceil(16) * (cols / 32);
    let cc_at = (tg * 128).next_multiple_of(256);
    let lad_at = (cc_at + tg * cc_bytes()).next_multiple_of(256);
    (lad_at + rows * 8 + 64).next_multiple_of(256)
}

/// CPU byte-exact equivalent of `repack2_on_card` (`hy_repack2` + f16->f32 ladders).
/// Writes the packed `(T, Cc, lad)` planes directly into `dst[..q2_bytes(rows, cols)]`
/// and returns `(cc_at, lad_at, total_bytes)`.
pub(super) fn repack2_host_into(srcs: &[&[u8]], src_rows: usize, rows: usize, cols: usize, dst: &mut [u8]) -> Res<(usize, usize, usize)> {
    use cortiq_core::quant::{f16_to_f32, q2tp_sections};
    if cols % 32 != 0 || srcs.is_empty() || srcs.len() > 2 || cc5() {
        return Err("repack: a q2tp payload (or a pair) 32 columns wide, its codes a byte each".into());
    }
    let pair = srcs.len() == 2;
    let gpr = cols / 32;
    let (params_off, codes_off, stride) = q2tp_sections(src_rows, cols);
    if srcs.iter().any(|b| b.len() < codes_off + src_rows * stride) {
        return Err("q2tp payload shorter than its planes".into());
    }
    let ntile = rows.div_ceil(16);
    let tg = ntile * gpr;
    let cc_at = (tg * 128).next_multiple_of(256);
    let lad_at = (cc_at + tg * 16).next_multiple_of(256);
    let total = (lad_at + rows * 8 + 64).next_multiple_of(256);
    if dst.len() < total {
        return Err("repack2_host_into: destination slice smaller than q2_bytes".into());
    }
    let (t_bytes, rest) = dst.split_at_mut(cc_at);
    let (cc_bytes, lad_bytes) = rest.split_at_mut(lad_at - cc_at);
    let row_chunk_bytes = gpr * 8;

    for tile in 0..ntile {
        for g in 0..gpr {
            let tg_idx = tile * gpr + g;
            let t_off = tg_idx * 128;
            let cc_off = tg_idx * 16;
            for gid in 0..8 {
                let r_a = tile * 16 + gid;
                let r_b = r_a + 8;
                let load_u64 = |r: usize| -> u64 {
                    if r >= rows {
                        return 0;
                    }
                    let (i, sr) = if pair { (((r & 15) >= 8) as usize, (r >> 4) * 8 + (r & 7)) } else { (0, r) };
                    let off = sr * row_chunk_bytes + g * 8;
                    u64::from_le_bytes(srcs[i][off..off + 8].try_into().unwrap())
                };
                let va = load_u64(r_a);
                let vb = load_u64(r_b);
                for tig in 0..4 {
                    let mut w = 0u32;
                    for s in 0..2 {
                        for m in 0..4 {
                            let c = 16 * s + 8 * (m >> 1) + 2 * tig;
                            let v = if (m & 1) == 0 { va } else { vb };
                            let pair2 = ((v >> (2 * c)) & 0xF) as u32;
                            let lo = pair2 & 3;
                            let hi = (pair2 >> 2) & 3;
                            let reg = s * 4 + m;
                            w |= (lo << (2 * reg)) | (hi << (16 + 2 * reg));
                        }
                    }
                    let lane = gid * 4 + tig;
                    let w_off = t_off + lane * 4;
                    t_bytes[w_off..w_off + 4].copy_from_slice(&w.to_le_bytes());
                }
            }
            for lane in 0..16 {
                let r = tile * 16 + lane;
                let code = if r < rows {
                    let (i, sr) = if pair { (((r & 15) >= 8) as usize, (r >> 4) * 8 + (r & 7)) } else { (0, r) };
                    let cr = &srcs[i][codes_off + sr * stride..];
                    let bit = g * 5;
                    let b = bit >> 3;
                    let sh = bit & 7;
                    let mut v = cr[b] as u32;
                    if sh > 3 {
                        v |= (cr[b + 1] as u32) << 8;
                    }
                    ((v >> sh) & 31) as u8
                } else {
                    0
                };
                cc_bytes[cc_off + lane] = code;
            }
        }
    }
    for r in 0..rows {
        let (i, sr) = if pair { (((r & 15) >= 8) as usize, (r >> 4) * 8 + (r & 7)) } else { (0, r) };
        let p = &srcs[i][params_off + sr * 4..params_off + sr * 4 + 4];
        let l0 = f16_to_f32(u16::from_le_bytes([p[0], p[1]]));
        let l1 = f16_to_f32(u16::from_le_bytes([p[2], p[3]]));
        let lo = r * 8;
        lad_bytes[lo..lo + 4].copy_from_slice(&l0.to_le_bytes());
        lad_bytes[lo + 4..lo + 8].copy_from_slice(&l1.to_le_bytes());
    }
    Ok((cc_at, lad_at, total))
}

/// Pack a single Q2TiledP expert `(gate, up, down)` into `dst` (relative to base 0),
/// returning `(rel_gu_job, rel_dn_job, total_used_bytes)`.
pub(super) fn pack_q2_expert_into(model: &CmfModel, layer: &StreamLayer, e: usize, dst: &mut [u8]) -> Res<(HyJob, HyJob, usize)> {
    let (g, u, d) = layer.experts[e];
    let (ge, ue, de) = (
        model.tensors.get(g).ok_or("expert gate out of range")?,
        model.tensors.get(u).ok_or("expert up out of range")?,
        model.tensors.get(d).ok_or("expert down out of range")?,
    );
    if [ge.dtype, ue.dtype, de.dtype] != [cortiq_core::TensorDtype::Q2TiledP; 3] {
        return Err("pack_q2_expert_into: non-q2tp expert".into());
    }
    let (inter, cols) = (layer.inter, layer.hidden);
    let pair_bytes = q2_bytes(2 * inter, cols);
    let down_bytes = q2_bytes(cols, inter);
    let total = pair_bytes + down_bytes;
    if dst.len() < total {
        return Err("pack_q2_expert_into: destination overflow".into());
    }
    let (gb, ub, db) = (model.entry_bytes(ge), model.entry_bytes(ue), model.entry_bytes(de));
    let (gu_cc, gu_ld, _) = repack2_host_into(&[gb, ub], inter, 2 * inter, cols, &mut dst[..pair_bytes])?;
    let (dn_cc, dn_ld, _) = repack2_host_into(&[db], cols, cols, inter, &mut dst[pair_bytes..total])?;
    let gu = HyJob {
        w: 0,
        aux0: gu_cc as u64,
        aux1: gu_ld as u64,
        y: 0,
        res: 0,
        rows: (2 * inter) as i32,
        kind: 1 | 0x100 | layer.act.0,
        blk0: 0,
        ystride: 0,
        xoff: 0,
        nr: 0,
        lim: layer.act.1,
        pad: 0,
        ocf: 0,
    };
    let dn = HyJob {
        w: pair_bytes as u64,
        aux0: (pair_bytes + dn_cc) as u64,
        aux1: (pair_bytes + dn_ld) as u64,
        y: 0,
        res: 0,
        rows: cols as i32,
        kind: 1,
        blk0: 0,
        ystride: 0,
        xoff: 0,
        nr: 0,
        lim: 0.0,
        pad: 0,
        ocf: 0,
    };
    Ok((gu, dn, total))
}

/// A q2tp matrix (one payload, or a gate/up pair laid out as `hy_repack`
/// lays a q4tp pair) as q2tp tiles (`hy_repack2`): (tiles, rung codes, row
/// ladders) as `repack_on_card` gives them for q4tp.
fn repack2_on_card(c: &Ctx, fx: &HFuncs, srcs: &[&[u8]], src_rows: usize, rows: usize, cols: usize) -> Res<(Buf, Buf, Buf)> {
    use cortiq_core::quant::{f16_to_f32, q2tp_sections};
    if cols % 32 != 0 || srcs.is_empty() || srcs.len() > 2 {
        return Err("repack: a q2tp payload (or a pair) 32 columns wide".into());
    }
    let pair = srcs.len() == 2;
    let gpr = cols / 32;
    let (params_off, codes_off, stride) = q2tp_sections(src_rows, cols);
    if srcs.iter().any(|b| b.len() < codes_off + src_rows * stride) {
        return Err("q2tp payload shorter than its planes".into());
    }
    let map = |r: usize| -> (usize, usize) { if pair { (((r & 15) >= 8) as usize, (r >> 4) * 8 + (r & 7)) } else { (0, r) } };
    let mut lad = vec![0f32; rows * 2];
    for r in 0..rows {
        let (i, sr) = map(r);
        let p = &srcs[i][params_off + sr * 4..params_off + sr * 4 + 4];
        lad[r * 2] = f16_to_f32(u16::from_le_bytes([p[0], p[1]]));
        lad[r * 2 + 1] = f16_to_f32(u16::from_le_bytes([p[2], p[3]]));
    }
    let up = |b: &[u8]| -> Res<(Buf, Buf)> { Ok((staged(&b[..params_off])?, staged(&b[codes_off..codes_off + src_rows * stride])?)) };
    let (ca, ka) = up(srcs[0])?;
    let second = if pair { Some(up(srcs[1])?) } else { None };
    let (cb_p, kb_p) = second.as_ref().map_or((ca.ptr, ka.ptr), |(x, y)| (x.ptr, y.ptr));
    let ntile = rows.div_ceil(16);
    let (t, cc, ld) = mat_planes(ntile * gpr * 128, ntile * gpr * cc_bytes(), &lad)?;
    let (stride_i, pair_i, rows_i, cols_i) = (stride as i32, pair as i32, rows as i32, cols as i32);
    let threads = (ntile * gpr * 32) as u64;
    unsafe {
        c.launch(fx.repack2, (threads.div_ceil(256) as u32, 1), 256, 0, kargs!(ca.ptr, ka.ptr, cb_p, kb_p, stride_i, pair_i, t.ptr, cc.ptr, rows_i, cols_i))?;
    }
    c.sync()?;
    stage_reset();
    Ok((t, cc, ld))
}

/// Prism's activation boundary for a stack (`prism::forward`): each input
/// width's sign vector on the card, the FWHT block, the f16 cast.
struct PrismPlan {
    blk: usize,
    f16: bool,
    signs: Vec<(usize, Buf)>,
}

/// A stack's Prism plan: none without a Prism header (and then no Prism
/// weight); with one, every matrix an input site feeds must be in the
/// forward basis (the GDN gates a / b in none), the head too, since the
/// transform is made once at the site for all of them.
fn prism_plan(model: &CmfModel, layers: &[GraphLayer], lm: Option<(&GraphW, usize)>) -> Res<Option<PrismPlan>> {
    use crate::gpu::GraphPrismOp as P;
    let fwd = |w: &GraphW| w.prism == P::Forward;
    let none = |w: &GraphW| w.prism == P::None;
    let Some(cfg) = model.header.arch.prism_hadamard.as_ref() else {
        let mut any = lm.is_some_and(|(w, _)| !none(w));
        for l in layers {
            match &l.attn {
                GraphAttn::Gdn { qkv, z, out, .. } => any |= !none(qkv) || !none(z) || !none(out),
                GraphAttn::Full { wq, wk, wv, wo, .. } => any |= !none(wq) || !none(wk) || !none(wv) || !none(wo),
                _ => {}
            }
            if let GraphFfn::Dense { gate, up, down, .. } = &l.ffn {
                any |= !none(gate) || !none(up) || !none(down);
            }
        }
        return if any { Err("a Prism weight without a Prism header".into()) } else { Ok(None) };
    };
    let mixed = || -> Res<Option<PrismPlan>> { Err("a Prism stack whose matrices are not all in the forward basis".into()) };
    for l in layers {
        match &l.attn {
            GraphAttn::Gdn { qkv, z, a, b, out, .. } => {
                if !(fwd(qkv) && fwd(z) && fwd(out) && none(a) && none(b)) {
                    return mixed();
                }
            }
            GraphAttn::Full { wq, wk, wv, wo, head_gate, .. } => {
                if !(fwd(wq) && fwd(wk) && fwd(wv) && fwd(wo)) || head_gate.is_some() {
                    return mixed();
                }
            }
            _ => return Err("a Prism stack with a token mixer the transform is not wired for".into()),
        }
        match &l.ffn {
            GraphFfn::Dense { gate, up, down, .. } if fwd(gate) && fwd(up) && fwd(down) => {}
            _ => return mixed(),
        }
    }
    if lm.is_some_and(|(w, _)| !fwd(w)) {
        return mixed();
    }
    let blk = cfg.block_size;
    if blk == 0 || !blk.is_power_of_two() || blk > 4096 || cfg.widths.iter().any(|w| w % blk != 0) {
        return Err(format!("Prism block {blk} over widths {:?}", cfg.widths));
    }
    let mut signs = Vec::with_capacity(cfg.widths.len());
    let mut off = 0usize;
    for &w in &cfg.widths {
        let s = cfg.signs.get(off..off + w).ok_or("Prism signs shorter than their widths")?;
        signs.push((w, Buf::from_slice(s)?));
        off += w;
    }
    Ok(Some(PrismPlan { blk, f16: cfg.activation_f16, signs }))
}

impl PrismPlan {
    fn signs(&self, width: usize) -> Res<u64> {
        self.signs.iter().find(|(w, _)| *w == width).map(|(_, b)| b.ptr).ok_or_else(|| format!("a Prism input of width {width} without signs"))
    }
}

impl HPlan {
    /// Floats into `tab` (or the prompt path's copy) where table `local`'s
    /// rows of `n` positions start: the call's table first, then each other
    /// one at its own width (`plan_tab`'s order).
    fn tab_off(&self, local: usize, n: usize) -> usize {
        if local == 0 {
            return 0;
        }
        let before: usize = self.invf_local[..local - 1].iter().map(|(f, _)| f.len()).sum();
        n * 2 * (self.half + before)
    }
}

/// The Prism boundary on `n` rows of planes (`p0`, `p1`, `stride` a row) of
/// `width` columns, in place; nothing without a Prism plan.
unsafe fn prism_planes(c: &Ctx, plan: &HPlan, p0: u64, p1: u64, stride: usize, width: usize, n: usize) -> Res<()> {
    let Some(pr) = &plan.prism else { return Ok(()) };
    let s = pr.signs(width)?;
    let (st_i, blk_i, f_i) = (stride as i32, pr.blk as i32, pr.f16 as i32);
    unsafe { c.launch(plan.fx.prism_p, ((width / pr.blk) as u32, n as u32), 256, pr.blk * 4, kargs!(p0, p1, st_i, s, blk_i, f_i)) }
}

/// The Prism boundary on `n` f16 rows `src` (`stride` a row) into `dst`.
unsafe fn prism_rows(c: &Ctx, plan: &HPlan, src: u64, dst: u64, stride: usize, width: usize, n: usize) -> Res<()> {
    let Some(pr) = &plan.prism else { return Ok(()) };
    let s = pr.signs(width)?;
    let (st_i, blk_i, f_i) = (stride as i32, pr.blk as i32, pr.f16 as i32);
    unsafe { c.launch(plan.fx.prism_h, ((width / pr.blk) as u32, n as u32), 256, pr.blk * 4, kargs!(src, dst, st_i, s, blk_i, f_i)) }
}

/// Plan-build time spent repacking and uploading weights (ns).
static REPACK_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static UPLOAD_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HMAT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SETS_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the launches tuned for a window of a few rows run for `model`:
/// the switch `env` (`0|1`), by default Muse Glimmer, where they were measured.
fn few_rows(model: &CmfModel, env: &str) -> bool {
    match std::env::var(env).as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => model.arch().arch_name == "muse_glimmer",
    }
}

/// A graph weight resolved for this arm: q4tp repacked for the tensor-core
/// kernels (cached here, apart from the dense arm's layout), f32 as the
/// dense arm keeps it.
fn hmat(c: &Ctx, st: &mut State, model: &Arc<CmfModel>, gw: &GraphW, rows: usize, cols: usize) -> Res<Arc<DevMat>> {
    let t = std::time::Instant::now();
    let r = hmat_(c, st, model, gw, rows, cols);
    HMAT_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    r
}

fn hmat_(c: &Ctx, st: &mut State, model: &Arc<CmfModel>, gw: &GraphW, rows: usize, cols: usize) -> Res<Arc<DevMat>> {
    use cortiq_core::TensorDtype;
    if gw.kind == 4 {
        return st.mat(c, model, gw, rows, cols);
    }
    // the codec from the file (MoE experts come with a nominal kind)
    let dtype = model.tensors.get(gw.idx).map(|e| e.dtype);
    let q8 = matches!(dtype, Some(TensorDtype::Q8_2f | TensorDtype::Q8Row));
    let q1 = dtype == Some(TensorDtype::Q1);
    let q1t = dtype == Some(TensorDtype::Q1T);
    let q2 = dtype == Some(TensorDtype::Q2TiledP);
    let q4g = dtype == Some(TensorDtype::Q4Tiled);
    if dtype == Some(TensorDtype::BinaryLowRank) {
        return blr_mat(c, st, model, gw.idx, rows, cols);
    }
    if dtype != Some(TensorDtype::Q4TiledP) && !q8 && !q1 && !q1t && !q2 && !q4g {
        let name = model.tensors.get(gw.idx).map_or("?", |e| e.name.as_str());
        return Err(format!("weight codec {dtype:?} has no hybrid kernel ({name})"));
    }
    // a Prism matrix's input is transformed at its site (`prism_plan` checks
    // the stack); the affine correction is a q2tp codec's
    if gw.prism == crate::gpu::GraphPrismOp::InverseEmbedding || (gw.affine && dtype != Some(TensorDtype::Q2TiledP)) {
        return Err("an inverse-basis or affine weight outside a q2tp matrix".into());
    }
    let key = (model.uid(), gw.idx);
    if let Some(m) = st.hyb.mats.get(&key) {
        if m.rows == rows && m.cols == cols {
            return Ok(m.clone());
        }
    }
    let entry = model.tensors.get(gw.idx).ok_or("tensor index out of range")?;
    if entry.shape.first() != Some(&rows) || entry.shape.get(1) != Some(&cols) {
        return Err(format!("tensor {} is {:?}, the graph wants {rows}x{cols}", entry.name, entry.shape));
    }
    let bytes = model.entry_bytes(entry);
    let budget = super::vram_budget();
    let held = c.resident.load(Ordering::Relaxed);
    if !arena_active() && held + bytes.len() as u64 > budget {
        return Err(format!(
            "weights do not fit the card ({:.1} GB held, budget {:.1} GB)",
            held as f64 / 1e9,
            budget as f64 / 1e9
        ));
    }
    let t0 = std::time::Instant::now();
    let fx = st.hyb.funcs.values().next().cloned().ok_or("repack before the hybrid kernels")?;
    let m = one_dev(c, &fx, model, gw, rows, cols, None)?;
    REPACK_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    c.resident.fetch_add(card_held(st, m.w.ptr, m.held), Ordering::Relaxed);
    let m = Arc::new(m);
    st.hyb.mats.insert(key, m.clone());
    Ok(m)
}

/// One quantized matrix as its card layout from the file — no cache, no
/// budget gate (`hmat_` keeps it; the expert stream builds into a slot).
fn one_dev(c: &Ctx, fx: &HFuncs, model: &CmfModel, gw: &GraphW, rows: usize, cols: usize, raw: Option<&[u8]>) -> Res<DevMat> {
    use cortiq_core::TensorDtype;
    let entry = model.tensors.get(gw.idx).ok_or("tensor index out of range")?;
    let dtype = Some(entry.dtype);
    let q8 = matches!(dtype, Some(TensorDtype::Q8_2f | TensorDtype::Q8Row));
    let q1 = dtype == Some(TensorDtype::Q1);
    let q1t = dtype == Some(TensorDtype::Q1T);
    let q2 = dtype == Some(TensorDtype::Q2TiledP);
    let q4g = dtype == Some(TensorDtype::Q4Tiled);
    if dtype != Some(TensorDtype::Q4TiledP) && !q8 && !q1 && !q1t && !q2 && !q4g {
        return Err(format!("weight codec {dtype:?} has no hybrid kernel ({})", entry.name));
    }
    if entry.shape.first() != Some(&rows) || entry.shape.get(1) != Some(&cols) {
        return Err(format!("tensor {} is {:?}, the graph wants {rows}x{cols}", entry.name, entry.shape));
    }
    let bytes = raw.unwrap_or_else(|| model.entry_bytes(entry));
    let m = if q8 {
        let (w, rs, cf) = repack8_on_card(c, fx, &[q8_parts(entry.dtype, bytes, rows, cols)?], rows, cols)?;
        DevMat { kind: 5, rows, cols, held: w.bytes as u64, w: Arc::new(w), aux0: cf, aux1: Some(rs) }
    } else if q1 {
        let (w, s) = repack1_on_card(c, fx, &[bytes], rows, rows, cols)?;
        DevMat { kind: 3, rows, cols, held: w.bytes as u64, w: Arc::new(w), aux0: Some(s), aux1: None }
    } else if q4g {
        let (w, s) = repack1x_on_card(c, fx, &[bytes], rows, rows, cols, 10)?;
        DevMat { kind: 10, rows, cols, held: w.bytes as u64, w: Arc::new(w), aux0: Some(s), aux1: None }
    } else if q2 {
        let (w, cc, ld) = repack2_on_card(c, fx, &[bytes], rows, rows, cols)?;
        DevMat { kind: if gw.affine { 9 } else { 1 }, rows, cols, w: Arc::new(w), aux0: Some(cc), aux1: Some(ld), held: bytes.len() as u64 }
    } else if q1t {
        let base = q1t_base(bytes, rows, cols).ok_or_else(|| format!("{}: a q1t matrix with outlier rows", entry.name))?;
        let (w, s) = repack1x_on_card(c, fx, &[base], rows, rows, cols, 2)?;
        DevMat { kind: 2, rows, cols, held: w.bytes as u64, w: Arc::new(w), aux0: Some(s), aux1: None }
    } else {
        let (w, aux0, aux1) = repack_on_card(c, fx, &[bytes], rows, rows, cols)?;
        DevMat { kind: 6, rows, cols, w: Arc::new(w), aux0: Some(aux0), aux1: Some(aux1), held: bytes.len() as u64 }
    };
    Ok(m)
}

/// A `blr` (NVG) weight as its binary tile matrices (`BlrDev`) behind a
/// handle of kind 11.
fn blr_mat(c: &Ctx, st: &mut State, model: &Arc<CmfModel>, idx: usize, rows: usize, cols: usize) -> Res<Arc<DevMat>> {
    let key = (model.uid(), idx);
    if let Some(m) = st.hyb.mats.get(&key) {
        if m.rows == rows && m.cols == cols {
            return Ok(m.clone());
        }
    }
    let entry = model.tensors.get(idx).ok_or("tensor index out of range")?;
    if entry.shape.first() != Some(&rows) || entry.shape.get(1) != Some(&cols) {
        return Err(format!("blr tensor {} is {:?}, the graph wants {rows}x{cols}", entry.name, entry.shape));
    }
    let bytes = model.entry_bytes(entry);
    // the tiles take 1.5 bits a sign (a group's f16 scale)
    let held = c.resident.load(Ordering::Relaxed);
    if !arena_active() && held + (bytes.len() as u64) * 3 / 2 > super::vram_budget() {
        return Err("weights do not fit the card".into());
    }
    let t0 = std::time::Instant::now();
    let fx = st.hyb.funcs.values().next().cloned().ok_or("repack before the hybrid kernels")?;
    let (dev, held) = blr_dev(c, &fx, &[(bytes, &entry.shape)]).map_err(|e| format!("{}: {e}", entry.name))?;
    let m = Arc::new(blr_handle(dev, 11, rows, cols, held)?);
    REPACK_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    c.resident.fetch_add(held, Ordering::Relaxed);
    st.hyb.mats.insert(key, m.clone());
    Ok(m)
}

/// [`hmat`] where the kernels want a repacked codec (the tensor-core jobs of
/// a projection): an f32 working matrix — a soft skill blend's Σ wᵢ·Tᵢ,
/// materialized on the host — goes to the card once as q8_2f int8 tiles
/// (kind 5), the closest of this arm's codecs to the host's f32. Every other
/// weight is `hmat`'s.
fn hmat_q(c: &Ctx, st: &mut State, model: &Arc<CmfModel>, gw: &GraphW, rows: usize, cols: usize) -> Res<Arc<DevMat>> {
    if gw.kind != 4 {
        return hmat(c, st, model, gw, rows, cols);
    }
    f32_q8(c, st, &[gw.data], rows, cols)
}

/// One f32 matrix, or a gate/up pair of them (`rows` each), as q8_2f tiles
/// on the card: kind 5, a pair kind 15 laid out as `hmat_pair` lays one.
/// Cached by the slices' addresses and checked by a fingerprint of their
/// values (a freed working tensor's address can come back).
fn f32_q8(c: &Ctx, st: &mut State, mats: &[&[f32]], rows: usize, cols: usize) -> Res<Arc<DevMat>> {
    use cortiq_core::TensorDtype;
    if mats.iter().any(|m| m.len() != rows * cols) || cols % 32 != 0 {
        return Err(format!("an f32 weight of {} values, want {rows}x{cols} (32-column multiple)", mats[0].len()));
    }
    let key = (mats[0].as_ptr() as usize, mats.get(1).map_or(0, |m| m.as_ptr() as usize), rows * cols);
    let fp = mats.iter().fold(0u64, |a, m| a.rotate_left(7) ^ crate::gpu::fp_f32(m));
    if let Some((f, m)) = st.hyb.f32q.get(&key) {
        if *f == fp {
            return Ok(m.clone());
        }
    }
    let held = c.resident.load(Ordering::Relaxed);
    let need = (mats.len() * rows * (cols + 4) + cols * 4 * mats.len()) as u64;
    if !arena_active() && held + need > super::vram_budget() {
        return Err("weights do not fit the card".into());
    }
    let t0 = std::time::Instant::now();
    let fx = st.hyb.funcs.values().next().cloned().ok_or("repack before the hybrid kernels")?;
    let bytes: Vec<Vec<u8>> = mats
        .iter()
        .map(|m| match st.hyb.f32q_bytes.remove(&(m.as_ptr() as usize, m.len())) {
            Some(b) => b,
            None => cortiq_core::quant::encode_q8_2f(m, rows, cols),
        })
        .collect();
    let parts = bytes.iter().map(|b| q8_parts(TensorDtype::Q8_2f, b, rows, cols)).collect::<Res<Vec<_>>>()?;
    let all = rows * mats.len();
    let (w, rs, cf) = repack8_on_card(c, &fx, &parts, all, cols)?;
    let kind = if mats.len() == 2 && cf.is_some() { 15 } else { 5 };
    let m = Arc::new(DevMat { kind, rows: all, cols, held: w.bytes as u64, w: Arc::new(w), aux0: cf, aux1: Some(rs) });
    REPACK_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    c.resident.fetch_add(card_held(st, m.w.ptr, m.held), Ordering::Relaxed);
    st.hyb.f32q.insert(key, (fp, m.clone()));
    Ok(m)
}

/// The f32 working matrices of `layers` (a soft skill blend's projections)
/// that `f32_q8` will want, encoded to q8_2f on the host's cores at once
/// instead of one after another inside the build: 0.8B with every FFN and
/// attention projection blended spent about 3 s here on one core.
fn f32_q8_prepare(st: &mut State, layers: &[GraphLayer], hidden: usize) {
    fn add<'a>(want: &mut Vec<(&'a [f32], usize, usize)>, w: &GraphW<'a>, rows: usize, cols: usize) {
        if w.kind == 4 && rows > 0 && cols % 32 == 0 && w.data.len() == rows * cols && rows * cols >= 1 << 16 {
            want.push((w.data, rows, cols));
        }
    }
    // a payload lives one build: an address of a freed matrix can come back
    st.hyb.f32q_bytes.clear();
    let h = hidden.max(1);
    let mut want: Vec<(&[f32], usize, usize)> = Vec::new();
    for l in layers {
        if let GraphFfn::Dense { gate, up, down, .. } = &l.ffn {
            if gate.kind == 4 && gate.data.len() % h == 0 {
                let inter = gate.data.len() / h;
                add(&mut want, gate, inter, hidden);
                add(&mut want, up, inter, hidden);
                add(&mut want, down, hidden, inter);
            }
        }
        match &l.attn {
            GraphAttn::Full { wq, wk, wv, wo, .. } => {
                for w in [wq, wk, wv] {
                    add(&mut want, w, w.data.len() / h, hidden);
                }
                add(&mut want, wo, hidden, wo.data.len() / h);
            }
            GraphAttn::Gdn { qkv, z, out, .. } => {
                add(&mut want, qkv, qkv.data.len() / h, hidden);
                add(&mut want, z, z.data.len() / h, hidden);
                add(&mut want, out, hidden, out.data.len() / h);
            }
            _ => {}
        }
    }
    // already on the card (the prompt's plan and the tokens' share them)
    want.retain(|(d, rows, cols)| {
        let a = d.as_ptr() as usize;
        !st.hyb.f32q.iter().any(|((g, u, n), _)| (*g == a || *u == a) && *n == rows * cols)
    });
    if want.is_empty() {
        return;
    }
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 16);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: Vec<std::sync::Mutex<Option<Vec<u8>>>> = (0..want.len()).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|sc| {
        for _ in 0..threads.min(want.len()) {
            sc.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(d, rows, cols)) = want.get(i) else { break };
                    *out[i].lock().unwrap() = Some(cortiq_core::quant::encode_q8_2f(d, rows, cols));
                }
            });
        }
    });
    for ((d, ..), b) in want.iter().zip(out) {
        if let Some(b) = b.into_inner().unwrap() {
            st.hyb.f32q_bytes.insert((d.as_ptr() as usize, d.len()), b);
        }
    }
}

/// A dense FFN's gate and up as one repacked matrix of 2 inter rows, its
/// 16-row tiles 8 gate rows then the same 8 up rows: an mma tile holds a
/// row's gate and up in one lane, and the kernel's epilogue makes
/// silu(gate) * up there.
fn hmat_pair(c: &Ctx, st: &mut State, model: &Arc<CmfModel>, gw: &GraphW, uw: &GraphW, inter: usize, cols: usize) -> Res<Arc<DevMat>> {
    use cortiq_core::TensorDtype;
    // a soft skill blend's f32 working pair (`f32_q8`)
    match (gw.kind == 4, uw.kind == 4) {
        (true, true) => return f32_q8(c, st, &[gw.data, uw.data], inter, cols),
        (false, false) => {}
        _ => return Err("a gate/up pair of an f32 working matrix and a file weight".into()),
    }
    let dt = |w: &GraphW| model.tensors.get(w.idx).map(|e| e.dtype);
    let (dg, du) = (dt(gw), dt(uw));
    if dg == Some(TensorDtype::BinaryLowRank) && du == Some(TensorDtype::BinaryLowRank) {
        // both payloads' blocks and one interleaved U' (kind 12)
        let key = (model.uid(), gw.idx, uw.idx);
        if let Some(m) = st.hyb.pairs.get(&key) {
            return Ok(m.clone());
        }
        let ge = model.tensors.get(gw.idx).ok_or("tensor index out of range")?;
        let ue = model.tensors.get(uw.idx).ok_or("tensor index out of range")?;
        for e in [ge, ue] {
            if e.shape.first() != Some(&inter) || e.shape.get(1) != Some(&cols) {
                return Err(format!("tensor {} is {:?}, the pair wants {inter}x{cols}", e.name, e.shape));
            }
        }
        let (gb, ub) = (model.entry_bytes(ge), model.entry_bytes(ue));
        if !arena_active() && c.resident.load(Ordering::Relaxed) + (gb.len() + ub.len()) as u64 * 2 > super::vram_budget() {
            return Err("weights do not fit the card".into());
        }
        let t0 = std::time::Instant::now();
        let fx = st.hyb.funcs.values().next().cloned().ok_or("repack before the hybrid kernels")?;
        let (dev, held) = blr_dev(c, &fx, &[(gb, &ge.shape), (ub, &ue.shape)]).map_err(|e| format!("{} / {}: {e}", ge.name, ue.name))?;
        let m = Arc::new(blr_handle(dev, 12, 2 * inter, cols, held)?);
        REPACK_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        c.resident.fetch_add(held, Ordering::Relaxed);
        st.hyb.pairs.insert(key, m.clone());
        return Ok(m);
    }
    let key = (model.uid(), gw.idx, uw.idx);
    if let Some(m) = st.hyb.pairs.get(&key) {
        return Ok(m.clone());
    }
    let ge = model.tensors.get(gw.idx).ok_or("tensor index out of range")?;
    let ue = model.tensors.get(uw.idx).ok_or("tensor index out of range")?;
    let t0 = std::time::Instant::now();
    let (gb, ub) = (model.entry_bytes(ge), model.entry_bytes(ue));
    let held = c.resident.load(Ordering::Relaxed);
    if !arena_active() && held + (gb.len() + ub.len()) as u64 > super::vram_budget() {
        return Err("weights do not fit the card".into());
    }
    let fx = st.hyb.funcs.values().next().cloned().ok_or("repack before the hybrid kernels")?;
    let m = pair_dev(c, &fx, model, gw, uw, inter, cols, None)?;
    REPACK_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    c.resident.fetch_add(card_held(st, m.w.ptr, m.held), Ordering::Relaxed);
    let m = Arc::new(m);
    st.hyb.pairs.insert(key, m.clone());
    Ok(m)
}

/// The first `on` channels of a q4tp gate/up pair as `hmat_pair` would lay them.
fn pair_lead(c: &Ctx, st: &mut State, model: &Arc<CmfModel>, gw: &GraphW, uw: &GraphW, inter: usize, on: usize, cols: usize) -> Res<Arc<DevMat>> {
    let bytes = |w: &GraphW| model.tensors.get(w.idx).map(|e| model.entry_bytes(e)).ok_or("tensor index out of range");
    let (gb, ub) = (bytes(gw)?, bytes(uw)?);
    let fx = st.hyb.funcs.values().next().cloned().ok_or("repack before the hybrid kernels")?;
    let (w, aux0, aux1) = repack_on_card(c, &fx, &[gb, ub], inter, 2 * on, cols)?;
    let m = Arc::new(DevMat { kind: 6, rows: 2 * on, cols, w: Arc::new(w), aux0: Some(aux0), aux1: Some(aux1), held: ((gb.len() + ub.len()) as u64) * on as u64 / inter as u64 });
    st.hyb.pairs.insert((model.uid(), gw.idx, uw.idx), m.clone());
    Ok(m)
}

/// The channels after them, which the processor takes in a short window (`hostpart`): the prompt path's.
fn pair_tail(c: &Ctx, st: &State, model: &CmfModel, gw: &GraphW, uw: &GraphW, inter: usize, on: usize, cols: usize) -> Res<DevMat> {
    let bytes = |w: &GraphW| model.tensors.get(w.idx).map(|e| model.entry_bytes(e)).ok_or("tensor index out of range");
    let fx = st.hyb.funcs.values().next().cloned().ok_or("repack before the hybrid kernels")?;
    let rows = 2 * (inter - on);
    let (w, aux0, aux1) = repack_from_on_card(c, &fx, &[bytes(gw)?, bytes(uw)?], inter, on, rows, cols)?;
    Ok(DevMat { kind: 6, rows, cols, w: Arc::new(w), aux0: Some(aux0), aux1: Some(aux1), held: 0 })
}

/// A gate/up pair of one codec as its card layout, from the file's two
/// payloads — no cache, no budget gate: what `hmat_pair` keeps, and what the
/// expert stream (`ExpertStream`) builds into a slot.
fn pair_dev(c: &Ctx, fx: &HFuncs, model: &CmfModel, gw: &GraphW, uw: &GraphW, inter: usize, cols: usize, raw: Option<(&[u8], &[u8])>) -> Res<DevMat> {
    use cortiq_core::TensorDtype;
    use cortiq_core::quant::GROUP_SIZE;
    let dt = |w: &GraphW| model.tensors.get(w.idx).map(|e| e.dtype);
    let q8 = |d: Option<TensorDtype>| matches!(d, Some(TensorDtype::Q8_2f | TensorDtype::Q8Row));
    let (dg, du) = (dt(gw), dt(uw));
    let both8 = q8(dg) && q8(du);
    let both1 = dg == Some(TensorDtype::Q1) && du == Some(TensorDtype::Q1);
    let both1t = dg == Some(TensorDtype::Q1T) && du == Some(TensorDtype::Q1T);
    let both2 = dg == Some(TensorDtype::Q2TiledP) && du == Some(TensorDtype::Q2TiledP) && gw.affine == uw.affine;
    let both4g = dg == Some(TensorDtype::Q4Tiled) && du == Some(TensorDtype::Q4Tiled);
    if !(both8 || both1 || both1t || both2 || both4g || (dg == Some(TensorDtype::Q4TiledP) && du == Some(TensorDtype::Q4TiledP))) || inter % 8 != 0 || cols % GROUP_SIZE != 0 {
        return Err(format!("a gate/up pair of one codec (q4tp, int8 or q1) with rows a multiple of 8, not {dg:?} / {du:?}"));
    }
    let ge = model.tensors.get(gw.idx).ok_or("tensor index out of range")?;
    let ue = model.tensors.get(uw.idx).ok_or("tensor index out of range")?;
    for e in [ge, ue] {
        if e.shape.first() != Some(&inter) || e.shape.get(1) != Some(&cols) {
            return Err(format!("tensor {} is {:?}, the pair wants {inter}x{cols}", e.name, e.shape));
        }
    }
    let (gb, ub) = raw.unwrap_or_else(|| (model.entry_bytes(ge), model.entry_bytes(ue)));
    // the pair's rows straight from the two payloads, on the card
    let rows = 2 * inter;
    let m = if both8 {
        let (w, rs, cf) = repack8_on_card(c, fx, &[q8_parts(ge.dtype, gb, inter, cols)?, q8_parts(ue.dtype, ub, inter, cols)?], rows, cols)?;
        // two column fields: the up rows' own (kind 15)
        let kind = if cf.is_some() { 15 } else { 5 };
        DevMat { kind, rows, cols, held: w.bytes as u64, w: Arc::new(w), aux0: cf, aux1: Some(rs) }
    } else if both1 {
        let (w, s) = repack1_on_card(c, fx, &[gb, ub], inter, rows, cols)?;
        DevMat { kind: 3, rows, cols, held: w.bytes as u64, w: Arc::new(w), aux0: Some(s), aux1: None }
    } else if both4g {
        let (w, s) = repack1x_on_card(c, fx, &[gb, ub], inter, rows, cols, 10)?;
        DevMat { kind: 10, rows, cols, held: w.bytes as u64, w: Arc::new(w), aux0: Some(s), aux1: None }
    } else if both2 {
        let (w, cc, ld) = repack2_on_card(c, fx, &[gb, ub], inter, rows, cols)?;
        DevMat { kind: if gw.affine { 9 } else { 1 }, rows, cols, w: Arc::new(w), aux0: Some(cc), aux1: Some(ld), held: (gb.len() + ub.len()) as u64 }
    } else if both1t {
        let (g0, u0) = (q1t_base(gb, inter, cols), q1t_base(ub, inter, cols));
        let (Some(g0), Some(u0)) = (g0, u0) else {
            return Err(format!("{} / {}: a q1t pair with outlier rows", ge.name, ue.name));
        };
        let (w, s) = repack1x_on_card(c, fx, &[g0, u0], inter, rows, cols, 2)?;
        DevMat { kind: 2, rows, cols, held: w.bytes as u64, w: Arc::new(w), aux0: Some(s), aux1: None }
    } else {
        let (w, aux0, aux1) = repack_on_card(c, fx, &[gb, ub], inter, rows, cols)?;
        DevMat { kind: 6, rows, cols, w: Arc::new(w), aux0: Some(aux0), aux1: Some(aux1), held: (gb.len() + ub.len()) as u64 }
    };
    Ok(m)
}

struct GdnL {
    qkv: Arc<DevMat>,
    z: Arc<DevMat>,
    /// Held for the job tables' pointers into them.
    #[allow(dead_code)]
    a: Arc<DevMat>,
    #[allow(dead_code)]
    b: Arc<DevMat>,
    out: Arc<DevMat>,
    /// f16 copies of the f32 a/b projections (the prompt's GEMM operands).
    a_h: Buf,
    b_h: Buf,
    taps: Arc<Buf>,
    a_log: Arc<Buf>,
    dt_bias: Arc<Buf>,
    norm: Arc<Buf>,
    nv: usize,
    nk: usize,
    dk: usize,
    dv: usize,
    kk: usize,
    cdim: usize,
    /// qkv and z (tensor cores); a and b run in the front kernel.
    ms_in: MmaSet,
    ms_out: MmaSet,
}

/// `hy_qk`'s flag word (gemma, bit 1 the late norm) and its bias pointers.
fn qk_flags(a: &AttnL, gemma_i: i32) -> (i32, (u64, u64, u64)) {
    let b = a.bias.as_ref().map_or((0, 0, 0), |(q, k, v)| (q.ptr, k.ptr, v.ptr));
    (gemma_i | ((a.late as i32) << 1) | ((a.v_norm as i32) << 2), b)
}

struct AttnL {
    q: Arc<DevMat>,
    k: Arc<DevMat>,
    v: Arc<DevMat>,
    o: Arc<DevMat>,
    qn: Option<Arc<Buf>>,
    kn: Option<Arc<Buf>>,
    gated: bool,
    /// q/k norm after the rotation (HunYuan)
    late: bool,
    /// Gemma-4's scale-less V norm before the mirror
    v_norm: bool,
    /// (bq, bk, bv) projection biases (Qwen2-class), added before norm and rotation
    bias: Option<(Arc<Buf>, Arc<Buf>, Arc<Buf>)>,
    /// A head-wise output gate: its matrix (the dense arm's, any codec), a
    /// job table a row, into `hgv`; `hy_head_gate` scales the heads with it.
    /// The last: an f32 gate's f16 copy, the prompt path's GEMM operand
    /// (without it a long prompt goes the small path).
    hg: Option<(Arc<DevMat>, Vec<Buf>, u32, Option<Buf>)>,
    /// A sliding window (positions a query sees, its own included).
    window: Option<usize>,
    /// Learned per-Q-head sink logits (in the softmax, no value row).
    sink: Option<Arc<Buf>>,
    /// The rotation table of the layer in `tab`: 0 the call's, k the k-th other.
    local: usize,
    /// The layer's rotary pairs (its table's width).
    half: usize,
    /// The layer's KV heads and head width (the call's, or Gemma-4's global
    /// layers' own), and the attention kernels compiled for them.
    nkv: usize,
    hd: usize,
    fx: Arc<HFuncs>,
    ms_in: MmaSet,
    ms_out: MmaSet,
    /// Unlimited-OCR's DASH router (the attend over its read set).
    dash: Option<DashL>,
    /// Maxwell's block router (the attention over its routed blocks).
    route: Option<RouteL>,
    /// MLA's latent projections (`k` holds kv_a, `v` kv_b).
    mla: Option<MlaL>,
    /// Ripple's value residual: the blend, and V alone over the planes of
    /// `lerp(e0, normed, blend)` (`ms_in` then holds Q and K).
    vres: Option<(f32, MmaSet)>,
    /// V's width when narrower than the head (MiMo: 128 of 192): V projects
    /// into the plan's narrow rows and is widened with zeros (`hy_vpad`),
    /// the output cut back to it before O. `hd` otherwise.
    vd: usize,
    /// The layer's query heads (the call's, or Hy4-flash's sliding / sparse
    /// layers' own).
    nh: usize,
    /// An element-wise output gate projected by `ms_in` into `gate` (Hy4-flash).
    ogate: bool,
    /// A sliding layer's mirror holds only its window (Hy4-flash's gated
    /// layers; Aion's window layers): the stacks it was measured on.
    win_mirror: bool,
}

/// Words of a routed row's block set (`hy_route_sel`): 8192 blocks, a
/// million positions of 128.
const ROUTE_WORDS: usize = 256;

/// A layer's block router (`GraphBlockRoute`, `hy_route_*`): the index
/// query and key projections over the normed rows (f32), their norms and
/// the blocks' geometry.
struct RouteL {
    wq: Arc<Buf>,
    wk: Arc<Buf>,
    qn: Arc<Buf>,
    kn: Arc<Buf>,
    block: usize,
    prefix: usize,
    local: usize,
    remote: usize,
}

impl RouteL {
    fn bshift(&self) -> i32 {
        self.block.trailing_zeros() as i32
    }
}

/// The small path's rows of a block-routed stack: the index projections
/// `[NMAX][nkv·hd + hd]`, the index queries `[NMAX][nkv][hd]`, the
/// candidates' scores `[NMAX][nkv][ROUTE_WORDS · 32]` and the routed blocks
/// `[NMAX][nkv][ROUTE_WORDS]`.
struct RouteBufs {
    raw: Buf,
    iq: Buf,
    sc: Buf,
    bm: Buf,
}

/// A block-routed layer's index keys of a sequence: `[cap][hd]` f16, grown
/// by doubling.
struct RouteState {
    ik: Buf,
    cap: usize,
    next_pos: usize,
    bytes: u64,
}

fn route_admits(r: &crate::gpu::GraphBlockRoute<'_>, hidden: usize, nkv: usize, hd: usize) -> bool {
    r.block.is_power_of_two()
        && r.block >= 32
        && r.prefix > 0
        && r.local > 0
        && (1..=16).contains(&r.remote)
        // `hy_route_score` keeps a query a KV group in a block's shared memory
        && nkv <= 8
        && hidden % 4 == 0
        && r.q.len() == nkv * hd * hidden
        && r.k.len() == hd * hidden
        && r.q_norm.len() == hd
        && r.k_norm.len() == hd
}

/// A DASH layer's router (`hy_dash_*`): the q / k index rows, their norms,
/// the block summaries' head, and its constants.
struct DashL {
    w: Arc<Buf>,
    qn: Arc<Buf>,
    kn: Arc<Buf>,
    hc: Arc<Buf>,
    k: usize,
    block: usize,
    local_blocks: usize,
    idx_scale: f32,
    floor: f32,
    sigma: f32,
}

/// Rows a DASH call takes (`gpu::DASH_CHUNK_MAX`), blocks a sequence holds.
const DASH_ROWS: usize = crate::gpu::DASH_CHUNK_MAX;
const DASH_BLOCKS: usize = 4096;

/// A plan's DASH call buffers (the host's candidate lists, row offsets and
/// rotation table of the call's rows, and its record: first position, block
/// count), and the router's scratch; shared by the layers.
struct DashBufs {
    cands: Buf,
    coff: Buf,
    tab: Buf,
    rec: Buf,
    sc: Buf,
    sel: Buf,
    bias: Buf,
}

/// Can the DASH kernels hold this router (index width 128, a head of 128)?
fn dash_admits(d: &crate::gpu::GraphDash<'_>, hidden: usize, hd: usize, rd: usize) -> bool {
    d.q_norm.len() == 128
        && d.k_norm.len() == 128
        && d.head_cls.len() == 128
        && d.qk_proj.len() == 256 * hidden
        && hidden % 4 == 0
        && hd == 128
        && rd == hd
        && d.block > 0
        && d.block <= 64
        && d.k <= 16
        && d.block * d.k + d.block * d.local_blocks <= 512
}

/// Kimi Delta Attention (`hy_kda_*`): q / k / v and the output on the tensor
/// cores, the low-rank decay and gate and β as f32 products, the GDN front's
/// conv and norms over the q | k | v channels, the delta rule with a decay
/// per key channel, the sigmoid-gated output norm. Its state is a GDN
/// layer's (`GdnState`: the conv ring of the channels, S).
struct KdaL {
    q: Arc<DevMat>,
    k: Arc<DevMat>,
    v: Arc<DevMat>,
    out: Arc<DevMat>,
    /// `[q | k | v channels][kk]`.
    taps: Arc<Buf>,
    fa: Arc<DevMat>,
    fb: Arc<DevMat>,
    b: Arc<DevMat>,
    ga: Arc<DevMat>,
    gb: Option<Arc<DevMat>>,
    a_log: Arc<Buf>,
    a_len: usize,
    dt_bias: Arc<Buf>,
    o_norm: Arc<Buf>,
    lower: Option<f32>,
    nh: usize,
    dk: usize,
    dv: usize,
    kk: usize,
    cdim: usize,
    ms_in: MmaSet,
    ms_out: MmaSet,
}

/// MLA's projections beside the attention (`AttnL::mla`): the latent and
/// rope key (`ms_in`'s second job), the latent's norm, kv_b over it, and the
/// widths; the attention runs on heads `rope + nope` wide, V padded to them.
struct MlaL {
    kv_b: Arc<DevMat>,
    kv_a_norm: Arc<Buf>,
    ms_kvb: MmaSet,
    rope: usize,
    nope: usize,
    vd: usize,
    lora: usize,
    scale: f32,
    /// A low-rank query (GLM-5.3, DeepSeek): `ms_in` writes q_a's rows,
    /// their norm goes to planes, and q_b over them gives the heads.
    qa: Option<MlaQa>,
    /// GLM-5.3's DSA indexer: past `topk` positions the layer attends to
    /// the positions it selects, in the absorbed form.
    dsa: Option<DsaL>,
    /// Hy4-flash's output gate over the layer input (`ms_in`'s third job).
    gate: Option<Arc<DevMat>>,
}

/// A DSA layer's indexer (`GraphDsa`): the index query over q_a's normed
/// planes (`ms_iq`), the index key, pool gate and head weights over the
/// layer input (`ms_x`, one row of `[key | gate | weights]` a call row), the
/// key's LayerNorm, the pools' position embedding and kv_b in f32.
struct DsaL {
    ms_iq: MmaSet,
    ms_x: Option<MmaSet>,
    k_norm: Arc<Buf>,
    k_bias: Arc<Buf>,
    ape: Arc<Buf>,
    wkv: Arc<Buf>,
    ih: usize,
    id: usize,
    topk: usize,
    kp: usize,
    /// Hy4-flash's compressed indexer (`hy_hy4_*`): `k_norm` holds the token
    /// key's norm, the latent cache rows carry the rotated shared key.
    hy: Option<HyIx>,
}

/// Hy4-flash's indexer constants: the pooling's value and gate projections,
/// the pooled key's norm, the sparse rotation's frequencies, the heads'
/// sinks, the rotary width and the groups kept beside a row's own.
struct HyIx {
    kv: Arc<Buf>,
    kg: Arc<Buf>,
    knw: Arc<Buf>,
    invf: Arc<Buf>,
    /// The same frequencies on the host, and room for a call's groups turned by the places of pictures.
    inv: Vec<f32>,
    turns: Buf,
    sink: Arc<Buf>,
    rope: usize,
    keep: usize,
    /// The index query over q_a's normed rows.
    q: Arc<DevMat>,
    /// The token key and the heads' weights over the layer input: the file has them in f32, and int8 tiles of them
    /// chose other groups near the edge. f32 for a few rows, f16 for a prompt's.
    tk: [Arc<Buf>; 2],
    hw: [Arc<Buf>; 2],
}

impl HyIx {
    /// A row's `[token key | room | heads' weights]` (`xs` apart) from the layer input `x`, f32 rows or f16 ones.
    #[allow(clippy::too_many_arguments)]
    unsafe fn over_input(&self, c: &Ctx, half: bool, hidden: usize, id: usize, ih: usize, x: u64, xk: u64, xs: usize, n: usize) -> Res<()> {
        let (k, kind) = if half { (1, Gemm::Half) } else { (0, Gemm::F32) };
        unsafe {
            c.gemm(true, false, id, n, hidden, 1.0, self.tk[k].ptr, hidden, x, hidden, 0.0, xk, xs, kind)?;
            c.gemm(true, false, ih, n, hidden, 1.0, self.hw[k].ptr, hidden, x, hidden, 0.0, xk + (2 * id * 4) as u64, xs, kind)
        }
    }
}

/// The plan's DSA rows: the index queries, the `[key | gate | weights]`
/// rows, a row's latent query and mixture (every head), its selection and
/// its count.
struct DsaBufs {
    iq: Buf,
    xk: Buf,
    xstride: usize,
    qlat: Buf,
    olat: Buf,
    sel: Buf,
    nsel: Buf,
    /// Hy4-flash: room for the call's rows at once (`hy4_rows::attend`).
    held: Option<hy4_rows::Held>,
}

/// A DSA layer's caches on the card (by sequence and layer): a position's
/// normed latent, normed index key and pool gate, the pools' keys and a
/// row's pool scores; `cap` positions, grown by doubling.
struct DsaState {
    lat: Buf,
    ikc: Buf,
    gtc: Buf,
    pooled: Buf,
    sc: Buf,
    cap: usize,
    next_pos: usize,
    bytes: u64,
    /// Hy4-flash: what the rows of its last call chose, for the drafter.
    kept: Option<Kept>,
}

/// The positions a sparse layer's last call read, a row each (`sel`, `width`
/// apart; the first `keep` groups' and the row's own of `kp`): `n` rows from
/// `pos0` on, all of the positions before `chose`.
struct Kept {
    sel: Buf,
    nsel: Buf,
    width: usize,
    keep: usize,
    kp: usize,
    pos0: usize,
    n: usize,
    chose: bool,
}

impl Kept {
    /// Row `row` of the last call, the one before position `pos`: its list (0: every position) and how many.
    fn row(&self, row: usize, pos: usize) -> Res<(u64, usize)> {
        if row >= self.n || self.pos0 + row + 1 != pos {
            return Err(format!("row {row} of the call at {} is not the one before {pos}", self.pos0));
        }
        let np = (pos - 1) / self.kp;
        Ok(match self.chose {
            false => (0, pos),
            true => (self.sel.ptr + (row * self.width * 4) as u64, np.min(self.keep) * self.kp + pos - np * self.kp),
        })
    }
}

/// One call's DSA inputs of a layer (`Book::dsa`): whether the call is past
/// `topk` (the selected positions instead of the mirror), its first row's
/// position and the caches.
#[derive(Clone, Copy)]
struct DsaCall {
    mode: bool,
    pos0: usize,
    lat: u64,
    ikc: u64,
    gtc: u64,
    pooled: u64,
    sc: u64,
    /// Where the rows' choices go (`Kept`; 0: the plan's own place).
    sel: u64,
    nsel: u64,
}

/// MLA's low-rank query: q_a `[rank × hidden]`, its norm, and q_b
/// (`AttnL::q`, `[nh·hd × rank]`) as a set over the normed planes.
struct MlaQa {
    m: Arc<DevMat>,
    norm: Arc<Buf>,
    ms_qb: MmaSet,
    rank: usize,
}

/// A plan's KDA rows (NMAX of them): the low-rank stages, f, the raw β, the
/// gate, the decays and β.
struct KdaBufs {
    fa: Buf,
    f: Buf,
    braw: Buf,
    ga: Buf,
    gate: Buf,
    gd: Buf,
    beta: Buf,
}

/// A plan's MLA rows: the latent and rope key, kv_b's output, the latent's
/// planes and the output heads cut to v wide (planes).
struct MlaBufs {
    kva: Buf,
    kvb: Buf,
    lp: [Buf; 2],
    op: [Buf; 2],
    /// q_a's rows and their normed planes (the widest rank in the stack).
    qa: Option<(Buf, [Buf; 2])>,
}

enum Mix {
    Gdn(GdnL),
    Attn(AttnL),
    Conv(ConvL),
    Kda(KdaL),
}

/// LFM2's gated short convolution: the fused B | C | x projection into the
/// GDN rows (`qkv`), `hy_sconv` over the layer's ring (kept as a GDN state of
/// ring only), the out projection.
struct ConvL {
    inp: Arc<DevMat>,
    out: Arc<DevMat>,
    taps: Arc<Buf>,
    kernel: usize,
    ms_in: MmaSet,
    ms_out: MmaSet,
}

/// A layer's mHC routers (`sensenova::Mhc`): the attention's and the FFN's
/// weights [out][ns·hidden] and biases, whether the layer enters / leaves the
/// streams.
struct MhcL {
    aw: Arc<Buf>,
    ab: Arc<Buf>,
    fw: Arc<Buf>,
    fb: Arc<Buf>,
    out: usize,
    enter: bool,
    leave: bool,
    /// DeepSeek-V4's form (GLM-5.3, `hy_mhc_route_v4`): the attention's and
    /// the FFN's group scales and the Sinkhorn epsilon.
    v4: Option<([f32; 3], [f32; 3], f32)>,
    /// Hy4-flash's identity form (`hy_mhc_route_ihc`): the post magnitude.
    ihc: Option<f32>,
    /// Hy4-flash's closing fold (`hc_head`) after the range's last FFN.
    head: Option<(Arc<Buf>, Arc<Buf>, f32)>,
}

/// Hy4-flash's latent experts of a routed FFN: the down projection into the
/// latent rows, the up projection of their mixture (plus the shared expert)
/// into the product.
struct LatentL {
    dim: usize,
    ms_down: MmaSet,
    ms_up: MmaSet,
    _mats: (Arc<DevMat>, Arc<DevMat>),
}

/// One Engram layer (`hy_engram`): the value and the streams' key projections
/// over the call's memory rows, their biases, norms and scales.
struct EngL {
    idx: usize,
    ms: MmaSet,
    vb: Arc<Buf>,
    kb: Arc<Buf>,
    nk: Arc<Buf>,
    nq: Arc<Buf>,
    gamma: Arc<Buf>,
    hcs: Arc<Buf>,
    eps: f32,
    _mats: Vec<Arc<DevMat>>,
}

/// The stack's mHC streams: their count, Sinkhorn iterations, branch scale,
/// and the call's rows of streams and merge coefficients.
struct MhcPlan {
    ns: usize,
    iters: usize,
    pre_scale: f32,
    /// The router input's RMS epsilon (SenseNova-Loop 1e-6, GLM its norm's).
    rms_eps: f32,
    r: Buf,
    coef: Buf,
    /// The router's logits [row][24] (`hy_mhc_logits`).
    lg: Buf,
}

struct HLayer {
    mix: Mix,
    /// gate and up as one pair (`hmat_pair`); a routed FFN's shared expert
    gu: Arc<DevMat>,
    down: Arc<DevMat>,
    in_norm: Arc<Buf>,
    post_norm: Arc<Buf>,
    inter: usize,
    /// GeGLU (tanh GELU, the Gemma family) instead of SwiGLU
    /// The pair's activation: 0 SiLU, 1 tanh GELU, 2 erf GELU.
    gelu: u8,
    /// The pair's clamp (Ripple's SwiGLU limit), 0 = none.
    lim: f32,
    ms_gu: MmaSet,
    /// The pair's turn in the plan's slot (`PairSlot`).
    turn: Option<usize>,
    /// into the stream, or (a routed FFN) the shared expert's output rows
    ms_dn: MmaSet,
    moe: Option<MoeL>,
    /// SenseNova-Loop's mHC routers around both sub-layers.
    mhc: Option<MhcL>,
    /// Gemma's sandwich norms (the mixer's and the FFN's output normed before
    /// their residual adds: the products then write `yo`) and layer scalar.
    attn_out: Option<Arc<Buf>>,
    ffn_out: Option<Arc<Buf>>,
    layer_scale: Option<f32>,
    /// Hy4-flash's Engram before the attention's fold.
    engram: Option<EngL>,
    /// The pair writes its products under `down`'s column field.
    dn_under: bool,
    /// A decode row's norms behind the matvecs: `post_norm` behind the output
    /// projection, the next layer's `in_norm` behind `down` (`HyTail` records, 0: none).
    tails: [u64; 2],
}

impl HLayer {
    /// An attention whose output rows reach `ms_out` as `hy_finish` leaves them.
    fn plain_out(&self, plan_prism: bool) -> bool {
        matches!(&self.mix, Mix::Attn(a) if !plan_prism && a.hg.is_none() && a.mla.is_none() && a.dash.is_none() && a.vd >= a.hd)
    }

    /// An attention that reads nothing of its normed input but `ms_in`'s rows.
    fn plain_in(&self, plan_prism: bool) -> bool {
        self.plain_out(plan_prism) && matches!(&self.mix, Mix::Attn(a) if a.vres.is_none() && a.route.is_none() && !a.ogate)
    }

    /// No stream of its own, no sandwich norm, no routed experts: the stream
    /// passes from sub-layer to sub-layer through the two matvecs alone.
    fn plain_stream(&self) -> bool {
        self.mhc.is_none() && self.moe.is_none() && self.attn_out.is_none() && self.ffn_out.is_none() && self.layer_scale.is_none() && self.engram.is_none()
    }
}

/// The vocabulary head: q4tp on the tensor cores, or another codec (a q8_2f
/// head or tied embedding) through the dense arm's `mv_multi`, one launch a
/// row with the final norm folded into its staging (a job table a row).
enum Head {
    Mma(Arc<DevMat>, usize, MmaSet),
    Dense(Arc<DevMat>, usize, Vec<Buf>, u32),
}

impl Head {
    fn rows(&self) -> usize {
        match self {
            Head::Mma(_, r, _) | Head::Dense(_, r, _, _) => *r,
        }
    }
}

/// A routed FFN: the router, every routed expert's gate/up pair and down as
/// job templates (`hy_moe_select` points the picked ones at the launch's
/// slots); the shared expert is the layer's `gu` / `down`.
struct MoeL {
    router: Arc<DevMat>,
    sgw: Option<Arc<DevMat>>,
    bias: Option<Arc<Buf>>,
    gu_t: Buf,
    dn_t: Buf,
    e: usize,
    k: usize,
    inter: usize,
    flags: i32,
    route_scale: f32,
    gated: bool,
    bpj_gu: u32,
    bpj_dn: u32,
    /// The `KDS` index of the experts' one codec (gate/up, down), if they share one.
    kd: (Option<usize>, Option<usize>),
    /// Whether a shared expert rides beside the routed ones (the layer's pair).
    shared: bool,
    _mats: Vec<Arc<DevMat>>,
    /// The routed experts stream through card slots (`ExpertStream`): this
    /// layer's index among the streamed ones and the plan's stream.
    stream: Option<(usize, StreamCell)>,
    /// Latent experts (Hy4-flash).
    latent: Option<LatentL>,
}

/// A plan's expert stream, filled once the plan's other weights are placed.
type StreamCell = Arc<std::sync::Mutex<Option<ExpertStream>>>;

/// Routed experts that neither the card nor the host's room can hold
/// (GLM-5.3, MiniMax-M3.1, MiMo-V2.6 on a 46 GB card in a 46 GB container):
/// the dense matrices and the attention stay on the card, and the experts
/// the router picks are built into card slots from the file's mapped pages
/// (the page cache, else the disk), the least recently used slot giving way
/// — the residency FreeToken measured at 81% hits for 64 slots a layer.
/// `CMF_HYB_STREAM=0` declines such a plan instead.
pub(super) struct ExpertStream {
    model: Arc<CmfModel>,
    pool: Buf,
    /// A build's raw planes (`STAGE`), one slot wide.
    stage: Buf,
    slot: usize,
    /// (stream layer, expert) each slot holds, its jobs and its last tick.
    owner: Vec<Option<(usize, usize)>>,
    jobs: Vec<(HyJob, HyJob)>,
    last: Vec<u64>,
    /// The slots by (held, last tick, index), lazily: an entry whose key no
    /// longer matches the slot is stale. A miss took the first fresh one
    /// in a walk over every slot — ~10 000 of them on a whole A40.
    lru: std::collections::BinaryHeap<std::cmp::Reverse<(bool, u64, usize)>>,
    tick: u64,
    layers: Vec<StreamLayer>,
    /// A layer's index by its first expert's gate tensor.
    index: HashMap<usize, usize>,
    /// Raw experts in page-locked host memory the builds read from.
    ram: Option<RamTier>,
    loads: u64,
    hits: u64,
    load_ns: u64,
    /// Builds that were one copy of a packed tier slot.
    packed: u64,
    /// Page-locked staging for job table writes (`put_jobs`): each write an
    /// asynchronous copy from its own entry instead of a copy and a wait for
    /// the whole card; the ring wraps only after the stream drained.
    ring: Option<HostArena>,
    ring_at: usize,
    /// Builds that may still copy their layout back into the tier (a staged
    /// chunk's: only the ranks the layer keeps; usize::MAX otherwise).
    pack_left: usize,
    /// The stream those writes are queued on (`CUstream`), while any may be
    /// pending: a whole-table write or a table's release waits for it.
    ring_stream: usize,
    /// The small path's prompt chunks so far (calls of more slots than one
    /// row picks): their picks and how many of them were built
    /// (`stream_stageable` stages the next ones when most were).
    sm_seen: u64,
    sm_built: u64,
    /// Slots below this index never give way: experts pinned on the card
    /// for good (DeepSeek-V4.1 splits its experts between the card and the
    /// RAM tier this way); 0 for the other stacks.
    pinned: usize,
    /// Experts built for good on other cards (DeepSeek-V4.1's expert
    /// cards): a build of one here is a copy of that card's slot, over
    /// NVLink where the cards have it, not a read of the file.
    peers: Vec<PeerSlots>,
    /// The RAM tier keeps the file's bytes, never a built layout (no
    /// packing): the host computes from them (DeepSeek-V4.1's host tier).
    keep_raw: bool,
}

/// Another card's built experts a stream may copy from (`ExpertStream::peers`).
struct PeerSlots {
    c: &'static Ctx,
    /// The first slot's address there, and a slot's bytes (the stream's own).
    base: u64,
    slot: usize,
    /// (stream layer, expert): its slot there and its jobs relative to it.
    at: HashMap<(usize, usize), (usize, HyJob, HyJob)>,
}

/// A plan's routed experts stream through card slots (`experts_streamed`).
pub(super) static STREAMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Hy4-flash SFq calibration (`gpu::hy4_capture_*`): after every latent
/// routed FFN of a small-path call, its rows' latent input and router logits
/// copied into the layer's capture slot (in call order, `k`-th routed FFN of
/// the plan), then read back after the call into the per-layer host rows.
struct Hy4Cap {
    dim: usize,
    ne: usize,
    /// Device slots, one (latent, logits) pair a routed FFN, NMAX rows each.
    slots: Vec<(Buf, Buf)>,
    /// The routed FFNs the current call has written.
    written: Vec<bool>,
    rows: Vec<(Vec<f32>, Vec<f32>)>,
}

unsafe impl Send for Hy4Cap {}

static HY4_CAP: std::sync::Mutex<Option<Hy4Cap>> = std::sync::Mutex::new(None);

fn hy4_cap_armed() -> bool {
    HY4_CAP.lock().is_ok_and(|g| g.is_some())
}

pub(super) fn hy4_cap_begin(layers: usize, dim: usize, ne: usize) -> Res<()> {
    let mut slots = Vec::with_capacity(layers);
    for _ in 0..layers {
        slots.push((Buf::new(NMAX * dim * 4)?, Buf::new(NMAX * ne * 4)?));
    }
    *HY4_CAP.lock().map_err(|_| "capture poisoned")? = Some(Hy4Cap { dim, ne, slots, written: vec![false; layers], rows: (0..layers).map(|_| (Vec::new(), Vec::new())).collect() });
    Ok(())
}

pub(super) fn hy4_cap_take() -> Option<Vec<(Vec<f32>, Vec<f32>)>> {
    HY4_CAP.lock().ok()?.take().map(|c| c.rows)
}

/// After the `k`-th routed FFN's router (plan order): its latent rows and
/// logits into its capture slot.
unsafe fn hy4_cap_put(c: &Ctx, k: usize, m: &MoeL, mb: &MoeBufs, n: usize) -> Res<()> {
    let mut g = HY4_CAP.lock().map_err(|_| "capture poisoned")?;
    let Some(cap) = g.as_mut() else { return Ok(()) };
    let (Some(lt), Some((lat, _, _, _))) = (&m.latent, &mb.lat) else { return Ok(()) };
    if lt.dim != cap.dim || m.e != cap.ne || k >= cap.slots.len() {
        return Err(format!("capture: a routed FFN of {} experts, latent {} (slot {k} of {})", m.e, lt.dim, cap.slots.len()));
    }
    let (sl, sg) = &cap.slots[k];
    unsafe {
        cu::memcpy_dtod_async(sl.ptr, lat.ptr, n * cap.dim * 4, c.stream).map_err(derr)?;
        cu::memcpy_dtod_async(sg.ptr, mb.logits.ptr, n * cap.ne * 4, c.stream).map_err(derr)?;
    }
    cap.written[k] = true;
    Ok(())
}

/// After a small-path call of `n` rows: every written slot's rows to the host.
fn hy4_cap_collect(c: &Ctx, n: usize) -> Res<()> {
    let mut g = HY4_CAP.lock().map_err(|_| "capture poisoned")?;
    let Some(cap) = g.as_mut() else { return Ok(()) };
    if !cap.written.iter().any(|&w| w) {
        return Ok(());
    }
    c.sync()?;
    for k in 0..cap.slots.len() {
        if !std::mem::take(&mut cap.written[k]) {
            continue;
        }
        let (dim, ne) = (cap.dim, cap.ne);
        let mut a = vec![0f32; n * dim];
        let mut b = vec![0f32; n * ne];
        unsafe {
            cu::memcpy_dtoh_sync(&mut a, cap.slots[k].0.ptr).map_err(derr)?;
            cu::memcpy_dtoh_sync(&mut b, cap.slots[k].1.ptr).map_err(derr)?;
        }
        cap.rows[k].0.extend_from_slice(&a);
        cap.rows[k].1.extend_from_slice(&b);
    }
    Ok(())
}

/// Job writes the ring holds between two waits.
const JOB_RING: usize = 16384;

/// Raw bytes of routed experts in page-locked host memory (`HostArena`), the
/// least recently used giving way: a slot build reads them at the bus's DMA
/// speed instead of faulting the mapping's pages in through a pageable copy
/// (`CMF_HYB_RAM_TIER=0` builds from the mapping).
struct RamTier {
    arena: Arc<HostArena>,
    slot: usize,
    owner: Vec<Option<(usize, usize)>>,
    last: Vec<u64>,
    at: HashMap<(usize, usize), usize>,
    hits: u64,
    fills: u64,
    /// Tier slots holding the card's built layout instead of the raw bytes
    /// (copied back after an expert's first build): its jobs relative to the
    /// card slot (`rel_job`) and the bytes to copy. Their next build is one
    /// DMA copy instead of a repack with its waits.
    packed: HashMap<usize, (HyJob, HyJob, usize)>,
    /// Once full, it keeps what it holds and a miss past it reads the file:
    /// a walk over more experts than it holds (a prompt through every layer)
    /// then hits its share instead of nothing. Filled at load with an even
    /// share of every layer (`ExpertStream::prepack`); DeepSeek-V4.1 sets it.
    frozen: bool,
    /// The experts of each layer a frozen tier is filled with, hottest first
    /// by a routing profile; `None`: the even share by index.
    rank: Option<Vec<Vec<usize>>>,
}

/// Whether a built expert's card layout goes back into its RAM tier slot
/// (`CMF_HYB_TIER_PACK=0`: every build repacks the raw bytes).
fn tier_pack_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_HYB_TIER_PACK").as_deref() != Ok("0"))
}

/// A job's weight pointers relative to its card slot at `base` (none: MAX).
fn rel_job(j: HyJob, base: u64) -> HyJob {
    let f = |p: u64| if p == 0 { u64::MAX } else { p - base };
    HyJob { w: f(j.w), aux0: f(j.aux0), aux1: f(j.aux1), ..j }
}

/// `rel_job` placed at the card slot `base`.
fn at_job(j: HyJob, base: u64) -> HyJob {
    let f = |p: u64| if p == u64::MAX { 0 } else { p + base };
    HyJob { w: f(j.w), aux0: f(j.aux0), aux1: f(j.aux1), ..j }
}

/// The RAM tier for a stream: every expert when they fit three quarters of the
/// host's room (the container's limit; what is pinned already counted), else
/// up to half of it, at most `cap` bytes, a slot the
/// widest raw expert of `experts` (one layer's). None when off or too small.
fn ram_tier(model: &CmfModel, experts: &[(usize, usize, usize)], cap: usize) -> Option<RamTier> {
    ram_tier_sized(model, experts, cap, false)
}

fn ram_tier_sized(model: &CmfModel, experts: &[(usize, usize, usize)], cap: usize, raw_only: bool) -> Option<RamTier> {
    if std::env::var("CMF_HYB_RAM_TIER").as_deref() == Ok("0") {
        return None;
    }
    let raw = |i: usize| model.tensors.get(i).map_or(0, |t| (t.nbytes as usize).next_multiple_of(256));
    // room for the card's built layout too (its rung codes a byte each, the
    // ladders in f32, the planes aligned): `packed`
    // absent experts (`usize::MAX`, a Hy4-flash cut) have no bytes
    let widest = experts.iter().filter(|x| x.0 != usize::MAX).map(|&(g, u, d)| raw(g) + raw(u) + raw(d)).max()?;
    // A raw-only tier is never written back from the GPU.
    let slot = if raw_only { widest.max(1) } else { widest + widest / 16 + 65536 }.next_multiple_of(4096);
    // `cap` bytes of raw experts: as many slots as experts that size; all
    // of them when they fit three quarters of the room (the system-memory
    // banks' share under Vulkan: the mapping's pages of them are then never
    // read again), else half the room, the rest left to the page cache
    let want = if cap == usize::MAX { usize::MAX } else { cap.div_ceil(widest.max(1)) };
    let room = host_room();
    let explicit_cap = cap != usize::MAX && std::env::var("CMF_DSV41_RAM_GB").is_ok();
    let safe_limit = if explicit_cap { room.saturating_sub(24 << 30) } else { room / 4 * 3 };
    let n = if want.saturating_mul(slot) <= safe_limit {
        want
    } else if explicit_cap {
        (safe_limit / slot).min(want)
    } else {
        (room / 2 / slot).min(want)
    };
    if n < 64 {
        return None;
    }
    let arena = HostArena::big(n * slot).ok()?;
    tracing::info!(
        "cuda hybrid: RAM tier of {n} experts ({:.1} GB) in {} host memory",
        (n * slot) as f64 / 1e9,
        if arena.vmm.is_some() { "VMM" } else { "page-locked" }
    );
    Some(RamTier { arena: Arc::new(arena), slot, owner: vec![None; n], last: vec![0; n], at: HashMap::new(), hits: 0, fills: 0, packed: HashMap::new(), frozen: false, rank: None })
}

/// The host threads that copy a layer's missing experts into the RAM tier
/// together (`CMF_HYB_RAM_FILL_THREADS`, default the cores up to eight).
fn fill_pool() -> &'static crate::pool::Pool {
    static P: std::sync::OnceLock<crate::pool::Pool> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        let n = std::env::var("CMF_HYB_RAM_FILL_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()).min(8))
            .max(1);
        crate::pool::Pool::with_spin(n.saturating_sub(1), 0)
    })
}

impl RamTier {
    /// Expert `e` of stream layer `li` the first to give way, when held.
    fn demote(&mut self, li: usize, e: usize) {
        if let Some(&s) = self.at.get(&(li, e)) {
            self.last[s] = 1;
        }
    }

    /// The experts `want` of stream layer `li` copied into the tier at once,
    /// on `fill_pool`'s threads: a copy is a page-cache read of a few MB, most
    /// of a build from the mapping (3.8 ms a build, 83% of a 512-token
    /// prompt's time for Ornith-122B q4tp within 32 GB), and a call's misses
    /// come together. At most half the tier a call; the builds then find
    /// them (`get`).
    fn fill_many(&mut self, model: &CmfModel, li: usize, want: &[(usize, (usize, usize, usize))], tick: u64) {
        let cap = self.owner.len() / 2;
        let mut jobs: Vec<(usize, [&[u8]; 3])> = Vec::with_capacity(want.len().min(cap));
        for &(e, ids) in want {
            if jobs.len() >= cap {
                break;
            }
            if let Some(&s) = self.at.get(&(li, e)) {
                self.last[s] = tick;
                continue;
            }
            let src = |i: usize| model.tensors.get(i).map(|t| &model.entry_bytes(t)[..t.nbytes as usize]);
            let (Some(a), Some(b), Some(d)) = (src(ids.0), src(ids.1), src(ids.2)) else { continue };
            let need: usize = [a.len(), b.len(), d.len()].iter().map(|l| l.next_multiple_of(256)).sum();
            if need > self.slot || a.is_empty() || b.is_empty() || d.is_empty() {
                continue;
            }
            let Some(s) = (0..self.owner.len()).filter(|&s| self.last[s] != tick).min_by_key(|&s| (self.owner[s].is_some(), self.last[s])) else {
                break;
            };
            if self.frozen && self.owner[s].is_some() {
                break;
            }
            if let Some(old) = self.owner[s].take() {
                self.at.remove(&old);
            }
            self.packed.remove(&s);
            self.owner[s] = Some((li, e));
            self.at.insert((li, e), s);
            self.last[s] = tick;
            self.fills += 1;
            jobs.push((s * self.slot, [a, b, d]));
        }
        if jobs.is_empty() {
            return;
        }
        let Some(base) = self.arena.host_mut(0, self.owner.len() * self.slot).map(|m| m.as_mut_ptr() as usize) else { return };
        let copy = |i: usize| {
            let (mut off, parts) = jobs[i];
            for p in parts {
                // SAFETY: each job owns its slot's range of the page-locked block
                let dst = unsafe { std::slice::from_raw_parts_mut((base + off) as *mut u8, p.len()) };
                dst.copy_from_slice(p);
                off += p.len().next_multiple_of(256);
            }
        };
        if jobs.len() == 1 {
            copy(0);
        } else {
            fill_pool().run_rows(jobs.len(), &|a, b| (a..b).for_each(copy));
        }
    }

    /// Expert `e` of stream layer `li`'s three payloads in the tier (copied
    /// from the mapping when absent): their (offset, length) in the block.
    fn get(&mut self, model: &CmfModel, li: usize, e: usize, ids: (usize, usize, usize), tick: u64) -> Option<[(usize, usize); 3]> {
        let lens = [ids.0, ids.1, ids.2].map(|i| model.tensors.get(i).map_or(0, |t| t.nbytes as usize));
        let need: usize = lens.iter().map(|l| l.next_multiple_of(256)).sum();
        if need > self.slot || lens.contains(&0) {
            return None;
        }
        let s = match self.at.get(&(li, e)) {
            Some(&s) => {
                self.hits += 1;
                s
            }
            None => {
                // never a slot of this call: a queued copy may still read it
                let s = (0..self.owner.len()).filter(|&s| self.last[s] != tick).min_by_key(|&s| (self.owner[s].is_some(), self.last[s]))?;
                if self.frozen && self.owner[s].is_some() {
                    return None;
                }
                if let Some(old) = self.owner[s].take() {
                    self.at.remove(&old);
                }
                self.packed.remove(&s);
                let mut off = s * self.slot;
                for (k, &i) in [ids.0, ids.1, ids.2].iter().enumerate() {
                    let src = model.entry_bytes(model.tensors.get(i)?);
                    self.arena.host_mut(off, lens[k])?.copy_from_slice(&src[..lens[k]]);
                    off += lens[k].next_multiple_of(256);
                }
                self.owner[s] = Some((li, e));
                self.at.insert((li, e), s);
                self.fills += 1;
                s
            }
        };
        self.last[s] = tick;
        let mut off = s * self.slot;
        let mut out = [(0, 0); 3];
        for k in 0..3 {
            out[k] = (off, lens[k]);
            off += lens[k].next_multiple_of(256);
        }
        Some(out)
    }
}

/// One routed layer under the stream.
struct StreamLayer {
    experts: Vec<(usize, usize, usize)>,
    inter: usize,
    hidden: usize,
    /// The job tables `hy_moe_select` copies from (`MoeL::gu_t`, `dn_t`),
    /// one pair a plan that holds the layer.
    tables: Vec<(u64, u64)>,
    /// The pair epilogue's bits and clamp (SwiGLU-OAI, `OAI_M3_LIMIT`).
    act: (i32, f32),
    /// An absent expert's jobs: its rows, kinds and clamp without weights;
    /// `pad[0]` = expert + 1 marks it for `stream_fix`.
    marker: (HyJob, HyJob),
    slot_of: Vec<Option<usize>>,
    /// Experts kept in the plan's mapped host memory (read over the bus,
    /// never built into a slot): their jobs.
    fixed: Vec<Option<(HyJob, HyJob)>>,
}

impl ExpertStream {
    fn slots(&self) -> usize {
        self.owner.len()
    }

    /// Slot `s` used at tick `t` (its LRU entry pushed; the old one goes stale).
    fn touch(&mut self, s: usize, t: u64) {
        self.last[s] = t;
        self.lru.push(std::cmp::Reverse((self.owner[s].is_some(), t, s)));
        if self.lru.len() > 4 * self.owner.len() + 1024 {
            let n = self.owner.len();
            self.lru = (0..n).map(|s| std::cmp::Reverse((self.owner[s].is_some(), self.last[s], s))).collect();
        }
    }

    /// The slot a miss takes: free ones first, then the least recently used,
    /// never one of this call (the walk's `min_by_key` order, ties to the
    /// lowest index).
    fn victim(&mut self) -> Option<usize> {
        // `CMF_STREAM_LRU=0`: the walk over every slot (the A/B)
        static WALK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *WALK.get_or_init(|| std::env::var("CMF_STREAM_LRU").as_deref() == Ok("0")) {
            return (self.pinned..self.slots()).filter(|&s| self.last[s] != self.tick).min_by_key(|&s| (self.owner[s].is_some(), self.last[s]));
        }
        let mut held = Vec::new();
        let found = loop {
            let Some(std::cmp::Reverse((own, t, s))) = self.lru.pop() else { break None };
            if s < self.pinned || own != self.owner[s].is_some() || t != self.last[s] {
                continue;
            }
            if t == self.tick {
                held.push(std::cmp::Reverse((own, t, s)));
                continue;
            }
            break Some(s);
        };
        self.lru.extend(held);
        found
    }

    /// Every routed expert into the RAM tier at load, in its card layout
    /// (built once into a slot and copied back), when the tier holds them
    /// all: what the Vulkan graph does with its system-memory banks. A
    /// prompt's and a token's misses are then one DMA copy each, never a
    /// page-cache read and a repack with its waits (Ornith-122B q4tp's
    /// 512-token prompt within the A40: 10.3 s, Vulkan 5.4 s with its banks
    /// filled at load). `CMF_HYB_TIER_PREPACK=0`: filled as picks come.
    fn prepack(&mut self, c: &Ctx, fx: &HFuncs) -> Res<()> {
        let total: usize = self.layers.iter().map(|l| l.fixed.iter().filter(|f| f.is_none()).count()).sum();
        let Some(r) = self.ram.as_ref() else { return Ok(()) };
        if self.keep_raw || (r.owner.len() < total && !r.frozen) || !tier_pack_on() || std::env::var("CMF_HYB_TIER_PREPACK").as_deref() == Ok("0") {
            return Ok(());
        }
        // Fast parallel CPU path when every ranked/target expert is Q2TiledP:
        // packs directly into RamTier slots without GPU roundtrips or syncs.
        let share = if r.owner.len() < total { r.owner.len() / self.layers.len().max(1) } else { usize::MAX };
        let t = std::time::Instant::now();
        let fills = r.fills;
        let rank = r.rank.clone();
        let mut cpu_jobs: Vec<(usize, usize, usize)> = Vec::new();
        let mut all_q2 = true;
        for li in 0..self.layers.len() {
            let l = &self.layers[li];
            let free = |&(e, x): &(usize, (usize, usize, usize))| l.fixed[e].is_none() && x.0 != usize::MAX;
            let want: Vec<(usize, (usize, usize, usize))> = match rank.as_ref().and_then(|r| r.get(li)) {
                Some(ids) => ids.iter().filter_map(|&e| l.experts.get(e).map(|&x| (e, x))).filter(free).collect(),
                None => l.experts.iter().copied().enumerate().filter(free).take(share).collect(),
            };
            for &(e, x) in &want {
                let is_q2 = [x.0, x.1, x.2].iter().all(|&id| self.model.tensors.get(id).is_some_and(|t| t.dtype == cortiq_core::TensorDtype::Q2TiledP));
                if !is_q2 {
                    all_q2 = false;
                    break;
                }
                cpu_jobs.push((li, e, 0));
            }
            if !all_q2 {
                break;
            }
        }
        if all_q2 && !cpu_jobs.is_empty() {
            let r = self.ram.as_mut().unwrap();
            let mut assigned = Vec::with_capacity(cpu_jobs.len());
            for (li, e, _) in cpu_jobs {
                self.tick += 1;
                if let Some(&s) = r.at.get(&(li, e)) {
                    if r.packed.contains_key(&s) {
                        r.last[s] = self.tick;
                        continue;
                    }
                    assigned.push((li, e, s));
                    r.last[s] = self.tick;
                    continue;
                }
                let Some(s) = (0..r.owner.len()).filter(|&s| r.last[s] != self.tick).min_by_key(|&s| (r.owner[s].is_some(), r.last[s])) else {
                    break;
                };
                if r.frozen && r.owner[s].is_some() {
                    break;
                }
                if let Some(old) = r.owner[s].take() {
                    r.at.remove(&old);
                }
                r.packed.remove(&s);
                r.owner[s] = Some((li, e));
                r.at.insert((li, e), s);
                r.last[s] = self.tick;
                r.fills += 1;
                assigned.push((li, e, s));
            }
            let r_slot = r.slot;
            let base_ptr = r.arena.host_mut(0, r.owner.len() * r_slot).ok_or("prepack: ram arena")?.as_mut_ptr() as usize;
            let results: Vec<Res<(HyJob, HyJob, usize)>> = (0..assigned.len()).map(|_| Ok((job_zero(), job_zero(), 0))).collect();
            let res_ptr = crate::pool::SendMutT::new(results.as_ptr() as *mut Res<(HyJob, HyJob, usize)>);
            let model = &self.model;
            let layers = &self.layers;
            fill_pool().run_rows(assigned.len(), &|a, b| {
                for i in a..b {
                    let (li, e, s) = assigned[i];
                    // SAFETY: each `s` is unique in `assigned` and owns `s * r_slot .. (s + 1) * r_slot`.
                    let dst = unsafe { std::slice::from_raw_parts_mut((base_ptr + s * r_slot) as *mut u8, r_slot) };
                    let out = pack_q2_expert_into(model, &layers[li], e, dst);
                    // SAFETY: each worker writes disjoint index `i`.
                    unsafe { std::ptr::write(res_ptr.at(i), out) };
                }
            });
            for ((_, _, s), res) in assigned.iter().zip(results) {
                let (jg, jd, used) = res?;
                r.packed.insert(*s, (jg, jd, used));
            }
            let (packed, filled) = (r.packed.len(), r.fills - fills);
            r.hits = 0;
            (self.loads, self.load_ns, self.packed) = (0, 0, 0);
            tracing::info!(
                "cuda hybrid: RAM tier prepacked {packed} of {total} q2tp experts on CPU ({filled} read) in {:.1} s",
                t.elapsed().as_secs_f64()
            );
            return Ok(());
        }
        for li in 0..self.layers.len() {
            self.tick += 1;
            let l = &self.layers[li];
            let free = |&(e, x): &(usize, (usize, usize, usize))| l.fixed[e].is_none() && x.0 != usize::MAX;
            let want: Vec<(usize, (usize, usize, usize))> = match rank.as_ref().and_then(|r| r.get(li)) {
                Some(ids) => ids.iter().filter_map(|&e| l.experts.get(e).map(|&x| (e, x))).filter(free).collect(),
                None => l.experts.iter().copied().enumerate().filter(free).take(share).collect(),
            };
            let tick = self.tick;
            if crate::gpu::cold_banks(self.model.uid()) {
                // the layer in the file's order: expert by expert a cold disk of 450 MB/s gave 130
                let at = |i: usize| self.model.tensors.get(i).and_then(|t| Some((self.model.entry_abs_offset(t)?, t.nbytes as usize)));
                crate::expert_store::read_cold(&self.model, want.iter().flat_map(|&(_, (g, u, d))| [g, u, d]).filter_map(at).collect());
            }
            if let Some(r) = self.ram.as_mut() {
                r.fill_many(&self.model, li, &want, tick);
            }
            for &(e, _) in &want {
                // a fresh tick an expert: a layer wider than the slots builds too
                self.tick += 1;
                self.pack_left = usize::MAX;
                let packed = self.ram.as_ref().is_some_and(|r| r.at.get(&(li, e)).is_some_and(|t| r.packed.contains_key(t)));
                match self.layers[li].slot_of[e] {
                    Some(_) if packed => {}
                    // built before the tier held it: built again so it packs
                    Some(s) => {
                        self.ensure_rebuild(c, fx, li, e, s)?;
                    }
                    None => {
                        self.ensure(c, fx, li, e)?;
                    }
                }
            }
        }
        c.sync()?;
        let (packed, filled) = self.ram.as_ref().map_or((0, 0), |r| (r.packed.len(), r.fills - fills));
        if let Some(r) = self.ram.as_mut() {
            r.hits = 0;
        }
        (self.loads, self.load_ns, self.packed) = (0, 0, 0);
        tracing::info!(
            "cuda hybrid: RAM tier filled at load: {packed} of {total} experts in their card layout ({filled} read from the file) in {:.1} s",
            t.elapsed().as_secs_f64()
        );
        Ok(())
    }

    /// Expert `e` of layer `li`, already in slot `s`, built again from the
    /// RAM tier and its layout copied back (`prepack`).
    fn ensure_rebuild(&mut self, c: &Ctx, fx: &HFuncs, li: usize, e: usize, s: usize) -> Res<(HyJob, HyJob)> {
        let ids = self.layers[li].experts[e];
        let tick = self.tick;
        let raw = match self.ram.as_mut() {
            Some(r) => r.get(&self.model, li, e, ids, tick),
            None => None,
        };
        let Some(raw) = raw else { return Ok(self.jobs[s]) };
        let base = self.pool.ptr + (s * self.slot) as u64;
        let (jobs, used) = self.build(c, fx, li, e, s, Some(raw))?;
        if let (Some(t), Some(r)) = (self.ram.as_ref().and_then(|r| r.at.get(&(li, e)).copied()), self.ram.as_mut()) {
            if used > 0 && used <= r.slot {
                if let Some(dst) = r.arena.host_mut(t * r.slot, used) {
                    unsafe { get_async(dst, base, c.stream)? };
                    r.packed.insert(t, (rel_job(jobs.0, base), rel_job(jobs.1, base), used));
                }
            }
        }
        self.jobs[s] = jobs;
        self.put_jobs(c, li, e, jobs.0, jobs.1)?;
        Ok(jobs)
    }

    /// Whether another card holds expert `e` of stream layer `li` (`peers`).
    pub(super) fn on_peer(&self, li: usize, e: usize) -> bool {
        self.peers.iter().any(|p| p.at.contains_key(&(li, e)))
    }

    /// The slot a weight pointer lies in.
    fn slot_at(&self, w: u64) -> Option<usize> {
        let end = self.pool.ptr + (self.slots() * self.slot) as u64;
        (w >= self.pool.ptr && w < end).then(|| ((w - self.pool.ptr) as usize) / self.slot)
    }

    /// Expert `e` of stream layer `li` built into slot `s` from the file:
    /// the plan arena pointed at the slot, so the repack's planes land there.
    fn build(&self, c: &Ctx, fx: &HFuncs, li: usize, e: usize, s: usize, raw: Option<[(usize, usize); 3]>) -> Res<((HyJob, HyJob), usize)> {
        let l = &self.layers[li];
        let (g, u, d) = l.experts[e];
        let gw6 = |idx: usize| GraphW { idx, kind: 6, row_scale: &[], data: &[], prism: crate::gpu::GraphPrismOp::None, affine: false };
        let base = self.pool.ptr + (s * self.slot) as u64;
        let saved = (ARENA.with(|x| x.get()), ARENA_HOST.with(|x| x.get()), ARENA_EXP_DEV.with(|x| x.get()), ARENA_EXP_INIT.with(|x| x.get()), EXPERT_MAT.with(|x| x.get()));
        STAGE.with(|x| x.set((self.stage.ptr, self.stage.bytes, 0)));
        ARENA.with(|x| x.set((base, self.slot, 0)));
        ARENA_HOST.with(|x| x.set((0, 0, 0)));
        ARENA_EXP_DEV.with(|x| x.set(usize::MAX));
        ARENA_EXP_INIT.with(|x| x.set(0));
        EXPERT_MAT.with(|x| x.set(false));
        let r = (|| -> Res<(DevMat, DevMat)> {
            // from the RAM tier's page-locked copy when it holds the expert
            let tier = |k: usize| -> Option<&[u8]> {
                let (off, len) = raw?[k];
                let r = self.ram.as_ref()?;
                r.arena.host_read(off, len)
            };
            let pr = match (tier(0), tier(1)) {
                (Some(a), Some(b)) => Some((a, b)),
                _ => None,
            };
            let pm = pair_dev(c, fx, &self.model, &gw6(g), &gw6(u), l.inter, l.hidden, pr)?;
            let dm = one_dev(c, fx, &self.model, &gw6(d), l.hidden, l.inter, tier(2))?;
            Ok((pm, dm))
        })();
        let used = ARENA.with(|x| x.get().2);
        ARENA.with(|x| x.set(saved.0));
        ARENA_HOST.with(|x| x.set(saved.1));
        ARENA_EXP_DEV.with(|x| x.set(saved.2));
        ARENA_EXP_INIT.with(|x| x.set(saved.3));
        EXPERT_MAT.with(|x| x.set(saved.4));
        STAGE.with(|x| x.set((0, 0, 0)));
        let (pm, dm) = r?;
        let inside = |p: u64| p == 0 || (p >= base && p < base + self.slot as u64);
        if ![pm.w.ptr, pm.aux0(), pm.aux1(), dm.w.ptr, dm.aux0(), dm.aux1()].into_iter().all(inside) {
            return Err(format!("expert stream: expert {e} of a layer outgrew its {} MB slot", self.slot >> 20));
        }
        let job = |m: &DevMat, rows: usize, kind: i32, lim: f32| HyJob {
            w: m.w.ptr,
            aux0: m.aux0(),
            aux1: m.aux1(),
            y: 0,
            res: 0,
            rows: rows as i32,
            kind,
            blk0: 0,
            ystride: 0,
            xoff: 0,
            nr: 0,
            lim,
            pad: 0,
            ocf: 0,
        };
        Ok(((job(&pm, 2 * l.inter, pm.kind as i32 | 0x100 | l.act.0, l.act.1), job(&dm, l.hidden, dm.kind as i32, 0.0)), used))
    }

    /// Expert `e` of layer `li` on the card: its slot's jobs, built into a
    /// free slot or the least recently used one this call does not hold
    /// (its owner's table entries back to the marker).
    fn ensure(&mut self, c: &Ctx, fx: &HFuncs, li: usize, e: usize) -> Res<(HyJob, HyJob)> {
        if let Some(s) = self.layers[li].slot_of[e] {
            self.touch(s, self.tick);
            return Ok(self.jobs[s]);
        }
        let s = self.claim_slot(c)?;
        let t = std::time::Instant::now();
        let ids = self.layers[li].experts[e];
        let tick = self.tick;
        // built on another card: its slot copied over (the source never changes)
        let peer = self.peers.iter().find_map(|p| p.at.get(&(li, e)).map(|&(ps, g, d)| (p, p.base + (ps * p.slot) as u64, g, d)));
        let raw = match self.ram.as_mut() {
            Some(r) if peer.is_none() => r.get(&self.model, li, e, ids, tick),
            _ => None,
        };
        let base = self.pool.ptr + (s * self.slot) as u64;
        // the tier slot holding it, and its built layout when copied back
        let ts = self.ram.as_ref().filter(|_| raw.is_some() && tier_pack_on() && !self.keep_raw).and_then(|r| r.at.get(&(li, e)).copied());
        let packed = ts.and_then(|t| self.ram.as_ref().and_then(|r| r.packed.get(&t).copied()));
        let jobs = match (ts, packed, peer) {
            (_, _, Some((p, src, jg, jd))) => {
                c.copy_from(base, p.c, src, self.slot.min(p.slot))?;
                self.packed += 1;
                (at_job(jg, base), at_job(jd, base))
            }
            (Some(t), Some((jg, jd, used)), None) => {
                let r = self.ram.as_ref().ok_or("expert stream: no RAM tier")?;
                let src = r.arena.host_mut(t * r.slot, used).ok_or("expert stream: a packed tier slot past its block")?;
                // page-locked: the copy queues behind the work so far, no wait
                let tp = std::time::Instant::now();
                unsafe { put_async(base, &*src, c.stream)? };
                if super::prof_on() {
                    FIX_NS[4].fetch_add(0, Ordering::Relaxed);
                    PUT_NS.fetch_add(tp.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                self.packed += 1;
                (at_job(jg, base), at_job(jd, base))
            }
            _ => {
                let (jobs, used) = self.build(c, fx, li, e, s, raw)?;
                // the built layout back into the tier slot for the next time
                let pack = self.pack_left > 0;
                self.pack_left = self.pack_left.saturating_sub(1);
                if let (Some(t), Some(r), true) = (ts, self.ram.as_mut(), pack) {
                    if used > 0 && used <= r.slot {
                        if let Some(dst) = r.arena.host_mut(t * r.slot, used) {
                            unsafe { get_async(dst, base, c.stream)? };
                            r.packed.insert(t, (rel_job(jobs.0, base), rel_job(jobs.1, base), used));
                        }
                    }
                }
                jobs
            }
        };
        self.load_ns += t.elapsed().as_nanos() as u64;
        self.loads += 1;
        self.publish_slot(c, li, e, s, jobs)
    }

    /// Reserve an unpinned slot without touching plan tables (used by remote cards).
    fn try_claim_slot_local(&mut self) -> Option<(usize, Option<(usize, usize)>)> {
        let s = self.victim()?;
        let evicted = self.owner[s].take();
        if let Some((l2, e2)) = evicted {
            self.layers[l2].slot_of[e2] = None;
        }
        Some((s, evicted))
    }

    /// Publish a local slot without writing plan job tables (used by remote cards).
    fn publish_slot_local(&mut self, li: usize, e: usize, s: usize, jobs: (HyJob, HyJob)) {
        self.owner[s] = Some((li, e));
        self.jobs[s] = jobs;
        self.touch(s, self.tick);
        self.layers[li].slot_of[e] = Some(s);
    }

    /// Reserve an unpinned slot not used by this call, retiring the old jobs first.
    fn claim_slot(&mut self, c: &Ctx) -> Res<usize> {
        let s = self.victim().ok_or("expert stream: every slot holds an expert of this call")?;
        if let Some((l2, e2)) = self.owner[s].take() {
            let l = &mut self.layers[l2];
            l.slot_of[e2] = None;
            let (mut mg, mut md) = l.marker;
            mg.pad = e2 as i32 + 1;
            md.pad = e2 as i32 + 1;
            self.put_jobs(c, l2, e2, mg, md)?;
        }
        Ok(s)
    }

    /// The weights must already be ready or queued on `c.stream` before this call.
    fn publish_slot(&mut self, c: &Ctx, li: usize, e: usize, s: usize, jobs: (HyJob, HyJob)) -> Res<(HyJob, HyJob)> {
        self.owner[s] = Some((li, e));
        self.jobs[s] = jobs;
        self.touch(s, self.tick);
        self.layers[li].slot_of[e] = Some(s);
        self.put_jobs(c, li, e, jobs.0, jobs.1)?;
        Ok(jobs)
    }

    /// Expert `e`'s jobs into every plan's tables of layer `li`: queued
    /// copies from the page-locked ring (the stream drained and the ring
    /// rewound when full); without a ring, `StreamLayer::put`'s waits.
    fn put_jobs(&mut self, c: &Ctx, li: usize, e: usize, g: HyJob, d: HyJob) -> Res<()> {
        let sz = std::mem::size_of::<HyJob>();
        let need = 2 * self.layers[li].tables.len();
        if self.ring.is_none() || need > JOB_RING {
            return self.layers[li].put(e, g, d);
        }
        if self.ring_at + need > JOB_RING {
            c.sync()?;
            self.ring_at = 0;
        }
        let at = (e * sz) as u64;
        let ring = self.ring.as_ref().ok_or("expert stream: no job ring")?;
        for &(gt, dt) in &self.layers[li].tables {
            for (dst, j) in [(gt + at, g), (dt + at, d)] {
                let slot = ring.host_mut(self.ring_at * sz, sz).ok_or("expert stream: job ring overrun")?;
                // SAFETY: HyJob is repr(C) plain data
                slot.copy_from_slice(unsafe { std::slice::from_raw_parts(&j as *const HyJob as *const u8, sz) });
                unsafe { cu::memcpy_htod_async(dst, &*slot, c.stream).map_err(derr)? };
                self.ring_at += 1;
            }
        }
        self.ring_stream = c.stream as usize;
        Ok(())
    }

    /// Every queued job write done (before a table is written whole or released).
    fn drain_jobs(&mut self) -> Res<()> {
        if self.ring_stream != 0 {
            unsafe { cu::stream::synchronize(self.ring_stream as cs::CUstream) }.map_err(derr)?;
            self.ring_stream = 0;
            self.ring_at = 0;
        }
        Ok(())
    }

    /// A plan's job tables for layer `li` joined to the stream, written
    /// whole: the resident experts' jobs, the markers for the rest.
    fn register(&mut self, li: usize, gu_t: u64, dn_t: u64) -> Res<()> {
        self.drain_jobs()?;
        let l = &self.layers[li];
        let mark = |j: HyJob, e: usize| HyJob { pad: e as i32 + 1, ..j };
        let (tg, td): (Vec<HyJob>, Vec<HyJob>) = (0..l.experts.len())
            .map(|e| match (l.fixed.get(e).copied().flatten(), l.slot_of[e]) {
                (Some(j), _) => j,
                (None, Some(s)) => self.jobs[s],
                (None, None) => (mark(l.marker.0, e), mark(l.marker.1, e)),
            })
            .unzip();
        unsafe {
            super::htod(gu_t, &tg)?;
            super::htod(dn_t, &td)?;
        }
        self.layers[li].tables.push((gu_t, dn_t));
        Ok(())
    }
}

impl StreamLayer {
    /// Expert `e`'s jobs into every plan's tables of this layer.
    fn put(&self, e: usize, g: HyJob, d: HyJob) -> Res<()> {
        let at = (e * std::mem::size_of::<HyJob>()) as u64;
        for &(gt, dt) in &self.tables {
            unsafe {
                super::htod(gt + at, &[g])?;
                super::htod(dt + at, &[d])?;
            }
        }
        Ok(())
    }
}

impl Drop for MoeL {
    fn drop(&mut self) {
        // the stream outlives a plan: this plan's tables leave it
        if let Some((li, cell)) = &self.stream {
            if let Ok(mut g) = cell.lock() {
                if let Some(es) = g.as_mut() {
                    // no queued job write may land in the freed tables
                    let _ = es.drain_jobs();
                    let key = (self.gu_t.ptr, self.dn_t.ptr);
                    es.layers[*li].tables.retain(|&t| t != key);
                }
            }
        }
    }
}

impl Drop for ExpertStream {
    fn drop(&mut self) {
        if let Some(c) = super::ctx() {
            c.resident.fetch_sub(self.pool.bytes as u64, Ordering::Relaxed);
        }
        if debug() {
            let tot = self.loads + self.hits;
            eprintln!(
                "cuda hybrid expert stream: {} slots of {} MB, {} picks, {} built ({:.1}% hits), {:.1} ms a build",
                self.slots(),
                self.slot >> 20,
                tot,
                self.loads,
                if tot > 0 { self.hits as f64 * 100.0 / tot as f64 } else { 0.0 },
                self.load_ns as f64 / 1e6 / self.loads.max(1) as f64
            );
        }
    }
}

/// A model's host-routed MoE on the card (`moe_row`): the routed experts
/// through a stream of card slots, the shared experts resident, by their
/// gate tensor.
pub(super) struct RowMoe {
    stream: ExpertStream,
    shared: HashMap<usize, (DevMat, DevMat)>,
}

/// The card bytes of a quantized matrix (`build`'s sizing, one tensor).
fn card_bytes(model: &CmfModel, idx: usize, rows: usize, cols: usize) -> usize {
    use cortiq_core::TensorDtype as D;
    match model.tensors.get(idx).map(|e| e.dtype) {
        Some(D::Q1) => q1_layout(rows, cols).1,
        Some(D::Q1T) => q1_layout_of(rows, cols, true).1,
        Some(D::Q2TiledP) => q2_bytes(rows, cols),
        Some(D::Q4Tiled) => low_layout(rows, cols, 10).1,
        Some(D::Q8_2f | D::Q8Row) => i8_layout(rows, cols, 2).2,
        _ => planes_bytes(rows, cols),
    }
}

/// A routed FFN of one row on the card for a stack the host runs and routes
/// (GLM-5.3: mHC / KDA / DSA on the host): the picks built into the model's
/// stream slots (`ExpertStream`: least recently used giving way, the missing
/// ones' pages asked for at once), the shared expert kept on the card,
/// gate/up (SwiGLU, the layer's clamp in the pair epilogue) and down as job
/// lists over the row's planes, and the weighted sum (`hy_moe_combine`) back
/// to the host. `picks` are (expert, weight); `shared` its tensors, width
/// and weight.
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_row(
    model: &Arc<CmfModel>,
    experts: &[(usize, usize, usize)],
    shared: Option<((usize, usize, usize), usize, f32)>,
    inter: usize,
    limit: f32,
    x: &[f32],
    picks: &[(usize, f32)],
    out: &mut [f32],
) -> Res<()> {
    let c = super::ctx().ok_or("no CUDA context")?;
    let hidden = x.len();
    if experts.is_empty() || picks.is_empty() || out.len() != hidden || hidden % 32 != 0 || inter % 32 != 0 {
        return Err("moe_row: rows 32 wide, experts and picks".into());
    }
    if picks.iter().any(|&(e, _)| e >= experts.len()) {
        return Err("moe_row: a pick past the layer's experts".into());
    }
    let sinter = shared.map_or(inter, |(_, w, _)| w);
    let mut st = c.st.lock().unwrap();
    c.current()?;
    let st = &mut *st;
    let fx = match st.hyb.funcs.values().next() {
        Some(f) => f.clone(),
        None => {
            let f = Arc::new(load_funcs(c, 1, 128)?);
            st.hyb.funcs.insert((1, 128), f.clone());
            f
        }
    };
    // rows: the routed picks, then the shared expert
    let ns = picks.len() + shared.is_some() as usize;
    let pstride = hidden.max(inter).max(sinter).next_multiple_of(64);
    let hj = std::mem::size_of::<HyJob>();
    let xin = st.scr(c, "hy_mr_x", hidden * 4)?;
    let pp = [st.scr(c, "hy_mr_p0", pstride * 2)?, st.scr(c, "hy_mr_p1", pstride * 2)?, st.scr(c, "hy_mr_p2", pstride * 2)?];
    let qq = [st.scr(c, "hy_mr_q0", ns * pstride * 2 + 64)?, st.scr(c, "hy_mr_q1", ns * pstride * 2 + 64)?];
    let dns = st.scr(c, "hy_mr_dn", ns * hidden * 4)?;
    let gu_a = st.scr(c, "hy_mr_gu", ns * hj)?;
    let dn_a = st.scr(c, "hy_mr_dj", ns * hj)?;
    let wsel = st.scr(c, "hy_mr_w", ns * 4)?;
    let outb = st.scr(c, "hy_mr_out", hidden * 4)?;
    let uid = model.uid();
    if !st.hyb.row_moe.contains_key(&uid) {
        // the slots: the card's free memory less the reserve, a slot the
        // widest routed expert of the first layer seen
        let (g, _, d) = experts[0];
        let slot = (card_bytes(model, g, 2 * inter, hidden) + card_bytes(model, d, hidden, inter) + (16 << 10)).next_multiple_of(1 << 16);
        let mut keep = card_reserve();
        let free = super::card_free();
        // the trunk the host runs (its matvecs go to the card's dense arm)
        // keeps room beside the slots: everything but the routed experts, up
        // to half the card (`CMF_MOE_ROW_TRUNK=0` gives the slots all of it)
        if std::env::var("CMF_MOE_ROW_TRUNK").as_deref() != Ok("0") {
            let trunk: usize = model.tensors.iter().filter(|e| !e.name.contains(".experts.")).map(|e| e.nbytes as usize).sum();
            keep += (trunk + trunk / 10).min(free / 2);
        }
        let n = free.saturating_sub(keep + slot) / slot;
        // a call holds its picks and nothing else: a small card's few slots serve
        if n < 32 {
            return Err(format!("moe_row: room for {n} slots of {} MB", slot >> 20));
        }
        let stage = Buf::new(slot)?;
        let pool = Buf::new(n * slot)?;
        c.resident.fetch_add(pool.bytes as u64, Ordering::Relaxed);
        tracing::info!("cuda moe rows: {n} card slots of {} MB ({:.1} GB) for the routed experts", slot >> 20, (n * slot) as f64 / 1e9);
        let stream = ExpertStream {
            model: model.clone(),
            pool,
            stage,
            slot,
            owner: vec![None; n],
            jobs: vec![(job_zero(), job_zero()); n],
            last: vec![0; n],
            lru: (0..n).map(|s| std::cmp::Reverse((false, 0, s))).collect(),
            tick: 0,
            layers: Vec::new(),
            index: HashMap::new(),
            ram: ram_tier(model, experts, usize::MAX),
            loads: 0,
            packed: 0,
            ring: HostArena::new(JOB_RING * std::mem::size_of::<HyJob>()).ok(),
            ring_at: 0,
            pack_left: usize::MAX,
            ring_stream: 0,
            sm_seen: 0,
            sm_built: 0,
            pinned: 0,
            peers: Vec::new(),
            keep_raw: false,
            hits: 0,
            load_ns: 0,
        };
        st.hyb.row_moe.insert(uid, RowMoe { stream, shared: HashMap::new() });
    }
    let rm = st.hyb.row_moe.get_mut(&uid).ok_or("moe_row: the stream")?;
    let es = &mut rm.stream;
    let li = match es.index.get(&experts[0].0) {
        Some(&i) => i,
        None => {
            es.layers.push(StreamLayer {
                experts: experts.to_vec(),
                inter,
                hidden,
                tables: Vec::new(),
                act: (0, limit),
                marker: (job_zero(), job_zero()),
                slot_of: vec![None; experts.len()],
                fixed: Vec::new(),
            });
            es.index.insert(experts[0].0, es.layers.len() - 1);
            es.layers.len() - 1
        }
    };
    es.tick += 1;
    // the picks on the card hold their slots first; the missing ones' pages asked for at once
    let mut missing = Vec::new();
    for &(e, _) in picks {
        match es.layers[li].slot_of[e] {
            Some(s) => {
                es.touch(s, es.tick);
                es.hits += 1;
            }
            None => missing.push(e),
        }
    }
    if missing.len() > 1 {
        stream_will_need(&es.model, &es.layers[li], &missing, es.ram.as_ref().map(|r| (r, li)));
    }
    let mut rows: Vec<(HyJob, HyJob, f32, usize)> = Vec::with_capacity(ns);
    for &(e, w) in picks {
        let (g, d) = es.ensure(c, &fx, li, e)?;
        rows.push((g, d, w, inter));
    }
    if debug() && es.tick % 1024 == 0 {
        let tot = es.loads + es.hits;
        eprintln!(
            "cuda moe rows: {} slots of {} MB, {tot} picks, {} built ({:.1}% hits), {:.1} ms a build",
            es.slots(),
            es.slot >> 20,
            es.loads,
            es.hits as f64 * 100.0 / tot.max(1) as f64,
            es.load_ns as f64 / 1e6 / es.loads.max(1) as f64
        );
    }
    if let Some(((sg, su, sd), sw, weight)) = shared {
        if !rm.shared.contains_key(&sg) {
            let gw6 = |idx: usize| GraphW { idx, kind: 6, row_scale: &[], data: &[], prism: crate::gpu::GraphPrismOp::None, affine: false };
            let pm = pair_dev(c, &fx, model, &gw6(sg), &gw6(su), sw, hidden, None)?;
            let dm = one_dev(c, &fx, model, &gw6(sd), hidden, sw, None)?;
            c.resident.fetch_add(pm.held + dm.held, Ordering::Relaxed);
            rm.shared.insert(sg, (pm, dm));
        }
        let (pm, dm) = &rm.shared[&sg];
        let job = |m: &DevMat, rows: usize, kind: i32, lim: f32| HyJob {
            w: m.w.ptr,
            aux0: m.aux0(),
            aux1: m.aux1(),
            y: 0,
            res: 0,
            rows: rows as i32,
            kind,
            blk0: 0,
            ystride: 0,
            xoff: 0,
            nr: 0,
            lim,
            pad: 0,
            ocf: 0,
        };
        rows.push((job(pm, 2 * sw, pm.kind as i32 | 0x100, limit), job(dm, hidden, dm.kind as i32, 0.0), weight, sw));
    }
    // each row's outputs: its mid planes, its down rows
    let (bpd, hid_i, ps_i, one_i) = (hidden.div_ceil(16), hidden as i32, pstride as i32, 1i32);
    let (mut ga, mut da, mut ws) = (Vec::with_capacity(ns), Vec::with_capacity(ns), Vec::with_capacity(ns));
    for (s, (g, d, w, _)) in rows.iter().enumerate() {
        ga.push(HyJob { y: qq[0] + (s * pstride * 2) as u64, res: qq[1] + (s * pstride * 2) as u64, ystride: pstride as i32, xoff: 0, ..*g });
        da.push(HyJob { y: dns + (s * hidden * 4) as u64, res: 0, ystride: hidden as i32, xoff: (s * pstride) as i32, ..*d });
        ws.push(*w);
    }
    let pick = fx.mmp[nt_of(1)][0][1];
    let planes = Planes { p0: pp[0], p1: pp[1], p2: pp[2], stride: pstride };
    unsafe {
        cu::memcpy_htod_async(xin, x, c.stream).map_err(derr)?;
        split(c, &fx, &planes, xin, hidden, hidden, 1)?;
        // launches by width (the shared expert's may differ): a launch's
        // jobs count their blocks from the launch's first
        let mut s0 = 0;
        while s0 < ns {
            let w = rows[s0].3;
            let s1 = (s0..ns).find(|&s| rows[s].3 != w).unwrap_or(ns);
            let bpg = (2 * w).div_ceil(16);
            for s in s0..s1 {
                ga[s].blk0 = ((s - s0) * bpg) as i32;
                da[s].blk0 = ((s - s0) * bpd) as i32;
            }
            s0 = s1;
        }
        super::htod(gu_a, &ga)?;
        super::htod(dn_a, &da)?;
        super::htod(wsel, &ws)?;
        super::htod(outb, &vec![0f32; hidden])?;
        let mut s0 = 0;
        while s0 < ns {
            let w = rows[s0].3;
            let s1 = (s0..ns).find(|&s| rows[s].3 != w).unwrap_or(ns);
            let (k, bpg) = (s1 - s0, (2 * w).div_ceil(16));
            let (k_i, w_i) = (k as i32, w as i32);
            let (gp, dp) = (gu_a + (s0 * hj) as u64, dn_a + (s0 * hj) as u64);
            c.launch(pick, ((k * bpg) as u32, 1), 32 * 16, 0, kargs!(gp, k_i, pp[0], pp[1], pp[2], ps_i, one_i, hid_i))?;
            c.launch(pick, ((k * bpd) as u32, 1), 32 * 16, 0, kargs!(dp, k_i, qq[0], qq[1], qq[1], ps_i, one_i, w_i))?;
            s0 = s1;
        }
        let (nul, zero_i, ns_i) = (0u64, 0i32, ns as i32);
        c.launch(fx.moe_combine, (hidden.div_ceil(256) as u32, 1), 256, 0, kargs!(outb, dns, wsel, nul, nul, zero_i, one_i, hid_i, ns_i))?;
        cu::memcpy_dtoh_async(out, outb, c.stream).map_err(derr)?;
    }
    c.sync()
}

/// `MADV_WILLNEED` over the three tensors of each expert in `picks` the RAM
/// tier does not hold (its experts never read the mapping: asking for their
/// pages read the file again — the advice on evicted pages starts the reads
/// in the call, 20 of a Hy4-flash prompt chunk's 26 ms a layer).
fn stream_will_need(model: &CmfModel, l: &StreamLayer, picks: &[usize], ram: Option<(&RamTier, usize)>) {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("CMF_HYB_STREAM_WILLNEED").as_deref() != Ok("0")) {
            return;
        }
        let page = 4096usize;
        for &e in picks {
            if ram.is_some_and(|(r, li)| r.at.contains_key(&(li, e))) {
                continue;
            }
            let (g, u, d) = l.experts[e];
            for idx in [g, u, d] {
                let Some(entry) = model.tensors.get(idx) else { continue };
                let b = model.entry_bytes(entry);
                if b.is_empty() {
                    continue;
                }
                let p = b.as_ptr() as usize;
                let s = p & !(page - 1);
                // SAFETY: a range inside the model's read-only mapping;
                // MADV_WILLNEED only schedules read-ahead.
                unsafe {
                    libc::madvise(s as *mut libc::c_void, p + b.len() - s, libc::MADV_WILLNEED);
                }
            }
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let _ = (model, l, picks, ram);
}

/// `MADV_COLD` over the three tensors of each expert in `picks`: their file
/// pages the first the kernel reclaims (`CMF_HYB_STREAM_COLD=1`; off by
/// default — MiMo-V2.6's staged prompt decoded at 5.8 tokens/s with it, 6.7
/// without).
fn stream_cold(model: &CmfModel, l: &StreamLayer, picks: &[usize]) {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("CMF_HYB_STREAM_COLD").as_deref() == Ok("1")) {
            return;
        }
        const MADV_COLD: libc::c_int = 20;
        let page = 4096usize;
        for &e in picks {
            let Some(&(g, u, d)) = l.experts.get(e) else { continue };
            for idx in [g, u, d] {
                let Some(entry) = model.tensors.get(idx) else { continue };
                let b = model.entry_bytes(entry);
                if b.is_empty() {
                    continue;
                }
                let p = b.as_ptr() as usize;
                let s = p & !(page - 1);
                // SAFETY: a range inside the model's read-only mapping;
                // MADV_COLD only reorders the reclaim lists (ignored where it
                // does not apply).
                unsafe {
                    libc::madvise(s as *mut libc::c_void, p + b.len() - s, MADV_COLD);
                }
            }
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let _ = (model, l, picks);
}

/// After `hy_moe_select`: the call's slots read back, every pick of a
/// streamed expert not on the card built into a slot, and the patched jobs
/// written over the call's. A host round trip per routed layer — the price
/// of experts past the card and the host's room.
/// Whether the prompt path can take a streamed layer on the grouped path
/// (its chunk's picks staged after the top-k): the pool holds every expert of
/// it with room to spare, and either the streamed experts are at most twice
/// the host's room — past that a staged chunk reads every layer's bank from
/// the disk in turn and leaves the page cache the last layers' (MiMo-V2.6 on
/// the 46 GB pod: 6.7 tokens/s after a staged prompt, 10.8 after the small
/// path) — or the small path's prompt chunks so far built most of their
/// picks: the router spreads them past the slots and every chunk rebuilds
/// them (MiniMax-M3.1 on the whole A40: a 512-token prompt's first token in
/// 363 s on the small path, 35 s staged, and decode 1.0 against 1.27
/// tokens/s). The same expected spread (51 of 128 picks a 16-row chunk over
/// 29 slots a layer; MiMo 102 of 256 over 57) gave MiMo 54 s, so the stream
/// measures it. `CMF_HYB_STREAM_STAGE=0`: the small path a chunk at a time;
/// `=1`: staged whatever the size.
fn stream_stageable(m: &MoeL) -> bool {
    let mode = std::env::var("CMF_HYB_STREAM_STAGE");
    if mode.as_deref() == Ok("0") {
        return false;
    }
    let Some((li, cell)) = &m.stream else { return false };
    let Ok(g) = cell.lock() else { return false };
    let Some(es) = g.as_ref() else { return false };
    if !es.layers.get(*li).is_some_and(|l| es.slots() >= l.experts.len() + l.experts.len() / 2) {
        return false;
    }
    if mode.as_deref() == Ok("1") {
        return true;
    }
    // the host's room as the stream found it: what is left plus its RAM tier
    static ROOM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let room = *ROOM.get_or_init(|| host_room() + es.ram.as_ref().map_or(0, |r| r.owner.len() * r.slot));
    let streamed: usize = es.layers.iter().map(|l| l.experts.len()).sum::<usize>().saturating_mul(es.slot);
    if streamed <= room.saturating_mul(2) {
        return true;
    }
    // the small path's chunks so far built most of their picks
    if es.sm_seen >= 4096 && es.sm_built * 2 > es.sm_seen {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::info!(
                "cuda hybrid: prompt chunks staged: the small path built {} of {} picks",
                es.sm_built,
                es.sm_seen
            )
        });
        return true;
    }
    if es.sm_seen >= 4096 {
        static KEPT: std::sync::Once = std::sync::Once::new();
        KEPT.call_once(|| tracing::info!("cuda hybrid: prompt chunks on the small path: it built {} of {} picks", es.sm_built, es.sm_seen));
    }
    false
}

/// A prompt chunk's streamed layer on the grouped path, after its top-k:
/// the card's queued work done (the picks read back), then the chunk's
/// picked experts `picked` on the card — the RAM tier filled for the
/// missing ones at once, their builds — so its job tables hold them.
unsafe fn stream_stage(c: &Ctx, fx: &HFuncs, m: &MoeL, picked: &[(usize, usize)]) -> Res<()> {
    let Some((li, cell)) = &m.stream else { return Ok(()) };
    let mut guard = cell.lock().map_err(|_| "expert stream poisoned")?;
    let es = guard.as_mut().ok_or("expert stream not filled")?;
    es.tick += 1;
    let n = es.layers[*li].experts.len();
    let mut missing = Vec::new();
    for e in picked.iter().map(|&(e, _)| e).filter(|&e| e < n) {
        if es.layers[*li].fixed.get(e).copied().flatten().is_some() {
            continue;
        }
        match es.layers[*li].slot_of[e] {
            Some(s) => es.touch(s, es.tick),
            None => missing.push(e),
        }
    }
    if missing.len() > 1 {
        stream_will_need(&es.model, &es.layers[*li], &missing, es.ram.as_ref().map(|r| (r, *li)));
        let want: Vec<(usize, (usize, usize, usize))> = missing.iter().map(|&e| (e, es.layers[*li].experts[e])).collect();
        let (model, tick) = (es.model.clone(), es.tick);
        if let Some(r) = es.ram.as_mut() {
            r.fill_many(&model, *li, &want, tick);
        }
    }
    // only the ranks the layer keeps copy their layout back into the tier:
    // the rest give way first, and their copies would cost the prompt the
    // bus time of a second read (Ornith within 24 GB: TTFT 12.3 s against 10.5)
    let layers_n = es.layers.len().max(1);
    let keep_n = (es.slots() / layers_n).max(16) + es.ram.as_ref().map_or(0, |r| (r.owner.len() / layers_n).max(16));
    let ranks: HashMap<usize, usize> = picked.iter().enumerate().map(|(i, &(e, _))| (e, i)).collect();
    for e in missing {
        es.pack_left = usize::from(ranks.get(&e).is_some_and(|&r| r < keep_n));
        let r = es.ensure(c, fx, *li, e);
        es.pack_left = usize::MAX;
        r?;
    }
    // the layer keeps its share of the slots for the tokens to come, the
    // experts of its last rows; the rest give way first to the layers after it (the
    // chunk's kernels, queued ahead of any build that takes their slots, still
    // read them) — staging layer after layer otherwise left the decode the last
    // layers' experts only
    let layers = es.layers.len().max(1);
    let share = (es.slots() / layers).max(16);
    for &(e, _) in picked.iter().filter(|&&(e, _)| e < n).skip(share) {
        if let Some(s) = es.layers[*li].slot_of[e] {
            es.touch(s, 1);
        }
    }
    // and the RAM tier its share past those: every chunk copies the layer's
    // picks through the tier, which otherwise kept the last layers' experts
    // only and sent the decode's misses of the others to the disk
    let mut tier_share = 16;
    if let Some(r) = es.ram.as_mut() {
        tier_share = (r.owner.len() / layers).max(16);
        let keep = share + tier_share;
        for &(e, _) in picked.iter().filter(|&&(e, _)| e < n).skip(keep) {
            r.demote(*li, e);
        }
    }
    // and the file's pages: those of the experts the slots and the tier hold
    // and of the ranks past the next tier-sized share go first, so the page
    // cache keeps every layer's next experts instead of the last layers'
    // whole banks (the decode's misses of the others read the disk)
    let ranked: Vec<usize> = picked.iter().map(|&(e, _)| e).filter(|&e| e < n).collect();
    let warm = (share + tier_share)..(share + 2 * tier_share);
    let cold: Vec<usize> = ranked.iter().enumerate().filter(|(i, _)| !warm.contains(i)).map(|(_, &e)| e).collect();
    stream_cold(&es.model, &es.layers[*li], &cold);
    Ok(())
}

unsafe fn stream_fix(c: &Ctx, fx: &HFuncs, m: &MoeL, mb: &MoeBufs, s_n: usize) -> Res<()> {
    let Some((li, cell)) = &m.stream else { return Ok(()) };
    let mut guard = cell.lock().map_err(|_| "expert stream poisoned")?;
    let es = guard.as_mut().ok_or("expert stream not filled")?;
    let (mut ga, mut da) = (vec![job_zero(); s_n], vec![job_zero(); s_n]);
    let tf = std::time::Instant::now();
    unsafe {
        cu::memcpy_dtoh_async(&mut ga, mb.gu_a.ptr, c.stream).map_err(derr)?;
        cu::memcpy_dtoh_async(&mut da, mb.dn_a.ptr, c.stream).map_err(derr)?;
    }
    c.sync()?;
    let prof = super::prof_on();
    if prof {
        FIX_NS[0].fetch_add(tf.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    let tf = std::time::Instant::now();
    es.tick += 1;
    // the picks already on the card hold their slots for this call first
    let (hits0, loads0) = (es.hits, es.loads);
    for j in ga.iter().filter(|j| j.rows > 0 && j.w != 0) {
        if let Some(s) = es.slot_at(j.w) {
            es.touch(s, es.tick);
            es.hits += 1;
        }
    }
    // the missing experts' pages asked for at once: the kernel reads them
    // with large asynchronous requests while the first ones build, instead
    // of faulting each in page by page (`CMF_HYB_STREAM_WILLNEED=0` off)
    let missing: Vec<usize> = ga
        .iter()
        .filter(|g| g.rows > 0 && g.w == 0)
        .map(|g| (g.pad - 1) as usize)
        .filter(|&e| e < es.layers[*li].experts.len() && es.layers[*li].slot_of[e].is_none())
        .collect();
    if missing.len() > 1 {
        stream_will_need(&es.model, &es.layers[*li], &missing, es.ram.as_ref().map(|r| (r, *li)));
        // and copied into the RAM tier together before the builds read them
        let want: Vec<(usize, (usize, usize, usize))> = missing.iter().map(|&e| (e, es.layers[*li].experts[e])).collect();
        let (model, tick) = (es.model.clone(), es.tick);
        if let Some(r) = es.ram.as_mut() {
            r.fill_many(&model, *li, &want, tick);
        }
    }
    let mut changed = false;
    for (g, d) in ga.iter_mut().zip(da.iter_mut()) {
        if g.rows == 0 || g.w != 0 {
            continue;
        }
        let e = (g.pad - 1) as usize;
        if e >= es.layers[*li].experts.len() {
            return Err(format!("expert stream: a pick of expert {e} past the layer's"));
        }
        let (gj, dj) = es.ensure(c, fx, *li, e)?;
        (g.w, g.aux0, g.aux1, g.kind) = (gj.w, gj.aux0, gj.aux1, gj.kind);
        (d.w, d.aux0, d.aux1, d.kind) = (dj.w, dj.aux0, dj.aux1, dj.kind);
        changed = true;
        if prof {
            FIX_NS[3].fetch_add(1, Ordering::Relaxed);
            FIX_NS[4].fetch_add(2 * es.layers[*li].tables.len() as u64, Ordering::Relaxed);
        }
    }
    if prof {
        FIX_NS[5].fetch_add(tf.elapsed().as_nanos() as u64, Ordering::Relaxed);
        c.sync()?;
        FIX_NS[1].fetch_add(tf.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    let tf = std::time::Instant::now();
    if changed {
        unsafe {
            super::htod(mb.gu_a.ptr, &ga)?;
            super::htod(mb.dn_a.ptr, &da)?;
        }
    }
    if prof {
        FIX_NS[2].fetch_add(tf.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    // a prompt chunk's rows (more slots than one row picks)
    let used = ga.iter().filter(|j| j.rows > 0).count();
    if used > m.k {
        es.sm_seen += (es.hits - hits0) + (es.loads - loads0);
        es.sm_built += es.loads - loads0;
    }
    // (a plan lives as long as the process: the running count, not a summary at drop)
    if debug() && es.tick % 1024 == 0 {
        let tot = es.loads + es.hits;
        eprintln!(
            "cuda hybrid expert stream: {} slots of {} MB, {tot} picks, {} built ({:.1}% hits, {} copied whole), {:.1} ms a build, RAM tier {}",
            es.slots(),
            es.slot >> 20,
            es.loads,
            es.hits as f64 * 100.0 / tot.max(1) as f64,
            es.packed,
            es.load_ns as f64 / 1e6 / es.loads.max(1) as f64,
            es.ram.as_ref().map_or("off".to_string(), |r| format!("{} slots, {} hits / {} fills", r.owner.len(), r.hits, r.fills))
        );
    }
    Ok(())
}

/// The routed FFN's per-call rows (`NMAX` rows, `smax` slots), one set a plan.
struct MoeBufs {
    logits: Buf,
    sg: Buf,
    wsel: Buf,
    gu_a: Buf,
    dn_a: Buf,
    qq: [Buf; 2],
    dns: Buf,
    dsh: Buf,
    smax: usize,
    /// Latent experts' rows: the latent (f32), its planes, the mixture (f32)
    /// and its planes (`latent` wide; empty without latent experts).
    lat: Option<(Buf, [Buf; 3], Buf, [Buf; 3])>,
    /// Compact slots (`hy_moe_compact`, latent experts): a compact row's call
    /// row, a call row's compact rows and weights, the compact input planes.
    cmp: Option<(Buf, Buf, Buf, [Buf; 2])>,
    k: usize,
    /// Self-resetting finished-block counter for `hy_moe_route1` / `hy_moe_route1_l`.
    route_cnt: Buf,
}

/// A hybrid stack resolved for the card.
pub(super) struct HPlan {
    /// Hy4-flash's kernels for many rows (`hy4_rows`; None: the small path alone).
    hy4: Option<Arc<hy4_rows::Fx>>,
    /// The sandwich norms of a few rows by `hy_norm_add2` (`few_rows`).
    norm_spread: bool,
    /// Unique among the plans of the process (graph keys hold it).
    id: u64,
    /// The call records of the attention layers (8 words each).
    ci: Buf,
    /// The counters of the folded launches (`hy_values_fin`, `norm_tail`).
    fold_cnt: Buf,
    /// The norms behind the matvecs (`HLayer::tails` points into it).
    _fold_tails: Buf,
    sig: Vec<usize>,
    consts: Vec<(usize, usize, u64)>,
    fx: Arc<HFuncs>,
    layers: Vec<HLayer>,
    lm: Option<Head>,
    final_norm: Option<Arc<Buf>>,
    invf: Vec<f32>,
    /// The other rotations (other layers' frequencies and YaRN amplitude; their
    /// rows follow the call's in `tab`, a table after the other).
    invf_local: Vec<(Vec<f32>, f32)>,
    /// Prism's activation boundary at every input site (a Prism file).
    prism: Option<PrismPlan>,
    /// The widest head of the stack (a layer of its own geometry).
    hdmax: usize,
    /// SenseNova-Loop's mHC streams (the stack's geometry and rows).
    mhc: Option<MhcPlan>,
    dash: Option<DashBufs>,
    /// Maxwell's block route: the small path's index queries and block sets.
    route: Option<RouteBufs>,
    /// The slot of the pairs past the card (`HLayer::turn`).
    turns: Option<Arc<PairSlot>>,
    /// Ripple's value residual: the call's embedding rows `[NMAX][hidden]`
    /// and V's input planes.
    vres: Option<(Buf, [Buf; 3])>,
    kda: Option<KdaBufs>,
    mla: Option<MlaBufs>,
    dsa: Option<DsaBufs>,
    /// Narrow-V layers' rows: V before widening (f32) and the cut output planes.
    narrow: Option<(Buf, [Buf; 2])>,
    /// A Looped Transformer: the layers after which the final norm is applied
    /// to the stream (`loop_norm_at`), and its weights.
    loop_norm: Vec<usize>,
    loop_w: Option<Arc<Buf>>,
    /// Some layer's head geometry is its own (its kernels a module of their own).
    own_geom: bool,
    half: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    hpk: usize,
    hidden: usize,
    gemma: bool,
    eps: f32,
    scale: f32,
    // the small path's rows (NMAX each), fixed: the job tables hold them
    h: Buf,
    xn: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    qg: Buf,
    gate: Buf,
    #[allow(dead_code)]
    ao: Buf,
    qkv: Buf,
    z: Buf,
    o: Buf,
    of: Buf,
    logits: Buf,
    tab: Buf,
    #[allow(dead_code)]
    ids: Buf,
    /// The bf16 planes every tensor-core launch reads (`NMAX` rows of
    /// `pstride` each).
    pp: [Buf; 3],
    /// The FFN middle's two planes.
    qq: [Buf; 2],
    pstride: usize,
    qrow: usize,
    cdmax: usize,
    vdmax: usize,
    nvmax: usize,
    moe: Option<MoeBufs>,
    yo: Buf,
    hgv: Buf,
    /// Routed experts streamed through card slots (graphs off: the host
    /// patches the jobs after each layer's router).
    stream: Option<StreamCell>,
    /// Active parallel MoE execution across P2P peer cards (shared across prompt and token plans).
    peer_exec: Arc<Vec<PeerExec>>,
    c0_arena: (u64, u64),
    c0_gu_a: Option<Buf>,
    c0_dn_a: Option<Buf>,
    c0_act_cnt: Option<Buf>,
    /// Hy4-flash's Engram rows: per Engram layer the call's memory rows
    /// (f32, uploaded before a call), their planes, the projections
    /// `[row][(1 + ns)·hidden]` and the rows' on flags; the memory width.
    engram: Option<EngBufs>,
}

struct EngBufs {
    mem: Vec<Buf>,
    planes: [Buf; 3],
    proj: Buf,
    on: Vec<Buf>,
    dim: usize,
}

/// One GDN layer's recurrent state on the card, with what a verify window
/// needs to step back.
struct GdnState {
    dims: (usize, usize, usize, usize, usize),
    /// The allocation the buffers below are views into (one a layer: the card
    /// rounds each allocation up, and five of the seven are small).
    _all: Buf,
    s: Buf,
    ring: Buf,
    next_pos: usize,
    // the window's tape: raw rows (`t_stride` floats apart), conv rows,
    // gates (NMAX rows each)
    t_qkv: Buf,
    t_stride: usize,
    t_cq: Buf,
    t_gb: Buf,
    s_save: Buf,
    ring_save: Buf,
    /// (first position, rows) of the last window that kept a tape.
    tape: Option<(usize, usize)>,
    /// A copy of `[s | ring]` at a prompt position (`gdn_snapshot`): the
    /// next turn of a chat goes back there instead of reading the
    /// conversation again.
    snap: Option<(usize, Buf, Buf)>,
}

#[derive(Default)]
pub(super) struct HState {
    /// Hy4-flash's kernels for many rows (`hy4_rows`).
    hy4_fx: Option<Arc<hy4_rows::Fx>>,
    funcs: HashMap<(usize, usize), Arc<HFuncs>>,
    /// q4tp weights in the tensor-core layout.
    mats: HashMap<(u64, usize), Arc<DevMat>>,
    /// Gate/up pairs (`hmat_pair`) by (model, gate, up).
    pairs: HashMap<(u64, usize, usize), Arc<DevMat>>,
    /// f32 working matrices (a soft skill blend's) as int8 tiles (`hmat_q`),
    /// by (gate or matrix address, up address or 0, values): the
    /// fingerprint of their values beside them.
    f32q: HashMap<(usize, usize, usize), (u64, Arc<DevMat>)>,
    /// q8_2f payloads of f32 working matrices encoded ahead of a plan build
    /// (`f32_q8_prepare`), by (address, values), taken by `f32_q8`.
    f32q_bytes: HashMap<(usize, usize), Vec<u8>>,
    /// The far fields of sealed layers (turbo files), by sequence and layer.
    o1: HashMap<(u64, usize), HO1>,
    /// The exact rows of sealed layers, kept for the conversation's next turn (`mirror_out`).
    pub(super) aside: HashMap<(u64, usize), KvMirror>,
    /// K/V mirrors this arm keeps in f16 (by sequence and layer): a mirror's
    /// `row` counts f32 slots, half its f16 values.
    pub(super) half: std::collections::HashSet<(u64, usize)>,
    /// `rows_matvec`'s job tables, by tensor, with the output they point at.
    rowsets: HashMap<(u64, usize), (MmaSet, u64)>,
    /// The restore tables of `spec_restore`, by sequence: the layers' state
    /// pointers (7 a layer) and the keys they were made for.
    rtabs: HashMap<u64, (Buf, Vec<(u64, usize)>)>,
    /// Recorded small-path graphs by (plan, sequence, layer base, rows, tape,
    /// head).
    graphs: HashMap<(u64, u64, usize, usize, bool, bool, u64), GraphRec>,
    plans: HashMap<(u64, usize, usize, bool), Arc<HPlan>>,
    gdn: HashMap<(u64, usize), GdnState>,
    /// DSA layers' caches (GLM-5.3), by sequence and layer.
    dsa: HashMap<(u64, usize), DsaState>,
    /// DASH layers' open blocks (three, the router's keys) and block
    /// summaries, by sequence and layer.
    dash: HashMap<(u64, usize), (Buf, Buf)>,
    /// Block-routed layers' index keys (Maxwell), by sequence and layer.
    route: HashMap<(u64, usize), RouteState>,
    /// The MTP draft chain's table and norms (`mtp_chain`).
    chain: Option<ChainRes>,
    /// Plan builds' weight arenas (the matrices in them are views).
    arenas: Vec<Buf>,
    /// Their overflow in mapped host memory.
    host_arenas: Vec<HostArena>,
    /// Resident expert arenas on P2P peer cards.
    peer_arenas: Vec<PeerArena>,
    /// Shared active parallel MoE execution handles keyed by model uid: (c0_arena, peer_exec).
    peer_execs: HashMap<u64, ((u64, u64), Arc<Vec<PeerExec>>)>,
    /// The dense pairs past the card that take turns in a slot, by model.
    pair_slots: HashMap<u64, Arc<PairSlot>>,
    /// The positions the next plan leaves room for on a card short of it, and those each such model's plan did
    /// (`tight_rows`).
    rows_wanted: usize,
    rows_left: HashMap<u64, usize>,
    /// A model's expert stream (`ExpertStream`), shared by its plans (the
    /// prompt's and the tokens'): one pool of card slots, every plan's job
    /// tables kept in step.
    streams: HashMap<u64, std::sync::Weak<std::sync::Mutex<Option<ExpertStream>>>>,
    /// Host-routed MoE rows (`moe_row`, GLM-5.3) by model: their stream of
    /// card slots and the shared experts kept on the card.
    row_moe: HashMap<u64, RowMoe>,
    /// The chain's eh_proj job tables by (plan, tensor): their output is
    /// that plan's `h`.
    chain_sets: HashMap<(u64, usize), MmaSet>,
}

/// The draft chain's resources for one model and shortlist: the shortlist
/// rows of the embedding (a draft's token is always one of them), repacked
/// for the tensor-core layout, and the block input's two norms.
struct ChainRes {
    key: (u64, usize, usize, u64, u64),
    emb: DevMat,
    enorm: Buf,
    hnorm: Buf,
}

/// Does this stack belong to the hybrid arm? (A GDN layer, or full attention
/// with Q/K norms or the element-wise output gate.) An empty stack with a
/// head goes here when the dense arm's attention kernels cannot take the
/// geometry.
/// A Clover block preview is active over this stack (its GDN layers' preview
/// operator, which the arm has no kernels for; a cached plan is causal).
fn previewing(layers: &[GraphLayer]) -> bool {
    crate::gpu::block_preview().is_some() && layers.iter().any(|l| matches!(&l.attn, GraphAttn::Gdn { preview: Some(_), .. }))
}

/// Every stack tries the hybrid arm first (the dense arm's plain attention
/// stacks included); `CMF_CUDA_HYB_ALL=0` keeps those on the dense arm.
pub(super) fn all_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // the arm's kernels are built on bf16 and the m16n8k16 tensor-core shape (Ampere, sm_80, and later): on Volta
    // and Turing a plain stack goes straight to the dense arm instead of failing the arm's build first
    *ON.get_or_init(|| super::cc_major() >= 8 && std::env::var("CMF_CUDA_HYB_ALL").as_deref() != Ok("0"))
}

pub(super) fn wants(layers: &[GraphLayer], nh: usize, nkv: usize, hd: usize) -> bool {
    if layers.is_empty() {
        let hpk = if nkv > 0 { nh / nkv } else { 0 };
        return 8 * hpk * hd * 4 > 44_000;
    }
    layers.iter().any(|l| match &l.attn {
        GraphAttn::Gdn { .. } | GraphAttn::Kda { .. } | GraphAttn::Mla { .. } => true,
        GraphAttn::Full { q_norm, k_norm, output_gate, .. } => *output_gate || q_norm.is_some() || k_norm.is_some(),
        _ => false,
    })
}

/// A dense FFN gate's rows (the layer's width): the file's shape, or an f32
/// working matrix's (a soft skill blend's, `f32_q8`) over the model width.
fn ffn_rows(model: &CmfModel, gw: &GraphW, hidden: usize) -> Option<usize> {
    if gw.kind == 4 {
        return (hidden > 0 && !gw.data.is_empty() && gw.data.len() % hidden == 0).then(|| gw.data.len() / hidden);
    }
    rows_of(model, gw)
}

fn rows_of(model: &CmfModel, gw: &GraphW) -> Option<usize> {
    if gw.kind == 4 {
        return None;
    }
    model.tensors.get(gw.idx).and_then(|e| e.shape.first().copied())
}

#[allow(clippy::too_many_arguments)]
fn hsig(
    model: &Arc<CmfModel>,
    layers: &[GraphLayer],
    lm: Option<(&GraphW, usize)>,
    final_norm: &[f32],
    nh: usize,
    nkv: usize,
    hd: usize,
    rd: usize,
    hidden: usize,
    gemma: bool,
    invf: &[f32],
) -> Vec<usize> {
    let mut s = Vec::with_capacity(layers.len() * 24 + 16);
    let w = |s: &mut Vec<usize>, gw: &GraphW| s.extend([gw.idx, gw.kind as usize, gw.data.as_ptr() as usize, gw.data.len()]);
    let f = |s: &mut Vec<usize>, d: &[f32]| s.extend([d.as_ptr() as usize, d.len()]);
    s.extend([model.uid() as usize, nh, nkv, hd, rd, hidden, gemma as usize]);
    f(&mut s, invf);
    // by content: a verify passes a fresh copy of the final norm every round
    s.extend([final_norm.len(), crate::gpu::fp_f32(final_norm) as usize]);
    if let Some((gw, rows)) = lm {
        w(&mut s, gw);
        s.push(rows);
    }
    for l in layers {
        f(&mut s, l.input_norm);
        f(&mut s, l.post_norm);
        match &l.attn {
            GraphAttn::Gdn { qkv, z, a, b, out, conv1d, a_log, dt_bias, norm, nv, nk, dk, dv, kk, .. } => {
                s.push(1);
                for g in [qkv, z, a, b, out] {
                    w(&mut s, g);
                }
                for d in [*conv1d, *a_log, *dt_bias, *norm] {
                    f(&mut s, d);
                }
                s.extend([*nv, *nk, *dk, *dv, *kk]);
            }
            GraphAttn::Full { wq, wk, wv, wo, q_norm, k_norm, output_gate, late_qk_norm, bias, head_gate, geom, .. } => {
                s.push(2);
                if let Some(g) = geom {
                    s.extend([8, g.window.unwrap_or(0)]);
                    // a DASH router: its weights (by address) and constants; the
                    // call's candidates and angles go up a call at a time
                    if let Some(d) = &g.dash {
                        s.extend([9, d.block, d.k, d.local_blocks, d.idx_scale.to_bits() as usize, d.floor.to_bits() as usize, d.sigma.to_bits() as usize]);
                        for w in [d.qk_proj, d.q_norm, d.k_norm, d.head_cls] {
                            f(&mut s, w);
                        }
                    }
                }
                if let Some(g) = head_gate {
                    s.push(7);
                    w(&mut s, g);
                }
                for g in [wq, wk, wv, wo] {
                    w(&mut s, g);
                }
                f(&mut s, q_norm.unwrap_or(&[]));
                f(&mut s, k_norm.unwrap_or(&[]));
                s.push(*output_gate as usize);
                s.push(*late_qk_norm as usize);
                for d in bias.map_or([&[][..]; 3], |(a, b, c)| [a, b, c]) {
                    f(&mut s, d);
                }
            }
            GraphAttn::ShortConv { inp, out, taps, kernel, .. } => {
                s.push(6);
                w(&mut s, inp);
                w(&mut s, out);
                f(&mut s, taps);
                s.push(*kernel);
            }
            GraphAttn::Kda { q, k, v, conv_q, conv_k, conv_v, f_a, f_b, dt_bias, a_log, b, g_a, g_b, o_norm, out, nh, dk, dv, kk, lower_bound, .. } => {
                s.extend([10, *nh, *dk, *dv, *kk, lower_bound.map_or(0, |v| v.to_bits() as usize + 1)]);
                for g in [q, k, v, f_a, f_b, b, g_a, out] {
                    w(&mut s, g);
                }
                if let Some(g) = g_b {
                    w(&mut s, g);
                }
                for d in [*conv_q, *conv_k, *conv_v, *dt_bias, *a_log, *o_norm] {
                    f(&mut s, d);
                }
            }
            GraphAttn::Mla { q_a, q_a_norm, q, kv_a, kv_a_norm, kv_b, o, nh, rope, nope, v_dim, lora, scale, no_rope, .. } => {
                s.extend([11, *nh, *rope, *nope, *v_dim, *lora, scale.to_bits() as usize, *no_rope as usize]);
                for g in [q, kv_a, kv_b, o] {
                    w(&mut s, g);
                }
                if let Some(g) = q_a {
                    w(&mut s, g);
                }
                f(&mut s, q_a_norm.unwrap_or(&[]));
                f(&mut s, kv_a_norm);
            }
            _ => s.push(3),
        }
        match &l.ffn {
            GraphFfn::Dense { gate, up, down, .. } => {
                for g in [gate, up, down] {
                    w(&mut s, g);
                }
            }
            GraphFfn::Moe { router, shared_gate, experts, n_exp, top_k, inter, norm_topk, sigmoid, bias, detached_shared, shared_gated, route_scale, .. } => {
                s.extend([4, *n_exp, *top_k, *inter, *norm_topk as usize, *sigmoid as usize, *shared_gated as usize, route_scale.to_bits() as usize]);
                w(&mut s, router);
                w(&mut s, shared_gate);
                for &(g, u, d) in experts.iter() {
                    s.extend([g, u, d]);
                }
                if let Some(d) = detached_shared {
                    s.extend([d.gate.idx, d.up.idx, d.down.idx, d.width]);
                }
                f(&mut s, bias.unwrap_or(&[]));
            }
            _ => s.push(5),
        }
        f(&mut s, l.attn_out_norm.unwrap_or(&[]));
        f(&mut s, l.ffn_out_norm.unwrap_or(&[]));
        s.push(l.layer_scale.map_or(0, |v| v.to_bits() as usize + 1));
    }
    s
}

#[allow(clippy::too_many_arguments)]
fn build(
    c: &Ctx,
    st: &mut State,
    model: &Arc<CmfModel>,
    layers: &[GraphLayer],
    lm: Option<(&GraphW, usize)>,
    final_norm: &[f32],
    nh: usize,
    nkv: usize,
    hd: usize,
    rd: usize,
    hidden: usize,
    gemma: bool,
    eps: f32,
    scale: f32,
    invf: &[f32],
    sig: Vec<usize>,
    loop_norm: &[usize],
) -> Res<HPlan> {
    if nkv == 0 || nh % nkv != 0 || (layers.is_empty() && lm.is_none()) {
        return Err("empty stack or head geometry".into());
    }
    let prism = prism_plan(model, layers, lm)?;
    f32_q8_prepare(st, layers, hidden);
    if hidden % 32 != 0 {
        return Err("hidden width not a multiple of 32".into());
    }
    let hpk = nh / nkv;
    // a layer-less head pass turns nothing
    let rd = if layers.is_empty() { 0 } else { rd };
    if rd % 2 != 0 || rd > hd || invf.len() < rd / 2 {
        return Err(format!("rotary width {rd}"));
    }
    let half = rd / 2;
    let fx = match st.hyb.funcs.get(&(hpk, hd)) {
        Some(f) => f.clone(),
        None => {
            let t = std::time::Instant::now();
            let f = Arc::new(load_funcs(c, hpk, hd)?);
            tracing::info!("cuda hybrid kernels compiled in {:.1} s", t.elapsed().as_secs_f64());
            st.hyb.funcs.insert((hpk, hd), f.clone());
            f
        }
    };
    let mut consts = Vec::new();
    let mut note = |d: &[f32]| consts.push((d.as_ptr() as usize, d.len(), crate::gpu::fp_f32(d)));
    // geometry first: the row buffers the job tables point into
    let mut qrow = nh * hd;
    // the widest attention a layer of its own geometry (Gemma-4's global
    // layers: one KV head of 512) takes: K/V rows, head width
    let (mut kvmax, mut hdmax) = (nkv * hd, hd);
    let (mut cdmax, mut vdmax, mut nvmax, mut intermax) = (0usize, 0usize, 0usize, 0usize);
    let (mut moe_e, mut moe_k) = (0usize, 0usize);
    let mut invf_local: Vec<(Vec<f32>, f32)> = Vec::new();
    // SenseNova-Loop's mHC: the streams' count (from the router's shape), its
    // Sinkhorn iterations and the branch scale, one for the stack
    let mut mhc_geo: Option<(usize, usize, f32, u32)> = None;
    // Hy4-flash's Engram rows (their width) and latent experts (theirs)
    let (mut eng_dim, mut eng_ns, mut lat_dim) = (0usize, 0usize, 0usize);
    for (li, l) in layers.iter().enumerate() {
        if let Some(m) = &l.mhc {
            let out = m.attn_b.len();
            let ns = if out > 0 { m.attn_w.len() / (out * hidden).max(1) } else { 0 };
            // Hy4-flash's identity form: pre and post only, sandwich norms
            // on the products before their merge, its own closing fold
            let ihc = m.dsv4.is_some_and(|d| d.ihc.is_some());
            let ok = (1..=4).contains(&ns)
                && (out == 2 * ns + ns * ns || out == 2 * ns)
                && out <= 24
                && m.attn_w.len() == out * ns * hidden
                && m.ffn_b.len() == out
                && m.ffn_w.len() == out * ns * hidden
                // DeepSeek-V4's form wants the full mix, the identity one none
                && (m.dsv4.is_none() || out == if ihc { 2 * ns } else { 2 * ns + ns * ns })
                && (ihc || (l.attn_out_norm.is_none() && l.ffn_out_norm.is_none()))
                // the closing fold: Hy4-flash's identity form, or the DeepSeek-V4 form (Maxwell)
                && m.head.is_none_or(|hd| m.dsv4.is_some() && hd.w.len() == ns * ns * hidden && hd.base.len() == ns);
            let geo = (ns, m.iters, m.pre_scale, m.dsv4.map_or(1e-6f32, |d| d.rms_eps).to_bits());
            if !ok || mhc_geo.is_some_and(|g| g != geo) {
                return Err(format!("layer {li}: mHC streams of a shape the kernels do not take"));
            }
            mhc_geo = Some(geo);
        }
        let sandwich = l.attn_out_norm.is_some() || l.ffn_out_norm.is_some() || l.layer_scale.is_some();
        // Hy4-flash: the routed FFN's mixture (`yo` under the mHC streams) normed before its merge
        let ihc_layer = l.mhc.as_ref().is_some_and(|m| m.dsv4.is_some_and(|d| d.ihc.is_some()));
        if sandwich && !matches!(l.ffn, GraphFfn::Dense { .. }) && !(ihc_layer && l.layer_scale.is_none()) {
            return Err(format!("layer {li}: sandwich norms beside a routed FFN"));
        }
        if let Some(e) = &l.engram {
            let ns = l.mhc.as_ref().map_or(0, |m| m.attn_w.len() / (m.attn_b.len() * hidden).max(1));
            if !ihc_layer
                || e.mem_dim == 0
                || e.mem_dim % 32 != 0
                || e.keys.len() != ns
                || e.key_b.len() != ns
                || e.norm_key.len() != ns
                || e.norm_query.len() != ns
                || e.value_b.len() != hidden
                || e.gamma.len() != hidden
                || e.hc_scales.len() != ns * hidden
                || hidden * 4 > 48 * 1024
            {
                return Err(format!("layer {li}: an Engram the kernels do not take"));
            }
            eng_dim = eng_dim.max(e.mem_dim);
            eng_ns = ns;
        }
        if l.attn_out_norm.is_some_and(|w| w.len() != hidden) || l.ffn_out_norm.is_some_and(|w| w.len() != hidden) {
            return Err(format!("layer {li}: sandwich norm width"));
        }
        if l.input_norm.len() != hidden || l.post_norm.len() != hidden {
            return Err(format!("layer {li}: norm width"));
        }
        match &l.attn {
            GraphAttn::Gdn { nv, nk, dk, dv, kk, preview, .. } => {
                // Clover carries its preview weights on every call; only an
                // active block preview (`enter_block_preview`) reads them
                if preview.is_some() && crate::gpu::block_preview().is_some() {
                    return Err(format!("layer {li}: block preview"));
                }
                if *dk != 128 || *dv != *dk || *nk == 0 || nv % nk != 0 || *kk < 1 || *kk > 9 {
                    return Err(format!("layer {li}: GDN geometry nv {nv} nk {nk} dk {dk} dv {dv}"));
                }
                cdmax = cdmax.max(2 * nk * dk + nv * dv);
                vdmax = vdmax.max(nv * dv);
                nvmax = nvmax.max(*nv);
            }
            GraphAttn::Kda { nh: knh, dk, dv, kk, a_log, dt_bias, o_norm, conv_q, conv_k, conv_v, f_a, f_b, b, g_a, g_b, .. } => {
                let (knh, dk, dv, kk) = (*knh, *dk, *dv, *kk);
                if dk != 128 || dv != dk || knh == 0 || kk < 1 || kk > 9 {
                    return Err(format!("layer {li}: KDA geometry nh {knh} dk {dk} dv {dv} kk {kk}"));
                }
                let kd = knh * dk;
                if conv_q.len() != kd * kk
                    || conv_k.len() != kd * kk
                    || conv_v.len() != knh * dv * kk
                    || dt_bias.len() != kd
                    || o_norm.len() != dv
                    || !(a_log.len() == knh || a_log.len() == dk || a_log.len() == kd)
                {
                    return Err(format!("layer {li}: KDA constants of unexpected lengths"));
                }
                if [f_a, f_b, b, g_a].iter().any(|g| g.kind != 4) || g_b.as_ref().is_some_and(|g| g.kind != 4) {
                    return Err(format!("layer {li}: KDA low-rank projections that are not f32"));
                }
                cdmax = cdmax.max(2 * kd + knh * dv);
                vdmax = vdmax.max(knh * dv);
            }
            GraphAttn::Mla { nh: mnh, rope, nope, v_dim, lora, no_rope, q_a, q_a_norm, hy, dsa, .. } => {
                let hdm = rope + nope;
                // Hy4-flash: rotary heads `[rope | nope]`, a head count of the
                // layer's own (no more than the call's), V as wide as the head
                let hy_ok = hy.as_ref().is_none_or(|y| {
                    *mnh <= nh
                        && *v_dim == hdm
                        && rope % 2 == 0
                        && y.invf.len() >= rope / 2
                        && y.sinks.len() == *mnh
                        && y.window.is_none_or(|w| w > 0 && w < i32::MAX as usize)
                        && dsa.is_none()
                });
                let rot_ok = *no_rope || hy.is_some();
                if !(*mnh == nh || hy.is_some()) || !hy_ok || hdm % 32 != 0 || hdm > 512 || *v_dim > hdm || v_dim % 32 != 0 || lora % 32 != 0 || !rot_ok {
                    return Err(format!("layer {li}: MLA geometry rope {rope} nope {nope} v {v_dim} lora {lora} (rotary {})", !no_rope));
                }
                if let Some(y) = hy {
                    if let Some(ix) = &y.indexer {
                        if ix.id != 128 || ix.ratio == 0 || ix.ratio > 8 || ix.group_topk < 2 || *rope > ix.id || ix.kv_b.len() != mnh * (nope + v_dim) * lora || q_a.is_none() {
                            return Err(format!("layer {li}: a compressed indexer of a geometry the kernels do not take"));
                        }
                    }
                    // the layer's rotation: the call's table, or one of its own
                    if !(rope == &rd && y.invf[..rope / 2] == invf[..rd / 2]) {
                        let key = (y.invf[..rope / 2].to_vec(), 1.0f32);
                        if !invf_local.contains(&key) {
                            invf_local.push(key);
                        }
                        if invf_local.len() > 2 {
                            return Err(format!("layer {li}: a third rotary table"));
                        }
                    }
                }
                if q_a.is_some() {
                    let rank = q_a_norm.map_or(0, |n| n.len());
                    if rank == 0 || rank % 32 != 0 {
                        return Err(format!("layer {li}: MLA low-rank query of rank {rank}"));
                    }
                }
                qrow = qrow.max(mnh * hdm);
                kvmax = kvmax.max(mnh * hdm);
                hdmax = hdmax.max(hdm);
            }
            GraphAttn::Full { bias, output_gate, geom, head_gate, .. } => {
                // a geometry equal to the call-wide one (a stack where only some
                // layers differ) is the call-wide one, a sliding window aside
                // a head geometry of the layer's own: its kernels a module of their own
                let own = |g: &crate::gpu::GraphAttnGeom| g.hd % 32 == 0 && g.hd <= 512 && g.nkv > 0 && nh % g.nkv == 0 && nh / g.nkv <= 16;
                let same = geom.as_ref().is_none_or(|g| {
                    ((g.nkv == nkv && g.hd == hd) || own(g))
                        // a narrow V (MiMo) widened to the head; not beside Ripple's or DASH's arms
                        && (g.dv == g.hd || (g.dv < g.hd && g.dv % 32 == 0 && g.vres.is_none() && g.dash.is_none()))
                        && g.rd % 2 == 0
                        && g.window.is_none_or(|w| w > 0 && w < i32::MAX as usize)
                        && g.sink.is_none_or(|s| s.len() == nh)
                        && g.dash.as_ref().is_none_or(|d| dash_admits(d, hidden, g.hd, g.rd) && g.window.is_none() && g.sink.is_none())
                        // Maxwell's block route: over an exact mirror of the whole history
                        && g.route.as_ref().is_none_or(|r| route_admits(r, hidden, g.nkv, g.hd) && g.window.is_none() && g.sink.is_none() && g.dash.is_none() && g.vres.is_none() && g.dv == g.hd && g.rd == g.hd)
                        // Ripple's value residual: the call's embedding rows, a row a position
                        && g.vres.is_none_or(|(_, e0)| !e0.is_empty() && e0.len() % hidden == 0 && g.dash.is_none())
                        && g.invf.len() >= g.rd / 2
                        && invf.len() >= rd / 2
                        // a DASH layer rotates by its rows' own angles (the call's table)
                        && (g.dash.is_some() || (g.rd == rd && g.invf[..rd / 2] == invf[..rd / 2] && g.rope_scale == 1.0) || {
                            // up to two more tables besides the call's: other layers'
                            // bases (local ones), a YaRN amplitude baked into the rows,
                            // a rotary width of the layer's own (flint: none on its
                            // global layers, 128 on the sliding ones), each table as
                            // wide as its layer's rotation
                            let key = (g.invf[..g.rd / 2].to_vec(), g.rope_scale);
                            invf_local.contains(&key) || {
                                invf_local.push(key);
                                invf_local.len() <= 2
                            }
                        })
                });
                if let (false, Some(g)) = (same, geom) {
                    return Err(format!(
                        "layer {li}: an attention geometry of its own (nkv {} hd {} dv {} rd {} window {:?} sink {} v-norm {} rope x{} of call nkv {nkv} hd {hd} rd {rd})",
                        g.nkv,
                        g.hd,
                        g.dv,
                        g.rd,
                        g.window,
                        g.sink.is_some(),
                        g.v_norm,
                        g.rope_scale
                    ));
                }
                if head_gate.is_some() && super::mv_shared_bytes(hidden) > c.max_shared {
                    return Err(format!("layer {li}: a head-wise output gate over a row wider than shared memory"));
                }
                if bias.is_some() && *output_gate {
                    return Err(format!("layer {li}: projection biases beside a gated query"));
                }
                let (lnkv, lhd) = geom.as_ref().map_or((nkv, hd), |g| (g.nkv, g.hd));
                qrow = qrow.max(nh * lhd * (1 + *output_gate as usize));
                kvmax = kvmax.max(lnkv * lhd);
                hdmax = hdmax.max(lhd);
            }
            GraphAttn::ShortConv { kernel, taps, cpu_state, .. } => {
                if *kernel == 0 || *kernel > 9 || taps.len() != hidden * kernel || !(cpu_state.is_empty() || cpu_state.len() == (kernel - 1) * hidden) {
                    return Err(format!("layer {li}: a short convolution of kernel {kernel}"));
                }
                cdmax = cdmax.max(3 * hidden);
            }
            _ => return Err(format!("layer {li}: a token mixer the hybrid arm has no kernels for")),
        }
        match &l.ffn {
            GraphFfn::Dense { gate, act, limit, hot, .. } => {
                // MiniMax M3's SwiGLU-OAI carries its clamp in its code (`OAI_M3_LIMIT`)
                let oai = *act == GraphAct::SwiGluOaiM3 && *limit == 0.0;
                if !(matches!(act, GraphAct::Silu | GraphAct::GeluTanh | GraphAct::GeluErf) || oai) || !(*limit == 0.0 || (*limit > 0.0 && *act == GraphAct::Silu)) || hot.is_some() {
                    return Err(format!("layer {li}: an FFN other than plain SwiGLU / GeGLU"));
                }
                intermax = intermax.max(ffn_rows(model, gate, hidden).ok_or("an FFN without its width")?);
            }
            GraphFfn::Moe { act, q4tp, gu_q2, q82, n_exp, top_k, inter, experts, has_shared, detached_shared, router, latent, .. } => {
                if let Some(lt) = latent {
                    if lt.dim == 0 || lt.dim % 32 != 0 || lt.dim > hidden || *has_shared {
                        return Err(format!("layer {li}: latent experts {} wide", lt.dim));
                    }
                    lat_dim = lat_dim.max(lt.dim);
                }
                // q2tp gate/up beside q4tp down (`gu_q2`) load by their file
                // codec, and so do q8_2f experts: int8 tiles (a pair's kind 15,
                // two column fields), the fields taken in tile by tile since a
                // slot's expert is chosen on the card
                let _ = (gu_q2, q4tp, q82);
                // SiLU, or MiniMax M3's SwiGLU-OAI (α 1.702, β 1, clamp 7) in the pair epilogue
                if !matches!(act, GraphAct::Silu | GraphAct::SwiGluOaiM3) {
                    return Err(format!("layer {li}: a routed FFN other than q4tp / q2tp SwiGLU"));
                }
                if *n_exp == 0 || *n_exp > 1024 || *top_k == 0 || *top_k > 64 || experts.len() != n_exp + *has_shared as usize || router.kind != 4 {
                    return Err(format!("layer {li}: a routed FFN of {n_exp} experts, top {top_k}"));
                }
                if *has_shared && detached_shared.is_some() {
                    return Err(format!("layer {li}: a routed FFN with two shared experts"));
                }
                let sh = match detached_shared {
                    Some(d) => d.width,
                    None if *has_shared => model.tensors.get(experts[*n_exp].0).and_then(|e| e.shape.first().copied()).ok_or("shared expert shape")?,
                    None => *inter,
                };
                intermax = intermax.max(*inter).max(sh);
                moe_e = moe_e.max(*n_exp);
                moe_k = moe_k.max(*top_k);
            }
            _ => return Err(format!("layer {li}: an FFN other than a dense or a routed one")),
        }
    }
    let lm_rows = lm.map_or(0, |(_, r)| r);
    let f4 = |n: usize| Buf::new(n.max(1) * 4);
    let h = f4(NMAX * hidden)?;
    let xn = f4(NMAX * hidden)?;
    let q = f4(NMAX * qrow)?;
    let k = f4(NMAX * kvmax)?;
    let v = f4(NMAX * kvmax)?;
    let narrow_bufs = if layers.iter().any(|l| matches!(&l.attn, GraphAttn::Full { geom: Some(g), .. } if g.dv < g.hd)) {
        Some((f4(NMAX * kvmax)?, [Buf::new(NMAX * nh * hdmax * 2 + 64)?, Buf::new(NMAX * nh * hdmax * 2 + 64)?]))
    } else {
        None
    };
    let qg = f4(NMAX * nh * hdmax)?;
    let gate = f4(NMAX * nh * hdmax)?;
    let ao = f4(NMAX * nh * hdmax)?;
    let qkv = f4(NMAX * cdmax)?;
    let z = f4(NMAX * vdmax)?;
    let o = f4(NMAX * vdmax)?;
    let of = f4(NMAX * vdmax)?;
    // the call's rotation rows, then (a stack with other rotations) theirs
    // the call's rotation rows, then each other table's at its own width
    let tab = f4((NMAX * 2 * (half + invf_local.iter().map(|(f, _)| f.len()).sum::<usize>())).max(1))?;
    let ids = f4(NMAX)?;
    let pstride = hidden.max(intermax).max(vdmax).max(nh * hdmax).next_multiple_of(32);
    // the FFN middle's planes (the gate/up pair writes them, down reads them)
    let qq = [Buf::new(NMAX * pstride * 2)?, Buf::new(NMAX * pstride * 2)?];
    // a sandwich-normed product's rows before their norm; a head gate's logits
    let yo = f4(NMAX * hidden)?;
    let hgv = f4(NMAX * nh)?;
    // Kimi-Linear: the KDA layers' rows (their low-rank widths at most 512)
    // and the MLA layers' (the latent and rope key, kv_b's heads, planes)
    let kda_bufs = match layers.iter().find_map(|l| match &l.attn {
        GraphAttn::Kda { nh, dk, dv, .. } => Some((*nh, *dk, *dv)),
        _ => None,
    }) {
        Some((knh, dk, dv)) => Some(KdaBufs {
            fa: f4(NMAX * 512)?,
            f: f4(NMAX * knh * dk)?,
            braw: f4(NMAX * knh)?,
            ga: f4(NMAX * 512.max(knh * dv))?,
            gate: f4(NMAX * knh * dv)?,
            gd: f4(NMAX * knh * dk)?,
            beta: f4(NMAX * knh)?,
        }),
        None => None,
    };
    let qa_rank = layers
        .iter()
        .filter_map(|l| match &l.attn {
            GraphAttn::Mla { q_a: Some(_), q_a_norm, .. } => q_a_norm.map(|n| n.len()),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let mla_bufs = match layers.iter().filter_map(|l| match &l.attn {
        GraphAttn::Mla { nh, rope, nope, v_dim, lora, .. } => Some((*nh, *rope, *nope, *v_dim, *lora)),
        _ => None,
    }).reduce(|a, b| (a.0.max(b.0), a.1.max(b.1), a.2.max(b.2), a.3.max(b.3), a.4.max(b.4))) {
        Some((mnh, rope, nope, vd, lora)) => Some(MlaBufs {
            kva: f4(NMAX * (lora + rope))?,
            kvb: f4(NMAX * mnh * (nope + vd))?,
            lp: [Buf::new(NMAX * lora * 2 + 64)?, Buf::new(NMAX * lora * 2 + 64)?],
            op: [Buf::new(NMAX * mnh * vd * 2 + 64)?, Buf::new(NMAX * mnh * vd * 2 + 64)?],
            qa: match qa_rank {
                0 => None,
                r => Some((f4(NMAX * r)?, [Buf::new(NMAX * r * 2 + 64)?, Buf::new(NMAX * r * 2 + 64)?])),
            },
        }),
        None => None,
    };
    let hy4_fx = match layers.iter().any(|l| matches!(&l.attn, GraphAttn::Mla { hy: Some(_), .. })) && hy4_rows::on() {
        true if st.hyb.hy4_fx.is_some() => st.hyb.hy4_fx.clone(),
        true => {
            st.hyb.hy4_fx = Some(Arc::new(hy4_rows::Fx::new(c)?));
            st.hyb.hy4_fx.clone()
        }
        false => None,
    };
    // DSA layers' rows (the widest geometry of the stack)
    let dsa_bufs = match layers.iter().filter_map(|l| match &l.attn {
        GraphAttn::Mla { nh, lora, dsa: Some(d), .. } => Some((*nh, *lora, d.ih, d.id, d.topk, d.kpool)),
        GraphAttn::Mla { nh, lora, hy: Some(crate::gpu::GraphMlaHy { indexer: Some(ix), .. }), .. } => Some((*nh, *lora, ix.ih, ix.id, ix.group_topk * ix.ratio, ix.ratio)),
        _ => None,
    }).reduce(|a, b| (a.0.max(b.0), a.1.max(b.1), a.2.max(b.2), a.3.max(b.3), a.4.max(b.4), a.5.max(b.5))) {
        Some((mnh, lora, ih, id, topk, kp)) => {
            let xstride = 2 * id + ih;
            let hy4_fx = &hy4_fx;
            Some(DsaBufs {
                iq: f4(NMAX * ih * id)?,
                xk: f4(NMAX * xstride)?,
                xstride,
                qlat: f4(mnh * lora)?,
                olat: f4(mnh * lora)?,
                // a row a call for the drafterless kinds, the call's rows for Hy4-flash's
                sel: Buf::new(NMAX * (topk + kp) * 4)?,
                nsel: Buf::new(NMAX * 4)?,
                held: match (&hy4_fx, layers.iter().find_map(|l| match &l.attn {
                    GraphAttn::Mla { rope, v_dim, hy: Some(y), .. } if y.indexer.is_some() => Some((*rope, *v_dim)),
                    _ => None,
                })) {
                    (Some(fx), Some((rope, vd))) => Some(hy4_rows::Held::new(fx.clone(), &hy4_rows::Geo { nh: mnh, lora, rope, vd, ih, topk })?),
                    _ => None,
                },
            })
        }
        None => None,
    };
    // a routed FFN's rows: at most NMAX x top_k distinct experts a call
    let moe_bufs = if moe_e > 0 {
        let smax = (NMAX * moe_k).min(moe_e);
        let job = std::mem::size_of::<HyJob>();
        Some(MoeBufs {
            logits: f4(NMAX * moe_e)?,
            sg: f4(NMAX)?,
            wsel: f4(NMAX * smax)?,
            gu_a: Buf::new(smax * job)?,
            dn_a: Buf::new(smax * job)?,
            qq: [Buf::new(smax * NMAX * pstride * 2)?, Buf::new(smax * NMAX * pstride * 2)?],
            dns: f4(smax * NMAX * hidden)?,
            dsh: f4(NMAX * hidden)?,
            smax,
            lat: match lat_dim {
                0 => None,
                d => {
                    let pl = || -> Res<[Buf; 3]> { Ok([Buf::new(NMAX * d * 2 + 64)?, Buf::new(NMAX * d * 2 + 64)?, Buf::new(64)?]) };
                    Some((f4(NMAX * d)?, pl()?, f4(NMAX * d)?, pl()?))
                }
            },
            cmp: match lat_dim {
                0 => None,
                d => {
                    let m = NMAX * moe_k;
                    Some((Buf::new(m * 4)?, Buf::new(m * 4)?, Buf::new(m * 4)?, [Buf::new(m * d * 2 + 64)?, Buf::new(m * d * 2 + 64)?]))
                }
            },
            k: moe_k,
            route_cnt: Buf::from_slice(&[0u32])?,
        })
    } else {
        None
    };
    let n_eng = layers.iter().filter(|l| l.engram.is_some()).count();
    let eng_bufs = match n_eng {
        0 => None,
        k => Some(EngBufs {
            mem: (0..k).map(|_| f4(NMAX * eng_dim)).collect::<Res<_>>()?,
            planes: [Buf::new(NMAX * eng_dim * 2 + 64)?, Buf::new(NMAX * eng_dim * 2 + 64)?, Buf::new(64)?],
            proj: f4(NMAX * (1 + eng_ns) * hidden)?,
            on: (0..k).map(|_| f4(NMAX)).collect::<Res<_>>()?,
            dim: eng_dim,
        }),
    };
    let mut eng_i = 0usize;
    let mut out = Vec::with_capacity(layers.len());
    mem_report(c, st, "a plan's row buffers");
    // the q4tp matrices this plan uploads, in one arena
    let uid = model.uid();
    let q6 = |w: &GraphW| w.kind == 6 && w.prism == crate::gpu::GraphPrismOp::None && !w.affine;
    let is1 = |w: &GraphW| {
        w.prism == crate::gpu::GraphPrismOp::None
            && !w.affine
            && matches!(model.tensors.get(w.idx).map(|e| e.dtype), Some(cortiq_core::TensorDtype::Q1 | cortiq_core::TensorDtype::Q1T))
    };
    let tern = |idx: usize| model.tensors.get(idx).map(|e| e.dtype) == Some(cortiq_core::TensorDtype::Q1T);
    let is2 = |w: &GraphW| model.tensors.get(w.idx).map(|e| e.dtype) == Some(cortiq_core::TensorDtype::Q2TiledP);
    let is8 = |w: &GraphW| {
        w.prism == crate::gpu::GraphPrismOp::None
            && !w.affine
            && matches!(model.tensors.get(w.idx).map(|e| e.dtype), Some(cortiq_core::TensorDtype::Q8_2f | cortiq_core::TensorDtype::Q8Row))
    };
    let mut need = 0usize;
    let mut need_exp = 0usize;
    // the widest routed expert on the card (a stream slot's size)
    let mut exp_max = 0usize;
    for l in layers {
        let routed = match &l.ffn {
            GraphFfn::Moe { n_exp, .. } => *n_exp,
            _ => 0,
        };
        let ffn: Vec<(usize, usize, usize, usize)> = match &l.ffn {
            // the pair of one codec; `down` of its own (a 2-bit file's 4-bit `down`)
            GraphFfn::Dense { gate: gw, up: uw, down: dw, .. }
                if ((q6(gw) && q6(uw)) || (is1(gw) && is1(uw)) || (is2(gw) && is2(uw)) || (is8(gw) && is8(uw))) && (q6(dw) || is1(dw) || is2(dw) || is8(dw)) =>
            {
                vec![(gw.idx, uw.idx, dw.idx, rows_of(model, gw).unwrap_or(0))]
            }
            GraphFfn::Moe { experts, inter, n_exp, detached_shared, .. } => {
                let mut v: Vec<_> = experts[..*n_exp].iter().filter(|x| x.0 != usize::MAX).map(|&(g, u, d)| (g, u, d, *inter)).collect();
                match detached_shared {
                    Some(d) => v.push((d.gate.idx, d.up.idx, d.down.idx, d.width)),
                    None if experts.len() > *n_exp => {
                        let (g, u, d) = experts[*n_exp];
                        v.push((g, u, d, model.tensors.get(g).and_then(|e| e.shape.first().copied()).unwrap_or(0)));
                    }
                    // no shared expert: the first routed one stands in for the
                    // layer's pair (built, never launched) — dense room too
                    None => {
                        if let Some(&(g, u, d)) = experts.first() {
                            v.push((g, u, d, *inter));
                        }
                    }
                }
                v
            }
            _ => Vec::new(),
        };
        let sized = |idx: usize, rows: usize, cols: usize| laid_bytes(model, idx, rows, cols, 2);
        // latent experts (Hy4-flash) read and write their own width
        let ehid = match &l.ffn {
            GraphFfn::Moe { latent: Some(lt), .. } => lt.dim,
            _ => hidden,
        };
        for (i, (g, u, d, inter)) in ffn.into_iter().enumerate() {
            let w = if i < routed { ehid } else { hidden };
            let mut b = 0;
            if !st.hyb.pairs.contains_key(&(uid, g, u)) {
                b += sized(g, 2 * inter, w);
            }
            if !st.hyb.mats.contains_key(&(uid, d)) {
                b += sized(d, w, inter);
            }
            need += b;
            if i < routed {
                need_exp += b;
                exp_max = exp_max.max(sized(g, 2 * inter, w) + sized(d, w, inter));
            }
        }
        let mut one = |w: &GraphW, rows: usize, cols: usize| {
            if st.hyb.mats.contains_key(&(uid, w.idx)) {
                return;
            }
            if is8(w) {
                need += i8_layout(rows, cols, 1).2;
            } else if is1(w) {
                need += q1_layout_of(rows, cols, tern(w.idx)).1;
            } else if is2(w) {
                need += q2_bytes(rows, cols);
            } else if q6(w) {
                need += planes_bytes(rows, cols);
            }
        };
        match &l.attn {
            GraphAttn::Gdn { qkv: qw, z: zw, out: ow, nv, nk, dk, dv, .. } => {
                one(qw, 2 * nk * dk + nv * dv, hidden);
                one(zw, nv * dv, hidden);
                one(ow, hidden, nv * dv);
            }
            GraphAttn::Full { wq, wk, wv, wo, output_gate, .. } => {
                one(wq, nh * hd * (1 + *output_gate as usize), hidden);
                one(wk, nkv * hd, hidden);
                one(wv, nkv * hd, hidden);
                one(wo, hidden, nh * hd);
            }
            GraphAttn::ShortConv { inp, out, .. } => {
                one(inp, 3 * hidden, hidden);
                one(out, hidden, hidden);
            }
            GraphAttn::Mla { q_a, q_a_norm, q, kv_a, kv_b, o, nh: mnh, rope, nope, v_dim, lora, hy: Some(y), .. } => {
                let rank = q_a_norm.map_or(hidden, |n| n.len());
                if let Some(g) = q_a {
                    one(g, rank, hidden);
                }
                one(q, mnh * (rope + nope), rank);
                one(kv_a, lora + rope, hidden);
                one(kv_b, mnh * (nope + v_dim), *lora);
                one(o, hidden, mnh * v_dim);
                one(&y.gate, mnh * v_dim, hidden);
            }
            _ => {}
        }
        if let GraphFfn::Moe { latent: Some(lt), .. } = &l.ffn {
            one(&lt.down, lt.dim, hidden);
            one(&lt.up, hidden, lt.dim);
        }
        if let Some(e) = &l.engram {
            one(&e.value, hidden, e.mem_dim);
            for k in &e.keys {
                one(k, hidden, e.mem_dim);
            }
        }
    }
    let need_layers = need;
    let q8_head_tc = few_rows(model, "CMF_HYB_HEAD_TC");
    if let Some((gw, rows)) = lm {
        if q6(gw) && !st.hyb.mats.contains_key(&(uid, gw.idx)) {
            need += planes_bytes(rows, hidden);
        } else if is1(gw) && !st.hyb.mats.contains_key(&(uid, gw.idx)) {
            need += q1_layout_of(rows_of(model, gw).unwrap_or(rows), hidden, tern(gw.idx)).1;
        } else if is2(gw) && !st.hyb.mats.contains_key(&(uid, gw.idx)) {
            need += q2_bytes(rows_of(model, gw).unwrap_or(rows), hidden);
        } else if q8_head_tc && is8(gw) && !st.hyb.mats.contains_key(&(uid, gw.idx)) {
            need += i8_layout(rows_of(model, gw).unwrap_or(rows), hidden, 1).2;
        }
    }
    let need_head = need - need_layers;
    // (the slot's bytes, the layers whose pair takes turns in it and the pair's bytes)
    let mut turned: Option<(usize, Vec<Turned>)> = None;
    // (slot bytes, the card's reserve, the stream, whether another plan of
    // the model made it) when the experts stream
    let mut stream_plan: Option<(usize, usize, StreamCell, bool)> = None;
    let mut later_head = 0;
    let mut c0_arena: (u64, u64) = (0, 0);
    let mut peer_exec_ranges: Vec<(&'static Ctx, u64, u64)> = Vec::new();
    let mut stream_layers: Vec<StreamLayer> = Vec::new();
    let mut stream_keys: Vec<usize> = Vec::new();
    // a streamed layer's share of the host tier (bytes)
    let mut host_quota = 0usize;
    let live_stream = st.hyb.streams.get(&uid).and_then(|w| w.upgrade()).filter(|c| c.lock().is_ok_and(|g| g.is_some()));
    if need > 0 && std::env::var("CMF_HYB_ARENA").as_deref() != Ok("0") {
        // The card keeps a reserve for the K/V mirrors, the rows, cuBLAS and
        // the repack's staging (`card_reserve`: an eighth of the card, 1-3 GiB); weights past
        // that go to mapped host memory, routed experts first, the dense
        // matrices and the attention staying on the card.
        let (head_bytes, charge) = head_room(model, st, lm.map(|(gw, _)| gw.idx), q8_head_tc);
        let flat = card_reserve();
        // The first request may be plain text. A later live call shares
        // its fixed expert slots but still needs room for AP, TTS and vision.
        let media = if live_stream.is_none() && crate::minicpmo::is_omni(model) && std::env::var("CMF_HYB_RESERVE_MB").is_err() {
            // tight_reserve already prices the context by rows.
            let growth = if crate::gpu::tight_card() {
                0
            } else {
                let per = plain_mirror_bytes(layers, nkv, hd, false).map_or(0, |m| m.0);
                let held = |name: &str| st.scratch.get(name).map_or(0, |b| b.bytes);
                omni_context_growth(crate::gpu::context_cap(model), per, nh, att_rows(), (held("hb_s"), held("hb_p")))
            };
            let missing = st.h3.omni_cache_room(model) + growth;
            let extra = omni_extra(flat, missing);
            if extra > 0 {
                tracing::info!("cuda hybrid: {} MiB for pending omni buffers and context growth, {} MiB beyond the flat reserve", missing >> 20, extra >> 20);
            }
            extra
        } else {
            0
        };
        // A dense head in this call gets its own allocation before the
        // stream is sized. Keep it out of both the device and host arenas.
        let free = super::card_free().saturating_sub(media).saturating_sub(if lm.is_some() { head_bytes } else { 0 });
        let mut reserve = flat + dsa_mirror_bytes(layers);
        // a card short of room: by the rows, less the mirrors and scratch there already
        if let (true, Some(m)) = (crate::gpu::tight_card() && std::env::var("CMF_HYB_RESERVE_MB").is_err(), plain_mirror_bytes(layers, nkv, hd, win_mirror_arch(model))) {
            let there = c.kv_bytes.load(Ordering::Relaxed) as usize + st.scratch.values().map(|b| b.bytes).sum::<usize>();
            // (the token plan after the prompt's keeps to its rows)
            let before = if st.hyb.pair_slots.contains_key(&uid) { st.hyb.rows_left.get(&uid).copied().unwrap_or(0) } else { 0 };
            let rows = st.hyb.rows_wanted.max(before);
            reserve = tight_reserve(m, rows, nh, hd).saturating_sub(there).max(96 << 20);
            st.hyb.rows_left.insert(uid, rows);
        }
        // Hy4-flash's long prompt calls (2048 rows a chunk from
        // `hy4::BIG_CARD` on, `hy4::prompt_rows`) and the layer-major rows beside them:
        // at the plain reserve an A40's 2048-row call failed an allocation
        if std::env::var("CMF_HYB_RESERVE_MB").is_err() && layers.iter().any(|l| l.engram.is_some()) {
            if super::vram_budget() >= crate::hy4::BIG_CARD {
                reserve += 3 << 30;
            } else {
                // a 12 or 16 GB card: the prompt's chunks, the token plan and
                // the head take ~3.5 GiB past the slots on an RTX PRO 6000
                // under every limit (Hy4.1-flash; 11 << 28 put 12 / 16 / 24 GB
                // up to 0.7 GB over)
                reserve = reserve.max(card_reserve().max(15 << 28) + dsa_mirror_bytes(layers));
            }
        }
        // and its block drafter's (`dfly`), once a plan of the target is there
        if layers.iter().any(|l| l.engram.is_some()) {
            // (and the conversations' a server takes at once beside the first, `hy4::serve_slots`)
            reserve += (crate::gpu::draft_room(uid) + crate::gpu::plan_extra(uid)) as usize;
        }
        // a plan without the head (the prompt's) leaves room for it: the
        // token plan, built after, puts it on the card
        if lm.is_none() {
            reserve += head_bytes;
            later_head = charge;
        }
        // a block drafter's weights go on the card after the first plan
        if plain_mirror_bytes(layers, nkv, hd, win_mirror_arch(model)).is_some() {
            reserve += crate::gpu::draft_room(uid) as usize;
        }
        // a block-routed stack keeps every position: the rows of the context
        // cap (`CMF_MAX_SEQ`, 32 768) beside the slots. With no cap named and
        // weights that fit the card, the weights come first: the rows that fit
        // beside them (4096 at least, the dense range) instead of the cap's — a
        // 24 GB card under Maxwell's 4-bit file streamed its experts for a
        // context nobody asked for (44.6 tok/s against 52.7 with every expert
        // resident).
        if std::env::var("CMF_HYB_RESERVE_MB").is_err() {
            let cap = crate::gpu::context_cap(model);
            let full = route_mirror_bytes(layers, cap);
            if full > 0 {
                // The stack's mirrors are counted by themselves, so of the plain
                // reserve (an eighth of the card, sized for stacks whose K/V
                // live in it) stays what its calls take: a GiB and a prompt
                // chunk's scores, 512 rows x heads x 4 B a position. At the
                // plain eighth the MTP layer's 0.5 GB beside the 4-bit file
                // left 4 300 positions on a 24 GB card and the experts streamed.
                let cr = card_reserve();
                let other = reserve.saturating_sub(cr);
                let sb = 512 * nh * 4;
                let base = |rows: usize| cr.min((1usize << 30) + rows * sb);
                // weights of the model that go on the card after this plan (`gpu::plan_extra_reserve`)
                let extra = crate::gpu::plan_extra(uid) as usize;
                // bytes a row, the mirrors' slack of an eighth on top
                let per = route_mirror_bytes(layers, 1 << 20) / ((1 << 20) + (1 << 17));
                let mut rows = cap;
                if std::env::var("CMF_MAX_SEQ").is_err() && free < other + base(cap) + extra + full + need {
                    let fit = free.saturating_sub(other + extra + need + (1 << 30)) / (sb + per * 9 / 8).max(1);
                    if fit >= 4096 {
                        rows = fit.min(cap);
                        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                            tracing::info!(
                                "cuda hybrid: every weight on the card and room for {rows} positions beside them; \
                                 CMF_MAX_SEQ names a longer context (the routed experts stream then)"
                            );
                        }
                    }
                }
                crate::gpu::note_route_rows(rows);
                reserve = other + base(rows) + extra + route_mirror_bytes(layers, rows);
            } else {
                // a later plan of a model whose routed stack kept it room (Maxwell's
                // MTP layer, as a token plan or a prompt plan): its weights take that
                // room and no more — what else is free is the stack's rows and
                // prompt scratch, and the head such a plan would leave room for is on
                // the card already
                let extra = crate::gpu::plan_extra(uid) as usize;
                // (Hy4-flash's is its conversations' and in the reserve already)
                if extra > 0 && !layers.iter().any(|l| l.engram.is_some()) {
                    reserve = free.saturating_sub(extra);
                }
            }
        }
        // A plain stack whose weights would spill past the flat reserve: the
        // weights come first when the card still holds the calls (a GiB), the
        // K/V mirrors and a prompt chunk's scores (512 rows x heads x 4 B a
        // position) of the context `CMF_MAX_SEQ` names, or with none named of
        // `WEIGHTS_FIRST_ROWS` positions, beside them. Flint 1.1 q4tp on an
        // L4: 0.8 GB of routed experts read over the bus decoded at 38 tok/s,
        // every weight on the card at 93 (Vulkan 61), with room for about 10
        // thousand positions — the spilled plan's reserve held about as many
        // while the sliding layers kept their whole history. A longer
        // `CMF_MAX_SEQ` keeps the reserve (the experts spill), as does
        // `CMF_HYB_WEIGHTS_FIRST=0`.
        if need > free.saturating_sub(reserve)
            && std::env::var("CMF_HYB_RESERVE_MB").is_err()
            && std::env::var("CMF_HYB_WEIGHTS_FIRST").as_deref() != Ok("0")
            && dsa_mirror_bytes(layers) == 0
            && !layers.iter().any(|l| l.engram.is_some())
        {
            if let Some((per, fixed)) = plain_mirror_bytes(layers, nkv, hd, win_mirror_arch(model)) {
                let want = if std::env::var("CMF_MAX_SEQ").is_ok() { crate::gpu::context_cap(model) } else { WEIGHTS_FIRST_ROWS };
                // what the plan added to the flat reserve (a later head's room)
                let kept = reserve.saturating_sub(card_reserve());
                let room = free.saturating_sub(need + kept + (1 << 30) + fixed);
                let rows = room / (per + 512 * nh * 4).max(1);
                if rows >= want {
                    reserve = free - need;
                    tracing::info!(
                        "cuda hybrid: every weight on the card, room for about {rows} positions beside them \
                         ({want} wanted); a longer CMF_MAX_SEQ spills routed experts to the host"
                    );
                }
            }
        }
        // the head of a plain stack whose layers are on the card: the room the first plan left it
        if need == need_head && need_exp == 0 && plain_mirror_bytes(layers, nkv, hd, win_mirror_arch(model)).is_some() {
            reserve = reserve.min(free.saturating_sub(need).max(48 << 20));
        }
        // dense pairs past the card take turns in a slot
        if need > free.saturating_sub(reserve) && need_exp == 0 && dense_slots() > 0 {
            let pairs: Vec<Turned> = layers
                .iter()
                .enumerate()
                .filter_map(|(li, l)| match &l.ffn {
                    GraphFfn::Dense { gate, up, .. } if (is2(gate) && is2(up)) || (q6(gate) && q6(up)) || (is8(gate) && is8(up)) => {
                        let key = (uid, gate.idx, up.idx);
                        (!st.hyb.pairs.contains_key(&key)).then(|| {
                            let inter = rows_of(model, gate).unwrap_or(0);
                            let on = hostpart::on_card(model, &l.ffn, inter, hidden).unwrap_or(inter);
                            Turned { li, whole: laid_bytes(model, gate.idx, 2 * inter, hidden, 2), on, bytes: laid_bytes(model, gate.idx, 2 * on, hidden, 2) }
                        })
                    }
                    _ => None,
                })
                .collect();
            let slot = pairs.iter().map(|p| p.bytes).max().unwrap_or(0);
            let short = need - free.saturating_sub(reserve) + dense_slots() * slot.next_multiple_of(2 << 20);
            // the fewest, evenly apart: each has the layers between two to come over the bus
            let spread = |m: usize| (0..m).map(|i| pairs[(2 * i + 1) * pairs.len() / (2 * m)]).collect::<Vec<_>>();
            let sum = |v: &[Turned]| v.iter().map(|p| p.whole).sum::<usize>();
            if let Some(v) = (dense_slots()..=pairs.len()).map(spread).find(|v| sum(v) >= short) {
                if !st.hyb.pair_slots.contains_key(&uid) && sum(&v) + (64 << 20) <= host_room() / 4 * 3 {
                    tracing::info!(
                        "cuda hybrid: {} of {} gate/up pairs ({:.2} GB) take turns in {} card slots of {} MB",
                        v.len(),
                        pairs.len(),
                        sum(&v) as f64 / 1e9,
                        dense_slots(),
                        slot >> 20
                    );
                    need -= sum(&v);
                    reserve = reserve.min(free.saturating_sub(need));
                    turned = Some((slot, v));
                }
            }
        }
        let dev_cap = need.min(free.saturating_sub(reserve));
        let spill = dev_cap < need && std::env::var("CMF_HYB_HOST_EXPERTS").as_deref() != Ok("0");
        let host_cap = need - dev_cap + (64 << 20);
        // page cache counts in the container's usage but gives way; keep
        // a quarter of the room for it and the process
        let room = if spill { host_room() } else { usize::MAX };
        // Stream when the spill does not fit the host's room, or when it is
        // more than an eighth of the routed experts: then card slots fed from
        // the RAM tier beat reading the spill over the bus every token
        // (Ornith-122B q4tp on an A40 within 24 GB: 32.9 tok/s streamed; within
        // 32 GB, its spill pinned and read over the bus, 11.4). A small spill
        // (Ornith q2tp-v2 within 46 GB: 38.7) stays pinned.
        // `CMF_HYB_STREAM_SPILL=<n>`: stream past 1/n of the experts (0: only
        // past the host's room).
        // A block-routed stack (Maxwell) streams past 1/32: its reserve grows with
        // the context, so a long cap leaves a spill of a few percent, and an L4
        // read that over the bus at 23.2 tok/s after 24 576 positions against
        // 31.0 streamed (at 1.6 %, after 12 288, the two were equal).
        let routed_stack = route_mirror_bytes(layers, 1) > 0;
        let spill_n = std::env::var("CMF_HYB_STREAM_SPILL").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(if routed_stack { 32 } else { 8 });
        let big_spill = spill_n > 0 && need_exp > 0 && (need - dev_cap) > need_exp / spill_n;
        let mut peer_fit = false;
        if spill && live_stream.is_none() && need_exp > 0 && std::env::var("CMF_HYB_PEER_EXPERTS").as_deref() != Ok("0") {
            let mut peers: Vec<(&'static Ctx, usize)> = Vec::new();
            for o in super::device_list() {
                if o == c.ordinal {
                    continue;
                }
                if let Ok(pc) = super::ctx_at(o) {
                    if c.peer_with(pc) {
                        let free_p = super::on_card(pc, super::card_free).saturating_sub(1 << 30);
                        if free_p > (256 << 20) {
                            peers.push((pc, free_p));
                        }
                    }
                }
            }
            let _ = c.current();
            let nonexp = need - need_exp;
            let card0_exp_max = free.saturating_sub(reserve).saturating_sub(nonexp);
            let slack = 64usize << 20;
            let n_cards = 1 + peers.len();
            let total_exp_cap = card0_exp_max + peers.iter().map(|p| p.1).sum::<usize>();
            if !peers.is_empty() && total_exp_cap >= need_exp + slack * n_cards {
                let mut caps = Vec::with_capacity(n_cards);
                caps.push(card0_exp_max.saturating_sub(slack));
                for &(_, fp) in &peers {
                    caps.push(fp.saturating_sub(slack));
                }
                let mut allocs = vec![0usize; n_cards];
                let mut rem = need_exp;
                let c0_pct = std::env::var("CMF_HYB_C0_EXP_PCT").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&p| p <= 100);
                if let Some(pct) = c0_pct {
                    let peer_cap_sum: usize = caps[1..].iter().sum();
                    let want0 = ((need_exp as u128 * pct as u128) / 100) as usize;
                    allocs[0] = want0.max(need_exp.saturating_sub(peer_cap_sum)).min(caps[0]);
                    rem -= allocs[0];
                    loop {
                        let open: Vec<usize> = (1..n_cards).filter(|&i| allocs[i] < caps[i]).collect();
                        if rem == 0 || open.is_empty() {
                            break;
                        }
                        let share = rem.div_ceil(open.len());
                        let mut moved = 0usize;
                        for i in open {
                            let take = share.min(caps[i] - allocs[i]).min(rem);
                            allocs[i] += take;
                            rem -= take;
                            moved += take;
                        }
                        if moved == 0 {
                            break;
                        }
                    }
                } else {
                    // Equalize total VRAM across all cards, with 2 GiB headroom bias on Card 0
                    // for lm_head, KV caches, and prompt chunks.
                    let mut base = vec![0usize; n_cards];
                    base[0] = nonexp + (2usize << 30);
                    loop {
                        let open: Vec<usize> = (0..n_cards).filter(|&i| allocs[i] < caps[i]).collect();
                        if rem == 0 || open.is_empty() {
                            break;
                        }
                        let min_lvl = open.iter().map(|&i| base[i] + allocs[i]).min().unwrap();
                        let low: Vec<usize> = open.iter().copied().filter(|&i| base[i] + allocs[i] == min_lvl).collect();
                        let next_lvl = open.iter().map(|&i| base[i] + allocs[i]).filter(|&l| l > min_lvl).min().unwrap_or(usize::MAX);
                        let step = next_lvl.saturating_sub(min_lvl).min(rem.div_ceil(low.len()));
                        let mut moved = 0usize;
                        for i in low {
                            let take = step.min(caps[i] - allocs[i]).min(rem);
                            allocs[i] += take;
                            rem -= take;
                            moved += take;
                        }
                        if moved == 0 {
                            break;
                        }
                    }
                }
                if rem == 0 {
                    let c0_exp = if allocs[0] == 0 { 0 } else { (allocs[0] + slack).min(card0_exp_max) };
                    if nonexp + c0_exp > 0 {
                        let a = Buf::new(nonexp + c0_exp)?;
                        if c0_exp > 0 {
                            c0_arena = (a.ptr, a.ptr + (nonexp + c0_exp) as u64);
                        }
                        ARENA.with(|x| x.set((a.ptr, nonexp + c0_exp, 0)));
                        st.hyb.arenas.push(a);
                    }
                    ARENA_EXP_DEV.with(|x| x.set(c0_exp));
                    ARENA_EXP_INIT.with(|x| x.set(c0_exp));
                    let mut peer_total = 0usize;
                    let mut peer_ords = Vec::with_capacity(peers.len());
                    let mut peer_state = Vec::with_capacity(peers.len());
                    for (pi, &(pc, fp)) in peers.iter().enumerate() {
                        if allocs[pi + 1] == 0 {
                            continue;
                        }
                        let pa_bytes = (allocs[pi + 1] + slack).min(fp);
                        if pa_bytes == 0 {
                            continue;
                        }
                        let pa = PeerArena::new(pc, pa_bytes)?;
                        peer_total += pa_bytes;
                        peer_ords.push(pc.ordinal);
                        peer_state.push((pa.ptr, pa.bytes, 0));
                        peer_exec_ranges.push((pc, pa.ptr, pa.ptr + pa.bytes as u64));
                        st.hyb.peer_arenas.push(pa);
                    }
                    let _ = c.current();
                    ARENA_PEERS.with(|p| *p.borrow_mut() = peer_state);
                    tracing::info!(
                        "cuda hybrid: {:.1} GB dense + {:.1} GB experts on card {}, {:.1} GB experts across {} P2P peer card(s) {:?} (proportional NVLink, 0 streamed)",
                        nonexp as f64 / 1e9,
                        c0_exp as f64 / 1e9,
                        c.ordinal,
                        peer_total as f64 / 1e9,
                        peer_ords.len(),
                        peer_ords
                    );
                    peer_fit = true;
                }
            }
        }
        if peer_fit {
            // Experts are striped across Card 0 and P2P peer arenas; no streaming or host tier needed.
        } else if spill && (host_cap > room / 4 * 3 || (big_spill && std::env::var("CMF_HYB_STREAM").as_deref() != Ok("0"))) {
            // past the card and the host's room both: the dense part on the
            // card, the routed experts through card slots (`ExpertStream`)
            let nonexp = need - need_exp;
            let slot = (exp_max + (16 << 10)).next_multiple_of(1 << 16);
            let smax = (NMAX * moe_k).min(moe_e).max(1);
            // another plan of the model holds the slots: only this plan's own
            // dense weights want room
            let slots_room = if live_stream.is_some() { 0 } else { 2 * smax * slot };
            // the card: the reserve, the slots' minimum, the dense part in
            // what is left; a dense part past it goes to pinned host memory
            // (a 12 or 16 GB card), read over the bus
            let avail = free.saturating_sub(reserve);
            let card_dense = nonexp.min(avail.saturating_sub(slots_room));
            let host_dense = nonexp - card_dense;
            let host_ok = host_dense == 0
                || (std::env::var("CMF_HYB_HOST_EXPERTS").as_deref() != Ok("0") && host_dense + (64 << 20) <= room / 4 * 3);
            let why = if std::env::var("CMF_HYB_STREAM").as_deref() == Ok("0") {
                Some("CMF_HYB_STREAM=0")
            } else if need_exp == 0 || exp_max == 0 {
                Some("nothing routed to stream")
            } else if avail < slots_room || !host_ok {
                Some("the slots and the dense part fill the card and the host's room")
            } else {
                None
            };
            if let Some(why) = why {
                return Err(format!(
                    "{:.1} GB of weights past the card, {:.1} GB of host memory to pin them in ({why})",
                    (need - dev_cap) as f64 / 1e9,
                    room as f64 / 1e9
                ));
            }
            if card_dense > 0 {
                let a = Buf::new(card_dense)?;
                ARENA.with(|x| x.set((a.ptr, card_dense, 0)));
                st.hyb.arenas.push(a);
            }
            // the host tier (`CMF_HYB_HOST_TIER=1`): up to half the host's room
            // holds routed experts the kernels read over the bus (no build),
            // an even share a layer; the rest stream through the slots
            let n_moe = layers.iter().filter(|l| matches!(l.ffn, GraphFfn::Moe { .. })).count().max(1);
            // off by default: measured on an A40 (Ornith-122B q4tp), slots fed
            // from the RAM tier beat reading pinned experts over the bus
            let host_exp = if live_stream.is_none() && std::env::var("CMF_HYB_HOST_TIER").as_deref() == Ok("1") {
                (room / 2).saturating_sub(host_dense + (64 << 20)).min(need_exp)
            } else {
                0
            };
            host_quota = host_exp / n_moe;
            if host_dense + host_exp > 0 {
                let cap = host_dense + host_exp + (64 << 20);
                let h = HostArena::big(cap)?;
                ARENA_HOST.with(|x| x.set((h.dev, cap, 0)));
                st.hyb.host_arenas.push(h);
            }
            crate::gpu::note_plan_streamed(uid);
            stream_plan = Some(match &live_stream {
                Some(cell) => (slot, reserve, cell.clone(), true),
                // Slot sizing re-reads card_free after placing the layers.
                None => (slot, reserve + media, Arc::new(std::sync::Mutex::new(None)), false),
            });
            tracing::info!(
                "cuda hybrid: {:.1} GB of a plan's dense weights on the card, {:.1} GB in mapped host memory, {:.1} GB of routed experts streamed through {} MB card slots",
                card_dense as f64 / 1e9,
                host_dense as f64 / 1e9,
                need_exp as f64 / 1e9,
                slot >> 20
            );
        } else {
            if dev_cap > 0 {
                let a = Buf::new(dev_cap)?;
                ARENA.with(|x| x.set((a.ptr, dev_cap, 0)));
                st.hyb.arenas.push(a);
            }
            if spill {
                let h = HostArena::big(host_cap)?;
                ARENA_HOST.with(|x| x.set((h.dev, host_cap, 0)));
                st.hyb.host_arenas.push(h);
                ARENA_EXP_DEV.with(|x| x.set(dev_cap.saturating_sub(need - need_exp)));
                tracing::info!(
                    "cuda hybrid: {:.1} GB of a plan's weights on the card, {:.1} GB (routed experts first) in mapped host memory",
                    dev_cap as f64 / 1e9,
                    (need - dev_cap) as f64 / 1e9
                );
            }
        }
    }
    let _arena_end = ArenaEnd;
    // Reuse a single 16 MiB staging buffer across every matrix repack in this plan build.
    let _stage_buf = if STAGE.with(|x| x.get().1 == 0) {
        let sb = Buf::new(16 << 20)?;
        STAGE.with(|x| x.set((sb.ptr, sb.bytes, 0)));
        Some(sb)
    } else {
        None
    };
    let mut out_turns = false;
    if let Some((slot, list)) = turned {
        pairs_to_host(c, st, model, layers, hidden, slot, &list)?;
    }
    for (li, l) in layers.iter().enumerate() {
        if li % 16 == 1 {
            mem_report(c, st, &format!("{li} layers of a plan"));
        }
        let gw6 = |idx: usize| GraphW { idx, kind: 6, row_scale: &[], data: &[], prism: crate::gpu::GraphPrismOp::None, affine: false };
        let (gum, dm, inter, moe) = match &l.ffn {
            GraphFfn::Dense { gate: gw, up: uw, down: dw, .. } => {
                let inter = ffn_rows(model, gw, hidden).ok_or("an FFN without its width")?;
                (hmat_pair(c, st, model, gw, uw, inter, hidden)?, hmat_q(c, st, model, dw, hidden, inter)?, inter, None)
            }
            GraphFfn::Moe {
                router, shared_gate, experts, n_exp, top_k, inter, norm_topk, sigmoid, sigmoid_denom_eps, bias, has_shared,
                detached_shared, shared_gated, route_scale, act, limit, latent, ..
            } => {
                let (e, k, inter) = (*n_exp, *top_k, *inter);
                // latent experts (Hy4-flash) read and write their own width
                let ehid = latent.as_ref().map_or(hidden, |lt| lt.dim);
                // MiniMax M3's activation: its bit in the pair epilogue and its
                // clamp; GLM-5.3's SwiGLU clamp otherwise
                let (oai_bit, oai_lim) = if *act == GraphAct::SwiGluOaiM3 { (0x1000, OAI_M3_LIMIT) } else { (0, *limit) };
                let mut mats = Vec::with_capacity(2 * e);
                let (mut gu_t, mut dn_t) = (Vec::with_capacity(e), Vec::with_capacity(e));
                let job = |m: &DevMat, rows: usize, kind: i32| HyJob {
                    w: m.w.ptr,
                    aux0: m.aux0(),
                    aux1: m.aux1(),
                    y: 0,
                    res: 0,
                    rows: rows as i32,
                    kind,
                    blk0: 0,
                    ystride: 0,
                    xoff: 0,
                    nr: 0,
                    lim: 0.0,
                    pad: 0,
                    ocf: 0,
                };
                // routed experts take the card's room after the dense matrices
                // (streamed: built into slots later, their jobs markers until then)
                let streamed = stream_plan.is_some();
                if streamed {
                    gu_t.resize(e, job_zero());
                    dn_t.resize(e, job_zero());
                }
                if !streamed && crate::gpu::cold_banks(uid) {
                    // the file's order, not a matrix at a time: 1.5 GB/s off a disk that gave this loop 0.2
                    // (what an earlier plan has put on the card is not read again)
                    let at = |i: usize| model.tensors.get(i).and_then(|t| Some((model.entry_abs_offset(t)?, t.nbytes as usize)));
                    let absent = experts[..e].iter().flat_map(|&(g, u, d)| {
                        let (pair, down) = (st.hyb.pairs.contains_key(&(uid, g, u)), st.hyb.mats.contains_key(&(uid, d)));
                        [(g, pair), (u, pair), (d, down)]
                    });
                    crate::expert_store::read_cold(model, absent.filter(|x| !x.1).filter_map(|x| at(x.0)).collect());
                }
                EXPERT_MAT.with(|x| x.set(true));
                let built = (|| -> Res<()> {
                    for (ei, &(g, u, d)) in experts[..e].iter().enumerate().filter(|(_, _)| !streamed) {
                        // an absent expert: an empty job, never picked
                        if g == usize::MAX {
                            gu_t.push(job_zero());
                            dn_t.push(job_zero());
                            continue;
                        }
                        EXPERT_SLOT.with(|x| x.set(ei));
                        let n_peers = ARENA_PEERS.with(|p| p.borrow().len());
                        if n_peers > 0 {
                            let need_pair = card_bytes(model, g, 2 * inter, ehid) + card_bytes(model, d, ehid, inter) + 4096;
                            EXPERT_PIN.with(|x| x.set(pick_expert_card(ei, need_pair)));
                        }
                        let pm = hmat_pair(c, st, model, &gw6(g), &gw6(u), inter, ehid)?;
                        let dmx = hmat(c, st, model, &gw6(d), ehid, inter)?;
                        EXPERT_PIN.with(|x| x.set(None));
                        gu_t.push(HyJob { lim: oai_lim, ..job(&pm, 2 * inter, pm.kind as i32 | 0x100 | oai_bit) });
                        dn_t.push(job(&dmx, ehid, dmx.kind as i32));
                        mats.push(pm);
                        mats.push(dmx);
                    }
                    Ok(())
                })();
                EXPERT_MAT.with(|x| x.set(false));
                built?;
                // streamed: the layer's share of the host tier first (mapped
                // host memory, the card's arena skipped), markers for the rest
                let mut fixed: Vec<Option<(HyJob, HyJob)>> = vec![None; e];
                if streamed && host_quota > 0 && matches!(&stream_plan, Some((_, _, _, false))) {
                    let mut used = 0usize;
                    let saved_exp = ARENA_EXP_DEV.with(|x| x.replace(0));
                    EXPERT_MAT.with(|x| x.set(true));
                    let placed = (|| -> Res<()> {
                        for (ei, &(g, u, d)) in experts[..e].iter().enumerate() {
                            if g == usize::MAX {
                                continue;
                            }
                            let b = card_bytes(model, g, 2 * inter, ehid) + card_bytes(model, d, ehid, inter) + 1024;
                            let (_, hcap, hused) = ARENA_HOST.with(|x| x.get());
                            if used + b > host_quota || hused + b > hcap {
                                break;
                            }
                            let pm = hmat_pair(c, st, model, &gw6(g), &gw6(u), inter, ehid)?;
                            let dmx = hmat(c, st, model, &gw6(d), ehid, inter)?;
                            let on_host = |w: u64| st.hyb.host_arenas.iter().any(|h| h.holds(w));
                            if !on_host(pm.w.ptr) || !on_host(dmx.w.ptr) {
                                return Err("streamed expert outside the host tier".into());
                            }
                            fixed[ei] = Some((HyJob { lim: oai_lim, ..job(&pm, 2 * inter, pm.kind as i32 | 0x100 | oai_bit) }, job(&dmx, ehid, dmx.kind as i32)));
                            mats.push(pm);
                            mats.push(dmx);
                            used += b;
                        }
                        Ok(())
                    })();
                    EXPERT_MAT.with(|x| x.set(false));
                    ARENA_EXP_DEV.with(|x| x.set(saved_exp));
                    placed?;
                }
                // the shared expert: the last entry, one of its own width, or
                // none (the first routed expert then stands in, never launched)
                let shared = *has_shared || detached_shared.is_some();
                let (sg_, su_, sd_, sh) = match detached_shared {
                    Some(d) => (d.gate.idx, d.up.idx, d.down.idx, d.width),
                    None if *has_shared => {
                        let (g, u, d) = experts[e];
                        (g, u, d, model.tensors.get(g).and_then(|t| t.shape.first().copied()).ok_or("shared expert shape")?)
                    }
                    None => (experts[0].0, experts[0].1, experts[0].2, inter),
                };
                let gated = *has_shared && *shared_gated;
                let pm = hmat_pair(c, st, model, &gw6(sg_), &gw6(su_), sh, hidden)?;
                let dmx = hmat(c, st, model, &gw6(sd_), hidden, sh)?;
                let routerm = st.mat(c, model, router, e, hidden)?;
                let sgw = if gated { Some(st.mat(c, model, shared_gate, 1, hidden)?) } else { None };
                // `2e` wide: the selection bias, then a weight factor per expert (an absent expert's 0)
                let biasb = match bias {
                    Some(b) if b.len() == e || b.len() == 2 * e => {
                        note(b);
                        Some(st.f32_buf(b)?)
                    }
                    Some(_) => return Err(format!("layer {li}: a selection bias of the wrong width")),
                    None => None,
                };
                let wfac = bias.is_some_and(|b| b.len() == 2 * e);
                let flags = (*norm_topk as i32) | ((*sigmoid as i32) << 1) | ((biasb.is_some() as i32) << 2) | (((*sigmoid && *sigmoid_denom_eps < 1e-10) as i32) << 5) | ((wfac as i32) << 6);
                // the absent experts' empty jobs (rows 0) do not count
                let one_kd = |t: &[HyJob]| {
                    let d = t.iter().find(|j| j.rows != 0).and_then(|j| kd_of(j.kind & 0xFF))?;
                    t.iter().filter(|j| j.rows != 0).all(|j| kd_of(j.kind & 0xFF) == Some(d)).then_some(d)
                };
                let kd = if streamed { (None, None) } else { (one_kd(&gu_t), one_kd(&dn_t)) };
                let gu_tb = Buf::from_slice(&gu_t)?;
                let dn_tb = Buf::from_slice(&dn_t)?;
                // the layer's key in the stream: its first present expert
                let key = experts[..e].iter().find(|x| x.0 != usize::MAX).map_or(experts[0].0, |x| x.0);
                let stream = match &stream_plan {
                    // another plan's stream: this plan's tables join its layer
                    Some((_, _, cell, true)) => {
                        let mut g = cell.lock().map_err(|_| "expert stream poisoned")?;
                        let es = g.as_mut().ok_or("expert stream not filled")?;
                        let sl = *es.index.get(&key).ok_or("expert stream: a layer it does not hold")?;
                        es.register(sl, gu_tb.ptr, dn_tb.ptr)?;
                        Some((sl, cell.clone()))
                    }
                    Some((_, _, cell, false)) => {
                        stream_layers.push(StreamLayer {
                            experts: experts[..e].to_vec(),
                            inter,
                            hidden: ehid,
                            tables: vec![(gu_tb.ptr, dn_tb.ptr)],
                            act: (oai_bit, oai_lim),
                            marker: (job_zero(), job_zero()),
                            slot_of: vec![None; e],
                            fixed: fixed.clone(),
                        });
                        stream_keys.push(key);
                        Some((stream_layers.len() - 1, cell.clone()))
                    }
                    None => None,
                };
                let ml = MoeL {
                    router: routerm,
                    sgw,
                    bias: biasb,
                    gu_t: gu_tb,
                    dn_t: dn_tb,
                    e,
                    k,
                    inter,
                    flags,
                    route_scale: *route_scale,
                    gated,
                    bpj_gu: (2 * inter).div_ceil(16) as u32,
                    bpj_dn: ehid.div_ceil(16) as u32,
                    kd,
                    shared,
                    _mats: mats,
                    stream,
                    latent: match latent {
                        Some(lt) => {
                            let dmat = hmat(c, st, model, &lt.down, lt.dim, hidden)?;
                            let umat = hmat(c, st, model, &lt.up, hidden, lt.dim)?;
                            let (lat_r, _, _, _) = moe_bufs.as_ref().and_then(|mb| mb.lat.as_ref()).ok_or("latent rows missing")?;
                            let ms_down = mmaset(&[(&dmat, lat_r.ptr, 0, lt.dim, lt.dim)])?;
                            // the mixture's up projection plus the shared expert's rows into the product
                            let (yo_p, dsh_p) = (yo.ptr, moe_bufs.as_ref().map_or(0, |mb| mb.dsh.ptr));
                            let ms_up = mmaset(&[(&umat, yo_p, dsh_p, hidden, hidden)])?;
                            Some(LatentL { dim: lt.dim, ms_down, ms_up, _mats: (dmat, umat) })
                        }
                        None => None,
                    },
                };
                (pm, dmx, sh, Some(ml))
            }
            _ => unreachable!(),
        };
        note(l.input_norm);
        note(l.post_norm);
        let in_norm = st.f32_buf(l.input_norm)?;
        let post_norm = st.f32_buf(l.post_norm)?;
        let mix = match &l.attn {
            GraphAttn::Gdn { qkv: qw, z: zw, a: aw, b: bw, out: ow, conv1d, a_log, dt_bias, norm, nv, nk, dk, dv, kk, .. } => {
                let (nv, nk, dk, dv, kk) = (*nv, *nk, *dk, *dv, *kk);
                let cdim = 2 * nk * dk + nv * dv;
                if conv1d.len() != cdim * kk || a_log.len() != nv || dt_bias.len() != nv || norm.len() != dv {
                    return Err(format!("layer {li}: GDN constants of unexpected lengths"));
                }
                let qm = hmat_q(c, st, model, qw, cdim, hidden)?;
                let zm = hmat_q(c, st, model, zw, nv * dv, hidden)?;
                let am = hmat(c, st, model, aw, nv, hidden)?;
                let bm = hmat(c, st, model, bw, nv, hidden)?;
                let om = hmat_q(c, st, model, ow, hidden, nv * dv)?;
                for d in [*conv1d, *a_log, *dt_bias, *norm] {
                    note(d);
                }
                let half_of = |m: &DevMat, st: &mut State| -> Res<Buf> {
                    let n = m.rows * m.cols;
                    let hb = st.slab_buf(n * 2 + 64)?;
                    let src = if m.kind == 4 {
                        m.w.ptr
                    } else {
                        return Err("a GDN gate projection that is not f32".into());
                    };
                    let n64 = n as u64;
                    unsafe { c.launch(fx.to_half, (n.div_ceil(256) as u32, 1), 256, 0, kargs!(src, hb.ptr, n64))? };
                    Ok(hb)
                };
                let a_h = half_of(&am, st)?;
                let b_h = half_of(&bm, st)?;
                let ms_in = mmaset(&[(&qm, qkv.ptr, 0, cdmax, cdim), (&zm, z.ptr, 0, vdmax, nv * dv)])?;
                // a sandwich norm or the mHC streams take the product apart from the stream
                let ms_out = match l.attn_out_norm.is_some() || l.mhc.is_some() {
                    true => mmaset(&[(&om, yo.ptr, 0, hidden, hidden)])?,
                    false => mmaset(&[(&om, h.ptr, h.ptr, hidden, hidden)])?,
                };
                Mix::Gdn(GdnL {
                    qkv: qm,
                    z: zm,
                    a: am,
                    b: bm,
                    out: om,
                    a_h,
                    b_h,
                    taps: st.f32_buf(conv1d)?,
                    a_log: st.f32_buf(a_log)?,
                    dt_bias: st.f32_buf(dt_bias)?,
                    norm: st.f32_buf(norm)?,
                    nv,
                    nk,
                    dk,
                    dv,
                    kk,
                    cdim,
                    ms_in,
                    ms_out,
                })
            }
            GraphAttn::Full { wq, wk, wv, wo, q_norm, k_norm, output_gate, late_qk_norm, bias, head_gate, geom, .. } => {
                // the layer's head geometry and its kernels (the call's module for the call's)
                let (lnkv, lhd) = geom.as_ref().map_or((nkv, hd), |g| (g.nkv, g.hd));
                let lhpk = nh / lnkv;
                let lfx = if (lnkv, lhd) == (nkv, hd) {
                    fx.clone()
                } else {
                    match st.hyb.funcs.get(&(lhpk, lhd)) {
                        Some(f) => f.clone(),
                        None => {
                            let f = Arc::new(load_funcs(c, lhpk, lhd)?);
                            st.hyb.funcs.insert((lhpk, lhd), f.clone());
                            f
                        }
                    }
                };
                let (nkv, hd) = (lnkv, lhd);
                // V's own width (MiMo's narrow V; the head's otherwise)
                let vd = geom.as_ref().map_or(hd, |g| g.dv);
                let qr = nh * hd * (1 + *output_gate as usize);
                let window = geom.as_ref().and_then(|g| g.window);
                let sink = match geom.as_ref().and_then(|g| g.sink) {
                    Some(s) => {
                        note(s);
                        Some(st.f32_buf(s)?)
                    }
                    None => None,
                };
                let local = geom
                    .as_ref()
                    .filter(|g| g.dash.is_none())
                    .filter(|g| g.invf.len() >= g.rd / 2 && !(g.rd == rd && invf.len() >= rd / 2 && g.invf[..rd / 2] == invf[..rd / 2] && g.rope_scale == 1.0))
                    .and_then(|g| invf_local.iter().position(|(f, s)| f[..] == g.invf[..g.rd / 2] && *s == g.rope_scale))
                    .map_or(0, |i| i + 1);
                // this layer's rotation width (pairs)
                let lhalf = geom.as_ref().map_or(rd / 2, |g| g.rd / 2);
                let hg = match head_gate {
                    Some(gw) => {
                        let m = st.mat(c, model, gw, nh, hidden)?;
                        let (mut tabs, mut blk) = (Vec::with_capacity(NMAX), 0u32);
                        for r in 0..NMAX {
                            let (mut jobs, mut b) = (Vec::new(), 0u32);
                            super::push_job(&mut jobs, &mut b, &m, hgv.ptr + (r * nh * 4) as u64, 0);
                            blk = b;
                            tabs.push(Buf::from_slice(&jobs)?);
                        }
                        let hgh = if m.kind == 4 && m.rows * m.cols % 4 == 0 {
                            let hb = Buf::new(m.rows * m.cols * 2)?;
                            let quads = (m.rows * m.cols / 4) as u64;
                            unsafe {
                                c.launch(c.f.to_half, (quads.div_ceil(256) as u32, 1), 256, 0, kargs!(m.w.ptr, hb.ptr, quads))?;
                            }
                            Some(hb)
                        } else {
                            None
                        };
                        Some((m, tabs, blk, hgh))
                    }
                    None => None,
                };
                let qm = hmat_q(c, st, model, wq, qr, hidden)?;
                let km = hmat_q(c, st, model, wk, nkv * hd, hidden)?;
                let vm = hmat_q(c, st, model, wv, nkv * vd, hidden)?;
                let om = hmat_q(c, st, model, wo, hidden, nh * vd)?;
                if vd < hd && bias.is_some() {
                    return Err(format!("layer {li}: projection biases beside a narrow V"));
                }
                // a narrow V lands in the plan's narrow rows, widened after the projections
                let v_dst = match (&narrow_bufs, vd < hd) {
                    (Some((vt, _)), true) => vt.ptr,
                    (None, true) => return Err("narrow-V rows missing".into()),
                    _ => v.ptr,
                };
                let nrm = |d: Option<&[f32]>, st: &mut State| -> Res<Option<Arc<Buf>>> {
                    match d {
                        Some(d) if d.len() == hd => Ok(Some(st.f32_buf(d)?)),
                        Some(_) => Err(format!("layer {li}: Q/K norm width")),
                        None => Ok(None),
                    }
                };
                if let Some(d) = q_norm {
                    note(d);
                }
                if let Some(d) = k_norm {
                    note(d);
                }
                let qn = nrm(*q_norm, st)?;
                let kn = nrm(*k_norm, st)?;
                let bias = match bias {
                    Some((bq, bk, bv)) => {
                        if bq.len() != nh * hd || bk.len() != nkv * hd || bv.len() != nkv * hd {
                            return Err(format!("layer {li}: projection bias widths"));
                        }
                        for d in [*bq, *bk, *bv] {
                            note(d);
                        }
                        Some((st.f32_buf(bq)?, st.f32_buf(bk)?, st.f32_buf(bv)?))
                    }
                    None => None,
                };
                let vres_l = geom.as_ref().and_then(|g| g.vres).map(|(b, _)| b);
                let (ms_in, vres) = match vres_l {
                    Some(blend) => (
                        mmaset(&[(&qm, q.ptr, 0, qrow, qr), (&km, k.ptr, 0, nkv * hd, nkv * hd)])?,
                        Some((blend, mmaset(&[(&vm, v.ptr, 0, nkv * hd, nkv * hd)])?)),
                    ),
                    None => (
                        mmaset(&[
                            (&qm, q.ptr, 0, qrow, qr),
                            (&km, k.ptr, 0, nkv * hd, nkv * hd),
                            (&vm, v_dst, 0, nkv * vd, nkv * vd),
                        ])?,
                        None,
                    ),
                };
                // a sandwich norm or the mHC streams take the product apart from the stream
                let ms_out = match l.attn_out_norm.is_some() || l.mhc.is_some() {
                    true => mmaset(&[(&om, yo.ptr, 0, hidden, hidden)])?,
                    false => mmaset(&[(&om, h.ptr, h.ptr, hidden, hidden)])?,
                };
                let dash = match geom.as_ref().and_then(|g| g.dash.as_ref()) {
                    Some(d) => {
                        for w in [d.qk_proj, d.q_norm, d.k_norm, d.head_cls] {
                            note(w);
                        }
                        Some(DashL {
                            w: st.f32_buf(d.qk_proj)?,
                            qn: st.f32_buf(d.q_norm)?,
                            kn: st.f32_buf(d.k_norm)?,
                            hc: st.f32_buf(d.head_cls)?,
                            k: d.k,
                            block: d.block,
                            local_blocks: d.local_blocks,
                            idx_scale: d.idx_scale,
                            floor: d.floor,
                            sigma: d.sigma,
                        })
                    }
                    None => None,
                };
                let route = match geom.as_ref().and_then(|g| g.route.as_ref()) {
                    Some(r) => {
                        for w in [r.q, r.k, r.q_norm, r.k_norm] {
                            note(w);
                        }
                        Some(RouteL { wq: st.f32_buf(r.q)?, wk: st.f32_buf(r.k)?, qn: st.f32_buf(r.q_norm)?, kn: st.f32_buf(r.k_norm)?, block: r.block, prefix: r.prefix, local: r.local, remote: r.remote })
                    }
                    None => None,
                };
                Mix::Attn(AttnL { q: qm, k: km, v: vm, o: om, qn, kn, gated: *output_gate, late: *late_qk_norm, v_norm: geom.as_ref().is_some_and(|g| g.v_norm), bias, hg, window, sink, local, half: lhalf, nkv, hd, fx: lfx, ms_in, ms_out, dash, route, mla: None, vres, vd, nh, ogate: false, win_mirror: win_mirror_arch(model) })
            }
            GraphAttn::Kda { q: qw, k: kw, v: vw, conv_q, conv_k, conv_v, f_a, f_b, dt_bias, a_log, b: bw, g_a, g_b, o_norm, out: ow, nh: knh, dk, dv, kk, lower_bound, .. } => {
                let (knh, dk, dv, kk) = (*knh, *dk, *dv, *kk);
                let (kd, vd) = (knh * dk, knh * dv);
                let cdim = 2 * kd + vd;
                let qm = hmat(c, st, model, qw, kd, hidden)?;
                let km = hmat(c, st, model, kw, kd, hidden)?;
                let vm = hmat(c, st, model, vw, vd, hidden)?;
                let om = hmat(c, st, model, ow, hidden, vd)?;
                // the low-rank projections are f32 (no tensor index): their
                // ranks from their lengths
                if f_a.data.len() % hidden != 0 || g_a.data.len() % hidden != 0 {
                    return Err(format!("layer {li}: KDA low-rank projections of unexpected lengths"));
                }
                let (rank_f, rank_g) = (f_a.data.len() / hidden, g_a.data.len() / hidden);
                if rank_f > 512 || (g_b.is_some() && rank_g > 512) {
                    return Err(format!("layer {li}: KDA ranks {rank_f} / {rank_g} past 512"));
                }
                let fa = hmat(c, st, model, f_a, rank_f, hidden)?;
                let fb = hmat(c, st, model, f_b, kd, rank_f)?;
                let bm = hmat(c, st, model, bw, knh, hidden)?;
                if f_b.data.len() != kd * rank_f || bw.data.len() != knh * hidden || g_b.as_ref().is_some_and(|g| g.data.len() != vd * rank_g) || (g_b.is_none() && rank_g != vd) {
                    return Err(format!("layer {li}: KDA projections of unexpected lengths"));
                }
                let gam = hmat(c, st, model, g_a, rank_g, hidden)?;
                let gbm = match g_b {
                    Some(g) => Some(hmat(c, st, model, g, vd, rank_g)?),
                    None => None,
                };
                for d in [*conv_q, *conv_k, *conv_v, *dt_bias, *a_log, *o_norm] {
                    note(d);
                }
                let taps: Vec<f32> = conv_q.iter().chain(conv_k.iter()).chain(conv_v.iter()).copied().collect();
                let ms_in = mmaset(&[
                    (&qm, qkv.ptr, 0, cdmax, kd),
                    (&km, qkv.ptr + (kd * 4) as u64, 0, cdmax, kd),
                    (&vm, qkv.ptr + (2 * kd * 4) as u64, 0, cdmax, vd),
                ])?;
                let ms_out = match l.attn_out_norm.is_some() || l.mhc.is_some() {
                    true => mmaset(&[(&om, yo.ptr, 0, hidden, hidden)])?,
                    false => mmaset(&[(&om, h.ptr, h.ptr, hidden, hidden)])?,
                };
                Mix::Kda(KdaL {
                    q: qm,
                    k: km,
                    v: vm,
                    out: om,
                    taps: Arc::new(Buf::from_slice(&taps)?),
                    fa,
                    fb,
                    b: bm,
                    ga: gam,
                    gb: gbm,
                    a_log: st.f32_buf(a_log)?,
                    a_len: a_log.len(),
                    dt_bias: st.f32_buf(dt_bias)?,
                    o_norm: st.f32_buf(o_norm)?,
                    lower: *lower_bound,
                    nh: knh,
                    dk,
                    dv,
                    kk,
                    cdim,
                    ms_in,
                    ms_out,
                })
            }
            GraphAttn::Mla { q_a, q_a_norm, q: qw, kv_a, kv_a_norm, kv_b, o: ow, nh: mnh, rope, nope, v_dim, lora, scale: mscale, dsa: gdsa, hy, .. } => {
                let (rope, nope, vd, lora) = (*rope, *nope, *v_dim, *lora);
                // Hy4-flash: the output gate over the layer input, beside q_a and kv_a
                let gatem = match hy {
                    Some(y) => Some(hmat(c, st, model, &y.gate, mnh * vd, hidden)?),
                    None => None,
                };
                let lhd = rope + nope;
                let lfx = match st.hyb.funcs.get(&(1, lhd)) {
                    Some(f) => f.clone(),
                    None => {
                        let f = Arc::new(load_funcs(c, 1, lhd)?);
                        st.hyb.funcs.insert((1, lhd), f.clone());
                        f
                    }
                };
                let mb = mla_bufs.as_ref().ok_or("MLA rows missing")?;
                let rank = q_a.as_ref().and(*q_a_norm).map_or(0, |n| n.len());
                let qm = hmat(c, st, model, qw, mnh * lhd, if rank > 0 { rank } else { hidden })?;
                let kvam = hmat(c, st, model, kv_a, lora + rope, hidden)?;
                let kvbm = hmat(c, st, model, kv_b, mnh * (nope + vd), lora)?;
                let om = hmat(c, st, model, ow, hidden, mnh * vd)?;
                note(kv_a_norm);
                let (ms_in, qa) = match (q_a, *q_a_norm) {
                    (Some(g), Some(qn)) => {
                        let (qab, _) = mb.qa.as_ref().ok_or("MLA query rows missing")?;
                        let qam = hmat(c, st, model, g, rank, hidden)?;
                        note(qn);
                        let mut jobs = vec![(&*qam, qab.ptr, 0, rank, rank), (&*kvam, mb.kva.ptr, 0, lora + rope, lora + rope)];
                        if let Some(g) = &gatem {
                            jobs.push((&**g, gate.ptr, 0, mnh * vd, mnh * vd));
                        }
                        let ms_in = mmaset(&jobs)?;
                        let ms_qb = mmaset(&[(&qm, q.ptr, 0, qrow, mnh * lhd)])?;
                        (ms_in, Some(MlaQa { m: qam, norm: st.f32_buf(qn)?, ms_qb, rank }))
                    }
                    _ if gatem.is_some() => return Err(format!("layer {li}: a gated MLA without its low-rank query")),
                    _ => (mmaset(&[(&qm, q.ptr, 0, qrow, mnh * lhd), (&kvam, mb.kva.ptr, 0, lora + rope, lora + rope)])?, None),
                };
                let ms_kvb = mmaset(&[(&kvbm, mb.kvb.ptr, 0, mnh * (nope + vd), mnh * (nope + vd))])?;
                let dsa = match gdsa {
                    Some(d) => {
                        let db = dsa_bufs.as_ref().ok_or("DSA rows missing")?;
                        if rope != 0 || rank == 0 || d.kv_b.len() != mnh * (nope + vd) * lora || d.ape.len() != d.kpool * d.id
                            || d.k_norm.len() != d.id || d.k_bias.len() != d.id || d.kpool == 0 || d.topk % d.kpool != 0
                        {
                            return Err(format!("layer {li}: a DSA indexer of a geometry the kernels do not take"));
                        }
                        let iqm = hmat(c, st, model, &d.index_q, d.ih * d.id, rank)?;
                        let ikm = hmat(c, st, model, &d.index_k, d.id, hidden)?;
                        let pgm = hmat(c, st, model, &d.pool_gate, d.id, hidden)?;
                        let iwm = hmat(c, st, model, &d.index_weights, d.ih, hidden)?;
                        for x in [d.k_norm, d.k_bias, d.ape, d.kv_b] {
                            note(x);
                        }
                        let xs = db.xstride;
                        Some(DsaL {
                            ms_iq: mmaset(&[(&iqm, db.iq.ptr, 0, d.ih * d.id, d.ih * d.id)])?,
                            ms_x: Some(mmaset(&[
                                (&ikm, db.xk.ptr, 0, xs, d.id),
                                (&pgm, db.xk.ptr + (d.id * 4) as u64, 0, xs, d.id),
                                (&iwm, db.xk.ptr + (2 * d.id * 4) as u64, 0, xs, d.ih),
                            ])?),
                            k_norm: st.f32_buf(d.k_norm)?,
                            k_bias: st.f32_buf(d.k_bias)?,
                            ape: st.f32_buf(d.ape)?,
                            wkv: st.f32_buf(d.kv_b)?,
                            ih: d.ih,
                            id: d.id,
                            topk: d.topk,
                            kp: d.kpool,
                            hy: None,
                        })
                    }
                    // Hy4-flash's compressed indexer
                    None => match hy.as_ref().and_then(|y| y.indexer.as_ref().map(|ix| (y, ix))) {
                        Some((y, ix)) => {
                            let db = dsa_bufs.as_ref().ok_or("DSA rows missing")?;
                            if rank == 0 {
                                return Err(format!("layer {li}: a compressed indexer without the low-rank query"));
                            }
                            let iqm = hmat(c, st, model, &ix.q, ix.ih * ix.id, rank)?;
                            let halves = |x: &[f32]| -> Res<Arc<Buf>> {
                                let h: Vec<u16> = x.iter().map(|&v| cortiq_core::quant::f32_to_f16(v)).collect();
                                Ok(Arc::new(Buf::from_slice(&h)?))
                            };
                            for x in [ix.tk, ix.hw, ix.tk_norm, ix.kv, ix.kg, ix.k_norm, ix.ape, ix.kv_b, y.sinks] {
                                note(x);
                            }
                            let xs = db.xstride;
                            Some(DsaL {
                                ms_iq: mmaset(&[(&iqm, db.iq.ptr, 0, ix.ih * ix.id, ix.ih * ix.id)])?,
                                ms_x: None,
                                k_norm: st.f32_buf(ix.tk_norm)?,
                                k_bias: st.f32_buf(ix.tk_norm)?,
                                ape: st.f32_buf(ix.ape)?,
                                wkv: st.f32_buf(ix.kv_b)?,
                                ih: ix.ih,
                                id: ix.id,
                                topk: ix.group_topk * ix.ratio,
                                kp: ix.ratio,
                                hy: Some(HyIx {
                                    kv: st.f32_buf(ix.kv)?,
                                    kg: st.f32_buf(ix.kg)?,
                                    knw: st.f32_buf(ix.k_norm)?,
                                    invf: st.f32_buf(&y.invf[..rope / 2])?,
                                    inv: y.invf[..rope / 2].to_vec(),
                                    turns: Buf::new((NMAX / ix.ratio + 2) * rope * 4)?,
                                    sink: st.f32_buf(y.sinks)?,
                                    rope,
                                    keep: ix.group_topk - 1,
                                    q: iqm,
                                    tk: [st.f32_buf(ix.tk)?, halves(ix.tk)?],
                                    hw: [st.f32_buf(ix.hw)?, halves(ix.hw)?],
                                }),
                            })
                        }
                        None => None,
                    },
                };
                let ms_out = match l.attn_out_norm.is_some() || l.mhc.is_some() {
                    true => mmaset(&[(&om, yo.ptr, 0, hidden, hidden)])?,
                    false => mmaset(&[(&om, h.ptr, h.ptr, hidden, hidden)])?,
                };
                // Hy4-flash: its rotation (the call's table or its own), window and sinks
                let (window, sink, local, half) = match hy {
                    Some(y) => {
                        note(y.sinks);
                        let local = if rope == rd && y.invf[..rope / 2] == invf[..rd / 2] {
                            0
                        } else {
                            1 + invf_local.iter().position(|(f, sc)| f[..] == y.invf[..rope / 2] && *sc == 1.0).ok_or("an MLA rotation without its table")?
                        };
                        (y.window, Some(st.f32_buf(y.sinks)?), local, rope / 2)
                    }
                    None => (None, None, 0, 0),
                };
                Mix::Attn(AttnL {
                    q: qm,
                    k: kvam,
                    v: kvbm.clone(),
                    o: om,
                    qn: None,
                    kn: None,
                    gated: false,
                    late: false,
                    v_norm: false,
                    bias: None,
                    hg: None,
                    window,
                    sink,
                    local,
                    half,
                    nh: *mnh,
                    ogate: hy.is_some(),
                    win_mirror: hy.is_some(),
                    nkv: *mnh,
                    hd: lhd,
                    fx: lfx,
                    ms_in,
                    ms_out,
                    vres: None,
                    dash: None,
                    route: None,
                    mla: Some(MlaL { kv_b: kvbm, kv_a_norm: st.f32_buf(kv_a_norm)?, ms_kvb, rope, nope, vd, lora, scale: *mscale, qa, dsa, gate: gatem }),
                    vd: lhd,
                })
            }
            GraphAttn::ShortConv { inp, out: ow, taps, kernel, .. } => {
                let im = hmat(c, st, model, inp, 3 * hidden, hidden)?;
                let om = hmat(c, st, model, ow, hidden, hidden)?;
                note(taps);
                let taps = st.f32_buf(taps)?;
                let ms_in = mmaset(&[(&im, qkv.ptr, 0, cdmax, 3 * hidden)])?;
                // a sandwich norm or the mHC streams take the product apart from the stream
                let ms_out = match l.attn_out_norm.is_some() || l.mhc.is_some() {
                    true => mmaset(&[(&om, yo.ptr, 0, hidden, hidden)])?,
                    false => mmaset(&[(&om, h.ptr, h.ptr, hidden, hidden)])?,
                };
                Mix::Conv(ConvL { inp: im, out: om, taps, kernel: *kernel, ms_in, ms_out })
            }
            _ => unreachable!(),
        };
        // the pair's activation: 1 tanh GELU, 2 erf GELU, 3 SwiGLU-OAI (a
        // MiniMax M3 shared expert), else SiLU
        let gelu = match &l.ffn {
            GraphFfn::Dense { act: GraphAct::GeluTanh, .. } => 1u8,
            GraphFfn::Dense { act: GraphAct::GeluErf, .. } => 2u8,
            GraphFfn::Dense { act: GraphAct::SwiGluOaiM3, .. } | GraphFfn::Moe { act: GraphAct::SwiGluOaiM3, .. } => 3u8,
            _ => 0u8,
        };
        let lim = match &l.ffn {
            GraphFfn::Dense { act: GraphAct::SwiGluOaiM3, .. } | GraphFfn::Moe { act: GraphAct::SwiGluOaiM3, .. } => OAI_M3_LIMIT,
            GraphFfn::Dense { limit, .. } => *limit,
            // the shared expert's pair: the bank's clamp (GLM-5.3), or its own (Hy4-flash: none)
            GraphFfn::Moe { limit, shared_limit, .. } => shared_limit.unwrap_or(*limit),
            _ => 0.0,
        };
        let ms_gu_of = |ocf: u64| mmaset_pair_under(&gum, qq[0].ptr, qq[1].ptr, pstride, 6 | 0x100 | [0, 0x200, 0x400, 0x1000][gelu as usize], lim, ocf);
        // a routed FFN's shared expert goes to its own rows, mixed in after the routed ones
        let ms_dn = match (&moe, &moe_bufs) {
            (Some(_), Some(mb)) => mmaset(&[(&dm, mb.dsh.ptr, 0, hidden, hidden)])?,
            _ if l.ffn_out_norm.is_some() || l.mhc.is_some() => mmaset(&[(&dm, yo.ptr, 0, hidden, hidden)])?,
            _ => mmaset(&[(&dm, h.ptr, h.ptr, hidden, hidden)])?,
        };
        let dn_field = ms_dn.one_field().filter(|_| prism.is_none() && moe.is_none() && !matches!(gum.kind, 11 | 12));
        let ms_gu = ms_gu_of(dn_field.unwrap_or(0))?;
        let mut sw = |w: Option<&[f32]>, st: &mut State| -> Res<Option<Arc<Buf>>> {
            match w {
                Some(w) => {
                    note(w);
                    Ok(Some(st.f32_buf(w)?))
                }
                None => Ok(None),
            }
        };
        let attn_out = sw(l.attn_out_norm, st)?;
        let ffn_out = sw(l.ffn_out_norm, st)?;
        let mhc = match &l.mhc {
            Some(m) => {
                for d in [m.attn_w, m.attn_b, m.ffn_w, m.ffn_b] {
                    note(d);
                }
                Some(MhcL {
                    aw: st.f32_buf(m.attn_w)?,
                    ab: st.f32_buf(m.attn_b)?,
                    fw: st.f32_buf(m.ffn_w)?,
                    fb: st.f32_buf(m.ffn_b)?,
                    out: m.attn_b.len(),
                    enter: m.enter,
                    leave: m.leave,
                    v4: m.dsv4.map(|d| (d.attn_scale, d.ffn_scale, d.eps)),
                    ihc: m.dsv4.and_then(|d| d.ihc),
                    head: match m.head {
                        Some(hd) => {
                            note(hd.w);
                            note(hd.base);
                            Some((st.f32_buf(hd.w)?, st.f32_buf(hd.base)?, hd.scale))
                        }
                        None => None,
                    },
                })
            }
            None => None,
        };
        // Hy4-flash's Engram: the value and key projections over the call's memory rows
        let engram = match &l.engram {
            Some(e) => {
                let eb = eng_bufs.as_ref().ok_or("Engram rows missing")?;
                let ns = e.keys.len();
                let mut mats = vec![hmat(c, st, model, &e.value, hidden, e.mem_dim)?];
                for k in &e.keys {
                    mats.push(hmat(c, st, model, k, hidden, e.mem_dim)?);
                }
                let pstr = (1 + ns) * hidden;
                let jobs: Vec<JobSpec> = mats.iter().enumerate().map(|(j, m)| (&**m, eb.proj.ptr + (j * hidden * 4) as u64, 0u64, pstr, hidden)).collect();
                let ms = mmaset(&jobs)?;
                let cat = |v: &[&[f32]]| v.concat();
                for d in [e.value_b, e.gamma, e.hc_scales] {
                    note(d);
                }
                let kb = cat(&e.key_b);
                let nk = cat(&e.norm_key);
                let nq = cat(&e.norm_query);
                let el = EngL {
                    idx: eng_i,
                    ms,
                    vb: st.f32_buf(e.value_b)?,
                    kb: st.f32_buf(&kb)?,
                    nk: st.f32_buf(&nk)?,
                    nq: st.f32_buf(&nq)?,
                    gamma: st.f32_buf(e.gamma)?,
                    hcs: st.f32_buf(e.hc_scales)?,
                    eps: e.eps,
                    _mats: mats,
                };
                eng_i += 1;
                Some(el)
            }
            None => None,
        };
        let turn = match &l.ffn {
            GraphFfn::Dense { gate, up, .. } => st.hyb.pair_slots.get(&uid).and_then(|s| s.turn(&(uid, gate.idx, up.idx))),
            _ => None,
        };
        out_turns |= turn.is_some();
        out.push(HLayer { turn, mix, gu: gum, down: dm, in_norm, post_norm, inter, gelu, lim, ms_gu, ms_dn, moe, mhc, attn_out, ffn_out, layer_scale: l.layer_scale, engram, dn_under: dn_field.is_some(), tails: [0; 2] });
    }
    let loop_w = if loop_norm.is_empty() {
        None
    } else {
        if final_norm.len() != hidden || loop_norm.iter().any(|&l| l >= layers.len()) {
            return Err("a mid-stack norm past the stack or of the wrong width".into());
        }
        note(final_norm);
        Some(st.f32_buf(final_norm)?)
    };
    let (lm, logits, final_norm_buf) = match lm {
        Some((gw, rows)) => {
            if final_norm.len() != hidden {
                return Err("final norm width".into());
            }
            let logits = f4(NMAX * rows)?;
            let head_q1 = matches!(
                model.tensors.get(gw.idx).map(|e| e.dtype),
                Some(cortiq_core::TensorDtype::Q1 | cortiq_core::TensorDtype::Q1T | cortiq_core::TensorDtype::Q2TiledP | cortiq_core::TensorDtype::Q4Tiled)
            );
            // a q8_2f head: the dense arm's matvec reads all of it once a row,
            // the tiles once for a verify's rows (and the drafter's head is the
            // same tiles: one copy on the card, not two)
            let q8 = matches!(model.tensors.get(gw.idx).map(|e| e.dtype), Some(cortiq_core::TensorDtype::Q8_2f | cortiq_core::TensorDtype::Q8Row));
            let head = if gw.kind == 6 || head_q1 || (q8 && q8_head_tc) {
                let m = hmat(c, st, model, gw, rows_of(model, gw).ok_or("an f32 head")?, hidden)?;
                if rows == 0 || rows > m.rows {
                    return Err(format!("head of {rows} rows over a {}-row matrix", m.rows));
                }
                let js = mmaset(&[(&m, logits.ptr, 0, rows, rows)])?;
                Head::Mma(m, rows, js)
            } else {
                // a q8_2f (or f32) head: the dense arm's matrix and matvec
                let full = model.tensors.get(gw.idx).and_then(|e| e.shape.first().copied()).ok_or("head shape")?;
                if rows == 0 || rows > full || super::mv_shared_bytes(hidden) > c.max_shared {
                    return Err(format!("head of {rows} rows over a {full}-row matrix"));
                }
                let m = st.mat(c, model, gw, full, hidden)?;
                let mut tabs = Vec::with_capacity(NMAX);
                let mut blk = 0u32;
                for r in 0..NMAX {
                    let (mut jobs, mut b) = (Vec::new(), 0u32);
                    super::push_job(&mut jobs, &mut b, &m, logits.ptr + (r * rows * 4) as u64, 0);
                    // only the head's first `rows` rows (a trimmed vocabulary)
                    jobs[0].rows = rows as i32;
                    b = rows.div_ceil(jobs[0].rpb as usize) as u32;
                    blk = b;
                    tabs.push(Buf::from_slice(&jobs)?);
                }
                Head::Dense(m, rows, tabs, blk)
            };
            // (in the signature by content: no pointer of it is kept)
            (Some(head), logits, Some(st.f32_buf(final_norm)?))
        }
        None => (None, f4(1)?, None),
    };
    let _ = lm_rows;
    // the stream's slots: the card's memory left once the plan's other
    // weights are placed, less the reserve; every routed layer's first
    // expert built at once, its jobs the markers' rows and kinds
    let stream = match stream_plan {
        Some((_, _, cell, true)) => Some(cell),
        Some((slot, keep, cell, false)) => {
            let free = super::card_free();
            let room = stream_room(free, keep, c.resident.load(Ordering::Relaxed), super::vram_budget(), later_head);
            let n = room / slot;
            let smax = (NMAX * moe_k).min(moe_e).max(1);
            if n < 2 * smax {
                return Err(format!("expert stream: room for {n} slots of {} MB, {} wanted", slot >> 20, 2 * smax));
            }
            let stage = Buf::new(slot)?;
            let pool = Buf::new(n * slot)?;
            c.resident.fetch_add(pool.bytes as u64, Ordering::Relaxed);
            let index = stream_keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
            let mut es = ExpertStream {
                model: model.clone(),
                pool,
                stage,
                slot,
                owner: vec![None; n],
                jobs: vec![(job_zero(), job_zero()); n],
                last: vec![0; n],
                lru: (0..n).map(|s| std::cmp::Reverse((false, 0, s))).collect(),
                tick: 0,
                layers: stream_layers,
                index,
                ram: None,
                loads: 0,
            packed: 0,
            ring: HostArena::new(JOB_RING * std::mem::size_of::<HyJob>()).ok(),
            ring_at: 0,
            pack_left: usize::MAX,
            ring_stream: 0,
            sm_seen: 0,
            sm_built: 0,
            pinned: 0,
            peers: Vec::new(),
            keep_raw: false,
                hits: 0,
                load_ns: 0,
            };
            // the RAM tier the misses build from (a layer's widest expert a slot)
            es.ram = es.layers.first().and_then(|l| ram_tier(model, &l.experts, need_exp));
            // every layer's first expert built at once: its jobs the markers'
            // rows and kinds; then the tables written whole
            for li in 0..es.layers.len() {
                es.tick += 1;
                // a host-tier expert's jobs give the markers' kinds; else
                // the first expert built into a slot
                // (a present expert: a Hy4-flash cut's absent ones have no tensors)
                let e0 = es.layers[li].experts.iter().position(|x| x.0 != usize::MAX).unwrap_or(0);
                let (gj, dj) = match es.layers[li].fixed.iter().flatten().next() {
                    Some(&j) => j,
                    None => es.ensure(c, &fx, li, e0)?,
                };
                let unweighted = |j: HyJob| HyJob { w: 0, aux0: 0, aux1: 0, ..j };
                es.layers[li].marker = (unweighted(gj), unweighted(dj));
                let tables = std::mem::take(&mut es.layers[li].tables);
                for (gt, dt) in tables {
                    es.register(li, gt, dt)?;
                }
            }
            tracing::info!("cuda hybrid: expert stream of {n} card slots of {} MB ({:.1} GB)", slot >> 20, (n * slot) as f64 / 1e9);
            es.prepack(c, &fx)?;
            STREAMED.store(true, Ordering::Relaxed);
            *cell.lock().map_err(|_| "expert stream poisoned")? = Some(es);
            st.hyb.streams.insert(uid, Arc::downgrade(&cell));
            Some(cell)
        }
        None => None,
    };
    let pp = [Buf::new(NMAX * pstride * 2)?, Buf::new(NMAX * pstride * 2)?, Buf::new(NMAX * pstride * 2)?];
    // the folded launches' counters (the tails' one, then the attention's, a row
    // and KV group each), zero between launches, and the norms behind the matvecs
    let fold_n = 1 + NMAX * layers.iter().map(|l| if let GraphAttn::Full { geom, .. } = &l.attn { geom.as_ref().map_or(nkv, |g| g.nkv.max(nkv)) } else { nkv }).max().unwrap_or(1);
    let fold_cnt = Buf::from_slice(&vec![0i32; fold_n])?;
    let mut tail_recs: Vec<HyTail> = Vec::new();
    {
        let pr = prism.is_some();
        // the rows `set` reads: under its fields in its own planes, or the plan's
        let target = |set: &MmaSet, w: u64| -> Option<HyTail> {
            let (fe, nfe, q0, q1) = match (&set.pre, set.folds()) {
                (_, Some(p)) => (p.tab.ptr, p.regions as i32, p.p0.ptr, p.p1.ptr),
                (None, _) if set.blr.is_none() => (0, 0, pp[0].ptr, pp[1].ptr),
                _ => return None,
            };
            Some(HyTail { h: h.ptr, w, fe, q0, q1, cnt: fold_cnt.ptr, n: hidden as i32, nfe, eps, gemma: gemma as i32 })
        };
        for li in 0..out.len() {
            let l: &HLayer = &out[li];
            if pr || !l.plain_stream() || !l.plain_out(pr) {
                continue;
            }
            let Mix::Attn(a) = &l.mix else { continue };
            let after_o = if a.ms_out.tail_fn(&fx).is_some() { target(&l.ms_gu, l.post_norm.ptr) } else { None };
            let after_dn = match out.get(li + 1) {
                Some(x) if (l.dn_under || l.ms_dn.pre.is_none()) && l.ms_dn.tail_fn(&fx).is_some() && x.plain_stream() && x.plain_in(pr) && !loop_norm.contains(&li) => match &x.mix {
                    Mix::Attn(b) => target(&b.ms_in, x.in_norm.ptr),
                    _ => None,
                },
                _ => None,
            };
            for (k, t) in [after_o, after_dn].into_iter().enumerate() {
                if let Some(t) = t {
                    tail_recs.push(t);
                    out[li].tails[k] = tail_recs.len() as u64;
                }
            }
        }
    }
    let fold_tails = Buf::from_slice(&tail_recs)?;
    for l in &mut out {
        for t in &mut l.tails {
            if *t > 0 {
                *t = fold_tails.ptr + (*t - 1) * std::mem::size_of::<HyTail>() as u64;
            }
        }
    }
    static PLAN_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    // every attention layer's call record (MLA's included)
    let n_attn = layers.iter().filter(|l| matches!(l.attn, GraphAttn::Full { .. } | GraphAttn::Mla { .. })).count();
    let has_dash = out.iter().any(|l| matches!(&l.mix, Mix::Attn(a) if a.dash.is_some()));
    // a block-routed stack: its widest index rows and most KV groups
    let route_geo = out
        .iter()
        .filter_map(|l| match &l.mix {
            Mix::Attn(a) if a.route.is_some() => Some((a.nkv * a.hd, a.nkv)),
            _ => None,
        })
        .reduce(|a, b| (a.0.max(b.0), a.1.max(b.1)));
    let has_vres = out.iter().any(|l| matches!(&l.mix, Mix::Attn(a) if a.vres.is_some()));
    let (peer_exec, c0_arena, c0_gu_a, c0_dn_a, c0_act_cnt) = if peer_exec_on() && moe_bufs.is_some() {
        let mb = moe_bufs.as_ref().unwrap();
        let jbytes = mb.smax * std::mem::size_of::<HyJob>();
        if !peer_exec_ranges.is_empty() {
            let mut pex = Vec::with_capacity(peer_exec_ranges.len());
            let mut ords = Vec::with_capacity(peer_exec_ranges.len());
            let mut ok_all = true;
            let xp_bytes = mb.cmp.as_ref().map_or(NMAX * pstride * 2, |(_, _, _, cp)| cp[0].bytes.max(NMAX * pstride * 2));
            for &(pc, lo, hi) in &peer_exec_ranges {
                match PeerExec::new(c, pc, lo, hi, hpk, hd, mb.smax, mb.qq[0].bytes, xp_bytes) {
                    Ok(p) => {
                        ords.push(pc.ordinal);
                        pex.push(p);
                    }
                    Err(e) => {
                        tracing::warn!("cuda hybrid: peer exec on card {} disabled ({e}); falling back to Card 0 NVLink reads", pc.ordinal);
                        ok_all = false;
                        break;
                    }
                }
            }
            let _ = c.current();
            if ok_all && !pex.is_empty() {
                let pex = Arc::new(pex);
                st.hyb.peer_execs.insert(uid, (c0_arena, pex.clone()));
                tracing::info!("cuda hybrid: active parallel MoE enabled across card {} and peer(s) {:?}", c.ordinal, ords);
                (pex, c0_arena, Some(Buf::new(jbytes)?), Some(Buf::new(jbytes)?), Some(Buf::new(4)?))
            } else {
                (Arc::new(Vec::new()), c0_arena, None, None, None)
            }
        } else if let Some(&(saved_c0, ref saved_pex)) = st.hyb.peer_execs.get(&uid) {
            tracing::info!("cuda hybrid: active parallel MoE attached (reused) across card {} and {} peer(s)", c.ordinal, saved_pex.len());
            (saved_pex.clone(), saved_c0, Some(Buf::new(jbytes)?), Some(Buf::new(jbytes)?), Some(Buf::new(4)?))
        } else {
            (Arc::new(Vec::new()), c0_arena, None, None, None)
        }
    } else {
        (Arc::new(Vec::new()), c0_arena, None, None, None)
    };
    drop(_stage_buf);
    Ok(HPlan {
        turns: st.hyb.pair_slots.get(&uid).cloned().filter(|_| out_turns),
        norm_spread: few_rows(model, "CMF_HYB_NORM_SPREAD"),
        id: PLAN_ID.fetch_add(1, Ordering::Relaxed),
        // (a tree of drafts: the rows' ancestors and depths after the records)
        ci: Buf::new((n_attn.max(1) * 8 + 2 * NMAX) * 4)?,
        fold_cnt,
        _fold_tails: fold_tails,
        sig,
        consts,
        fx,
        layers: out,
        lm,
        final_norm: final_norm_buf,
        invf: invf[..half].to_vec(),
        invf_local,
        prism,
        hdmax,
        loop_norm: loop_norm.to_vec(),
        loop_w,
        mhc: match mhc_geo {
            Some((ns, iters, pre_scale, rms)) => Some(MhcPlan { ns, iters, pre_scale, rms_eps: f32::from_bits(rms), r: Buf::new(NMAX * ns * hidden * 4)?, coef: Buf::new(NMAX * 20 * 4)?, lg: Buf::new(NMAX * 24 * 4)? }),
            None => None,
        },
        kda: kda_bufs,
        mla: mla_bufs,
        dsa: dsa_bufs,
        hy4: hy4_fx,
        narrow: narrow_bufs,
        vres: if has_vres {
            Some((f4(NMAX * hidden)?, [Buf::new(NMAX * pstride * 2)?, Buf::new(NMAX * pstride * 2)?, Buf::new(NMAX * pstride * 2)?]))
        } else {
            None
        },
        route: match route_geo {
            Some((row, groups)) => Some(RouteBufs {
                raw: Buf::new(NMAX * (row + row / groups) * 4)?,
                iq: Buf::new(NMAX * row * 4)?,
                sc: Buf::new(NMAX * groups * ROUTE_WORDS * 32 * 4)?,
                bm: Buf::new(NMAX * groups * ROUTE_WORDS * 4)?,
            }),
            None => None,
        },
        dash: if has_dash {
            let cand = DASH_ROWS * DASH_BLOCKS;
            Some(DashBufs {
                cands: Buf::new(cand * 4)?,
                coff: Buf::new((DASH_ROWS + 1) * 4)?,
                tab: Buf::new(DASH_ROWS * 64 * 2 * 4)?,
                rec: Buf::new(4 * 4)?,
                sc: Buf::new(cand * 4)?,
                sel: Buf::new(DASH_ROWS * 17 * 4)?,
                bias: Buf::new(DASH_ROWS * 16 * 4)?,
            })
        } else {
            None
        },
        own_geom: hdmax != hd || kvmax != nkv * hd,
        half,
        nh,
        nkv,
        hd,
        hpk,
        hidden,
        gemma,
        eps,
        scale,
        h,
        xn,
        q,
        k,
        v,
        qg,
        gate,
        ao,
        qkv,
        z,
        o,
        of,
        logits,
        tab,
        ids,
        pp,
        qq,
        pstride,
        qrow,
        cdmax,
        vdmax,
        nvmax,
        moe: moe_bufs,
        yo,
        hgv,
        stream,
        peer_exec,
        c0_arena,
        c0_gu_a,
        c0_dn_a,
        c0_act_cnt,
        engram: eng_bufs,
    })
}

#[allow(clippy::too_many_arguments)]
fn plan_for(
    c: &Ctx,
    st: &mut State,
    model: &Arc<CmfModel>,
    layers: &[GraphLayer],
    layer_base: usize,
    lm: Option<(&GraphW, usize)>,
    final_norm: &[f32],
    nh: usize,
    nkv: usize,
    hd: usize,
    rd: usize,
    hidden: usize,
    gemma: bool,
    eps: f32,
    scale: f32,
    invf: &[f32],
    first_pos: usize,
    upto: usize,
    loop_norm: &[usize],
) -> Res<Arc<HPlan>> {
    // (a call of the head alone holds no rows)
    if crate::gpu::tight_card() && !layers.is_empty() {
        st.hyb.rows_wanted = tight_rows(model, upto, st.kv_hint);
        let left = st.hyb.rows_left.get(&model.uid()).copied().unwrap_or(usize::MAX);
        // too few rows left, or five times too many (a long prompt sealed, or another sequence): fewer pairs take turns. The
        // build takes 2 to 3 s; six pairs fewer pay it back after 300 tokens (RTX 3060, a prompt of 29 000 sealed)
        let wanted = st.hyb.rows_wanted;
        if st.hyb.pair_slots.contains_key(&model.uid()) && (upto > left || (left < usize::MAX && left >= 5 * wanted)) && turns_drop(c, st, model)? {
            tracing::info!("cuda hybrid: the call reaches row {upto}, the weights left room for {left}: placed again for {wanted}");
        }
    }
    // A call-wide table narrower than the call-wide width (Spark-X2.5: the
    // width is layer 0's, a sliding layer rotating all 256 dims, the table
    // the full layers' 32 frequencies): the first attention layer's own
    // rotation is the call's, the others ride their own tables.
    let (rd, invf) = match layers.iter().find_map(|l| match &l.attn {
        GraphAttn::Full { geom: Some(g), .. } if g.dash.is_none() && g.invf.len() >= g.rd / 2 => Some((g.rd, g.invf)),
        _ => None,
    }) {
        Some(own) if invf.len() < rd / 2 => own,
        _ => (rd, invf),
    };
    let key = (model.uid(), layer_base, layers.len(), lm.is_some());
    let mut sig = hsig(model, layers, lm, final_norm, nh, nkv, hd, rd, hidden, gemma, invf);
    // a Looped Transformer's mid-stack norms are part of the plan
    sig.push(usize::MAX);
    sig.extend_from_slice(loop_norm);
    if let Some(p) = st.hyb.plans.get(&key) {
        if p.sig == sig && p.eps == eps && p.scale == scale {
            // SAFETY: the signature holds these addresses and lengths, and the
            // caller's slices are alive for the call.
            let same = first_pos != 0
                || p.consts.iter().all(|&(ptr, len, fp)| {
                    crate::gpu::fp_f32(unsafe { std::slice::from_raw_parts(ptr as *const f32, len) }) == fp
                });
            if same {
                return Ok(p.clone());
            }
        }
    }
    c.sync()?;
    let t0 = std::time::Instant::now();
    let p = Arc::new(build(c, st, model, layers, lm, final_norm, nh, nkv, hd, rd, hidden, gemma, eps, scale, invf, sig, loop_norm)?);
    mem_report(c, st, &format!("a plan of {} layers", p.layers.len()));
    tracing::info!(
        "cuda hybrid graph: {} layers resident, {:.2} GB of weights, built in {:.1} s (repack {:.1} s, upload {:.1} s, single weights {:.1} s, job tables {:.1} s)",
        p.layers.len(),
        c.resident.load(Ordering::Relaxed) as f64 / 1e9,
        t0.elapsed().as_secs_f64(),
        REPACK_NS.swap(0, Ordering::Relaxed) as f64 / 1e9,
        UPLOAD_NS.swap(0, Ordering::Relaxed) as f64 / 1e9,
        HMAT_NS.swap(0, Ordering::Relaxed) as f64 / 1e9,
        SETS_NS.swap(0, Ordering::Relaxed) as f64 / 1e9
    );
    st.hyb.plans.insert(key, p.clone());
    Ok(p)
}

/// (sin, cos) per row and frequency, `[row][pair][2]`, as the host's table.
/// The call's rotation rows, followed by the local table's when the plan has one.
fn plan_tab(plan: &HPlan, positions: impl Iterator<Item = usize> + Clone) -> Vec<f32> {
    let mut t = rope_rows(&plan.invf, positions.clone());
    for (l, sc) in &plan.invf_local {
        // the amplitude multiplies the rotated pair: both sin and cos
        t.extend(rope_rows(l, positions.clone()).into_iter().map(|v| v * sc));
    }
    t
}

fn rope_rows(invf: &[f32], positions: impl Iterator<Item = usize> + Clone) -> Vec<f32> {
    if let Some(tab) = super::mrope::turns(invf, positions.clone()) {
        return tab;
    }
    if let Some(tab) = crate::hy4::picture_turns(invf, positions.clone()) {
        return tab;
    }
    let mut tab = Vec::new();
    for p in positions {
        for &f in invf {
            let (s, co) = (p as f32 * f).sin_cos();
            tab.push(s);
            tab.push(co);
        }
    }
    tab
}

/// `KvMirror::sync_to` for an f16 mirror: rewind past rows of another
/// continuation, or take the rows the host holds (as f16) and the card does
/// not. Ok(false): the host does not hold them either.
#[allow(clippy::too_many_arguments)]
fn sync_half(c: &Ctx, m: &mut KvMirror, cpu_k: &[Vec<f32>], cpu_v: &[Vec<f32>], cpu_base: usize, nkv: usize, hd: usize, upto: usize) -> Res<bool> {
    if m.stored > upto {
        if upto >= m.base {
            m.stored = upto;
        } else {
            m.base = 0;
            m.stored = 0;
        }
    }
    if m.stored == upto {
        return Ok(true);
    }
    let from = m.stored;
    let n = upto - from;
    let have = cpu_k.first().map_or(0, |k| k.len() / hd);
    if cpu_k.len() != nkv || cpu_v.len() != nkv || from < cpu_base || upto > cpu_base + have {
        return Ok(false);
    }
    m.reserve(c, n, 0)?;
    let row = nkv * hd;
    let mut kb = vec![0u16; n * row];
    let mut vb = vec![0u16; n * row];
    for r in 0..n {
        let src = (from - cpu_base + r) * hd;
        for g in 0..nkv {
            for d in 0..hd {
                kb[r * row + g * hd + d] = cortiq_core::quant::f32_to_f16(cpu_k[g][src + d]);
                vb[r * row + g * hd + d] = cortiq_core::quant::f32_to_f16(cpu_v[g][src + d]);
            }
        }
    }
    let off = ((from - m.base) * row * 2) as u64;
    unsafe {
        cu::memcpy_htod_async(m.kptr() + off, &kb, c.stream).map_err(derr)?;
        cu::memcpy_htod_async(m.vptr() + off, &vb, c.stream).map_err(derr)?;
    }
    // the host vectors go when this returns
    c.sync()?;
    m.stored = upto;
    Ok(true)
}

/// Bring every layer's state to `pos0` rows before anything is launched:
/// the K/V mirrors (from the host's rows where the card lacks them) and the
/// A block-routed layer's index keys for rows `pos0..pos0 + n`: made, reset
/// at a new sequence, or grown (the rows so far copied). `hint`: the rows
/// the prompt is about to bring.
#[allow(clippy::too_many_arguments)]
fn route_ensure(c: &Ctx, st: &mut State, key: (u64, usize), hd: usize, block: usize, pos0: usize, n: usize, hint: usize) -> Result<(), (bool, String)> {
    let soft = |e: String| (false, e);
    let need = pos0 + n;
    if need > ROUTE_WORDS * 32 * block {
        return Err(soft(format!("a block route past {} positions", ROUTE_WORDS * 32 * block)));
    }
    if let Some(e) = st.hyb.route.get_mut(&key) {
        if pos0 == 0 {
            e.next_pos = 0;
        } else if e.next_pos != pos0 {
            return Err((true, format!("index keys of layer {} are at row {}, the call at {pos0}", key.1, e.next_pos)));
        }
        if need <= e.cap {
            return Ok(());
        }
    } else if pos0 > 0 {
        return Err(soft("index keys missing for a nonzero position".into()));
    }
    let old = st.hyb.route.remove(&key);
    let grown = old.as_ref().map_or(0, |o| o.cap + (o.cap / 2).max(1024));
    let cap = need.max(grown).max(if hint >= need { hint + (hint / 8).max(256) } else { 0 }).max(4096).next_multiple_of(block);
    let ik = Buf::new(cap * hd * 2).map_err(soft)?;
    let bytes = (cap * hd * 2) as u64;
    let at = if pos0 == 0 { 0 } else { old.as_ref().map_or(0, |o| o.next_pos) };
    if let Some(o) = &old {
        if at > 0 {
            unsafe { cu::memcpy_dtod_async(ik.ptr, o.ik.ptr, at * hd * 2, c.stream).map_err(|e| soft(derr(e)))? };
        }
        // the old rows may still be read by queued work
        c.sync().map_err(soft)?;
        c.kv_bytes.fetch_sub(o.bytes, Ordering::Relaxed);
    }
    c.kv_bytes.fetch_add(bytes, Ordering::Relaxed);
    st.hyb.route.insert(key, RouteState { ik, cap, next_pos: at, bytes });
    Ok(())
}

/// GDN states (fresh at a sequence start, seeded from the host's state after
/// a host prefill). Err(true): the card holds state this call cannot use.
#[allow(clippy::too_many_arguments)]
/// A DSA layer's caches for rows `pos0..pos0 + n`: made, reset at a new
/// sequence, or grown (doubling, the rows so far copied).
fn dsa_ensure(c: &Ctx, st: &mut State, key: (u64, usize), d: &DsaL, lora: usize, pos0: usize, n: usize) -> Result<(), (bool, String)> {
    let soft = |e: String| (false, e);
    let need = pos0 + n;
    if let Some(e) = st.hyb.dsa.get_mut(&key) {
        if pos0 == 0 {
            e.next_pos = 0;
        } else if e.next_pos != pos0 {
            return Err((true, format!("DSA state of layer {} is at row {}, the call at {pos0}", key.1, e.next_pos)));
        }
        if need <= e.cap {
            return Ok(());
        }
    } else if pos0 > 0 {
        return Err(soft("DSA caches missing for a nonzero position".into()));
    }
    // (it stays until the larger ones are there: a card without the room keeps the conversation)
    let old = st.hyb.dsa.get(&key);
    let cap = need.max(old.as_ref().map_or(0, |o| 2 * o.cap)).max(4096).next_multiple_of(d.kp * 64);
    let np = cap / d.kp;
    // Hy4-flash: [latent | rotated shared key] rows and no gate cache
    let (lora, gw) = match &d.hy {
        Some(h) => (lora + h.rope, 1),
        None => (lora, cap * d.id),
    };
    let sizes = [cap * lora, cap * d.id, gw, np * d.id, np];
    let bufs: Vec<Buf> = sizes.iter().map(|&k| Buf::new(k * 4)).collect::<Res<Vec<_>>>().map_err(soft)?;
    let fresh = match &d.hy {
        Some(h) if old.is_none_or(|o| o.kept.is_none()) => {
            let width = d.topk + d.kp;
            Some(Kept { sel: Buf::new(NMAX * width * 4).map_err(soft)?, nsel: Buf::new(NMAX * 4).map_err(soft)?, width, keep: h.keep, kp: d.kp, pos0: 0, n: 0, chose: false })
        }
        _ => None,
    };
    let bytes = sizes.iter().map(|&k| (k * 4) as u64).sum::<u64>();
    let at = old.as_ref().map_or(0, |o| o.next_pos);
    if let Some(o) = old {
        let rows = [at * lora, at * d.id, if d.hy.is_some() { 0 } else { at * d.id }, (at / d.kp) * d.id];
        let src = [o.lat.ptr, o.ikc.ptr, o.gtc.ptr, o.pooled.ptr];
        for k in 0..4 {
            if rows[k] > 0 {
                unsafe { cu::memcpy_dtod_async(bufs[k].ptr, src[k], rows[k] * 4, c.stream).map_err(|e| soft(derr(e)))? };
            }
        }
        c.sync().map_err(soft)?;
    }
    let old = st.hyb.dsa.remove(&key);
    c.kv_bytes.fetch_sub(old.as_ref().map_or(0, |o| o.bytes), Ordering::Relaxed);
    c.kv_bytes.fetch_add(bytes, Ordering::Relaxed);
    let mut it = bufs.into_iter();
    let mut next = || it.next().ok_or_else(|| soft("DSA buffers".into()));
    let (lat, ikc, gtc, pooled, sc) = (next()?, next()?, next()?, next()?, next()?);
    let kept = old.and_then(|o| o.kept).or(fresh);
    st.hyb.dsa.insert(key, DsaState { lat, ikc, gtc, pooled, sc, cap, next_pos: if pos0 == 0 { 0 } else { at }, bytes, kept });
    Ok(())
}

fn admit(
    c: &Ctx,
    st: &mut State,
    plan: &HPlan,
    layers: &[GraphLayer],
    kv_id: u64,
    layer_base: usize,
    pos0: usize,
    n: usize,
    hint: usize,
    sealed: &[bool],
) -> Result<(), (bool, String)> {
    let soft = |e: String| (false, e);
    for (li, (pl, l)) in plan.layers.iter().zip(layers).enumerate() {
        let key = (kv_id, layer_base + li);
        if sealed.get(li).copied().unwrap_or(false) {
            continue;
        }
        match (&pl.mix, &l.attn) {
            (Mix::Attn(a), GraphAttn::Full { cpu_k, cpu_v, cpu_base, .. } | GraphAttn::Mla { cpu_k, cpu_v, cpu_base, .. }) => {
                // a DSA layer's caches; past its `topk` the mirror stops
                // growing, so it is sized to that at once (the plan's reserve
                // holds it, `dsa_mirror_bytes`)
                let mut hint = hint;
                if let Some(r) = &a.route {
                    route_ensure(c, st, key, a.hd, r.block, pos0, n, hint)?;
                }
                if let Some((d, lora)) = a.mla.as_ref().and_then(|m| m.dsa.as_ref().map(|d| (d, m.lora))) {
                    dsa_ensure(c, st, key, d, lora, pos0, n)?;
                    if pos0 + n > d.topk {
                        continue;
                    }
                    hint = d.topk;
                }
                // f16 rows: `row` counts f32 slots of a mirror, so half the values
                // (the layer's own head geometry)
                let row = a.nkv * a.hd / 2;
                let fresh_half = !st.hyb.half.contains(&key);
                // A sliding layer keeps only its window on the card where that
                // was measured (`win_mirror`: Hy4-flash's gated layers, and
                // Aion's 21 window layers, which held a 32k prompt whole: 2.7 GB
                // of an L4 for rows no query reads). `CMF_HY4_MIRROR_WIN=0`: the
                // whole history kept, the window applied by the attention alone.
                let win = if a.win_mirror && std::env::var("CMF_HY4_MIRROR_WIN").as_deref() != Ok("0") { a.window.unwrap_or(0) } else { 0 };
                if !st.hyb.aside.is_empty() && st.kv.get(&key).is_none_or(|m| pos0 + n > m.base + m.cap) {
                    super::aside_make_room(c, st, ((pos0 + n).max(hint) * row * 9) as u64);
                }
                let m = st.kv.entry(key).or_insert_with(|| KvMirror::new(row, win));
                if m.row != row || m.window != win || fresh_half {
                    let _ = c.sync();
                    c.kv_bytes.fetch_sub((m.cap * m.row * 8) as u64, Ordering::Relaxed);
                    *m = KvMirror::new(row, win);
                }
                st.hyb.half.insert(key);
                let m = st.kv.get_mut(&key).unwrap();
                match sync_half(c, m, cpu_k, cpu_v, *cpu_base, a.nkv, a.hd, pos0) {
                    Ok(true) => m.reserve(c, n, hint).map_err(soft)?,
                    Ok(false) if m.stored < pos0 && m.stored >= m.base => {
                        // Rows neither on the card nor on the host: positions
                        // a draft block never saw (the plain tokens of a
                        // speculation trial). The wgpu graph reads whatever
                        // its mirror holds there; here they are zero rows,
                        // which a draft's attention sees as keys of score 0.
                        let gap = pos0 - m.stored;
                        m.reserve(c, gap + n, hint).map_err(soft)?;
                        let off = ((m.stored - m.base) * m.row * 4) as u64;
                        unsafe {
                            cu::memset_d8_async(m.kptr() + off, 0, gap * m.row * 4, c.stream).map_err(|e| soft(derr(e)))?;
                            cu::memset_d8_async(m.vptr() + off, 0, gap * m.row * 4, c.stream).map_err(|e| soft(derr(e)))?;
                        }
                        if debug() {
                            eprintln!("cuda hybrid: layer {li} of sequence {kv_id}: {gap} K/V rows to {pos0} filled with zeros");
                        }
                        m.stored = pos0;
                    }
                    Ok(false) => return Err(soft("a layer's K/V rows are neither on the card nor on the host".into())),
                    Err(e) => return Err(soft(e)),
                }
            }
            (Mix::Gdn(g), GraphAttn::Gdn { cpu_state, .. }) => {
                let dims = (g.nv, g.nk, g.dk, g.dv, g.kk);
                let ring_n = (g.kk - 1) * g.cdim;
                let s_n = g.nv * g.dk * g.dv;
                if let Some(gs) = st.hyb.gdn.get_mut(&key) {
                    if gs.dims == dims && gs.next_pos == pos0 {
                        continue;
                    }
                    if gs.dims == dims && pos0 == 0 {
                        // a new sequence on the same id: no history
                        unsafe {
                            cu::memset_d8_async(gs.s.ptr, 0, s_n * 4, c.stream).map_err(|e| soft(derr(e)))?;
                            cu::memset_d8_async(gs.ring.ptr, 0, ring_n.max(1) * 4, c.stream).map_err(|e| soft(derr(e)))?;
                        }
                        gs.next_pos = 0;
                        gs.tape = None;
                        continue;
                    }
                    return Err((true, format!("GDN state of layer {li} is at row {}, the call at {pos0}", gs.next_pos)));
                }
                if pos0 > 0 && cpu_state.len() != ring_n + s_n {
                    return Err(soft("GDN host seed missing for a nonzero position".into()));
                }
                // the seven buffers of a layer in one allocation, zeroed
                let sizes = [s_n, ring_n, NMAX * plan.cdmax, NMAX * g.cdim, NMAX * 2 * g.nv, s_n, ring_n].map(|n| (n.max(1) * 4).next_multiple_of(256));
                let alloc = || -> Res<GdnState> {
                    let all = Buf::new(sizes.iter().sum())?;
                    unsafe { cu::memset_d8_async(all.ptr, 0, all.bytes, c.stream).map_err(derr)? };
                    let mut at = 0usize;
                    let mut v = Vec::with_capacity(sizes.len());
                    for &n in &sizes {
                        v.push(all.view(at, n));
                        at += n;
                    }
                    let mut v = v.into_iter();
                    let mut next = || v.next().ok_or("GDN state views");
                    let (s, ring, t_qkv, t_cq, t_gb, s_save, ring_save) = (next()?, next()?, next()?, next()?, next()?, next()?, next()?);
                    if pos0 > 0 {
                        unsafe {
                            if ring_n > 0 {
                                cu::memcpy_htod_async(ring.ptr, &cpu_state[..ring_n], c.stream).map_err(derr)?;
                            }
                            cu::memcpy_htod_async(s.ptr, &cpu_state[ring_n..], c.stream).map_err(derr)?;
                        }
                    }
                    Ok(GdnState {
                        dims,
                        _all: all,
                        s,
                        ring,
                        next_pos: pos0,
                        t_qkv,
                        t_stride: plan.cdmax,
                        t_cq,
                        t_gb,
                        s_save,
                        ring_save,
                        tape: None,
                        snap: None,
                    })
                };
                let gs = alloc().map_err(soft)?;
                c.kv_bytes.fetch_add(((s_n * 2 + ring_n * 2 + NMAX * (2 * g.cdim + 2 * g.nv)) * 4) as u64, Ordering::Relaxed);
                st.hyb.gdn.insert(key, gs);
            }
            (Mix::Kda(g), GraphAttn::Kda { cpu_state, .. }) => {
                // a GDN layer's state (nv = nk = the heads): the conv ring of the
                // q | k | v channels, S; the host's rings are one a projection
                let dims = (g.nh, g.nh, g.dk, g.dv, g.kk);
                let ring_n = (g.kk - 1) * g.cdim;
                let s_n = g.nh * g.dk * g.dv;
                if let Some(gs) = st.hyb.gdn.get_mut(&key) {
                    if gs.dims == dims && gs.next_pos == pos0 {
                        continue;
                    }
                    if gs.dims == dims && pos0 == 0 {
                        // a new sequence on the same id: no history
                        unsafe {
                            cu::memset_d8_async(gs.s.ptr, 0, s_n * 4, c.stream).map_err(|e| soft(derr(e)))?;
                            cu::memset_d8_async(gs.ring.ptr, 0, ring_n.max(1) * 4, c.stream).map_err(|e| soft(derr(e)))?;
                        }
                        gs.next_pos = 0;
                        gs.tape = None;
                        continue;
                    }
                    return Err((true, format!("KDA state of layer {li} is at row {}, the call at {pos0}", gs.next_pos)));
                }
                if pos0 > 0 && cpu_state.len() != ring_n + s_n {
                    return Err(soft("KDA host seed missing for a nonzero position".into()));
                }
                // the seven buffers of a layer in one allocation, zeroed
                let sizes = [s_n, ring_n, NMAX * plan.cdmax, NMAX * g.cdim, NMAX * 2 * g.nh, s_n, ring_n].map(|n| (n.max(1) * 4).next_multiple_of(256));
                let alloc = || -> Res<GdnState> {
                    let all = Buf::new(sizes.iter().sum())?;
                    unsafe { cu::memset_d8_async(all.ptr, 0, all.bytes, c.stream).map_err(derr)? };
                    let mut at = 0usize;
                    let mut v = Vec::with_capacity(sizes.len());
                    for &n in &sizes {
                        v.push(all.view(at, n));
                        at += n;
                    }
                    let mut v = v.into_iter();
                    let mut next = || v.next().ok_or("GDN state views");
                    let (s, ring, t_qkv, t_cq, t_gb, s_save, ring_save) = (next()?, next()?, next()?, next()?, next()?, next()?, next()?);
                    if pos0 > 0 {
                        unsafe {
                            if ring_n > 0 {
                                // [q ring | k ring | v ring] (each [kk - 1][its channels])
                                // into one ring of [kk - 1][q | k | v]
                                let (kd, vd, rows) = (g.nh * g.dk, g.nh * g.dv, g.kk - 1);
                                let mut r = vec![0f32; ring_n];
                                for j in 0..rows {
                                    let dst = &mut r[j * g.cdim..(j + 1) * g.cdim];
                                    dst[..kd].copy_from_slice(&cpu_state[j * kd..(j + 1) * kd]);
                                    dst[kd..2 * kd].copy_from_slice(&cpu_state[rows * kd + j * kd..rows * kd + (j + 1) * kd]);
                                    dst[2 * kd..].copy_from_slice(&cpu_state[2 * rows * kd + j * vd..2 * rows * kd + (j + 1) * vd]);
                                }
                                super::htod(ring.ptr, &r)?;
                            }
                            cu::memcpy_htod_async(s.ptr, &cpu_state[ring_n..], c.stream).map_err(derr)?;
                        }
                    }
                    Ok(GdnState {
                        dims,
                        _all: all,
                        s,
                        ring,
                        next_pos: pos0,
                        t_qkv,
                        t_stride: plan.cdmax,
                        t_cq,
                        t_gb,
                        s_save,
                        ring_save,
                        tape: None,
                        snap: None,
                    })
                };
                let gs = alloc().map_err(soft)?;
                c.kv_bytes.fetch_add(((s_n * 2 + ring_n * 2 + NMAX * (2 * g.cdim + 2 * g.nh)) * 4) as u64, Ordering::Relaxed);
                st.hyb.gdn.insert(key, gs);
            }
            (Mix::Conv(cv), GraphAttn::ShortConv { cpu_state, .. }) => {
                // the ring rides a GDN state with no recurrent matrix: dims whose
                // conv width is the hidden one (nv 1, dv hidden, no keys), so the
                // state helpers size its ring right ([channel][k - 1], the host's)
                let dims = (1, 0, 0, plan.hidden, cv.kernel);
                let ring_n = (cv.kernel - 1) * plan.hidden;
                if let Some(gs) = st.hyb.gdn.get_mut(&key) {
                    if gs.dims == dims && gs.next_pos == pos0 {
                        continue;
                    }
                    if gs.dims == dims && pos0 == 0 {
                        unsafe { cu::memset_d8_async(gs.ring.ptr, 0, ring_n.max(1) * 4, c.stream).map_err(|e| soft(derr(e)))? };
                        gs.next_pos = 0;
                        gs.tape = None;
                        continue;
                    }
                    return Err((true, format!("short-conv ring of layer {li} is at row {}, the call at {pos0}", gs.next_pos)));
                }
                if pos0 > 0 && cpu_state.len() != ring_n {
                    return Err(soft("short-conv host seed missing for a nonzero position".into()));
                }
                let sizes = [1usize, ring_n, 1, 1, 1, 1, ring_n].map(|n| (n.max(1) * 4).next_multiple_of(256));
                let alloc = || -> Res<GdnState> {
                    let all = Buf::new(sizes.iter().sum())?;
                    unsafe { cu::memset_d8_async(all.ptr, 0, all.bytes, c.stream).map_err(derr)? };
                    let mut at = 0usize;
                    let mut v = Vec::with_capacity(sizes.len());
                    for &n in &sizes {
                        v.push(all.view(at, n));
                        at += n;
                    }
                    let mut v = v.into_iter();
                    let mut next = || v.next().ok_or("short-conv state views");
                    let (s, ring, t_qkv, t_cq, t_gb, s_save, ring_save) = (next()?, next()?, next()?, next()?, next()?, next()?, next()?);
                    if pos0 > 0 && ring_n > 0 {
                        unsafe { cu::memcpy_htod_async(ring.ptr, &cpu_state[..ring_n], c.stream).map_err(derr)? };
                    }
                    Ok(GdnState { dims, _all: all, s, ring, next_pos: pos0, t_qkv, t_stride: plan.cdmax, t_cq, t_gb, s_save, ring_save, tape: None, snap: None })
                };
                let gs = alloc().map_err(soft)?;
                // the count `reset` takes back for these dims
                c.kv_bytes.fetch_add(((ring_n * 2 + NMAX * (2 * plan.hidden + 2)) * 4) as u64, Ordering::Relaxed);
                st.hyb.gdn.insert(key, gs);
            }
            _ => return Err(soft(format!("layer {li}: descriptors changed under the plan"))),
        }
    }
    Ok(())
}

/// A sealed layer's far field on the card (attn.cu's `O1Dev` with f16 near
/// rows: the sinks and the rows kept exact, then the ring of the window, laid
/// out as a K/V mirror; the landmarks and each head's far accumulators). It
/// goes up once per seal epoch and moves with every row from there.
struct HO1 {
    epoch: u64,
    /// The position of the next row that may move this state; None until the
    /// first one has.
    next_pos: Option<usize>,
    bytes: u64,
    nk: Buf,
    nv: Buf,
    kt: Buf,
    qt: Buf,
    mu: Buf,
    mz: Buf,
    th: Buf,
    ns: usize,
    w: usize,
    m: usize,
    win_len: usize,
    win_head: usize,
    far_len: usize,
    scale: f32,
    rect_fm: bool,
    /// A verify window's rows (the first row's index, rows): written after the
    /// near rows, not yet in the window; `spec_commit` moves the accepted ones.
    spec: Option<(usize, usize)>,
    /// The layer's geometry: KV heads, query heads a KV head, head width.
    nkv: usize,
    hpk: usize,
    hd: usize,
}

/// A sealed layer's far field up for this epoch (unless it is already).
#[allow(clippy::too_many_arguments)]
fn o1_ensure(c: &Ctx, st: &mut State, key: (u64, usize), views: &[crate::nystrom::O1DeviceView<'_>], epoch: u64, hpk: usize, nkv: usize, hd: usize) -> Res<()> {
    if st.hyb.o1.get(&key).is_some_and(|d| d.epoch == epoch) {
        return Ok(());
    }
    let g0 = views.first().ok_or("far field: a layer without groups")?;
    let (m, ns, w) = (g0.m_eff, g0.sink_len, g0.w);
    let rect_fm = g0.heads.first().is_some_and(|h| h.rect_fm);
    if views.len() != nkv
        || views.iter().any(|v| {
            v.exact_only
                || v.d != hd
                || v.dv != hd
                || v.m_eff != m
                || v.sink_len != ns
                || v.w != w
                || v.heads.len() != hpk
                || v.win_len != g0.win_len
                || v.win_head != g0.win_head
                || v.far_len != g0.far_len
                || v.scale != g0.scale
                || v.heads.iter().any(|h| h.rect_fm != rect_fm)
        })
    {
        return Err("far field: the groups of a layer disagree, or one is exact-only".into());
    }
    if m == 0 || m > 64 || hpk * m > 1024 || w == 0 || g0.win_len > w {
        return Err(format!("far field: {m} landmarks x {hpk} heads a group, window {w}: outside the kernels"));
    }
    let row = nkv * hd;
    let h16 = cortiq_core::quant::f32_to_f16;
    // room after the near rows for a verify window's rows, or a prompt chunk's
    let extra = NMAX.max(SEAL_ROWS);
    let mut nk = vec![0u16; (ns + w + extra) * row];
    let mut nv = vec![0u16; (ns + w + extra) * row];
    let (mut kt, mut qt, mut mu, mut mz, mut th) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (g, v) in views.iter().enumerate() {
        let have = (v.win_k.len() / hd).min(v.win_v.len() / hd).min(w);
        if v.sink_k.len() != ns * hd || v.sink_v.len() != ns * hd || v.k_tilde.len() != m * hd || have < v.win_len {
            return Err("far field: sink, window or landmark rows of an unexpected length".into());
        }
        for r in 0..ns {
            for d in 0..hd {
                nk[(r * nkv + g) * hd + d] = h16(v.sink_k[r * hd + d]);
                nv[(r * nkv + g) * hd + d] = h16(v.sink_v[r * hd + d]);
            }
        }
        for r in 0..have {
            for d in 0..hd {
                nk[((ns + r) * nkv + g) * hd + d] = h16(v.win_k[r * hd + d]);
                nv[((ns + r) * nkv + g) * hd + d] = h16(v.win_v[r * hd + d]);
            }
        }
        kt.extend_from_slice(v.k_tilde);
        for h in &v.heads {
            if h.q_tilde.len() != m * hd || h.mu.len() != m * m || h.m_max.len() != m || h.z_hat.len() != m || h.t_hat.len() != m * hd {
                return Err("far field: a head's skeleton of an unexpected length".into());
            }
            qt.extend_from_slice(h.q_tilde);
            mu.extend_from_slice(h.mu);
            mz.extend_from_slice(h.m_max);
            mz.extend_from_slice(h.z_hat);
            th.extend_from_slice(h.t_hat);
        }
    }
    // queued work may still read the epoch being replaced
    c.sync()?;
    let bytes = ((nk.len() + nv.len()) * 2 + (kt.len() + qt.len() + mu.len() + mz.len() + th.len()) * 4) as u64;
    let d = HO1 {
        epoch,
        next_pos: None,
        bytes,
        nk: Buf::from_slice(&nk)?,
        nv: Buf::from_slice(&nv)?,
        kt: Buf::from_slice(&kt)?,
        qt: Buf::from_slice(&qt)?,
        mu: Buf::from_slice(&mu)?,
        mz: Buf::from_slice(&mz)?,
        th: Buf::from_slice(&th)?,
        ns,
        w,
        m,
        win_len: g0.win_len,
        win_head: g0.win_head,
        far_len: g0.far_len,
        scale: g0.scale,
        rect_fm,
        spec: None,
        nkv,
        hpk,
        hd,
    };
    if debug() {
        eprintln!(
            "cuda hybrid: far field of layer {} on the card (epoch {epoch}): {ns} exact rows, window {} of {w}, {m} landmarks, {} keys far, {:.1} MB",
            key.1,
            d.win_len,
            d.far_len,
            bytes as f64 / 1e6
        );
    }
    c.kv_bytes.fetch_add(bytes, Ordering::Relaxed);
    if let Some(old) = st.hyb.o1.insert(key, d) {
        c.kv_bytes.fetch_sub(old.bytes, Ordering::Relaxed);
    }
    Ok(())
}

/// One small-path call's launch inputs, made by `book`, which also moves
/// the host-side cursors (mirror rows, GDN positions and tapes).
struct Book {
    /// Per layer: the GDN state's buffers, or the mirror's K and V.
    layers: Vec<[u64; 7]>,
    /// The call record of every attention layer, 8 words each:
    /// n0 (mirror rows before the call), the mirror row of the first row,
    /// rb, ncap, nbcap.
    ci: Vec<i32>,
    /// The attention scratch (S, Mx, P, E).
    scratch: [u64; 4],
    /// Key blocks the attention's launches cover: every row's, by the longest record.
    grid: usize,
    /// Per layer: 0 its exact mirror, 1 a far field, 2 a far field whose ring
    /// row goes into the far sums first.
    far: Vec<u8>,
    /// Per layer: a far field's landmarks, scale and rectification.
    farp: Vec<(usize, f32, bool)>,
    /// Per layer: a DSA layer's call (`DsaCall`).
    dsa: Vec<Option<DsaCall>>,
    /// The conversations of a call that holds several (`run_shared`); this record is then the first one's.
    parts: Vec<Part>,
}

/// One conversation's rows in a small-path call of several: its own records and where they lie on the card, the call's
/// rows before its own and their number.
struct Part {
    bk: Book,
    cib: u64,
    row: usize,
    n: usize,
}

/// Rows a key block of the decode attention takes for `keys` keys (64 up to
/// 8192 keys, so a window's rows match their one-row steps there).
fn attn_rb(keys: usize) -> usize {
    64 * keys.div_ceil(8192).max(1)
}

/// Key blocks the attention grid covers: every count `attn_rb` allows.
const ATTN_NBLK: usize = 129;

#[allow(clippy::too_many_arguments)]
fn book(
    c: &Ctx,
    st: &mut State,
    plan: &HPlan,
    kv_id: u64,
    layer_base: usize,
    pos0: usize,
    n: usize,
    tape: bool,
    kcap: usize,
    sealed: &[bool],
) -> Res<Book> {
    let (nh, hd) = (plan.nh, plan.hd);
    let mut layers = Vec::with_capacity(plan.layers.len());
    let mut far = Vec::with_capacity(plan.layers.len());
    let mut farp = Vec::with_capacity(plan.layers.len());
    let mut dsa = Vec::with_capacity(plan.layers.len());
    let mut ci = Vec::new();
    let mut keys_max = 0usize;
    for (li, pl) in plan.layers.iter().enumerate() {
        let key = (kv_id, layer_base + li);
        // a layer past this call's span: its records hold, its state does not move
        if !in_span(li) {
            dsa.push(None);
            far.push(0);
            farp.push((0, 0.0, false));
            layers.push([0; 7]);
            if matches!(&pl.mix, Mix::Attn(_)) {
                ci.extend([0i32; 8]);
            }
            continue;
        }
        // a DSA layer: its caches move on; past `topk` the mirror is not read
        let dcall = match &pl.mix {
            Mix::Attn(a) => match a.mla.as_ref().and_then(|m| m.dsa.as_ref()) {
                Some(d) => {
                    let s = st.hyb.dsa.get_mut(&key).ok_or("DSA caches missing")?;
                    s.next_pos = pos0 + n;
                    let mode = pos0 + n > d.topk;
                    let (sel, nsel) = match &mut s.kept {
                        Some(k) if n <= NMAX => {
                            (k.pos0, k.n, k.chose) = (pos0, n, mode);
                            (k.sel.ptr, k.nsel.ptr)
                        }
                        _ => (0, 0),
                    };
                    Some(DsaCall { mode, pos0, lat: s.lat.ptr, ikc: s.ikc.ptr, gtc: s.gtc.ptr, pooled: s.pooled.ptr, sc: s.sc.ptr, sel, nsel })
                }
                None => None,
            },
            _ => None,
        };
        dsa.push(dcall);
        if sealed.get(li).copied().unwrap_or(false) && matches!(&pl.mix, Mix::Attn(a) if a.nkv != plan.nkv || a.hd != plan.hd) {
            return Err("a sealed far field over a layer head geometry of its own".into());
        }
        if !matches!(&pl.mix, Mix::Attn(_)) || !sealed.get(li).copied().unwrap_or(false) || !st.hyb.o1.contains_key(&key) {
            far.push(0);
            farp.push((0, 0.0, false));
        }
        match &pl.mix {
            Mix::Gdn(_) | Mix::Conv(_) | Mix::Kda(_) => {
                if tape && matches!(pl.mix, Mix::Conv(_) | Mix::Kda(_)) {
                    return Err("a verify window over a short convolution or a KDA layer".into());
                }
                let gs = st.hyb.gdn.get_mut(&key).ok_or("GDN state missing")?;
                layers.push([gs.s.ptr, gs.ring.ptr, gs.t_qkv.ptr, gs.t_cq.ptr, gs.t_gb.ptr, gs.s_save.ptr, gs.ring_save.ptr]);
                gs.next_pos = pos0 + n;
                gs.tape = if tape { Some((pos0, n)) } else { None };
            }
            Mix::Attn(_) if st.hyb.o1.contains_key(&key) && sealed.get(li).copied().unwrap_or(false) && (tape || n > 1) => {
                // a verify window over the far field: its rows after the near
                // ones, read by the rows after them; the state moves over the
                // accepted ones only (`spec_commit`)
                if n > NMAX {
                    return Err("a verify window over a far field of more than 16 rows".into());
                }
                let d = st.hyb.o1.get_mut(&key).unwrap();
                let base = d.ns + d.win_len;
                d.spec = Some((base, n));
                let keys = base + n;
                let rb = attn_rb(keys);
                let ncap = keys.next_multiple_of(4096);
                let nbcap = ncap.div_ceil(rb) + 1;
                ci.extend([base as i32, base as i32, rb as i32, ncap as i32, nbcap as i32, 1, base as i32, (d.far_len > 0) as i32]);
                layers.push([d.nk.ptr, d.nv.ptr, d.kt.ptr, d.qt.ptr, d.mu.ptr, d.mz.ptr, d.th.ptr]);
                far.push(1);
                farp.push((d.m, d.scale, d.rect_fm));
                keys_max = keys_max.max(keys);
                continue;
            }
            Mix::Attn(_) if st.hyb.o1.contains_key(&key) && sealed.get(li).copied().unwrap_or(false) => {
                // the far field (`nystrom.rs` advance): the ring row the new
                // key replaces goes into the far sums first, once the ring is full
                let d = st.hyb.o1.get_mut(&key).unwrap();
                let full = d.win_len == d.w;
                let row = d.ns + if full { d.win_head } else { d.win_len };
                if full {
                    d.far_len += 1;
                    d.win_head = (d.win_head + 1) % d.w;
                } else {
                    d.win_len += 1;
                }
                d.next_pos = Some(pos0 + 1);
                let keys = d.ns + d.win_len;
                let rb = attn_rb(keys);
                let ncap = keys.next_multiple_of(4096);
                let nbcap = ncap.div_ceil(rb) + 1;
                ci.extend([(keys - 1) as i32, row as i32, rb as i32, ncap as i32, nbcap as i32, 1, row as i32, (d.far_len > 0) as i32]);
                layers.push([d.nk.ptr, d.nv.ptr, d.kt.ptr, d.qt.ptr, d.mu.ptr, d.mz.ptr, d.th.ptr]);
                far.push(if full { 2 } else { 1 });
                farp.push((d.m, d.scale, d.rect_fm));
                keys_max = keys_max.max(keys);
                continue;
            }
            Mix::Attn(a) if dcall.is_some_and(|d| d.mode) => {
                // Hy4-flash's selection goes back with the K/V rows (`route_set_stored`)
                let back = a.mla.as_ref().and_then(|m| m.dsa.as_ref()).is_some_and(|d| d.hy.is_some());
                if tape && !back {
                    return Err("a verify window over a DSA layer past its selection".into());
                }
                layers.push([0; 7]);
                ci.extend([0i32; 8]);
            }
            Mix::Attn(a) => {
                // a DASH layer: its open blocks and block summaries beside the mirror
                let (dopen, dbar) = match &a.dash {
                    Some(dl) => {
                        let e = match st.hyb.dash.entry(key) {
                            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                            std::collections::hash_map::Entry::Vacant(v) => v.insert((Buf::new(3 * dl.block * 128 * 4)?, Buf::new(DASH_BLOCKS * 128 * 4)?)),
                        };
                        (e.0.ptr, e.1.ptr)
                    }
                    None => (0, 0),
                };
                // a block-routed layer: its index keys beside the mirror
                let (rik, rblocks) = match &a.route {
                    Some(rt) => {
                        let r = st.hyb.route.get_mut(&key).ok_or("index keys missing")?;
                        r.next_pos = pos0 + n;
                        // 0 blocks while no row of the call picks any (the dense range): the
                        // call then records neither the candidates' scores nor the choice,
                        // and its attention reads no bit set (two launches a layer less)
                        let picks = ((pos0 + n - 1) / rt.block + 1).saturating_sub(rt.local) > rt.prefix + rt.remote;
                        (r.ik.ptr, if picks { (r.cap / rt.block).min(ROUTE_WORDS * 32) as u64 } else { 0 })
                    }
                    None => (0, 0),
                };
                let m = st.kv.get_mut(&key).ok_or("K/V mirror missing")?;
                let n0 = m.stored - m.base;
                if rik != 0 && (m.base != 0 || n0 != pos0) {
                    return Err("a block route over a mirror that does not hold the whole history".into());
                }
                layers.push([m.kptr(), m.vptr(), dopen, dbar, rik, rblocks, 0]);
                m.stored += n;
                let keys = n0 + n;
                // (four times the keys where a block takes them through the tensor cores)
                let rb = if plan.fx.ints.as_ref().is_some_and(|t| t.attn.is_some()) { 256 * keys.div_ceil(32768).max(1) } else { attn_rb(keys) };
                let ncap = keys.next_multiple_of(4096);
                let nbcap = ncap.div_ceil(rb);
                let win = match &pl.mix {
                    Mix::Attn(a) => a.window.unwrap_or(0) as i32,
                    _ => 0,
                };
                ci.extend([n0 as i32, n0 as i32, rb as i32, ncap as i32, nbcap as i32, 0, 0, win]);
                keys_max = keys_max.max(keys);
            }
        }
    }
    // the attention scratch sized for this call's records: it grows (by 4096
    // keys at a time) as the rows do, and a graph whose pointers moved is
    // recorded again (its signature holds them). `CMF_HYB_KCAP=1` sizes it for
    // the context cap from the start.
    let kc = if std::env::var("CMF_HYB_KCAP").as_deref() == Ok("1") { kcap.max(keys_max) } else { keys_max }.next_multiple_of(4096).max(4096);
    let nbc = ci.chunks(8).map(|r| r[4].max(0) as usize).max().unwrap_or(0).max(1).min(ATTN_NBLK + 64);
    let scratch = [
        st.scr(c, "hy_S", NMAX * nh * kc * 4)?,
        st.scr(c, "hy_Mx", NMAX * nh * nbc * 4)?,
        st.scr(c, "hy_P", NMAX * nbc * nh * hd.max(plan.hdmax) * 4)?,
        st.scr(c, "hy_E", NMAX * nbc * nh * 4)?,
    ];
    let grid = ci.chunks(8).filter(|r| r[2] > 0).map(|r| (r[0] as usize + n).div_ceil(r[2] as usize)).max().unwrap_or(1).clamp(1, ATTN_NBLK);
    Ok(Book { layers, ci, scratch, grid, far, farp, dsa, parts: Vec::new() })
}

/// The small path's launches over the rows in `plan.h` (`n <= NMAX`), as
/// `book` laid them out: kernels and device copies only, nothing on the
/// host, so a stream capture can record it. `tape`: keep what a verify
/// needs to step back.
#[allow(clippy::too_many_arguments)]
unsafe fn launch(c: &Ctx, plan: &HPlan, bk: &Book, n: usize, tape: bool, cib: u64, tabp: u64, taps: &[(usize, u64)]) -> Res<()> {
    let fx = &plan.fx;
    let hidden = plan.hidden;
    let (eps, gemma_i, n_i) = (plan.eps, plan.gemma as i32, n as i32);
    let hid_i = hidden as i32;
    let zero = 0i32;
    HCALLS.fetch_add(1, Ordering::Relaxed);
    HCALLS_N[n.min(16)].fetch_add(1, Ordering::Relaxed);
    HROWS.with(|r| r.set(n));
    let pl_ = Planes { p0: plan.pp[0].ptr, p1: plan.pp[1].ptr, p2: plan.pp[2].ptr, stride: plan.pstride };
    let planes = &pl_;
    let (pp0, pp1, pp2, ps_i) = (pl_.p0, pl_.p1, pl_.p2, plan.pstride as i32);
    let [s_p, mx_p, p_p, e_p] = bk.scratch;
    let mut ai = 0usize;
    let mut t0 = std::time::Instant::now();
    hst(c, 11, &mut t0)?;
    // a whole-stack decode row carries its norms behind the matvecs
    let tails = n == 1 && SPAN.with(|s| s.get().is_none());
    // this sub-layer's norm ran behind the launch before it
    let mut normed = false;
    let pr = plan.prism.is_some();
    // the stream's norm into a set's rows: under its fields, or the planes
    let norm_into = |set: &MmaSet, plain: bool, w: u64, xn: u64| -> Res<bool> {
        match set.folds().filter(|_| plain && !pr) {
            Some(p) => {
                let (xs_i, nfe) = (p.width as i32, p.regions as i32);
                unsafe {
                    c.launch(fx.rmsnorm2f, (hidden.div_ceil(1024) as u32, n as u32), 256, 0, kargs!(plan.h.ptr, w, xn, hid_i, eps, gemma_i, p.p0.ptr, p.p1.ptr, xs_i, p.tab.ptr, nfe))?;
                }
                Ok(true)
            }
            None => {
                unsafe {
                    c.launch(fx.rmsnorm2, (hidden.div_ceil(1024) as u32, n as u32), 256, 0, kargs!(plan.h.ptr, w, xn, hid_i, eps, gemma_i, pp0, pp1, pp2, ps_i))?;
                }
                Ok(false)
            }
        }
    };
    let run_set = |set: &MmaSet, under: bool, p: &Planes, cols: usize| -> Res<()> {
        match set.folds().filter(|_| under) {
            Some(q) => unsafe { set.run_under(c, fx, &Planes { p0: q.p0.ptr, p1: q.p1.ptr, p2: q.p1.ptr, stride: q.width }, cols, n, 0) },
            None => unsafe { set.run(c, fx, p, cols, n) },
        }
    };
    for (li, pl) in plan.layers.iter().enumerate() {
        if !in_span(li) {
            if matches!(&pl.mix, Mix::Attn(_)) {
                ai += 1;
            }
            continue;
        }
        let lb = bk.layers[li];
        let (set, plain) = match &pl.mix {
            Mix::Attn(a) => (Some(&a.ms_in), a.vres.is_none() && a.mla.is_none()),
            _ => (None, false),
        };
        let can_fuse = !normed && set.is_none_or(|s| s.folds().filter(|_| plain && !pr).is_none());
        let did_fuse = unsafe { sub_in_norm(c, fx, plan, pl, false, n, pl.in_norm.ptr, plan.xn.ptr, can_fuse)? };
        let in_under = if std::mem::take(&mut normed) {
            true
        } else if did_fuse {
            false
        } else {
            match set {
                Some(set) => norm_into(set, plain, pl.in_norm.ptr, plan.xn.ptr)?,
                None => {
                    unsafe {
                        c.launch(fx.rmsnorm2, (hidden.div_ceil(1024) as u32, n as u32), 256, 0, kargs!(plan.h.ptr, pl.in_norm.ptr, plan.xn.ptr, hid_i, eps, gemma_i, pp0, pp1, pp2, ps_i))?;
                    }
                    false
                }
            }
        };
        unsafe {
            // a Prism file: the projections' input in their basis (the GDN
            // gates read the f32 rows in `xn`, untouched)
            prism_planes(c, plan, pp0, pp1, plan.pstride, hidden, n)?;
        }
        hst(c, 0, &mut t0)?;
        match &pl.mix {
            Mix::Kda(g) => {
                let [gs_s, gs_ring, _t_qkv, t_cq, _t_gb, _s_save, _ring_save] = lb;
                let kb = plan.kda.as_ref().ok_or("KDA rows missing")?;
                let (kd, vd) = (g.nh * g.dk, g.nh * g.dv);
                let (cd_i, kk_i, nh_i, dk_i, dv_i) = (g.cdim as i32, g.kk as i32, g.nh as i32, g.dk as i32, g.dv as i32);
                let qs_i = plan.cdmax as i32;
                let xn = plan.xn.ptr;
                let nul = 0u64;
                unsafe {
                    g.ms_in.run(c, fx, planes, hidden, n)?;
                    hst(c, 1, &mut t0)?;
                    // the low-rank decay, β and the output gate: f32 products over the normed rows
                    let rank_f = g.fa.rows;
                    c.gemm(true, false, rank_f, n, hidden, 1.0, g.fa.w.ptr, hidden, xn, hidden, 0.0, kb.fa.ptr, rank_f, Gemm::F32)?;
                    c.gemm(true, false, kd, n, rank_f, 1.0, g.fb.w.ptr, rank_f, kb.fa.ptr, rank_f, 0.0, kb.f.ptr, kd, Gemm::F32)?;
                    c.gemm(true, false, g.nh, n, hidden, 1.0, g.b.w.ptr, hidden, xn, hidden, 0.0, kb.braw.ptr, g.nh, Gemm::F32)?;
                    let gate = match &g.gb {
                        Some(gb) => {
                            let rank_g = g.ga.rows;
                            c.gemm(true, false, rank_g, n, hidden, 1.0, g.ga.w.ptr, hidden, xn, hidden, 0.0, kb.ga.ptr, rank_g, Gemm::F32)?;
                            c.gemm(true, false, vd, n, rank_g, 1.0, gb.w.ptr, rank_g, kb.ga.ptr, rank_g, 0.0, kb.gate.ptr, vd, Gemm::F32)?;
                            kb.gate.ptr
                        }
                        None => {
                            c.gemm(true, false, vd, n, hidden, 1.0, g.ga.w.ptr, hidden, xn, hidden, 0.0, kb.ga.ptr, vd, Gemm::F32)?;
                            kb.ga.ptr
                        }
                    };
                    // the conv, SiLU and the q / k norms: the GDN front without its gate blocks
                    let units = (g.cdim / g.dk) as u32;
                    c.launch(
                        fx.front,
                        (units, n as u32),
                        g.dk.max(64) as u32,
                        0,
                        kargs!(plan.qkv.ptr, qs_i, gs_ring, g.taps.ptr, t_cq, n_i, cd_i, kk_i, nh_i, dk_i, xn, hid_i, nul, nul, g.a_log.ptr, g.dt_bias.ptr, nul, nh_i),
                    )?;
                    let (lb_on, lbv) = match g.lower {
                        Some(v) => (1i32, v),
                        None => (0i32, 0f32),
                    };
                    let (kd_i, al_i) = (kd as i32, g.a_len as i32);
                    c.launch(
                        fx.kda_gates,
                        ((n * kd).div_ceil(256) as u32, 1),
                        256,
                        0,
                        kargs!(kb.f.ptr, kd_i, kb.braw.ptr, nh_i, g.a_log.ptr, al_i, g.dt_bias.ptr, kb.gd.ptr, kb.beta.ptr, n_i, nh_i, dk_i, lb_on, lbv),
                    )?;
                    // the delta rule, with blocks after it that move the conv ring
                    let ring_p = if g.kk > 1 { gs_ring } else { 0 };
                    let ring_blocks = if g.kk > 1 { (g.cdim as u32).div_ceil(128) } else { 0 };
                    c.launch(
                        fx.kda_scan4,
                        ((g.nh * g.dv / 32) as u32 + ring_blocks, 1),
                        128,
                        0,
                        kargs!(t_cq, kb.gd.ptr, kb.beta.ptr, gs_s, plan.o.ptr, n_i, cd_i, nh_i, dv_i, ring_p, plan.qkv.ptr, qs_i, kk_i),
                    )?;
                    hst(c, 2, &mut t0)?;
                    // the sigmoid-gated norm of each head into the planes, the output product
                    let (zs_i, sig1, zero_h) = (vd as i32, 1i32, 0i32);
                    c.launch(
                        fx.out32,
                        ((n * g.nh) as u32, 1),
                        g.dv as u32,
                        0,
                        kargs!(plan.o.ptr, gate, zs_i, g.o_norm.ptr, nul, nh_i, dv_i, eps, sig1, zero_h, pp0, pp1, pp2, ps_i),
                    )?;
                    hst(c, 3, &mut t0)?;
                    g.ms_out.run(c, fx, planes, vd, n)?;
                    sub_out(c, fx, plan, pl, false, n)?;
                }
            }
            Mix::Conv(cv) => {
                let ring = lb[1];
                let (cd_i, k_i, n_i2) = (plan.cdmax as i32, cv.kernel as i32, n as i32);
                unsafe {
                    cv.ms_in.run(c, fx, planes, hidden, n)?;
                    hst(c, 1, &mut t0)?;
                    c.launch(fx.sconv, (hidden.div_ceil(256) as u32, 1), 256, 0, kargs!(plan.qkv.ptr, cd_i, cv.taps.ptr, ring, hid_i, k_i, n_i2, pp0, pp1, pp2, ps_i))?;
                    hst(c, 2, &mut t0)?;
                    cv.ms_out.run(c, fx, planes, hidden, n)?;
                    sub_out(c, fx, plan, pl, false, n)?;
                    hst(c, 3, &mut t0)?;
                }
            }
            Mix::Gdn(g) => {
                let [gs_s, gs_ring, t_qkv, t_cq, t_gb, s_save, ring_save] = lb;
                if plan.nvmax != g.nv {
                    return Err("GDN layers of different widths in one stack".into());
                }
                let (cd_i, kk_i, nv_i, nk_i, dk_i, dv_i) =
                    (g.cdim as i32, g.kk as i32, g.nv as i32, g.nk as i32, g.dk as i32, g.dv as i32);
                let qs_i = plan.cdmax as i32;
                let s_bytes = g.nv * g.dk * g.dv * 4;
                let r_bytes = (g.kk - 1) * g.cdim * 4;
                unsafe {
                    g.ms_in.run(c, fx, planes, hidden, n)?;
                    hst(c, 1, &mut t0)?;
                    // dk = 128 (every Qwen3.5-family file): the column scan,
                    // which keeps the tape's state copy itself
                    let col_scan = g.dk == 128 && g.dv % 32 == 0;
                    if tape {
                        if !col_scan {
                            cu::memcpy_dtod_async(s_save, gs_s, s_bytes, c.stream).map_err(derr)?;
                        }
                        if r_bytes > 0 {
                            cu::memcpy_dtod_async(ring_save, gs_ring, r_bytes, c.stream).map_err(derr)?;
                        }
                        // the raw rows (the ring replays from them), at the
                        // projection's own row stride
                        cu::memcpy_dtod_async(t_qkv, plan.qkv.ptr, n * plan.cdmax * 4, c.stream).map_err(derr)?;
                    }
                    let units = (g.cdim / g.dk) as u32;
                    c.launch(
                        fx.front,
                        (units + 2 * g.nv as u32, n as u32),
                        g.dk.max(64) as u32,
                        0,
                        kargs!(plan.qkv.ptr, qs_i, gs_ring, g.taps.ptr, t_cq, n_i, cd_i, kk_i, nk_i, dk_i, plan.xn.ptr, hid_i, g.a.w.ptr, g.b.w.ptr, g.a_log.ptr, g.dt_bias.ptr, t_gb, nv_i),
                    )?;
                    let cols = g.nv * g.dv;
                    // the scan, with blocks after it that move the conv ring
                    let ring_p = if g.kk > 1 { gs_ring } else { 0 };
                    if col_scan {
                        let ring_blocks = if g.kk > 1 { (g.cdim as u32).div_ceil(128) } else { 0 };
                        let save = if tape { s_save } else { 0 };
                        c.launch(
                            fx.scan4,
                            ((g.nv * g.dv / 32) as u32 + ring_blocks, 1),
                            128,
                            0,
                            kargs!(t_cq, t_gb, gs_s, plan.o.ptr, n_i, cd_i, nv_i, nk_i, dv_i, ring_p, plan.qkv.ptr, qs_i, kk_i, save),
                        )?;
                    } else {
                        let ring_blocks = if g.kk > 1 { (g.cdim as u32).div_ceil(256) } else { 0 };
                        c.launch(
                            fx.scan,
                            ((cols as u32).div_ceil(8) + ring_blocks, 1),
                            256,
                            0,
                            kargs!(t_cq, t_gb, gs_s, plan.o.ptr, n_i, cd_i, nv_i, nk_i, dk_i, dv_i, ring_p, plan.qkv.ptr, qs_i, kk_i),
                        )?;
                    }
                    let zs_i = plan.vdmax as i32;
                    let sig0 = 0i32;
                    c.launch(
                        fx.out32,
                        ((n * g.nv) as u32, 1),
                        g.dv as u32,
                        0,
                        kargs!(plan.o.ptr, plan.z.ptr, zs_i, g.norm.ptr, plan.of.ptr, nv_i, dv_i, eps, sig0, zero, pp0, pp1, pp2, ps_i),
                    )?;
                    hst(c, 2, &mut t0)?;
                    prism_planes(c, plan, pp0, pp1, plan.pstride, cols, n)?;
                    g.ms_out.run(c, fx, planes, cols, n)?;
                    sub_out(c, fx, plan, pl, false, n)?;
                    hst(c, 3, &mut t0)?;
                }
            }
            Mix::Attn(a) => {
                // the layer's head geometry and its kernels (Hy4-flash: its
                // own query heads too)
                let (nkv, hd, fx) = (a.nkv, a.hd, &*a.fx);
                let nh = a.nh;
                let hpk_l = nh / nkv;
                let (kp, vp) = (lb[0], lb[1]);
                let far = bk.far[li];
                let (fm, fscale, frect) = bk.farp[li];
                let cip = cib + (ai * 8 * 4) as u64;
                let w = &bk.ci[ai * 8..ai * 8 + 8];
                ai += 1;
                let (n0_i, slot0, rb_i, ncap_i, nbcap_i, r0) = (w[0], w[1], w[2], w[3], w[4], 0i32);
                let (nh_i, nkv_i, half_i, gated_i) = (nh as i32, nkv as i32, a.half as i32, a.gated as i32);
                let (qs_i, kvs_i) = (plan.qrow as i32, (nkv * hd) as i32);
                let (qn, kn) = (a.qn.as_ref().map_or(0, |b| b.ptr), a.kn.as_ref().map_or(0, |b| b.ptr));
                let (qk_g, (bqp, bkp, bvp)) = qk_flags(a, gemma_i);
                let tabl = tabp + (plan.tab_off(a.local, n) * 4) as u64;
                // Qwen3.5's gate split out of q by `hy_qk`, or Hy4-flash's projected by `ms_in`
                let gate_p = if a.gated || a.ogate { plan.gate.ptr } else { 0 };
                let nul16 = 0u64;
                run_set(&a.ms_in, in_under, planes, hidden)?;
                unsafe {
                    if let (Some((blend, ms_v)), Some((e0, vp))) = (&a.vres, &plan.vres) {
                        let tot = (n * hidden) as u64;
                        c.launch(fx.vres, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(plan.xn.ptr, e0.ptr, *blend, n_i, hid_i, vp[0].ptr, vp[1].ptr, vp[2].ptr, ps_i))?;
                        let vpl = Planes { p0: vp[0].ptr, p1: vp[1].ptr, p2: vp[2].ptr, stride: plan.pstride };
                        ms_v.run(c, fx, &vpl, hidden, n)?;
                    }
                    if let (true, Some((vt, _))) = (a.vd < hd, &plan.narrow) {
                        // a narrow V widened to the head with zeros
                        let tot = (n * nkv * hd) as u64;
                        let (nkv_i2, vd_i, hd_i2) = (nkv as i32, a.vd as i32, hd as i32);
                        c.launch(fx.vpad, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(vt.ptr, plan.v.ptr, n_i, nkv_i2, vd_i, hd_i2))?;
                    }
                    hst(c, 4, &mut t0)?;
                    if let (Some(ml), Some(mb)) = (&a.mla, &plan.mla) {
                        // MLA: the latent's norm into its planes, kv_b over it, the
                        // heads' keys [k_rope | k_nope] and values [v | 0]
                        let (lora_i, st_i) = (ml.lora as i32, (ml.lora + ml.rope) as i32);
                        c.launch(fx.mla_lat, (n as u32, 1), row_threads(n), 0, kargs!(mb.kva.ptr, st_i, ml.kv_a_norm.ptr, lora_i, eps, mb.lp[0].ptr, mb.lp[1].ptr, lora_i))?;
                        let lpl = Planes { p0: mb.lp[0].ptr, p1: mb.lp[1].ptr, p2: mb.lp[1].ptr, stride: ml.lora };
                        ml.ms_kvb.run(c, fx, &lpl, ml.lora, n)?;
                        if let (Some(qa), Some((qab, qp))) = (&ml.qa, &mb.qa) {
                            // the low-rank query: q_a's rows normed into planes, q_b over them
                            let r_i = qa.rank as i32;
                            c.launch(fx.mla_lat, (n as u32, 1), row_threads(n), 0, kargs!(qab.ptr, r_i, qa.norm.ptr, r_i, eps, qp[0].ptr, qp[1].ptr, r_i))?;
                            let qpl = Planes { p0: qp[0].ptr, p1: qp[1].ptr, p2: qp[1].ptr, stride: qa.rank };
                            qa.ms_qb.run(c, fx, &qpl, qa.rank, n)?;
                        }
                        let (rope_i, nope_i, vd_i) = (ml.rope as i32, ml.nope as i32, ml.vd as i32);
                        c.launch(
                            fx.mla_kv,
                            ((n * nh * hd).div_ceil(256) as u32, 1),
                            256,
                            0,
                            kargs!(mb.kva.ptr, st_i, mb.kvb.ptr, plan.k.ptr, plan.v.ptr, n_i, nh_i, rope_i, nope_i, vd_i, lora_i),
                        )?;
                        // DSA: the indexer's rows, the caches at the rows'
                        // positions and the pools the call completes
                        if let (Some(ds), Some(db), Some(dc)) = (&ml.dsa, &plan.dsa, bk.dsa[li]) {
                            match (&ds.ms_x, &ds.hy) {
                                (Some(m), _) => m.run(c, fx, planes, hidden, n)?,
                                (None, Some(hx)) => hx.over_input(c, false, hidden, ds.id, ds.ih, plan.xn.ptr, db.xk.ptr, db.xstride, n)?,
                                _ => return Err("an indexer without its input rows".into()),
                            }
                            if let (Some(qa), Some((_, qp))) = (&ml.qa, &mb.qa) {
                                let qpl = Planes { p0: qp[0].ptr, p1: qp[1].ptr, p2: qp[1].ptr, stride: qa.rank };
                                ds.ms_iq.run(c, fx, &qpl, qa.rank, n)?;
                            }
                            let (xs_i, id_i, pos_i) = (db.xstride as i32, ds.id as i32, dc.pos0 as i32);
                            if let Some(hx) = &ds.hy {
                                let cip_g = if hy4_graph_on()
                                    && !dc.mode
                                    && bk.ci.get((ai - 1) * 8).is_some_and(|&p| p as usize == dc.pos0)
                                    && crate::hy4::picture_turns(&plan.invf, dc.pos0..dc.pos0 + n).is_none()
                                {
                                    Some(cib + ((ai - 1) * 8 * 4) as u64)
                                } else {
                                    None
                                };
                                hy4_rows::keys(c, fx, (ml, ds, hx), &dc, mb.kva.ptr, db.xk.ptr, db.xstride, tabl, eps, n, cip_g)?;
                            } else {
                            c.launch(
                                fx.dsa_put,
                                (n as u32, 1),
                                256,
                                0,
                                kargs!(mb.kva.ptr, st_i, ml.kv_a_norm.ptr, lora_i, eps, db.xk.ptr, xs_i, ds.k_norm.ptr, ds.k_bias.ptr, id_i, dc.lat, dc.ikc, dc.gtc, pos_i),
                            )?;
                            let (p0, p1) = (dc.pos0 / ds.kp, (dc.pos0 + n) / ds.kp);
                            if p1 > p0 {
                                let (p0_i, np_i, kp_i) = (p0 as i32, (p1 - p0) as i32, ds.kp as i32);
                                c.launch(
                                    fx.dsa_pool,
                                    (((p1 - p0) * ds.id).div_ceil(256) as u32, 1),
                                    256,
                                    0,
                                    kargs!(dc.ikc, dc.gtc, ds.ape.ptr, dc.pooled, p0_i, np_i, kp_i, id_i),
                                )?;
                            }
                            }
                        }
                    }
                    if let (Some(ml), Some(mb), false) = (&a.mla, &plan.mla, bk.parts.is_empty()) {
                        // each conversation's rows over its own keys
                        hy4_rows::parts(c, fx, plan, a, (ml, mb), &bk.parts, (li, ai - 1), tabl, qk_g)?;
                        hst(c, 5, &mut t0)?;
                        let opl = Planes { p0: mb.op[0].ptr, p1: mb.op[1].ptr, p2: mb.op[1].ptr, stride: nh * ml.vd };
                        a.ms_out.run(c, fx, &opl, nh * ml.vd, n)?;
                        sub_out(c, fx, plan, pl, false, n)?;
                        hst(c, 6, &mut t0)?;
                    } else if let (Some(dc), Some(ml), Some(mb), Some(db)) = (bk.dsa[li].filter(|d| d.mode), &a.mla, &plan.mla, &plan.dsa) {
                        // DSA past its `topk`: a row at a time, the pools scored,
                        // the positions selected, the absorbed attention over
                        // their latents into the output planes
                        let ds = ml.dsa.as_ref().ok_or("a DSA call without its indexer")?;
                        let (id, ih, kp) = (ds.id, ds.ih, ds.kp);
                        let (xs_i, id_i, ih_i, kp_i, keep_i) = (db.xstride as i32, id as i32, ih as i32, kp as i32, (ds.topk / kp) as i32);
                        let (lora_i, nope_i, vd_i, nh_i2) = (ml.lora as i32, ml.nope as i32, ml.vd as i32, nh as i32);
                        let (qoff_i, hd_i2, od_i) = (ml.rope as i32, a.hd as i32, (nh * ml.vd) as i32);
                        let shm = (ds.topk + kp) * 4;
                        if let Some(hx) = &ds.hy {
                            // Hy4-flash: a row's own group always, the best `keep`
                            // complete groups before it, its rotated queries
                            let half = hx.rope / 2;
                            let (half_i, keep_i, rope_i) = (half as i32, hx.keep as i32, hx.rope as i32);
                            let (iqs_i, ids_i, ioff_i) = ((ih * id) as i32, id as i32, (id - hx.rope) as i32);
                            let (qs_i2, zero_i) = (plan.qrow as i32, 0i32);
                            let many = db.held.as_ref();
                            if let Some(hd) = many {
                                let (sel, nsel) = match dc.sel {
                                    0 => (db.sel.ptr, db.nsel.ptr),
                                    at => (at, dc.nsel),
                                };
                                let rows = hy4_rows::Rows {
                                    n,
                                    pos0: dc.pos0,
                                    q: plan.q.ptr,
                                    qs: plan.qrow,
                                    hd: a.hd,
                                    iq: db.iq.ptr,
                                    xk: db.xk.ptr,
                                    xs: db.xstride,
                                    tab: tabl,
                                    gate: plan.gate.ptr,
                                    lat: dc.lat,
                                    pooled: dc.pooled,
                                    sel,
                                    nsel,
                                };
                                let out = hy4_rows::Out::Planes(mb.op[0].ptr, mb.op[1].ptr, nh * ml.vd);
                                hy4_rows::attend(c, fx, &hd.fx, &hd.room, nh, ml, ds, hx, &rows, &out)?;
                            }
                            for r in 0..if many.is_some() { 0 } else { n } {
                                let npos = dc.pos0 + r + 1;
                                let np = (npos - 1) / kp;
                                let (np_i, npos_i, r_i) = (np as i32, npos as i32, r as i32);
                                let tab_r = tabl + (r * half * 2 * 4) as u64;
                                let iq_r = db.iq.ptr + (r * ih * id * 4) as u64;
                                let xk_r = db.xk.ptr + (r * db.xstride * 4) as u64;
                                let q_r = plan.q.ptr + (r * plan.qrow * 4) as u64;
                                let (sel_r, nsel_r) = match dc.sel {
                                    0 => (db.sel.ptr, db.nsel.ptr),
                                    at => (at + (r * (ds.topk + kp) * 4) as u64, dc.nsel + (r * 4) as u64),
                                };
                                c.launch(fx.rope_rows, (1, ih as u32), half.max(32) as u32, 0, kargs!(iq_r, iqs_i, ids_i, ioff_i, half_i, tab_r))?;
                                c.launch(fx.rope_rows, (1, nh as u32), half.max(32) as u32, 0, kargs!(q_r, qs_i2, hd_i2, zero_i, half_i, tab_r))?;
                                if np > 0 {
                                    c.launch(fx.dsa_score, (np.div_ceil(8) as u32, 1), 256, 0, kargs!(iq_r, xk_r, xs_i, id_i, ih_i, dc.pooled, np_i, dc.sc))?;
                                }
                                c.launch(fx.dsa_select, (1, 1), 1024, 0, kargs!(dc.sc, np_i, keep_i, kp_i, npos_i, sel_r, nsel_r))?;
                                c.launch(
                                    fx.dsa_qlat,
                                    (ml.lora.div_ceil(256) as u32, nh as u32),
                                    256,
                                    0,
                                    kargs!(q_r, qoff_i, hd_i2, ds.wkv.ptr, nope_i, vd_i, lora_i, db.qlat.ptr),
                                )?;
                                c.launch(
                                    fx.hy4_attn,
                                    (nh as u32, 1),
                                    256,
                                    shm,
                                    kargs!(db.qlat.ptr, q_r, hd_i2, rope_i, dc.lat, lora_i, sel_r, nsel_r, ml.scale, hx.sink.ptr, db.olat.ptr),
                                )?;
                                c.launch(
                                    fx.hy4_out,
                                    ((nh * ml.vd).div_ceil(8) as u32, 1),
                                    256,
                                    0,
                                    kargs!(db.olat.ptr, ds.wkv.ptr, nh_i2, nope_i, vd_i, lora_i, plan.gate.ptr, mb.op[0].ptr, mb.op[1].ptr, od_i, r_i),
                                )?;
                            }
                        } else {
                        for r in 0..n {
                            let npos = dc.pos0 + r + 1;
                            let np = npos / kp;
                            let (np_i, npos_i, r_i) = (np as i32, npos as i32, r as i32);
                            let iq_r = db.iq.ptr + (r * ih * id * 4) as u64;
                            let xk_r = db.xk.ptr + (r * db.xstride * 4) as u64;
                            if np > 0 {
                                c.launch(fx.dsa_score, (np.div_ceil(8) as u32, 1), 256, 0, kargs!(iq_r, xk_r, xs_i, id_i, ih_i, dc.pooled, np_i, dc.sc))?;
                            }
                            c.launch(fx.dsa_select, (1, 1), 1024, 0, kargs!(dc.sc, np_i, keep_i, kp_i, npos_i, db.sel.ptr, db.nsel.ptr))?;
                            let q_r = plan.q.ptr + (r * plan.qrow * 4) as u64;
                            c.launch(
                                fx.dsa_qlat,
                                (ml.lora.div_ceil(256) as u32, nh as u32),
                                256,
                                0,
                                kargs!(q_r, qoff_i, hd_i2, ds.wkv.ptr, nope_i, vd_i, lora_i, db.qlat.ptr),
                            )?;
                            c.launch(fx.dsa_attn, (nh as u32, 1), 256, shm, kargs!(db.qlat.ptr, dc.lat, db.sel.ptr, db.nsel.ptr, lora_i, ml.scale, db.olat.ptr))?;
                            c.launch(
                                fx.dsa_out,
                                ((nh * ml.vd).div_ceil(8) as u32, 1),
                                256,
                                0,
                                kargs!(db.olat.ptr, ds.wkv.ptr, nh_i2, nope_i, vd_i, lora_i, mb.op[0].ptr, mb.op[1].ptr, od_i, r_i),
                            )?;
                        }
                        }
                        hst(c, 5, &mut t0)?;
                        let opl = Planes { p0: mb.op[0].ptr, p1: mb.op[1].ptr, p2: mb.op[1].ptr, stride: nh * ml.vd };
                        a.ms_out.run(c, fx, &opl, nh * ml.vd, n)?;
                        sub_out(c, fx, plan, pl, false, n)?;
                        hst(c, 6, &mut t0)?;
                    } else if let (Some(dl), Some(db)) = (&a.dash, &plan.dash) {
                        // DASH: the rows rotated by their own angles and appended,
                        // the router a row, the closing blocks' summaries, the
                        // attend over the read set and the local window
                        let (dopen, dbar) = (lb[2], lb[3]);
                        c.launch(
                            fx.qk,
                            ((nh + nkv) as u32, n as u32),
                            hd as u32,
                            0,
                            kargs!(
                                plan.q.ptr, qs_i, plan.k.ptr, plan.v.ptr, kvs_i, qn, kn, plan.qg.ptr, plan.gate.ptr, kp, vp,
                                db.tab.ptr, nh_i, nkv_i, half_i, eps, qk_g, gated_i, slot0, n_i, cip, nul16, bqp, bkp, bvp
                            ),
                        )?;
                        let (blk_i, k_i, win_i) = (dl.block as i32, dl.k as i32, (dl.block * dl.local_blocks) as i32);
                        c.launch(
                            fx.dash_route,
                            (n as u32, 1),
                            256,
                            0,
                            kargs!(
                                plan.xn.ptr, hid_i, dl.w.ptr, dl.qn.ptr, dl.kn.ptr, db.tab.ptr, dopen, dbar, db.coff.ptr, db.cands.ptr,
                                db.sc.ptr, db.sel.ptr, db.bias.ptr, db.rec.ptr, n_i, blk_i, k_i, eps, dl.idx_scale, dl.floor, dl.sigma
                            ),
                        )?;
                        c.launch(fx.dash_close, (1, 1), 128, 0, kargs!(dopen, dl.hc.ptr, dbar, db.rec.ptr, n_i, blk_i))?;
                        c.launch(
                            fx.dash_attend,
                            (nh as u32, n as u32),
                            256,
                            0,
                            kargs!(
                                plan.qg.ptr, kp, vp, db.sel.ptr, db.bias.ptr, gate_p, pp0, pp1, ps_i, nul16, db.rec.ptr, cip, slot0,
                                nh_i, nkv_i, n_i, blk_i, win_i, plan.scale
                            ),
                        )?;
                        hst(c, 5, &mut t0)?;
                        prism_planes(c, plan, pp0, pp1, plan.pstride, nh * hd, n)?;
                        a.ms_out.run(c, fx, planes, nh * hd, n)?;
                        sub_out(c, fx, plan, pl, false, n)?;
                        hst(c, 6, &mut t0)?;
                    } else {
                    if far == 2 {
                        let _ = hpk_l;
                        // the ring row this key replaces into the far sums,
                        // before the key takes its place
                        let (fm_i, nkv_i2) = (fm as i32, nkv as i32);
                        c.launch(
                            fx.far_insert,
                            ((nkv * hpk_l * fm).div_ceil(8) as u32, 1),
                            256,
                            0,
                            kargs!(kp, vp, lb[3], lb[5], lb[6], cip, fm_i, nkv_i2, fscale),
                        )?;
                    }
                    c.launch(
                        fx.qk,
                        ((nh + nkv) as u32, n as u32),
                        hd as u32,
                        0,
                        kargs!(
                            plan.q.ptr, qs_i, plan.k.ptr, plan.v.ptr, kvs_i, qn, kn, plan.qg.ptr, plan.gate.ptr, kp, vp,
                            tabl, nh_i, nkv_i, half_i, eps, qk_g, gated_i, slot0, n_i, cip, nul16, bqp, bkp, bvp
                        ),
                    )?;
                    // Maxwell's block route: the rows' index query and key, then
                    // the blocks each KV group of a row attends to
                    let (bmp, bsh_i, mw_i) = match (&a.route, &plan.route) {
                        (Some(rt), Some(rb)) => {
                            let (blk_i, pre_i, loc_i, rem_i, mw_i) = (rt.block as i32, rt.prefix as i32, rt.local as i32, rt.remote as i32, ROUTE_WORDS as i32);
                            c.launch(fx.route_proj, (((nkv + 1) * hd).div_ceil(8) as u32, n as u32), 256, 0, kargs!(plan.xn.ptr, hid_i, rt.wq.ptr, rt.wk.ptr, rb.raw.ptr, nkv_i, n0_i, blk_i, pre_i, loc_i, rem_i, cip))?;
                            c.launch(fx.route_put, ((nkv + 1) as u32, n as u32), hd as u32, 0, kargs!(rb.raw.ptr, rt.qn.ptr, rt.kn.ptr, tabl, lb[4], rb.iq.ptr, n0_i, nkv_i, half_i, eps, cip, blk_i, pre_i, loc_i, rem_i))?;
                            // the candidates a mirror of this size may hold: a fixed grid (a recorded
                            // graph's), the blocks past a row's candidates leave at once
                            let nblk = lb[5] as usize;
                            let (nblk_i, cb0_i) = (nblk as i32, rt.prefix as i32);
                            if nblk == 0 {
                                // every row attends to its whole past (`book`): no bit set
                                (0u64, 0i32, 0i32)
                            } else {
                                if nblk > rt.prefix {
                                    c.launch(fx.route_score, ((nblk - rt.prefix) as u32, n as u32), 128, 0, kargs!(rb.iq.ptr, lb[4], rb.sc.ptr, n0_i, nkv_i, blk_i, pre_i, loc_i, rem_i, nblk_i, cb0_i, cip))?;
                                }
                                c.launch(fx.route_sel, (nkv as u32, n as u32), 32, 0, kargs!(rb.sc.ptr, rb.bm.ptr, n0_i, nkv_i, blk_i, pre_i, loc_i, rem_i, mw_i, nblk_i, cip))?;
                                (rb.bm.ptr, rt.bshift(), mw_i)
                            }
                        }
                        _ => (0u64, 0i32, 0i32),
                    };
                    // (blocks past a row's keys leave at once)
                    let nblk = bk.grid as u32;
                    // MLA's own softmax scale (1/√(rope + nope), YaRN-corrected)
                    let scale_l = a.mla.as_ref().map_or(plan.scale, |m| m.scale);
                    let sinkp = a.sink.as_ref().map_or(0u64, |b| b.ptr);
                    // the window's rows over the mirror together
                    let mm = fx.ints.as_ref().and_then(|t| t.attn).filter(|_| far == 0 && sinkp == 0 && bmp == 0 && cip != 0);
                    let mm_grid = ((n * hpk_l).div_ceil(32) as u32, nblk, nkv as u32);
                    if let Some([f, _]) = mm {
                        c.launch_3d(f, mm_grid, 256, 0, kargs!(plan.qg.ptr, kp, s_p, mx_p, nkv_i, scale_l, n_i, cip))?;
                    } else {
                        c.launch_3d(
                            fx.scores,
                            (nblk, nkv as u32, n as u32),
                            256,
                            0,
                            kargs!(plan.qg.ptr, kp, s_p, mx_p, n0_i, r0, nkv_i, scale_l, rb_i, ncap_i, nbcap_i, n_i, cip, bmp, bsh_i, mw_i),
                        )?;
                    }
                    if far != 0 {
                        // the far part: one more block of P and E, and its maximum
                        // (each row of a verify window its own)
                        let (fm_i, frect_i) = (fm as i32, frect as i32);
                        if n == 1 {
                            c.launch(
                                fx.far_prep,
                                (nh as u32, 1),
                                256,
                                0,
                                kargs!(plan.qg.ptr, lb[2], lb[4], lb[5], lb[6], mx_p, p_p, e_p, cip, fm_i, nh_i, fscale, frect_i),
                            )?;
                        } else {
                            c.launch(
                                fx.far_prep_b,
                                (nh as u32, n as u32),
                                256,
                                0,
                                kargs!(plan.qg.ptr, lb[2], lb[4], lb[5], lb[6], mx_p, p_p, e_p, cip, fm_i, nh_i, fscale, frect_i, n_i),
                            )?;
                        }
                    }
                    // the output projection's column field taken in here
                    let o_field = if pl.plain_out(pr) { a.ms_out.one_field() } else { None };
                    let ocf = o_field.unwrap_or(0);
                    if mm.is_none() && nh * hd <= fold_max() && far == 0 && hpk_l * hd <= 1024 {
                        // the sums behind the last block of each row and KV group
                        let cnt = plan.fold_cnt.ptr + 4;
                        c.launch_3d(
                            fx.values_fin,
                            (nblk, nkv as u32, n as u32),
                            256,
                            0,
                            kargs!(s_p, mx_p, vp, p_p, e_p, n0_i, r0, nkv_i, rb_i, ncap_i, nbcap_i, n_i, cip, sinkp, bmp, bsh_i, mw_i, cnt, gate_p, pp0, pp1, pp2, ps_i, ocf),
                        )?;
                    } else {
                        if let Some([_, f]) = mm {
                            c.launch_3d(f, mm_grid, 256, 0, kargs!(s_p, mx_p, vp, p_p, e_p, nkv_i, n_i, cip))?;
                        } else {
                            c.launch_3d(
                                fx.values,
                                (nblk, nkv as u32, n as u32),
                                256,
                                0,
                                kargs!(s_p, mx_p, vp, p_p, e_p, n0_i, r0, nkv_i, rb_i, ncap_i, nbcap_i, n_i, cip, sinkp, bmp, bsh_i, mw_i),
                            )?;
                        }
                        c.launch(
                            fx.finish,
                            (nh as u32, n as u32),
                            256,
                            0,
                            kargs!(p_p, e_p, gate_p, pp0, pp1, pp2, ps_i, n0_i, rb_i, nh_i, nbcap_i, cip, ocf),
                        )?;
                    }
                    hst(c, 5, &mut t0)?;
                    if let Some((_, tabs, blk, _)) = &a.hg {
                        let (nullp, no_act, zero_g) = (0u64, -1i32, 0i32);
                        for (r, jt) in tabs.iter().enumerate().take(n) {
                            let x = plan.xn.ptr + (r * hidden * 4) as u64;
                            c.launch(c.f.mv_multi, (*blk, 1), 256, super::mv_shared_bytes(hidden), kargs!(jt.ptr, 1i32, x, nullp, no_act, nullp, eps, zero_g, hid_i))?;
                        }
                        let (hd_i2, nh_i2, n_i3) = (hd as i32, nh as i32, n as i32);
                        c.launch(fx.head_gate, ((nh * hd).div_ceil(256) as u32, n as u32), 256, 0, kargs!(pp0, pp1, ps_i, plan.hgv.ptr, nh_i2, hd_i2, n_i3))?;
                    }
                    prism_planes(c, plan, pp0, pp1, plan.pstride, nh * hd, n)?;
                    if let (Some(ml), Some(mb)) = (&a.mla, &plan.mla) {
                        // MLA: the heads cut back to v wide for the output product
                        let tot = n * nh * ml.vd;
                        let (od_i, hd_i2, vd_i) = ((nh * ml.vd) as i32, hd as i32, ml.vd as i32);
                        c.launch(fx.mla_cut, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(pp0, pp1, ps_i, mb.op[0].ptr, mb.op[1].ptr, od_i, n_i, nh_i, hd_i2, vd_i))?;
                        let opl = Planes { p0: mb.op[0].ptr, p1: mb.op[1].ptr, p2: mb.op[1].ptr, stride: nh * ml.vd };
                        a.ms_out.run(c, fx, &opl, nh * ml.vd, n)?;
                    } else if let (true, Some((_, op))) = (a.vd < hd, &plan.narrow) {
                        // a narrow V: the heads cut back to it for the output product
                        let tot = n * nh * a.vd;
                        let (od_i, hd_i2, vd_i) = ((nh * a.vd) as i32, hd as i32, a.vd as i32);
                        c.launch(fx.mla_cut, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(pp0, pp1, ps_i, op[0].ptr, op[1].ptr, od_i, n_i, nh_i, hd_i2, vd_i))?;
                        let opl = Planes { p0: op[0].ptr, p1: op[1].ptr, p2: op[1].ptr, stride: nh * a.vd };
                        a.ms_out.run(c, fx, &opl, nh * a.vd, n)?;
                    } else {
                        let tail = if tails { pl.tails[0] } else { 0 };
                        if o_field.is_some() || tail != 0 {
                            // (no field of its own: the planes are what it reads)
                            a.ms_out.run_under(c, fx, planes, nh * hd, n, tail)?;
                            normed = tail != 0;
                        } else {
                            a.ms_out.run(c, fx, planes, nh * hd, n)?;
                        }
                    }
                    sub_out(c, fx, plan, pl, false, n)?;
                    hst(c, 6, &mut t0)?;
                    }
                }
            }
        }
        unsafe {
            let nullp = 0u64;
            // a routed FFN also wants the normed rows in f32 (the router's input)
            let xn32 = if pl.moe.is_some() { plan.xn.ptr } else { nullp };
            let can_fuse = !normed && pl.ms_gu.folds().filter(|_| pl.moe.is_none() && !pr).is_none();
            let did_fuse = sub_in_norm(c, fx, plan, pl, true, n, pl.post_norm.ptr, xn32, can_fuse)?;
            let gu_under = if std::mem::take(&mut normed) {
                true
            } else if did_fuse {
                false
            } else {
                norm_into(&pl.ms_gu, pl.moe.is_none(), pl.post_norm.ptr, xn32)?
            };
            prism_planes(c, plan, pp0, pp1, plan.pstride, hidden, n)?;
            hst(c, 0, &mut t0)?;
            let mut peer_pending = false;
            if let (Some(m), Some(mb)) = (&pl.moe, &plan.moe) {
                peer_pending = moe_routed_launch(c, fx, plan, m, mb, n)?;
                if hy4_cap_armed() {
                    let k = plan.layers[..li].iter().filter(|l| l.moe.is_some()).count();
                    hy4_cap_put(c, k, m, mb, n)?;
                }
            }
            // gate/up with silu(gate) * up made in its epilogue, into the
            // middle's planes; down reads them (a routed FFN: its shared expert,
            // when it has one — overlaps Peers 1..3 routed MoE on Card 0!)
            let dense_pair = pl.moe.as_ref().is_none_or(|m| m.shared);
            if dense_pair {
                match pl.turn.zip(plan.turns.as_deref()) {
                    Some((k, s)) => {
                        if let Some(p) = &s.part {
                            if gu_under {
                                return Err("a pair in two parts whose rows are under a column field".into());
                            }
                            p.send(c, fx, planes, hidden, n)?;
                        }
                        s.take(c, k)?;
                        run_set(&pl.ms_gu, gu_under, planes, hidden)?;
                        s.give(c, k)?;
                        if let Some(p) = &s.part {
                            let mid = Planes { p0: plan.qq[0].ptr, p1: plan.qq[1].ptr, p2: plan.qq[1].ptr, stride: plan.pstride };
                            p.work(c, fx, (s.pairs[k].0.1, s.pairs[k].0.2), &mid, (pl.inter, hidden), n)?;
                        }
                    }
                    None => run_set(&pl.ms_gu, gu_under, planes, hidden)?,
                }
            }
            hst(c, 7, &mut t0)?;
            let mid = Planes { p0: plan.qq[0].ptr, p1: plan.qq[1].ptr, p2: plan.qq[1].ptr, stride: plan.pstride };
            if dense_pair {
                prism_planes(c, plan, mid.p0, mid.p1, mid.stride, pl.inter, n)?;
                let tail = if tails && !taps.iter().any(|&(tl, _)| tl == li) { pl.tails[1] } else { 0 };
                if pl.dn_under || tail != 0 {
                    pl.ms_dn.run_under(c, fx, &mid, pl.inter, n, tail)?;
                    normed = tail != 0;
                } else {
                    pl.ms_dn.run(c, fx, &mid, pl.inter, n)?;
                }
            }
            if peer_pending {
                moe_routed_wait(c, plan)?;
            }
            // under mHC a routed FFN's mixture is the product the merge takes:
            // into a zeroed `yo` first, the stream's own rows untouched
            let moe_into = if pl.mhc.is_some() { plan.yo.ptr } else { plan.h.ptr };
            let combine = |c: &Ctx| -> Res<()> {
                if let (Some(m), Some(mb)) = (&pl.moe, &plan.moe) {
                    // the mixture and the shared expert into the stream
                    let s_n = (n * m.k).min(m.e).min(mb.smax);
                    let (gi, ni, si) = (m.gated as i32, n as i32, s_n as i32);
                    let dsh = if m.shared { mb.dsh.ptr } else { 0u64 };
                    if let (Some(lt), Some((_, _, lacc, lap))) = (&m.latent, &mb.lat) {
                        // Hy4-flash: the mixture in the latent, its up projection
                        // plus the shared expert's rows into the product
                        if moe_into == plan.h.ptr {
                            return Err("latent experts outside the mHC streams".into());
                        }
                        let (d_i, nul) = (lt.dim as i32, 0u64);
                        cu::memset_d8_async(lacc.ptr, 0, n * lt.dim * 4, c.stream).map_err(derr)?;
                        match (&mb.cmp, n > 1 && compact_on() && m.k <= mb.k) {
                            (Some((_, crow, cwt, _)), true) => {
                                let ki = m.k as i32;
                                c.launch(fx.moe_combine_c, (lt.dim.div_ceil(256) as u32, n as u32), 256, 0, kargs!(lacc.ptr, mb.dns.ptr, crow.ptr, cwt.ptr, ni, d_i, ki))?;
                            }
                            _ => c.launch(
                                fx.moe_combine,
                                (lt.dim.div_ceil(256) as u32, n as u32),
                                256,
                                0,
                                kargs!(lacc.ptr, mb.dns.ptr, mb.wsel.ptr, nul, mb.sg.ptr, gi, ni, d_i, si),
                            )?,
                        }
                        let lpl = Planes { p0: lap[0].ptr, p1: lap[1].ptr, p2: lap[1].ptr, stride: lt.dim };
                        if !m.shared {
                            cu::memset_d8_async(mb.dsh.ptr, 0, n * hidden * 4, c.stream).map_err(derr)?;
                        }
                        lt.ms_up.run_f32(c, fx, lacc.ptr, lt.dim, lt.dim, n, &lpl)?;
                        return Ok(());
                    }
                    if moe_into != plan.h.ptr {
                        cu::memset_d8_async(moe_into, 0, n * hidden * 4, c.stream).map_err(derr)?;
                    }
                    c.launch(
                        fx.moe_combine,
                        (hidden.div_ceil(256) as u32, n as u32),
                        256,
                        0,
                        kargs!(moe_into, mb.dns.ptr, mb.wsel.ptr, dsh, mb.sg.ptr, gi, ni, hid_i, si),
                    )?;
                }
                Ok(())
            };
            if pl.mhc.is_some() {
                combine(c)?;
            }
            sub_out(c, fx, plan, pl, true, n)?;
            if let Some(s) = pl.layer_scale {
                let tot = (n * hidden) as u64;
                c.launch(fx.scale, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(plan.h.ptr, s, tot))?;
            }
            if pl.mhc.is_none() {
                combine(c)?;
            }
            hst(c, 9, &mut t0)?;
            // a Looped Transformer: the final norm on the stream after a loop's last layer
            if let (true, Some(w)) = (plan.loop_norm.contains(&li), plan.loop_w.as_ref()) {
                let (nullp, zero_h) = (0u64, 0i32);
                c.launch(fx.rmsnorm, (n as u32, 1), row_threads(n), 0, kargs!(plan.h.ptr, w.ptr, plan.h.ptr, hid_i, eps, gemma_i, zero_h, nullp, nullp, nullp, zero_h))?;
            }
            // a DFlash drafter's taps: the residual stream after this layer
            for &(tl, dst) in taps {
                if tl == li {
                    cu::memcpy_dtod_async(dst, plan.h.ptr, n * hidden * 4, c.stream).map_err(derr)?;
                }
            }
        }
    }
    Ok(())
}

/// A sub-layer's product in `yo` into the residual: a sandwich norm's add, or
/// the mHC streams' merge (and, after the range's last FFN, the stream back
/// as their mean); nothing when the product went to the stream.
unsafe fn sub_out(c: &Ctx, fx: &HFuncs, plan: &HPlan, pl: &HLayer, ffn: bool, n: usize) -> Res<()> {
    match (&pl.mhc, &plan.mhc) {
        (Some(m), Some(mp)) => {
            let w = if ffn { pl.ffn_out.as_deref() } else { pl.attn_out.as_deref() };
            unsafe { mhc_out(c, fx, plan.hidden, m, mp, MhcRows::small(plan, mp), ffn, n, w.map(|w| (w, plan.eps))) }
        }
        _ => unsafe { sandwich_add(c, fx, plan, if ffn { pl.ffn_out.as_deref() } else { pl.attn_out.as_deref() }, n) },
    }
}

/// The rows an mHC sub-layer reads and writes: its input rows (`h`), its
/// product (`yo`), the streams, the merge coefficients and the router's
/// logits; the small path's plan buffers or the prompt path's own.
#[derive(Clone, Copy)]
struct MhcRows {
    h: u64,
    yo: u64,
    r: u64,
    coef: u64,
    lg: u64,
}

impl MhcRows {
    fn small(plan: &HPlan, mp: &MhcPlan) -> Self {
        MhcRows { h: plan.h.ptr, yo: plan.yo.ptr, r: mp.r.ptr, coef: mp.coef.ptr, lg: mp.lg.ptr }
    }
}

/// After an mHC sub-layer: its product merged into the streams; the range's
/// last sub-layer hands their mean on as the stream.
unsafe fn mhc_out(c: &Ctx, fx: &HFuncs, hidden: usize, m: &MhcL, mp: &MhcPlan, rows: MhcRows, ffn: bool, n: usize, norm: Option<(&Buf, f32)>) -> Res<()> {
    let (ns_i, hid_i) = (mp.ns as i32, hidden as i32);
    let grid = (hidden.div_ceil(256) as u32, n as u32);
    unsafe {
        // Hy4-flash: fuse the product's sandwich norm into its merge, spread across 256-col blocks
        if let Some((w, eps)) = norm {
            let mgrid = (hidden.div_ceil(256) as u32, n as u32);
            c.launch(fx.mhc_norm_merge, mgrid, 256, 0, kargs!(rows.r, rows.yo, w.ptr, rows.coef, ns_i, hid_i, eps))?;
        } else {
            c.launch(fx.mhc_merge, grid, 256, 0, kargs!(rows.r, rows.yo, rows.coef, ns_i, hid_i))?;
        }
        if ffn && m.leave {
            match &m.head {
                // Hy4-flash's closing fold: its own logits, sigmoid weights
                Some((w, base, sc)) => {
                    let eps = m.v4.map_or(1e-6, |v| v.2);
                    let (zero_f, one_i, ns_out) = (0f32, 1i32, mp.ns as u32);
                    let head_eps = mp.rms_eps.abs();
                    c.launch(fx.mhc_logits, (ns_out, n as u32), row_threads(n), 0, kargs!(rows.r, w.ptr, rows.lg, ns_i, hid_i, head_eps))?;
                    c.launch(fx.mhc_route_ihc, (n as u32, 1), row_threads(n), 0, kargs!(rows.r, rows.lg, base.ptr, rows.h, rows.coef, ns_i, hid_i, *sc, zero_f, eps, zero_f, one_i))?;
                }
                None => c.launch(fx.mhc_leave, grid, 256, 0, kargs!(rows.r, rows.h, ns_i, hid_i))?,
            }
        }
    }
    Ok(())
}

/// The mHC routing before a sub-layer: entering the range (the attention of
/// its first layer) the streams take the stream's rows, then the router
/// writes the sub-layer's input rows into the stream and the merge
/// coefficients.
unsafe fn sub_in(c: &Ctx, fx: &HFuncs, plan: &HPlan, pl: &HLayer, ffn: bool, n: usize) -> Res<()> {
    let (Some(m), Some(mp)) = (&pl.mhc, &plan.mhc) else { return Ok(()) };
    let rows = MhcRows::small(plan, mp);
    // Hy4-flash's Engram onto the streams before the attention's fold
    if let (false, Some(e)) = (ffn, &pl.engram) {
        if m.enter {
            return Err("an Engram layer that opens the streams".into());
        }
        unsafe { engram_step(c, fx, plan, e, rows.r, mp.ns, n)? };
    }
    unsafe { mhc_in(c, fx, plan.hidden, m, mp, rows, ffn, n) }
}

/// Like `sub_in`, fusing `hy_mhc_route_ihc` (head = 0) with the plain
/// `hy_rmsnorm2` when `fuse` is true and the layer uses iHC routing.
/// Returns `true` when the norm was fused and written into `xn` / `plan.pp`.
#[allow(clippy::too_many_arguments)]
unsafe fn sub_in_norm(c: &Ctx, fx: &HFuncs, plan: &HPlan, pl: &HLayer, ffn: bool, n: usize, norm_w: u64, xn: u64, fuse: bool) -> Res<bool> {
    if fuse {
        if let (Some(m), Some(mp)) = (&pl.mhc, &plan.mhc) {
            if let (Some((sa, sf, ihc_eps)), Some(mag)) = (m.v4, m.ihc) {
                if !(!ffn && m.enter) {
                    let rows = MhcRows::small(plan, mp);
                    if let (false, Some(e)) = (ffn, &pl.engram) {
                        unsafe { engram_step(c, fx, plan, e, rows.r, mp.ns, n)? };
                    }
                    let (ns_i, hid_i) = (mp.ns as i32, plan.hidden as i32);
                    let (w, b) = if ffn { (&m.fw, &m.fb) } else { (&m.aw, &m.ab) };
                    let s = if ffn { sf } else { sa };
                    let (pp0, pp1, pp2, ps_i) = (plan.pp[0].ptr, plan.pp[1].ptr, plan.pp[2].ptr, plan.pstride as i32);
                    let (norm_eps, gemma_i) = (plan.eps, plan.gemma as i32);
                    unsafe {
                        c.launch(fx.mhc_logits, (m.out as u32, n as u32), row_threads(n), 0, kargs!(rows.r, w.ptr, rows.lg, ns_i, hid_i, mp.rms_eps))?;
                        c.launch(
                            fx.mhc_route_ihc_norm,
                            (n as u32, 1),
                            row_threads_few(n),
                            0,
                            kargs!(rows.r, rows.lg, b.ptr, rows.h, rows.coef, norm_w, xn, pp0, pp1, pp2, ps_i, ns_i, hid_i, s[0], s[1], ihc_eps, mag, norm_eps, gemma_i),
                        )?;
                    }
                    return Ok(true);
                }
            }
        }
    }
    unsafe { sub_in(c, fx, plan, pl, ffn, n)? };
    Ok(false)
}

/// Before an mHC sub-layer: entering the range the streams take the stream's
/// rows; the router's logits, its coefficients and the sub-layer's input rows.
unsafe fn mhc_in(c: &Ctx, fx: &HFuncs, hidden: usize, m: &MhcL, mp: &MhcPlan, rows: MhcRows, ffn: bool, n: usize) -> Res<()> {
    let (ns_i, hid_i) = (mp.ns as i32, hidden as i32);
    unsafe {
        if !ffn && m.enter {
            c.launch(fx.mhc_enter, (hidden.div_ceil(256) as u32, n as u32), 256, 0, kargs!(rows.h, rows.r, ns_i, hid_i))?;
        }
        let (w, b) = if ffn { (&m.fw, &m.fb) } else { (&m.aw, &m.ab) };
        let (out_i, it_i, fixed_i) = (m.out as i32, mp.iters as i32, (m.out == 2 * mp.ns) as i32);
        // the logits a block each, then the coefficients and the input rows
        c.launch(fx.mhc_logits, (m.out as u32, n as u32), row_threads(n), 0, kargs!(rows.r, w.ptr, rows.lg, ns_i, hid_i, mp.rms_eps))?;
        if let (Some((sa, sf, e)), Some(mag)) = (m.v4, m.ihc) {
            let s = if ffn { sf } else { sa };
            let head_i = 0i32;
            return c.launch(fx.mhc_route_ihc, (n as u32, 1), row_threads(n), 0, kargs!(rows.r, rows.lg, b.ptr, rows.h, rows.coef, ns_i, hid_i, s[0], s[1], e, mag, head_i));
        }
        if let Some((sa, sf, e)) = m.v4 {
            let s = if ffn { sf } else { sa };
            return c.launch(fx.mhc_route4, (n as u32, 1), 256, 0, kargs!(rows.r, rows.lg, b.ptr, rows.h, rows.coef, ns_i, hid_i, it_i, s[0], s[1], s[2], e));
        }
        c.launch(fx.mhc_route, (n as u32, 1), 256, 0, kargs!(rows.r, rows.lg, b.ptr, rows.h, rows.coef, ns_i, hid_i, out_i, it_i, fixed_i, mp.pre_scale))
    }
}

/// A sandwich norm's add: the product's rows in `yo`, normed with `w`, onto
/// the stream (nothing without a norm: the product went to the stream).
unsafe fn sandwich_add(c: &Ctx, fx: &HFuncs, plan: &HPlan, w: Option<&Buf>, n: usize) -> Res<()> {
    let Some(w) = w else { return Ok(()) };
    let (hi, gi) = (plan.hidden as i32, plan.gemma as i32);
    if plan.norm_spread {
        return unsafe { c.launch(fx.norm_add2, (plan.hidden.div_ceil(1024) as u32, n as u32), 256, 0, kargs!(plan.h.ptr, plan.yo.ptr, w.ptr, hi, plan.eps, gi)) };
    }
    unsafe { c.launch(fx.norm_add, (n as u32, 1), 256, 0, kargs!(plan.h.ptr, plan.yo.ptr, w.ptr, hi, plan.eps, gi)) }
}

unsafe fn moe_routed_wait(c: &Ctx, plan: &HPlan) -> Res<()> {
    for pe in plan.peer_exec.iter() {
        c.wait_event(pe.ev_done)?;
    }
    Ok(())
}

/// A routed FFN's experts for the call's `n` rows: the router's logits (and
/// the shared gate), the picks and their union as slots, every slot's gate/up
/// and down on the tensor cores. Returns `true` when peer card waits remain
/// pending (caller must call `moe_routed_wait` before reading `mb.dns`).
unsafe fn moe_routed_launch(c: &Ctx, fx: &HFuncs, plan: &HPlan, m: &MoeL, mb: &MoeBufs, n: usize) -> Res<bool> {
    let hidden = plan.hidden;
    let s_n = (n * m.k).min(m.e).min(mb.smax);
    // latent experts (Hy4-flash) read the latent rows' planes and write rows of their width
    let (xp0, xp1, xs, ehid) = match (&m.latent, &mb.lat) {
        (Some(lt), Some((lat, lp, _, _))) => {
            let pl = Planes { p0: plan.pp[0].ptr, p1: plan.pp[1].ptr, p2: plan.pp[2].ptr, stride: plan.pstride };
            let lpl = Planes { p0: lp[0].ptr, p1: lp[1].ptr, p2: lp[1].ptr, stride: lt.dim };
            unsafe {
                lt.ms_down.run(c, fx, &pl, hidden, n)?;
                split(c, fx, &lpl, lat.ptr, lt.dim, lt.dim, n)?;
            }
            (lp[0].ptr, lp[1].ptr, lt.dim, lt.dim)
        }
        (Some(_), None) => return Err("latent rows missing".into()),
        _ => (plan.pp[0].ptr, plan.pp[1].ptr, plan.pstride, hidden),
    };
    let (ni, ei, hi, ki, fl, si) = (n as i32, m.e as i32, ehid as i32, m.k as i32, m.flags, s_n as i32);
    let hid_router = hidden as i32;
    let sgw = m.sgw.as_ref().map_or(0, |d| d.w.ptr);
    let bias = m.bias.as_ref().map_or(0, |b| b.ptr);
    let (ps_i, inter_i) = (plan.pstride as i32, m.inter as i32);
    // two tiles a block past one row: every block reads the whole input, and a
    // window's slots are many (CMF_HYB_MOE_TB=1 keeps one)
    let tb = if n > 1 && std::env::var("CMF_HYB_MOE_TB").as_deref() != Ok("1") { 2u32 } else { 1u32 };
    let (bpg, bpd) = (m.bpj_gu.div_ceil(tb), m.bpj_dn.div_ceil(tb));
    let (bg, bd) = (bpg as i32, bpd as i32);
    if super::prof_on() {
        c.sync()?;
        MOE_NS[4].fetch_add(1, Ordering::Relaxed);
    }
    let mut tm = std::time::Instant::now();
    unsafe {
        let route1 = n == 1
            && m.sgw.is_none()
            && m.stream.is_none()
            && m.e <= 512
            && m.k <= 32
            && s_n == m.k
            && (m.flags & 2) != 0
            && (m.flags & 64) == 0
            && hidden % 4 == 0
            && route1_on();
        if route1 {
            c.launch(
                fx.moe_route1_l,
                (m.e.div_ceil(8) as u32, 1),
                256,
                0,
                kargs!(
                    plan.xn.ptr, m.router.w.ptr, mb.logits.ptr, ei, hid_router, hi, bias, ki, fl, m.route_scale,
                    m.gu_t.ptr, m.dn_t.ptr, mb.gu_a.ptr, mb.dn_a.ptr, mb.wsel.ptr, si,
                    mb.qq[0].ptr, mb.qq[1].ptr, ps_i, mb.dns.ptr, bg, bd, mb.route_cnt.ptr
                ),
            )?;
        } else {
            c.launch(fx.moe_router, ((m.e + 1).div_ceil(8) as u32, n as u32), 256, 0, kargs!(plan.xn.ptr, m.router.w.ptr, sgw, mb.logits.ptr, mb.sg.ptr, ni, ei, hid_router))?;
            // a decode row sorts its keys with 512 threads (`hy_moe_select`)
            c.launch(
                fx.moe_select,
                (1, 1),
                if n == 1 && select512_on() { 512 } else { (32 * n.max(1)) as u32 },
                0,
                kargs!(
                    mb.logits.ptr, bias, ni, ei, ki, fl, m.route_scale, m.gu_t.ptr, m.dn_t.ptr, mb.gu_a.ptr, mb.dn_a.ptr, mb.wsel.ptr, si,
                    mb.qq[0].ptr, mb.qq[1].ptr, ps_i, mb.dns.ptr, hi, bg, bd
                ),
            )?;
        }
        // Hy4-flash's prompt chunk: each slot its own rows only (`hy_moe_compact`)
        let compact = match (&mb.cmp, n > 1 && m.latent.is_some() && compact_on()) {
            (Some(cm), true) if m.k <= mb.k => Some(cm),
            _ => None,
        };
        if let Some((srow, crow, cwt, _)) = compact {
            let (ki, xs_c) = (m.k as i32, xs as i32);
            c.launch(
                fx.moe_compact,
                (1, 1),
                256,
                0,
                kargs!(mb.wsel.ptr, ni, si, ki, mb.gu_a.ptr, mb.dn_a.ptr, mb.qq[0].ptr, mb.qq[1].ptr, ps_i, mb.dns.ptr, hi, xs_c, srow.ptr, crow.ptr, cwt.ptr),
            )?;
        }
        moe_t(c, 0, &mut tm)?;
        // streamed experts: the picks not on the card built into slots
        stream_fix(c, fx, m, mb, s_n)?;
        moe_t(c, 1, &mut tm)?;
        let xs_i = xs as i32;
        let t = (tb - 1) as usize;
        // experts of one codec: that codec's launch
        // (an L4 under Maxwell's 4-bit experts: 8 warps a tile for either launch, or two
        // tiles a block for a decode row, moved nothing: 53.9–54.6 tok/s against 54.1)
        // every slot's gate/up and down: across Card 0 + P2P peers in parallel when `peer_exec` is active.
        let ks = moe_ks();
        let ks_idx = usize::from(ks == 16);
        let threads = (32 * ks) as u32;
        let pick = |fx_: &HFuncs, kd: Option<usize>| match kd {
            Some(d) => fx_.mmpk[nt_of(n)][t][ks_idx][d],
            None => fx_.mmp[nt_of(n)][t][ks_idx],
        };
        let (xp0, xp1) = match compact {
            Some((srow, _, _, cp)) => {
                let (xs_g, d_g) = (xs as i32, ehid as i32);
                c.launch(fx.rows_gather, (ehid.div_ceil(256) as u32, (n * m.k) as u32), 256, 0, kargs!(xp0, xp1, xs_g, srow.ptr, cp[0].ptr, cp[1].ptr, d_g))?;
                (cp[0].ptr, cp[1].ptr)
            }
            None => (xp0, xp1),
        };
        let (q0, q1) = (mb.qq[0].ptr, mb.qq[1].ptr);
        if !plan.peer_exec.is_empty() && m.stream.is_none() && peer_exec_on() {
            if let (Some(c0_gu), Some(c0_dn)) = (&plan.c0_gu_a, &plan.c0_dn_a) {
                let (c0_lo, c0_hi) = plan.c0_arena;
                let (z64, zi) = (0u64, 0i32);
                let ev_go = plan.peer_exec[0].ev_go;
                let n_cards = 1 + plan.peer_exec.len();
                let kd_c = |kd: Option<usize>| match kd {
                    Some(0) => Some(0usize), // KD = 6 (q4tp)
                    Some(4) => Some(1usize), // KD = 1 (q2tp)
                    _ => None,
                };
                if let (Some(c0_cnt), Some(k0), Some(k1)) = (&plan.c0_act_cnt, kd_c(m.kd.0), kd_c(m.kd.1)) {
                    if s_n <= 256 && n_cards <= 8 && moe_compact_c_on() {
                        let mut pack = HyFilterPack::default();
                        pack.c[0] = HyFilterCard { dst_gu: c0_gu.ptr, dst_dn: c0_dn.ptr, arena_lo: c0_lo, arena_hi: c0_hi, qq0_new: 0, qq1_new: 0, dst_cnt: c0_cnt.ptr };
                        for (pi, pe) in plan.peer_exec.iter().enumerate() {
                            pack.c[pi + 1] = HyFilterCard { dst_gu: pe.gu_a, dst_dn: pe.dn_a, arena_lo: pe.arena_lo, arena_hi: pe.arena_hi, qq0_new: pe.qq0, qq1_new: pe.qq1, dst_cnt: pe.act_cnt };
                        }
                        c.launch(fx.moe_filter_jobs_c, (n_cards as u32, 1), 256, 0, kargs!(mb.gu_a.ptr, mb.dn_a.ptr, pack, si, q0, q1, bg, bd))?;
                        c.record_event(ev_go)?;
                        let xp_copy = if compact.is_some() { n * m.k * ehid * 2 } else { n * xs * 2 };
                        let n_u16 = (xp_copy / 2) as i32;
                        let copy_grid = ((n_u16 as usize).div_ceil(8).div_ceil(256).clamp(1, 32) as u32, 1);
                        let gu_cap = if n == 1 { 640u32 } else { 1280u32 };
                        let dn_cap = if n == 1 { 320u32 } else { 640u32 };
                        let gu_grid = ((s_n as u32 * bpg).min(gu_cap).max(1), 1);
                        let dn_grid = ((s_n as u32 * bpd).min(dn_cap).max(1), 1);
                        for pe in plan.peer_exec.iter() {
                            pe.pc.current()?;
                            pe.pc.wait_event(ev_go)?;
                            let (p_xp0, p_xp1) = if xp_copy <= pe.xp_bytes {
                                pe.pc.launch(pe.fx.copy_p2p_u16, copy_grid, 256, 0, kargs!(xp0, xp1, pe.xp0, pe.xp1, n_u16))?;
                                (pe.xp0, pe.xp1)
                            } else {
                                (xp0, xp1)
                            };
                            pe.pc.launch(pe.fx.mmpkc[nt_of(n)][t][ks_idx][k0], gu_grid, threads, 0, kargs!(pe.gu_a, pe.act_cnt, bg, p_xp0, p_xp1, p_xp1, xs_i, ni, hi))?;
                            pe.pc.launch(pe.fx.mmpkc[nt_of(n)][t][ks_idx][k1], dn_grid, threads, 0, kargs!(pe.dn_a, pe.act_cnt, bd, pe.qq0, pe.qq1, pe.qq1, ps_i, ni, inter_i))?;
                            pe.pc.record_event(pe.ev_done)?;
                        }
                        c.current()?;
                        if c0_lo < c0_hi {
                            c.launch(fx.mmpkc[nt_of(n)][t][ks_idx][k0], gu_grid, threads, 0, kargs!(c0_gu.ptr, c0_cnt.ptr, bg, xp0, xp1, xp1, xs_i, ni, hi))?;
                            moe_t(c, 2, &mut tm)?;
                            c.launch(fx.mmpkc[nt_of(n)][t][ks_idx][k1], dn_grid, threads, 0, kargs!(c0_dn.ptr, c0_cnt.ptr, bd, q0, q1, q1, ps_i, ni, inter_i))?;
                            moe_t(c, 3, &mut tm)?;
                        }
                        return Ok(true);
                    }
                }
                if n_cards <= 8 {
                    let mut pack = HyFilterPack::default();
                    pack.c[0] = HyFilterCard { dst_gu: c0_gu.ptr, dst_dn: c0_dn.ptr, arena_lo: c0_lo, arena_hi: c0_hi, qq0_new: 0, qq1_new: 0, dst_cnt: 0 };
                    for (pi, pe) in plan.peer_exec.iter().enumerate() {
                        pack.c[pi + 1] = HyFilterCard { dst_gu: pe.gu_a, dst_dn: pe.dn_a, arena_lo: pe.arena_lo, arena_hi: pe.arena_hi, qq0_new: pe.qq0, qq1_new: pe.qq1, dst_cnt: 0 };
                    }
                    c.launch(fx.moe_filter_jobs_n, (n_cards as u32, 1), 256, 0, kargs!(mb.gu_a.ptr, mb.dn_a.ptr, pack, si, q0, q1, zi))?;
                } else {
                    c.launch(fx.moe_filter_jobs, (1, 1), 256, 0, kargs!(mb.gu_a.ptr, mb.dn_a.ptr, c0_gu.ptr, c0_dn.ptr, si, c0_lo, c0_hi, q0, q1, z64, z64, zi))?;
                    for pe in plan.peer_exec.iter() {
                        c.launch(fx.moe_filter_jobs, (1, 1), 256, 0, kargs!(mb.gu_a.ptr, mb.dn_a.ptr, pe.gu_a, pe.dn_a, si, pe.arena_lo, pe.arena_hi, q0, q1, pe.qq0, pe.qq1, zi))?;
                    }
                }
                c.record_event(ev_go)?;
                let xp_copy = if compact.is_some() { n * m.k * ehid * 2 } else { n * xs * 2 };
                for pe in plan.peer_exec.iter() {
                    pe.pc.current()?;
                    pe.pc.wait_event(ev_go)?;
                    let (p_xp0, p_xp1) = if xp_copy <= pe.xp_bytes {
                        pe.pc.copy_from(pe.xp0, c, xp0, xp_copy)?;
                        pe.pc.copy_from(pe.xp1, c, xp1, xp_copy)?;
                        (pe.xp0, pe.xp1)
                    } else {
                        (xp0, xp1)
                    };
                    pe.pc.launch(pick(&pe.fx, m.kd.0), (s_n as u32 * bpg, 1), threads, 0, kargs!(pe.gu_a, si, p_xp0, p_xp1, p_xp1, xs_i, ni, hi))?;
                    pe.pc.launch(pick(&pe.fx, m.kd.1), (s_n as u32 * bpd, 1), threads, 0, kargs!(pe.dn_a, si, pe.qq0, pe.qq1, pe.qq1, ps_i, ni, inter_i))?;
                    pe.pc.record_event(pe.ev_done)?;
                }
                c.current()?;
                if c0_lo < c0_hi {
                    c.launch(pick(fx, m.kd.0), (s_n as u32 * bpg, 1), threads, 0, kargs!(c0_gu.ptr, si, xp0, xp1, xp1, xs_i, ni, hi))?;
                    moe_t(c, 2, &mut tm)?;
                    c.launch(pick(fx, m.kd.1), (s_n as u32 * bpd, 1), threads, 0, kargs!(c0_dn.ptr, si, q0, q1, q1, ps_i, ni, inter_i))?;
                    moe_t(c, 3, &mut tm)?;
                }
                return Ok(true);
            }
        }
        // every slot's gate/up from the normed rows (or their latent)
        c.launch(pick(fx, m.kd.0), (s_n as u32 * bpg, 1), threads, 0, kargs!(mb.gu_a.ptr, si, xp0, xp1, xp1, xs_i, ni, hi))?;
        moe_t(c, 2, &mut tm)?;
        // every slot's down from its own planes (the job's `xoff`)
        c.launch(pick(fx, m.kd.1), (s_n as u32 * bpd, 1), threads, 0, kargs!(mb.dn_a.ptr, si, q0, q1, q1, ps_i, ni, inter_i))?;
        moe_t(c, 3, &mut tm)?;
    }
    Ok(false)
}

/// A layer the prompt path has no kernels for (a routed FFN's sandwich, mHC
/// beside a sandwich, a head-wise gate in a codec other than f32): such a
/// stack's long prompt runs the small path a chunk at a time.
fn small_only(l: &HLayer) -> bool {
    let hy4 = hy4_rows::layer(l);
    // `blr` (NVG) matrices have no prompt-path GEMM: their stages run the
    // small path NMAX rows at a time
    let blr = match &l.mix {
        Mix::Gdn(g) => g.ms_in.has_blr() || g.ms_out.has_blr(),
        Mix::Attn(a) => a.ms_in.has_blr() || a.ms_out.has_blr(),
        Mix::Conv(v) => v.ms_in.has_blr() || v.ms_out.has_blr(),
        Mix::Kda(k) => k.ms_in.has_blr() || k.ms_out.has_blr(),
    };
    // sandwich norms and a layer scale run on the prompt path too, a routed
    // FFN's sandwich aside
    // streamed experts are patched after each layer's router: the small path's,
    // unless the prompt path stages a layer's every expert first
    // (`stream_stage`, a pool that holds them)
    blr || l.moe.as_ref().is_some_and(|m| m.stream.is_some() && !stream_stageable(m))
        || l.ms_gu.has_blr()
        || l.ms_dn.has_blr()
        || (!hy4 && l.moe.is_some() && l.ffn_out.is_some())
        || (!hy4 && l.mhc.is_some() && (l.attn_out.is_some() || l.ffn_out.is_some()))
        || matches!(&l.mix, Mix::Attn(a) if a.hg.as_ref().is_some_and(|g| g.3.is_none()))
        // Hy4-flash's arms (`CMF_HY4_ROWS=0`: the small path alone runs them)
        || (!hy4 && (l.engram.is_some() || matches!(&l.mix, Mix::Attn(a) if a.ogate) || l.moe.as_ref().is_some_and(|m| m.latent.is_some())))
}

/// A DSA layer of the plan selects within rows `..end` (past its `topk`):
/// the prompt path writes the indexer's caches but has no selection, so such
/// a chunk goes the small path.
fn dsa_past(plan: &HPlan, end: usize) -> bool {
    plan.layers.iter().any(|l| matches!(&l.mix, Mix::Attn(a) if a.mla.as_ref().and_then(|m| m.dsa.as_ref()).is_some_and(|d| end > d.topk && !(d.hy.is_some() && hy4_rows::on()))))
}

/// Threads of a row-per-block kernel (the mHC logits and routing, the norms,
/// the MLA latent norm): a decode row (n = 1) takes 1024, so one block keeps
/// more loads in flight on its SM; `CMF_HYB_ROW1K=0` keeps 256 (Hy4-flash Fast
/// Code on an RTX PRO 6000: the logits 25.9 → 13.7 us a launch, the routing
/// 7.5 → 5.8). The norms sum the warps' partials in f64 by one thread: by every
/// thread it was 4× the work at 1024 (8.9 → 26.8 us).
fn row1k_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_HYB_ROW1K").as_deref() != Ok("0"))
}

fn row_threads(n: usize) -> u32 {
    if n == 1 && row1k_on() { 1024 } else { 256 }
}

fn row_threads_few(n: usize) -> u32 {
    if n <= 4 && row1k_on() { 1024 } else { 256 }
}

/// `CMF_HYB_SELECT512=0`: a decode row's experts by k warp-wide argmax
/// rounds again instead of one bitonic sort of its keys.
fn select512_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_HYB_SELECT512").as_deref() != Ok("0"))
}

/// `CMF_HYB_MOE_BIG=0`: a routed FFN's long prompt goes the small path
/// NMAX rows at a time instead of the prompt path's grouped experts.
fn moe_big_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_HYB_MOE_BIG").as_deref() != Ok("0"))
}

/// Rows a grouped expert job takes (`CMF_HYB_MOE_RMAX`: 32 or 64).
fn moe_rmax() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| if std::env::var("CMF_HYB_MOE_RMAX").as_deref() == Ok("64") { 64 } else { 32 })
}

/// A replayable small-path call: the instantiated graph and the pointers it
/// was recorded with.
pub(super) struct GraphRec {
    exec: cs::CUgraphExec,
    sig: Vec<u64>,
}
unsafe impl Send for GraphRec {}

impl Drop for GraphRec {
    fn drop(&mut self) {
        unsafe {
            let _ = cs::cuGraphExecDestroy(self.exec);
        }
    }
}

fn graphs_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_CUDA_GRAPH").as_deref() != Ok("0")) && !super::prof_on() && !KT_TOKEN.with(|k| k.get())
}

/// `CMF_HYB_HY4_GRAPH=0|1`: 4-GPU CUDA Graph capture for Hy4.1-flash (DSA + P2P peers).
/// Default off on Volta (`sm_70`) where eager multi-stream launches beat cross-context graph replay.
fn hy4_graph_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("CMF_HYB_HY4_GRAPH").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => super::cc_major() >= 8,
    })
}

/// `CMF_HYB_MOE_COMPACT_C=0`: disable compact active-count multi-GPU MoE launches (`hy_mmpkc`).
fn moe_compact_c_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_HYB_MOE_COMPACT_C").as_deref() != Ok("0"))
}

thread_local! {
    /// This token's kernels are timed (`CMF_HYB_KT=N`): launched one by one.
    static KT_TOKEN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn curesult(r: cs::CUresult, what: &str) -> Res<()> {
    if r == cs::CUresult::CUDA_SUCCESS { Ok(()) } else { Err(format!("{what}: {r:?}")) }
}

/// Record `f`'s launches on the stream into an instantiated graph.
unsafe fn capture(c: &Ctx, f: impl FnOnce() -> Res<()>) -> Res<cs::CUgraphExec> {
    unsafe {
        curesult(
            cs::cuStreamBeginCapture_v2(c.stream, cs::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
            "begin capture",
        )?;
        let r = f();
        let mut g: cs::CUgraph = std::ptr::null_mut();
        let e = cs::cuStreamEndCapture(c.stream, &mut g);
        r?;
        curesult(e, "end capture")?;
        let mut ex: cs::CUgraphExec = std::ptr::null_mut();
        let ie = cs::cuGraphInstantiateWithFlags(&mut ex, g, 0);
        let _ = cs::cuGraphDestroy(g);
        curesult(ie, "graph instantiate")?;
        Ok(ex)
    }
}

thread_local! {
    /// Set while a long prompt goes through the small path a chunk at a time.
    static DIRECT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The plan layers a small-path call runs (`[lo, hi)`; None: all), set
    /// while a long prompt goes a layer at a time (`layer_major_on`).
    static SPAN: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
    /// More windows of this layer follow: its pair stays in the slot (`PairSlot::give`).
    static HOLD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn in_span(li: usize) -> bool {
    SPAN.with(|s| s.get()).is_none_or(|(lo, hi)| li >= lo && li < hi)
}

/// A long prompt over streamed Hy4-flash layers goes a layer at a time
/// (`CMF_HY4_LAYER_MAJOR=0`: the whole stack a chunk at a time): every row
/// through layer L, NMAX at a time, before layer L+1, so a layer's experts
/// cross the bus once a call instead of once a chunk. Chunk-major, real text
/// read 6 tokens/s on an A40: the picks of 16 rows mostly missed the card's
/// slots (the stream holds 44 % of the experts) and went up again each chunk.
/// `CMF_HY4_MOE_COMPACT=0`: a prompt chunk's latent experts take every row
/// of the call (zero weights for the rows not routed to them).
fn compact_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_HY4_MOE_COMPACT").as_deref() != Ok("0"))
}

fn layer_major_on(plan: &HPlan) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_HY4_LAYER_MAJOR").as_deref() != Ok("0"))
        && plan.layers.iter().any(|l| l.moe.as_ref().is_some_and(|m| m.latent.is_some() && m.stream.is_some()))
}

/// A DASH stack's call lists for rows [r0, r0 + n) of the call (its first
/// row at `pos`): the candidates (the call's), those rows' offsets into them,
/// their rotation table (sin and cos of the rows' angles, `hy_qk`'s rows) and
/// the record (first position, the router's block count). Synchronous: the
/// lists are the caller's.
/// The call's embedding rows of Ripple's value residual, if a layer has one.
fn vres_rows<'a>(layers: &'a [GraphLayer<'a>]) -> Option<&'a [f32]> {
    layers.iter().find_map(|l| match &l.attn {
        GraphAttn::Full { geom: Some(g), .. } => g.vres.map(|v| v.1),
        _ => None,
    })
}

/// Ripple's value residual: rows `r0..r0 + n` of the call's embedding rows
/// into `plan.vres` before the launches that read them.
fn vres_upload(c: &Ctx, plan: &HPlan, layers: &[GraphLayer], r0: usize, n: usize) -> Res<()> {
    let Some((e0, _)) = &plan.vres else { return Ok(()) };
    let rows = layers
        .iter()
        .find_map(|l| match &l.attn {
            GraphAttn::Full { geom: Some(g), .. } => g.vres.map(|v| v.1),
            _ => None,
        })
        .ok_or("value-residual layers without their embedding rows")?;
    let h = plan.hidden;
    if n == 0 || n > NMAX || rows.len() < (r0 + n) * h {
        return Err(format!("value residual: {} embedding values for rows {r0}..{}", rows.len(), r0 + n));
    }
    // on the stream: an earlier chunk's launches may still read the buffer
    unsafe { cu::memcpy_htod_async(e0.ptr, &rows[r0 * h..(r0 + n) * h], c.stream).map_err(derr) }
}

/// Hy4-flash's Engram: the call's memory rows `r0..r0 + n` of every Engram
/// layer and their on flags, onto the card before the call's launches.
fn engram_upload(c: &Ctx, plan: &HPlan, layers: &[GraphLayer], r0: usize, n: usize) -> Res<()> {
    let Some(eb) = &plan.engram else { return Ok(()) };
    for (i, e) in layers.iter().filter_map(|l| l.engram.as_ref()).enumerate() {
        let d = e.mem_dim;
        if n == 0 || n > NMAX || d != eb.dim || e.mem.len() < (r0 + n) * d || e.on.len() < r0 + n || i >= eb.mem.len() {
            return Err(format!("Engram: {} memory values for rows {r0}..{}", e.mem.len(), r0 + n));
        }
        let on: Vec<f32> = e.on[r0..r0 + n].iter().map(|&b| b as u8 as f32).collect();
        unsafe {
            cu::memcpy_htod_async(eb.mem[i].ptr, &e.mem[r0 * d..(r0 + n) * d], c.stream).map_err(derr)?;
            cu::memcpy_htod_async(eb.on[i].ptr, &on, c.stream).map_err(derr)?;
        }
    }
    Ok(())
}

/// The Engram residual onto the streams `r` of the call's `n` rows.
unsafe fn engram_step(c: &Ctx, fx: &HFuncs, plan: &HPlan, e: &EngL, r: u64, ns: usize, n: usize) -> Res<()> {
    let eb = plan.engram.as_ref().ok_or("Engram rows missing")?;
    let pl = Planes { p0: eb.planes[0].ptr, p1: eb.planes[1].ptr, p2: eb.planes[1].ptr, stride: eb.dim };
    let hidden = plan.hidden;
    let (ns_i, hid_i) = (ns as i32, hidden as i32);
    unsafe {
        split(c, fx, &pl, eb.mem[e.idx].ptr, eb.dim, eb.dim, n)?;
        e.ms.run(c, fx, &pl, eb.dim, n)?;
        c.launch(
            fx.engram,
            (n as u32, 1),
            256,
            hidden * 4,
            kargs!(r, eb.proj.ptr, e.vb.ptr, e.kb.ptr, e.nk.ptr, e.nq.ptr, e.gamma.ptr, e.hcs.ptr, eb.on[e.idx].ptr, ns_i, hid_i, e.eps),
        )
    }
}

fn dash_upload(plan: &HPlan, layers: &[GraphLayer], pos: usize, r0: usize, n: usize) -> Res<()> {
    let Some(db) = &plan.dash else { return Ok(()) };
    let d = layers
        .iter()
        .find_map(|l| match &l.attn {
            GraphAttn::Full { geom: Some(g), .. } => g.dash.as_ref(),
            _ => None,
        })
        .ok_or("DASH layers without their router")?;
    if n == 0
        || n > DASH_ROWS
        || d.coff.len() < r0 + n + 1
        || d.cands.len() > DASH_ROWS * DASH_BLOCKS
        || d.angles.len() < (r0 + n) * 64
        || d.nblk > DASH_BLOCKS
        || (pos + r0 + n) / d.block >= DASH_BLOCKS
    {
        return Err(format!("DASH lists of {n} rows past the kernels ({} candidates, {} blocks)", d.cands.len(), d.nblk));
    }
    let tab: Vec<f32> = d.angles[r0 * 64..(r0 + n) * 64].iter().flat_map(|&a| [a.sin(), a.cos()]).collect();
    let rec = [(pos + r0) as i32, d.nblk as i32, 0, 0];
    unsafe {
        if !d.cands.is_empty() {
            super::htod(db.cands.ptr, d.cands)?;
        }
        super::htod(db.coff.ptr, &d.coff[r0..r0 + n + 1])?;
        super::htod(db.tab.ptr, &tab)?;
        super::htod(db.rec.ptr, &rec)
    }
}

/// The small path, with the head when `head`: book, then the launches —
/// replayed from a recorded graph when one with the same pointers is there,
/// else recorded now (or launched directly, `CMF_CUDA_GRAPH=0` and under
/// `CMF_CUDA_PROF=1`). The rows in `plan.h` and the RoPE table in
/// `plan.tab` must be on the stream already.
#[allow(clippy::too_many_arguments)]
unsafe fn run_small(
    c: &Ctx,
    st: &mut State,
    plan: &HPlan,
    kv_id: u64,
    layer_base: usize,
    pos0: usize,
    n: usize,
    tape: bool,
    head: bool,
    kcap: usize,
    sealed: &[bool],
    taps: &[(usize, u64)],
) -> Res<usize> {
    // the streams a call starts from (`gpu::graph_streams_in`): a stack whose
    // first layer does not open its hyper-connection range
    let given = STREAMS_IN.with(|s| s.borrow_mut().take());
    if let (Some(s), Some(mp)) = (&given, &plan.mhc) {
        if s.len() == n * mp.ns * plan.hidden {
            unsafe { cu::memcpy_htod_async(mp.r.ptr, s, c.stream).map_err(derr)? };
        } else {
            return Err(format!("{} stream values for {n} rows of {} streams", s.len(), mp.ns));
        }
    }
    let out = unsafe { run_small_inner(c, st, plan, kv_id, layer_base, pos0, n, tape, head, kcap, sealed, taps)? };
    // the rows' closing streams for the caller that asked (`gpu::graph_streams_want`)
    if STREAMS_WANT.with(|w| w.replace(false)) {
        let mut v = Vec::new();
        if let Some(mp) = &plan.mhc {
            v = vec![0f32; n * mp.ns * plan.hidden];
            c.sync()?;
            unsafe { cu::memcpy_dtoh_sync(&mut v, mp.r.ptr).map_err(derr)? };
        }
        STREAMS_OUT.with(|s| *s.borrow_mut() = v);
    }
    Ok(out)
}

/// One chunk of a calibration capture: the layer, its routed FFN's normed
/// input rows, the rows' expert ids and their route weights.
pub(crate) type MoeTapRows = (usize, Vec<f32>, Vec<i32>, Vec<f32>);

thread_local! {
    /// A calibration capture of the routed FFNs of layers `[lo, hi)` on the
    /// prompt path (`moe_grouped`), chunk after chunk.
    pub(super) static MOE_TAP: std::cell::RefCell<Option<(usize, usize, Vec<MoeTapRows>)>> = const { std::cell::RefCell::new(None) };
    /// The next small-path call's rows as a tree (`batch` checked it): each row's ancestors with itself, its depth.
    static TREE: std::cell::RefCell<Vec<(u32, u32)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The next small-path call's rows are of several conversations (`batch` checked them): each one's state, position, rows.
    static PARTS: std::cell::RefCell<Vec<(u64, usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
    pub(super) static STREAMS_IN: std::cell::RefCell<Option<Vec<f32>>> = const { std::cell::RefCell::new(None) };
    pub(super) static STREAMS_WANT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static STREAMS_OUT: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A block-routed layer's index keys back to `stored` rows with its mirror
/// (`kv_set_stored`: a speculative row that was not taken).
pub(super) fn route_set_stored(st: &mut State, kv_id: u64, layer: usize, stored: usize) {
    if let Some(r) = st.hyb.route.get_mut(&(kv_id, layer)) {
        if stored < r.next_pos {
            r.next_pos = stored;
        }
    }
    // Hy4-flash's sparse caches: rows past `stored` are written over, a group they closed is pooled again
    if let Some(d) = st.hyb.dsa.get_mut(&(kv_id, layer)).filter(|d| d.kept.is_some()) {
        d.next_pos = d.next_pos.min(stored);
    }
}

/// A small-path call over the rows of several conversations: the products and the experts take all of them at once, the
/// attention goes over each one's own keys.
#[allow(clippy::too_many_arguments)]
unsafe fn run_shared(c: &Ctx, st: &mut State, plan: &HPlan, layer_base: usize, parts: &[(u64, usize, usize)], head: bool, kcap: usize, sealed: &[bool], taps: &[(usize, u64)]) -> Res<usize> {
    let books = parts.iter().map(|&(id, pos, n)| book(c, st, plan, id, layer_base, pos, n, true, kcap, sealed)).collect::<Res<Vec<_>>>()?;
    let words = books[0].ci.len();
    let ci: Vec<i32> = books.iter().flat_map(|b| b.ci.iter().copied()).collect();
    let at = st.scr(c, "hy_parts", NMAX * words.max(1) * 4)?;
    // the room grows as they are booked: what the last one was given holds for all
    let scratch = books[books.len() - 1].scratch;
    let b = &books[0];
    let mut all = Book { layers: b.layers.clone(), ci: b.ci.clone(), scratch, grid: b.grid, far: b.far.clone(), farp: b.farp.clone(), dsa: vec![None; b.dsa.len()], parts: Vec::new() };
    let mut row = 0;
    for (i, (mut bk, &(_, _, n))) in books.into_iter().zip(parts).enumerate() {
        bk.scratch = scratch;
        all.parts.push(Part { bk, cib: at + (i * words * 4) as u64, row, n });
        row += n;
    }
    unsafe {
        cu::memcpy_htod_async(at, &ci, c.stream).map_err(derr)?;
        launch(c, plan, &all, row, true, at, plan.tab.ptr, taps)?;
        if head { head_launch(c, plan, row) } else { Ok(0) }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn run_small_inner(
    c: &Ctx,
    st: &mut State,
    plan: &HPlan,
    kv_id: u64,
    layer_base: usize,
    pos0: usize,
    n: usize,
    tape: bool,
    head: bool,
    kcap: usize,
    sealed: &[bool],
    taps: &[(usize, u64)],
) -> Res<usize> {
    let parts = PARTS.with(|t| std::mem::take(&mut *t.borrow_mut()));
    if !parts.is_empty() {
        return unsafe { run_shared(c, st, plan, layer_base, &parts, head, kcap, sealed, taps) };
    }
    let mut bk = book(c, st, plan, kv_id, layer_base, pos0, n, tape, kcap, sealed)?;
    let tree = TREE.with(|t| std::mem::take(&mut *t.borrow_mut()));
    if !tree.is_empty() {
        let at = bk.ci.len();
        for (i, r) in bk.ci.chunks_exact_mut(8).enumerate() {
            r[6] = (at - i * 8) as i32;
        }
        bk.ci.resize(at + 2 * NMAX, 0);
        for (i, &(anc, depth)) in tree.iter().enumerate() {
            bk.ci[at + i] = anc as i32;
            bk.ci[at + NMAX + i] = depth as i32;
        }
    }
    let rows = plan.lm.as_ref().map_or(0, |l| l.rows());
    unsafe {
        if !bk.ci.is_empty() {
            cu::memcpy_htod_async(plan.ci.ptr, &bk.ci, c.stream).map_err(derr)?;
        }
        // a prompt read through this path a chunk at a time launches directly:
        // capturing a graph per chunk shape cost more than the chunk
        // (a streamed plan's host patches the jobs between the launches)
        static GRAPH_FAIL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let try_multi_gpu_graph = plan.dsa.is_some() || !plan.peer_exec.is_empty();
        // (only Hy4-flash's indexer takes the position from the call's record; GLM-5.3's launches carry it as a value, and a
        // replayed graph would write every token's keys to the row of the first one)
        let dsa_graph_ok = plan.dsa.is_none()
            || (hy4_graph_on()
                && plan.layers.iter().all(|l| match &l.mix {
                    Mix::Attn(a) => a.mla.as_ref().and_then(|m| m.dsa.as_ref()).is_none_or(|d| d.hy.is_some()),
                    _ => true,
                })
                && bk.parts.is_empty()
                && bk.dsa.iter().all(|d| d.is_none_or(|x| !x.mode))
                && crate::hy4::picture_turns(&plan.invf, pos0..pos0 + n).is_none());
        let peer_graph_ok = plan.peer_exec.is_empty() || hy4_graph_on();
        let skip_graph = !graphs_on()
            || DIRECT.with(|d| d.get())
            || plan.stream.is_some()
            || plan.turns.is_some()
            || hy4_cap_armed()
            || !dsa_graph_ok
            || !peer_graph_ok
            || (try_multi_gpu_graph && GRAPH_FAIL.load(Ordering::Relaxed));
        if skip_graph {
            launch(c, plan, &bk, n, tape, plan.ci.ptr, plan.tab.ptr, taps)?;
            if head {
                head_launch(c, plan, n)?;
            }
            return Ok(if head { rows } else { 0 });
        }
        // A graph's grid holds for later calls too: twice the blocks this call needs at most, in the signature. (The
        // whole grid, 129 blocks a row and KV group, cost an RTX 3060 80 us of empty blocks a launch at 16 rows.)
        bk.grid = bk.grid.next_power_of_two().clamp(4, ATTN_NBLK);
        let mut far_key = 0u64;
        for (i, &f) in bk.far.iter().enumerate() {
            far_key ^= (f as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(i as u32 % 64);
        }
        // a call with taps records copies a call without them has not
        for &(tl, _) in taps {
            far_key ^= ((tl as u64 + 1) << 40).wrapping_mul(0xD6E8_FEB8_6659_FD93);
        }
        let key = (plan.id, kv_id, layer_base, n, tape, head, far_key);
        let mut sig: Vec<u64> = bk.layers.iter().flatten().copied().collect();
        sig.extend(bk.scratch);
        sig.push(bk.grid as u64);
        sig.push(plan.peer_exec.len() as u64);
        for dc in bk.dsa.iter().flatten() {
            sig.extend([dc.lat, dc.ikc, dc.pooled, dc.sel, dc.nsel]);
        }
        sig.extend(bk.far.iter().map(|&f| f as u64));
        sig.extend(bk.farp.iter().map(|&(m, sc, r)| (m as u64) << 33 | (sc.to_bits() as u64) << 1 | r as u64));
        sig.extend(taps.iter().flat_map(|&(tl, dst)| [tl as u64, dst]));
        let hit = st.hyb.graphs.get(&key).is_some_and(|g| g.sig == sig);
        GRAPH_RUN.fetch_add(1, Ordering::Relaxed);
        if !hit {
            GRAPH_REC.fetch_add(1, Ordering::Relaxed);
            if debug() {
                let why = match st.hyb.graphs.get(&key) {
                    None => "new key".to_string(),
                    Some(g) => format!("{} of {} pointers moved", g.sig.iter().zip(&sig).filter(|(a, b)| a != b).count(), sig.len()),
                };
                eprintln!("cuda hybrid: recording a graph for {n} rows (tape {tape}, head {head}): {why}");
            }
            let cap_res = capture(c, || {
                launch(c, plan, &bk, n, tape, plan.ci.ptr, plan.tab.ptr, taps)?;
                if head {
                    head_launch(c, plan, n)?;
                }
                Ok(())
            });
            let exec = match cap_res {
                Ok(ex) => ex,
                Err(e) if try_multi_gpu_graph => {
                    tracing::warn!("cuda hybrid graph capture unsupported, falling back to eager: {e}");
                    GRAPH_FAIL.store(true, Ordering::Relaxed);
                    let _ = c.current();
                    launch(c, plan, &bk, n, tape, plan.ci.ptr, plan.tab.ptr, taps)?;
                    if head {
                        head_launch(c, plan, n)?;
                    }
                    return Ok(if head { rows } else { 0 });
                }
                Err(e) => return Err(e),
            };
            st.hyb.graphs.insert(key, GraphRec { exec, sig });
        }
        let g = &st.hyb.graphs[&key];
        curesult(cs::cuGraphLaunch(g.exec, c.stream), "graph launch")?;
    }
    Ok(if head { rows } else { 0 })
}

/// The DFlash taps a small-path call keeps (`super::layer_taps_arm`): for
/// every asked layer of a call over the whole stack, its plan index and a
/// device slot of `NMAX` rows. None when nothing was asked or the call does
/// not reach every asked layer.
fn tap_slots(c: &Ctx, st: &mut State, nlayers: usize, layer_base: usize, hidden: usize) -> Res<Option<(Vec<(usize, u64)>, u64)>> {
    let want = super::taps_wanted();
    if want.is_empty() || layer_base != 0 || want.iter().any(|&l| l >= nlayers) {
        return Ok(None);
    }
    let buf = st.scr(c, "hy_taps", want.len() * NMAX * hidden * 4)?;
    let slots = want.iter().enumerate().map(|(s, &l)| (l, buf + (s * NMAX * hidden * 4) as u64)).collect();
    Ok(Some((slots, buf)))
}

/// The kept tap rows (`n` a slot) to the host as `[slot][row][hidden]`, for
/// `super::layer_taps_take` once the stream has run.
unsafe fn taps_read(c: &Ctx, slots: &[(usize, u64)], n: usize, hidden: usize) -> Res<Vec<f32>> {
    let mut raw = vec![0f32; slots.len() * n * hidden];
    for (s, &(_, dst)) in slots.iter().enumerate() {
        unsafe { cu::memcpy_dtoh_async(&mut raw[s * n * hidden..(s + 1) * n * hidden], dst, c.stream).map_err(derr)? };
    }
    Ok(raw)
}

/// The head over the rows in `plan.h`: logits [n][rows] into `plan.logits`.
unsafe fn head_launch(c: &Ctx, plan: &HPlan, n: usize) -> Res<usize> {
    let Some(head) = &plan.lm else { return Ok(0) };
    let fx = &plan.fx;
    let (hid_i, eps, gemma_i) = (plan.hidden as i32, plan.eps, plan.gemma as i32);
    let fnorm = plan.final_norm.as_ref().unwrap().ptr;
    let mut t0 = std::time::Instant::now();
    let (rows, js) = match head {
        Head::Mma(_, rows, js) => (rows, js),
        Head::Dense(_, rows, jobs, blk) => {
            let (nullp, no_act) = (0u64, -1i32);
            for (r, jt) in jobs.iter().enumerate().take(n) {
                let x = plan.h.ptr + (r * plan.hidden * 4) as u64;
                unsafe {
                    c.launch(c.f.mv_multi, (*blk, 1), 256, super::mv_shared_bytes(plan.hidden), kargs!(jt.ptr, 1i32, x, nullp, no_act, fnorm, eps, gemma_i, hid_i))?;
                }
            }
            hst(c, 10, &mut t0)?;
            return Ok(*rows);
        }
    };
    let planes = Planes { p0: plan.pp[0].ptr, p1: plan.pp[1].ptr, p2: plan.pp[2].ptr, stride: plan.pstride };
    let (pp0, pp1, pp2, ps_i, nullp) = (planes.p0, planes.p1, planes.p2, plan.pstride as i32, 0u64);
    unsafe {
        c.launch(
            fx.rmsnorm2,
            (plan.hidden.div_ceil(1024) as u32, n as u32),
            256,
            0,
            kargs!(plan.h.ptr, fnorm, nullp, hid_i, eps, gemma_i, pp0, pp1, pp2, ps_i),
        )?;
        prism_planes(c, plan, pp0, pp1, plan.pstride, plan.hidden, n)?;
        js.run(c, fx, &planes, plan.hidden, n)?;
    }
    hst(c, 10, &mut t0)?;
    Ok(*rows)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn token(
    c: &'static Ctx,
    model: &Arc<CmfModel>,
    kv_id: u64,
    layers: &[GraphLayer],
    o1: &[Option<Vec<crate::nystrom::O1DeviceView<'_>>>],
    o1_epoch: u64,
    invf: &[f32],
    h: &mut [f32],
    nh: usize,
    nkv: usize,
    hd: usize,
    attn_scale: f32,
    rd: usize,
    hidden: usize,
    position: usize,
    cap: usize,
    gemma: bool,
    eps: f32,
    lm_head: Option<(&GraphW, usize)>,
    final_norm: &[f32],
    logits: &mut Vec<f32>,
    loop_norm_at: &[usize],
    steps: usize,
    layers_run: Option<&mut usize>,
    layer_base: usize,
    hidden_too: bool,
) -> TokenGraphOutcome {
    if previewing(layers) {
        decline("hybrid token", "an active block preview");
        return TokenGraphOutcome::Declined;
    }
    if steps != 1 || (!o1.is_empty() && o1.len() != layers.len()) {
        decline("hybrid token", "a multi-step burst or far-field views short of the layers");
        return TokenGraphOutcome::Declined;
    }
    let sealed: Vec<bool> = (0..layers.len()).map(|li| o1.get(li).is_some_and(Option::is_some)).collect();
    if position >= cap || h.len() != hidden {
        decline("hybrid token", "position past the context cap");
        return TokenGraphOutcome::Declined;
    }
    let mut st = c.st.lock().unwrap();
    if c.current().is_err() {
        return TokenGraphOutcome::Declined;
    }
    if let Err(e) = st.prompt_scratch_drop(c) {
        decline("hybrid token", &e);
        return TokenGraphOutcome::Declined;
    }
    // a sealed layer reads no mirror again: its room is the plan's, which may be placed anew
    for li in (0..layers.len()).filter(|&li| sealed[li]) {
        super::mirror_out(c, &mut st, (kv_id, layer_base + li));
    }
    let plan = match plan_for(c, &mut st, model, layers, layer_base, lm_head, final_norm, nh, nkv, hd, rd, hidden, gemma, eps, attn_scale, invf, position, rows_kept(layers, &sealed, position + 1), loop_norm_at) {
        Ok(p) => p,
        Err(e) => {
            decline("hybrid token", &e);
            return TokenGraphOutcome::Declined;
        }
    };
    // the far fields first: a state the card has moved has no host copy to
    // go back to, so from there a refusal is a failure
    let moved = sealed.iter().enumerate().any(|(li, &s)| s && st.hyb.o1.get(&(kv_id, layer_base + li)).is_some_and(|d| d.next_pos.is_some()));
    for (li, views) in o1.iter().enumerate() {
        let Some(views) = views else { continue };
        let key = (kv_id, layer_base + li);
        let at = st.hyb.o1.get(&key).filter(|d| d.epoch == o1_epoch).and_then(|d| d.next_pos);
        let res = match at {
            Some(next) if next != position => Err(format!("far field: the card is at row {next}, the call at {position}")),
            _ => o1_ensure(c, &mut st, key, views, o1_epoch, plan.hpk, nkv, hd),
        };
        if let Err(e) = res {
            decline("hybrid token", &e);
            return if moved { TokenGraphOutcome::Failed } else { TokenGraphOutcome::Declined };
        }
    }
    if let Err((hard, e)) = admit(c, &mut st, &plan, layers, kv_id, layer_base, position, 1, 0, &sealed) {
        decline("hybrid token", &e);
        return if hard || moved { TokenGraphOutcome::Failed } else { TokenGraphOutcome::Declined };
    }
    let t0 = std::time::Instant::now();
    // `CMF_HYB_KT=N`: the kernel times of the N-th token
    static TOKENS_SEEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let kt = {
        let n = TOKENS_SEEN.fetch_add(1, Ordering::Relaxed);
        std::env::var("CMF_HYB_KT").ok().and_then(|v| v.parse::<usize>().ok()) == Some(n)
    };
    if kt {
        KT_TOKEN.with(|k| k.set(true));
        super::kt_start();
    }
    let mut run = || -> Res<()> {
        unsafe {
            cu::memcpy_htod_async(plan.h.ptr, h, c.stream).map_err(derr)?;
            let tab = plan_tab(&plan, std::iter::once(position));
            if !tab.is_empty() {
                cu::memcpy_htod_async(plan.tab.ptr, &tab, c.stream).map_err(derr)?;
            }
            let taps = tap_slots(c, &mut st, layers.len(), layer_base, hidden)?;
            let tl = taps.as_ref().map_or(&[][..], |t| &t.0[..]);
            dash_upload(&plan, layers, position, 0, 1)?;
            vres_upload(c, &plan, layers, 0, 1)?;
            engram_upload(c, &plan, layers, 0, 1)?;
            let rows = run_small(c, &mut st, &plan, kv_id, layer_base, position, 1, false, plan.lm.is_some(), cap, &sealed, tl)?;
            if taps.is_some() {
                // a pageable read: the rows are there when it returns
                super::taps_put(taps_read(c, tl, 1, hidden)?);
            }
            if rows > 0 {
                logits.resize(rows, 0.0);
                cu::memcpy_dtoh_async(logits.as_mut_slice(), plan.logits.ptr, c.stream).map_err(derr)?;
                if hidden_too {
                    cu::memcpy_dtoh_async(h, plan.h.ptr, c.stream).map_err(derr)?;
                }
            } else {
                cu::memcpy_dtoh_async(h, plan.h.ptr, c.stream).map_err(derr)?;
            }
        }
        c.sync()
    };
    let res = run();
    if kt {
        super::kt_stop();
        KT_TOKEN.with(|k| k.set(false));
    }
    match res {
        Ok(()) => {
            if let Some(lr) = layers_run {
                *lr = layers.len();
            }
            if debug() {
                super::TOKEN_US.lock().unwrap().push(t0.elapsed().as_micros() as u32);
            }
            if super::TOKENS.fetch_add(1, Ordering::Relaxed) >= 16 {
                super::TOKEN_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            if position % 256 == 0 {
                mem_report(c, &st, &format!("a token at {position}"));
            }
            TokenGraphOutcome::Completed
        }
        Err(e) => {
            tracing::error!("cuda hybrid token graph failed: {e}");
            let _ = c.sync();
            TokenGraphOutcome::Failed
        }
    }
}

/// The round's `k` greedy drafts of an MTP block in ONE graph: per step,
/// the block input (the token's embedding and the hidden row, each RMS-normed,
/// through eh_proj), the block over its K/V mirror at `position + j`, the head
/// over the shortlist and its argmax, whose token the next step's embedding
/// is gathered for on the card. One upload, one launch, the k ids back.
/// `e0` is the embedding of `t0` (the host's); `embed_row(id, out)` fills a
/// shortlist row the first time the table is built. Err(false): declined
/// before any state changed; Err(true): failed after the mirror moved.
#[allow(clippy::too_many_arguments)]
pub(super) fn mtp_chain(
    c: &'static Ctx,
    model: &Arc<CmfModel>,
    kv_id: u64,
    layer: &GraphLayer,
    invf: &[f32],
    h0: &[f32],
    e0: &[f32],
    t0: u32,
    k: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    attn_scale: f32,
    rd: usize,
    hidden: usize,
    position: usize,
    cap: usize,
    gemma: bool,
    eps: f32,
    lm_head: (&GraphW, usize),
    final_norm: &[f32],
    eh: &GraphW,
    enorm: &[f32],
    hnorm: &[f32],
    embed: &GraphW,
    layer_base: usize,
) -> Result<Vec<u32>, bool> {
    let rows = lm_head.1;
    if k == 0 || k > NMAX || h0.len() != hidden || e0.len() != hidden || enorm.len() != hidden || hnorm.len() != hidden {
        return Err(false);
    }
    if position + k >= cap || eh.kind != 6 || embed.kind != 6 || embed.prism != crate::gpu::GraphPrismOp::None || hidden % 1024 != 0 {
        return Err(false);
    }
    let layers = std::slice::from_ref(layer);
    let mut st = c.st.lock().unwrap();
    if c.current().is_err() {
        return Err(false);
    }
    let st = &mut *st;
    let plan = match plan_for(c, st, model, layers, layer_base, Some(lm_head), final_norm, nh, nkv, hd, rd, hidden, gemma, eps, attn_scale, invf, position, position + 1, &[]) {
        Ok(p) => p,
        Err(e) => {
            decline("hybrid draft chain", &e);
            return Err(false);
        }
    };
    if plan.pstride < 2 * hidden || plan.layers.iter().any(|l| !matches!(l.mix, Mix::Attn(_))) {
        decline("hybrid draft chain", "planes narrower than the block input, or a GDN layer");
        return Err(false);
    }
    // the table, the norms and eh_proj's job tables (built once)
    let key = (model.uid(), embed.idx, rows, crate::gpu::fp_f32(enorm), crate::gpu::fp_f32(hnorm));
    let prep = |st: &mut State| -> Res<()> {
        if st.hyb.chain.as_ref().is_none_or(|r| r.key != key) {
            if let Some(old) = st.hyb.chain.take() {
                c.resident.fetch_sub(old.emb.held, Ordering::Relaxed);
            }
            use cortiq_core::quant::q4tp_sections;
            let entry = model.tensors.get(embed.idx).ok_or("embedding index out of range")?;
            let erows = *entry.shape.first().ok_or("embedding without a shape")?;
            if entry.shape.get(1) != Some(&hidden) || rows > erows || rows % 16 != 0 {
                return Err(format!("embedding {:?} against a {rows}-row shortlist of width {hidden}", entry.shape));
            }
            // the first `rows` rows: each section's leading rows, from the file
            let bytes = model.entry_bytes(entry);
            let (po, co, stride) = q4tp_sections(erows, hidden);
            if bytes.len() < co + erows * stride {
                return Err("embedding payload shorter than its planes".into());
            }
            let fx = st.hyb.funcs.values().next().cloned().ok_or("repack before the hybrid kernels")?;
            let t0 = std::time::Instant::now();
            let (w, aux0, aux1) = repack_rows_on_card(c, &fx, &bytes[..po], &bytes[po..co], &bytes[co..], stride, rows, hidden)?;
            if debug() {
                eprintln!("cuda hybrid draft chain: {rows} embedding rows on the card in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
            }
            let held = (rows * (hidden / 32) * 16 + rows * (4 + stride)) as u64;
            let emb = DevMat { kind: 6, rows, cols: hidden, w: Arc::new(w), aux0: Some(aux0), aux1: Some(aux1), held };
            c.resident.fetch_add(emb.held, Ordering::Relaxed);
            st.hyb.chain = Some(ChainRes { key, emb, enorm: Buf::from_slice(enorm)?, hnorm: Buf::from_slice(hnorm)? });
        }
        if !st.hyb.chain_sets.contains_key(&(plan.id, eh.idx)) {
            let m = hmat(c, st, model, eh, hidden, 2 * hidden)?;
            let ms = mmaset(&[(&m, plan.h.ptr, 0, hidden, hidden)])?;
            st.hyb.chain_sets.insert((plan.id, eh.idx), ms);
        }
        Ok(())
    };
    if !plan.invf_local.is_empty() || plan.own_geom || plan.mhc.is_some() {
        decline("hybrid draft chain", "a stack with local rotations or a layer head geometry of its own");
        return Err(false);
    }
    if let Err(e) = prep(st) {
        decline("hybrid draft chain", &e);
        return Err(false);
    }
    if let Err((hard, e)) = admit(c, st, &plan, layers, kv_id, layer_base, position, k, 0, &[false]) {
        decline("hybrid draft chain", &e);
        return Err(hard);
    }
    // from here the mirror moves: a failure is terminal
    let run = |st: &mut State| -> Res<Vec<u32>> {
        let mut books = Vec::with_capacity(k);
        for j in 0..k {
            books.push(book(c, st, &plan, kv_id, layer_base, position + j, 1, false, cap, &[false])?);
        }
        let cilen = books[0].ci.len();
        let tabrow = plan.invf.len() * 2;
        let ci_b = st.scr(c, "hy_chain_ci", NMAX * cilen.max(1) * 4)?;
        let tab_b = st.scr(c, "hy_chain_tab", NMAX * tabrow.max(1) * 4)?;
        let e_b = st.scr(c, "hy_chain_e", NMAX * hidden * 4)?;
        let h0_b = st.scr(c, "hy_chain_h0", hidden * 4)?;
        let tok_b = st.scr(c, "hy_chain_tok", (NMAX + 1) * 4)?;
        let ci: Vec<i32> = books.iter().flat_map(|b| b.ci.iter().copied()).collect();
        // a launch a position here: the rows of one table (a stack with local
        // layers is refused before the mirror moves)
        let tab = rope_rows(&plan.invf, position..position + k);
        let ch = st.hyb.chain.as_ref().unwrap();
        let (etab, ecod, epar, enp, hnp) = (ch.emb.w.ptr, ch.emb.aux0(), ch.emb.aux1.as_ref().map_or(0, |b| b.ptr), ch.enorm.ptr, ch.hnorm.ptr);
        let tok0 = [t0 as i32];
        unsafe {
            if !ci.is_empty() {
                cu::memcpy_htod_async(ci_b, &ci, c.stream).map_err(derr)?;
            }
            if !tab.is_empty() {
                cu::memcpy_htod_async(tab_b, &tab, c.stream).map_err(derr)?;
            }
            cu::memcpy_htod_async(e_b, e0, c.stream).map_err(derr)?;
            cu::memcpy_htod_async(h0_b, h0, c.stream).map_err(derr)?;
            cu::memcpy_htod_async(tok_b, &tok0, c.stream).map_err(derr)?;
        }
        let ms = &st.hyb.chain_sets[&(plan.id, eh.idx)];
        let fx = &plan.fx;
        let (hid_i, gemma_i, rows_i) = (hidden as i32, gemma as i32, rows as i32);
        let ps_i = plan.pstride as i32;
        let (p0, p1, p2) = (plan.pp[0].ptr, plan.pp[1].ptr, plan.pp[2].ptr);
        let off = (hidden * 2) as u64;
        let planes = Planes { p0, p1, p2, stride: plan.pstride };
        let body = || -> Res<()> {
            let nullp = 0u64;
            for (j, bk) in books.iter().enumerate() {
                let ej = e_b + (j * hidden * 4) as u64;
                let hsrc = if j == 0 { h0_b } else { plan.h.ptr };
                let (j_i, j1_i) = (j as i32, j as i32 + 1);
                let (q0, q1, q2) = (p0 + off, p1 + off, p2 + off);
                unsafe {
                    if j > 0 {
                        c.launch(fx.gather, (hidden.div_ceil(256) as u32, 1), 256, 0, kargs!(etab, ecod, epar, rows_i, hid_i, tok_b, j_i, ej))?;
                    }
                    c.launch(fx.rmsnorm2, (hidden.div_ceil(1024) as u32, 1), 256, 0, kargs!(ej, enp, nullp, hid_i, eps, gemma_i, p0, p1, p2, ps_i))?;
                    c.launch(fx.rmsnorm2, (hidden.div_ceil(1024) as u32, 1), 256, 0, kargs!(hsrc, hnp, nullp, hid_i, eps, gemma_i, q0, q1, q2, ps_i))?;
                    ms.run(c, fx, &planes, 2 * hidden, 1)?;
                    launch(c, &plan, bk, 1, false, ci_b + (j * cilen * 4) as u64, tab_b + (j * tabrow * 4) as u64, &[])?;
                    head_launch(c, &plan, 1)?;
                    c.launch(fx.argmax, (1, 1), 1024, 0, kargs!(plan.logits.ptr, rows_i, rows_i, tok_b, j1_i))?;
                }
            }
            Ok(())
        };
        unsafe {
            // (a streamed plan's host patches the jobs between the launches)
            if graphs_on() && plan.stream.is_none() && plan.turns.is_none() {
                let gkey = (plan.id, kv_id, layer_base, k, true, true, 0xC4A1_0000u64);
                let mut sig: Vec<u64> = books[0].layers.iter().flatten().copied().collect();
                sig.extend(books[0].scratch);
                sig.extend([etab, ecod, epar, enp, hnp, ci_b, tab_b, e_b, h0_b, tok_b, ms.bufs[0].ptr, ms.bufs[1].ptr]);
                if st.hyb.graphs.get(&gkey).is_none_or(|g| g.sig != sig) {
                    GRAPH_REC.fetch_add(1, Ordering::Relaxed);
                    let exec = capture(c, body)?;
                    st.hyb.graphs.insert(gkey, GraphRec { exec, sig });
                }
                GRAPH_RUN.fetch_add(1, Ordering::Relaxed);
                curesult(cs::cuGraphLaunch(st.hyb.graphs[&gkey].exec, c.stream), "graph launch")?;
            } else {
                body()?;
            }
            let mut ids = vec![0i32; k + 1];
            cu::memcpy_dtoh_async(ids.as_mut_slice(), tok_b, c.stream).map_err(derr)?;
            c.sync()?;
            Ok(ids[1..].iter().map(|&t| t as u32).collect())
        }
    };
    match run(st) {
        Ok(ids) => Ok(ids),
        Err(e) => {
            tracing::error!("cuda hybrid draft chain failed: {e}");
            let _ = c.sync();
            Err(true)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn batch(
    c: &'static Ctx,
    model: &Arc<CmfModel>,
    kv_id: u64,
    layer_base: usize,
    layers: &[GraphLayer],
    invf: &[f32],
    h: &mut [f32],
    nh: usize,
    nkv: usize,
    hd: usize,
    rd: usize,
    hidden: usize,
    positions: &[usize],
    cap: usize,
    gemma: bool,
    eps: f32,
    attn_scale: f32,
    k: usize,
    o1: &[Option<Vec<crate::nystrom::O1DeviceView<'_>>>],
    o1_epoch: u64,
    spec: Option<SpecTail<'_>>,
    layers_run: Option<&mut usize>,
    defer: bool,
) -> BatchGraphOutcome {
    let b = k;
    if previewing(layers) {
        decline("hybrid batch", "an active block preview");
        return BatchGraphOutcome::Declined;
    }
    // a sealed layer takes a verify window over its far field (the state on
    // the card at this position), or a prompt chunk read past the seal
    let sealed: Vec<bool> = (0..layers.len()).map(|li| o1.get(li).is_some_and(Option::is_some)).collect();
    let any_sealed = sealed.iter().any(|&s| s);
    let prompt_far = any_sealed && spec.is_none();
    if any_sealed && spec.is_some() && (b > NMAX || !far_spec_on()) {
        decline("hybrid batch", "a sealed far field under a verify window longer than the small path");
        return BatchGraphOutcome::Declined;
    }
    if prompt_far && !far_chunks_on() {
        decline("hybrid batch", "a sealed far field under a prompt chunk (CMF_O1_CHUNKS=0)");
        return BatchGraphOutcome::Declined;
    }
    // rows of several conversations (`shared_rows_arm`)
    let parts = super::shared_rows_take();
    if b == 0
        || positions.len() != b
        || h.len() != b * hidden
        || (parts.is_empty() && positions.windows(2).any(|w| w[1] != w[0] + 1))
        || positions.iter().any(|&p| p >= cap)
    {
        decline("hybrid batch", "rows not contiguous or past the context cap");
        return BatchGraphOutcome::Declined;
    }
    if !parts.is_empty() {
        let rows = parts.iter().flat_map(|&(_, p, n)| p..p + n);
        if spec.is_none() || b > NMAX || any_sealed || layer_base != 0 || !rows.eq(positions.iter().copied()) {
            decline("hybrid batch", "rows of several conversations that are no short window");
            return BatchGraphOutcome::Declined;
        }
    }
    if spec.as_ref().is_some_and(|s| s.pick.is_some()) || (spec.is_some() && b > NMAX) {
        decline("hybrid batch", "a verify window longer than the small path, or a device pick");
        return BatchGraphOutcome::Declined;
    }
    let pos0 = if parts.is_empty() { positions[0] } else { parts.iter().map(|p| p.1).max().unwrap_or(0) };
    // the rows as a tree of drafts (`verify_tree_arm`): row r sits in mirror row `positions[r]`, at position pos0 + depth
    let tree = super::verify_tree_take();
    if !tree.is_empty() && (spec.is_none() || any_sealed || tree.len() != b) {
        decline("hybrid batch", "a tree of drafts over a sealed far field, or not of this window's rows");
        return BatchGraphOutcome::Declined;
    }
    let t_all = std::time::Instant::now();
    let mut st = c.st.lock().unwrap();
    if c.current().is_err() {
        return BatchGraphOutcome::Declined;
    }
    let lm = spec.as_ref().map(|s| (&s.lm, s.lm_rows));
    // a Looped Transformer's loop norms (the final norm, as the head's)
    let looped = crate::gpu::batch_loop_norm();
    let loop_at: &[usize] = looped.as_ref().map_or(&[], |(at, _)| at.as_slice());
    let final_norm: &[f32] = match (&spec, &looped) {
        (Some(s), _) => s.final_norm,
        (None, Some((_, w))) => w.as_slice(),
        (None, None) => &[],
    };
    if b <= NMAX {
        if let Err(e) = st.prompt_scratch_drop(c) {
            decline("hybrid batch", &e);
            return BatchGraphOutcome::Declined;
        }
    }
    let plan = match plan_for(c, &mut st, model, layers, layer_base, lm, final_norm, nh, nkv, hd, rd, hidden, gemma, eps, attn_scale, invf, pos0, rows_kept(layers, &sealed, pos0 + b), loop_at) {
        Ok(p) => p,
        Err(e) => {
            decline("hybrid batch", &e);
            return BatchGraphOutcome::Declined;
        }
    };
    if !parts.is_empty() && !hy4_rows::shares(&plan) {
        decline("hybrid batch", "rows of several conversations over a stack that takes one at a time");
        return BatchGraphOutcome::Declined;
    }
    // a routed FFN runs on the small path only (its rows' experts as slots):
    // a longer prompt goes through it NMAX rows at a time
    // what the prompt path has no kernels for (a routed FFN, sandwich norms, a
    // layer scale) runs the small path
    // a routed FFN's long prompt takes the prompt path (its experts grouped)
    // unless the stack has a layer only the small path runs
    let grouped = moe_big_on() && spec.is_none() && !prompt_far && b > NMAX && !plan.layers.iter().any(small_only) && !dsa_past(&plan, pos0 + b);
    let moe = !grouped && plan.layers.iter().any(|l| l.moe.is_some() || small_only(l));
    if spec.is_some() && plan.layers.iter().any(|l| matches!(l.mix, Mix::Conv(_))) {
        decline("hybrid batch", "a verify window over a short convolution");
        return BatchGraphOutcome::Declined;
    }
    // the prompt path has no far field for an MLA layer
    if prompt_far && plan.layers.iter().zip(&sealed).any(|(l, &s)| s && matches!(&l.mix, Mix::Attn(a) if a.mla.is_some())) {
        decline("hybrid batch", "an MLA layer past a seal");
        return BatchGraphOutcome::Declined;
    }
    // CMF_HYB_MOE_CHUNKS=0: such a long prompt declines (the per-op path)
    let chunks_on = std::env::var("CMF_HYB_MOE_CHUNKS").as_deref() != Ok("0");
    if plan.turns.as_ref().is_some_and(|t| t.part.is_some() && t.tails.len() < t.pairs.len()) && (prompt_far || (b > NMAX && (spec.is_some() || int_rows() > NMAX))) {
        decline("hybrid batch", "the processor's part of a pair past the small path");
        return BatchGraphOutcome::Declined;
    }
    if moe && (prompt_far || (b > NMAX && (spec.is_some() || !chunks_on))) {
        decline("hybrid batch", "a routed FFN past a seal or in a long verify window");
        return BatchGraphOutcome::Declined;
    }
    if prompt_far {
        // a prompt chunk past a seal: the epoch's far field goes up when it
        // is new (its rows are this call's first position), and the layer's
        // exact mirror goes
        let moved = sealed.iter().enumerate().any(|(li, &s)| s && st.hyb.o1.get(&(kv_id, layer_base + li)).is_some_and(|d| d.epoch == o1_epoch && d.next_pos.is_some()));
        for (li, views) in o1.iter().enumerate() {
            let Some(views) = views else { continue };
            let key = (kv_id, layer_base + li);
            let at = st.hyb.o1.get(&key).filter(|d| d.epoch == o1_epoch).map(|d| d.next_pos);
            let rows = views.first().map_or(0, |v| v.sink_len + v.win_len + v.far_len);
            let res = match at {
                Some(Some(next)) if next != pos0 => Err(format!("far field: the card is at row {next}, the call at {pos0}")),
                Some(Some(_)) => Ok(()),
                _ if rows != pos0 => Err(format!("far field: the seal holds {rows} rows, the call is at {pos0}")),
                _ => o1_ensure(c, &mut st, key, views, o1_epoch, plan.hpk, nkv, hd),
            };
            if let Err(e) = res {
                decline("hybrid batch", &e);
                return if moved { BatchGraphOutcome::Failed } else { BatchGraphOutcome::Declined };
            }
            super::mirror_out(c, &mut st, key);
        }
    } else if any_sealed {
        for (li, &s) in sealed.iter().enumerate() {
            let at = st.hyb.o1.get(&(kv_id, layer_base + li)).and_then(|d| d.next_pos);
            if s && at != Some(pos0) {
                decline("hybrid batch", "a far field the card has not moved to this row");
                return BatchGraphOutcome::Declined;
            }
        }
    }
    let hint = st.kv_hint;
    let one = [(kv_id, pos0, b)];
    for &(id, pos, n) in if parts.is_empty() { &one[..] } else { &parts[..] } {
        if let Err((hard, e)) = admit(c, &mut st, &plan, layers, id, layer_base, pos, n, hint, &sealed) {
            decline("hybrid batch", &e);
            // of several nothing has moved: each goes on its own, and the one that cannot fails there
            return if hard && parts.is_empty() { BatchGraphOutcome::Failed } else { BatchGraphOutcome::Declined };
        }
    }
    let mut spec = spec;
    // `CMF_HYB_KT_ROWS=<rows>:<which>`: the kernel times of the which-th window of that many rows
    static WINDOWS_SEEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let kt = std::env::var("CMF_HYB_KT_ROWS")
        .ok()
        .and_then(|v| v.split_once(':').and_then(|(r, w)| Some((r.parse::<usize>().ok()?, w.parse::<usize>().ok()?))))
        .is_some_and(|(r, w)| r == b && WINDOWS_SEEN.fetch_add(1, Ordering::Relaxed) == w);
    if kt {
        KT_TOKEN.with(|k| k.set(true));
        super::kt_start();
    }
    let mut run = || -> Res<()> {
        if moe && b > NMAX {
            struct Direct;
            impl Drop for Direct {
                fn drop(&mut self) {
                    DIRECT.with(|d| d.set(false));
                }
            }
            if layer_major_on(&plan) {
                struct Span;
                impl Drop for Span {
                    fn drop(&mut self) {
                        SPAN.with(|s| s.set(None));
                    }
                }
                // the rows between layers on the card: the stream's and,
                // under mHC, the streams themselves
                let rw = plan.mhc.as_ref().map_or(0, |m| m.ns * hidden);
                let hs = st.scr(c, "hy_lm_h", b * hidden * 4)?;
                let rs = if rw > 0 { st.scr(c, "hy_lm_r", b * rw * 4)? } else { 0 };
                unsafe { cu::memcpy_htod_async(hs, &h[..], c.stream).map_err(derr)? };
                DIRECT.with(|d| d.set(true));
                let direct = Direct;
                let span = Span;
                for li in 0..plan.layers.len() {
                    SPAN.with(|s| s.set(Some((li, li + 1))));
                    let mut at = 0usize;
                    while at < b {
                        let n = NMAX.min(b - at);
                        unsafe {
                            cu::memcpy_dtod_async(plan.h.ptr, hs + (at * hidden * 4) as u64, n * hidden * 4, c.stream).map_err(derr)?;
                            if let (Some(mp), true) = (&plan.mhc, li > 0) {
                                cu::memcpy_dtod_async(mp.r.ptr, rs + (at * rw * 4) as u64, n * rw * 4, c.stream).map_err(derr)?;
                            }
                            let tab = plan_tab(&plan, positions[at..at + n].iter().copied());
                            if !tab.is_empty() {
                                cu::memcpy_htod_async(plan.tab.ptr, &tab, c.stream).map_err(derr)?;
                            }
                            dash_upload(&plan, layers, pos0, at, n)?;
                            vres_upload(c, &plan, layers, at, n)?;
                            engram_upload(c, &plan, layers, at, n)?;
                            run_small(c, &mut st, &plan, kv_id, layer_base, pos0 + at, n, false, false, cap, &sealed, &[])?;
                            hy4_cap_collect(c, n)?;
                            cu::memcpy_dtod_async(hs + (at * hidden * 4) as u64, plan.h.ptr, n * hidden * 4, c.stream).map_err(derr)?;
                            if let Some(mp) = &plan.mhc {
                                cu::memcpy_dtod_async(rs + (at * rw * 4) as u64, mp.r.ptr, n * rw * 4, c.stream).map_err(derr)?;
                            }
                        }
                        at += n;
                    }
                }
                drop(span);
                drop(direct);
                // the last chunk's rows stay in `plan.h` (the head's)
                if !defer {
                    unsafe { cu::memcpy_dtoh_async(&mut h[..], hs, c.stream).map_err(derr)? };
                }
                return c.sync();
            }
            DIRECT.with(|d| d.set(true));
            let direct = Direct;
            // a streamed stack's small path churning its slots (the stream's
            // count: most picks built) hands the rest of the prompt to the
            // prompt path, its layers staged (`stream_stageable`)
            let can_stage = moe_big_on()
                && spec.is_none()
                && !prompt_far
                && !dsa_past(&plan, pos0 + b)
                && plan.layers.iter().any(|l| l.moe.as_ref().is_some_and(|m| m.stream.is_some()));
            let mut at = 0usize;
            while at < b {
                let n = NMAX.min(b - at);
                unsafe {
                    cu::memcpy_htod_async(plan.h.ptr, &h[at * hidden..(at + n) * hidden], c.stream).map_err(derr)?;
                    let tab = plan_tab(&plan, positions[at..at + n].iter().copied());
                    if !tab.is_empty() {
                        cu::memcpy_htod_async(plan.tab.ptr, &tab, c.stream).map_err(derr)?;
                    }
                    dash_upload(&plan, layers, pos0, at, n)?;
                    vres_upload(c, &plan, layers, at, n)?;
                    engram_upload(c, &plan, layers, at, n)?;
                    run_small(c, &mut st, &plan, kv_id, layer_base, pos0 + at, n, false, false, cap, &sealed, &[])?;
                    hy4_cap_collect(c, n)?;
                    if !defer || can_stage {
                        cu::memcpy_dtoh_async(&mut h[at * hidden..(at + n) * hidden], plan.h.ptr, c.stream).map_err(derr)?;
                    }
                }
                at += n;
                if can_stage && at >= 2 * NMAX && b - at > 2 * NMAX && !plan.layers.iter().any(small_only) {
                    break;
                }
            }
            drop(direct);
            if at < b {
                c.sync()?;
                dash_upload(&plan, layers, pos0, at, b - at)?;
                let e0 = vres_rows(layers).map(|r| &r[at * hidden..b * hidden]);
                return unsafe { big(c, &mut st, &plan, kv_id, layer_base, &positions[at..], &mut h[at * hidden..], defer, &sealed, e0, (layers, at)) };
            }
            return c.sync();
        }
        // a card short of room (`PairSlot`): a long chunk through the prompt path while the head and the drafter are still
        // to come and its buffers fit in their place (RTX 3060, Muse Glimmer's q2tp: 340 rows a second), or in pieces
        let short = b > NMAX && !prompt_far && spec.is_none() && crate::gpu::tight_card();
        let ints = plan.turns.is_some() && int_rows() <= NMAX;
        let least = if ints { 2 * crate::gpu::TIGHT_CHUNK } else { crate::gpu::TIGHT_CHUNK };
        let mut piece = b;
        while short && piece > least && !big_fits(&st, &plan, piece, pos0 + b) {
            piece = (piece / 2).max(least);
        }
        // past them a window at a time through the integer tiles, layer by layer, so a pair that takes turns comes over the
        // bus once for the chunk (220 rows a second; the plan leaves room for `TIGHT_CHUNK` rows without these tiles)
        if short && ints && !big_fits(&st, &plan, piece, pos0 + b) {
            st.prompt_scratch_drop(c)?;
            struct Layerwise;
            impl Drop for Layerwise {
                fn drop(&mut self) {
                    DIRECT.with(|d| d.set(false));
                    HOLD.with(|d| d.set(false));
                    SPAN.with(|s| s.set(None));
                }
            }
            DIRECT.with(|d| d.set(true));
            let layerwise = Layerwise;
            let taps = tap_slots(c, &mut st, layers.len(), layer_base, hidden)?;
            let tl = taps.as_ref().map_or(&[][..], |t| &t.0[..]);
            let mut kept = vec![0f32; tl.len() * b * hidden];
            let hs = st.scr(c, "hy_lm_h", b * hidden * 4)?;
            unsafe { cu::memcpy_htod_async(hs, &h[..], c.stream).map_err(derr)? };
            for li in 0..plan.layers.len() {
                SPAN.with(|s| s.set(Some((li, li + 1))));
                let tap = tl.iter().position(|t| t.0 == li);
                let trace = QTrace::new(&plan.layers[li], layer_base + li, pos0, b)?;
                for at in (0..b).step_by(NMAX) {
                    let n = NMAX.min(b - at);
                    HOLD.with(|d| d.set(at + n < b));
                    let rows = hs + (at * hidden * 4) as u64;
                    unsafe {
                        cu::memcpy_dtod_async(plan.h.ptr, rows, n * hidden * 4, c.stream).map_err(derr)?;
                        let tab = plan_tab(&plan, positions[at..at + n].iter().copied());
                        if !tab.is_empty() {
                            cu::memcpy_htod_async(plan.tab.ptr, &tab, c.stream).map_err(derr)?;
                        }
                        let tl = tap.map_or(&[][..], |s| &tl[s..s + 1]);
                        run_small(c, &mut st, &plan, kv_id, layer_base, pos0 + at, n, false, false, cap, &sealed, tl)?;
                        if let Some(t) = &trace {
                            t.note(c, plan.qg.ptr, pos0 + at, n)?;
                        }
                        if let Some(s) = tap {
                            kept[(s * b + at) * hidden..][..n * hidden].copy_from_slice(&taps_read(c, tl, n, hidden)?);
                        }
                        cu::memcpy_dtod_async(rows, plan.h.ptr, n * hidden * 4, c.stream).map_err(derr)?;
                    }
                }
                if let Some(t) = trace {
                    t.done();
                }
            }
            drop(layerwise);
            if !defer {
                unsafe { cu::memcpy_dtoh_async(&mut h[..], hs, c.stream).map_err(derr)? };
            }
            if taps.is_some() {
                super::taps_put(kept);
            }
            return c.sync();
        }
        if b <= NMAX && !prompt_far {
            unsafe {
                cu::memcpy_htod_async(plan.h.ptr, h, c.stream).map_err(derr)?;
                let tab = if tree.is_empty() { plan_tab(&plan, positions.iter().copied()) } else { plan_tab(&plan, tree.iter().map(|t| pos0 + t.1 as usize)) };
                if !tab.is_empty() {
                    cu::memcpy_htod_async(plan.tab.ptr, &tab, c.stream).map_err(derr)?;
                }
                TREE.with(|t| *t.borrow_mut() = tree.clone());
                PARTS.with(|t| *t.borrow_mut() = parts.clone());
                let taps = tap_slots(c, &mut st, layers.len(), layer_base, hidden)?;
                let tl = taps.as_ref().map_or(&[][..], |t| &t.0[..]);
                dash_upload(&plan, layers, pos0, 0, b)?;
                vres_upload(c, &plan, layers, 0, b)?;
                engram_upload(c, &plan, layers, 0, b)?;
                let rows = run_small(c, &mut st, &plan, kv_id, layer_base, pos0, b, spec.is_some(), spec.is_some(), cap, &sealed, tl)?;
                hy4_cap_collect(c, b)?;
                if taps.is_some() {
                    super::taps_put(taps_read(c, tl, b, hidden)?);
                }
                // a greedy verify the pipeline armed: each row's argmax on
                // the card, the ids back instead of the logits
                let pick = spec.is_some() && super::verify_argmax_armed();
                if pick {
                    let ids_b = st.scr(c, "hy_vids", NMAX * 4)?;
                    let (rows_i, zero_i) = (rows as i32, 0i32);
                    c.launch(plan.fx.argmax, (b as u32, 1), 1024, 0, kargs!(plan.logits.ptr, rows_i, rows_i, ids_b, zero_i))?;
                    let mut ids = vec![0i32; b];
                    cu::memcpy_dtoh_async(ids.as_mut_slice(), ids_b, c.stream).map_err(derr)?;
                    c.sync()?;
                    super::verify_argmax_put(ids.iter().map(|&t| t as u32).collect());
                } else if let Some(sp) = spec.as_mut() {
                    sp.logits_out.resize(b * rows, 0.0);
                    cu::memcpy_dtoh_async(sp.logits_out.as_mut_slice(), plan.logits.ptr, c.stream).map_err(derr)?;
                }
                if !defer || spec.is_some() {
                    cu::memcpy_dtoh_async(h, plan.h.ptr, c.stream).map_err(derr)?;
                } else {
                    // nothing comes back: the stream runs on
                    return Ok(());
                }
            }
            c.sync()
        } else {
            if prompt_far && b > SEAL_ROWS {
                // past a seal the far field's mirror has room for SEAL_ROWS rows
                // after its near ones: the chunk in pieces of that many
                let mut at = 0usize;
                while at < b {
                    let n = SEAL_ROWS.min(b - at);
                    let last = at + n == b;
                    let e0 = vres_rows(layers).map(|r| &r[at * hidden..(at + n) * hidden]);
                    unsafe { big(c, &mut st, &plan, kv_id, layer_base, &positions[at..at + n], &mut h[at * hidden..(at + n) * hidden], defer && last, &sealed, e0, (layers, at))? };
                    at += n;
                }
                return Ok(());
            }
            if short && piece < b {
                let mut kept: Vec<f32> = Vec::new();
                for at in (0..b).step_by(piece) {
                    let n = piece.min(b - at);
                    dash_upload(&plan, layers, pos0, at, n)?;
                    let e0 = vres_rows(layers).map(|r| &r[at * hidden..(at + n) * hidden]);
                    unsafe { big(c, &mut st, &plan, kv_id, layer_base, &positions[at..at + n], &mut h[at * hidden..(at + n) * hidden], defer, &sealed, e0, (layers, at))? };
                    if let Some(t) = super::taps_got() {
                        // [layer][row][hidden], the chunks' rows side by side
                        kept.resize(t.len() / n * b, 0.0);
                        for (all, part) in kept.chunks_exact_mut(b * hidden).zip(t.chunks_exact(n * hidden)) {
                            all[at * hidden..][..n * hidden].copy_from_slice(part);
                        }
                    }
                }
                if !kept.is_empty() {
                    super::taps_put(kept);
                }
                return Ok(());
            }
            dash_upload(&plan, layers, pos0, 0, b)?;
            let e0 = vres_rows(layers).map(|r| &r[..b * hidden]);
            unsafe { big(c, &mut st, &plan, kv_id, layer_base, positions, h, defer, &sealed, e0, (layers, 0)) }
        }
    };
    let res = run();
    if kt {
        super::kt_stop();
        KT_TOKEN.with(|k| k.set(false));
    }
    match res {
        Ok(()) => {
            if let Some(lr) = layers_run {
                *lr = layers.len();
            }
            super::BATCH_ROWS.fetch_add(b as u64, Ordering::Relaxed);
            super::BATCH_NS.fetch_add(t_all.elapsed().as_nanos() as u64, Ordering::Relaxed);
            BatchGraphOutcome::Completed
        }
        Err(e) => {
            tracing::error!("cuda hybrid batch graph failed: {e}");
            let _ = c.sync();
            BatchGraphOutcome::Failed
        }
    }
}

/// A sealed layer's far sums on the card (`kv_cache`'s seal without the
/// host's replay): `hy_far_insert_n` over the far rows a tile at a time, the
/// running maxima, masses and numerators staying on the card between tiles.
/// Row r of group g is `ks[g][r * stride..][..hd]`: `stride` is `hd` for a
/// group's own rows, the whole row's width for rows that hold every KV head
/// (Dory's, `ks[g]` then starting at the group's first value). `mir` (sequence, layer): the card still holds those very
/// rows, f16 from row 0, and gathers them itself.
#[allow(clippy::too_many_arguments)]
pub(super) fn far_sums(c: &Ctx, nkv: usize, hpk: usize, hd: usize, m: usize, scale: f32, qt: &[f32], idx: &[u32], ks: &[&[f32]], vs: &[&[f32]], stride: usize, mir: Option<(u64, usize)>) -> Res<(Vec<f32>, Vec<f32>)> {
    let nh = nkv * hpk;
    let n = idx.len();
    let top = idx.iter().max().map_or(0, |&r| r as usize + 1);
    if m == 0 || m > 64 || stride < hd || ks.len() != nkv || vs.len() != nkv || qt.len() != nh * m * hd || ks.iter().chain(vs).any(|x| top > 0 && x.len() < (top - 1) * stride + hd) {
        return Err("far sums: unexpected geometry".into());
    }
    let t0 = std::time::Instant::now();
    let mut st = c.st.lock().unwrap();
    c.current()?;
    let fx = match st.hyb.funcs.get(&(hpk, hd)) {
        Some(f) => f.clone(),
        None => {
            let f = Arc::new(load_funcs(c, hpk, hd)?);
            st.hyb.funcs.insert((hpk, hd), f.clone());
            f
        }
    };
    let mut mz0 = vec![0f32; nh * 2 * m];
    for h in 0..nh {
        mz0[h * 2 * m..h * 2 * m + m].fill(f32::NEG_INFINITY);
    }
    let qtb = Buf::from_slice(qt)?;
    let mzb = Buf::from_slice(&mz0)?;
    let thb = Buf::new(nh * m * hd * 4)?;
    unsafe { cu::memset_d8_async(thb.ptr, 0, nh * m * hd * 4, c.stream).map_err(derr)? };
    // a tile of rows [row][kv head][hd] in f16, as the far field's mirror keeps them
    const TILE: usize = 8192;
    let tile = TILE.min(n.max(1));
    let row = nkv * hd;
    let kb = st.scr(c, "fs_k", tile * row * 2)?;
    let vb = st.scr(c, "fs_v", tile * row * 2)?;
    let held = mir.and_then(|at| {
        let m = st.kv.get(&at)?;
        let fits = m.window == 0 && m.base == 0 && m.stored >= top && m.row * 2 == row && st.hyb.half.contains(&at);
        fits.then(|| (m.kptr(), m.vptr()))
    });
    let idxb = if held.is_some() { Some(Buf::from_slice(idx)?) } else { None };
    // two host tiles: one fills on the threads while the card sums the other
    let host = if held.is_some() { 0 } else { tile * row };
    let mut hk = [vec![0u16; host], vec![0u16; host]];
    let mut hv = [vec![0u16; host], vec![0u16; host]];
    let h16 = cortiq_core::quant::f32_to_f16;
    let threads = std::thread::available_parallelism().map_or(4, |p| p.get()).clamp(1, 16);
    let mut r0 = 0usize;
    let mut slot = 0usize;
    while r0 < n {
        let nr = tile.min(n - r0);
        let (m_i, nkv_i, zero_i, w_i, e_i) = (m as i32, nkv as i32, 0i32, nr as i32, nr as i32);
        let warps = nh * m;
        if let (Some((kp, vp)), Some(ib)) = (held, &idxb) {
            let (at, words) = (ib.ptr + (r0 * 4) as u64, (row / 2) as i32);
            unsafe {
                c.launch(fx.far_gather, (nr as u32, 1), 256, 0, kargs!(kp, vp, at, kb, vb, words))?;
                c.launch(fx.far_insert_n, ((warps * 32).div_ceil(256) as u32, 1), 256, 0, kargs!(kb, vb, qtb.ptr, mzb.ptr, thb.ptr, m_i, nkv_i, scale, zero_i, w_i, zero_i, e_i))?;
            }
            r0 += nr;
            continue;
        }
        let (kh, vh) = (&mut hk[slot], &mut hv[slot]);
        let per = nr.div_ceil(threads).max(1);
        std::thread::scope(|sc| {
            for (ti, (kc, vc)) in kh[..nr * row].chunks_mut(per * row).zip(vh[..nr * row].chunks_mut(per * row)).enumerate() {
                sc.spawn(move || {
                    for (j, (kd, vd)) in kc.chunks_mut(row).zip(vc.chunks_mut(row)).enumerate() {
                        let at = idx[r0 + ti * per + j] as usize * stride;
                        for g in 0..nkv {
                            let (ksrc, vsrc) = (&ks[g][at..at + hd], &vs[g][at..at + hd]);
                            for d in 0..hd {
                                kd[g * hd + d] = h16(ksrc[d]);
                                vd[g * hd + d] = h16(vsrc[d]);
                            }
                        }
                    }
                });
            }
        });
        unsafe {
            // stream order: this tile's copy waits for the last tile's sums
            cu::memcpy_htod_async(kb, &kh[..nr * row], c.stream).map_err(derr)?;
            cu::memcpy_htod_async(vb, &vh[..nr * row], c.stream).map_err(derr)?;
            c.launch(fx.far_insert_n, ((warps * 32).div_ceil(256) as u32, 1), 256, 0, kargs!(kb, vb, qtb.ptr, mzb.ptr, thb.ptr, m_i, nkv_i, scale, zero_i, w_i, zero_i, e_i))?;
        }
        r0 += nr;
        slot ^= 1;
        if slot == 0 {
            // both host tiles are queued: the older must be on the card before it is written again
            c.sync()?;
        }
    }
    let mut mz = vec![0f32; nh * 2 * m];
    let mut th = vec![0f32; nh * m * hd];
    unsafe {
        cu::memcpy_dtoh_async(mz.as_mut_slice(), mzb.ptr, c.stream).map_err(derr)?;
        cu::memcpy_dtoh_async(th.as_mut_slice(), thb.ptr, c.stream).map_err(derr)?;
    }
    c.sync()?;
    if debug() {
        eprintln!("cuda hybrid: far sums of {n} rows x {nkv} groups on the card in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    }
    Ok((mz, th))
}

/// The attention a sealed layer's last prompt rows give the rows before them, added to `look`: the seal keeps exact what the
/// question looks at (SnapKV's observation, arXiv 2404.14469, for one set of rows over every layer). `qg` holds the call's
/// rotated queries by KV head, `kp` the mirror's f16 keys. Two passes, a tile of keys at a time: the sums, then the shares.
unsafe fn look_rows(c: &Ctx, st: &mut State, fx: &HFuncs, look: &super::Look, (qg, kp): (u64, u64), (nh, nkv, hd): (usize, usize, usize), pos0: usize, b: usize, scale: f32) -> Res<()> {
    const TILE: usize = 16384;
    const CUT: f32 = 0.01;
    let (b0, keys, hpk) = (look.from.saturating_sub(pos0), look.from, nh / nkv);
    let (nq, tile) = ((b - b0) * hpk, TILE.min(keys));
    let q16 = st.scr(c, "look_q", nq * hd * 2)?;
    let s = st.scr(c, "look_s", nq * tile * 4)?;
    let mz = st.scr(c, "look_mz", nq * 8)?;
    let floats = (nq * hd) as i32;
    for g in 0..nkv {
        unsafe { c.launch(fx.look_q, ((nq * hd).div_ceil(256) as u32, 1), 256, 0, kargs!(qg + (((g * b + b0) * hpk * hd) * 4) as u64, q16, floats))? };
        for add in [false, true] {
            for r0 in (0..keys).step_by(tile) {
                let t = tile.min(keys - r0);
                let (t_i, first_i) = (t as i32, (r0 == 0) as i32);
                unsafe {
                    if !add || keys > tile {
                        c.gemm(true, false, t, nq, hd, scale, kp + ((r0 * nkv + g) * hd * 2) as u64, nkv * hd, q16, hd, 0.0, s, t, Gemm::Half)?;
                    }
                    if add {
                        c.launch(fx.look_add, (nq as u32, 1), 256, 0, kargs!(s, mz, look.buf.ptr + (r0 * 4) as u64, t_i, CUT))?;
                    } else {
                        c.launch(fx.look_sum, (nq as u32, 1), 256, 0, kargs!(s, mz, t_i, first_i))?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// `CMF_CUDA_MEM=1`: what the card holds, on stderr, after `what`.
pub(super) fn mem_report(c: &Ctx, st: &State, what: &str) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("CMF_CUDA_MEM").as_deref() == Ok("1")) {
        return;
    }
    let mb = |b: u64| b as f64 / (1u64 << 20) as f64;
    let (free, total) = cu::mem_get_info().unwrap_or((0, 0));
    let scratch: u64 = st.scratch.values().map(|b| b.bytes as u64).sum();
    let mut big: Vec<(&str, usize)> = st.scratch.iter().map(|(k, b)| (*k, b.bytes)).collect();
    big.sort_by_key(|x| std::cmp::Reverse(x.1));
    let gdn: u64 = st
        .hyb
        .gdn
        .values()
        .map(|g| {
            let snap = g.snap.as_ref().map_or(0, |s| s.1.bytes + s.2.bytes);
            (g.s.bytes + g.ring.bytes + g.t_qkv.bytes + g.t_cq.bytes + g.t_gb.bytes + g.s_save.bytes + g.ring_save.bytes + snap) as u64
        })
        .sum();
    let o1: u64 = st.hyb.o1.values().map(|d| d.bytes).sum();
    let mirrors: Vec<(usize, usize)> = st.kv.values().map(|m| (m.cap, m.stored - m.base)).collect();
    let mcap: usize = mirrors.iter().map(|m| m.0).max().unwrap_or(0);
    eprintln!(
        "cuda mem after {what}: used {:.0} of {:.0} MiB; weights {:.0}, K/V {:.0} (far fields {:.0}, {} mirrors of up to {mcap} rows), GDN states {:.0} in {}, scratch {:.0} (largest {}), graphs {}",
        mb((total - free) as u64),
        mb(total as u64),
        mb(c.resident.load(Ordering::Relaxed)),
        mb(c.kv_bytes.load(Ordering::Relaxed)),
        mb(o1),
        mirrors.len(),
        mb(gdn),
        st.hyb.gdn.len(),
        mb(scratch),
        big.iter().take(6).map(|(k, b)| format!("{k} {:.0}", mb(*b as u64))).collect::<Vec<_>>().join(", "),
        st.hyb.graphs.len()
    );
}

/// The prompt path: a chunk of `b > NMAX` rows on cuBLAS.
#[allow(clippy::too_many_arguments)]
/// A prompt chunk's routed FFN, its experts grouped (see `hy_moe_group`):
/// the normed rows in f32, the router and the shared gate as f32 GEMMs,
/// every row's picks, the (row, pick) entries sorted by expert and laid out
/// as input planes, a tensor-core launch over every expert's gate/up and one
/// over its down, the mixture (and `dsh`, the shared expert's rows) added to
/// `into` (h, or under mHC the zeroed product the merge takes).
#[allow(clippy::too_many_arguments)]
unsafe fn moe_grouped(c: &Ctx, st: &mut State, plan: &HPlan, fx: &HFuncs, m: &MoeL, bh: u64, into: u64, dsh: u64, b: usize, hidden: usize, eps: f32, gemma_i: i32, norm: u64, layer: usize, lat: Option<(u64, usize)>) -> Res<()> {
    let (e, k, inter) = (m.e, m.k, m.inter);
    if e > 1024 || k > 64 || inter % 32 != 0 {
        return Err(format!("a grouped routed FFN of {e} experts, top {k}, width {inter}"));
    }
    let nk = b * k;
    let rmax = moe_rmax();
    let jmax = e + nk.div_ceil(rmax);
    let (nul, zero_i, hid_i) = (0u64, 0i32, hidden as i32);
    // latent experts (Hy4-flash) read and write rows of their own width
    let ehid = lat.map_or(hidden, |l| l.1);
    let eh_i = ehid as i32;
    let use_wmma = moe_wmma_on() && c.is_volta() && rmax == 32 && matches!(m.kd.0, Some(0 | 4)) && matches!(m.kd.1, Some(0 | 4));
    let use_peers = !plan.peer_exec.is_empty() && m.stream.is_none() && peer_exec_on();
    let x32 = st.scr(c, "hb_mx32", b * hidden * 4)?;
    let logits = st.scr(c, "hb_mlog", b * e * 4)?;
    let sg = if m.sgw.is_some() { st.scr(c, "hb_msg", b * 4)? } else { 0 };
    let pidx = st.scr(c, "hb_mpidx", nk * 4)?;
    let pwt = st.scr(c, "hb_mpwt", nk * 4)?;
    let pos = st.scr(c, "hb_mpos", nk * 4)?;
    let src = st.scr(c, "hb_msrc", nk * 4)?;
    let xg0 = st.scr(c, "hb_mxg0", nk * ehid * 2)?;
    let xg1 = if use_wmma { 0 } else { st.scr(c, "hb_mxg1", nk * ehid * 2)? };
    let xg_sc = if use_wmma { st.scr(c, "hb_mxgsc", (nk * ehid / 32).max(1) * 4)? } else { 0 };
    let qq0 = st.scr(c, "hb_mqq0", nk * inter * 2)?;
    let qq1 = st.scr(c, "hb_mqq1", nk * inter * 2)?;
    let qq_f32 = if use_wmma { st.scr(c, "hb_mqqf", nk * inter * 4)? } else { 0 };
    let qq_h1 = if use_wmma { st.scr(c, "hb_mqqh", nk * inter * 2)? } else { 0 };
    let qq_sc = if use_wmma { st.scr(c, "hb_mqqsc", (nk * inter / 32).max(1) * 4)? } else { 0 };
    let ys = st.scr(c, "hb_mys", nk * ehid * 4)?;
    let gu_a = st.scr(c, "hb_mgua", jmax * std::mem::size_of::<HyJob>())?;
    let dn_a = st.scr(c, "hb_mdna", jmax * std::mem::size_of::<HyJob>())?;
    let (c0_gu_a, c0_dn_a) = if use_wmma || use_peers {
        (st.scr(c, "hb_mc0gu", jmax * std::mem::size_of::<HyJob>())?, st.scr(c, "hb_mc0dn", jmax * std::mem::size_of::<HyJob>())?)
    } else {
        (0, 0)
    };
    let (gi, tb) = if use_wmma { (0usize, 1u32) } else if rmax == 64 { (1usize, 1u32) } else { (0, 2) };
    let (bpg, bpd) = (m.bpj_gu.div_ceil(tb), m.bpj_dn.div_ceil(tb));
    let (n_i, e_i, k_i, nk_i, rmax_i, jmax_i, inter_i) = (b as i32, e as i32, k as i32, nk as i32, rmax as i32, jmax as i32, inter as i32);
    let (bg_i, bd_i) = (bpg as i32, bpd as i32);
    let bias = m.bias.as_ref().map_or(0, |x| x.ptr);
    unsafe {
        c.launch(fx.rmsnorm, (b as u32, 1), 256, 0, kargs!(bh, norm, x32, hid_i, eps, gemma_i, zero_i, nul, nul, nul, zero_i))?;
        c.gemm(true, false, e, b, hidden, 1.0, m.router.w.ptr, hidden, x32, hidden, 0.0, logits, e, Gemm::F32)?;
        if let Some(g) = &m.sgw {
            c.gemm(true, false, 1, b, hidden, 1.0, g.w.ptr, hidden, x32, hidden, 0.0, sg, 1, Gemm::F32)?;
        }
        c.launch(fx.moe_topk, (b.div_ceil(8) as u32, 1), 256, 0, kargs!(logits, bias, n_i, e_i, k_i, m.flags, m.route_scale, pidx, pwt))?;
        // a calibration capture of this layer (`gpu::moe_tap_begin`): the chunk's
        // normed rows, each row's experts and their weights
        if MOE_TAP.with(|t| t.borrow().as_ref().is_some_and(|t| (t.0..t.1).contains(&layer))) {
            let (mut x, mut pk, mut pw) = (vec![0f32; b * hidden], vec![0i32; nk], vec![0f32; nk]);
            c.sync()?;
            cu::memcpy_dtoh_sync(&mut x, x32).map_err(derr)?;
            cu::memcpy_dtoh_sync(&mut pk, pidx).map_err(derr)?;
            cu::memcpy_dtoh_sync(&mut pw, pwt).map_err(derr)?;
            MOE_TAP.with(|t| {
                if let Some(t) = t.borrow_mut().as_mut() {
                    t.2.push((layer, x, pk, pw));
                }
            });
        }
        // a streamed layer: the chunk's picked experts in the stream's slots
        // before the grouping reads their jobs (each built once a chunk)
        if m.stream.is_some() {
            let mut picks = vec![0i32; nk];
            cu::memcpy_dtoh_async(&mut picks, pidx, c.stream).map_err(derr)?;
            c.sync()?;
            // the picked experts, the last rows' first: what the tokens after
            // the chunk route to next (the order the slots are kept in)
            let mut seen = std::collections::HashSet::new();
            let mut uniq: Vec<(usize, usize)> = Vec::new();
            for r in (0..b).rev() {
                for &e in &picks[r * k..(r + 1) * k] {
                    if e >= 0 && seen.insert(e as usize) {
                        uniq.push((e as usize, r));
                    }
                }
            }
            stream_stage(c, fx, m, &uniq)?;
        }
        c.launch(
            fx.moe_group,
            (1, 1),
            1024,
            0,
            kargs!(pidx, nk_i, k_i, e_i, rmax_i, jmax_i, m.gu_t.ptr, m.dn_t.ptr, gu_a, dn_a, pos, src, qq0, qq1, eh_i, inter_i, ys, bg_i, bd_i),
        )?;
        let xe = lat.map_or(x32, |l| l.0);
        if use_wmma && !use_peers {
            let warps = nk * (ehid / 32);
            c.launch(fx.moe_gather_h1, (warps.div_ceil(8) as u32, 1), 256, 0, kargs!(xe, src, nk_i, eh_i, xg0, xg_sc))?;
        } else if !use_wmma {
            let tot = (nk * ehid) as u64;
            c.launch(fx.moe_gather, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(xe, src, nk_i, eh_i, xg0, xg1, xg1))?;
        }
        if use_peers {
            let (c0_lo, c0_hi) = plan.c0_arena;
            let f32_gu = use_wmma as i32;
            let (c0_q0, c0_q1) = if use_wmma { (qq_f32, 0u64) } else { (0u64, 0u64) };
            let ev_go = plan.peer_exec[0].ev_go;
            // Ensure each peer's grouped scratch is big enough.
            let mut p_ptrs = Vec::with_capacity(plan.peer_exec.len());
            for pe in plan.peer_exec.iter() {
                let mut pg = pe.grouped.lock().unwrap();
                {
                    let _on = super::CardGuard::enter(pe.pc);
                    pg.ensure(jmax, b, nk, ehid, inter, use_wmma)?;
                }
                p_ptrs.push((pg.gu_a, pg.dn_a, pg.xe, pg.src, pg.xg0, pg.xg_sc, pg.qq0, pg.qq1, pg.qq_h1, pg.qq_sc));
                drop(pg);
            }
            let n_cards = 1 + plan.peer_exec.len();
            if n_cards <= 8 {
                let mut pack = HyFilterPack::default();
                pack.c[0] = HyFilterCard { dst_gu: c0_gu_a, dst_dn: c0_dn_a, arena_lo: c0_lo, arena_hi: c0_hi, qq0_new: c0_q0, qq1_new: c0_q1, dst_cnt: 0 };
                for (pi, pe) in plan.peer_exec.iter().enumerate() {
                    let pt = p_ptrs[pi];
                    pack.c[pi + 1] = HyFilterCard { dst_gu: pt.0, dst_dn: pt.1, arena_lo: pe.arena_lo, arena_hi: pe.arena_hi, qq0_new: pt.6, qq1_new: pt.7, dst_cnt: 0 };
                }
                c.launch(fx.moe_filter_jobs_n, (n_cards as u32, 1), 256, 0, kargs!(gu_a, dn_a, pack, jmax_i, qq0, qq1, f32_gu))?;
            } else {
                c.launch(fx.moe_filter_jobs, (1, 1), 256, 0, kargs!(gu_a, dn_a, c0_gu_a, c0_dn_a, jmax_i, c0_lo, c0_hi, qq0, qq1, c0_q0, c0_q1, f32_gu))?;
                for (pe, pt) in plan.peer_exec.iter().zip(&p_ptrs) {
                    c.launch(fx.moe_filter_jobs, (1, 1), 256, 0, kargs!(gu_a, dn_a, pt.0, pt.1, jmax_i, pe.arena_lo, pe.arena_hi, qq0, qq1, pt.6, pt.7, f32_gu))?;
                }
            }
            c.record_event(ev_go)?;
            for (pe, &(p_gu, p_dn, p_xe, p_src, p_xg0, p_xgsc, p_q0, p_q1, p_h1, p_sc)) in plan.peer_exec.iter().zip(&p_ptrs) {
                pe.pc.current()?;
                pe.pc.wait_event(ev_go)?;
                if use_wmma {
                    pe.pc.copy_from(p_xe, c, xe, b * ehid * 4)?;
                    pe.pc.copy_from(p_src, c, src, nk * 4)?;
                    pe.pc.launch(pe.fx.moe_gather_h1_jobs, (jmax as u32, 1), 256, 0, kargs!(p_gu, jmax_i, p_xe, p_src, p_xg0, p_xgsc, eh_i))?;
                    pe.pc.launch(pe.fx.q24_wmma_g, (jmax as u32 * bpg, 1), 256, 0, kargs!(p_gu, jmax_i, p_xg0, p_xgsc, eh_i, rmax_i, eh_i, bg_i))?;
                    pe.pc.launch(pe.fx.f32_to_h1_jobs, (jmax as u32, 1), 256, 0, kargs!(p_dn, jmax_i, p_q0, p_h1, p_sc, inter_i))?;
                    pe.pc.launch(pe.fx.q24_wmma_g, (jmax as u32 * bpd, 1), 256, 0, kargs!(p_dn, jmax_i, p_h1, p_sc, inter_i, rmax_i, inter_i, bd_i))?;
                } else {
                    let f = pe.fx.mmp_g[gi];
                    pe.pc.launch(f, (jmax as u32 * bpg, 1), 32 * 8, 0, kargs!(p_gu, jmax_i, xg0, xg1, xg1, eh_i, rmax_i, eh_i))?;
                    pe.pc.launch(f, (jmax as u32 * bpd, 1), 32 * 8, 0, kargs!(p_dn, jmax_i, p_q0, p_q1, p_q1, inter_i, rmax_i, inter_i))?;
                }
                pe.pc.record_event(pe.ev_done)?;
            }
            c.current()?;
            if c0_lo < c0_hi {
                if use_wmma {
                    c.launch(fx.moe_gather_h1_jobs, (jmax as u32, 1), 256, 0, kargs!(c0_gu_a, jmax_i, xe, src, xg0, xg_sc, eh_i))?;
                    c.launch(fx.q24_wmma_g, (jmax as u32 * bpg, 1), 256, 0, kargs!(c0_gu_a, jmax_i, xg0, xg_sc, eh_i, rmax_i, eh_i, bg_i))?;
                    c.launch(fx.f32_to_h1_jobs, (jmax as u32, 1), 256, 0, kargs!(c0_dn_a, jmax_i, qq_f32, qq_h1, qq_sc, inter_i))?;
                    c.launch(fx.q24_wmma_g, (jmax as u32 * bpd, 1), 256, 0, kargs!(c0_dn_a, jmax_i, qq_h1, qq_sc, inter_i, rmax_i, inter_i, bd_i))?;
                } else {
                    let f = fx.mmp_g[gi];
                    c.launch(f, (jmax as u32 * bpg, 1), 32 * 8, 0, kargs!(c0_gu_a, jmax_i, xg0, xg1, xg1, eh_i, rmax_i, eh_i))?;
                    c.launch(f, (jmax as u32 * bpd, 1), 32 * 8, 0, kargs!(c0_dn_a, jmax_i, qq0, qq1, qq1, inter_i, rmax_i, inter_i))?;
                }
            }
            for pe in plan.peer_exec.iter() {
                c.wait_event(pe.ev_done)?;
            }
        } else if use_wmma {
            let (lo0, hi0, one_i) = (0u64, u64::MAX, 1i32);
            c.launch(fx.moe_filter_jobs, (1, 1), 256, 0, kargs!(gu_a, dn_a, c0_gu_a, c0_dn_a, jmax_i, lo0, hi0, qq0, qq1, qq_f32, nul, one_i))?;
            c.launch(fx.q24_wmma_g, (jmax as u32 * bpg, 1), 256, 0, kargs!(c0_gu_a, jmax_i, xg0, xg_sc, eh_i, rmax_i, eh_i, bg_i))?;
            c.launch(fx.f32_to_h1_jobs, (jmax as u32, 1), 256, 0, kargs!(c0_dn_a, jmax_i, qq_f32, qq_h1, qq_sc, inter_i))?;
            c.launch(fx.q24_wmma_g, (jmax as u32 * bpd, 1), 256, 0, kargs!(c0_dn_a, jmax_i, qq_h1, qq_sc, inter_i, rmax_i, inter_i, bd_i))?;
        } else {
            let f = fx.mmp_g[gi];
            c.launch(f, (jmax as u32 * bpg, 1), 32 * 8, 0, kargs!(gu_a, jmax_i, xg0, xg1, xg1, eh_i, rmax_i, eh_i))?;
            c.launch(f, (jmax as u32 * bpd, 1), 32 * 8, 0, kargs!(dn_a, jmax_i, qq0, qq1, qq1, inter_i, rmax_i, inter_i))?;
        }
        let gated_i = (m.gated && sg != 0) as i32;
        c.launch(fx.moe_gcombine, (ehid.div_ceil(256) as u32, b as u32), 256, 0, kargs!(into, ys, pos, pwt, dsh, sg, gated_i, n_i, k_i, eh_i))?;
    }
    Ok(())
}

/// The prompt path's residual add of a product `y` [b][hidden] under a
/// sandwich norm `w` (Gemma): h += rmsnorm(y) * w, a block a row.
unsafe fn sandwich_rows(c: &Ctx, plan: &HPlan, w: &Buf, h: u64, y: u64, b: usize) -> Res<()> {
    let (hi, gi) = (plan.hidden as i32, plan.gemma as i32);
    unsafe { c.launch(plan.fx.norm_add, (b as u32, 1), 256, 0, kargs!(h, y, w.ptr, hi, plan.eps, gi)) }
}

/// The prompt path's DSA rows of a layer (`dsa_past` keeps it under
/// `topk`): the indexer's caches at the chunk's positions and the pools it
/// completes, `NMAX` rows at a time through the small path's kernels — the
/// layer input `bh` normed into the plan's planes, the `[key | gate |
/// weights]` set over them, `hy_dsa_put` over those and the chunk's latent
/// rows `kva` (`st_w` wide), as the small path writes them.
#[allow(clippy::too_many_arguments)]
unsafe fn dsa_rows(c: &Ctx, plan: &HPlan, pl: &HLayer, ds: &DsaL, ml: &MlaL, st: &mut State, key: (u64, usize), kva: u64, st_w: usize, bh: u64, pos0: usize, b: usize) -> Res<()> {
    let db = plan.dsa.as_ref().ok_or("a DSA layer without the plan's DSA rows")?;
    if plan.prism.is_some() {
        return Err("DSA rows on the prompt path of a Prism file".into());
    }
    let s = st.hyb.dsa.get_mut(&key).ok_or("DSA caches missing")?;
    if s.next_pos != pos0 && pos0 != 0 {
        return Err(format!("DSA state of layer {} is at row {}, the chunk at {pos0}", key.1, s.next_pos));
    }
    s.next_pos = pos0 + b;
    let (lat, ikc, gtc, pooled) = (s.lat.ptr, s.ikc.ptr, s.gtc.ptr, s.pooled.ptr);
    let fx = &plan.fx;
    let hidden = plan.hidden;
    let planes = Planes { p0: plan.pp[0].ptr, p1: plan.pp[1].ptr, p2: plan.pp[2].ptr, stride: plan.pstride };
    let (hid_i, eps, gemma_i, ps_i) = (hidden as i32, plan.eps, plan.gemma as i32, plan.pstride as i32);
    let (st_i, lora_i, xs_i, id_i, kp_i) = (st_w as i32, ml.lora as i32, db.xstride as i32, ds.id as i32, ds.kp as i32);
    let mut at = 0usize;
    while at < b {
        let n = NMAX.min(b - at);
        let pos = pos0 + at;
        let pos_i = pos as i32;
        unsafe {
            c.launch(
                fx.rmsnorm2,
                (hidden.div_ceil(1024) as u32, n as u32),
                256,
                0,
                kargs!(bh + (at * hidden * 4) as u64, pl.in_norm.ptr, plan.xn.ptr, hid_i, eps, gemma_i, planes.p0, planes.p1, planes.p2, ps_i),
            )?;
            ds.ms_x.as_ref().ok_or("an indexer without its input rows")?.run(c, fx, &planes, hidden, n)?;
            c.launch(
                fx.dsa_put,
                (n as u32, 1),
                256,
                0,
                kargs!(kva + (at * st_w * 4) as u64, st_i, ml.kv_a_norm.ptr, lora_i, eps, db.xk.ptr, xs_i, ds.k_norm.ptr, ds.k_bias.ptr, id_i, lat, ikc, gtc, pos_i),
            )?;
            let (p0, p1) = (pos / ds.kp, (pos + n) / ds.kp);
            if p1 > p0 {
                let (p0_i, np_i) = (p0 as i32, (p1 - p0) as i32);
                c.launch(fx.dsa_pool, (((p1 - p0) * ds.id).div_ceil(256) as u32, 1), 256, 0, kargs!(ikc, gtc, ds.ape.ptr, pooled, p0_i, np_i, kp_i, id_i))?;
            }
        }
        at += n;
    }
    Ok(())
}

/// The prompt path (`big`) can take `b` rows up to row `upto` beside what a tight card holds: its buffers, by what Muse
/// Glimmer's take (627 MB for 1024 rows of a prompt of 10 000), in the free memory and those it has.
fn big_fits(st: &State, plan: &HPlan, b: usize, upto: usize) -> bool {
    if plan.turns.as_ref().is_some_and(|t| t.part.is_some() && t.tails.len() < t.pairs.len()) || plan.layers.iter().any(small_only) {
        return false;
    }
    let inter = plan.layers.iter().map(|l| l.inter).max().unwrap_or(0);
    let need = b * (inter * 10 + plan.hidden * 24) + att_rows() * plan.nh * upto.max(st.kv_hint) * 6 + wd_cap_of(b);
    super::card_free() + st.prompt_scratch() >= need + (160 << 20)
}

unsafe fn big(
    c: &Ctx,
    st: &mut State,
    plan: &HPlan,
    kv_id: u64,
    layer_base: usize,
    positions: &[usize],
    h: &mut [f32],
    defer: bool,
    sealed: &[bool],
    e0: Option<&[f32]>,
    call: (&[GraphLayer], usize),
) -> Res<()> {
    let fx = &plan.fx;
    let b = positions.len();
    let pos0 = positions[0];
    let (hidden, nh, nkv, hd, hpk) = (plan.hidden, plan.nh, plan.nkv, plan.hd, plan.hpk);
    let sealed_window = plan.layers.iter().zip(sealed).any(|(l, &s)| {
        s && matches!(&l.mix, Mix::Attn(a) if a.window.is_some() || a.sink.is_some() || a.nkv != plan.nkv || a.hd != plan.hd || a.hg.is_some() || a.mla.is_some())
    });
    if plan.layers.iter().any(small_only) || sealed_window || (plan.layers.iter().any(|l| l.moe.is_some()) && !sealed.iter().all(|&s| !s)) {
        return Err("a layer without prompt-path kernels, or a sealed window or routed FFN, on the prompt path".into());
    }
    if dsa_past(plan, pos0 + b) {
        return Err("a DSA layer selecting within the chunk on the prompt path".into());
    }
    let (gw, _) = prec();
    if gw != Gemm::Half {
        return Err("the hybrid prompt path runs f16 weight GEMMs only".into());
    }
    let (eps, gemma_i, b_i, one) = (plan.eps, plan.gemma as i32, b as i32, 1i32);
    let hid_i = hidden as i32;
    let (nul, zero_i) = (0u64, 0i32);
    let bh = st.scr(c, "hb_h", b * hidden * 4)?;
    let bxn = st.scr(c, "hb_xn", b * hidden * 2)?;
    let wmax = plan
        .layers
        .iter()
        .flat_map(|l| {
            let mut v = vec![(l.gu.rows, l.gu.cols), (l.down.rows, l.down.cols)];
            if let Some(lt) = l.moe.as_ref().and_then(|m| m.latent.as_ref()) {
                v.extend([(lt._mats.0.rows, lt._mats.0.cols), (lt._mats.1.rows, lt._mats.1.cols)]);
            }
            match &l.mix {
                Mix::Gdn(g) => v.extend([(g.qkv.rows, g.qkv.cols), (g.z.rows, g.z.cols), (g.out.rows, g.out.cols)]),
                Mix::Kda(g) => v.extend([(g.q.rows, g.q.cols), (g.k.rows, g.k.cols), (g.v.rows, g.v.cols), (g.out.rows, g.out.cols)]),
                Mix::Attn(a) => {
                    v.extend([(a.q.rows, a.q.cols), (a.k.rows, a.k.cols), (a.v.rows, a.v.cols), (a.o.rows, a.o.cols)]);
                    if let Some(m) = &a.mla {
                        let hy = m.dsa.as_ref().and_then(|d| d.hy.as_ref()).map_or(&[][..], |h| std::slice::from_ref(&h.q));
                        v.extend(m.qa.iter().map(|q| &q.m).chain(&m.gate).chain(hy).map(|m| (m.rows, m.cols)));
                    }
                }
                Mix::Conv(cv) => v.extend([(cv.inp.rows, cv.inp.cols), (cv.out.rows, cv.out.cols)]),
            }
            v
        })
        .map(|(r, c)| r * c)
        .max()
        .unwrap_or(0);
    // a large weight expands a band of rows at a time
    let band = wd_cap_of(b).max(1 << 20);
    let wd = st.scr(c, "hb_wd", (wmax * 2).min(band))?;
    // a DFlash drafter's taps: the chunk's rows after each asked layer
    let want = super::taps_wanted();
    let tapping = !want.is_empty() && layer_base == 0 && want.iter().all(|&l| l < plan.layers.len());
    let mut tapped = if tapping { vec![0f32; want.len() * b * hidden] } else { Vec::new() };
    // the call's rotation rows, then each extra table's (a local layer's)
    let tab = plan_tab(plan, positions.iter().copied());
    let btab = st.scr(c, "hb_tab", tab.len().max(1) * 4)?;
    unsafe {
        cu::memcpy_htod_async(bh, h, c.stream).map_err(derr)?;
        if !tab.is_empty() {
            cu::memcpy_htod_async(btab, &tab, c.stream).map_err(derr)?;
        }
    }
    let tm_ = std::cell::Cell::new(std::time::Instant::now());
    let tm = &tm_;
    BROWS.fetch_add(b as u64, Ordering::Relaxed);
    bst(c, 7, tm)?;
    // y [b][ldy] (+)= alpha W x: the weight expanded to f16, a GEMM a band
    // of rows (the whole matrix when it fits the band)
    let wd_rows = (band / 2).max(1);
    let mul = |m: &DevMat, x: u64, y: u64, ldy: usize, alpha: f32, beta: f32| -> Res<()> {
        let (rows_i, cols_i) = (m.rows as i32, m.cols as i32);
        if !matches!(m.kind, 1 | 2 | 3 | 5 | 6 | 9 | 10 | 15) {
            return Err("a weight other than repacked q4tp, q2tp, int8, q1 or ternary tiles on the prompt path".into());
        }
        if m.kind == 6 && m.rows * m.cols <= wd_rows {
            let threads = (m.rows.div_ceil(16) * (m.cols / 32) * 32) as u64;
            unsafe {
                c.launch(fx.expand_p, (threads.div_ceil(256) as u32, 1), 256, 0, kargs!(m.w.ptr, m.aux0(), m.aux1(), wd, rows_i, cols_i))?;
                bst(c, 1, tm)?;
                c.gemm(true, false, m.rows, b, m.cols, alpha, wd, m.cols, x, m.cols, beta, y, ldy, Gemm::Half)?;
                return bst(c, 2, tm);
            }
        }
        let tiles = m.rows.div_ceil(16);
        let band = (wd_rows / m.cols / 16).max(1);
        let mut t0 = 0usize;
        while t0 < tiles {
            let nt = band.min(tiles - t0);
            let r0 = t0 * 16;
            let nr = (nt * 16).min(m.rows - r0);
            let threads = (nt * (m.cols / 32) * 32) as u64;
            let (t0_i, nt_i) = (t0 as i32, nt as i32);
            unsafe {
                if m.kind == 10 {
                    c.launch(fx.expand_q4g, (threads.div_ceil(256) as u32, 1), 256, 0, kargs!(m.w.ptr, m.aux0(), wd, rows_i, cols_i, t0_i, nt_i))?;
                } else if m.kind == 1 || m.kind == 9 {
                    let aff_i = (m.kind == 9) as i32;
                    c.launch(fx.expand_q2, (threads.div_ceil(256) as u32, 1), 256, 0, kargs!(m.w.ptr, m.aux0(), m.aux1(), wd, rows_i, cols_i, t0_i, nt_i, aff_i))?;
                } else if m.kind == 2 {
                    c.launch(fx.expand_q1t, (threads.div_ceil(256) as u32, 1), 256, 0, kargs!(m.w.ptr, m.aux0(), wd, rows_i, cols_i, t0_i, nt_i))?;
                } else if m.kind == 3 {
                    c.launch(fx.expand_q1, (threads.div_ceil(256) as u32, 1), 256, 0, kargs!(m.w.ptr, m.aux0(), wd, rows_i, cols_i, t0_i, nt_i))?;
                } else if m.kind == 5 || m.kind == 15 {
                    let dual_i = (m.kind == 15) as i32;
                    c.launch(fx.expand_i8, (threads.div_ceil(256) as u32, 1), 256, 0, kargs!(m.w.ptr, m.aux1(), m.aux0(), wd, rows_i, cols_i, t0_i, nt_i, dual_i))?;
                } else {
                    c.launch(fx.expand_pr, (threads.div_ceil(256) as u32, 1), 256, 0, kargs!(m.w.ptr, m.aux0(), m.aux1(), wd, rows_i, cols_i, t0_i, nt_i))?;
                }
                bst(c, 1, tm)?;
                c.gemm(true, false, nr, b, m.cols, alpha, wd, m.cols, x, m.cols, beta, y + (r0 * 4) as u64, ldy, Gemm::Half)?;
                bst(c, 2, tm)?;
            }
            t0 += nt;
        }
        Ok(())
    };
    // mHC (SenseNova-Loop): the chunk's streams, coefficients and logits;
    // a sub-layer reads its input rows from bh and leaves its product in
    // "hb_yo" for the merge
    let mrows = match &plan.mhc {
        Some(mp) => Some(MhcRows {
            h: bh,
            yo: st.scr(c, "hb_yo", b * hidden * 4)?,
            r: st.scr(c, "hb_mr", b * mp.ns * hidden * 4)?,
            coef: st.scr(c, "hb_mc", b * 20 * 4)?,
            lg: st.scr(c, "hb_ml", b * 24 * 4)?,
        }),
        None => None,
    };
    for (li, pl) in plan.layers.iter().enumerate() {
        let key = (kv_id, layer_base + li);
        let mh = match (&pl.mhc, &plan.mhc, mrows) {
            (Some(m), Some(mp), Some(r)) => Some((m, mp, r)),
            _ => None,
        };
        unsafe {
            if let Some((m, mp, r)) = mh {
                if let Some(e) = &pl.engram {
                    let rows = call.0[li].engram.as_ref().ok_or("Engram rows missing")?;
                    if m.enter {
                        return Err("an Engram layer that opens the streams".into());
                    }
                    hy4_rows::engram(c, plan, e, rows, r.r, mp.ns, call.1, b)?;
                }
                mhc_in(c, fx, hidden, m, mp, r, false, b)?;
            }
            c.launch(fx.rmsnorm, (b as u32, 1), 256, 0, kargs!(bh, pl.in_norm.ptr, bxn, hid_i, eps, gemma_i, one, nul, nul, nul, zero_i))?;
        }
        // a Prism file: the projections read the rows in their basis, the GDN
        // gates the untouched ones
        let bxf = if plan.prism.is_some() {
            let bxp = st.scr(c, "hb_xp", b * hidden * 2)?;
            unsafe { prism_rows(c, plan, bxn, bxp, hidden, hidden, b)? };
            bxp
        } else {
            bxn
        };
        bst(c, 0, tm)?;
        match &pl.mix {
            Mix::Conv(cv) => {
                // LFM2/3's short convolution: B | C | x by one GEMM, the
                // convolution down the chunk from the layer's ring (the small
                // path's), its rows f16 for the output GEMM
                let yq = st.scr(c, "hb_cv", b * 3 * hidden * 4)?;
                let yof = st.scr(c, "hb_of", b * hidden * 2)?;
                mul(&cv.inp, bxf, yq, 3 * hidden, 1.0, 0.0)?;
                let gs = st.hyb.gdn.get_mut(&key).ok_or("short convolution state missing")?;
                let (s3_i, k_i) = ((3 * hidden) as i32, cv.kernel as i32);
                unsafe {
                    c.launch(fx.sconv_h, (hidden.div_ceil(256) as u32, 1), 256, 0, kargs!(yq, s3_i, cv.taps.ptr, gs.ring.ptr, hid_i, k_i, b_i, yof, hid_i))?;
                }
                gs.next_pos = pos0 + b;
                gs.tape = None;
                bst(c, 3, tm)?;
                match (pl.attn_out.as_deref(), mh) {
                    (_, Some((m, mp, r))) => {
                        mul(&cv.out, yof, r.yo, hidden, 1.0, 0.0)?;
                        unsafe { mhc_out(c, fx, hidden, m, mp, r, false, b, pl.attn_out.as_deref().map(|w| (w, eps)))? };
                    }
                    (Some(w), None) => {
                        let by = st.scr(c, "hb_yo", b * hidden * 4)?;
                        mul(&cv.out, yof, by, hidden, 1.0, 0.0)?;
                        unsafe { sandwich_rows(c, plan, w, bh, by, b)? };
                    }
                    (None, None) => mul(&cv.out, yof, bh, hidden, 1.0, 1.0)?,
                }
            }
            Mix::Kda(g) => {
                // KDA (Kimi Linear): q | k | v by three GEMMs into one row,
                // the low-rank decay, beta and the output gate as f32
                // products over the rows normed in f32 (the small path's),
                // the conv and the q / k norms (its front), the delta rule
                // down the chunk 16 rows a pass, the gated norm as f16 rows
                // for the output GEMM
                let (kd, vd, cdim) = (g.nh * g.dk, g.nh * g.dv, g.cdim);
                let (cd_i, kk_i, nh_i, dk_i, dv_i) = (cdim as i32, g.kk as i32, g.nh as i32, g.dk as i32, g.dv as i32);
                let rank_f = g.fa.rows;
                let yq = st.scr(c, "hb_qkv", b * cdim * 4)?;
                let cq = st.scr(c, "hb_cq", b * cdim * 4)?;
                let bx32 = st.scr(c, "hb_x32", b * hidden * 4)?;
                let kfa = st.scr(c, "hb_kfa", b * rank_f * 4)?;
                let kf = st.scr(c, "hb_kf", b * kd * 4)?;
                let kbr = st.scr(c, "hb_kbr", b * g.nh * 4)?;
                let kgd = st.scr(c, "hb_kgd", b * kd * 4)?;
                let kbeta = st.scr(c, "hb_kbeta", b * g.nh * 4)?;
                let kga = st.scr(c, "hb_kga", b * g.ga.rows * 4)?;
                let kgate = st.scr(c, "hb_kgate", b * vd * 4)?;
                let yo = st.scr(c, "hb_o", b * vd * 4)?;
                let yof = st.scr(c, "hb_of", b * vd * 2)?;
                mul(&g.q, bxf, yq, cdim, 1.0, 0.0)?;
                mul(&g.k, bxf, yq + (kd * 4) as u64, cdim, 1.0, 0.0)?;
                mul(&g.v, bxf, yq + (2 * kd * 4) as u64, cdim, 1.0, 0.0)?;
                let gate = unsafe {
                    c.launch(fx.rmsnorm, (b as u32, 1), 256, 0, kargs!(bh, pl.in_norm.ptr, bx32, hid_i, eps, gemma_i, zero_i, nul, nul, nul, zero_i))?;
                    c.gemm(true, false, rank_f, b, hidden, 1.0, g.fa.w.ptr, hidden, bx32, hidden, 0.0, kfa, rank_f, Gemm::F32)?;
                    c.gemm(true, false, kd, b, rank_f, 1.0, g.fb.w.ptr, rank_f, kfa, rank_f, 0.0, kf, kd, Gemm::F32)?;
                    c.gemm(true, false, g.nh, b, hidden, 1.0, g.b.w.ptr, hidden, bx32, hidden, 0.0, kbr, g.nh, Gemm::F32)?;
                    match &g.gb {
                        Some(gb) => {
                            let rank_g = g.ga.rows;
                            c.gemm(true, false, rank_g, b, hidden, 1.0, g.ga.w.ptr, hidden, bx32, hidden, 0.0, kga, rank_g, Gemm::F32)?;
                            c.gemm(true, false, vd, b, rank_g, 1.0, gb.w.ptr, rank_g, kga, rank_g, 0.0, kgate, vd, Gemm::F32)?;
                            kgate
                        }
                        None => {
                            c.gemm(true, false, vd, b, hidden, 1.0, g.ga.w.ptr, hidden, bx32, hidden, 0.0, kga, vd, Gemm::F32)?;
                            kga
                        }
                    }
                };
                let gs = st.hyb.gdn.get_mut(&key).ok_or("KDA state missing")?;
                unsafe {
                    let units = (cdim / g.dk) as u32;
                    c.launch(
                        fx.front,
                        (units, b as u32),
                        g.dk.max(64) as u32,
                        0,
                        kargs!(yq, cd_i, gs.ring.ptr, g.taps.ptr, cq, b_i, cd_i, kk_i, nh_i, dk_i, bx32, hid_i, nul, nul, g.a_log.ptr, g.dt_bias.ptr, nul, nh_i),
                    )?;
                    // the front read the ring: now it moves past the chunk
                    if g.kk > 1 {
                        c.launch(fx.ring, ((cdim as u32).div_ceil(256), 1), 256, 0, kargs!(gs.ring.ptr, yq, cd_i, b_i, cd_i, kk_i))?;
                    }
                    let (lb_on, lbv) = match g.lower {
                        Some(v) => (1i32, v),
                        None => (0i32, 0f32),
                    };
                    let (kd_i, al_i) = (kd as i32, g.a_len as i32);
                    c.launch(
                        fx.kda_gates,
                        ((b * kd).div_ceil(256) as u32, 1),
                        256,
                        0,
                        kargs!(kf, kd_i, kbr, nh_i, g.a_log.ptr, al_i, g.dt_bias.ptr, kgd, kbeta, b_i, nh_i, dk_i, lb_on, lbv),
                    )?;
                    bst(c, 3, tm)?;
                    c.launch(fx.kda_scan4, ((g.nh * g.dv / 32) as u32, 1), 128, 0, kargs!(cq, kgd, kbeta, gs.s.ptr, yo, b_i, cd_i, nh_i, dv_i, nul, nul, cd_i, kk_i))?;
                    bst(c, 4, tm)?;
                    let (vd_i, sig1) = (vd as i32, 1i32);
                    c.launch(fx.out32, ((b * g.nh) as u32, 1), g.dv as u32, 0, kargs!(yo, gate, vd_i, g.o_norm.ptr, yof, nh_i, dv_i, eps, sig1, one, nul, nul, nul, zero_i))?;
                }
                gs.next_pos = pos0 + b;
                gs.tape = None;
                bst(c, 3, tm)?;
                unsafe { prism_rows(c, plan, yof, yof, vd, vd, b)? };
                match (pl.attn_out.as_deref(), mh) {
                    (_, Some((m, mp, r))) => {
                        mul(&g.out, yof, r.yo, hidden, 1.0, 0.0)?;
                        unsafe { mhc_out(c, fx, hidden, m, mp, r, false, b, pl.attn_out.as_deref().map(|w| (w, eps)))? };
                    }
                    (Some(w), None) => {
                        let by = st.scr(c, "hb_yo", b * hidden * 4)?;
                        mul(&g.out, yof, by, hidden, 1.0, 0.0)?;
                        unsafe { sandwich_rows(c, plan, w, bh, by, b)? };
                    }
                    (None, None) => mul(&g.out, yof, bh, hidden, 1.0, 1.0)?,
                }
            }
            Mix::Gdn(g) => {
                let (cd_i, kk_i, nv_i, nk_i, dk_i, dv_i) =
                    (g.cdim as i32, g.kk as i32, g.nv as i32, g.nk as i32, g.dk as i32, g.dv as i32);
                let vd = g.nv * g.dv;
                let yq = st.scr(c, "hb_qkv", b * g.cdim * 4)?;
                let yz = st.scr(c, "hb_z", b * vd * 4)?;
                let yab = st.scr(c, "hb_ab", b * 2 * g.nv * 4)?;
                let cq = st.scr(c, "hb_cq", b * g.cdim * 4)?;
                let gbp = st.scr(c, "hb_gb", b * 2 * g.nv * 4)?;
                let yo = st.scr(c, "hb_o", b * vd * 4)?;
                let yof = st.scr(c, "hb_of", b * vd * 2)?;
                mul(&g.qkv, bxf, yq, g.cdim, 1.0, 0.0)?;
                mul(&g.z, bxf, yz, vd, 1.0, 0.0)?;
                unsafe {
                    c.gemm(true, false, g.nv, b, hidden, 1.0, g.a_h.ptr, hidden, bxn, hidden, 0.0, yab, 2 * g.nv, Gemm::Half)?;
                    c.gemm(true, false, g.nv, b, hidden, 1.0, g.b_h.ptr, hidden, bxn, hidden, 0.0, yab + (g.nv * 4) as u64, 2 * g.nv, Gemm::Half)?;
                }
                let gs = st.hyb.gdn.get_mut(&key).ok_or("GDN state missing")?;
                unsafe {
                    let tot = (b * g.cdim) as u64;
                    c.launch(fx.conv32, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(yq, cd_i, gs.ring.ptr, g.taps.ptr, cq, b_i, cd_i, kk_i))?;
                    if g.kk > 1 {
                        c.launch(fx.ring, ((g.cdim as u32).div_ceil(256), 1), 256, 0, kargs!(gs.ring.ptr, yq, cd_i, b_i, cd_i, kk_i))?;
                    }
                    c.launch(fx.prep32, ((b * 2 * g.nk) as u32, 1), g.dk as u32, 0, kargs!(cq, cd_i, nk_i, dk_i))?;
                    let nvt = (b * g.nv) as u64;
                    c.launch(fx.gb32, (nvt.div_ceil(256) as u32, 1), 256, 0, kargs!(yab, g.a_log.ptr, g.dt_bias.ptr, gbp, b_i, nv_i))?;
                    bst(c, 3, tm)?;
                    c.launch(fx.scan, ((vd as u32).div_ceil(8), 1), 256, 0, kargs!(cq, gbp, gs.s.ptr, yo, b_i, cd_i, nv_i, nk_i, dk_i, dv_i, nul, nul, zero_i, kk_i))?;
                    bst(c, 4, tm)?;
                    let (vd_i, sig0) = (vd as i32, 0i32);
                    c.launch(fx.out32, ((b * g.nv) as u32, 1), g.dv as u32, 0, kargs!(yo, yz, vd_i, g.norm.ptr, yof, nv_i, dv_i, eps, sig0, one, nul, nul, nul, zero_i))?;
                }
                bst(c, 3, tm)?;
                gs.next_pos = pos0 + b;
                gs.tape = None;
                unsafe { prism_rows(c, plan, yof, yof, vd, vd, b)? };
                match (pl.attn_out.as_deref(), mh) {
                    (_, Some((m, mp, r))) => {
                        mul(&g.out, yof, r.yo, hidden, 1.0, 0.0)?;
                        unsafe { mhc_out(c, fx, hidden, m, mp, r, false, b, pl.attn_out.as_deref().map(|w| (w, eps)))? };
                    }
                    (Some(w), None) => {
                        let by = st.scr(c, "hb_yo", b * hidden * 4)?;
                        mul(&g.out, yof, by, hidden, 1.0, 0.0)?;
                        unsafe { sandwich_rows(c, plan, w, bh, by, b)? };
                    }
                    (None, None) => mul(&g.out, yof, bh, hidden, 1.0, 1.0)?,
                }
            }
            Mix::Attn(a) if sealed.get(li).copied().unwrap_or(false) => {
                // past the seal: the chunk's rows after the far field's near
                // rows, their attention over those and the landmarks, then
                // the rows into the window (and the window's oldest into the
                // far sums)
                let qr = a.q.rows;
                let yq = st.scr(c, "hb_q", b * qr * 4)?;
                let yk = st.scr(c, "hb_k", b * nkv * hd * 4)?;
                let yv = st.scr(c, "hb_v", b * nkv * hd * 4)?;
                let qg = st.scr(c, "hb_qg", b * nh * hd * 4)?;
                let qgh = st.scr(c, "hb_qgh", b * nh * hd * 2)?;
                let gt = st.scr(c, "hb_gate", b * nh * hd * 4)?;
                let aog = st.scr(c, "hb_aog", b * nh * hd * 4)?;
                let bao = st.scr(c, "hb_ao", b * nh * hd * 2)?;
                let bis = st.scr(c, "hb_is", b * nh * 4)?;
                let bfa = st.scr(c, "hb_fa", b * nh * 4)?;
                let bfc = st.scr(c, "hb_fc", b * nh * 4)?;
                let bfm = st.scr(c, "hb_fm", b * nh * 4)?;
                let bfz = st.scr(c, "hb_fz", b * nh * 4)?;
                let bfn = st.scr(c, "hb_fn", b * nh * hd * 4)?;
                match a.mla.as_ref().and_then(|m| m.qa.as_ref()) {
                    Some(qa) => {
                        // the low-rank query: q_a, its norm as f16 rows, q_b
                        let yqa = st.scr(c, "hb_qa", b * qa.rank * 4)?;
                        let qlat = st.scr(c, "hb_qlat", b * qa.rank * 2)?;
                        mul(&qa.m, bxf, yqa, qa.rank, 1.0, 0.0)?;
                        let r_i = qa.rank as i32;
                        unsafe { c.launch(fx.mla_lat_h, (b as u32, 1), 256, 0, kargs!(yqa, r_i, qa.norm.ptr, r_i, eps, qlat))? };
                        mul(&a.q, qlat, yq, qr, 1.0, 0.0)?;
                    }
                    None => mul(&a.q, bxf, yq, qr, 1.0, 0.0)?,
                }
                if a.vd < hd {
                    return Err("a narrow V past the far field's seal".into());
                }
                mul(&a.k, bxf, yk, nkv * hd, 1.0, 0.0)?;
                mul(&a.v, bxf, yv, nkv * hd, 1.0, 0.0)?;
                let (kp, vp, kt, qt, mu, mz, th, ns, w, m, win_len, win_head, far_len, fscale, rect_fm) = {
                    let d = st.hyb.o1.get(&key).ok_or("far field missing on the prompt path")?;
                    if (d.nkv, d.hpk, d.hd) != (nkv, hpk, hd) {
                        return Err("far field of another geometry".into());
                    }
                    if d.next_pos.is_some_and(|p| p != pos0) {
                        return Err(format!("far field at row {:?}, the chunk at {pos0}", d.next_pos));
                    }
                    (d.nk.ptr, d.nv.ptr, d.kt.ptr, d.qt.ptr, d.mu.ptr, d.mz.ptr, d.th.ptr, d.ns, d.w, d.m, d.win_len, d.win_head, d.far_len, d.scale, d.rect_fm)
                };
                if b > SEAL_ROWS.max(NMAX) || b > w {
                    return Err(format!("a chunk of {b} rows past a seal (window {w})"));
                }
                // the near rows before the chunk: the sinks with the kept rows,
                // then the window (unwrapped until it is full)
                let n0 = ns + win_len;
                let (nh_i, nkv_i, half_i, gated_i) = (nh as i32, nkv as i32, a.half as i32, a.gated as i32);
                let (qs_i, kvs_i, n0_i) = (qr as i32, (nkv * hd) as i32, n0 as i32);
                let (qn, kn) = (a.qn.as_ref().map_or(0, |b| b.ptr), a.kn.as_ref().map_or(0, |b| b.ptr));
                let (qk_g, (bqp, bkp, bvp)) = qk_flags(a, gemma_i);
                // a local layer's rotation rows follow the call's (`plan_tab`)
                let tabl = btab + (plan.tab_off(a.local, b) * 4) as u64;
                unsafe {
                    c.launch(
                        fx.qk,
                        ((nh + nkv) as u32, b as u32),
                        hd as u32,
                        0,
                        kargs!(yq, qs_i, yk, yv, kvs_i, qn, kn, qg, gt, kp, vp, tabl, nh_i, nkv_i, half_i, eps, qk_g, gated_i, n0_i, b_i, nul, qgh, bqp, bkp, bvp),
                    )?;
                }
                // the archive of a prompt past its first seal: the chunk's rows
                // and one query row in the trace's stride off the card
                super::acap_note(c, layer_base + li, kp, vp, n0, b, nkv * hd, qg, nh, nkv, hd, pos0)?;
                let far_on = far_len > 0;
                if far_on {
                    let (m_i, sc, rf, bb_i) = (m as i32, fscale, rect_fm as i32, b as i32);
                    unsafe {
                        c.launch(fx.far_rows, (nh as u32, b as u32), 256, 0, kargs!(qg, kt, mu, mz, th, bfm, bfz, bfn, m_i, nh_i, sc, rf, bb_i))?;
                    }
                }
                let lda = nkv * hd;
                let grow = hpk * hd;
                // a key r of the near rows sits at position col_base + r for the mask:
                // all the rows before the chunk are visible, the chunk's causally
                let col_base = pos0 - n0;
                let mut b0 = 0usize;
                while b0 < b {
                    let bn = (b - b0).min(att_rows());
                    let p0 = pos0 + b0;
                    let l_rows = n0 + b0 + bn;
                    let cols = bn * hpk;
                    let bs = st.scr(c, "hb_s", nkv * l_rows * cols * 4)?;
                    let bp = st.scr(c, "hb_p", nkv * l_rows * cols * 2)?;
                    let (l_i, p0_i, cb_i, hpk_i) = (l_rows as i32, p0 as i32, col_base as i32, hpk as i32);
                    let (cols_i, istride) = (cols as i32, (b * hpk) as i32);
                    let off = (b0 * hpk * 4) as u64;
                    let (fmp, fzp) = if far_on { (bfm + (b0 * nh * 4) as u64, bfz + (b0 * nh * 4) as u64) } else { (0u64, 0u64) };
                    unsafe {
                        gemm_batched_h(c, true, l_rows, cols, hd, plan.scale, kp, lda, hd, qgh + (b0 * grow * 2) as u64, hd, b * grow, bs, l_rows, l_rows * cols, nkv)?;
                        c.launch(fx.softmax_hf, ((nkv * cols) as u32, 1), 256, 0, kargs!(bs, bp, bis + off, bfa + off, bfc + off, l_i, p0_i, cb_i, hpk_i, cols_i, istride, fmp, fzp, nh_i))?;
                        gemm_batched_h(c, false, hd, cols, l_rows, 1.0, vp, lda, hd, bp, l_rows, l_rows * cols, aog + (b0 * grow * 4) as u64, hd, b * grow, nkv)?;
                    }
                    b0 += bn;
                }
                let n_ao = (b * nh * hd) as u64;
                let gate_p = if a.gated { gt } else { 0u64 };
                let fnp = if far_on { bfn } else { 0u64 };
                unsafe {
                    c.launch(fx.attn_out_f, (n_ao.div_ceil(256) as u32, 1), 256, 0, kargs!(aog, bis, bfa, bfc, fnp, gate_p, bao, nh_i, b_i, one))?;
                }
                // the commit: the first rows fill the window where they are; past
                // a full window each row takes the oldest's slot, which goes into
                // the far sums first
                let fill = b.min(w - win_len);
                let rest = b - fill;
                let head0 = if win_len == w { win_head } else { 0 };
                if rest > 0 {
                    let (m_i, ns_i, w_i, h0_i, e_i) = (m as i32, ns as i32, w as i32, head0 as i32, rest as i32);
                    let warps = nkv * hpk * m;
                    let row_b = (nkv * hd * 2) as u64;
                    unsafe {
                        c.launch(fx.far_insert_n, ((warps * 32).div_ceil(256) as u32, 1), 256, 0, kargs!(kp, vp, qt, mz, th, m_i, nkv_i, fscale, ns_i, w_i, h0_i, e_i))?;
                        // the rows past the window's room into the freed slots: two runs at most
                        let src = (n0 + fill) as u64;
                        let r1 = rest.min(w - head0);
                        for (dst, from, n) in [((ns + head0) as u64, src, r1), (ns as u64, src + r1 as u64, rest - r1)] {
                            if n == 0 {
                                continue;
                            }
                            cu::memcpy_dtod_async(kp + dst * row_b, kp + from * row_b, n * row_b as usize, c.stream).map_err(derr)?;
                            cu::memcpy_dtod_async(vp + dst * row_b, vp + from * row_b, n * row_b as usize, c.stream).map_err(derr)?;
                        }
                    }
                }
                {
                    let d = st.hyb.o1.get_mut(&key).ok_or("far field missing on the prompt path")?;
                    d.win_len = (win_len + b).min(w);
                    if rest > 0 {
                        d.win_head = (head0 + rest) % w;
                        d.far_len += rest;
                    }
                    d.next_pos = Some(pos0 + b);
                    d.spec = None;
                }
                bst(c, 5, tm)?;
                unsafe { prism_rows(c, plan, bao, bao, nh * hd, nh * hd, b)? };
                match (pl.attn_out.as_deref(), mh) {
                    (_, Some((m, mp, r))) => {
                        mul(&a.o, bao, r.yo, hidden, 1.0, 0.0)?;
                        unsafe { mhc_out(c, fx, hidden, m, mp, r, false, b, pl.attn_out.as_deref().map(|w| (w, eps)))? };
                    }
                    (Some(w), None) => {
                        let by = st.scr(c, "hb_yo", b * hidden * 4)?;
                        mul(&a.o, bao, by, hidden, 1.0, 0.0)?;
                        unsafe { sandwich_rows(c, plan, w, bh, by, b)? };
                    }
                    (None, None) => mul(&a.o, bao, bh, hidden, 1.0, 1.0)?,
                }
            }
            Mix::Attn(a) => 'attn: {
                // the layer's head geometry and its kernels
                let (nkv, hd, fx) = (a.nkv, a.hd, &*a.fx);
                let nh = if a.ogate { a.nh } else { nh };
                let hpk = nh / nkv;
                let qr = a.q.rows;
                let yq = st.scr(c, "hb_q", b * qr * 4)?;
                let yk = st.scr(c, "hb_k", b * nkv * hd * 4)?;
                let yv = st.scr(c, "hb_v", b * nkv * hd * 4)?;
                let qg = st.scr(c, "hb_qg", b * nh * hd * 4)?;
                let qgh = st.scr(c, "hb_qgh", b * nh * hd * 2)?;
                let gt = st.scr(c, "hb_gate", b * nh * hd * 4)?;
                let aog = st.scr(c, "hb_aog", b * nh * hd * 4)?;
                let bao = st.scr(c, "hb_ao", b * nh * hd * 2)?;
                let bis = st.scr(c, "hb_is", b * nh * 4)?;
                let mut qlat = 0u64;
                match a.mla.as_ref().and_then(|m| m.qa.as_ref()) {
                    Some(qa) => {
                        // the low-rank query: q_a, its norm as f16 rows, q_b
                        let yqa = st.scr(c, "hb_qa", b * qa.rank * 4)?;
                        qlat = st.scr(c, "hb_qlat", b * qa.rank * 2)?;
                        mul(&qa.m, bxf, yqa, qa.rank, 1.0, 0.0)?;
                        let r_i = qa.rank as i32;
                        unsafe { c.launch(fx.mla_lat_h, (b as u32, 1), 256, 0, kargs!(yqa, r_i, qa.norm.ptr, r_i, eps, qlat))? };
                        mul(&a.q, qlat, yq, qr, 1.0, 0.0)?;
                    }
                    None => mul(&a.q, bxf, yq, qr, 1.0, 0.0)?,
                }
                // Ripple's value residual: V reads lerp(e0, normed, blend) of the chunk's rows
                let bxv = match (&a.vres, e0) {
                    (Some((blend, _)), Some(e0)) => {
                        if e0.len() != b * hidden {
                            return Err(format!("value residual: {} embedding values for {b} rows", e0.len()));
                        }
                        let bx32 = st.scr(c, "hb_x32", b * hidden * 4)?;
                        let be0 = st.scr(c, "hb_e0", b * hidden * 4)?;
                        let bxv = st.scr(c, "hb_xv", b * hidden * 2)?;
                        let tot = (b * hidden) as u64;
                        unsafe {
                            cu::memcpy_htod_async(be0, e0, c.stream).map_err(derr)?;
                            c.launch(fx.rmsnorm, (b as u32, 1), 256, 0, kargs!(bh, pl.in_norm.ptr, bx32, hid_i, eps, gemma_i, zero_i, nul, nul, nul, zero_i))?;
                            c.launch(fx.vres_half, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(bx32, be0, *blend, tot, bxv))?;
                        }
                        bxv
                    }
                    (Some(_), None) => return Err("value-residual layers without their embedding rows".into()),
                    _ => bxf,
                };
                match &a.mla {
                    Some(ml) => {
                        // MLA: the latent and the rope key by one GEMM, the
                        // latent's norm as f16 rows, kv_b over it, the heads'
                        // keys [k_rope | k_nope] and values [v | 0]
                        let st_w = ml.lora + ml.rope;
                        let kva = st.scr(c, "hb_kva", b * st_w * 4)?;
                        let lat = st.scr(c, "hb_lat", b * ml.lora * 2)?;
                        mul(&a.k, bxf, kva, st_w, 1.0, 0.0)?;
                        if let (Some(gm), true) = (&ml.gate, a.ogate) {
                            let og = st.scr(c, "hb_og", b * nh * ml.vd * 4)?;
                            mul(gm, bxf, og, nh * ml.vd, 1.0, 0.0)?;
                        }
                        // Hy4-flash's sparse layer: its caches, and past the
                        // positions it reads whole the rows' own choice of them
                        if let Some((ds, hx)) = ml.dsa.as_ref().and_then(|d| d.hy.as_ref().map(|h| (d, h))) {
                            let xs = 2 * ds.id + ds.ih;
                            let xk = st.scr(c, "hb_xk", b * xs * 4)?;
                            let tabl = btab + (plan.tab_off(a.local, b) * 4) as u64;
                            unsafe { hx.over_input(c, true, hidden, ds.id, ds.ih, bxf, xk, xs, b)? };
                            unsafe { hy4_rows::caches(c, st, fx, ml, ds, hx, key, kva, st_w, xk, xs, tabl, eps, pos0, b)? };
                            if pos0 + b > ds.topk {
                                let rfx = plan.hy4.clone().ok_or("Hy4-flash's kernels for many rows")?;
                                let geo = hy4_rows::Geo { nh, lora: ml.lora, rope: ml.rope, vd: ml.vd, ih: ds.ih, topk: ds.topk };
                                let iq = st.scr(c, "hb_iq", b * ds.ih * ds.id * 4)?;
                                mul(&hx.q, qlat, iq, ds.ih * ds.id, 1.0, 0.0)?;
                                let room = hy4_rows::Room::prompt(c, st, &geo, b, pos0 + b, ds.kp)?;
                                let sel = st.scr(c, "hb_sel", b * (ds.topk + ds.kp) * 4)?;
                                let nsel = st.scr(c, "hb_nsel", b * 4)?;
                                let og = st.scr(c, "hb_og", b * nh * ml.vd * 4)?;
                                let ao = st.scr(c, "hb_aocut", b * nh * ml.vd * 2)?;
                                let s = st.hyb.dsa.get(&key).ok_or("DSA caches missing")?;
                                let rows = hy4_rows::Rows { n: b, pos0, q: yq, qs: qr, hd, iq, xk, xs, tab: tabl, gate: og, lat: s.lat.ptr, pooled: s.pooled.ptr, sel, nsel };
                                bst(c, 3, tm)?;
                                unsafe { hy4_rows::attend(c, fx, &rfx, &room, nh, ml, ds, hx, &rows, &hy4_rows::Out::Half(ao))? };
                                bst(c, 5, tm)?;
                                let Some((m, mp, r)) = mh else { return Err("Hy4-flash's layer outside the streams".into()) };
                                mul(&a.o, ao, r.yo, hidden, 1.0, 0.0)?;
                                unsafe { mhc_out(c, fx, hidden, m, mp, r, false, b, pl.attn_out.as_deref().map(|w| (w, eps)))? };
                                break 'attn;
                            }
                        }
                        let kvb = st.scr(c, "hb_kvb", b * nkv * (ml.nope + ml.vd) * 4)?;
                        let (st_i, lora_i) = (st_w as i32, ml.lora as i32);
                        unsafe { c.launch(fx.mla_lat_h, (b as u32, 1), 256, 0, kargs!(kva, st_i, ml.kv_a_norm.ptr, lora_i, eps, lat))? };
                        mul(&ml.kv_b, lat, kvb, nkv * (ml.nope + ml.vd), 1.0, 0.0)?;
                        let (nkv_i, rope_i, nope_i, vd_i) = (nkv as i32, ml.rope as i32, ml.nope as i32, ml.vd as i32);
                        unsafe {
                            c.launch(
                                fx.mla_kv,
                                ((b * nkv * hd).div_ceil(256) as u32, 1),
                                256,
                                0,
                                kargs!(kva, st_i, kvb, yk, yv, b_i, nkv_i, rope_i, nope_i, vd_i, lora_i),
                            )?;
                        }
                        if let Some(ds) = ml.dsa.as_ref().filter(|d| d.hy.is_none()) {
                            unsafe { dsa_rows(c, plan, pl, ds, ml, st, key, kva, st_w, bh, pos0, b)? };
                        }
                    }
                    None if a.vd < hd => {
                        // a narrow V projected to its own rows, widened to the head with zeros
                        mul(&a.k, bxf, yk, nkv * hd, 1.0, 0.0)?;
                        let yvt = st.scr(c, "hb_vt", b * nkv * a.vd * 4)?;
                        mul(&a.v, bxv, yvt, nkv * a.vd, 1.0, 0.0)?;
                        let tot = (b * nkv * hd) as u64;
                        let (nkv_i2, vd_i, hd_i2) = (nkv as i32, a.vd as i32, hd as i32);
                        unsafe { c.launch(fx.vpad, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(yvt, yv, b_i, nkv_i2, vd_i, hd_i2))? };
                    }
                    None => {
                        mul(&a.k, bxf, yk, nkv * hd, 1.0, 0.0)?;
                        mul(&a.v, bxv, yv, nkv * hd, 1.0, 0.0)?;
                    }
                }
                let hint = st.kv_hint;
                let (slot0, kp, vp, m_base) = {
                    let m = st.kv.get_mut(&key).ok_or("K/V mirror missing")?;
                    let out = ((m.stored - m.base) as i32, m.kptr(), m.vptr(), m.base);
                    m.stored += b;
                    out
                };
                let (nh_i, nkv_i, half_i, gated_i) = (nh as i32, nkv as i32, a.half as i32, a.gated as i32);
                let (qs_i, kvs_i) = (qr as i32, (nkv * hd) as i32);
                let (qn, kn) = (a.qn.as_ref().map_or(0, |b| b.ptr), a.kn.as_ref().map_or(0, |b| b.ptr));
                let (qk_g, (bqp, bkp, bvp)) = qk_flags(a, gemma_i);
                // a local layer's rotation rows follow the call's (`plan_tab`);
                // a DASH layer's are its rows' own (`dash_upload`)
                let tabl = match (&a.dash, &plan.dash) {
                    (Some(_), Some(db)) => db.tab.ptr,
                    _ => btab + (plan.tab_off(a.local, b) * 4) as u64,
                };
                unsafe {
                    c.launch(
                        fx.qk,
                        ((nh + nkv) as u32, b as u32),
                        hd as u32,
                        0,
                        kargs!(yq, qs_i, yk, yv, kvs_i, qn, kn, qg, gt, kp, vp, tabl, nh_i, nkv_i, half_i, eps, qk_g, gated_i, slot0, b_i, nul, qgh, bqp, bkp, bvp),
                    )?;
                }
                // a far-field layer of a prompt read for its seal: the rotated
                // queries its trace keeps wait for `o1_qcap_drain`
                let cap_stride = super::QCAP.with(|q| {
                    q.borrow().as_ref().filter(|q| q.layers.contains(&(layer_base + li))).map(|q| q.stride.max(1))
                });
                if let Some(stride) = cap_stride {
                    let first = (stride - pos0 % stride) % stride;
                    let kept = if first < b { (b - first).div_ceil(stride) } else { 0 };
                    if kept > 0 {
                        let floats = kept * nh * hd;
                        let buf = super::qcap_buf(floats * 4)?;
                        let (first_i, stride_i, hd_i) = (first as i32, stride as i32, hd as i32);
                        unsafe {
                            c.launch(c.f.q_rows_strided, (kept as u32, 1), 256, 0, kargs!(qg, buf.ptr, nh_i, nkv_i, hd_i, b_i, first_i, stride_i))?;
                        }
                        super::QCAP.with(|q| {
                            if let Some(q) = q.borrow_mut().as_mut() {
                                q.bufs.push((layer_base + li, floats, buf));
                            }
                        });
                    }
                    if m_base == 0 {
                        super::LOOK.with(|l| match l.borrow().as_ref() {
                            Some(l) if pos0 + b > l.from => unsafe { look_rows(c, st, fx, l, (qg, kp), (nh, nkv, hd), pos0, b, plan.scale) },
                            _ => Ok(()),
                        })?;
                    }
                }
                if let (Some(dl), Some(db)) = (&a.dash, &plan.dash) {
                    // DASH: the router over the rows normed in f32, the closing
                    // blocks' summaries, the attend over the read set into bao
                    let bx32 = st.scr(c, "hb_x32", b * hidden * 4)?;
                    let (dopen, dbar) = match st.hyb.dash.entry(key) {
                        std::collections::hash_map::Entry::Occupied(e) => (e.get().0.ptr, e.get().1.ptr),
                        std::collections::hash_map::Entry::Vacant(v) => {
                            let e = v.insert((Buf::new(3 * dl.block * 128 * 4)?, Buf::new(DASH_BLOCKS * 128 * 4)?));
                            (e.0.ptr, e.1.ptr)
                        }
                    };
                    let (blk_i, k_i, win_i) = (dl.block as i32, dl.k as i32, (dl.block * dl.local_blocks) as i32);
                    let gate_p = if a.gated { gt } else { 0u64 };
                    unsafe {
                        c.launch(fx.rmsnorm, (b as u32, 1), 256, 0, kargs!(bh, pl.in_norm.ptr, bx32, hid_i, eps, gemma_i, zero_i, nul, nul, nul, zero_i))?;
                        c.launch(
                            fx.dash_route,
                            (b as u32, 1),
                            256,
                            0,
                            kargs!(
                                bx32, hid_i, dl.w.ptr, dl.qn.ptr, dl.kn.ptr, db.tab.ptr, dopen, dbar, db.coff.ptr, db.cands.ptr, db.sc.ptr,
                                db.sel.ptr, db.bias.ptr, db.rec.ptr, b_i, blk_i, k_i, eps, dl.idx_scale, dl.floor, dl.sigma
                            ),
                        )?;
                        c.launch(fx.dash_close, (1, 1), 128, 0, kargs!(dopen, dl.hc.ptr, dbar, db.rec.ptr, b_i, blk_i))?;
                        c.launch(
                            fx.dash_attend,
                            (nh as u32, b as u32),
                            256,
                            0,
                            kargs!(qg, kp, vp, db.sel.ptr, db.bias.ptr, gate_p, nul, nul, zero_i, bao, db.rec.ptr, nul, slot0, nh_i, nkv_i, b_i, blk_i, win_i, plan.scale),
                        )?;
                    }
                } else {
                // Maxwell's block route: the index rows over the rows normed in
                // f32, the routed blocks of every row of the chunk
                let (bmp, bsh_i, mw_i) = match &a.route {
                    Some(rt) => {
                        let ik = {
                            let r = st.hyb.route.get_mut(&key).ok_or("index keys missing")?;
                            r.next_pos = pos0 + b;
                            r.ik.ptr
                        };
                        let bx32 = st.scr(c, "hb_x32", b * hidden * 4)?;
                        let braw = st.scr(c, "hb_rraw", b * (nkv + 1) * hd * 4)?;
                        let biq = st.scr(c, "hb_riq", b * nkv * hd * 4)?;
                        let bbm = st.scr(c, "hb_rbm", b * nkv * ROUTE_WORDS * 4)?;
                        let (blk_i, pre_i, loc_i, rem_i, mw_i, pos_i) = (rt.block as i32, rt.prefix as i32, rt.local as i32, rt.remote as i32, ROUTE_WORDS as i32, pos0 as i32);
                        unsafe {
                            c.launch(fx.rmsnorm, (b as u32, 1), 256, 0, kargs!(bh, pl.in_norm.ptr, bx32, hid_i, eps, gemma_i, zero_i, nul, nul, nul, zero_i))?;
                            c.launch(fx.route_proj, (((nkv + 1) * hd).div_ceil(8) as u32, b as u32), 256, 0, kargs!(bx32, hid_i, rt.wq.ptr, rt.wk.ptr, braw, nkv_i, pos_i, blk_i, pre_i, loc_i, rem_i, nul))?;
                            c.launch(fx.route_put, ((nkv + 1) as u32, b as u32), hd as u32, 0, kargs!(braw, rt.qn.ptr, rt.kn.ptr, tabl, ik, biq, pos_i, nkv_i, half_i, eps, nul, blk_i, pre_i, loc_i, rem_i))?;
                            // the candidates of the chunk's last row bound the grid; none while
                            // every block is routed
                            let local0 = ((pos0 + b - 1) / rt.block + 1).saturating_sub(rt.local);
                            let nblk = local0.max(rt.prefix + 1);
                            let nblk_i = nblk as i32;
                            let bsc = st.scr(c, "hb_rsc", b * nkv * nblk * 4)?;
                            if local0 > rt.prefix + rt.remote {
                                c.launch(fx.route_score, ((local0 - rt.prefix) as u32, b as u32), 128, 0, kargs!(biq, ik, bsc, pos_i, nkv_i, blk_i, pre_i, loc_i, rem_i, nblk_i, pre_i, nul))?;
                            }
                            c.launch(fx.route_sel, (nkv as u32, b as u32), 32, 0, kargs!(bsc, bbm, pos_i, nkv_i, blk_i, pre_i, loc_i, rem_i, mw_i, nblk_i, nul))?;
                        }
                        (bbm, rt.bshift(), mw_i)
                    }
                    None => (0u64, 0i32, 0i32),
                };
                let lda = nkv * hd;
                let grow = hpk * hd;
                let mut b0 = 0usize;
                // a sliding window: the block's keys start where its first row's window does
                let win = a.window.unwrap_or(0);
                // the most keys a block of this prompt reads: a window's, an indexed layer's before its index takes over
                let reach = match a.mla.as_ref().and_then(|m| m.dsa.as_ref()) {
                    _ if win > 0 => win + b.min(att_rows()),
                    Some(d) => d.topk.max(pos0 + b),
                    None => usize::MAX,
                };
                while b0 < b {
                    let p0 = pos0 + b0;
                    let col_base = if win > 0 { m_base.max((p0 + 1).saturating_sub(win)) } else { m_base };
                    let (kpw, vpw) = (kp + ((col_base - m_base) * lda * 2) as u64, vp + ((col_base - m_base) * lda * 2) as u64);
                    let fit = |n: usize| (p0 + n - col_base) * n * nh * 4 <= 384 << 20;
                    let mut bn = (b - b0).min(att_rows());
                    while bn > 64 && !fit(bn) {
                        bn = bn.div_ceil(2);
                    }
                    let l_rows = p0 + bn - col_base;
                    let cols = bn * hpk;
                    let whole = (hint.max(pos0 + b).min(reach) * b.min(att_rows()) * nh * 4).min(400 << 20);
                    let bs = st.scr(c, "hb_s", (nkv * l_rows * cols * 4).max(whole))?;
                    let bp = st.scr(c, "hb_p", (nkv * l_rows * cols * 2).max(whole / 2))?;
                    let (l_i, p0_i, cb_i, hpk_i) = (l_rows as i32, p0 as i32, col_base as i32, hpk as i32);
                    let (cols_i, istride, win_i) = (cols as i32, (b * hpk) as i32, win as i32);
                    let isum = bis + (b0 * hpk * 4) as u64;
                    // the mirrors hold f16 rows: both GEMMs on f16 operands
                    // (the query copy and the exponentials), f32 out
                    // MLA's own softmax scale (1/sqrt(rope + nope), YaRN-corrected)
                    let scale_l = a.mla.as_ref().map_or(plan.scale, |m| m.scale);
                    unsafe {
                        gemm_batched_h(c, true, l_rows, cols, hd, scale_l, kpw, lda, hd, qgh + (b0 * grow * 2) as u64, hd, b * grow, bs, l_rows, l_rows * cols, nkv)?;
                        let sinkp = a.sink.as_ref().map_or(0u64, |b| b.ptr);
                        let brow_i = b0 as i32;
                        c.launch(fx.softmax_h, ((nkv * cols) as u32, 1), 256, 0, kargs!(bs, bp, isum, l_i, p0_i, cb_i, hpk_i, cols_i, istride, win_i, sinkp, bmp, bsh_i, mw_i, brow_i, nkv_i))?;
                        gemm_batched_h(c, false, hd, cols, l_rows, 1.0, vpw, lda, hd, bp, l_rows, l_rows * cols, aog + (b0 * grow * 4) as u64, hd, b * grow, nkv)?;
                    }
                    b0 += bn;
                }
                let n_ao = (b * nh * hd) as u64;
                let gate_p = if a.gated { gt } else { 0u64 };
                unsafe {
                    c.launch(fx.attn_out, (n_ao.div_ceil(256) as u32, 1), 256, 0, kargs!(aog, bis, gate_p, bao, nh_i, b_i, one))?;
                }
                }
                // LFM3's head-wise gate: sigmoid(Wg · x) a head, from the
                // layer's normed rows
                if let Some((_, _, _, hgh)) = &a.hg {
                    let hgh = hgh.as_ref().ok_or("a head gate without its f16 copy on the prompt path")?;
                    let bg = st.scr(c, "hb_hg", b * nh * 4)?;
                    let hd_i = hd as i32;
                    unsafe {
                        c.gemm(true, false, nh, b, hidden, 1.0, hgh.ptr, hidden, bxn, hidden, 0.0, bg, nh, Gemm::Half)?;
                        c.launch(fx.head_gate_h, ((nh * hd).div_ceil(256) as u32, b as u32), 256, 0, kargs!(bao, bg, nh_i, hd_i, b_i))?;
                    }
                }
                bst(c, 5, tm)?;
                unsafe { prism_rows(c, plan, bao, bao, nh * hd, nh * hd, b)? };
                // MLA: the heads cut back to v wide for the output product
                let bao = match &a.mla {
                    Some(ml) => {
                        let cut = st.scr(c, "hb_aocut", b * nh * ml.vd * 2)?;
                        let tot = b * nh * ml.vd;
                        let (nh_i2, hd_i2, vd_i2) = (nh as i32, hd as i32, ml.vd as i32);
                        unsafe { c.launch(fx.mla_cut_h, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(bao, cut, b_i, nh_i2, hd_i2, vd_i2))? };
                        if a.ogate {
                            let og = st.scr(c, "hb_og", tot * 4)?;
                            let rfx = plan.hy4.as_ref().ok_or("Hy4-flash's kernels for many rows")?;
                            unsafe { rfx.gated(c, cut, og, tot)? };
                        }
                        cut
                    }
                    // a narrow V: the same cut to its width
                    None if a.vd < hd => {
                        let cut = st.scr(c, "hb_aocut", b * nh * a.vd * 2)?;
                        let tot = b * nh * a.vd;
                        let (nh_i2, hd_i2, vd_i2) = (nh as i32, hd as i32, a.vd as i32);
                        unsafe { c.launch(fx.mla_cut_h, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(bao, cut, b_i, nh_i2, hd_i2, vd_i2))? };
                        cut
                    }
                    None => bao,
                };
                match (pl.attn_out.as_deref(), mh) {
                    (_, Some((m, mp, r))) => {
                        mul(&a.o, bao, r.yo, hidden, 1.0, 0.0)?;
                        unsafe { mhc_out(c, fx, hidden, m, mp, r, false, b, pl.attn_out.as_deref().map(|w| (w, eps)))? };
                    }
                    (Some(w), None) => {
                        let by = st.scr(c, "hb_yo", b * hidden * 4)?;
                        mul(&a.o, bao, by, hidden, 1.0, 0.0)?;
                        unsafe { sandwich_rows(c, plan, w, bh, by, b)? };
                    }
                    (None, None) => mul(&a.o, bao, bh, hidden, 1.0, 1.0)?,
                }
            }
        }
        let inter = pl.inter;
        let bgu = st.scr(c, "hb_gu", b * 2 * inter * 4)?;
        let bmh = st.scr(c, "hb_mh", b * inter * 2)?;
        unsafe {
            if let Some((m, mp, r)) = mh {
                mhc_in(c, fx, hidden, m, mp, r, true, b)?;
            }
            c.launch(fx.rmsnorm, (b as u32, 1), 256, 0, kargs!(bh, pl.post_norm.ptr, bxn, hid_i, eps, gemma_i, one, nul, nul, nul, zero_i))?;
        }
        bst(c, 0, tm)?;
        // the shared expert, or the dense FFN: the gate/up pair as one GEMM,
        // its rows in the pair's order
        let dense_pair = pl.moe.as_ref().is_none_or(|m| m.shared);
        let dsh = match &pl.moe {
            // latent experts: the shared one's rows are the product the mixture's go onto
            Some(m) if dense_pair && m.latent.is_some() => mh.ok_or("latent experts outside the mHC streams")?.2.yo,
            Some(_) if dense_pair => st.scr(c, "hb_dsh", b * hidden * 4)?,
            _ => 0,
        };
        if dense_pair {
            unsafe { prism_rows(c, plan, bxn, bxn, hidden, hidden, b)? };
            let turn = pl.turn.zip(plan.turns.as_deref());
            if let Some((k, s)) = turn {
                s.take(c, k)?;
            }
            mul(&pl.gu, bxn, bgu, 2 * inter, 1.0, 0.0)?;
            if let Some((k, s)) = turn {
                if s.part.is_some() {
                    // gate and up lie by eights: the last channels' rows follow the first ones'
                    mul(s.take_tail(c, k)?, bxn, bgu + (pl.gu.rows * 4) as u64, 2 * inter, 1.0, 0.0)?;
                }
                s.give(c, k)?;
            }
            let tot = (b * inter) as u64;
            let (in_i, bb_i) = (inter as i32, b as i32);
            unsafe {
                let act_i = pl.gelu as i32;
                let lim = pl.lim;
                c.launch(fx.silu_pair, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(bgu, bmh, in_i, bb_i, act_i, lim))?;
            }
            bst(c, 6, tm)?;
            unsafe { prism_rows(c, plan, bmh, bmh, inter, inter, b)? };
            if pl.moe.is_some() {
                mul(&pl.down, bmh, dsh, hidden, 16.0, 0.0)?;
            } else if let Some((m, mp, r)) = mh {
                mul(&pl.down, bmh, r.yo, hidden, 16.0, 0.0)?;
                unsafe { mhc_out(c, fx, hidden, m, mp, r, true, b, pl.ffn_out.as_deref().map(|w| (w, eps)))? };
            } else if let Some(w) = pl.ffn_out.as_deref() {
                let by = st.scr(c, "hb_yo", b * hidden * 4)?;
                mul(&pl.down, bmh, by, hidden, 16.0, 0.0)?;
                unsafe { sandwich_rows(c, plan, w, bh, by, b)? };
            } else {
                mul(&pl.down, bmh, bh, hidden, 16.0, 1.0)?;
            }
        }
        if let Some((m, lt)) = pl.moe.as_ref().and_then(|m| m.latent.as_ref().map(|l| (m, l))) {
            // Hy4-flash: the experts read the rows in their latent and mix
            // there, the mixture's up projection joins the shared expert's rows
            let (mm, mp, r) = mh.ok_or("latent experts outside the mHC streams")?;
            let n = b * lt.dim;
            let (lx, acc) = (st.scr(c, "hb_lx", n * 4)?, st.scr(c, "hb_lacc", n * 4)?);
            let ach = st.scr(c, "hb_lach", n * 2)?;
            mul(&lt._mats.0, bxn, lx, lt.dim, 1.0, 0.0)?;
            unsafe {
                cu::memset_d8_async(acc, 0, n * 4, c.stream).map_err(derr)?;
                moe_grouped(c, st, plan, fx, m, bh, acc, 0, b, hidden, eps, gemma_i, pl.post_norm.ptr, layer_base + li, Some((lx, lt.dim)))?;
                let n64 = n as u64;
                c.launch(fx.to_half, (n.div_ceil(256) as u32, 1), 256, 0, kargs!(acc, ach, n64))?;
            }
            mul(&lt._mats.1, ach, r.yo, hidden, 1.0, if m.shared { 1.0 } else { 0.0 })?;
            unsafe { mhc_out(c, fx, hidden, mm, mp, r, true, b, pl.ffn_out.as_deref().map(|w| (w, eps)))? };
            bst(c, 6, tm)?;
        } else if let Some(m) = &pl.moe {
            // under mHC the mixture and the shared expert are the product the
            // merge takes (GLM-5.3), into a zeroed `yo`
            let into = match mh {
                Some((_, _, r)) => {
                    unsafe { cu::memset_d8_async(r.yo, 0, b * hidden * 4, c.stream).map_err(derr)? };
                    r.yo
                }
                None => bh,
            };
            unsafe { moe_grouped(c, st, plan, fx, m, bh, into, dsh, b, hidden, eps, gemma_i, pl.post_norm.ptr, layer_base + li, None)? };
            if let Some((mm, mp, r)) = mh {
                unsafe { mhc_out(c, fx, hidden, mm, mp, r, true, b, pl.ffn_out.as_deref().map(|w| (w, eps)))? };
            }
            bst(c, 6, tm)?;
        }
        if let Some(s) = pl.layer_scale {
            // Gemma-4's layer scalar on the whole residual row
            let tot = (b * hidden) as u64;
            unsafe { c.launch(fx.scale, (tot.div_ceil(256) as u32, 1), 256, 0, kargs!(bh, s, tot))? };
        }
        // a Looped Transformer's loop boundary: the final norm on the rows
        if let (true, Some(w)) = (plan.loop_norm.contains(&li), plan.loop_w.as_ref()) {
            let (nullp, zero_h) = (0u64, 0i32);
            unsafe { c.launch(fx.rmsnorm, (b as u32, 1), 256, 0, kargs!(bh, w.ptr, bh, hid_i, eps, gemma_i, zero_h, nullp, nullp, nullp, zero_h))? };
        }
        if tapping {
            if let Some(s) = want.iter().position(|&l| l == li) {
                // pageable: done when it returns
                unsafe { cu::memcpy_dtoh_async(&mut tapped[s * b * hidden..(s + 1) * b * hidden], bh, c.stream).map_err(derr)? };
            }
        }
    }
    if tapping {
        super::taps_put(tapped);
    }
    if !defer {
        unsafe { cu::memcpy_dtoh_async(h, bh, c.stream).map_err(derr)? };
    }
    let r = c.sync();
    mem_report(c, st, &format!("a prompt chunk of {b} rows at {pos0}"));
    r
}

/// After a verify window accepted rows `..= slot`: every GDN layer of the
/// sequence back to the window's start, the accepted rows replayed.
pub(super) fn spec_restore(kv_id: u64, slot: usize, base_pos: usize, expected: usize) -> bool {
    spec_restore_n(kv_id, slot, base_pos) == Some(expected)
}

/// GDN layers of the sequence on this thread's card.
pub(super) fn gdn_count(kv_id: u64) -> usize {
    super::ctx().map_or(0, |c| c.st.lock().unwrap().hyb.gdn.keys().filter(|k| k.0 == kv_id).count())
}

/// Every GDN layer of the sequence on this thread's card holds a snapshot at `pos`.
pub(super) fn gdn_snapshot_at(kv_id: u64, pos: usize) -> bool {
    let Some(c) = super::ctx() else { return false };
    let st = c.st.lock().unwrap();
    let mut keys = st.hyb.gdn.keys().filter(|k| k.0 == kv_id).peekable();
    keys.peek().is_some() && keys.all(|k| st.hyb.gdn[k].snap.as_ref().is_some_and(|s| s.0 == pos))
}

/// [`spec_restore`] on this thread's card: how many layers went back (`None`: the restore failed).
pub(super) fn spec_restore_n(kv_id: u64, slot: usize, base_pos: usize) -> Option<usize> {
    let c = super::ctx()?;
    let mut st = c.st.lock().unwrap();
    if c.current().is_err() {
        return None;
    }
    let st = &mut *st;
    let mut keys: Vec<(u64, usize)> = st.hyb.gdn.keys().filter(|k| k.0 == kv_id).copied().collect();
    keys.sort_unstable();
    let run = |st: &mut State| -> Res<usize> {
        let Some(fx) = st.hyb.funcs.values().next().cloned() else { return Ok(0) };
        // every layer with this window's tape, of one geometry
        let mut dims = None;
        let mut live = Vec::with_capacity(keys.len());
        for k in &keys {
            let gs = &st.hyb.gdn[k];
            let Some((p0, rows)) = gs.tape else { continue };
            if p0 != base_pos || slot >= rows {
                continue;
            }
            if dims.is_some_and(|d| d != (gs.dims, gs.t_stride)) {
                return Err("GDN layers of different geometry in one restore".into());
            }
            dims = Some((gs.dims, gs.t_stride));
            live.push(*k);
        }
        let Some(((nv, nk, dk, dv, kk), tstride)) = dims else { return Ok(0) };
        let cdim = 2 * nk * dk + nv * dv;
        let keep = slot + 1;
        // the table of the layers' pointers, made again when they change
        let fresh = st.hyb.rtabs.get(&kv_id).is_none_or(|(_, ks)| *ks != live);
        if fresh {
            let mut t = Vec::with_capacity(live.len() * 7);
            for k in &live {
                let gs = &st.hyb.gdn[k];
                t.extend([gs.s_save.ptr, gs.s.ptr, gs.t_cq.ptr, gs.t_gb.ptr, gs.ring_save.ptr, gs.ring.ptr, gs.t_qkv.ptr]);
            }
            st.hyb.rtabs.insert(kv_id, (Buf::from_slice(&t)?, live.clone()));
        }
        let tab = st.hyb.rtabs[&kv_id].0.ptr;
        let nl = live.len() as u32;
        let (keep_i, cd_i, nv_i, nk_i, dk_i, dv_i, kk_i, qs_i) =
            (keep as i32, cdim as i32, nv as i32, nk as i32, dk as i32, dv as i32, kk as i32, tstride as i32);
        unsafe {
            if dk == 128 && dv % 32 == 0 {
                c.launch_3d(fx.rs_scan4, ((nv * dv / 32) as u32, nl, 1), 128, 0, kargs!(tab, keep_i, cd_i, nv_i, nk_i, dv_i))?;
            } else {
                c.launch_3d(fx.rs_scan, (((nv * dv) as u32).div_ceil(8), nl, 1), 256, 0, kargs!(tab, keep_i, cd_i, nv_i, nk_i, dk_i, dv_i))?;
            }
            if kk > 1 {
                c.launch_3d(fx.rs_ring, ((cdim as u32).div_ceil(256), nl, 1), 256, 0, kargs!(tab, keep_i, qs_i, cd_i, kk_i))?;
            }
        }
        for k in &live {
            let gs = st.hyb.gdn.get_mut(k).unwrap();
            gs.next_pos = base_pos + keep;
            gs.tape = None;
        }
        Ok(live.len())
    };
    match run(st) {
        Ok(done) => Some(done),
        Err(e) => {
            tracing::error!("cuda GDN restore failed: {e}");
            None
        }
    }
}

/// The arm's kernels are compiled (a trunk plan was built).
/// A verify window over the far fields of `kv_id` kept `rows` rows: they move
/// into the window in order, each pushing the ring's oldest row into the far
/// sums once the ring is full (`nystrom.rs` advance, as a decode step does).
/// Drafts over a far field (`CMF_O1_SPEC=0` turns them off).
pub(crate) fn far_spec_on() -> bool {
    std::env::var("CMF_O1_SPEC").as_deref() != Ok("0")
}

/// A prompt read past a seal in chunks on the card (`CMF_O1_CHUNKS=0`: none).
pub(crate) fn far_chunks_on() -> bool {
    std::env::var("CMF_O1_CHUNKS").as_deref() != Ok("0")
}

pub(super) fn spec_commit(kv_id: u64, pos0: usize, rows: usize) -> bool {
    let Some(c) = super::ctx() else { return false };
    let mut st = c.st.lock().unwrap();
    if c.current().is_err() {
        return false;
    }
    let r = (|| -> Res<()> {
        let mut recs: Vec<i32> = Vec::new();
        // (layer key, record offset, the row to move, the ring slot it takes)
        let mut steps: Vec<((u64, usize), usize, usize, usize)> = Vec::new();
        let mut keys: Vec<(u64, usize)> = st.hyb.o1.keys().filter(|k| k.0 == kv_id).copied().collect();
        keys.sort_unstable();
        for key in keys {
            let d = st.hyb.o1.get_mut(&key).unwrap();
            let Some((base, n)) = d.spec.take() else { continue };
            for j in 0..rows.min(n) {
                let row = base + j;
                if d.win_len < d.w {
                    // the row is where the window's next slot is
                    debug_assert_eq!(row, d.ns + d.win_len);
                    d.win_len += 1;
                    continue;
                }
                let slot = d.ns + d.win_head;
                let keys_n = d.ns + d.w;
                let rb = attn_rb(keys_n);
                let ncap = keys_n.next_multiple_of(4096);
                let at = recs.len();
                recs.extend([(keys_n - 1) as i32, slot as i32, rb as i32, ncap as i32, (ncap.div_ceil(rb) + 1) as i32, 1, slot as i32, 1]);
                steps.push((key, at, row, slot));
                d.far_len += 1;
                d.win_head = (d.win_head + 1) % d.w;
            }
            d.next_pos = Some(pos0 + rows);
        }
        if steps.is_empty() {
            return Ok(());
        }
        let rb = st.scr(c, "hy_spec_ci", recs.len() * 4)?;
        unsafe { cu::memcpy_htod_async(rb, &recs, c.stream).map_err(derr)? };
        for (key, at, row, slot) in steps {
            let d = &st.hyb.o1[&key];
            let fx = st.hyb.funcs.get(&(d.hpk, d.hd)).ok_or("far field commit before the arm's kernels")?;
            let row_b = (d.nkv * d.hd * 2) as u64;
            let cip = rb + (at * 4) as u64;
            let (fm_i, nkv_i) = (d.m as i32, d.nkv as i32);
            unsafe {
                // the oldest row into the far sums, then the kept row in its slot
                c.launch(fx.far_insert, ((d.nkv * d.hpk * d.m).div_ceil(8) as u32, 1), 256, 0, kargs!(d.nk.ptr, d.nv.ptr, d.qt.ptr, d.mz.ptr, d.th.ptr, cip, fm_i, nkv_i, d.scale))?;
                cu::memcpy_dtod_async(d.nk.ptr + slot as u64 * row_b, d.nk.ptr + row as u64 * row_b, row_b as usize, c.stream).map_err(derr)?;
                cu::memcpy_dtod_async(d.nv.ptr + slot as u64 * row_b, d.nv.ptr + row as u64 * row_b, row_b as usize, c.stream).map_err(derr)?;
            }
        }
        Ok(())
    })();
    match r {
        Ok(()) => true,
        Err(e) => {
            tracing::error!("cuda hybrid: far field commit: {e}");
            false
        }
    }
}

pub(super) fn kernels_ready(st: &State) -> bool {
    !st.hyb.funcs.is_empty()
}

/// A recurrent state of this sequence lives on the card.
pub(super) fn state_resident(st: &State, kv_id: u64, layer: usize) -> bool {
    st.hyb.gdn.contains_key(&(kv_id, layer))
}

/// A GDN layer's state back to the host, `[ring | S]` as the host keeps it.
pub(super) fn gdn_state_read(c: &Ctx, st: &State, kv_id: u64, layer: usize) -> Option<Vec<f32>> {
    let gs = st.hyb.gdn.get(&(kv_id, layer))?;
    let (nv, nk, dk, dv, kk) = gs.dims;
    let cdim = 2 * nk * dk + nv * dv;
    let ring_n = (kk - 1) * cdim;
    let mut out = vec![0f32; ring_n + nv * dk * dv];
    unsafe {
        if ring_n > 0 {
            cu::memcpy_dtoh_async(&mut out[..ring_n], gs.ring.ptr, c.stream).ok()?;
        }
        cu::memcpy_dtoh_async(&mut out[ring_n..], gs.s.ptr, c.stream).ok()?;
    }
    c.sync().ok()?;
    Some(out)
}

/// The far fields of a sequence's sealed layers leave the card.
pub(super) fn drop_far(c: &Ctx, st: &mut State, kv_id: u64) {
    st.hyb.o1.retain(|&(id, _), d| {
        if id == kv_id {
            c.kv_bytes.fetch_sub(d.bytes, Ordering::Relaxed);
        }
        id != kv_id
    });
}

/// Every sequence's index caches, a layer at a time, in bytes.
pub(super) fn index_bytes(st: &State) -> Vec<(u64, usize)> {
    st.hyb.dsa.iter().map(|(k, d)| (k.0, d.bytes as usize)).collect()
}

/// Drop a sequence's recurrent states.
/// `super::kv_trim` on one card.
pub(super) fn trim(c: &Ctx, st: &mut State, kv_id: u64, dense: usize) -> Res<()> {
    c.sync()?;
    let past = |st: &State, k: &(u64, usize)| st.hyb.dsa.get(k).is_some_and(|d| d.next_pos >= dense);
    let keys: Vec<(u64, usize)> = st.kv.keys().filter(|k| k.0 == kv_id).copied().collect();
    for key in keys {
        if past(st, &key) {
            if let Some(m) = st.kv.remove(&key) {
                c.kv_bytes.fetch_sub((m.cap * m.row * 8) as u64, Ordering::Relaxed);
            }
            st.hyb.half.remove(&key);
        } else if let Some(m) = st.kv.get_mut(&key) {
            m.trim(c)?;
        }
    }
    Ok(())
}

pub(super) fn reset(c: &Ctx, st: &mut State, kv_id: u64) {
    st.hyb.rtabs.remove(&kv_id);
    // a stack with an indexer takes a new id for every conversation (`hy4::State::reset`): the graphs of this one are never
    // replayed again. (Other pipelines keep one id, and their graphs hold.)
    if st.hyb.dsa.keys().any(|&(id, _)| id == kv_id) {
        st.hyb.graphs.retain(|k, _| k.1 != kv_id);
    }
    st.hyb.route.retain(|&(id, _), r| {
        if id == kv_id {
            c.kv_bytes.fetch_sub(r.bytes, Ordering::Relaxed);
        }
        id != kv_id
    });
    st.hyb.dsa.retain(|&(id, _), d| {
        if id == kv_id {
            c.kv_bytes.fetch_sub(d.bytes, Ordering::Relaxed);
        }
        id != kv_id
    });
    drop_far(c, st, kv_id);
    st.hyb.gdn.retain(|&(id, _), g| {
        if id == kv_id {
            let (nv, nk, dk, dv, kk) = g.dims;
            let cdim = 2 * nk * dk + nv * dv;
            let ring_n = (kk - 1) * cdim;
            let s_n = nv * dk * dv;
            c.kv_bytes.fetch_sub(((s_n * 2 + ring_n * 2 + NMAX * (2 * cdim + 2 * nv)) * 4) as u64, Ordering::Relaxed);
            if g.snap.is_some() {
                c.kv_bytes.fetch_sub(((s_n + ring_n.max(1)) * 4) as u64, Ordering::Relaxed);
            }
        }
        id != kv_id
    });
}

/// Copy every GDN state of the sequence, all at prompt position `pos`, to
/// its snapshot (a device-to-device copy on the stream, after the prompt
/// rows before it). False when a layer is elsewhere or none is resident.
pub(super) fn gdn_snapshot(kv_id: u64, pos: usize) -> bool {
    let Some(c) = super::ctx() else { return false };
    let mut st = c.st.lock().unwrap();
    if c.current().is_err() {
        return false;
    }
    let run = |st: &mut State| -> Res<bool> {
        let keys: Vec<(u64, usize)> = st.hyb.gdn.keys().filter(|k| k.0 == kv_id).copied().collect();
        if keys.is_empty() || keys.iter().any(|k| st.hyb.gdn[k].next_pos != pos) {
            return Ok(false);
        }
        for k in keys {
            let gs = st.hyb.gdn.get_mut(&k).unwrap();
            let (nv, nk, dk, dv, kk) = gs.dims;
            let ring_n = (kk - 1) * (2 * nk * dk + nv * dv);
            let s_n = nv * dk * dv;
            if gs.snap.is_none() {
                let (bs, br) = (Buf::new(s_n * 4)?, Buf::new(ring_n.max(1) * 4)?);
                c.kv_bytes.fetch_add(((s_n + ring_n.max(1)) * 4) as u64, Ordering::Relaxed);
                gs.snap = Some((0, bs, br));
            }
            let (at, bs, br) = gs.snap.as_mut().unwrap();
            unsafe {
                cu::memcpy_dtod_async(bs.ptr, gs.s.ptr, s_n * 4, c.stream).map_err(derr)?;
                if ring_n > 0 {
                    cu::memcpy_dtod_async(br.ptr, gs.ring.ptr, ring_n * 4, c.stream).map_err(derr)?;
                }
            }
            *at = pos;
        }
        Ok(true)
    };
    run(&mut st).unwrap_or_else(|e| {
        tracing::warn!("cuda GDN snapshot failed: {e}");
        false
    })
}

/// Every GDN state of the sequence back to its snapshot at `pos`; the
/// attention mirrors rewind themselves when the next call starts there.
/// False (nothing changed) unless every layer holds a snapshot at `pos`.
pub(super) fn gdn_snapshot_restore(kv_id: u64, pos: usize) -> bool {
    let Some(c) = super::ctx() else { return false };
    let mut st = c.st.lock().unwrap();
    if c.current().is_err() {
        return false;
    }
    let run = |st: &mut State| -> Res<bool> {
        let keys: Vec<(u64, usize)> = st.hyb.gdn.keys().filter(|k| k.0 == kv_id).copied().collect();
        if keys.is_empty() || keys.iter().any(|k| st.hyb.gdn[k].snap.as_ref().is_none_or(|s| s.0 != pos)) {
            return Ok(false);
        }
        for k in keys {
            let gs = st.hyb.gdn.get_mut(&k).unwrap();
            let (nv, nk, dk, dv, kk) = gs.dims;
            let ring_n = (kk - 1) * (2 * nk * dk + nv * dv);
            let s_n = nv * dk * dv;
            let (_, bs, br) = gs.snap.as_ref().unwrap();
            unsafe {
                cu::memcpy_dtod_async(gs.s.ptr, bs.ptr, s_n * 4, c.stream).map_err(derr)?;
                if ring_n > 0 {
                    cu::memcpy_dtod_async(gs.ring.ptr, br.ptr, ring_n * 4, c.stream).map_err(derr)?;
                }
            }
            gs.next_pos = pos;
            gs.tape = None;
        }
        Ok(true)
    };
    run(&mut st).unwrap_or_else(|e| {
        tracing::warn!("cuda GDN snapshot restore failed: {e}");
        false
    })
}

/// y [n][rows] = W x [n][cols] on the card for a q4tp graph weight (the
/// tensor-core kernel, NMAX rows a launch): an MTP draft block's input
/// projection, done where the rest of the draft runs.
pub(super) fn rows_matvec(model: &Arc<CmfModel>, gw: &GraphW, rows: usize, cols: usize, x: &[f32], n: usize, y: &mut [f32]) -> Res<()> {
    let c = super::ctx().ok_or("no CUDA context")?;
    if gw.kind != 6 || x.len() < n * cols || y.len() < n * rows || cols % 32 != 0 {
        return Err("rows_matvec: a q4tp weight and rows of its width".into());
    }
    let mut st = c.st.lock().unwrap();
    c.current()?;
    let st = &mut *st;
    let m = hmat(c, st, model, gw, rows, cols)?;
    let fx = match st.hyb.funcs.values().next() {
        Some(f) => f.clone(),
        None => return Err("rows_matvec before the first hybrid plan".into()),
    };
    let xin = st.scr(c, "hy_rx", NMAX * cols * 4)?;
    let yout = st.scr(c, "hy_ry", NMAX * rows * 4)?;
    let p0 = st.scr(c, "hy_rp0", NMAX * cols * 2)?;
    let p1 = st.scr(c, "hy_rp1", NMAX * cols * 2)?;
    let p2 = st.scr(c, "hy_rp2", NMAX * cols * 2)?;
    let key = (model.uid(), gw.idx);
    if st.hyb.rowsets.get(&key).is_none_or(|(_, yp)| *yp != yout) {
        let ms = mmaset(&[(&m, yout, 0, rows, rows)])?;
        st.hyb.rowsets.insert(key, (ms, yout));
    }
    let (ms, _) = &st.hyb.rowsets[&key];
    let planes = Planes { p0, p1, p2, stride: cols };
    let mut done = 0;
    while done < n {
        let k = (n - done).min(NMAX);
        unsafe {
            cu::memcpy_htod_async(xin, &x[done * cols..(done + k) * cols], c.stream).map_err(derr)?;
            split(c, &fx, &planes, xin, cols, cols, k)?;
            ms.run(c, &fx, &planes, cols, k)?;
            cu::memcpy_dtoh_async(&mut y[done * rows..(done + k) * rows], yout, c.stream).map_err(derr)?;
        }
        c.sync()?;
        done += k;
    }
    Ok(())
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expert_stream_leaves_room_for_the_token_plans_dense_head() {
        // MiniCPM-o Q4TP: prompt without logits, then a Q8_2f head on
        // the first token. 4862 aligned slots fit by free bytes alone.
        let slot = 27usize << 16;
        let rows = 248168u64;
        let cols = 2048u64;
        let head = rows * cols + 2 * (rows + cols);
        let (held, budget) = (1_350_000_000u64, 10_300_000_000u64);
        let keep = (1536usize << 20) + head as usize;
        let free = keep + 4862 * slot;
        assert!(held + (free - keep) as u64 + head > budget);
        let slots = stream_room(free, keep, held, budget, head) / slot;
        assert!(slots > 0 && slots < 4862);
        let used = held + (slots * slot) as u64 + head;
        assert!(used <= budget && used + slot as u64 > budget);
    }

    #[test]
    fn expert_stream_does_not_subtract_the_head_twice() {
        // The device reserve already includes the physical allocation.
        assert_eq!(stream_room(1000, 300, 100, 1000, 150), 700);
        // A cached, tensor-core or already placed head needs no late upload.
        assert_eq!(stream_room(1000, 300, 900, 1000, 0), 700);
        assert_eq!(stream_room(1000, 300, 900, 1000, 101), 0);
        assert_eq!(stream_room(200, 300, 100, 1000, 150), 0);
    }

    #[test]
    fn expert_stream_reserves_only_missing_omni_planes() {
        let mib = 1usize << 20;
        // A cold AP plus voice pack and the same plan after AP warm-up
        // leave the same space for slots; free already fell by 1400 MiB.
        let cold = omni_extra(1536 * mib, 2200 * mib);
        let warm = omni_extra(1536 * mib, 800 * mib);
        assert_eq!(cold, (2200 - 512) * mib);
        assert_eq!(cold - warm, 1400 * mib);
        assert_eq!(omni_extra(1536 * mib, 0), 0);
        assert_eq!(omni_extra(3072 * mib, 1800 * mib), 0);
        assert_eq!(omni_extra(360 * mib, 400 * mib), 400 * mib);
    }

    #[test]
    fn expert_stream_leaves_room_for_a_long_omni_call() {
        // Ten full-attention layers, two KV heads of 256, including mirror slack.
        let per = 10 * 2 * 256 * 4 * 9 / 8;
        let mib = 1 << 20;
        let growth = |rows, cached| omni_context_growth(rows, per, 16, 128, cached);
        assert_eq!(growth(4096, (0, 0)), 0);
        assert_eq!(growth(32768, (0, 0)), (540 + 192 + 96) * mib);
        assert_eq!(growth(32768, (256 * mib, 128 * mib)), 540 * mib);
        assert_eq!(growth(32768, (0, 128 * mib)), (540 + 192) * mib);
    }

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed >> 33
    }

    /// A q4tp payload of random nibbles, codes and row params.
    fn payload(rows: usize, cols: usize, seed: &mut u64) -> Vec<u8> {
        let (_, codes_off, stride) = cortiq_core::quant::q4tp_sections(rows, cols);
        let mut b: Vec<u8> = (0..codes_off + rows * stride).map(|_| lcg(seed) as u8).collect();
        let (params_off, _, _) = cortiq_core::quant::q4tp_sections(rows, cols);
        for r in 0..rows {
            // finite params: f16 lo in [-12, -4], step in [0, 0.25]
            let lo = cortiq_core::quant::f32_to_f16(-12.0 + 8.0 * (lcg(seed) % 1000) as f32 / 1000.0);
            let st = cortiq_core::quant::f32_to_f16(0.25 * (lcg(seed) % 1000) as f32 / 1000.0);
            b[params_off + r * 4..params_off + r * 4 + 2].copy_from_slice(&lo.to_le_bytes());
            b[params_off + r * 4 + 2..params_off + r * 4 + 4].copy_from_slice(&st.to_le_bytes());
        }
        b
    }

    /// A repacked q2tp matrix of random codes (`aff`: the affine form).
    fn q2_mat(c: &Ctx, fx: &HFuncs, rows: usize, cols: usize, aff: bool, seed: &mut u64) -> DevMat {
        use cortiq_core::quant::{f32_to_f16, q2tp_sections};
        let (po, co, stride) = q2tp_sections(rows, cols);
        let mut b: Vec<u8> = (0..co + rows * stride).map(|_| lcg(seed) as u8).collect();
        for r in 0..rows {
            b[po + r * 4..po + r * 4 + 2].copy_from_slice(&f32_to_f16(-9.0 + (r % 5) as f32 * 0.1).to_le_bytes());
            b[po + r * 4 + 2..po + r * 4 + 4].copy_from_slice(&f32_to_f16(0.05).to_le_bytes());
        }
        let (w, a0, a1) = repack2_on_card(c, fx, &[&b], rows, rows, cols).unwrap();
        DevMat { kind: if aff { 9 } else { 1 }, rows, cols, held: (w.bytes + a0.bytes + a1.bytes) as u64, w: Arc::new(w), aux0: Some(a0), aux1: Some(a1) }
    }

    /// The attention of a window's rows together against `hy_scores` and `hy_values`: a chain, a tree of drafts and a
    /// sliding window, and a row's output the same bits alone as in the window.
    #[test]
    fn card_attention_of_a_window_matches_the_row_by_row_one() {
        use cortiq_core::quant::f32_to_f16;
        let Some(c) = super::super::ctx() else { return };
        c.current().unwrap();
        for (hpk, hd, nkv) in [(4usize, 64usize, 2usize), (13, 128, 4)] {
            let fx = load_funcs(c, hpk, hd).unwrap();
            let Some([fs, fv]) = fx.ints.as_ref().and_then(|t| t.attn) else { return };
            let (nh, scale, mut seed) = (hpk * nkv, 1.0 / (hd as f32).sqrt(), 5u64);
            let mut val = |size: f32| ((lcg(&mut seed) % 20001) as f32 / 10000.0 - 1.0) * size;
            for (n0, win, tree) in [(5usize, 0usize, false), (700, 0, false), (700, 0, true), (1111, 300, false)] {
                let (cap, rb, ncap) = (n0 + NMAX, 64usize, 4096usize);
                let nbcap = ncap / rb;
                let half = |v: Vec<f32>| -> Vec<u8> { v.into_iter().flat_map(|x| f32_to_f16(x).to_le_bytes()).collect() };
                let k = Buf::from_slice(&half((0..cap * nkv * hd).map(|_| val(3.0)).collect())).unwrap();
                let v = Buf::from_slice(&half((0..cap * nkv * hd).map(|_| val(2.0)).collect())).unwrap();
                // [nkv][NMAX][hpk][hd]
                let q: Vec<f32> = (0..nh * NMAX * hd).map(|_| val(3.0)).collect();
                let f = |b: usize| Buf::new(b * 4).unwrap();
                let (s, mx, p, e) = (f(NMAX * nh * ncap), f(NMAX * nh * nbcap), f(NMAX * nbcap * nh * hd), f(NMAX * nbcap * nh));
                let (p0, p1) = (f(NMAX * nh * hd), f(NMAX * nh * hd));
                let mut run = |mm: bool, first: usize, n: usize| -> Vec<f32> {
                    let mut ci = vec![(n0 + first) as i32, 0, rb as i32, ncap as i32, nbcap as i32, 0, if tree { 8 } else { 0 }, win as i32];
                    // every row a child of the row two before it
                    ci.extend((0..16).map(|r: i32| (0..=r).filter(|i| (r - i) % 2 == 0).fold(0, |a, i| a | 1 << i)));
                    ci.extend((0..16).map(|r: i32| r / 2));
                    let cib = Buf::from_slice(&ci).unwrap();
                    let qg: Vec<f32> = (0..nkv).flat_map(|g| q[(g * NMAX + first) * hpk * hd..(g * NMAX + first + n) * hpk * hd].iter().copied()).collect();
                    let qg = Buf::from_slice(&qg).unwrap();
                    let (nkv_i, n_i, rb_i, nc_i, nb_i, n0_i, z, nul) = (nkv as i32, n as i32, rb as i32, ncap as i32, nbcap as i32, (n0 + first) as i32, 0i32, 0u64);
                    let (nh_i, ps) = (nh as i32, (nh * hd) as i32);
                    let nblk = (n0 + first + n).div_ceil(rb) as u32;
                    unsafe {
                        if mm {
                            let grid = ((n * hpk).div_ceil(32) as u32, nblk, nkv as u32);
                            c.launch_3d(fs, grid, 256, 0, kargs!(qg.ptr, k.ptr, s.ptr, mx.ptr, nkv_i, scale, n_i, cib.ptr)).unwrap();
                            c.launch_3d(fv, grid, 256, 0, kargs!(s.ptr, mx.ptr, v.ptr, p.ptr, e.ptr, nkv_i, n_i, cib.ptr)).unwrap();
                        } else {
                            let grid = (nblk, nkv as u32, n as u32);
                            c.launch_3d(fx.scores, grid, 256, 0, kargs!(qg.ptr, k.ptr, s.ptr, mx.ptr, n0_i, z, nkv_i, scale, rb_i, nc_i, nb_i, n_i, cib.ptr, nul, z, z)).unwrap();
                            c.launch_3d(fx.values, grid, 256, 0, kargs!(s.ptr, mx.ptr, v.ptr, p.ptr, e.ptr, n0_i, z, nkv_i, rb_i, nc_i, nb_i, n_i, cib.ptr, nul, nul, z, z)).unwrap();
                        }
                        c.launch(fx.finish, (nh as u32, n as u32), 256, 0, kargs!(p.ptr, e.ptr, nul, p0.ptr, p1.ptr, nul, ps, n0_i, rb_i, nh_i, nb_i, cib.ptr, nul)).unwrap();
                    }
                    c.sync().unwrap();
                    let bf = |b: &Buf| down::<u16>(c, b, n * nh * hd).into_iter().map(|x| f32::from_bits((x as u32) << 16)).collect::<Vec<_>>();
                    bf(&p0).into_iter().zip(bf(&p1)).map(|(a, b)| a + b).collect()
                };
                let (want, got) = (run(false, 0, NMAX), run(true, 0, NMAX));
                for r in 0..NMAX {
                    let at = r * nh * hd..(r + 1) * nh * hd;
                    let err: f64 = got[at.clone()].iter().zip(&want[at.clone()]).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
                    let all: f64 = want[at].iter().map(|b| (*b as f64).powi(2)).sum();
                    let e = (err / all).sqrt();
                    assert!(e < 5e-6, "{nh}x{hd} after {n0}, window {win}, tree {tree}, row {r}: {e:.2e} off");
                }
                if !tree {
                    for (j, n) in [(0usize, 1usize), (7, 1), (15, 1), (3, 8)] {
                        assert!(run(true, j, n) == got[j * nh * hd..(j + n) * nh * hd], "{nh}x{hd} after {n0}, window {win}: rows {j}..{} change", j + n);
                    }
                }
            }
        }
    }

    /// The integer tiles against the bf16 ones (`card_*_match_the_host` hold those to the host) by codec, and a row's
    /// output the same bits in a window of any size.
    #[test]
    fn card_int_tiles_match_the_bf16_tiles() {
        use cortiq_core::quant::f32_to_f16;
        let Some(c) = super::super::ctx() else { return };
        c.current().unwrap();
        let fx = load_funcs(c, 4, 64).unwrap();
        if fx.ints.is_none() {
            return;
        }
        let mut seed = 77u64;
        for (rows, cols) in [(40usize, 512usize), (256, 6656), (2304, 4096)] {
            let q4b = payload(rows, cols, &mut seed);
            let (w4, a0, a1) = repack_on_card(c, &fx, &[&q4b], rows, rows, cols).unwrap();
            let q4 = DevMat { kind: 6, rows, cols, held: 0, w: Arc::new(w4), aux0: Some(a0), aux1: Some(a1) };
            let mut i8m = |kind: u8, fields: usize| {
                let r = if kind == 15 { rows / 2 } else { rows };
                let body: Vec<u8> = (0..r * cols).map(|_| lcg(&mut seed) as u8).collect();
                let rs: Vec<u8> = (0..r).flat_map(|i| f32_to_f16(0.001 + 0.0001 * (i % 7) as f32).to_le_bytes()).collect();
                let cf = |o: usize| -> Vec<u8> { (0..cols).flat_map(|k| f32_to_f16(0.5 + 0.03 * ((k + o) % 11) as f32).to_le_bytes()).collect() };
                let (ca, cb) = (cf(1), cf(4));
                let fa = (fields > 0).then_some(&ca[..]);
                let one = [(&body[..], &rs[..], fa)];
                let two = [(&body[..], &rs[..], fa), (&body[..], &rs[..], Some(&cb[..]))];
                let t = repack8_on_card(c, &fx, if kind == 15 { &two } else { &one }, rows, cols).unwrap();
                DevMat { kind, rows, cols, held: 0, aux0: t.2, aux1: Some(t.1), w: Arc::new(t.0) }
            };
            let (r8, f8) = (i8m(5, 0), i8m(5, 1));
            let mut all = vec![("q4tp", q4), ("q8_row", r8), ("q8_2f", f8)];
            if rows % 16 == 0 {
                all.push(("q8_2f pair", i8m(15, 2)));
            }
            all.push(("q2tp", q2_mat(c, &fx, rows, cols, false, &mut seed)));
            all.push(("q2tp affine", q2_mat(c, &fx, rows, cols, true, &mut seed)));
            // rows of very different size, one value far above its group's others, a row of zeros
            let mut x: Vec<f32> = (0..NMAX * cols).map(|i| ((lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0) * 10f32.powi((i / cols) as i32 % 7 - 3)).collect();
            x[3 * cols + 5] *= 300.0;
            x[2 * cols..3 * cols].fill(0.0);
            let xb = Buf::from_slice(&x).unwrap();
            let pl = |_: ()| Buf::new(NMAX * cols * 2 + 64).unwrap();
            let (p0, p1, p2) = (pl(()), pl(()), pl(()));
            unsafe { split(c, &fx, &Planes { p0: p0.ptr, p1: p1.ptr, p2: p2.ptr, stride: cols }, xb.ptr, cols, cols, NMAX).unwrap() };
            let y = Buf::new(NMAX * rows * 4 + 64).unwrap();
            for (name, m) in &all {
                let set = mmaset(&[(m, y.ptr, 0, rows, rows)]).unwrap();
                let at = |j: usize| Planes { p0: p0.ptr + (j * cols * 2) as u64, p1: p1.ptr + (j * cols * 2) as u64, p2: p2.ptr, stride: cols };
                unsafe { set.run_at(c, &fx, &at(0), cols, NMAX, 0).unwrap() };
                c.sync().unwrap();
                let want = down::<f32>(c, &y, NMAX * rows);
                let mut first: Option<Vec<f32>> = None;
                for ks in [1usize, 2, 4] {
                    let run = |j: usize, n: usize| {
                        unsafe { set.run_int(c, &fx, &at(j), cols, n, false, ks).unwrap() };
                        c.sync().unwrap();
                        down::<f32>(c, &y, n * rows)
                    };
                    let got = run(0, NMAX);
                    let same = first.get_or_insert_with(|| got.clone());
                    assert!(*same == got, "{name} {rows}x{cols}: {ks} tiles a block change the sums");
                    for j in 0..NMAX {
                        let (a, b) = (&got[j * rows..(j + 1) * rows], &want[j * rows..(j + 1) * rows]);
                        let err: f64 = a.iter().zip(b).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
                        let all: f64 = b.iter().map(|b| (*b as f64).powi(2)).sum();
                        let e = (err / all.max(1e-30)).sqrt();
                        assert!(e < 2e-4, "{name} {rows}x{cols}, {ks} tiles a block, row {j}: {e:.2e} off the bf16 tiles");
                    }
                    for (j, n) in [(0usize, 1usize), (3, 1), (5, 3), (4, 6), (1, 11)] {
                        assert!(run(j, n) == got[j * rows..(j + n) * rows], "{name} {rows}x{cols}, {ks} tiles a block: rows {j}..{} change in a window of {n}", j + n);
                    }
                }
            }
        }
    }

    /// The tile matvec's speed by codec (q1, q4tp, q2tp), shape, window rows and
    /// launch shape: the numbers behind `MmaSet`'s KS / TB choices
    /// (`bench_tile_matvec -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn bench_tile_matvec() {
        use cortiq_core::quant::f32_to_f16;
        let Some(c) = super::super::ctx() else { return };
        c.current().unwrap();
        let fx = load_funcs(c, 4, 64).unwrap();
        let mut seed = 5u64;
        // `CMF_BENCH_SHAPES=4608x5120,5120x2304`: other shapes (a model's own);
        // `CMF_BENCH_CODECS=q4tp`, `CMF_BENCH_N=1`: fewer codecs and rows
        let shapes: Vec<(usize, usize)> = std::env::var("CMF_BENCH_SHAPES")
            .ok()
            .map(|v| v.split(',').filter_map(|s| s.split_once('x').and_then(|(r, c)| Some((r.trim().parse().ok()?, c.trim().parse().ok()?)))).collect())
            .unwrap_or_else(|| vec![(34816, 5120), (5120, 17408), (10240, 5120), (4096, 2048), (2048, 2048)]);
        let codecs = std::env::var("CMF_BENCH_CODECS").ok();
        let ns: Vec<usize> = std::env::var("CMF_BENCH_N").ok().map(|v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect()).unwrap_or_else(|| vec![1, 4, 8]);
        assert!(!ns.is_empty() && ns.iter().all(|n| (1..=NMAX).contains(n)), "CMF_BENCH_N must be in 1..=16");
        assert!(!shapes.is_empty(), "no CMF_BENCH_SHAPES");
        for (rows, cols) in shapes {
            assert!(rows > 0 && rows % 16 == 0 && cols > 0 && cols % 32 == 0, "expected complete 16x32 tiles");
            let q1b: Vec<u8> = (0..rows * cols / 32)
                .flat_map(|_| {
                    let mut v = f32_to_f16(0.002 + (lcg(&mut seed) % 1000) as f32 * 1e-5).to_le_bytes().to_vec();
                    v.extend((0..4).map(|_| lcg(&mut seed) as u8));
                    v
                })
                .collect();
            let (w1, s1) = repack1_on_card(c, &fx, &[&q1b], rows, rows, cols).unwrap();
            let m1 = DevMat { kind: 3, rows, cols, held: (w1.bytes + s1.bytes) as u64, w: Arc::new(w1.view(0, w1.bytes)), aux0: Some(s1.view(0, s1.bytes)), aux1: None };
            let q4b = payload(rows, cols, &mut seed);
            let (w4, a0, a1) = repack_on_card(c, &fx, &[&q4b], rows, rows, cols).unwrap();
            let m4 = DevMat { kind: 6, rows, cols, held: (w4.bytes + a0.bytes + a1.bytes) as u64, w: Arc::new(w4.view(0, w4.bytes)), aux0: Some(a0.view(0, a0.bytes)), aux1: Some(a1.view(0, a1.bytes)) };
            let m2 = q2_mat(c, &fx, rows, cols, false, &mut seed);
            let x: Vec<f32> = (0..NMAX * cols).map(|_| ((lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0) * 5.0).collect();
            let xb = Buf::from_slice(&x).unwrap();
            let pl = |_: ()| Buf::new(NMAX * cols * 2 + 64).unwrap();
            let (p0, p1, p2) = (pl(()), pl(()), pl(()));
            let planes = Planes { p0: p0.ptr, p1: p1.ptr, p2: p2.ptr, stride: cols };
            let y = Buf::new(NMAX * rows * 4 + 64).unwrap();
            unsafe { split(c, &fx, &planes, xb.ptr, cols, cols, NMAX).unwrap() };
            // int8 tiles with a column field (q8_2f), without (q8_row), and a
            // q8_2f gate/up pair (two fields)
            let i8b = |field: bool, seed: &mut u64| {
                let body: Vec<u8> = (0..rows * cols).map(|_| lcg(seed) as u8).collect();
                let rs: Vec<u8> = (0..rows).flat_map(|_| f32_to_f16(0.001).to_le_bytes()).collect();
                let cf: Option<Vec<u8>> = field.then(|| (0..cols).flat_map(|k| f32_to_f16(0.5 + 0.01 * (k % 7) as f32).to_le_bytes()).collect());
                (body, rs, cf)
            };
            let (f8, r8) = (i8b(true, &mut seed), i8b(false, &mut seed));
            // the matrix owns the allocation its scales and fields sit in
            let mk8 = |t: (Buf, Buf, Option<Buf>), kind: u8| DevMat { kind, rows, cols, held: t.0.bytes as u64, aux0: t.2, aux1: Some(t.1), w: Arc::new(t.0) };
            let m8f = mk8(repack8_on_card(c, &fx, &[(&f8.0, &f8.1, f8.2.as_deref())], rows, cols).unwrap(), 5);
            let m8r = mk8(repack8_on_card(c, &fx, &[(&r8.0, &r8.1, None)], rows, cols).unwrap(), 5);
            let half = |v: &[u8], each: usize| v[..rows / 2 * each].to_vec();
            let (gb, gr, gc) = (half(&f8.0, cols), half(&f8.1, 2), f8.2.clone());
            let m8d = mk8(
                repack8_on_card(c, &fx, &[(&gb, &gr, gc.as_deref()), (&gb, &gr, gc.as_deref())], rows, cols).unwrap(),
                15,
            );
            for (name, m) in [("q1", &m1), ("q4tp", &m4), ("q2tp", &m2), ("q8_2f", &m8f), ("q8_row", &m8r), ("q8_2f-pair", &m8d)] {
                if codecs.as_deref().is_some_and(|c| !c.split(',').any(|c| c == name)) {
                    continue;
                }
                for &n in &ns {
                    for ks in [1usize, 2, 4] {
                        let set = mmaset(&[(m, y.ptr, 0, rows, rows)]).unwrap();
                        if !set.takes_int(&fx, n) {
                            continue;
                        }
                        let go = || unsafe { set.run_int(c, &fx, &planes, cols, n, false, ks).unwrap() };
                        go();
                        c.sync().unwrap();
                        let t = std::time::Instant::now();
                        (0..40).for_each(|_| go());
                        c.sync().unwrap();
                        let us = t.elapsed().as_secs_f64() * 1e6 / 40.0;
                        println!("BENCH {name} {rows}x{cols} n {n} ks {ks} int: {us:.1} us, {:.0} GB/s", m.held as f64 / us / 1e3);
                    }
                    for (ks16, tb1) in [(false, true), (true, true), (false, false), (true, false)] {
                        let mut set = mmaset(&[(m, y.ptr, 0, rows, rows)]).unwrap();
                        set.ks16 = ks16;
                        set.tb1 = tb1;
                        let it = 40;
                        unsafe { set.run(c, &fx, &planes, cols, n).unwrap() };
                        c.sync().unwrap();
                        let t = std::time::Instant::now();
                        for _ in 0..it {
                            unsafe { set.run(c, &fx, &planes, cols, n).unwrap() };
                        }
                        c.sync().unwrap();
                        let us = t.elapsed().as_secs_f64() * 1e6 / it as f64;
                        println!(
                            "BENCH {name} {rows}x{cols} n {n} ks {} tb {}: {us:.1} us, {:.0} GB/s",
                            if ks16 { 16 } else { 8 },
                            if tb1 { 1 } else { 2 },
                            m.held as f64 / us / 1e3
                        );
                    }
                }
            }
        }
    }

    fn down<T: Copy + Default>(c: &Ctx, b: &Buf, n: usize) -> Vec<T> {
        let mut v = vec![T::default(); n];
        unsafe { cu::memcpy_dtoh_sync(&mut v, b.ptr) }.unwrap();
        let _ = c;
        v
    }

    /// What a call's last rows look at (`look_rows`, two tiles of keys): each query's softmax over the rows before them, the
    /// shares of a hundredth and more, summed a row.
    #[test]
    fn looked_at_rows_are_the_softmax_shares() {
        let Some(c) = super::super::ctx() else { return };
        let (nkv, hpk, hd, keys, b, b0) = (2usize, 2usize, 64usize, 20_000usize, 24usize, 5usize);
        let (nh, pos0) = (nkv * hpk, keys - b0);
        let mut seed = 11u64;
        let mut f = |m: f32| cortiq_core::quant::f16_to_f32(cortiq_core::quant::f32_to_f16(((lcg(&mut seed) % 2000) as f32 / 1000.0 - 1.0) * m));
        let k: Vec<f32> = (0..keys * nkv * hd).map(|_| f(1.0)).collect();
        // by KV head: [g][row][head of it][hd]
        let q: Vec<f32> = (0..nkv * b * hpk * hd).map(|_| f(8.0)).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let mut want = vec![0f64; keys];
        for g in 0..nkv {
            for r in b0..b {
                for j in 0..hpk {
                    let q = &q[((g * b + r) * hpk + j) * hd..][..hd];
                    let s: Vec<f64> = (0..keys).map(|i| k[(i * nkv + g) * hd..][..hd].iter().zip(q).map(|(a, b)| (a * b) as f64).sum::<f64>() * scale as f64).collect();
                    let m = s.iter().copied().fold(f64::MIN, f64::max);
                    let z: f64 = s.iter().map(|x| (x - m).exp()).sum();
                    for (w, x) in want.iter_mut().zip(&s) {
                        let p = (x - m).exp() / z;
                        // (a share at the cut itself falls either way)
                        *w += if p >= 0.01 { p } else { 0.0 };
                    }
                }
            }
        }
        super::super::o1_look_begin(77, keys);
        let kb = Buf::from_slice(&k.iter().map(|&x| cortiq_core::quant::f32_to_f16(x)).collect::<Vec<u16>>()).unwrap();
        let qb = Buf::from_slice(&q).unwrap();
        {
            let mut st = c.st.lock().unwrap();
            c.current().unwrap();
            let fx = Arc::new(load_funcs(c, hpk, hd).unwrap());
            super::super::LOOK.with(|l| unsafe { look_rows(c, &mut st, &fx, l.borrow().as_ref().unwrap(), (qb.ptr, kb.ptr), (nh, nkv, hd), pos0, b, scale) }).unwrap();
        }
        let got = super::super::o1_look_take().unwrap();
        assert!(want.iter().any(|&w| w > 0.0), "no key holds a hundredth of any query");
        let off = got.iter().zip(&want).filter(|(a, b)| (**a as f64 - **b).abs() > 0.004).count();
        assert!(off <= 4, "{off} rows of {keys} differ");
    }

    /// A seal's far sums on the card (`far_sums`, several tiles of rows) are
    /// the host's replay of the same rows: the keys and values exact in f16,
    /// so only the dot products' order differs.
    #[test]
    fn card_far_sums_match_the_host_replay() {
        let Some(c) = super::super::ctx() else { return };
        let (nkv, hpk, hd, m, w, sink) = (2usize, 2usize, 64usize, 8usize, 32usize, 4usize);
        let t = 9000usize;
        let nh = nkv * hpk;
        let mut seed = 5u64;
        let mut f = || cortiq_core::quant::f16_to_f32(cortiq_core::quant::f32_to_f16((lcg(&mut seed) % 2000) as f32 / 1000.0 - 1.0));
        let ks: Vec<Vec<f32>> = (0..nkv).map(|_| (0..t * hd).map(|_| f()).collect()).collect();
        let vs: Vec<Vec<f32>> = (0..nkv).map(|_| (0..t * hd).map(|_| f()).collect()).collect();
        let qtr: Vec<f32> = (0..t * nh * hd).map(|_| f()).collect();
        let order: Vec<u32> = (0..t as u32).collect();
        let mut host = Vec::new();
        let mut qt = Vec::new();
        let mut range = 0..0;
        for g in 0..nkv {
            let mut st = crate::nystrom::NystromState::new_group(m, w, sink, hpk);
            range = st.seal_gathered(&ks[g], &vs[g], &qtr, 1, nh, g * hpk, &order, t, hd, hd).unwrap();
            for h in 0..hpk {
                qt.extend_from_slice(st.far_q_tilde(h));
            }
            st.replay_far_idx(&ks[g], &vs[g], &order[range.clone()]);
            host.push(st);
        }
        let (kr, vr): (Vec<&[f32]>, Vec<&[f32]>) = (ks.iter().map(|k| &k[..]).collect(), vs.iter().map(|v| &v[..]).collect());
        let scale = 1.0 / (hd as f32).sqrt();
        let (mz, th) = far_sums(c, nkv, hpk, hd, m, scale, &qt, &order[range], &kr, &vr, hd, None).unwrap();
        let mut worst = 0f32;
        for (g, st) in host.iter().enumerate() {
            let view = st.device_view();
            for (j, hv) in view.heads.iter().enumerate() {
                let h = g * hpk + j;
                for i in 0..m {
                    let (mm, z) = (mz[h * 2 * m + i], mz[h * 2 * m + m + i]);
                    assert!((mm - hv.m_max[i]).abs() < 1e-4, "largest logit {mm} against {}", hv.m_max[i]);
                    // the sums at the two scales, brought to one
                    let r = (hv.m_max[i] - mm).exp();
                    worst = worst.max((z - hv.z_hat[i] * r).abs() / z);
                    for d in 0..hd {
                        let (a, b) = (th[(h * m + i) * hd + d], hv.t_hat[i * hd + d] * r);
                        worst = worst.max((a - b).abs() / z);
                    }
                }
            }
        }
        assert!(worst < 1e-4, "far sums off the host's by {worst}");
    }

    /// The processor's part of a pair: the plain product of the dequantized rows, and the same bits for a row alone as
    /// for one of a window.
    #[test]
    fn host_pair_rows_match_the_plain_products() {
        let (rows, cols, from) = (320usize, 256usize, 64usize);
        if !crate::qtensor::q4tp_host_pair_ready(cols) {
            return;
        }
        let pool = crate::pool::Pool::new(4);
        let mut seed = 31u64;
        let (g, u) = (payload(rows, cols, &mut seed), payload(rows, cols, &mut seed));
        let plain = |b: &[u8]| {
            let mut w = vec![0f32; rows * cols];
            cortiq_core::quant::dequant_q4tp(b, rows, cols, &mut w);
            w
        };
        let (gd, ud) = (plain(&g), plain(&u));
        let xs: Vec<Vec<f32>> = (0..16).map(|_| (0..cols).map(|_| (lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
        let xs: Vec<&[f32]> = xs.iter().map(|x| &x[..]).collect();
        let (off, mut scratch) = (rows - from, Vec::new());
        let mut all = vec![0f32; 16 * off];
        assert!(crate::qtensor::q4tp_host_pair(&g, &u, (rows, cols), from, &xs, &mut all, &mut scratch, &pool));
        for (i, x) in xs.iter().enumerate() {
            let mut one = vec![0f32; off];
            assert!(crate::qtensor::q4tp_host_pair(&g, &u, (rows, cols), from, &[x], &mut one, &mut scratch, &pool));
            assert_eq!(one, all[i * off..(i + 1) * off], "row {i} alone");
            for r in 0..off {
                // a product and what its rounding is measured by, the sum of its terms' sizes
                let dot = |w: &[f32]| {
                    let t = |c: usize| w[(from + r) * cols + c] as f64 * x[c] as f64;
                    ((0..cols).map(t).sum::<f64>(), (0..cols).map(|c| t(c).abs()).sum::<f64>())
                };
                let ((a, da), (b, db)) = (dot(&gd), dot(&ud));
                let want = a / (1.0 + (-a).exp()) * b;
                let e = (one[r] as f64 - want).abs() / (1.1 * da * b.abs() + (a.abs() + 0.3) * db);
                assert!(e < 2e-5, "row {i} channel {r}: {} against {want} ({e:e})", one[r]);
            }
        }
    }

    /// The speed of the processor's part: `--ignored --nocapture`, no card needed.
    #[test]
    #[ignore]
    fn bench_host_pair_rows() {
        let (rows, cols, mats) = (19968usize, 6656usize, 6usize);
        let from = rows - 5632;
        let mut seed = 3u64;
        let one = payload(rows, cols, &mut seed);
        let all: Vec<Vec<u8>> = (0..mats).map(|_| one.clone()).collect();
        let pool = crate::pool::Pool::with_spin(std::env::var("CMF_HYB_HOST_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(16), 400_000);
        let mut scratch = Vec::new();
        for n in [1usize, 4, 8, 16] {
            let xs: Vec<Vec<f32>> = (0..n).map(|_| (0..cols).map(|_| (lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
            let xs: Vec<&[f32]> = xs.iter().map(|x| &x[..]).collect();
            let mut out = vec![0f32; n * (rows - from)];
            let mut best = f64::MAX;
            for _ in 0..6 {
                let t = std::time::Instant::now();
                for m in all.chunks_exact(2) {
                    assert!(crate::qtensor::q4tp_host_pair(&m[0], &m[1], (rows, cols), from, &xs, &mut out, &mut scratch, &pool));
                }
                best = best.min(t.elapsed().as_secs_f64() / (mats / 2) as f64);
            }
            let bytes = 2.0 * one.len() as f64 * (rows - from) as f64 / rows as f64;
            println!("BENCH host part {}x{cols} n {n}: {:.2} ms a pair, {:.1} GB/s", rows - from, best * 1e3, bytes / best / 1e9);
        }
    }

    /// The host's rung codes (a byte a row, 16 a tile's group) as the card keeps them: under `cc5` five bits a row, rows
    /// r and r + 8 a field of ten bits.
    fn card_codes(codes: Vec<u8>) -> Vec<u8> {
        if !cc5() {
            return codes;
        }
        codes
            .chunks_exact(16)
            .flat_map(|g| {
                let v = (0..8).fold(0u128, |v, r| v | ((g[r] as u128 | (g[r + 8] as u128) << 5) << (10 * r)));
                v.to_le_bytes()[..10].to_vec()
            })
            .collect()
    }

    /// The card's repack (one matrix and a gate/up pair) is the host's,
    /// word for word: the layout the tensor-core kernels read.
    #[test]
    fn card_repack_matches_the_host_repack() {
        let Some(c) = super::super::ctx() else { return };
        c.current().unwrap();
        let fx = load_funcs(c, 4, 64).unwrap();
        let mut seed = 7u64;
        for (rows, cols) in [(48usize, 96usize), (40, 64)] {
            let a = payload(rows, cols, &mut seed);
            let (hn, hc, hl) = repack_q4tp(&a, rows, cols).unwrap();
            let hc = card_codes(hc);
            let (dn, dc, dl) = repack_on_card(c, &fx, &[&a], rows, rows, cols).unwrap();
            assert_eq!(down::<u32>(c, &dn, hn.len()), hn, "nibbles {rows}x{cols}");
            assert_eq!(down::<u8>(c, &dc, hc.len()), hc, "codes {rows}x{cols}");
            assert_eq!(down::<f32>(c, &dl, hl.len()), hl, "params {rows}x{cols}");
        }
        let (inter, cols) = (24usize, 64usize);
        let g = payload(inter, cols, &mut seed);
        let u = payload(inter, cols, &mut seed);
        let map = |r: usize| (((r & 15) >= 8) as usize, (r >> 4) * 8 + (r & 7));
        let (hn, hc, hl) = repack_rows(&[(&g, inter), (&u, inter)], 2 * inter, cols, &map).unwrap();
        let hc = card_codes(hc);
        let (dn, dc, dl) = repack_on_card(c, &fx, &[&g, &u], inter, 2 * inter, cols).unwrap();
        assert_eq!(down::<u32>(c, &dn, hn.len()), hn, "pair nibbles");
        assert_eq!(down::<u8>(c, &dc, hc.len()), hc, "pair codes");
        assert_eq!(down::<f32>(c, &dl, hl.len()), hl, "pair params");
        // the pair in two parts (`pair_lead`, `pair_tail`): the whole one's tiles
        let (gpr, on) = (cols / 32, 8usize);
        for (from, n) in [(0usize, on), (on, inter - on)] {
            let (pn, pc, pl) = repack_from_on_card(c, &fx, &[&g, &u], inter, from, 2 * n, cols).unwrap();
            let (t0, t1) = (from / 8 * gpr, (from + n) / 8 * gpr);
            assert_eq!(down::<u32>(c, &pn, (t1 - t0) * 64), hn[t0 * 64..t1 * 64], "nibbles of the part from {from}");
            assert_eq!(down::<u8>(c, &pc, (t1 - t0) * cc_bytes()), hc[t0 * cc_bytes()..t1 * cc_bytes()], "codes of the part from {from}");
            assert_eq!(down::<f32>(c, &pl, 4 * n), hl[4 * from..4 * (from + n)], "params of the part from {from}");
        }
    }

    /// q1 matrices as q1 tiles: expanded back they are `dequant_q1`'s
    /// values word for word (one matrix and a gate/up pair), and the
    /// tensor-core matvec over them is the host's product.
    #[test]
    fn card_q1_tiles_match_the_host() {
        use cortiq_core::quant::{dequant_q1, f32_to_f16};
        let Some(c) = super::super::ctx() else { return };
        c.current().unwrap();
        let fx = load_funcs(c, 4, 64).unwrap();
        let mut seed = 23u64;
        let q1 = |rows: usize, cols: usize, seed: &mut u64| -> Vec<u8> {
            let mut b = Vec::with_capacity(rows * cols / 32 * 6);
            for _ in 0..rows * cols / 32 {
                b.extend(f32_to_f16(0.002 + (lcg(seed) % 1000) as f32 * 1e-5).to_le_bytes());
                for _ in 0..4 {
                    b.push(lcg(seed) as u8);
                }
            }
            b
        };
        let host = |b: &[u8], rows: usize, cols: usize| -> Vec<f32> {
            let mut w = vec![0f32; rows * cols];
            dequant_q1(b, &mut w);
            w
        };
        let expand = |t: &(Buf, Buf), rows: usize, cols: usize| -> Vec<u16> {
            let o = Buf::new(rows * cols * 2 + 64).unwrap();
            let ntile = rows.div_ceil(16);
            let (r_i, c_i, t0, nt) = (rows as i32, cols as i32, 0i32, ntile as i32);
            let threads = (ntile * (cols / 32) * 32) as u64;
            unsafe { c.launch(fx.expand_q1, (threads.div_ceil(256) as u32, 1), 256, 0, kargs!(t.0.ptr, t.1.ptr, o.ptr, r_i, c_i, t0, nt)).unwrap() };
            c.sync().unwrap();
            down::<u16>(c, &o, rows * cols)
        };
        for (rows, cols) in [(40usize, 512usize), (2048, 2048), (6144, 2048)] {
            let b = q1(rows, cols, &mut seed);
            let w = host(&b, rows, cols);
            let t = repack1_on_card(c, &fx, &[&b], rows, rows, cols).unwrap();
            let got = expand(&t, rows, cols);
            for i in 0..rows * cols {
                assert_eq!(got[i], f32_to_f16(w[i]), "{rows}x{cols} at {},{}", i / cols, i % cols);
            }
            for n in [1usize, 11] {
                let x: Vec<f32> = (0..n * cols).map(|_| ((lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0) * 5.0).collect();
                let xb = Buf::from_slice(&x).unwrap();
                let pl = |_: ()| Buf::new(n * cols * 2 + 64).unwrap();
                let (p0, p1, p2) = (pl(()), pl(()), pl(()));
                let planes = Planes { p0: p0.ptr, p1: p1.ptr, p2: p2.ptr, stride: cols };
                let y = Buf::new(n * rows * 4 + 64).unwrap();
                let dm = DevMat { kind: 3, rows, cols, held: 0, w: Arc::new(t.0.view(0, t.0.bytes)), aux0: Some(t.1.view(0, t.1.bytes)), aux1: None };
                let set = mmaset(&[(&dm, y.ptr, 0, rows, rows)]).unwrap();
                unsafe {
                    split(c, &fx, &planes, xb.ptr, cols, cols, n).unwrap();
                    set.run(c, &fx, &planes, cols, n).unwrap();
                }
                c.sync().unwrap();
                let yd = down::<f32>(c, &y, n * rows);
                for j in 0..n {
                    for r in 0..rows {
                        let (mut s, mut a) = (0f64, 0f64);
                        for k in 0..cols {
                            let p = w[r * cols + k] as f64 * x[j * cols + k] as f64;
                            s += p;
                            a += p.abs();
                        }
                        let e = (yd[j * rows + r] as f64 - s).abs() / a.max(1e-30);
                        assert!(e < 1e-4, "{rows}x{cols} n {n} y[{j}][{r}] {} against {s} ({e})", yd[j * rows + r]);
                    }
                }
            }
        }
        let (inter, cols) = (24usize, 64usize);
        let (g, u) = (q1(inter, cols, &mut seed), q1(inter, cols, &mut seed));
        let (wg, wu) = (host(&g, inter, cols), host(&u, inter, cols));
        let t = repack1_on_card(c, &fx, &[&g, &u], inter, 2 * inter, cols).unwrap();
        let got = expand(&t, 2 * inter, cols);
        for r in 0..2 * inter {
            let (src, sr) = if (r & 15) >= 8 { (&wu, (r >> 4) * 8 + (r & 7)) } else { (&wg, (r >> 4) * 8 + (r & 7)) };
            for k in 0..cols {
                assert_eq!(got[r * cols + k], f32_to_f16(src[sr * cols + k]), "pair at {r},{k}");
            }
        }
    }

    /// q1t matrices (no outlier rows) as ternary tiles: expanded back they
    /// are `dequant_q1t`'s values word for word (one matrix and a gate/up
    /// pair), and the tensor-core matvec over them is the host's product.
    #[test]
    fn card_q1t_tiles_match_the_host() {
        use cortiq_core::quant::{dequant_q1t, f32_to_f16, q1t_pack};
        let Some(c) = super::super::ctx() else { return };
        c.current().unwrap();
        let fx = load_funcs(c, 4, 64).unwrap();
        let mut seed = 31u64;
        let q1t = |rows: usize, cols: usize, seed: &mut u64| -> Vec<u8> {
            let mut b = Vec::with_capacity(rows * cols / 32 * 9 + (rows + 1) * 4);
            for _ in 0..rows * cols / 32 {
                b.extend(f32_to_f16(0.002 + (lcg(seed) % 1000) as f32 * 1e-5).to_le_bytes());
                let mut codes = [0u8; 7];
                for k in 0..32 {
                    q1t_pack(&mut codes, k, (lcg(seed) % 3) as u8);
                }
                b.extend(codes);
            }
            b.extend(std::iter::repeat_n(0u8, (rows + 1) * 4));
            b
        };
        let host = |b: &[u8], rows: usize, cols: usize| -> Vec<f32> {
            let mut w = vec![0f32; rows * cols];
            dequant_q1t(b, rows, cols, &mut w);
            w
        };
        let expand = |t: &(Buf, Buf), rows: usize, cols: usize| -> Vec<u16> {
            let o = Buf::new(rows * cols * 2 + 64).unwrap();
            let ntile = rows.div_ceil(16);
            let (r_i, c_i, t0, nt) = (rows as i32, cols as i32, 0i32, ntile as i32);
            let threads = (ntile * (cols / 32) * 32) as u64;
            unsafe { c.launch(fx.expand_q1t, (threads.div_ceil(256) as u32, 1), 256, 0, kargs!(t.0.ptr, t.1.ptr, o.ptr, r_i, c_i, t0, nt)).unwrap() };
            c.sync().unwrap();
            down::<u16>(c, &o, rows * cols)
        };
        for (rows, cols) in [(40usize, 512usize), (4096, 4096)] {
            let b = q1t(rows, cols, &mut seed);
            let w = host(&b, rows, cols);
            let base = q1t_base(&b, rows, cols).unwrap();
            let t = repack1x_on_card(c, &fx, &[base], rows, rows, cols, 2).unwrap();
            let got = expand(&t, rows, cols);
            for i in 0..rows * cols {
                assert_eq!(got[i], f32_to_f16(w[i]), "{rows}x{cols} at {},{}", i / cols, i % cols);
            }
            for n in [1usize, 11] {
                let x: Vec<f32> = (0..n * cols).map(|_| ((lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0) * 5.0).collect();
                let xb = Buf::from_slice(&x).unwrap();
                let pl = |_: ()| Buf::new(n * cols * 2 + 64).unwrap();
                let (p0, p1, p2) = (pl(()), pl(()), pl(()));
                let planes = Planes { p0: p0.ptr, p1: p1.ptr, p2: p2.ptr, stride: cols };
                let y = Buf::new(n * rows * 4 + 64).unwrap();
                let dm = DevMat { kind: 2, rows, cols, held: 0, w: Arc::new(t.0.view(0, t.0.bytes)), aux0: Some(t.1.view(0, t.1.bytes)), aux1: None };
                let set = mmaset(&[(&dm, y.ptr, 0, rows, rows)]).unwrap();
                unsafe {
                    split(c, &fx, &planes, xb.ptr, cols, cols, n).unwrap();
                    set.run(c, &fx, &planes, cols, n).unwrap();
                }
                c.sync().unwrap();
                let yd = down::<f32>(c, &y, n * rows);
                for j in 0..n {
                    for r in 0..rows {
                        let (mut s, mut a) = (0f64, 0f64);
                        for k in 0..cols {
                            let p = w[r * cols + k] as f64 * x[j * cols + k] as f64;
                            s += p;
                            a += p.abs();
                        }
                        let e = (yd[j * rows + r] as f64 - s).abs() / a.max(1e-30);
                        assert!(e < 1e-4, "{rows}x{cols} n {n} y[{j}][{r}] {} against {s} ({e})", yd[j * rows + r]);
                    }
                }
            }
        }
        let (inter, cols) = (24usize, 64usize);
        let (g, u) = (q1t(inter, cols, &mut seed), q1t(inter, cols, &mut seed));
        let (wg, wu) = (host(&g, inter, cols), host(&u, inter, cols));
        let t = repack1x_on_card(c, &fx, &[q1t_base(&g, inter, cols).unwrap(), q1t_base(&u, inter, cols).unwrap()], inter, 2 * inter, cols, 2).unwrap();
        let got = expand(&t, 2 * inter, cols);
        for r in 0..2 * inter {
            let (src, sr) = if (r & 15) >= 8 { (&wu, (r >> 4) * 8 + (r & 7)) } else { (&wg, (r >> 4) * 8 + (r & 7)) };
            for k in 0..cols {
                assert_eq!(got[r * cols + k], f32_to_f16(src[sr * cols + k]), "pair at {r},{k}");
            }
        }
        // an overlay with outliers is refused
        let mut o = q1t(16, 64, &mut seed);
        let n = o.len();
        o[n - 4] = 1;
        assert!(q1t_base(&o, 16, 64).is_none());
    }

    /// q2tp matrices (mid-rise and affine) as q2tp tiles: expanded back they
    /// are the host's f16 of (c - 1.5) s / (c - 1) s word for word, and the
    /// tensor-core matvec over them is the host's product.
    #[test]
    fn card_q2tp_tiles_match_the_host() {
        use cortiq_core::quant::{f32_to_f16, q2tp_ladder, q2tp_sections, q4tp_code};
        let Some(c) = super::super::ctx() else { return };
        c.current().unwrap();
        let fx = load_funcs(c, 4, 64).unwrap();
        let mut seed = 41u64;
        let q2 = |rows: usize, cols: usize, seed: &mut u64| -> Vec<u8> {
            let (po, co, stride) = q2tp_sections(rows, cols);
            let mut b: Vec<u8> = (0..co + rows * stride).map(|_| lcg(seed) as u8).collect();
            for r in 0..rows {
                b[po + r * 4..po + r * 4 + 2].copy_from_slice(&f32_to_f16(-9.0 + (r % 5) as f32 * 0.1).to_le_bytes());
                b[po + r * 4 + 2..po + r * 4 + 4].copy_from_slice(&f32_to_f16(0.05).to_le_bytes());
            }
            b
        };
        let host = |b: &[u8], rows: usize, cols: usize, aff: bool| -> Vec<f32> {
            let (po, co, stride) = q2tp_sections(rows, cols);
            let gpr = cols / 32;
            let mut w = vec![0f32; rows * cols];
            for r in 0..rows {
                let tab = q2tp_ladder(&b[po..po + rows * 4], r);
                for g in 0..gpr {
                    let sc = tab[q4tp_code(&b[co + r * stride..co + (r + 1) * stride], g)];
                    for k in 0..32 {
                        let cv = ((b[(r * gpr + g) * 8 + k / 4] >> (2 * (k % 4))) & 3) as f32;
                        w[r * cols + g * 32 + k] = (cv - if aff { 1.0 } else { 1.5 }) * sc;
                    }
                }
            }
            w
        };
        let expand = |t: &(Buf, Buf, Buf), rows: usize, cols: usize, aff: bool| -> Vec<u16> {
            let o = Buf::new(rows * cols * 2 + 64).unwrap();
            let ntile = rows.div_ceil(16);
            let (r_i, c_i, t0, nt, a_i) = (rows as i32, cols as i32, 0i32, ntile as i32, aff as i32);
            let threads = (ntile * (cols / 32) * 32) as u64;
            unsafe { c.launch(fx.expand_q2, (threads.div_ceil(256) as u32, 1), 256, 0, kargs!(t.0.ptr, t.1.ptr, t.2.ptr, o.ptr, r_i, c_i, t0, nt, a_i)).unwrap() };
            c.sync().unwrap();
            down::<u16>(c, &o, rows * cols)
        };
        for (rows, cols) in [(40usize, 512usize), (2048, 2048)] {
            let b = q2(rows, cols, &mut seed);
            let t = repack2_on_card(c, &fx, &[&b], rows, rows, cols).unwrap();
            for aff in [false, true] {
                let w = host(&b, rows, cols, aff);
                let got = expand(&t, rows, cols, aff);
                for i in 0..rows * cols {
                    assert_eq!(got[i], f32_to_f16(w[i]), "{rows}x{cols} aff {aff} at {},{}", i / cols, i % cols);
                }
                for n in [1usize, 11] {
                    let x: Vec<f32> = (0..n * cols).map(|_| ((lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0) * 5.0).collect();
                    let xb = Buf::from_slice(&x).unwrap();
                    let pl = |_: ()| Buf::new(n * cols * 2 + 64).unwrap();
                    let (p0, p1, p2) = (pl(()), pl(()), pl(()));
                    let planes = Planes { p0: p0.ptr, p1: p1.ptr, p2: p2.ptr, stride: cols };
                    let y = Buf::new(n * rows * 4 + 64).unwrap();
                    let kind = if aff { 9 } else { 1 };
                    let dm = DevMat {
                        kind,
                        rows,
                        cols,
                        held: 0,
                        w: Arc::new(t.0.view(0, t.0.bytes)),
                        aux0: Some(t.1.view(0, t.1.bytes)),
                        aux1: Some(t.2.view(0, t.2.bytes)),
                    };
                    let set = mmaset(&[(&dm, y.ptr, 0, rows, rows)]).unwrap();
                    unsafe {
                        split(c, &fx, &planes, xb.ptr, cols, cols, n).unwrap();
                        set.run(c, &fx, &planes, cols, n).unwrap();
                    }
                    c.sync().unwrap();
                    let yd = down::<f32>(c, &y, n * rows);
                    for j in 0..n {
                        for r in 0..rows {
                            let (mut s, mut a) = (0f64, 0f64);
                            for k in 0..cols {
                                let p = w[r * cols + k] as f64 * x[j * cols + k] as f64;
                                s += p;
                                a += p.abs();
                            }
                            let e = (yd[j * rows + r] as f64 - s).abs() / a.max(1e-30);
                            assert!(e < 1e-4, "{rows}x{cols} aff {aff} n {n} y[{j}][{r}] {} against {s} ({e})", yd[j * rows + r]);
                        }
                    }
                }
            }
        }
    }

    /// The Prism boundary on planes and on f16 rows is the host's
    /// `signed_fwht_forward` with the f16 cast, word for word.
    #[test]
    fn card_prism_matches_the_host() {
        use cortiq_core::hadamard::{prism_f32_to_f16_rne, signed_fwht_forward};
        use cortiq_core::quant::{f16_to_f32, f32_to_f16};
        let Some(c) = super::super::ctx() else { return };
        c.current().unwrap();
        let fx = load_funcs(c, 4, 64).unwrap();
        let mut seed = 53u64;
        let (n, width, blk) = (3usize, 3072usize, 1024usize);
        let signs: Vec<f32> = (0..width).map(|_| if lcg(&mut seed) & 1 == 1 { 1.0 } else { -1.0 }).collect();
        let sb = Buf::from_slice(&signs).unwrap();
        let x: Vec<f32> = (0..n * width).map(|_| ((lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0) * 3.0).collect();
        // planes: the host takes their sum as the input
        let xb = Buf::from_slice(&x).unwrap();
        let pl = |_: ()| Buf::new(n * width * 2 + 64).unwrap();
        let (p0, p1, p2) = (pl(()), pl(()), pl(()));
        let planes = Planes { p0: p0.ptr, p1: p1.ptr, p2: p2.ptr, stride: width };
        unsafe { split(c, &fx, &planes, xb.ptr, width, width, n).unwrap() };
        c.sync().unwrap();
        let bf = |h: u16| f32::from_bits((h as u32) << 16);
        let (a0, a1) = (down::<u16>(c, &p0, n * width), down::<u16>(c, &p1, n * width));
        let mut want = Vec::with_capacity(n * width);
        for j in 0..n {
            let mut row: Vec<f32> = (0..width).map(|i| bf(a0[j * width + i]) + bf(a1[j * width + i])).collect();
            signed_fwht_forward(&mut row, &signs, blk).unwrap();
            want.extend(row.iter().map(|&v| f16_to_f32(prism_f32_to_f16_rne(v))));
        }
        let (st_i, blk_i, f_i) = (width as i32, blk as i32, 1i32);
        unsafe { c.launch(fx.prism_p, ((width / blk) as u32, n as u32), 256, blk * 4, kargs!(p0.ptr, p1.ptr, st_i, sb.ptr, blk_i, f_i)).unwrap() };
        c.sync().unwrap();
        let (b0, b1) = (down::<u16>(c, &p0, n * width), down::<u16>(c, &p1, n * width));
        for i in 0..n * width {
            assert_eq!(bf(b0[i]) + bf(b1[i]), want[i], "planes at {i}");
        }
        // f16 rows, in place
        let h: Vec<u16> = x.iter().map(|&v| f32_to_f16(v)).collect();
        let hb = Buf::from_slice(&h).unwrap();
        let mut want = Vec::with_capacity(n * width);
        for j in 0..n {
            let mut row: Vec<f32> = (0..width).map(|i| f16_to_f32(h[j * width + i])).collect();
            signed_fwht_forward(&mut row, &signs, blk).unwrap();
            want.extend(row.iter().map(|&v| prism_f32_to_f16_rne(v)));
        }
        unsafe { c.launch(fx.prism_h, ((width / blk) as u32, n as u32), 256, blk * 4, kargs!(hb.ptr, hb.ptr, st_i, sb.ptr, blk_i, f_i)).unwrap() };
        c.sync().unwrap();
        assert_eq!(down::<u16>(c, &hb, n * width), want, "f16 rows");
    }

    /// q4_tiled matrices as q4_tiled tiles: expanded back they are
    /// `dequant_q4_tiled`'s values word for word (one matrix and a gate/up
    /// pair), and the tensor-core matvec over them is the host's product.
    #[test]
    fn card_q4_tiled_tiles_match_the_host() {
        use cortiq_core::quant::{dequant_q4_tiled, f32_to_f16};
        let Some(c) = super::super::ctx() else { return };
        c.current().unwrap();
        let fx = load_funcs(c, 4, 64).unwrap();
        let mut seed = 61u64;
        let q4 = |rows: usize, cols: usize, seed: &mut u64| -> Vec<u8> {
            let mut b = Vec::with_capacity(rows * cols / 32 * 18);
            for _ in 0..rows * cols / 32 {
                b.extend(f32_to_f16(0.002 + (lcg(seed) % 1000) as f32 * 1e-5).to_le_bytes());
                for _ in 0..16 {
                    b.push(lcg(seed) as u8);
                }
            }
            b
        };
        let host = |b: &[u8], rows: usize, cols: usize| -> Vec<f32> {
            let mut w = vec![0f32; rows * cols];
            dequant_q4_tiled(b, &mut w);
            w
        };
        let expand = |t: &(Buf, Buf), rows: usize, cols: usize| -> Vec<u16> {
            let o = Buf::new(rows * cols * 2 + 64).unwrap();
            let ntile = rows.div_ceil(16);
            let (r_i, c_i, t0, nt) = (rows as i32, cols as i32, 0i32, ntile as i32);
            let threads = (ntile * (cols / 32) * 32) as u64;
            unsafe { c.launch(fx.expand_q4g, (threads.div_ceil(256) as u32, 1), 256, 0, kargs!(t.0.ptr, t.1.ptr, o.ptr, r_i, c_i, t0, nt)).unwrap() };
            c.sync().unwrap();
            down::<u16>(c, &o, rows * cols)
        };
        for (rows, cols) in [(40usize, 512usize), (2048, 2048)] {
            let b = q4(rows, cols, &mut seed);
            let w = host(&b, rows, cols);
            let t = repack1x_on_card(c, &fx, &[&b], rows, rows, cols, 10).unwrap();
            let got = expand(&t, rows, cols);
            for i in 0..rows * cols {
                assert_eq!(got[i], f32_to_f16(w[i]), "{rows}x{cols} at {},{}", i / cols, i % cols);
            }
            for n in [1usize, 11] {
                let x: Vec<f32> = (0..n * cols).map(|_| ((lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0) * 5.0).collect();
                let xb = Buf::from_slice(&x).unwrap();
                let pl = |_: ()| Buf::new(n * cols * 2 + 64).unwrap();
                let (p0, p1, p2) = (pl(()), pl(()), pl(()));
                let planes = Planes { p0: p0.ptr, p1: p1.ptr, p2: p2.ptr, stride: cols };
                let y = Buf::new(n * rows * 4 + 64).unwrap();
                let dm = DevMat { kind: 10, rows, cols, held: 0, w: Arc::new(t.0.view(0, t.0.bytes)), aux0: Some(t.1.view(0, t.1.bytes)), aux1: None };
                let set = mmaset(&[(&dm, y.ptr, 0, rows, rows)]).unwrap();
                unsafe {
                    split(c, &fx, &planes, xb.ptr, cols, cols, n).unwrap();
                    set.run(c, &fx, &planes, cols, n).unwrap();
                }
                c.sync().unwrap();
                let yd = down::<f32>(c, &y, n * rows);
                for j in 0..n {
                    for r in 0..rows {
                        let (mut s, mut a) = (0f64, 0f64);
                        for k in 0..cols {
                            let p = w[r * cols + k] as f64 * x[j * cols + k] as f64;
                            s += p;
                            a += p.abs();
                        }
                        let e = (yd[j * rows + r] as f64 - s).abs() / a.max(1e-30);
                        assert!(e < 1e-4, "{rows}x{cols} n {n} y[{j}][{r}] {} against {s} ({e})", yd[j * rows + r]);
                    }
                }
            }
        }
        let (inter, cols) = (24usize, 64usize);
        let (g, u) = (q4(inter, cols, &mut seed), q4(inter, cols, &mut seed));
        let (wg, wu) = (host(&g, inter, cols), host(&u, inter, cols));
        let t = repack1x_on_card(c, &fx, &[&g, &u], inter, 2 * inter, cols, 10).unwrap();
        let got = expand(&t, 2 * inter, cols);
        for r in 0..2 * inter {
            let (src, sr) = if (r & 15) >= 8 { (&wu, (r >> 4) * 8 + (r & 7)) } else { (&wg, (r >> 4) * 8 + (r & 7)) };
            for k in 0..cols {
                assert_eq!(got[r * cols + k], f32_to_f16(src[sr * cols + k]), "pair at {r},{k}");
            }
        }
    }

    /// int8 matrices (q8_2f with its column field, q8_row without) as int8
    /// tiles: expanded back they are the host's f16 of int8 * row scale *
    /// field, word for word (one matrix and a q8_row gate/up pair), and the
    /// tensor-core matvec over them is the host's product.
    #[test]
    fn card_int8_tiles_match_the_host() {
        use cortiq_core::quant::{f16_to_f32, f32_to_f16};
        let Some(c) = super::super::ctx() else { return };
        c.current().unwrap();
        let fx = load_funcs(c, 4, 64).unwrap();
        // Volta's one-plane kernels take x as FP16: each value is within 2^-11 of itself, so is the sum of the products
        let limit = |n: usize| match wmma_mode() {
            2 if n <= 16 => 2f64.powi(-11),
            4 if n > 4 && n <= 16 => 2f64.powi(-11),
            _ => 1e-4,
        };
        let mut seed = 11u64;
        type Q8 = (Vec<u8>, Vec<u8>, Option<Vec<u8>>);
        let q8 = |rows: usize, cols: usize, field: bool, seed: &mut u64| -> Q8 {
            let body: Vec<u8> = (0..rows * cols).map(|_| lcg(seed) as u8).collect();
            let h = |v: f32| f32_to_f16(v).to_le_bytes();
            let rs: Vec<u8> = (0..rows).flat_map(|r| h(0.001 + 0.0001 * (r % 7) as f32)).collect();
            let fo = (lcg(seed) % 7) as usize;
            let cf = field.then(|| (0..cols).flat_map(|k| h(0.5 + 0.03 * ((k + fo) % 11) as f32)).collect());
            (body, rs, cf)
        };
        // the weight as the card's expand makes it: (int8 * rs) * cf in f32
        let w = |m: &Q8, r: usize, k: usize, cols: usize| -> f32 {
            let f = |b: &[u8], i: usize| f16_to_f32(u16::from_le_bytes([b[2 * i], b[2 * i + 1]]));
            let cf = m.2.as_ref().map_or(1.0, |b| f(b, k));
            (m.0[r * cols + k] as i8) as f32 * f(&m.1, r) * cf
        };
        let expand = |t: &(Buf, Buf, Option<Buf>), rows: usize, cols: usize| -> Vec<u16> {
            let o = Buf::new(rows * cols * 2 + 64).unwrap();
            let ntile = rows.div_ceil(16);
            let (r_i, c_i, t0, nt) = (rows as i32, cols as i32, 0i32, ntile as i32);
            let cf = t.2.as_ref().map_or(0, |b| b.ptr);
            // two fields (a q8_2f pair's): the up rows under the second
            let dual_i = t.2.as_ref().is_some_and(|b| b.bytes == 2 * cols * 4) as i32;
            let threads = (ntile * (cols / 32) * 32) as u64;
            unsafe { c.launch(fx.expand_i8, (threads.div_ceil(256) as u32, 1), 256, 0, kargs!(t.0.ptr, t.1.ptr, cf, o.ptr, r_i, c_i, t0, nt, dual_i)).unwrap() };
            c.sync().unwrap();
            down::<u16>(c, &o, rows * cols)
        };
        fn parts(m: &(Vec<u8>, Vec<u8>, Option<Vec<u8>>)) -> (&[u8], &[u8], Option<&[u8]>) {
            (m.0.as_slice(), m.1.as_slice(), m.2.as_deref())
        }
        // the last three: Mellum2.1's q, k and o shapes (two tiles a block past 2048 rows)
        for (rows, cols, field) in [(40usize, 512usize, true), (48, 96, false), (4096, 2304, true), (512, 2304, true), (2304, 4096, true)] {
            let m = q8(rows, cols, field, &mut seed);
            let t = repack8_on_card(c, &fx, &[parts(&m)], rows, cols).unwrap();
            let got = expand(&t, rows, cols);
            for r in 0..rows {
                for k in 0..cols {
                    assert_eq!(got[r * cols + k], f32_to_f16(w(&m, r, k, cols)), "{rows}x{cols} at {r},{k}");
                }
            }
            // y = W x over 1, 3, 6 and 11 rows through the tensor-core kernel (Volta has one for up to 4, 8 and 16)
            for n in [1usize, 3, 6, 11] {
                let x: Vec<f32> = (0..n * cols).map(|_| ((lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0) * 37.0).collect();
                let xb = Buf::from_slice(&x).unwrap();
                let pl = |_: ()| Buf::new(n * cols * 2 + 64).unwrap();
                let (p0, p1, p2) = (pl(()), pl(()), pl(()));
                let planes = Planes { p0: p0.ptr, p1: p1.ptr, p2: p2.ptr, stride: cols };
                let y = Buf::new(n * rows * 4 + 64).unwrap();
                let (tw, trs, tcf) = (t.0.view(0, t.0.bytes), t.1.view(0, t.1.bytes), t.2.as_ref().map(|b| b.view(0, b.bytes)));
                let dm = DevMat { kind: 5, rows, cols, held: 0, w: Arc::new(tw), aux0: tcf, aux1: Some(trs) };
                let set = mmaset(&[(&dm, y.ptr, 0, rows, rows)]).unwrap();
                unsafe {
                    split(c, &fx, &planes, xb.ptr, cols, cols, n).unwrap();
                    set.run(c, &fx, &planes, cols, n).unwrap();
                }
                c.sync().unwrap();
                let yd = down::<f32>(c, &y, n * rows);
                for j in 0..n {
                    for r in 0..rows {
                        let (mut s, mut a) = (0f64, 0f64);
                        for k in 0..cols {
                            let p = w(&m, r, k, cols) as f64 * x[j * cols + k] as f64;
                            s += p;
                            a += p.abs();
                        }
                        let e = (yd[j * rows + r] as f64 - s).abs() / a.max(1e-30);
                        assert!(e < limit(n), "{rows}x{cols} n {n} y[{j}][{r}] {} against {s} ({e})", yd[j * rows + r]);
                    }
                }
            }
        }
        // a q8_row gate/up pair: 8 gate rows, then the same 8 up rows, a tile
        let (inter, cols) = (24usize, 64usize);
        let g = q8(inter, cols, false, &mut seed);
        let u = q8(inter, cols, false, &mut seed);
        let t = repack8_on_card(c, &fx, &[parts(&g), parts(&u)], 2 * inter, cols).unwrap();
        let got = expand(&t, 2 * inter, cols);
        for r in 0..2 * inter {
            let (src, sr) = if (r & 15) >= 8 { (&u, (r >> 4) * 8 + (r & 7)) } else { (&g, (r >> 4) * 8 + (r & 7)) };
            for k in 0..cols {
                assert_eq!(got[r * cols + k], f32_to_f16(w(src, sr, k, cols)), "pair at {r},{k}");
            }
        }
        // a q8_2f pair: two column fields, the up rows under their own
        // (kind 15), expanded and through the tensor-core kernel
        for (inter, cols) in [(24usize, 64usize), (1024, 2048)] {
            let g2 = q8(inter, cols, true, &mut seed);
            let u2 = q8(inter, cols, true, &mut seed);
            let rows = 2 * inter;
            let t = repack8_on_card(c, &fx, &[parts(&g2), parts(&u2)], rows, cols).unwrap();
            let src = |r: usize| if (r & 15) >= 8 { (&u2, (r >> 4) * 8 + (r & 7)) } else { (&g2, (r >> 4) * 8 + (r & 7)) };
            let got = expand(&t, rows, cols);
            for r in 0..rows {
                let (m, sr) = src(r);
                for k in 0..cols {
                    assert_eq!(got[r * cols + k], f32_to_f16(w(m, sr, k, cols)), "q8_2f pair at {r},{k}");
                }
            }
            for n in [1usize, 3, 6, 11] {
                let x: Vec<f32> = (0..n * cols).map(|_| ((lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0) * 37.0).collect();
                let xb = Buf::from_slice(&x).unwrap();
                let pl = |_: ()| Buf::new(n * cols * 2 + 64).unwrap();
                let (p0, p1, p2) = (pl(()), pl(()), pl(()));
                let planes = Planes { p0: p0.ptr, p1: p1.ptr, p2: p2.ptr, stride: cols };
                let y = Buf::new(n * rows * 4 + 64).unwrap();
                let (tw, trs, tcf) = (t.0.view(0, t.0.bytes), t.1.view(0, t.1.bytes), t.2.as_ref().map(|b| b.view(0, b.bytes)));
                let dm = DevMat { kind: 15, rows, cols, held: 0, w: Arc::new(tw), aux0: tcf, aux1: Some(trs) };
                let set = mmaset(&[(&dm, y.ptr, 0, rows, rows)]).unwrap();
                unsafe {
                    split(c, &fx, &planes, xb.ptr, cols, cols, n).unwrap();
                    set.run(c, &fx, &planes, cols, n).unwrap();
                }
                c.sync().unwrap();
                let yd = down::<f32>(c, &y, n * rows);
                for j in 0..n {
                    for r in 0..rows {
                        let (m, sr) = src(r);
                        let (mut s, mut a) = (0f64, 0f64);
                        for k in 0..cols {
                            let p = w(m, sr, k, cols) as f64 * x[j * cols + k] as f64;
                            s += p;
                            a += p.abs();
                        }
                        let e = (yd[j * rows + r] as f64 - s).abs() / a.max(1e-30);
                        assert!(e < limit(n), "q8_2f pair {rows}x{cols} n {n} y[{j}][{r}] {} against {s} ({e})", yd[j * rows + r]);
                    }
                }
            }
        }
    }

    /// `blr` (NVG) as binary tile chains against the host's dense rows: one
    /// and two paths, a rank off a word (40) and one on it (64), 1 / 3 / 11
    /// rows of x, and a gate/up pair's act(gate) * up.
    #[test]
    fn host_q2_repack_matches_card_repack() {
        if cc5() {
            // the host's repack writes a byte a code and declines
            return;
        }
        let Some(c) = super::super::ctx() else { return };
        c.current().unwrap();
        let fx = load_funcs(c, 1, 128).unwrap();
        let mut seed = 1337u64;
        for &(src_rows, rows, cols, pair) in &[(32usize, 32usize, 64usize, false), (24usize, 48usize, 128usize, true)] {
            let mut make = || {
                let (_, codes, stride) = cortiq_core::quant::q2tp_sections(src_rows, cols);
                let mut b = vec![0u8; codes + src_rows * stride];
                for x in &mut b {
                    *x = (lcg(&mut seed) & 0xFF) as u8;
                }
                let (po, _, _) = cortiq_core::quant::q2tp_sections(src_rows, cols);
                for r in 0..src_rows {
                    let lo = cortiq_core::quant::f32_to_f16(-0.5 + (r % 5) as f32 * 0.1).to_le_bytes();
                    let st = cortiq_core::quant::f32_to_f16(0.25).to_le_bytes();
                    b[po + r * 4..po + r * 4 + 2].copy_from_slice(&lo);
                    b[po + r * 4 + 2..po + r * 4 + 4].copy_from_slice(&st);
                }
                b
            };
            let a = make();
            let b = if pair { Some(make()) } else { None };
            let srcs: Vec<&[u8]> = if let Some(ref b) = b { vec![&a, b] } else { vec![&a] };
            let (t, cc, ld) = repack2_on_card(c, &fx, &srcs, src_rows, rows, cols).unwrap();
            let total = q2_bytes(rows, cols);
            let mut gpu_all = vec![0u8; total];
            let tg = rows.div_ceil(16) * (cols / 32);
            let cc_at = (tg * 128).next_multiple_of(256);
            let lad_at = (cc_at + tg * 16).next_multiple_of(256);
            unsafe {
                cu::memcpy_dtoh_sync(&mut gpu_all[..tg * 128], t.ptr).unwrap();
                cu::memcpy_dtoh_sync(&mut gpu_all[cc_at..cc_at + tg * 16], cc.ptr).unwrap();
                cu::memcpy_dtoh_sync(&mut gpu_all[lad_at..lad_at + rows * 8], ld.ptr).unwrap();
            }
            let mut host_all = vec![0u8; total];
            let (h_cc, h_ld, h_tot) = repack2_host_into(&srcs, src_rows, rows, cols, &mut host_all).unwrap();
            assert_eq!((h_cc, h_ld, h_tot), (cc_at, lad_at, total));
            assert_eq!(&host_all[..tg * 128], &gpu_all[..tg * 128]);
            assert_eq!(&host_all[cc_at..cc_at + tg * 16], &gpu_all[cc_at..cc_at + tg * 16]);
            assert_eq!(&host_all[lad_at..lad_at + rows * 8], &gpu_all[lad_at..lad_at + rows * 8]);
        }
    }

    #[test]
    fn card_blr_matches_the_host() {
        use cortiq_core::blr::{BlrPathIn, dequant_blr, encode_blr};
        let Some(c) = super::super::ctx() else { return };
        c.current().unwrap();
        let fx = load_funcs(c, 4, 64).unwrap();
        let mut seed = 41u64;
        let mut payload = |rows: usize, cols: usize, r: usize, np: usize, seed: &mut u64| -> Vec<u8> {
            let f = |n: usize, lo: f32, seed: &mut u64| -> Vec<f32> { (0..n).map(|_| lo + (lcg(seed) % 1000) as f32 * 1e-3).collect() };
            let b = |n: usize, seed: &mut u64| -> Vec<bool> { (0..n).map(|_| lcg(seed) & 1 == 1).collect() };
            let parts: Vec<_> = (0..np).map(|_| (f(rows, 0.01, seed), f(cols, 0.5, seed), f(r, 0.02, seed), b(rows * r, seed), b(cols * r, seed))).collect();
            let ins: Vec<BlrPathIn> = parts.iter().map(|(h, g, l, su, sv)| BlrPathIn { h, g, l, su, sv }).collect();
            encode_blr(rows, cols, r, &ins)
        };
        let host = |b: &[u8], rows: usize, cols: usize| -> Vec<f32> {
            let mut w = vec![0f32; rows * cols];
            dequant_blr(b, rows, cols, &mut w).unwrap();
            w
        };
        let upload = |b: &[u8], rows: usize, cols: usize| -> DevMat {
            let (dev, held) = blr_dev(c, &fx, &[(b, &[rows, cols][..])]).unwrap();
            blr_handle(dev, 11, rows, cols, held).unwrap()
        };
        let xs = |n: usize, cols: usize, seed: &mut u64| -> Vec<f32> { (0..n * cols).map(|_| ((lcg(seed) % 2001) as f32 / 1000.0 - 1.0) * 3.0).collect() };
        let planes_of = |x: &[f32], n: usize, cols: usize| -> (Planes, Vec<Buf>) {
            let xb = Buf::from_slice(x).unwrap();
            let bufs: Vec<Buf> = (0..3).map(|_| Buf::new(n * cols * 2 + 64).unwrap()).collect();
            let planes = Planes { p0: bufs[0].ptr, p1: bufs[1].ptr, p2: bufs[2].ptr, stride: cols };
            unsafe { split(c, &fx, &planes, xb.ptr, cols, cols, n).unwrap() };
            let mut keep = bufs;
            keep.push(xb);
            (planes, keep)
        };
        let dot = |w: &[f32], x: &[f32], r: usize, j: usize, cols: usize| -> (f64, f64) {
            let (mut s, mut a) = (0f64, 0f64);
            for k in 0..cols {
                let p = w[r * cols + k] as f64 * x[j * cols + k] as f64;
                s += p;
                a += p.abs();
            }
            (s, a)
        };
        for (rows, cols, r, np) in [(40usize, 64usize, 40usize, 1usize), (300, 256, 64, 2), (1000, 512, 40, 2)] {
            let b = payload(rows, cols, r, np, &mut seed);
            let w = host(&b, rows, cols);
            let dm = upload(&b, rows, cols);
            for n in [1usize, 3, 11] {
                let x = xs(n, cols, &mut seed);
                let (planes, _keep) = planes_of(&x, n, cols);
                let res: Vec<f32> = (0..n * rows).map(|i| (i % 7) as f32 * 0.25).collect();
                let rb = Buf::from_slice(&res).unwrap();
                let y = Buf::new(n * rows * 4 + 64).unwrap();
                let set = mmaset(&[(&dm, y.ptr, rb.ptr, rows, rows)]).unwrap();
                unsafe { set.run(c, &fx, &planes, cols, n).unwrap() };
                c.sync().unwrap();
                let yd = down::<f32>(c, &y, n * rows);
                for j in 0..n {
                    for i in 0..rows {
                        let (s, a) = dot(&w, &x, i, j, cols);
                        let e = (yd[j * rows + i] as f64 - res[j * rows + i] as f64 - s).abs() / a.max(1e-30);
                        assert!(e < 1e-4, "{rows}x{cols} r {r} np {np} n {n} y[{j}][{i}] {} against {s} ({e})", yd[j * rows + i]);
                    }
                }
            }
        }
        // a gate/up pair: act(gate) * up into two bf16 planes
        let (inter, cols, r) = (264usize, 128usize, 48usize);
        let (gb, ub) = (payload(inter, cols, r, 1, &mut seed), payload(inter, cols, r, 2, &mut seed));
        let (wg, wu) = (host(&gb, inter, cols), host(&ub, inter, cols));
        let pm = {
            let (dev, held) = blr_dev(c, &fx, &[(&gb, &[inter, cols][..]), (&ub, &[inter, cols][..])]).unwrap();
            blr_handle(dev, 12, 2 * inter, cols, held).unwrap()
        };
        for n in [1usize, 5] {
            let x = xs(n, cols, &mut seed);
            let (planes, _keep) = planes_of(&x, n, cols);
            let (q0, q1) = (Buf::new(n * inter * 2 + 64).unwrap(), Buf::new(n * inter * 2 + 64).unwrap());
            let set = mmaset_pair(&pm, q0.ptr, q1.ptr, inter).unwrap();
            unsafe { set.run(c, &fx, &planes, cols, n).unwrap() };
            c.sync().unwrap();
            let (a0, a1) = (down::<u16>(c, &q0, n * inter), down::<u16>(c, &q1, n * inter));
            for j in 0..n {
                for i in 0..inter {
                    let (gv, ga) = dot(&wg, &x, i, j, cols);
                    let (uv, ua) = dot(&wu, &x, i, j, cols);
                    let want = gv / (1.0 + (-gv).exp()) * uv;
                    let bf = |h: u16| f32::from_bits((h as u32) << 16) as f64;
                    let got = bf(a0[j * inter + i]) + bf(a1[j * inter + i]);
                    // f32 sums of signed terms: the error scales with the terms' magnitudes
                    let tol = 1e-4 * (ga * uv.abs() + gv.abs() * ua) + 1e-6;
                    assert!((got - want).abs() <= tol, "pair n {n} [{j}][{i}] {got} against {want} (tolerance {tol})");
                }
            }
        }
    }
}
