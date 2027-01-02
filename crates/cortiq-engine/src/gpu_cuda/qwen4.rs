//! The `qwen4_exp` stack on CUDA: a chunk of tokens goes through every layer
//! on the card, one cuBLAS GEMM per projection and one kernel per glue step
//! (`qwen4.cu`). Sequence state (GDN matrices, conv rings, QSA keys/values,
//! indexer keys, PLE history) lives on the card between chunks.
//!
//! Experts stay in their file form (q4tp) in one arena allocation; a chunk
//! runs them as grouped tensor-core GEMMs straight from their slots (sm_80
//! and later, `prompt_grouped`) or expands them per sub-batch for a strided
//! batched GEMM. The arena is an LRU over (layer, expert) that never evicts
//! what the current layer needs.
//!
//! A speculation round runs as a *window* (`Dev::spec`): the chunk (at most
//! `tape` rows: eight, or 256 with the copy frames) goes through the stack with
//! the recurrent state (GDN matrix and conv ring, PLE history) left aside and
//! the inputs of those updates kept on a tape, and the most likely token of
//! every row comes back. `Dev::settle` then makes the rows that stand current
//! (the tape replays a shorter prefix when drafts were refused). Attention
//! state is positional and needs no rollback.

use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};
use std::time::Instant;

use super::{
    Buf, Ctx, DevMat, Gemm, MvJob, Res, bl, compile, cs, ctx, cu, derr, dev_mat, func, mv_shared_bytes, prec, push_job, rows_per_block,
    vram_budget,
};
use crate::linear_core::GdnWeights;
use crate::pipeline::{Act, DenseFfn, MoeFfn};
use crate::qtensor::QTensor;
use crate::qwen4_exp::{Cfg, GatedResidual, Globals, Latent, Layer, Mixer, PleWeights, QsaWeights, pass_label};
use crate::qwen4_loop::{KvPolicy, LoopAdapter, Visit};

/// Rows of one expert sub-batch (experts x the longest token list among them).
const XR: usize = 16384;
/// Experts of one sub-batch.
const XB: usize = 64;
/// Shared memory of `q4_qsa_uatt` (`QuSmem`): 64 rows of 256 halves and a stage's eight blocks with their memberships.
const QSA_UATT_SMEM: usize = 64 * 256 * 2 + 64;
/// Attention score scratch.
const SBUF: usize = 512 << 20;
/// Indexer score scratch (a part of the attention scratch).
const DS_BUDGET: usize = 256 << 20;
/// Largest chunk of tokens a call takes.
pub(crate) const MAX_CHUNK: usize = 14336;
/// Positions an attention cache starts with, and the least context window a card leaves room for.
const FIRST_CELLS: usize = 8192;

/// Qwen4's interleaved MRoPE sections `[t, h, w]` over its 32 rotary frequencies (`rope_parameters.mrope_section`).
pub(crate) const MROPE_SECTIONS: [usize; 3] = [11, 11, 10];

/// The context window the attention caches grow to: the pipeline's (`CMF_MAX_SEQ`, default 32 768), at least a
/// chunk. The caches grow by half at a time up to it, and the arena leaves the room they take there.
fn ctx_cap() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_MAX_SEQ").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(32_768).max(FIRST_CELLS))
}

/// Initial QSA KV cache capacity per layer (`CMF_QWEN_QSA_INIT_CAP`, default `FIRST_CELLS`).
fn qsa_init_cap() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CMF_QWEN_QSA_INIT_CAP")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|v| v.clamp(256, FIRST_CELLS).next_multiple_of(4))
            .unwrap_or_else(|| if lean_card() { 1280 } else { FIRST_CELLS })
    })
}

/// `CMF_QWEN_AHEAD=0`: a prompt chunk's host rows go to the card where they are used (`Ahead`).
fn ahead_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_AHEAD"))
}

/// Block keys an attention cache of `cap` positions holds: whole buckets of `Core::qsa_long`, all of which a window's
/// scores read whatever the context fills.
fn ix_blocks(cap: usize, cr: usize) -> usize {
    (cap / cr.max(1) + 1).next_power_of_two().max(1024)
}

/// Bytes the attention caches of `caches` layers grow into from their first chunk to the context window `ctx`,
/// and the new buffer of the largest single regrow beside its old one: per position the keys and values
/// (`kv` floats each), the indexer's raw keys (`idim`) and a block key every `cr` positions.
fn qsa_grow_bytes(caches: usize, kv: usize, idim: usize, cr: usize, ctx: usize) -> u64 {
    let ctx = ctx.next_multiple_of(cr.max(1));
    let per = |n: usize| (4 * (2 * n * kv + n * idim + ix_blocks(n, cr) * idim)) as u64;
    (per(ctx).saturating_sub(per(qsa_init_cap()))) * caches as u64 + (4 * ctx * kv) as u64
}

/// `CMF_QWEN_ELASTIC=0` keeps the arena in one allocation beside a reserve for the attention caches at the whole
/// context window. By default a card that cannot hold every expert gives the arena all but `ELASTIC_RESERVE` of
/// itself, as CUDA virtual memory mapped in chunks, and a pass whose attention caches need more takes chunks back
/// from the arena's last slots (their experts leave it); a sequence that starts again from position 0 hands them
/// back. Within 16 GB with a 40 960-token window that is 1.8 GB more of experts until a conversation needs it.
fn elastic_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !std::env::var("CMF_QWEN_ELASTIC").is_ok_and(|v| v.trim() == "0"))
}

/// What an elastic arena leaves free at load (the first passes' own allocations, cuBLAS, graphs), and what a pass
/// keeps free beside the attention caches' growth before it starts.
fn elastic_reserve() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CMF_QWEN_ELASTIC_RESERVE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|mb| mb.clamp(64, 2048) << 20)
            .unwrap_or_else(|| if lean_card() { 128 << 20 } else { 512 << 20 })
    })
}
const ELASTIC_MARGIN: u64 = 256 << 20;

/// The arena lacks no slot and the card has room left: the attention caches of a sequence that starts anew stay as large as
/// they are, or every prompt would grow them again, a wait for the card a buffer.
fn roomy(arena: &mut Arena) -> bool {
    arena.whole() && super::mem_free().unwrap_or(0) >= 4 * ELASTIC_MARGIN
}

/// An address range of the card backed by chunks of physical memory from its start: `map_to` / `unmap_to` move
/// its end (CUDA's virtual memory management). Kernels see one allocation at `ptr`.
pub(in crate::gpu_cuda) struct VmMem {
    ptr: cs::CUdeviceptr,
    size: usize,
    chunk: usize,
    handles: Vec<cs::CUmemGenericAllocationHandle>,
    ordinal: i32,
    /// The cards whose kernels see it.
    seen: Vec<i32>,
}

/// The cards `seen`, and the card `own` with them: without access of its own a card refuses even the first copy into
/// its memory (`CUDA_ERROR_INVALID_VALUE`).
fn with_own(seen: &[i32], own: i32) -> Vec<i32> {
    let mut v = seen.to_vec();
    if !v.contains(&own) {
        v.push(own);
    }
    v
}

#[cfg(test)]
#[test]
fn a_card_reaches_its_own_memory() {
    assert_eq!(with_own(&[0], 1), [0, 1]);
    assert_eq!(with_own(&[0, 1, 2], 1), [0, 1, 2]);
    assert_eq!(with_own(&[], 3), [3]);
}

impl VmMem {
    fn prop(ordinal: i32) -> cs::CUmemAllocationProp {
        // SAFETY: plain C data; zero is each enum's INVALID / NONE and every flag off
        let mut p: cs::CUmemAllocationProp = unsafe { std::mem::zeroed() };
        p.type_ = cs::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        p.location = cs::CUmemLocation { type_: cs::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE, id: ordinal };
        p
    }

    /// A range of `size` bytes with its first `bytes` mapped.
    fn new(size: usize, bytes: usize, ordinal: i32) -> Res<Self> {
        Self::sized(size, bytes, ordinal, 32 << 20, &[ordinal])
    }

    /// The same in chunks of `chunk` bytes at least, for the kernels of the cards `seen` and of the card it lies on.
    pub(in crate::gpu_cuda) fn sized(size: usize, bytes: usize, ordinal: i32, chunk: usize, seen: &[i32]) -> Res<Self> {
        let prop = Self::prop(ordinal);
        let mut gran = 0usize;
        unsafe { cs::cuMemGetAllocationGranularity(&mut gran, &prop, cs::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM) }
            .result()
            .map_err(derr)?;
        let chunk = chunk.next_multiple_of(gran.max(1));
        let size = size.max(bytes).next_multiple_of(chunk);
        let mut ptr: cs::CUdeviceptr = 0;
        unsafe { cs::cuMemAddressReserve(&mut ptr, size, 0, 0, 0) }.result().map_err(derr)?;
        let mut m = Self { ptr, size, chunk, handles: Vec::new(), ordinal, seen: with_own(seen, ordinal) };
        m.map_to(bytes)?;
        Ok(m)
    }

    pub(in crate::gpu_cuda) fn mapped(&self) -> usize {
        self.handles.len() * self.chunk
    }

    pub(in crate::gpu_cuda) fn size(&self) -> usize {
        self.size
    }

    pub(in crate::gpu_cuda) fn ptr(&self) -> cs::CUdeviceptr {
        self.ptr
    }

    /// What `map_to(bytes)` would take from the card.
    pub(in crate::gpu_cuda) fn lacks(&self, bytes: usize) -> usize {
        bytes.min(self.size).next_multiple_of(self.chunk).saturating_sub(self.mapped())
    }

    /// Back the range up to `bytes` (whole chunks); stops at the first chunk the card refuses.
    pub(in crate::gpu_cuda) fn map_to(&mut self, bytes: usize) -> Res<()> {
        let want = bytes.div_ceil(self.chunk).min(self.size / self.chunk);
        let prop = Self::prop(self.ordinal);
        let access = |id: &i32| cs::CUmemAccessDesc {
            location: cs::CUmemLocation { type_: cs::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE, id: *id },
            flags: cs::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        let desc: Vec<_> = self.seen.iter().map(access).collect();
        while self.handles.len() < want {
            let at = self.ptr + self.mapped() as u64;
            let mut h: cs::CUmemGenericAllocationHandle = 0;
            unsafe { cs::cuMemCreate(&mut h, self.chunk, &prop, 0) }.result().map_err(derr)?;
            let mapped = unsafe { cs::cuMemMap(at, self.chunk, 0, h, 0) }.result();
            if let Err(e) = mapped {
                let _ = unsafe { cs::cuMemRelease(h) }.result();
                return Err(derr(e));
            }
            if let Err(e) = unsafe { cs::cuMemSetAccess(at, self.chunk, desc.as_ptr(), desc.len()) }.result() {
                let _ = unsafe { cs::cuMemUnmap(at, self.chunk) }.result();
                let _ = unsafe { cs::cuMemRelease(h) }.result();
                return Err(derr(e));
            }
            self.handles.push(h);
        }
        Ok(())
    }

    /// Keep the chunks that cover the first `bytes`, give the rest back to the card.
    pub(in crate::gpu_cuda) fn unmap_to(&mut self, bytes: usize) {
        let keep = bytes.div_ceil(self.chunk);
        while self.handles.len() > keep {
            let h = self.handles.pop().unwrap_or(0);
            let at = self.ptr + self.mapped() as u64;
            let _ = unsafe { cs::cuMemUnmap(at, self.chunk) }.result();
            let _ = unsafe { cs::cuMemRelease(h) }.result();
        }
    }
}

impl Drop for VmMem {
    fn drop(&mut self) {
        self.unmap_to(0);
        let _ = unsafe { cs::cuMemAddressFree(self.ptr, self.size) }.result();
    }
}

/// The arena's memory: one allocation, or an elastic range (`elastic_on`).
struct ArenaMem {
    ptr: cs::CUdeviceptr,
    _plain: Option<Buf>,
    vm: Option<VmMem>,
}

/// Bytes the attention caches of `lws` (their extra passes' too) and the MTP head's grow by to hold the positions
/// below `end` (`qsa_room`'s growth, at once to `room`, `Core::room`), with the largest new buffer that stands beside
/// its old one meanwhile.
fn kv_need(lws: &[LayerW], mtp: Option<&MtpW>, d: &Dims, end: usize, room: usize) -> u64 {
    let kv = d.kvh * d.hd;
    let bytes = |cap: usize| (4 * (2 * cap * kv + cap * d.idim + ix_blocks(cap, d.cr) * d.idim)) as u64;
    let (mut sum, mut big) = (0u64, 0u64);
    let mut one = |cap: usize| {
        if end > cap {
            let nc = end.max((cap + cap / 2).min(ctx_cap())).max(room).next_multiple_of(d.cr);
            sum += bytes(nc).saturating_sub(bytes(cap));
            big = big.max((4 * nc * kv) as u64);
        }
    };
    for lw in lws.iter().chain(mtp.map(|m| &m.lw)) {
        if let Mix::Qsa(a) = &lw.mix {
            one(a.cap);
        }
        for set in &lw.alt {
            if let MixS::Qsa { cap, .. } = set {
                one(*cap);
            }
        }
    }
    sum + big
}

/// An elastic arena gives up its last slots where the attention caches would not grow to `end` beside `ELASTIC_MARGIN`; `to`:
/// the position the pass ends at.
fn elastic_room(k: &Core, lws: &[LayerW], mtp: Option<&MtpW>, arena: &mut Arena, held: &mut u64, end: usize, to: usize) -> Res<()> {
    let c = k.c;
    if arena.buf.vm.is_none() {
        return Ok(());
    }
    let kv_g = kv_need(lws, mtp, &k.d, end, k.room.load(Ordering::Relaxed));
    if kv_g == 0 {
        return Ok(());
    }
    let need = kv_g + ELASTIC_MARGIN;
    let free = super::mem_free().unwrap_or(u64::MAX);
    if free < need {
        let n_was = arena.n;
        let gave = arena.shrink(c, need - free)?;
        if gave > 0 {
            *held = held.saturating_sub(gave);
            c.resident.fetch_sub(gave.min(c.resident.load(Ordering::Relaxed)), Ordering::Relaxed);
            eprintln!(
                "qwen4 cuda: the attention caches take {} MiB of the arena for positions to {to}: {} of its {} slots stay",
                gave >> 20,
                arena.n,
                n_was
            );
        }
    }
    Ok(())
}

/// Token rows the small path takes: a decode step or a verify round.
const SMALL_ROWS: usize = 8;
/// The longest window whose rows' logits all stay on the card (`Dev::window_row`).
pub(crate) const ROWS_KEPT: usize = SMALL_ROWS;
/// Picks (token rows x top-k) a latent layer still computes straight from the NVFP4 slots; past
/// them a chunk expands each sub-batch's experts for the batched GEMMs.
const LAT_PICKS: usize = 512;
/// Token rows of one unit of the expert kernels (`Q4_UR` of `qwen4.cu`), the
/// words of a unit: the slot address, then the rows.
fn unit_rows() -> usize {
    4
}
fn unit_words() -> usize {
    2 + unit_rows()
}
/// Victims a scan of the arena keeps for the next misses, and the largest
/// miss count that keeps them (a decode step, not a prompt).
const SPARE: usize = 64;
const SPARE_NEED: usize = 8;

macro_rules! qfuncs {
    ($($name:ident),* $(,)?) => {
        struct QFuncs { $($name: cs::CUfunction,)* sm: QSmall, fp4: bool }
        impl QFuncs {
            fn load(c: &Ctx) -> Res<Self> {
                TC_ARCH.store(arch_num(c), Ordering::Relaxed);
                // CMF_QWEN_DEFS="-DQ4_GW=6 -DQ4_DW=8 ...": compile-time constants of the kernels (see the #ifndef blocks of qwen4.cu)
                // in the fast precision (the default) the expert kernels quantize their inputs to int8 per group of 32
                // and use __dp4a (EXP_DP4A); exact and tf32 keep the f32 dot
                let mut defs: Vec<String> = Vec::new();
                if prec().0 == Gemm::Half {
                    defs.push("-DEXP_DP4A=1".to_string());
                    // and the norms, gates and conv in f32 (F64OPS; CMF_QWEN_DEFS="-DF64OPS=1" keeps f64)
                    defs.push("-DF64OPS=0".to_string());
                }
                if q2_dp4a() {
                    defs.push("-DEXP_DP4A2=1".to_string());
                }
                // the q8 hyper-connection kernels exist only in the module of `CMF_QWEN_HC_Q8=1`
                if hc_q8() {
                    defs.push("-DHC_Q8=1".to_string());
                }
                if nv_tc_f16() {
                    defs.push("-DNV_TC_F16=1".to_string());
                    if exp_act16_on() {
                        defs.push("-DEXP_ACT16=1".to_string());
                    }
                    if exp_x16_on() {
                        defs.push("-DEXP_X16=1".to_string());
                    }
                    if nv_fast_deq_on() {
                        defs.push("-DNV_FAST_DEQ=1".to_string());
                    }
                }
                if gdn_coal() {
                    defs.push("-DGDN_COAL=1".to_string());
                }
                defs.push(format!("-DMH_D={}", mh_d_value()));
                defs.push(format!("-DMV_LO={}", mv_lo() as u32));
                if !nv_tc_xs() {
                    defs.push("-DNV_TC_XS=0".to_string());
                }
                if env_default_on("CMF_QWEN_FAST_UNITS") {
                    defs.push("-DFAST_UNITS=1".to_string());
                }
                // the row tiles of the tensor-core expert blocks (`exp_tc_tiles`)
                let (gt, dt) = exp_tc_tiles();
                defs.push(format!("-DNV_TC_GT={gt}"));
                defs.push(format!("-DNV_TC_DT={dt}"));
                let xf_cand = std::env::var("CMF_QWEN_XF_CAND")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .filter(|&v| (1..=9).contains(&v))
                    .unwrap_or(1);
                defs.push(format!("-DXF_CAND={xf_cand}"));
                if let Ok(v) = std::env::var("CMF_QWEN_DEFS") {
                    defs.extend(v.split_whitespace().map(str::to_string));
                }
                // `CMF_QWEN_CU_FILE=<path>`: the kernels' source (qwen4.cu, then its parts: _gdn, _qsa, _hc, _fp4, _dflash, _head, _ask and _xg2, in one file) from that
                // file instead of the built-in one (kernel work without a rebuild; the launches must still match)
                let file = std::env::var("CMF_QWEN_CU_FILE").ok().and_then(|p| std::fs::read_to_string(p).ok());
                let src = file.as_deref().unwrap_or(concat!(include_str!("qwen4.cu"), include_str!("qwen4_gdn.cu"), include_str!("qwen4_qsa.cu"), include_str!("qwen4_hc.cu"), include_str!("qwen4_fp4.cu"), include_str!("qwen4_dflash.cu"), include_str!("qwen4_head.cu"), include_str!("qwen4_ask.cu"), include_str!("qwen4_xg2.cu")));
                // the block-scaled `mma` of the FP4 tensor cores is no part of the plain Blackwell target, only of its
                // own one (`compute_120a`); an NVRTC that does not know that target leaves the f16 form
                let own = (arch_num(c) == 120 && prompt_fp4() > 0).then(|| {
                    let mut d = defs.clone();
                    d.push("-DFP4_MMA=1".to_string());
                    compile(src, d, Some("compute_120a"))
                });
                let (module, fp4) = match own {
                    Some(Ok(m)) => (m, true),
                    r => {
                        if let Some(Err(e)) = r {
                            eprintln!("qwen4 cuda: the FP4 tensor cores stay off, their kernels do not build here ({e})");
                        }
                        (compile(src, defs, c.arch)?, false)
                    }
                };
                Ok(Self { $($name: func(module, concat!("q4_", stringify!($name)))?,)* sm: QSmall::load(module, c)?, fp4 })
            }
        }
    };
}
qfuncs!(
    tile, grms, grms_inj, grms_inj4, grms_late, hc_low, hc_fold, inject, loop_entry, loop_mix, hist, hist_batch, gdn_conv, gdn_prep, gdn_gb, gdn_pre, gdn_conv_prep4, gdn_scan, gdn_scan_c, gdn_settle_p, gdn_ctl, gdn_blk, gdn_tc, gdn_out, gdn_out4, norm_rope, idx_reduce,
    idx_topk, qsa_softmax, qsa_merge, qsa_vis, qsa_sp_score, qsa_sp_soft, qsa_sp_vals, qsa_sp_valp, qsa_sp_vsum, qsa_dec_part_g, qsa_dec_sum, qsa_half, qsa_uni, qsa_uatt, qsa_scatter_g, norm_rope_g, qsa_bkey_g, idx_score_g, idx_bits8, idx_bits32, idx_score2, idx_sel, idx_score2_c, idx_sel_c, idx_union_g, qsa_wsum, hc_uf, exp_sumh, ple_gate, ple_conv, route, route_w8, route_w16, route_w32, route_units, router_f16, expand_exp, expand_exp_q8, expand_q8, expand_tubes, expand_q4t, h16_f32, h17_f32, to_wt, zero, gather, act,
    scatter, shared_add, argmax, argmax_p, argmax_m, rows_top, rows_pen, score, mtp_fuse, embed_q8, units, zc_note, tier_plan, tier_copy, lat_gu, lat_dn, lat_gu2, lat_dn2, lat_ggu, lat_gdn, gdn_scan_p, lat_mv2, lat_mv2i, lat_units, lat_gu3, lat_dn3, lat_sum, lat_expand, lat_act, lat_gmask, lat_mv, lat_put, lat_red, xg_gu2, xg_gu4, xg_dn, xg_gu8, xg_dn8, xg_count, xg_plan, xg_put, expand_nv, xg_gu5, xg_dn5, xg2_gu2, xg2_gu4, xg2_gu5, xg2_dn4, xg2_dn5, xg2_dn8, xf_quant, xf_gu1, xf_gu2, xf_dn1, xf_dn2, tk_part, tk_merge, df_tk_part, df_tk_merge,
    df_tap, df_tap_scatter, df_norm, df_norm4, df_conv, df_conv4, df_qk, df_qk_g, df_ctx, df_ctx_g, df_attn, df_attn4, df_attn4_g, df_glu, df_walk, df_walk_g, df_ctx16, df_ctx16_g, df_gate, df_spread, df_fill_j, df_conv4_j, df_qk_j, df_norm4_j, df_walk_j, df_taps_j, df_ctx16_j,
);
unsafe impl Send for QFuncs {}
unsafe impl Sync for QFuncs {}

/// The kernels of the small path: up to `SMALL_ROWS` token rows straight
/// from the stored weights (int8 bodies, f32 planes, raw expert slots), in
/// f32, with no dense plane and no cuBLAS call.
struct QSmall {
    /// By the number of rows, 1..=SMALL_ROWS.
    mvb: [cs::CUfunction; SMALL_ROWS],
    /// The same matvecs with int8-quantized inputs (`__dp4a`), the fast precision.
    mvq: [cs::CUfunction; SMALL_ROWS],
    /// The f32 matvecs that also take q4tp (kind 13), for a launch with a q4tp trunk matrix in it: kernels of their
    /// own, so the decoder's registers do not count against the q8_2f ones.
    mvt: [cs::CUfunction; SMALL_ROWS],
    /// The same launches with the q8_2f jobs on the TF32 tensor cores (`CMF_QWEN_MV_TC`, 256 threads).
    mvh: [cs::CUfunction; SMALL_ROWS],
    /// Those of up to `ASK_ROWS` rows with the weights asked for first and the inputs staged (`ask`), and the shared memory
    /// a block of them may take.
    mvs: [cs::CUfunction; ASK_ROWS],
    mvs_max: usize,
    /// The f32 matvec of a big q8_2f matrix over several rows, four of its own at a time (`q4_mvf*`).
    mvf: [cs::CUfunction; SMALL_ROWS],
    /// Whether the matvec of b + 1 rows (f32 / int8 / with q4tp) can run 512 threads (its registers allow it).
    mv512: [bool; SMALL_ROWS],
    mvq512: [bool; SMALL_ROWS],
    mvt512: [bool; SMALL_ROWS],
    hc_di: [cs::CUfunction; SMALL_ROWS],
    hc_up: [cs::CUfunction; SMALL_ROWS],
    /// The fold with four streams at once (`hc == 4`, rows of at most 48 words).
    hc_up4: [cs::CUfunction; SMALL_ROWS],
    /// The same down kernel and four-stream fold on grids of one wave (`hc_wave`).
    hc_dw: [cs::CUfunction; SMALL_ROWS],
    hc_uw4: [cs::CUfunction; SMALL_ROWS],
    /// `CMF_QWEN_HC_Q8=1`: the down kernel on q8 rows (the inject rows in wt) and the four-stream fold on q8 rows;
    /// None in the default module.
    hc_dq: Option<[cs::CUfunction; SMALL_ROWS]>,
    hc_uq4: Option<[cs::CUfunction; SMALL_ROWS]>,
    /// Those two on grids of one wave (`hc_wave`).
    hc_dqw: Option<[cs::CUfunction; SMALL_ROWS]>,
    hc_uqw4: Option<[cs::CUfunction; SMALL_ROWS]>,
    /// Those two on the TF32 tensor cores (`hc_tc`).
    hc_dqh: Option<[cs::CUfunction; SMALL_ROWS]>,
    hc_uqh4: Option<[cs::CUfunction; SMALL_ROWS]>,
    /// The whole mix, norm and inject included, in two launches for windows of up to `HC2_ROWS` rows (`hc2`).
    hc_nd: Option<[cs::CUfunction; HC2_ROWS]>,
    hc_uf: Option<[cs::CUfunction; HC2_ROWS]>,
    /// The same with half a stream's columns a block, for `HC2_HALVES..=SMALL_ROWS` rows (the first places are empty).
    hc_ndh: Option<[cs::CUfunction; SMALL_ROWS]>,
    hc_ufh: Option<[cs::CUfunction; SMALL_ROWS]>,
    /// A window's attention with its rows together, blocks of 1..=4 rows (`qsa_win_on`); None where a block may not have
    /// `QSA_WIN_SMEM` bytes of shared memory.
    qsa_win: Option<[cs::CUfunction; 4]>,
    /// The same for the block of a drafter behind the MTP head (`Flash::is_behind`).
    df_win: Option<cs::CUfunction>,
    /// The plain block's attention on tensor cores, and the kernel that joins its slices (`Flash::parts`).
    df_att: Option<[cs::CUfunction; 2]>,
    /// The same for the blocks of several conversations (`Flash::joint`).
    df_att_j: Option<[cs::CUfunction; 2]>,
    /// The two-step vocabulary head of the drafts (`qwen4/head.rs`).
    scan: Option<head::ScanFuncs>,
    exp_gu: cs::CUfunction,
    /// The same for q2tp gate/up.
    exp_gu2: cs::CUfunction,
    exp_d: cs::CUfunction,
    /// The down projection of the int8 path, four lanes a row.
    exp_d4: cs::CUfunction,
    /// Gate/up and down of NVFP4 experts.
    exp_gu5: cs::CUfunction,
    exp_d5: cs::CUfunction,
    /// The same on the BF16 tensor cores (`CMF_QWEN_EXP_TC`).
    exp_gu6: cs::CUfunction,
    exp_d6: cs::CUfunction,
    /// The same with a block's reads all in flight together (`exp_all`).
    exp_gu7: cs::CUfunction,
    exp_d7: cs::CUfunction,
    /// The router's choice and the unit list from its logits (`route2`).
    route_units2: cs::CUfunction,
    /// The warp router with Q4TP input packing for host-built units.
    route_host_q8: Option<cs::CUfunction>,
    /// `route_units2` that quantizes the experts' input beside its choice, and the kernels that ask for their weights first
    /// (`ask`): gate and up of q4tp, q2tp and NVFP4 experts, down of theirs (4 bits in the first two) and of q8_2f ones.
    route_units2x: cs::CUfunction,
    exp_gu9: cs::CUfunction,
    exp_gu9_2: cs::CUfunction,
    exp_gu9_5: cs::CUfunction,
    exp_d9: cs::CUfunction,
    exp_d9_5: cs::CUfunction,
    exp_d9_8: cs::CUfunction,
    /// Raw q8_2f Arena / ZeroCopy experts (inline f16 row/col scales, __dp4a).
        exp_gu8: cs::CUfunction,
    exp_d8: cs::CUfunction,
    /// The 8-bit tubes of a hot file (gate/up, down), plus __dp4a low-SMEM variants.
    tube_gu: cs::CUfunction,
    tube_d: cs::CUfunction,
    tube_gu_dp4a: cs::CUfunction,
    tube_d_dp4a: cs::CUfunction,
    exp_sum: cs::CUfunction,
    exp_sum4: cs::CUfunction,
    router_f16_4r: [cs::CUfunction; SMALL_ROWS],
    router_units_f16: [cs::CUfunction; SMALL_ROWS],
    /// Dynamic shared memory a block of the matvec kernels, of the hyper-connection kernels, of the
    /// expert kernels may take (each family has the most its kernels accept).
    mvb_max: usize,
    hc_max: usize,
    ex_max: usize,
    /// The same for the q8 hyper-connection kernels (0 without them).
    hcq_max: usize,
    /// The card's multiprocessors: the wave launches size their grids by them.
    sms: usize,
}

impl QSmall {
    fn load(module: cs::CUmodule, c: &Ctx) -> Res<Self> {
        // the tensor-core switches' default reads the card (`tc_switch`), the first of them below
        TC_ARCH.store(arch_num(c), Ordering::Relaxed);
        let set = |pre: &str| -> Res<[cs::CUfunction; SMALL_ROWS]> {
            let mut v = [std::ptr::null_mut(); SMALL_ROWS];
            for (i, f) in v.iter_mut().enumerate() {
                *f = func(module, &format!("q4_{pre}{}", i + 1))?;
            }
            Ok(v)
        };
        let (mvb, mvq, mvt, mvh) = (set("mvb")?, set("mvq")?, set("mvt")?, set("mvh")?);
        let mut mvs = [std::ptr::null_mut(); ASK_ROWS];
        for (b, f) in mvs.iter_mut().enumerate() {
            *f = func(module, &format!("q4_mvs{}", b + 1))?;
        }
        let mvf = set("mvf")?;
        let (route_units2x, exp_gu9, exp_gu9_2) = (func(module, "q4_route_units2x")?, func(module, "q4_exp_gu9")?, func(module, "q4_exp_gu9_2")?);
        let (exp_d9, exp_d9_8) = (func(module, "q4_exp_d9")?, func(module, "q4_exp_d9_8")?);
        let (exp_gu9_5, exp_d9_5) = (func(module, "q4_exp_gu9_5")?, func(module, "q4_exp_d9_5")?);
        let (router_f16_4r, router_units_f16) = (set("router_f16_4r_")?, set("router_units_f16_")?);
        let (hc_di, hc_up, hc_up4) = (set("hc_di")?, set("hc_up")?, set("hc_up4_")?);
        let (hc_dw, hc_uw4) = (set("hc_dw")?, set("hc_uw4_")?);
        let fits512 = |fs: &[cs::CUfunction; SMALL_ROWS]| -> [bool; SMALL_ROWS] {
            let mut v = [false; SMALL_ROWS];
            for (b, &f) in v.iter_mut().zip(fs) {
                *b = unsafe { cu::function::get_function_attribute(f, cs::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK) }
                    .is_ok_and(|t| t >= 512);
            }
            v
        };
        let (mv512, mvq512, mvt512) = (fits512(&mvb), fits512(&mvq), fits512(&mvt));
        let (exp_gu, exp_gu2, exp_d) = (func(module, "q4_exp_gu")?, func(module, "q4_exp_gu2")?, func(module, "q4_exp_d")?);
        let exp_d4 = func(module, "q4_exp_d4")?;
        let (exp_gu5, exp_d5) = (func(module, "q4_exp_gu5")?, func(module, "q4_exp_d5")?);
        let (exp_gu6, exp_d6) = (func(module, "q4_exp_gu6")?, func(module, "q4_exp_d6")?);
        let (exp_gu7, exp_d7) = (func(module, "q4_exp_gu7")?, func(module, "q4_exp_d7")?);
        let route_units2 = func(module, "q4_route_units2")?;
        // The partial-residency route has its own switch: the rest of
        // `ask` need not be faster on the same card.
        let host_ask = if arch_num(c) == 86 {
            crate::qwen4_exp::measured_switch("CMF_QWEN_HOST_ASK")
        } else {
            arch_num(c) >= 80 && env_flag("CMF_QWEN_HOST_ASK")
        };
        let route_host_q8 = if host_ask && exp_d4_on() {
            Some(func(module, "q4_route_host_q8")?)
        } else {
            None
        };
        let (exp_gu8, exp_d8) = (func(module, "q4_exp_gu_q8")?, func(module, "q4_exp_d_q8")?);
        let (tube_gu, tube_d) = (func(module, "q4_tube_gu")?, func(module, "q4_tube_d")?);
        let (tube_gu_dp4a, tube_d_dp4a) = (func(module, "q4_tube_gu_dp4a")?, func(module, "q4_tube_d_dp4a")?);
        // a block stages every row of the round: ask for all a block may have
        let family = |fs: &[cs::CUfunction]| -> usize {
            // the opt-in limit of a block is 227 KB on a datacenter part and 99 KB on a consumer Blackwell
            for want in [200usize << 10, 99 << 10, 96 << 10] {
                let ok = fs.iter().all(|&f| {
                    unsafe {
                        cu::function::set_function_attribute(
                            f,
                            cs::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            want as i32,
                        )
                    }
                    .is_ok()
                });
                if ok {
                    return want;
                }
            }
            48 << 10
        };
        let (mvb_max, ex_max) =
            (family(&[mvb.as_slice(), mvq.as_slice(), mvt.as_slice()].concat()), family(&[exp_gu, exp_gu2, exp_d, exp_d4, exp_gu5, exp_d5, exp_gu8, exp_d8, tube_gu, tube_d, tube_gu_dp4a, tube_d_dp4a]));
        // its q8 launches take no dynamic shared memory; the 4 KB of its sums are static
        family(&mvh);
        let mvs_max = family(&mvs).min(family(&mvf));
        let hc_max = family(&[hc_di.as_slice(), hc_up.as_slice(), hc_up4.as_slice(), hc_dw.as_slice(), hc_uw4.as_slice()].concat());
        let (hc_dq, hc_uq4) = if hc_q8() { (Some(set("hc_dq")?), Some(set("hc_uq4_")?)) } else { (None, None) };
        let (hc_dqw, hc_uqw4) = if hc_q8() { (Some(set("hc_dqw")?), Some(set("hc_uqw4_")?)) } else { (None, None) };
        let (hc_dqh, hc_uqh4) = if hc_q8() && hc_tc() { (Some(set("hc_dqh")?), Some(set("hc_uqh4_")?)) } else { (None, None) };
        let (hc_nd, hc_uf) = if hc_dqh.is_some() && hc2() {
            let few = |stem: &str| -> Res<[cs::CUfunction; HC2_ROWS]> {
                let mut v = [std::ptr::null_mut(); HC2_ROWS];
                for (b, f) in v.iter_mut().enumerate() {
                    *f = func(module, &format!("q4_{stem}{}", b + 1))?;
                }
                Ok(v)
            };
            (Some(few("hc_nd")?), Some(few("hc_uf")?))
        } else {
            (None, None)
        };
        let (hc_ndh, hc_ufh) = if hc_nd.is_some() && hc2_halves() {
            let many = |stem: &str| -> Res<[cs::CUfunction; SMALL_ROWS]> {
                let mut v = [std::ptr::null_mut(); SMALL_ROWS];
                for (b, f) in v.iter_mut().enumerate().skip(HC2_HALVES - 1) {
                    *f = func(module, &format!("q4_{stem}{}", b + 1))?;
                }
                Ok(v)
            };
            (Some(many("hc_ndh")?), Some(many("hc_ufh")?))
        } else {
            (None, None)
        };
        // a kernel whose block may take `QSA_WIN_SMEM` bytes of shared memory, and whether it may here
        let roomy = |name: &str| -> Res<(cs::CUfunction, bool)> {
            let f = func(module, name)?;
            let what = cs::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES;
            Ok((f, unsafe { cu::function::set_function_attribute(f, what, QSA_WIN_SMEM as i32) }.is_ok()))
        };
        let df_win = Some(roomy("q4_df_win")?).filter(|f| f.1).map(|f| f.0);
        let df_att = if arch_num(c) >= 80 { Some([func(module, "q4_df_att")?, func(module, "q4_df_att_sum")?]) } else { None };
        let df_att_j = if arch_num(c) >= 80 { Some([func(module, "q4_df_att_j")?, func(module, "q4_df_att_sum_j")?]) } else { None };
        let scan = head::ScanFuncs::load(c, |name| func(module, name))?;
        let qsa_win = if qsa_win_on() {
            let mut v = [std::ptr::null_mut(); 4];
            let mut room = true;
            for (b, f) in v.iter_mut().enumerate() {
                let (k, fits) = roomy(&format!("q4_qsa_win{}", b + 1))?;
                *f = k;
                room &= fits;
            }
            room.then_some(v)
        } else {
            None
        };
        let hcq_max = match (&hc_dq, &hc_uq4, &hc_dqw, &hc_uqw4) {
            (Some(a), Some(b), Some(cq), Some(d)) => family(&[a.as_slice(), b.as_slice(), cq.as_slice(), d.as_slice()].concat()),
            _ => 0,
        };
        // this card's count (the process-wide `sm_count` is the last card a context was made on)
        let sms = cu::device::get(c.ordinal)
            .ok()
            .and_then(|dev| unsafe { cu::device::get_attribute(dev, cs::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT) }.ok())
            .map_or(super::sm_count() as usize, |v| v.max(0) as usize);
        Ok(Self {
            mvb,
            mvq,
            mvt,
            mvh,
            mvs,
            mvs_max,
            mvf,
            mv512,
            mvq512,
            mvt512,
            hc_di,
            hc_up,
            hc_up4,
            hc_dw,
            hc_uw4,
            hc_dq,
            hc_uq4,
            hc_dqw,
            hc_uqw4,
            hc_dqh,
            hc_uqh4,
            hc_nd,
            hc_uf,
            hc_ndh,
            hc_ufh,
            qsa_win,
            df_win,
            df_att,
            df_att_j,
            scan,
            exp_gu,
            exp_gu2,
            exp_d,
            exp_d4,
            exp_gu5,
            exp_d5,
            exp_gu6,
            exp_d6,
            exp_gu7,
            exp_d7,
            route_units2,
            route_host_q8,
            route_units2x,
            exp_gu9,
            exp_gu9_2,
            exp_gu9_5,
            exp_d9,
            exp_d9_5,
            exp_d9_8,
            exp_gu8,
            exp_d8,
            tube_gu,
            tube_d,
            tube_gu_dp4a,
            tube_d_dp4a,
            exp_sum: func(module, "q4_exp_sum")?,
            exp_sum4: func(module, "q4_exp_sum4")?,
            router_f16_4r,
            router_units_f16,
            mvb_max,
            hc_max,
            ex_max,
            hcq_max,
            sms,
        })
    }
}

/// One matvec of a small-path launch: the weights (kind 7 = q8_2f with its
/// row scale and column field, kind 13 = q4tp with its codes and ladder
/// parameters, kind 4 = an f32 plane) and where the rows go.
#[derive(Clone, Copy)]
struct SOp {
    w: u64,
    aux0: u64,
    aux1: u64,
    rows: usize,
    kind: i32,
    y: u64,
}

impl SOp {
    fn q8(m: &DevMat, y: u64) -> Self {
        Self { w: m.w.ptr, aux0: m.aux0(), aux1: m.aux1(), rows: m.rows, kind: 7, y }
    }
    /// A projection held in the file's form (`DW::mv`): q8_2f (kind 7) or q4tp (kind 13).
    fn mat(m: &DevMat, y: u64) -> Self {
        Self { w: m.w.ptr, aux0: m.aux0(), aux1: m.aux1(), rows: m.rows, kind: m.kind as i32, y }
    }
    /// Rows `r0..r0 + rows` of such a projection (q8_2f: the column field is the whole matrix's).
    fn rows_of(m: &DevMat, r0: usize, rows: usize, y: u64) -> Self {
        let (w, a0, a1) = if m.kind == 13 {
            let gpr = m.cols / 32;
            (r0 * gpr * 16, r0 * cortiq_core::quant::q4tp_code_stride(gpr), r0 * 4)
        } else {
            (r0 * m.cols, r0 * 4, 0)
        };
        Self { w: m.w.ptr + w as u64, aux0: m.aux0() + a0 as u64, aux1: m.aux1() + a1 as u64, rows, ..Self::mat(m, y) }
    }
    fn f32(w: u64, rows: usize, y: u64) -> Self {
        Self { w, aux0: 0, aux1: 0, rows, kind: 4, y }
    }
    /// A small plane (`SmallPlane`): kind 17 when row-major f16, kind 16 when f16 in lane order, kind 4 when f32.
    fn small(p: &SmallPlane, y: u64) -> Self {
        Self { w: p.buf.ptr, aux0: 0, aux1: 0, rows: p.rows, kind: p.kind, y }
    }
}

/// A small plane `[rows][cols]` the small path's matvecs read whole and a prompt's GEMM reads in f32: a router with
/// the shared expert's gate row, a GDN layer's a and b rows. `kind` is 17 (row-major f16), 16 (f16 in lane order of
/// `q4_mvb*`), or 4 (row-major f32).
struct SmallPlane {
    buf: Buf,
    rows: usize,
    cols: usize,
    kind: i32,
}

/// The f16 bits of `v` when `v` is exactly an f16 value (zero, subnormal or normal), else None.
fn f16_exact(v: f32) -> Option<u16> {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127;
    let m = b & 0x7f_ffff;
    let h = if v == 0.0 {
        sign
    } else if (-14..=15).contains(&e) {
        sign | (((e + 15) as u16) << 10) | (m >> 13) as u16
    } else if (-24..-14).contains(&e) {
        // an f16 subnormal: (2^23 + m) 2^(e - 23) = k 2^-24 with k = (2^23 + m) >> (-1 - e)
        sign | ((0x80_0000 | m) >> (-1 - e)) as u16
    } else {
        return None;
    };
    // bits the encoding dropped show here
    (h2f(h).to_bits() == b).then_some(h)
}

/// The f16 bits of a plane `[rows][cols]` (cols a multiple of 256) in the lane order of kind 16 of `q4_mvb*`: value
/// (r, c) at r cols + 256 (c / 256) + 8 (c % 32) + (c / 32) % 8, so lane l of a warp finds its columns l, l + 32,
/// ... of a 256-column word in one 16 bytes. None when a value is not exactly an f16 one.
fn f16_lanes(d: &[f32], cols: usize) -> Option<Vec<u16>> {
    let mut out = vec![0u16; d.len()];
    for (row, dst) in d.chunks(cols).zip(out.chunks_mut(cols)) {
        for (c, &v) in row.iter().enumerate() {
            dst[(c & !255) + ((c & 31) << 3) + ((c >> 5) & 7)] = f16_exact(v)?;
        }
    }
    Some(out)
}

fn f16_rows(d: &[f32]) -> Option<Vec<u16>> {
    d.iter().map(|&v| f16_exact(v)).collect()
}

/// Launch shapes of the small path's kernels. They are bound by the latency
/// of a load more than by the bus, so what counts is how many warps have a
/// load in flight: `CMF_QWEN_CUDA_HC` = "chunk columns, threads of the down
/// kernel, of the up kernel", `CMF_QWEN_CUDA_EXP` = "threads and rows a block
/// of gate/up, of down"; `CMF_QWEN_CUDA_SHARE=0` gives every pick its own
/// unit.
#[derive(Clone, Copy)]
struct Tune {
    cw: usize,
    di_t: usize,
    up_t: usize,
    g_t: usize,
    g_rb: usize,
    d_t: usize,
    d_rb: usize,
    share: bool,
}

impl Tune {
    fn from_env() -> Self {
        let list = |name: &str, def: &[usize]| -> Vec<usize> {
            let mut v = def.to_vec();
            if let Ok(s) = std::env::var(name) {
                for (slot, part) in v.iter_mut().zip(s.split(',')) {
                    if let Some(x) = part.trim().parse::<usize>().ok().filter(|&x| x > 0) {
                        *slot = x;
                    }
                }
            }
            v
        };
        let threads = |t: usize| (t / 32 * 32).clamp(32, 1024);
        let hc = list("CMF_QWEN_CUDA_HC", &[1280, 512, 512]);
        let ex = list("CMF_QWEN_CUDA_EXP", &[512, 32, 256, 32]);
        let (g_t, d_t) = (threads(ex[0]), threads(ex[2]));
        Self {
            cw: (hc[0] / 8 * 8).max(8),
            di_t: threads(hc[1]),
            up_t: threads(hc[2]),
            g_t,
            g_rb: ex[1].min(g_t / 2),
            d_t,
            d_rb: ex[3].min(d_t),
            share: !std::env::var("CMF_QWEN_CUDA_SHARE").is_ok_and(|v| v.trim() == "0"),
        }
    }
}

/// The sparse attention's index (`q4_norm_rope`, `q4_idx_reduce`, `q4_idx_topk`) and its masked softmax
/// (`q4_qsa_softmax`): the skill bake (`bake_q4`) runs a long record's full attention through the runtime's own
/// selection of key blocks, ties included.
pub(super) fn qsa_index_kernels(c: &'static Ctx) -> Res<[cs::CUfunction; 4]> {
    let q = qf(c)?;
    Ok([q.norm_rope, q.idx_reduce, q.idx_topk, q.qsa_softmax])
}

/// The module of `qwen4.cu` on the card of `c`: compiled once a card (a kernel handle belongs to its context).
fn qf(c: &'static Ctx) -> Res<&'static QFuncs> {
    static QF: Mutex<Vec<(usize, Result<&'static QFuncs, String>)>> = Mutex::new(Vec::new());
    let key = c as *const Ctx as usize;
    let mut all = QF.lock().unwrap();
    if let Some((_, q)) = all.iter().find(|(k, _)| *k == key) {
        return q.clone();
    }
    let made = (|| -> Res<&'static QFuncs> {
        c.current()?;
        let q = QFuncs::load(c)?;
        // a round of eight rows stages 64 KB of latent inputs in `q4_lat_gu3`; `q4_hc_uf` holds 96 KB, `q4_xf_*2` 80
        // (`q4_xg2_*`: `XG2_SHARED`)
        for f in [q.lat_gu3, q.lat_dn3, q.hc_uf, q.xf_gu1, q.xf_gu2, q.xf_dn1, q.xf_dn2, q.xg2_gu2, q.xg2_gu4, q.xg2_gu5, q.xg2_dn4, q.xg2_dn5, q.xg2_dn8] {
            let _ = unsafe { cu::function::set_function_attribute(f, cs::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 96 << 10) };
        }
        Ok(Box::leak(Box::new(q)))
    })();
    all.push((key, made.clone()));
    made
}

/// Launch a kernel of `qwen4.cu`: grid, block size, then its arguments in the
/// kernel's own types (`i32`, `u64`, `f32`, `f64`).
macro_rules! go {
    ($c:expr, $f:expr, $grid:expr, $block:expr; $($a:expr),* $(,)?) => {
        unsafe { $c.launch($f, $grid, $block as u32, 0, kargs!($($a),*)) }?
    };
}

/// `go!` on a stream of one's own choice (`Core::apart`).
macro_rules! go_on {
    ($c:expr, $st:expr, $f:expr, $grid:expr, $block:expr; $($a:expr),* $(,)?) => {
        unsafe { $c.launch_on($st, $f, $grid, $block as u32, 0, kargs!($($a),*)) }?
    };
}

/// Streams beside the card's own, for the parts of a common window that do not depend on one another: in a recorded graph they
/// become branches, which the card runs at the same time.
struct Forks {
    st: [cs::CUstream; SMALL_ROWS - 1],
    ev: [cs::CUevent; SMALL_ROWS],
}

// SAFETY: handles of the card's context, used under its lock only
unsafe impl Send for Forks {}
unsafe impl Sync for Forks {}

impl Forks {
    /// `CMF_QWEN_TALKS_FORK=0`: none.
    fn new() -> Option<Self> {
        if !env_default_on("CMF_QWEN_TALKS_FORK") {
            return None;
        }
        let mut f = Self { st: [std::ptr::null_mut(); SMALL_ROWS - 1], ev: [std::ptr::null_mut(); SMALL_ROWS] };
        for s in &mut f.st {
            *s = cu::stream::create(cu::stream::StreamKind::NonBlocking).ok()?;
        }
        for e in &mut f.ev {
            *e = cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).ok()?;
        }
        Some(f)
    }
}

pub(crate) mod dflash;
mod head;
pub(crate) mod talks;

/// `CMF_QWEN_MV_INT8=1`: the small path's q8_2f matvecs on int8-quantized inputs (`q4_mvq*`, fast precision
/// only; the vocabulary head keeps the f32 dot). Off by default: unlike the expert kernels these matvecs are not
/// bound by their arithmetic. A PRO 6000 window measured the same (12.9 vs 12.9 ms) with 3.13 instead of 3.18
/// tokens a round; on a V100 it adds 1-3 % to a decode step and about doubles the logits' distance from the f32
/// reference.
fn mv_int8() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| prec().0 == Gemm::Half && std::env::var("CMF_QWEN_MV_INT8").is_ok_and(|v| v.trim() == "1"))
}

/// `CMF_QWEN_MV_TC=1`: the small path's q8_2f matvecs on the TF32 tensor cores (`q4_mvh*`, compute capability
/// 8.0 and up, fast precision only; the vocabulary head keeps the f32 dot). A window of eight rows reads each weight
/// once into one product where the f32 kernels were bound by their shared memory.
fn mv_tc() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        prec().0 == Gemm::Half
            && match std::env::var("CMF_QWEN_MV_TC").ok().as_deref().map(str::trim) {
                Some("1") => true,
                Some("0") => false,
                _ => {
                    let arch = TC_ARCH.load(Ordering::Relaxed);
                    crate::qwen4_exp::measured_default() && (arch / 10 == 12 || matches!(arch, 70 | 80 | 86 | 89))
                }
            }
    })
}

/// `CMF_QWEN_MV_LO`: the inputs of those matvecs as two TF32 numbers each, the rounded value and what the rounding left, in
/// two products: 22 bits of an input and not 11. By default where it was measured, an RTX 4090 (8.9): one, two and four
/// requests at once at 208 / 391 / 541 tok/s with it and 200 / 388 / 531 without, the same within the scatter.
fn mv_lo() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| match std::env::var("CMF_QWEN_MV_LO").ok().as_deref().map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => TC_ARCH.load(Ordering::Relaxed) == 89,
    })
}

fn mv_tc_min_rows() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CMF_QWEN_MV_TC_MIN_ROWS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| (1..=SMALL_ROWS).contains(&v))
            .unwrap_or_else(|| if TC_ARCH.load(Ordering::Relaxed) == 70 { 2 } else { 1 })
    })
}

/// The most rows of a window whose matvecs stage their inputs (`q4_mvs*`).
const ASK_ROWS: usize = 4;

/// `CMF_QWEN_ASK`: the small path's q8_2f matvecs and the experts with every weight of a thread asked for before it
/// prepares its inputs (`qwen4_ask.cu`), and a prompt chunk's experts of `qwen4_xg2.cu`; compute capability 8.0 and up in the fast precision. By default where they were
/// measured: an A100 (8.0) and an RTX 4090 (8.9).
fn ask() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        let arch = TC_ARCH.load(Ordering::Relaxed);
        prec().0 == Gemm::Half
            && arch >= 80
            && match std::env::var("CMF_QWEN_ASK").ok().as_deref().map(str::trim) {
                Some("1") => true,
                Some("0") => false,
                _ => crate::qwen4_exp::measured_default() && matches!(arch, 80 | 89),
            }
    })
}

/// The compute capability of the last module built (`QSmall::load`), as 120 for 12.0.
static TC_ARCH: AtomicU32 = AtomicU32::new(0);

/// The tensor-core switches of the small path (`mv_tc`, `exp_tc`, `hc_tc`) in the fast precision: `=1` on, `=0`
/// off, unset on where they were measured, Qwen4-35B-A3B on Blackwell (compute capability 12): an RTX PRO 6000
/// decoded the three texts at 387, 648 and 276 tok/s with them against 330, 572 and 260 without, the perplexity
/// through 8-row windows level (5.448 against 5.434 on text, 5.655 against 5.670 on code).
fn tc_switch(env: &str) -> bool {
    prec().0 == Gemm::Half
        && match std::env::var(env).ok().as_deref().map(str::trim) {
            Some("1") => true,
            Some("0") => false,
            _ => crate::qwen4_exp::measured_default() && TC_ARCH.load(Ordering::Relaxed) / 10 == 12,
        }
}

/// [`tc_switch`] for what an RTX 3060 (compute capability 8.6) ran faster too, on by default there as well: the `q4tp` file
/// with 12 GB, greedy, the mean of code, JSON, prose, Russian and an answer after 1,778 tokens at 100 tok/s with `mv_tc`,
/// `hc_tc`, `hc2` and `route2` against 83 without. An A100 (8.0) as well: the same four texts with drafts at 234 tok/s
/// against 181, perplexity 8.791 against 8.771. An RTX 4090 (8.9) with `ask`: two conversations at once with drafts at
/// 348 tok/s against 259, four at 482 against 368; the loss of a token over 40,920 of them with `mv_tc` (and [`mv_lo`])
/// against without it: +0.0006 +- 0.0012.
fn tc_switch_86(env: &str) -> bool {
    tc_switch(env)
        || prec().0 == Gemm::Half
            && std::env::var_os(env).is_none()
            && crate::qwen4_exp::measured_default()
            && matches!(TC_ARCH.load(Ordering::Relaxed), 80 | 86 | 89)
}

/// `CMF_QWEN_HC_TC=1` (with the q8 mix): the small path's hyper-connection mix on the TF32 tensor cores
/// (`q4_hc_dqh*` / `q4_hc_uqh4_*`), as `mv_tc` does the trunk's matvecs.
fn hc_tc() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| tc_switch_86("CMF_QWEN_HC_TC"))
}

/// The most rows of a window whose mix takes two launches (`q4_hc_nd*`, `q4_hc_uf*`): at 2 rows 7.3 -> 5.6 us beside
/// three launches, at 4 10.3 -> 8.9, at 8 10.2 -> 12.3 (RTX PRO 6000 Blackwell), so wider ones keep the three.
const HC2_ROWS: usize = 4;

/// The fewest rows of a window whose two launches take half a stream's columns a block (`q4_hc_ndh*`, `q4_hc_ufh*`):
/// at 4 rows 8.8 -> 5.3 us, at 8 rows 10.7 (three launches) -> 8.8, at 2 no better than whole streams.
const HC2_HALVES: usize = 3;

/// `CMF_QWEN_HC2_HALVES=0`: the wider windows' mix without them.
fn hc2_halves() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_HC2_HALVES"))
}

/// `CMF_QWEN_EXP_ALL`: the experts' gate and up and down with all of a block's reads in flight together (`q4_exp_gu7`,
/// `q4_exp_d7`), for experts of 2048 x 512 on the f16 tensor cores; by default on Blackwell.
fn exp_all() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        tc_switch("CMF_QWEN_EXP_ALL") && nv_tc_f16() && exp_act16_on() && exp_x16_on() && nv_fast_deq_on() && !nv_tc_xs() && exp_tc_tiles() == (1, 4)
    })
}

/// The fewest rows of a window whose gate and up go that way: at 2 the plain kernel already fills the bus.
const EXP_ALL_ROWS: usize = 3;

/// `CMF_QWEN_ROUTE2`: the router's choice and the unit list in one launch of their own that works on the logits
/// (`q4_route_units2`); by default on Blackwell.
fn route2() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| tc_switch_86("CMF_QWEN_ROUTE2"))
}

/// `CMF_QWEN_HC2`: those two launches; by default where `hc_tc` is on by default (Blackwell).
fn hc2() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| tc_switch_86("CMF_QWEN_HC2"))
}

/// Whether the kernels written for the early launches of compute capability 9.0 run on this card. They read all they can before
/// the wait for the launch before them; an 8.x card has no such wait, so there it is only the fewer launches and trips
/// through the L2 that count: with `env` set to 1.
fn early_too(c: &Ctx, env: &str) -> bool {
    match arch_num(c) {
        90.. | 80 => true,
        a => a > 80 && std::env::var(env).is_ok_and(|v| v.trim() == "1"),
    }
}

/// The column chunk of `q4_hc_dqh*`: a block's 16 rows over 1024 columns, its warps two 64-column steps each.
const HC_TC_CW: usize = 1024;

/// Rows a block of `q4_mvh*` takes of a q8_2f job: 16 rows a warp, the 8 warps of a block over 128 rows of a large
/// matrix down to 16 rows (and the columns split 8 ways) of a small one, so that a launch has blocks for the card.
/// A V100 has 80 multiprocessors for them and does best with 32 rows of any large matrix (12288 x 2048: 45.0 -> 40.2
/// us against 64 rows, 40.6 with 16; 4096 x 2048: 18.1 us, 20.1 with 16). So does an RTX PRO 6000 Blackwell with its
/// 188 (12288 x 2048: 20.2 -> 18.2 us at 2 input rows, 22.5 -> 19.1 at 8).
fn mvh_rpb(rows: usize, volta: bool) -> usize {
    match rows {
        r if volta && r >= 4096 => 32,
        r if r >= 16384 => 128,
        r if r >= 4096 => 32,
        _ => 16,
    }
}

fn lean_scratch_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_LEAN_SCRATCH"))
}

fn mh_d_value() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CMF_QWEN_MH_D")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(2)
    })
}

fn router_f16_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_ROUTER_F16"))
}

fn router_units_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_ROUTER_UNITS"))
}

fn small_f16_gemm_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_SMALL_F16_GEMM"))
}

/// `CMF_QWEN_ZC_SWAPS=1` (with `CMF_QWEN_ZERO_COPY=1`): the windows run on the lean path with the misses read in
/// place, and between windows the experts they missed most are swapped into the arena for its coldest ones (which
/// stay pinned, so the card still reads them in place): the arena follows the conversation with no host wait
/// inside a window, and the windows run as graphs.
fn zc_swaps() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| zero_copy() && std::env::var("CMF_QWEN_ZC_SWAPS").is_ok_and(|v| v.trim() == "1"))
}

/// Experts a swap round may bring in (`CMF_QWEN_ZC_SWAP_N`, default 128). A copy into the arena is one DMA from
/// pinned pages, where a read in place crosses the bus again in every window that picks the expert: on a change
/// of topic the windows that read hundreds of experts in place took 40 ms against 6 once they were in.
fn zc_swap_n() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_ZC_SWAP_N").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(128))
}

/// The decaying count of in-place reads an expert needs to be swapped in (`CMF_QWEN_ZC_MIN`, default 1: any miss).
fn zc_min() -> f32 {
    static V: OnceLock<f32> = OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_ZC_MIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1.0))
}

/// Passes between two swap rounds (`CMF_QWEN_ZC_EVERY`, default 1).
fn zc_every() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_ZC_EVERY").ok().and_then(|v| v.trim().parse().ok()).filter(|&n| n > 0).unwrap_or(1))
}

/// `CMF_QWEN_EXP_TC=1`: a decode step's and a verify window's NVFP4 experts on the BF16 tensor cores
/// (`q4_exp_gu6` / `q4_exp_d6`, compute capability 8.0 and up, fast precision only): the weights exact, the inputs
/// rounded to BF16 where the int8 kernels quantize them per group of 32.
fn exp_tc() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| tc_switch("CMF_QWEN_EXP_TC"))
}

fn env_flag(name: &str) -> bool {
    std::env::var(name).ok().as_deref().map(str::trim) == Some("1")
}

fn env_default_on(name: &str) -> bool {
    std::env::var(name).ok().as_deref().map(str::trim) != Some("0")
}

fn cc80_default_on(name: &str) -> bool {
    prec().0 == Gemm::Half
        && match std::env::var(name).ok().as_deref().map(str::trim) {
            Some("1") => true,
            Some("0") => false,
            _ => TC_ARCH.load(Ordering::Relaxed) >= 80,
        }
}

fn nv_tc_f16() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| cc80_default_on("CMF_QWEN_NV_TC_F16"))
}

fn exp_act16_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| cc80_default_on("CMF_QWEN_EXP_ACT16"))
}

fn exp_x16_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| cc80_default_on("CMF_QWEN_EXP_X16"))
}

fn ple_graph_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_PLE_GRAPH"))
}

/// `CMF_QWEN_PLE_LATE=0`: a window's n-gram rows are read before anything of it runs. Under the host tier the table is on the
/// disk for the most part, and the layers below the one that takes the rows run while they are read.
fn ple_late_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_PLE_LATE") && std::env::var_os("CMF_QWEN_NO_PLE").is_none())
}

fn fast_df_tk_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_FAST_DF_TK"))
}

fn nv_fast_deq_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| cc80_default_on("CMF_QWEN_NV_FAST_DEQ"))
}

fn gdn_coal() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| cc80_default_on("CMF_QWEN_GDN_COAL"))
}

/// The small f16 planes as rows (kind 17), which `q4_mvh*` alone reads: only where the small path's matvecs run on it
/// ([`mv_tc`]). Elsewhere (compute capability 8.x by default) they are kind 16, in the lane order of `q4_mvb*`.
fn mv_f16_tc() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| mv_tc() && cc80_default_on("CMF_QWEN_MV_F16_TC"))
}

fn route_units_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_ROUTE_UNITS"))
}

fn exp_sum4_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_EXP_SUM4"))
}

fn hc_skip_h() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_HC_SKIP_H"))
}

fn nv_tc_xs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_flag("CMF_QWEN_NV_TC_XS"))
}

/// The 16-row tiles a block of `q4_exp_gu6` / `q4_exp_d6` takes (`CMF_QWEN_EXP_TC_TILES=<gu>,<down>`, each 1, 2,
/// 4 or 8; default 1,4): fewer rows a block make more blocks for a window's few units, each warp a longer share
/// of the columns.
fn exp_tc_tiles() -> (usize, usize) {
    static V: OnceLock<(usize, usize)> = OnceLock::new();
    *V.get_or_init(|| {
        let ok = |v: usize| [1, 2, 4, 8].contains(&v);
        let got: Vec<usize> =
            std::env::var("CMF_QWEN_EXP_TC_TILES").ok().map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default();
        match got[..] {
            [g, d] if ok(g) && ok(d) => (g, d),
            // measured on Qwen4-35B-A3B (RTX PRO 6000, a conversation's 3-row windows): 1,4 took the experts 1.68 ms
            // a window against 1.87 for 2,4 and 1.81 without the staged inputs
            _ => (1, 4),
        }
    })
}

/// Rows a block of `q4_exp_gu6` / `q4_exp_d6` takes.
fn exp_tc_grows() -> usize {
    16 * exp_tc_tiles().0
}
fn exp_tc_drows() -> usize {
    16 * exp_tc_tiles().1
}

/// `CMF_QWEN_Q2_DP4A`: the q2tp gate/up kernel (`q4_exp_gu2`) on int8-quantized inputs and `__dp4a`, as the q4tp
/// expert kernels run in the fast precision (EXP_DP4A2 of `qwen4.cu`). On by default for Qwen4-35B-A3B, where its
/// KL against bf16 was checked on an L4 (`measured_switch`: 0.450 against 0.457 with the f32 dot), off for the rest
/// of the family; the exact precision ignores it.
fn q2_dp4a() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| prec().0 == Gemm::Half && crate::qwen4_exp::measured_switch("CMF_QWEN_Q2_DP4A"))
}

/// A q4tp trunk projection (GDN, QSA, PLE, the MTP head's fc) is held as the file stores it and runs through the
/// small path's kind 13 (`mvb_q4t`): about half the bytes of q8_2f a token, the file's weights in an f32 dot. It used
/// to become an f16 plane, twice the bytes of q8_2f, and its decode fell back to cuBLAS on one row.
/// `CMF_QWEN_Q4_TRUNK=0` keeps the f16 planes.
fn q4_trunk() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !std::env::var("CMF_QWEN_Q4_TRUNK").is_ok_and(|v| v.trim() == "0"))
}

/// `CMF_QWEN_HC_Q8`: the hyper-connection down and up projections held as q8_2f (int8 rows, a row scale and a
/// column field), made at load time from the file's f16 (or taken as they are from a q8_2f file): half the bytes
/// of the f16 planes, every mix of a token. The inject rows stay in the GEMM operand type. The small path runs
/// `q4_hc_dq*` / `q4_hc_uq4_*`; a prompt chunk expands the rows into the scratch plane for its GEMMs. The converter
/// keeps HC at f16 (the mixes feed sigmoid residual gates); on by default for Qwen4-35B-A3B, where the q8 rounding's
/// KL against bf16 stayed within the paths' noise on an L4 (`measured_switch`), off for the rest of the family.
fn hc_q8() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| crate::qwen4_exp::measured_switch("CMF_QWEN_HC_Q8"))
}

/// The column chunk of the q8 down kernel: `CMF_QWEN_CUDA_HC`'s first value at a multiple of 16 (a word of 16 int8).
fn hcq_cw(t: &Tune) -> usize {
    (t.cw / 16 * 16).max(16)
}

/// The small path's hyper-connection mix on grids of one wave (`q4_hc_dw*` / `q4_hc_uw4_*`, and `q4_hc_dqw*` /
/// `q4_hc_uqw4_*` under `CMF_QWEN_HC_Q8=1`). The old launches give a warp one row of the down projection (one d of
/// the up) and size the grid by the rows: 119 and 128 blocks of 512 threads for a 35B mix, which an L4's 58 SMs run
/// in more than one wave at those kernels' registers, each wave a load latency of its own (the q8 pair measured 130
/// and 165 GB/s where the trunk's matvecs reach 250). The wave kernels walk several rows a warp with the next round
/// of words in flight, and the host takes as many blocks as the card holds at once (the driver's occupancy for the
/// kernel's registers and shared memory, times the SMs). Every sum is the old kernel's to the bit: the same lanes
/// take the same words in the same order and the chunks are summed in the same order; only which warp does it
/// changes. `CMF_QWEN_HC_WAVE=0` keeps the old launches.
fn hc_wave() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !std::env::var("CMF_QWEN_HC_WAVE").is_ok_and(|v| v.trim() == "0"))
}

/// Blocks of `f` (`threads` threads, `smem` bytes of dynamic shared memory) one multiprocessor holds at once, as the
/// driver's occupancy calculator says (registers, shared memory, threads), kept by shape: a query a launch would cost
/// a driver call on every mix of a decode step. 0 when the driver cannot say.
fn blocks_per_sm(f: cs::CUfunction, threads: usize, smem: usize) -> usize {
    static KEPT: Mutex<Option<HashMap<(usize, usize, usize), usize>>> = Mutex::new(None);
    let key = (f as usize, threads, smem);
    if let Some(&v) = KEPT.lock().unwrap().as_ref().and_then(|m| m.get(&key)) {
        return v;
    }
    let mut nb: std::os::raw::c_int = 0;
    let r = unsafe { cs::cuOccupancyMaxActiveBlocksPerMultiprocessor(&mut nb, f, threads as std::os::raw::c_int, smem) };
    let v = if r == cs::CUresult::CUDA_SUCCESS && nb > 0 { nb as usize } else { 0 };
    KEPT.lock().unwrap().get_or_insert_with(HashMap::new).insert(key, v);
    v
}

fn grms4() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !std::env::var("CMF_QWEN_GRMS4").is_ok_and(|v| v.trim() == "0"))
}

fn exp_d4_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| prec().0 == Gemm::Half && !std::env::var("CMF_QWEN_EXP_D4").is_ok_and(|v| v.trim() == "0"))
}

/// `CMF_QWEN_MV_WIDE=0`: every small-path matvec on 256 threads.
fn mv_wide() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !std::env::var("CMF_QWEN_MV_WIDE").is_ok_and(|v| v.trim() == "0"))
}

/// `CMF_QWEN_F16_SMALL=0`: the routers (with the shared expert's gate row) and the GDN layers' a/b rows stay f32
/// planes on the card, as before. By default such a plane stays f16 there when every value of it is an f16 one (the
/// file stores them F16 and the host widened them exactly), in the lane order of kind 16 of `q4_mvb*`: the decode's
/// router matvec (257 x 2048) read 2.1 MB a layer in f32, 12.3 us on an L4, and reads half that. Kind 16 sums each
/// lane's products in kind 4's order, so the logits are the same bits. A prompt's chunk or a copy frame's window
/// (over eight rows) widens the plane back into the scratch plane for the same f32 GEMM: one launch more a plane
/// and about 1 MB more traffic a router, by estimate some 0.2-0.3 ms a chunk or frame step on an L4 against about
/// 0.25 ms a decode token saved. A plane the small path would not read (`CMF_QWEN_CUDA_SMALL=0`, a GDN layer
/// whose qkv or z is held as a dense plane) stays f32, so no decode widens one. A V100 keeps f32 (its kind 4 sums
/// four columns a lane, an order kind 16 does not keep).
fn f16_small() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !std::env::var("CMF_QWEN_F16_SMALL").is_ok_and(|v| v.trim() == "0"))
}

/// `CMF_QWEN_CUDA_SMALL=0`: no small path; every window, a decode's single row too, takes the chunk's GEMMs.
fn small_on() -> bool {
    std::env::var("CMF_QWEN_CUDA_SMALL").map(|v| v != "0").unwrap_or(true)
}

/// `CMF_QWEN_ROUTE_WARP=0`: the route by `q4_route`, a block of 256 threads a token (8.4 us a decode layer on an
/// L4, most of it barriers and every thread ranking its expert against all the others). By default `q4_route_w*`,
/// a warp a token with no barrier, for up to 1024 experts and a top 32 (wider routes keep `q4_route`). Its weights
/// and picks are the generic `q4_route`'s bit for bit (the same expressions, its sum tree, its order of picks).
/// Compute capability 7.0 builds a `q4_route` of its own (a warp form whose sum tree and masked picks differ), so
/// there the default is off and `=1` turns it on.
fn route_warp(volta: bool) -> bool {
    let _ = volta;
    static V: OnceLock<Option<bool>> = OnceLock::new();
    let set = *V.get_or_init(|| match std::env::var("CMF_QWEN_ROUTE_WARP").as_deref().map(str::trim) {
        Ok("0") => Some(false),
        Ok("1") => Some(true),
        _ => None,
    });
    set.unwrap_or(true)
}

/// Shared memory a q4_mvb* block takes per input row: the side-by-side layout (MV_CONTIG, columns up to MV_CMAX)
/// keeps 20 floats per 16 columns, the transposed one 16 per chunk plus an odd stride.
fn mv_row_bytes(cols: usize) -> usize {
    if cols <= 4096 { (cols >> 4) * 20 * 4 } else { 16 * ((cols >> 4) | 1) * 4 }
}

/// Shared memory of kind 13 (q4tp, `mvb_q4t`) per input row: 36 floats a group of 32 (`MT_G`).
fn mvt_row_bytes(cols: usize) -> usize {
    (cols >> 5) * 36 * 4
}

/// Floats a row's ladder takes in a kind 13 block's shared memory (`MT_L`), after the staged rows.
const MT_LAD: usize = 33;
/// The most rows a small-path matvec block owns (`rows_per_block`, and the wide launches of `mvb_x`).
const MV_RPB_MAX: usize = 80;

/// A q4tp projection as kind 13 of the small path (`mvb_q4t`): the file's bytes in one allocation, the nibbles at
/// its start, the packed rung codes (aux0) and the rows' (f16 lo, f16 step) (aux1) as views of it. The ladder is
/// made on the card: 4 bytes a row read where `dev_mat(6)` reads its 128-byte expansion. Not kind 6, whose aux
/// planes differ, nor 5 (hyb's int8 tiles): a number no arm uses, so a matrix of another layout cannot pass for it.
fn q4t_mat(bytes: &[u8], rows: usize, cols: usize) -> Res<DevMat> {
    use cortiq_core::quant::q4tp_sections;
    if cols == 0 || !cols.is_multiple_of(32) {
        return Err("q4tp width not a multiple of 32".into());
    }
    let (params_off, codes_off, stride) = q4tp_sections(rows, cols);
    if bytes.len() < codes_off + rows * stride {
        return Err("q4tp payload shorter than its planes".into());
    }
    let all = Buf::from_slice(&bytes[..codes_off + rows * stride])?;
    let (codes, params) = (all.view(codes_off, rows * stride), all.view(params_off, rows * 4));
    Ok(DevMat { kind: 13, rows, cols, w: Arc::new(all), aux0: Some(codes), aux1: Some(params), held: bytes.len() as u64 })
}

/// `CMF_QWEN_ZERO_COPY=1`: the experts outside the arena are mapped into the card's address space and read in
/// place over the bus, so the full route runs on the lean path with no host wait (same text as the host-admitted
/// route). Off by default: on a 5090 + EPYC host the bus (52 GB/s) carries about a fifth of the routing of the
/// 256-expert cut and the window took 33-35 ms against 27 ms with host admissions (aquarium 81 vs 86 tok/s);
/// the first request of a server was faster (66 vs 40 tok/s), and a slow host CPU would favour it.
fn zero_copy() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_ZERO_COPY").is_ok_and(|v| v.trim() == "1"))
}

/// The arena holds every routed expert of the backbone and the MTP head's beside them when the card has the room:
/// the cap leaves the head's experts room of their own, the experts go in at load, and once the backbone is
/// whole its route needs no mask and no admission, so every layer of a decode step or a verify window takes the
/// lean path (units built on the card, no wait for the host between the layers). `CMF_QWEN_HOLD_ALL=0` keeps
/// the arena as before: capped at the backbone's count, filled by use, the host route at every layer.
fn hold_all() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !std::env::var("CMF_QWEN_HOLD_ALL").is_ok_and(|v| v.trim() == "0"))
}

/// `CMF_QWEN_WHOLE_ROUTE=0`: a backbone held whole keeps the host route (the arena as `hold_all` fills it; the
/// A/B of the route alone).
fn whole_route() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| hold_all() && !std::env::var("CMF_QWEN_WHOLE_ROUTE").is_ok_and(|v| v.trim() == "0"))
}

/// The plain head's vocabulary matvec on the small path's kernel (`mvb_x`: the f32 dot of `mv_multi` with several
/// loads a lane in flight, as the verify windows' head runs; the row scale goes on after the warp's sum, so the low
/// bits of a logit may differ from `mv_multi`'s); `CMF_QWEN_HEAD_MVB=0` keeps `mv_multi`.
fn head_mvb() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !std::env::var("CMF_QWEN_HEAD_MVB").is_ok_and(|v| v.trim() == "0"))
}

/// The most rows of a scored chunk the head takes a launch (`Core::head_rows_score`): `SMALL_ROWS`, or
/// `CMF_QWEN_SCORE_ROWS` of them (1..=`SMALL_ROWS`). More than one go together only where the head's mix keeps
/// the rows apart (`Core::head_mix_apart`: the q8 small kernels); a head mixed by GEMMs takes one row a launch
/// whatever this says. With 1 every scored row goes through the very launches `Core::head` makes for a chunk's
/// last row (the kernels of one row), which is the reference the wider launches are held to: the sums of a
/// document scored both ways are to be equal to the bit.
fn score_group() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CMF_QWEN_SCORE_ROWS").ok().and_then(|v| v.trim().parse::<usize>().ok()).map_or(SMALL_ROWS, |r| r.clamp(1, SMALL_ROWS))
    })
}

/// `CMF_QWEN_SCORE_CHECK=1`: after a scored chunk, its last row's logits as the scorer made them are compared bit
/// for bit with the ones `Core::head` makes for that row (what a prompt's last chunk brings back), and the row's
/// log-probability from the card with the same formula on the host over the head's logits. One more head launch
/// and two reads of the vocabulary a chunk.
fn score_check() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_SCORE_CHECK").is_ok_and(|v| v.trim() == "1"))
}

/// A decode step's n-gram projections (PLE key and value) as one small-path matvec straight from their q8_2f
/// bodies, f32 as the step's other projections, instead of two expansions and two GEMMs on f16 inputs;
/// `CMF_QWEN_PLE_MVB=0` keeps the GEMMs.
fn ple_mvb() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !std::env::var("CMF_QWEN_PLE_MVB").is_ok_and(|v| v.trim() == "0"))
}

/// `CMF_QWEN_CUDA_GRAPH=1`: a decode step's or a verify window's runs of launches that do not depend on the
/// position (everything between two attention mixers and the n-gram uploads) recorded once per pointer
/// signature as CUDA graphs and replayed. On by default for Qwen4-35B-A3B, where it was measured on an L4
/// (`measured_switch`), off for the rest of the family until measured there.
fn graph_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| crate::qwen4_exp::measured_switch("CMF_QWEN_CUDA_GRAPH"))
}

fn dflash_graph_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_DFLASH_GRAPH"))
}

fn settle_graph_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_SETTLE_GRAPH"))
}

fn settle_batch_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_SETTLE_BATCH"))
}

fn fast_argmax_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_FAST_ARGMAX"))
}

fn qsa_graph_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| prec().0 == Gemm::Half && env_default_on("CMF_QWEN_QSA_GRAPH"))
}

/// The most index blocks a captured window looks through (131,072 positions).
const QSA_BLOCKS: usize = 32768;

/// Rows of a unit on the FP4 tensor cores (`q4_xf_gu*`).
const XF_UR: usize = 128;
/// Weight rows a block of those kernels reads: outputs of down, or of gate and of up half as many each.
const XF_WR: usize = 256;

/// Warps of a block of the prompt's experts in `qwen4_xg2.cu` (`XG2_NW`) and the shared memory it takes: three stages of 64
/// input rows (80 bytes) and 256 weight rows (16 bytes, their scale), then the rows' ladders and code bytes. The other codecs
/// take less.
const XG2_NW: usize = 8;
const XG2_SHARED: usize = 3 * (64 * 80 + 256 * 16 + 256 * 4) + 256 * (33 * 4 + 40);
/// The same where a copy takes four groups of a row's weights (`XG2_WG`, an RTX 4090): two buffers of those for three of one.
const XG2_SHARED_WIDE: usize = XG2_SHARED + (2 * 4 - 3) * 256 * 16;

/// Experts a layer has at most where the card groups a chunk's rows (`q4_xg_plan`).
const XG_NE: usize = 1024;

/// A prompt chunk's rows grouped by expert on the card when it holds every expert: the host read the picks back and laid the
/// units out while the card waited, every layer. `CMF_QWEN_GROUP_DEV=0`: the host's lists.
fn group_dev_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_GROUP_DEV"))
}

/// Bins of a row's score histogram (`IX_BINS` of qwen4_qsa.cu).
const IX_BINS: usize = 4096;

/// Rows of a prompt's chunk whose index blocks are chosen at a time (`q4_idx_score2_c`).
const IX_ROWS: usize = 512;

/// A window's index blocks chosen through a histogram of their scores (`q4_idx_score2`, `q4_idx_sel`): the same blocks as
/// `q4_idx_score_g` and `q4_idx_bits*`, whose time grows with the context; `CMF_QWEN_IDX2=0` keeps those.
fn idx2_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_IDX2"))
}

/// The shared memory of a `q4_qsa_win*` block: 32 positions of keys and of values (heads of 256), and the weights of four
/// rows' eight query heads.
const QSA_WIN_SMEM: usize = 2 * 32 * 256 * 4 + 4 * 8 * 32 * 4;

/// `CMF_QWEN_QSA_WIN=0`: a decode window's attention a row at a time (`q4_qsa_dec_part_g`) instead of its rows together
/// (`q4_qsa_win*`): at 2,040 positions 41.6 -> 9.7 us a layer for 2 rows, 49.5 -> 20.5 for 8 (RTX PRO 6000 Blackwell).
fn qsa_win_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_QSA_WIN"))
}

/// `CMF_QWEN_QSA_LONG=0`: past the index budget (2,051 positions) a window's attention leaves the graph again.
fn qsa_long_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_QSA_LONG"))
}

/// `CMF_QWEN_MULTI_DFLASH=0`: keep DFlash 2 limited to single-GPU stacks (multi-GPU stacks fall back to MTP).
pub(crate) fn multi_dflash_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_MULTI_DFLASH"))
}

/// `CMF_QWEN_TUBE_LEAN=0`: keep `tubes_only` (`q8_2f`) on the host-picked expert path. When on (default), layers
/// whose experts are all 8-bit tubes keep their route and unit building on the card via `tube_tbl` and run
/// `q4_tube_gu`/`q4_tube_d` without a host round-trip, allowing full-step CUDA graphs.
fn tube_lean_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_TUBE_LEAN"))
}

/// `CMF_QWEN_TUBE_DP4A=0`: keep FP32 `q4_tube_gu`/`q4_tube_d` instead of low-SMEM `__dp4a` int8 tube kernels.
fn tube_dp4a_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| prec().0 == Gemm::Half && env_default_on("CMF_QWEN_TUBE_DP4A"))
}

/// `CMF_QWEN_PROMPT_DP4A_MAX=<n>`: in prompt chunks, experts routed to at most `n` tokens run straight through
/// the `__dp4a` int8 kernels without expanding 3 MB weights to 6 MB FP16 for cuBLAS (0 = off). The kernels round
/// an expert's input to int8 as a decode step does, so a prompt's low bits differ from the f16 GEMM's: on by
/// default only on Volta (24), where it was measured; the other cards keep the GEMM.
fn prompt_dp4a_max(volta: bool) -> usize {
    static V: OnceLock<Option<usize>> = OnceLock::new();
    V.get_or_init(|| std::env::var("CMF_QWEN_PROMPT_DP4A_MAX").ok().and_then(|v| v.trim().parse::<usize>().ok()))
        .unwrap_or(if volta { 24 } else { 0 })
}

fn qsa_ks() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CMF_QWEN_QSA_KS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(16, |k| k.clamp(1, 32))
    })
}

/// Tokens from which reading by layers pays on a card with a host tier: fewer ask for few experts, and those a chunk reads in
/// place sooner than the arena makes room for them (RTX PRO 4000, `q8_2f`, first word: 170 tokens 0.59 s by layers and 0.32
/// by chunks, 640 tokens 1.10 and 0.70, 1 390 tokens 1.27 and 1.58).
pub(crate) const LAYER_MAJOR_LEAST: usize = 1000;

/// A layer's experts that a prompt will ask for come up before its routes are known (`Arena::likely`; `CMF_QWEN_PROMPT_AHEAD=0`:
/// once they are).
fn prompt_ahead_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_PROMPT_AHEAD"))
}

fn prompt_overlap_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_PROMPT_OVERLAP"))
}

fn decode_overlap_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_DECODE_OVERLAP"))
}

pub(crate) fn layer_major_prompt_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_LAYER_MAJOR_PROMPT"))
}

/// The card's compute capability, major (7 for a V100, 8 for an A100 or an L4's 8.9).
fn arch_major(c: &Ctx) -> u32 {
    c.arch.and_then(|a| a.strip_prefix("compute_")).and_then(|v| v.parse::<u32>().ok()).map_or(0, |v| v / 10)
}

/// In a decode step or a verify window, the experts the arena does not hold are computed by the host's cores
/// (the q4tp int8 kernels of the CPU path, NVFP4 by [`host_kind`]) while the card runs the ones it holds; only
/// their inputs and outputs cross the bus, a few KB instead of 1.7-2.6 MB an expert, and the arena takes only the admissions of
/// `CMF_QWEN_ADMIT`. On by default where the host has the fast kernel (AVX-512 VNNI) and eight threads or
/// more; `CMF_QWEN_CPU_EXPERTS=1` forces it, `=0` keeps every miss an admission.
fn cpu_experts() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| match std::env::var("CMF_QWEN_CPU_EXPERTS").ok().as_deref().map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => QTensor::moe_expert_rows_fast_available() && std::thread::available_parallelism().map_or(1, |n| n.get()) >= 8,
    })
}

/// Threads of the host that take a part of the misses beside the bus on a processor with AVX2 alone.
const BESIDE: usize = 4;

/// A host without the fast kernel still takes a part of the misses beside the bus ([`Shared`]), with [`BESIDE`] threads:
/// on a V100's PCIe 3 x8 within 12 GB, 128 tok/s against the 112 of the bus alone, 98-104 against 70 after 7,300 tokens.
/// It asks for eight threads and for every expert in page-locked memory, which leaves the split free.
/// Its rows have 16-bit inputs (0.001 % off), and the times measured decide which experts it takes: the exact modes of
/// `CMF_CUDA_PREC` leave it out. `CMF_QWEN_CPU_EXPERTS=0` or `CMF_QWEN_SHARE=0`: the bus alone.
fn cpu_beside() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CMF_QWEN_CPU_EXPERTS").map_or(true, |v| v.trim().is_empty())
            && !cpu_experts()
            && crate::qtensor::host_q4_ready()
            && prec().0 == Gemm::Half
            && std::thread::available_parallelism().map_or(1, |n| n.get()) >= 8
    })
}

/// Whether the host's kernels take experts of this kind: q4tp (the int8 kernels of the CPU path), and NVFP4 with
/// `CMF_QWEN_CPU_NV=1` (the kernel of Edge0's latent experts, the same SwiGLU). NVFP4 misses stay admissions by
/// default: within 16 GB of an RTX PRO 6000 (PCIe 5, 48 EPYC threads) the host's took 154 / 207 / 183 tok/s
/// (conversation / JSON / prose) against 223 / 359 / 214 for the copies.
fn host_kind(gbits: usize) -> bool {
    static NV: OnceLock<bool> = OnceLock::new();
    gbits == 4 || (gbits == GB_NV && *NV.get_or_init(|| std::env::var("CMF_QWEN_CPU_NV").is_ok_and(|v| v.trim() == "1")))
}

/// The host's expert workers: `CMF_QWEN_CPU_EXPERT_THREADS`, by default every core the process may use but one
/// (the thread that drives the card), but three from sixteen cores up: a container's CPU quota rounds up to
/// whole cores, and thirty workers on a quota of 31.1 were throttled at every window. They spin `CMF_QWEN_CPU_EXPERT_SPIN` rounds (default 400 000, a few
/// milliseconds) before parking: a layer's misses come every few hundred microseconds, and waking thirty
/// parked threads twice a layer cost more than the experts' arithmetic (83 experts of a window in 37.6 ms).
fn cpu_pool() -> &'static crate::pool::Pool {
    static P: OnceLock<crate::pool::Pool> = OnceLock::new();
    P.get_or_init(|| {
        let n = std::thread::available_parallelism().map_or(1, |n| n.get());
        expert_pool(n.saturating_sub(if n >= 16 { 3 } else { 1 }).max(1))
    })
}

/// The workers beside the bus ([`cpu_beside`]): [`BESIDE`] of them unless `CMF_QWEN_CPU_EXPERT_THREADS` says otherwise.
fn beside_pool() -> &'static crate::pool::Pool {
    static P: OnceLock<crate::pool::Pool> = OnceLock::new();
    P.get_or_init(|| expert_pool(BESIDE))
}

fn expert_pool(n: usize) -> crate::pool::Pool {
    let set = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<usize>().ok());
    let (n, spin) = (set("CMF_QWEN_CPU_EXPERT_THREADS").unwrap_or(n), set("CMF_QWEN_CPU_EXPERT_SPIN").unwrap_or(400_000));
    eprintln!("qwen4 cuda: {n} host threads compute the experts outside the arena (spin {spin})");
    crate::pool::Pool::with_spin(n, spin)
}

/// `CMF_QWEN_CPU_FAST=0`: the host's experts go through the two row kernels, not the fast kernel (the
/// reference of a measurement).
fn cpu_fast() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !std::env::var("CMF_QWEN_CPU_FAST").is_ok_and(|v| v.trim() == "0"))
}

/// `CMF_QWEN_ADMIT=<n>[:<heat>[:<decay>]]`: with the host computing the arena's misses, up to `n` of a layer's
/// misses a window move into the arena for the windows to come (default 1; 0: the arena stays as the request
/// filled it), the ones picked most lately first: an expert's heat is one a window that picked it, times
/// `decay` (default 0.95) a pass since; `heat` (default 0) is the least that is admitted. Set, the bus takes no part of
/// the misses themselves ([`Shared`]).
fn admit_policy() -> (usize, f32, f32) {
    static V: OnceLock<(usize, f32, f32)> = OnceLock::new();
    *V.get_or_init(|| {
        let v = std::env::var("CMF_QWEN_ADMIT").unwrap_or_default();
        let mut it = v.split(':').map(str::trim);
        // one: the copies ride the stream the window waits on, and the aquarium within 12 / 16 / 24 GB ran at
        // 145 / 175 / 207 tok/s with one, 139 / 171 / 186 with two, 128 / 142 / 177 with four
        let n = it.next().and_then(|x| x.parse::<usize>().ok()).unwrap_or(1);
        let heat = it.next().and_then(|x| x.parse::<f32>().ok()).unwrap_or(0.0);
        let decay = it.next().and_then(|x| x.parse::<f32>().ok()).unwrap_or(0.95).clamp(0.0, 1.0);
        (n, heat, decay)
    })
}

/// Wait for the stream's queued work. `CMF_QWEN_WAIT=poll` asks the driver in a loop instead of entering its
/// wait: the host path waits once a layer, for work of a few hundred microseconds.
fn wait_stream(c: &Ctx) -> Res<()> {
    static POLL: OnceLock<bool> = OnceLock::new();
    let poll = *POLL.get_or_init(|| match std::env::var("CMF_QWEN_WAIT").ok().as_deref().map(str::trim) {
        Some("poll") => true,
        Some("sync") | Some("0") => false,
        _ => lean_card(),
    });
    if !poll {
        return c.sync();
    }
    loop {
        match unsafe { cs::cuStreamQuery(c.stream) }.result() {
            Ok(()) => return Ok(()),
            Err(e) if e.0 == cs::CUresult::CUDA_ERROR_NOT_READY => std::hint::spin_loop(),
            Err(e) => return Err(derr(e)),
        }
    }
}

/// The unweighted down outputs of the experts `miss` for the places `places_of(e)` (token = place / `kk`),
/// on the host, into `out`: `[place in that order][hid]`. Whole experts in one dispatch at the speed of the
/// memory bus where the cores have AVX-512 VNNI, the two row kernels otherwise. False: a matrix the CPU kernels
/// do not cover.
#[allow(clippy::too_many_arguments)]
fn cpu_expert_rows<'a>(moe: &MoeFfn, miss: &[usize], places_of: impl Fn(usize) -> &'a [usize], kk: usize, xs: &[f32], hid: usize, out: &mut [f32], pool: &crate::pool::Pool) -> bool {
    let groups: Vec<Vec<usize>> = miss.iter().map(|&e| places_of(e).iter().map(|&p| p / kk).collect()).collect();
    let n_pairs: usize = groups.iter().map(|g| g.len()).sum();
    let Some(&first) = miss.first() else { return false };
    if out.len() != n_pairs * hid {
        return false;
    }
    let pool = Some(pool);
    let experts: Vec<(&QTensor, &QTensor, &QTensor)> = miss
        .iter()
        .map(|&e| {
            let x = &moe.experts[e];
            (&x.gate_proj, &x.up_proj, &x.down_proj)
        })
        .collect();
    if moe.experts[first].gate_proj.is_nvfp4() {
        // the kernel of Edge0's latent experts: the same SwiGLU, AVX-512 VNNI rows where the cores have them
        return QTensor::nvfp4_latent_rows(&experts, &groups, xs, out, pool);
    }
    if cpu_fast() && (QTensor::moe_expert_rows_fast(&experts, &groups, xs, out, pool) || crate::qtensor::q4tp_host_experts(&experts, &groups, xs, out, pool)) {
        return true;
    }
    let pairs: Vec<(&QTensor, &QTensor)> = miss.iter().map(|&e| (&moe.experts[e].gate_proj, &moe.experts[e].up_proj)).collect();
    let inter = moe.experts[first].gate_proj.rows();
    let mut gs: Vec<Vec<f32>> = (0..n_pairs).map(|_| vec![0f32; inter]).collect();
    if !QTensor::moe_gate_up_rows(&pairs, &groups, xs, &mut gs, pool) {
        return false;
    }
    let downs: Vec<&QTensor> = miss.iter().map(|&e| &moe.experts[e].down_proj).collect();
    let lens: Vec<usize> = groups.iter().map(|g| g.len()).collect();
    let mut ds: Vec<Vec<f32>> = (0..n_pairs).map(|_| vec![0f32; hid]).collect();
    if !QTensor::moe_down_rows(&downs, &lens, &gs, &mut ds, pool) {
        return false;
    }
    for (o, d) in out.chunks_exact_mut(hid).zip(&ds) {
        o.copy_from_slice(d);
    }
    true
}

/// The block drafter's drafts drawn from its own shares instead of the best of each row: `sharp` is one over the
/// temperature of the draw, `at` a number of [0, 1) for each row. A draft that was drawn from shares `q` stands with
/// the chance min(1, p / q) where the model's own are `p`, and what is drawn in its place comes from what `p` has over
/// `q` (`sampler::sample_beside`): the answer is distributed as the model's, and more drafts stand than when the best
/// one has to be the model's own draw.
#[derive(Clone, Copy)]
pub(crate) struct DraftDraw {
    pub sharp: f32,
    pub at: [f32; SMALL_ROWS],
}

/// How many of the first token ids the draft chooses among. `CMF_QWEN_DRAFT_VOCAB=<n>` fixes it (0 = all). By
/// default it adapts: the first 98 304 ids (the draft's vocabulary matvec reads two fifths of the head) while at
/// most 10 % of the recent tokens lie beyond them (English prose and code: 3-5 %), None otherwise (text whose
/// tokens sit high in the vocabulary, Cyrillic or CJK, would never be drafted right: `Core::draft_ids`).
fn draft_vocab(recent: &[u32], vocab: usize) -> Option<usize> {
    // (Qwen4-35B-A3B's answers of 1000 tokens on databases: 5.5 % of the tokens lie between 65 536 and 98 304, a name of
    // the text's subject most of them, and 0.4 % above; a round wrote 6 % more tokens with them than without)
    use head::PREFIX;
    static V: OnceLock<Option<usize>> = OnceLock::new();
    if let Some(n) = *V.get_or_init(|| std::env::var("CMF_QWEN_DRAFT_VOCAB").ok().and_then(|v| v.trim().parse().ok())) {
        return Some(n);
    }
    // the chat template's special tokens sit at the top of the vocabulary and are not text: they do not count
    let top = vocab.saturating_sub(1024);
    let out = recent.iter().filter(|&&t| (PREFIX..top).contains(&(t as usize))).count();
    (recent.len() >= 16 && out * 10 <= recent.len()).then_some(PREFIX)
}

/// Tokens of a run of the block scan, and the floats of its control matrices (`GDN_B`, `GDN_CTL` of `qwen4_gdn.cu`).
const GDN_B: usize = 16;
const GDN_CTL: usize = 2 * GDN_B * GDN_B + 2 * GDN_B;
/// The bytes of those in the form of the tensor-core scan (`GDN_CTLH`).
const GDN_CTLH: usize = 2 * GDN_B * GDN_B * 2 + 2 * GDN_B * 4;
/// The longest window that stays with the token scan.
const SCAN_B_MIN: usize = 64;

/// The gated delta rule over `n` tokens from state `st` into `st2`: a state column per thread when the key
/// width is 128 (`q4_gdn_scan_c`; `CMF_QWEN_SCAN_C=0` keeps the lane-per-four-rows kernel). A prompt's chunk goes 16
/// tokens a step (`qwen4_gdn.cu`; `CMF_QWEN_SCAN_B=0`: a token a step), its control matrices in the scratch `ctl`
/// (address, bytes).
#[allow(clippy::too_many_arguments)]
fn scan(c: &Ctx, on: cs::CUstream, q: &QFuncs, d: &Dims, mix: u64, gb: u64, st: u64, st2: u64, out: u64, n: usize, ctl: (u64, usize)) -> Res<()> {
    static RUNS: OnceLock<bool> = OnceLock::new();
    let by_run = *RUNS.get_or_init(|| !std::env::var("CMF_QWEN_SCAN_B").is_ok_and(|v| v.trim() == "0"));
    let runs = n.div_ceil(GDN_B);
    if by_run && n > SCAN_B_MIN && d.dk == 128 && d.dv.is_multiple_of(32) && d.nk > 0 && d.nv.is_multiple_of(d.nk) && runs * d.nv * GDN_CTL * 4 <= ctl.1 {
        // the state as tensor-core accumulators (`q4_gdn_tc`), fast precision, compute capability 8.0 and later;
        // `CMF_QWEN_SCAN_TC=0`: the f32 kernel. Two to eight warps a block (`=2|4|8`)
        static TC: OnceLock<usize> = OnceLock::new();
        let warps = *TC.get_or_init(|| {
            std::env::var("CMF_QWEN_SCAN_TC")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(4)
        });
        let kq = (runs * d.nv * GDN_CTLH).next_multiple_of(256);
        if matches!(warps, 2 | 4 | 8)
            && prec().0 == Gemm::Half
            && (arch_num(c) >= 80 || c.is_volta())
            && d.dv.is_multiple_of(16 * warps)
            && kq + runs * GDN_B * d.nk * 512 <= ctl.1
        {
            let kqh = ctl.0 + kq as u64;
            go_on!(c, on, q.gdn_ctl, (runs as u32, d.nk as u32), 256; mix, gb, ctl.0, n as i32, d.c_dim as i32, d.nv as i32, d.nk as i32, kqh);
            go_on!(c, on, q.gdn_tc, (d.nv as u32, (d.dv / (16 * warps)) as u32), 32 * warps;
                mix, kqh, ctl.0, st, st2, out, n as i32, d.c_dim as i32, d.nv as i32, d.nk as i32, d.dv as i32);
            return Ok(());
        }
        go_on!(c, on, q.gdn_ctl, (runs as u32, d.nk as u32), 256; mix, gb, ctl.0, n as i32, d.c_dim as i32, d.nv as i32, d.nk as i32, 0u64);
        go_on!(c, on, q.gdn_blk, (d.nv as u32, (d.dv / 32) as u32), 512;
            mix, ctl.0, st, st2, out, n as i32, d.c_dim as i32, d.nv as i32, d.nk as i32, d.dv as i32);
        return Ok(());
    }
    static COL: OnceLock<bool> = OnceLock::new();
    let col = *COL.get_or_init(|| !std::env::var("CMF_QWEN_SCAN_C").is_ok_and(|v| v.trim() == "0"));
    // a state column split over GDN_PARTS lanes (`q4_gdn_scan_p`; Edge0-145B 16K prompt 4045 -> 4426 tok/s on a
    // PRO 6000 against the column a thread); `CMF_QWEN_SCAN_P=0` keeps `q4_gdn_scan_c`
    static PARTS: OnceLock<bool> = OnceLock::new();
    let parts = *PARTS.get_or_init(|| !std::env::var("CMF_QWEN_SCAN_P").is_ok_and(|v| v.trim() == "0"));
    let bt = d.dv.min(128);
    let gp = def_value("GDN_PARTS").unwrap_or(8);
    if parts && d.dk == 128 && d.nk > 0 && d.nv.is_multiple_of(d.nk) && (d.dv * gp).is_multiple_of(128) && gp > 0 && 128usize.is_multiple_of(gp) {
        go_on!(c, on, q.gdn_scan_p, (d.nv as u32, (d.dv * gp / 128) as u32), 128;
            mix, gb, st, st2, out, n as i32, d.c_dim as i32, d.nv as i32, d.nk as i32, d.dk as i32, d.dv as i32);
    } else if col && d.dk == 128 && d.dv.is_multiple_of(bt) && d.nk > 0 && d.nv.is_multiple_of(d.nk) {
        go_on!(c, on, q.gdn_scan_c, (d.nv as u32, (d.dv / bt) as u32), bt;
            mix, gb, st, st2, out, n as i32, d.c_dim as i32, d.nv as i32, d.nk as i32, d.dk as i32, d.dv as i32);
    } else {
        go_on!(c, on, q.gdn_scan, ((d.nv * d.dv).div_ceil(8) as u32, 1), 256;
            mix, gb, st, st2, out, n as i32, d.c_dim as i32, d.nv as i32, d.nk as i32, d.dk as i32, d.dv as i32);
    }
    Ok(())
}

/// What a GDN layer's step leaves on the host: the new state becomes current, or with `hold` waits for `settle`.
/// A step whose launches a graph replays (`GraphRun`) moves it on the same way.
fn gdn_moved(g: &mut GdnW, d: &Dims, hold: bool) {
    if hold {
        g.dirty = true;
    } else {
        std::mem::swap(&mut g.s, &mut g.s2);
        if d.kk > 1 {
            std::mem::swap(&mut g.ring, &mut g.ring2);
        }
    }
}

/// What a PLE layer's step leaves on the host: the new history becomes current, or with `hold` waits for `settle`.
/// A step whose launches a graph replays (`GraphRun`) moves it on the same way.
fn ple_moved(p: &mut PleW, d: &Dims, hold: bool) {
    if (d.ple_k - 1) * d.ple_dil > 0 {
        if hold {
            p.dirty = true;
        } else {
            std::mem::swap(&mut p.hist, &mut p.hist2);
        }
    }
}

/// Blocks of 256 threads that cover `n` items.
fn blocks(n: usize) -> u32 {
    n.div_ceil(256).max(1) as u32
}

/// `count` GEMMs of one shape with f16 operands and f16 results (f32 inside):
/// cuBLAS takes a strided batch only with one type on all three operands.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_batched_half(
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
    let op = |t| if t { bl::cublasOperation_t::CUBLAS_OP_T } else { bl::cublasOperation_t::CUBLAS_OP_N };
    let beta = 0.0f32;
    let ty = bl::cudaDataType::CUDA_R_16F;
    let s = unsafe {
        bl::cublasGemmStridedBatchedEx(
            c.blas,
            op(ta),
            op(false),
            m as i32,
            n as i32,
            k as i32,
            std::ptr::from_ref(&alpha).cast(),
            a as *const c_void,
            ty,
            lda as i32,
            stride_a as i64,
            b as *const c_void,
            ty,
            ldb as i32,
            stride_b as i64,
            std::ptr::from_ref(&beta).cast(),
            cptr as *mut c_void,
            ty,
            ldc as i32,
            stride_c as i64,
            count as i32,
            bl::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            bl::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        )
    };
    if s as u32 != 0 {
        return Err(format!("cuBLAS batched f16 gemm {count} x {m}x{n}x{k}: {s:?}"));
    }
    Ok(())
}

/// An f16 value as f32 (host side, for the range report).
fn h2f(h: u16) -> f32 {
    let (e, m) = (((h >> 10) & 31) as i32, (h & 1023) as f32);
    let v = match e {
        0 => m * 2f32.powi(-24),
        31 => f32::INFINITY,
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    };
    if h >> 15 == 1 { -v } else { v }
}

/// Smallest normal f16.
const F16_MIN: f32 = 6.103_515_6e-5;

/// Fill `out` with the rows of `t` (any storage), on a few threads.
fn fill_rows(t: &QTensor, out: &mut [f32]) {
    let cols = t.cols();
    if let Some(d) = t.as_f32()
        && d.len() >= out.len()
    {
        out.copy_from_slice(&d[..out.len()]);
        return;
    }
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    let per = t.rows().div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (ci, chunk) in out.chunks_mut(per * cols).enumerate() {
            s.spawn(move || {
                for (i, row) in chunk.chunks_mut(cols).enumerate() {
                    t.row_f32(ci * per + i, row);
                }
            });
        }
    });
}

/// The tensors' rows one under another, as f32.
fn host_rows(ts: &[&QTensor]) -> Vec<f32> {
    let cols = ts[0].cols();
    let rows: usize = ts.iter().map(|t| t.rows()).sum();
    let mut out = vec![0.0f32; rows * cols];
    let mut r0 = 0;
    for t in ts {
        fill_rows(t, &mut out[r0 * cols..(r0 + t.rows()) * cols]);
        r0 += t.rows();
    }
    out
}

/// The q8_2f bytes of a hyper-connection matrix (`CMF_QWEN_HC_Q8=1`): the file's own when it holds the matrix so,
/// else encoded from its values `vals` with the converter's encoder (the bytes a q8_2f file would carry).
fn hc_q8_bytes(t: &QTensor, vals: &[f32]) -> Vec<u8> {
    match (t.mapped_q8_2f(), t.mapped_bytes()) {
        (Some(_), Some(b)) => b.to_vec(),
        _ => cortiq_core::quant::encode_q8_2f(vals, t.rows(), t.cols()),
    }
}

/// Bytes of a q4tp matrix in the file.
fn q4_bytes(rows: usize, cols: usize) -> usize {
    rows * (cols / 32) * 16 + rows * 4 + rows * (cols / 32 * 5).div_ceil(8)
}

/// `Dims::gbits` of NVFP4 experts (`cortiq convert --quant nvfp4`).
const GB_NV: usize = 5;

/// `Dims::gbits` of raw `q8_2f` routed experts held in the arena (when the whole 8-bit file does not fit VRAM).
const GB_Q8: usize = 8;

/// Bytes a raw `q8_2f` matrix takes in an arena slot: `[rows*cols i8][rows f16][cols f16]`, padded to 16.
fn q8_bytes(rows: usize, cols: usize) -> usize {
    (rows * cols + 2 * rows + 2 * cols).next_multiple_of(16)
}

/// Compact 4-bit Count-Min Sketch (TinyLFU) for `(layer, expert)` frequency estimation in `Arena`.
struct TinyLfu {
    tbl: Vec<u8>,
    mask: usize,
    samples: u32,
    window: u32,
}

impl TinyLfu {
    fn new(slots: usize) -> Self {
        let cap = (slots.max(256) * 8).next_power_of_two().clamp(4096, 262_144);
        Self { tbl: vec![0u8; cap / 2], mask: cap - 1, samples: 0, window: (slots.max(256) * 8).clamp(8192, 65536) as u32 }
    }

    #[inline]
    fn idx(&self, key: u32, seed: u32) -> (usize, u32) {
        let mut h = key.wrapping_mul(0x9E37_79B9) ^ seed;
        h ^= h >> 16;
        h = h.wrapping_mul(0x85EB_CA6B);
        h ^= h >> 13;
        let p = (h as usize) & self.mask;
        (p >> 1, (p & 1) as u32 * 4)
    }

    #[inline]
    fn add(&mut self, key: u32) {
        const SEEDS: [u32; 4] = [0x1111_2223, 0x3333_4445, 0x5555_6667, 0x7777_8889];
        for s in SEEDS {
            let (bi, sh) = self.idx(key, s);
            let b = self.tbl[bi];
            let v = (b >> sh) & 0xF;
            if v < 15 {
                self.tbl[bi] = (b & !(0xF << sh)) | ((v + 1) << sh);
            }
        }
        self.samples += 1;
        if self.samples >= self.window {
            self.samples = 0;
            for b in &mut self.tbl {
                *b = ((*b >> 1) & 0x77);
            }
        }
    }

    #[inline]
    fn est(&self, key: u32) -> u8 {
        const SEEDS: [u32; 4] = [0x1111_2223, 0x3333_4445, 0x5555_6667, 0x7777_8889];
        let mut m = 15u8;
        for s in SEEDS {
            let (bi, sh) = self.idx(key, s);
            m = m.min((self.tbl[bi] >> sh) & 0xF);
        }
        m
    }
}

fn pf_probe_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_PF_PROBE").as_deref().map(str::trim) == Ok("1"))
}

struct PfProbeState {
    /// Pending predictions: `(target_layer, top32_ids, lookahead_delta)`
    preds1: Vec<(usize, Vec<usize>)>,
    preds2: Vec<(usize, Vec<usize>)>,
    samples: [u64; 2],
    hits8: [u64; 2],
    hits16: [u64; 2],
    hits32: [u64; 2],
    total_picks: [u64; 2],
}

static PF_PROBE: OnceLock<Mutex<PfProbeState>> = OnceLock::new();

fn pf_probe_step(c: &Ctx, s: &Scratch, d: &Dims, layers: &[Layer], li: usize, n: usize, topk: usize) {
    if n == 0 || n > 4 || topk == 0 {
        return;
    }
    let st = PF_PROBE.get_or_init(|| {
        Mutex::new(PfProbeState {
            preds1: Vec::new(),
            preds2: Vec::new(),
            samples: [0; 2],
            hits8: [0; 2],
            hits16: [0; 2],
            hits32: [0; 2],
            total_picks: [0; 2],
        })
    });
    let mut picks = vec![0i32; n * topk];
    let mut folded = vec![0f32; d.h];
    unsafe {
        let _ = cu::memcpy_dtoh_async(&mut picks, s.picks.ptr, c.stream);
        let off = ((n - 1) * d.h * 4) as u64;
        let _ = cu::memcpy_dtoh_async(&mut folded, s.folded.ptr + off, c.stream);
    }
    if c.sync().is_err() {
        return;
    }
    let actual: Vec<usize> = picks[(n - 1) * topk..n * topk].iter().filter(|&&e| e >= 0).map(|&e| e as usize).collect();
    if actual.is_empty() {
        return;
    }
    let mut g = st.lock().unwrap();
    for (idx, buf) in [(0usize, g.preds1.clone()), (1usize, g.preds2.clone())] {
        let mut keep = Vec::new();
        for (tl, pred) in buf {
            if tl == li {
                let mut h8 = 0u64;
                let mut h16 = 0u64;
                let mut h32 = 0u64;
                for &e in &actual {
                    if let Some(pos) = pred.iter().position(|&p| p == e) {
                        if pos < 8 { h8 += 1; }
                        if pos < 16 { h16 += 1; }
                        if pos < 32 { h32 += 1; }
                    }
                }
                g.samples[idx] += 1;
                g.hits8[idx] += h8;
                g.hits16[idx] += h16;
                g.hits32[idx] += h32;
                g.total_picks[idx] += actual.len() as u64;
                if g.samples[idx].is_multiple_of(400) {
                    let tp = g.total_picks[idx].max(1) as f64;
                    eprintln!(
                        "qwen4 pf-probe L+{}: n={} recall top8={:.1}% top16={:.1}% top32={:.1}%",
                        idx + 1,
                        g.samples[idx],
                        100.0 * g.hits8[idx] as f64 / tp,
                        100.0 * g.hits16[idx] as f64 / tp,
                        100.0 * g.hits32[idx] as f64 / tp,
                    );
                }
            } else if tl > li {
                keep.push((tl, pred));
            }
        }
        if idx == 0 { g.preds1 = keep; } else { g.preds2 = keep; }
    }
    for (idx, delta) in [(0usize, 1usize), (1usize, 2usize)] {
        if let Some(nl) = layers.get(li + delta) {
            let ne = nl.moe.router.rows();
            let mut logits = vec![0f32; ne];
            nl.moe.router.matvec(&folded, &mut logits, None);
            let mut ord: Vec<usize> = (0..ne).collect();
            let take = 32.min(ne);
            if take < ne {
                ord.select_nth_unstable_by(take - 1, |&a, &b| logits[b].total_cmp(&logits[a]));
            }
            ord.truncate(take);
            ord.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
            if idx == 0 { g.preds1.push((li + delta, ord)); } else { g.preds2.push((li + delta, ord)); }
        }
    }
}

fn tinylfu_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_TINYLFU").as_deref().map(str::trim) == Ok("1"))
}

/// Bytes an NVFP4 matrix takes in a slot: its payload, padded to 16 (`lat_pbytes` of the kernels).
fn nv_bytes(rows: usize, cols: usize) -> usize {
    cortiq_core::nvfp4::nbytes(rows, cols).map_or(0, |b| b.next_multiple_of(16))
}

/// Bytes of a q2tp matrix: 8 bytes of weights a group of 32, the rest as q4tp.
fn q2_bytes(rows: usize, cols: usize) -> usize {
    rows * (cols / 32) * 8 + rows * 4 + rows * (cols / 32 * 5).div_ceil(8)
}

/// A projection on the card: its q8_2f or q4tp file form (expanded into the
/// scratch plane right before its GEMM) or a resident plane in the GEMM
/// operand type.
enum DW {
    Q8(DevMat),
    /// q4tp, kind 13 (`q4t_mat`).
    Q4(DevMat),
    Plane(Buf),
}

impl DW {
    /// The file form the small path's matvecs take (q8_2f or q4tp), when the projection is held in it.
    fn mv(&self) -> Option<&DevMat> {
        match self {
            DW::Q8(m) if m.kind == 7 => Some(m),
            DW::Q4(m) => Some(m),
            _ => None,
        }
    }

    /// The q8_2f file form alone (paths whose kernels read only kind 7: the PLE small matvec, the graphed step).
    fn q8(&self) -> Option<&DevMat> {
        match self {
            DW::Q8(m) if m.kind == 7 => Some(m),
            _ => None,
        }
    }
}

/// One hyper-connection mix.
struct Hc {
    norm: Buf,
    w: HcW,
    r: usize,
    lr: usize,
}

/// The weights of a hyper-connection mix.
enum HcW {
    /// wt planes: `di [r][w]` the down projection, then the inject rows; `up [w][lr]`.
    Plane { di: Buf, up: Buf },
    /// `CMF_QWEN_HC_Q8=1`: down `[lr][w]` and up `[w][lr]` as q8_2f, the inject rows `[r - lr][w]` a wt plane
    /// (None for a mix without them).
    Q8 { down: DevMat, up: DevMat, inj: Option<Buf> },
}

struct GdnW {
    qkv: DW,
    z: DW,
    out: DW,
    /// `[2 nv][h]`: a rows, then b rows.
    ab: SmallPlane,
    conv: Buf,
    a_log: Buf,
    dt_bias: Buf,
    norm: Buf,
    /// `[kk - 1][c_dim]` raw qkv rows, newest last.
    ring: Buf,
    /// `[nv][dk][dv]`.
    s: Buf,
    /// The next ring and state: a pass writes them and the two are swapped
    /// (a window keeps them aside until it is settled).
    ring2: Buf,
    s2: Buf,
    /// A window's tape: the raw qkv rows `[tape][c_dim]`, their conv outputs,
    /// the gates `[tape][2 nv]`.
    t_s1: Buf,
    t_mix: Buf,
    t_gb: Buf,
    /// A window pass left its result in `s2` / `ring2`.
    dirty: bool,
}

struct QsaW {
    q: DW,
    k: DW,
    v: DW,
    o: DW,
    iqk: DW,
    q_norm: Buf,
    k_norm: Buf,
    iq_norm: Buf,
    ik_norm: Buf,
    /// `[cap][kvh hd]` normalized, rotated keys.
    keys: Buf,
    /// `[cap][kvh hd]`.
    vals: Buf,
    /// `[cap][idim]` raw index keys.
    ikraw: Buf,
    /// `[cap / cr][idim]` block keys.
    bkey: Buf,
    cap: usize,
}

struct PleW {
    key: DW,
    value: DW,
    norm_key: Buf,
    norm_query: Buf,
    norm_conv: Buf,
    conv: Buf,
    /// `[(kernel - 1) dil][w]` normalized values, newest last.
    hist: Buf,
    pin: usize,
    /// The next history, and the window's tape `[tape][w]` of normalized values.
    hist2: Buf,
    t_normed: Buf,
    dirty: bool,
}

/// Rows of a pass that meet one state of a GDN layer: `n` from row `row0` on, the ring and the state they start from and
/// where those after them go.
struct GdnAt {
    row0: usize,
    n: usize,
    ring: u64,
    s: u64,
    ring2: u64,
    s2: u64,
}

/// Rows of a pass that meet one cache of an attention layer: `n` from row `row0` on, at the position the card reads at `at`;
/// with `long` through the indexer (`Core::qsa_long`).
struct QsaAt {
    row0: usize,
    n: usize,
    at: u64,
    long: Option<usize>,
    keys: u64,
    vals: u64,
    ikraw: u64,
    bkey: u64,
}

/// Rows of a pass with one history of a PLE layer.
struct PleAt {
    row0: usize,
    n: usize,
    hist: u64,
    hist2: u64,
}

enum Mix {
    Gdn(GdnW),
    Qsa(Box<QsaW>),
}

struct MoeW {
    /// `[r][h]`: router rows, then the shared expert's gate row.
    router: SmallPlane,
    /// The shared expert in the arena's slot layout.
    shared: Option<Buf>,
    /// Column of the shared gate in the logits, -1 without one.
    gcol: i32,
    r: usize,
    topk: usize,
    /// Routed experts of the layer (the MTP head has 512, the backbone's cut layers fewer).
    ne: usize,
    /// Per routed expert the index of its 8-bit tube, -1 for none; the shared expert's. A hot expert's
    /// own q2tp triple is zero in the rows the tube holds, so it is not read at all.
    tubes: Vec<i32>,
    shared_tube: i32,
    has_tubes: bool,
    all_tubes: bool,
}

/// The sequence state of a core layer for one extra pass of a looped stack (`qwen4_loop`, the per-loop cache):
/// what `GdnW` / `QsaW` hold besides their weights. An extra pass trades it with the layer's own state for the
/// length of its visit (`LayerW::swap_state`), so the layer's kernels read and write that pass's buffers alone
/// and every pass sees what the same pass left at the earlier positions.
enum MixS {
    Gdn { ring: Buf, s: Buf, ring2: Buf, s2: Buf, t_s1: Buf, t_mix: Buf, t_gb: Buf, dirty: bool },
    Qsa { keys: Buf, vals: Buf, ikraw: Buf, bkey: Buf, cap: usize },
}

struct LayerW {
    attn: Hc,
    mlp: Hc,
    mix: Mix,
    ple: Option<PleW>,
    moe: MoeW,
    /// A latent layer's MoE (Edge0); `moe` is then a placeholder.
    lat: Option<LatW>,
    /// A core layer of a looped stack under the per-loop cache: its state for the extra passes, `[pass - 1]`.
    /// Empty everywhere else.
    alt: Vec<MixS>,
}

impl LayerW {
    /// Trade the layer's sequence state with extra set `set` (the state of pass `set + 1`). Called in pairs
    /// around a visit or around a walk over the sets: every buffer returns to its owner as the visit left it
    /// (the recurrent state's two versions may have traded places in between, as they do in the layer itself).
    fn swap_state(&mut self, set: usize) {
        use std::mem::swap;
        match (&mut self.mix, &mut self.alt[set]) {
            (Mix::Gdn(g), MixS::Gdn { ring, s, ring2, s2, t_s1, t_mix, t_gb, dirty }) => {
                swap(&mut g.ring, ring);
                swap(&mut g.s, s);
                swap(&mut g.ring2, ring2);
                swap(&mut g.s2, s2);
                swap(&mut g.t_s1, t_s1);
                swap(&mut g.t_mix, t_mix);
                swap(&mut g.t_gb, t_gb);
                swap(&mut g.dirty, dirty);
            }
            (Mix::Qsa(a), MixS::Qsa { keys, vals, ikraw, bkey, cap }) => {
                swap(&mut a.keys, keys);
                swap(&mut a.vals, vals);
                swap(&mut a.ikraw, ikraw);
                swap(&mut a.bkey, bkey);
                swap(&mut a.cap, cap);
            }
            // a set is made from its own layer's mixer (`Build::state_set`)
            _ => unreachable!("a state set of another mixer"),
        }
    }
}

/// A cross-pass mixer of a looped stack on the card: its norm weights `[w]` and its low-rank pair, mix_a
/// `[rank][w]` and mix_b `[w][rank]`, in f32 as the sidecar holds them.
struct LoopMixW {
    norm: Buf,
    a: SmallPlane,
    b: SmallPlane,
}

/// The gates of one extra pass after the tanh, `[w]` each: the entry's pair, and per mixer its gamma and its
/// delta-kappa. A module whose two gates are exactly zero is idle (the adapter's own test on the raw sums): the
/// card runs none of its arithmetic, as the host's `qwen4_loop::entry` and `mix` run none (an idle entry copies
/// the anchor, an idle mixer launches nothing).
struct LoopGates {
    gs: Buf,
    gm: Buf,
    entry_idle: bool,
    g: Vec<Buf>,
    dk: Vec<Buf>,
    mix_idle: Vec<bool>,
}

/// The loop adapter of a looped stack (`qwen4_loop`) on the card that holds the core: its planes in f32, the
/// gates of every extra pass, and the rows a step keeps between its layers (`Core::loop_act`).
struct LoopW {
    passes: usize,
    last_loop: bool,
    /// The state set each pass runs a core layer on: 0 the layer's own, `s` its `alt[s - 1]`.
    set_of: Vec<usize>,
    /// By the step of the walk (`Seg::sched`): a layer visit that leaves the layer's recurrent state as it found
    /// it (`LoopAdapter::sets_aside`: the last-loop cache, a core layer before the token's last pass).
    aside: Vec<bool>,
    /// The core's first layer, counted from the run's first.
    cs: usize,
    /// The entry's norm weights `[w]`, over the anchor and over the exit of the pass before.
    norm_a: Buf,
    norm_s: Buf,
    /// entry_a `[rank][2 w]` as its halves `[rank][w]`: the columns over the normalized exit, those over the
    /// normalized anchor. The module's low-rank row is the sum of the two products.
    ea_s: SmallPlane,
    ea_a: SmallPlane,
    /// entry_b `[w][rank]`.
    eb: SmallPlane,
    mixers: Vec<LoopMixW>,
    /// `[pass - 1]`.
    gates: Vec<LoopGates>,
    /// The step's rows `[rows][w]`: the hyper state entering the core (the anchor), and the exit of the pass
    /// before the running one.
    anchor: Buf,
    sprev: Buf,
    /// Low-rank rows `[rows][rank]`: the anchor's half of the entry's product (one for all the passes of a step),
    /// the exit's half, and the row a module's second plane reads.
    za: Buf,
    zs: Buf,
    z: Buf,
    /// Some pass's entry is not idle: the anchor's half is made when the anchor is taken.
    entry_live: bool,
}

impl LoopW {
    fn state_set(&self, pass: usize) -> usize {
        self.set_of[pass]
    }

    /// Whether an act of the walk launches anything: an idle mixer does not, nor does the exit of the last pass
    /// (no pass reads it as a message; the layers after the core read the hyper state itself).
    fn launches(&self, act: Visit) -> bool {
        match act {
            Visit::Layer { .. } => false,
            Visit::Anchor | Visit::Entry { .. } => true,
            Visit::Exit { pass } => pass + 1 < self.passes,
            Visit::Mix { pass, mixer, .. } => !self.gates[pass - 1].mix_idle[mixer],
        }
    }
}

/// A latent MoE layer on the card: the router (and the shared expert's gate row), D and U, the shared
/// expert as q8 planes, the routed experts' NVFP4 slots in the bank (`LatBank`), the experts' groups.
struct LatW {
    router: Buf,
    r: usize,
    gcol: i32,
    topk: usize,
    ne: usize,
    dmat: DevMat,
    umat: DevMat,
    sh: [DevMat; 3],
    labels: Buf,
    /// Per expert the address of its slot in the bank, 0 for an expert the host keeps.
    tbl: Buf,
    tbl_host: Vec<u64>,
    /// Per expert the globals of gate, up and down.
    glob: Vec<[f32; 3]>,
    labels_host: Vec<i32>,
    l: usize,
    groups: usize,
    ff: usize,
    /// Every expert of the layer is in the bank: nothing waits for the host.
    all: bool,
}

/// Rows a block of `q4_lat_mv` takes: its `LAT_MV_RB`, from `CMF_QWEN_DEFS` when set there (default 16).
fn lat_mv_rb() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| def_value("LAT_MV_RB").unwrap_or(16))
}

/// The value of `-D<name>=<v>` in `CMF_QWEN_DEFS`.
fn def_value(name: &str) -> Option<usize> {
    let defs = std::env::var("CMF_QWEN_DEFS").ok()?;
    let key = format!("-D{name}=");
    defs.split_whitespace().find_map(|d| d.strip_prefix(&key)?.parse().ok())
}

/// Rows of an expert matrix a block of `q4_lat_gu` / `q4_lat_dn` takes (`CMF_QWEN_LAT_RB`): 8, and 16 on Volta
/// (Edge0 on four V100, a round of three drafts: 73.8 tok/s at 8, 75.2 at 16, 24 and 32, 69.5 at 4).
fn lat_rb() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        let auto = if super::volta() { 16 } else { 8 };
        std::env::var("CMF_QWEN_LAT_RB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(auto).max(1)
    })
}

/// From this many tokens of context on, the attention layers score a query's visible keys alone (its kept
/// blocks and its unfinished one, `q4_qsa_sp_*`) instead of every key under a mask: `CMF_QWEN_QSA_SPARSE`; 0
/// keeps the dense pass at any length. By default 8192 on compute capability 7.0 (V100), where it was measured
/// and checked against the dense pass, and 0 on other cards until it is. The L4 (sm_89) is next: its dense pass
/// reads every key and value of the context, which grows with a long request; turn it on by default there once
/// `CMF_QWEN_QSA_SPARSE=2052 CMF_QWEN_QSA_AB=1` shows the two passes agree at 5K and 16K.
fn qsa_sparse_from() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        let auto = if super::volta() { 8192 } else { 0 };
        std::env::var("CMF_QWEN_QSA_SPARSE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(auto)
    })
}

/// A prompt chunk's queries past the index budget read the blocks they keep, eight queries a tile (`q4_qsa_uni`,
/// `q4_qsa_uatt`: f16 tensor cores, compute capability 8.0 and later); `CMF_QWEN_QSA_UNION=0` keeps the dense pass.
fn qsa_union() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !std::env::var("CMF_QWEN_QSA_UNION").is_ok_and(|v| v.trim() == "0"))
}

/// Both dense GEMMs traverse every key up to the last query of the tile. On the initial prefix,
/// bound the work discarded by the causal mask, keeping a short tail with the preceding tile.
fn dense_tile(pos0: usize, n: usize, left: usize) -> usize {
    if pos0 == 0 && n >= 512 && left > 256 + 32 { 256 } else { left.min(2048) }
}

#[test]
fn dense_tile_covers_prefix_once() {
    for n in [1, 511, 512, 513, 1928, 2048, 2051, 4097] {
        let mut done = 0;
        let mut pairs = 0;
        while done < n {
            let r = dense_tile(0, n, n - done);
            assert!(r > 0 && r <= n - done);
            assert!(n < 512 || (33..=288).contains(&r));
            done += r;
            pairs += r * done;
        }
        assert_eq!(done, n);
        if n == 2048 {
            assert_eq!(pairs, n * n * 9 / 16);
        }
        assert_eq!(dense_tile(4096, n, n), n.min(2048));
    }
}

/// `CMF_QWEN_LAT_T=1`: the parts of a decode window's latent expert stage, timed with a wait after each.
fn lat_t() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_LAT_T").is_ok_and(|v| v.trim() == "1"))
}
static LAT_T: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// `CMF_QWEN_QSA_AB=1`: the attention of a decode window, or of a prompt chunk's tiles, by both passes, the visible
/// keys and every key, with how far their outputs are apart on the log.
fn qsa_ab() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_QSA_AB").is_ok_and(|v| v.trim() == "1"))
}

/// A prompt chunk's latent experts as grouped GEMMs straight from the NVFP4 slots (`q4_lat_ggu` /
/// `q4_lat_gdn`, f16 tensor cores, no dense copy of the weights); `CMF_QWEN_LAT_FUSED=0` keeps the expanded
/// planes and cuBLAS' batched GEMMs.
fn lat_fused() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    // the fused kernels have two builds: the m16n8k16 tensor-core shape of Ampere (sm_80) and later, and Volta's
    // and Turing's m8n8k4 (sm_70, sm_75); a card before Volta takes the expanded planes
    *V.get_or_init(|| match std::env::var("CMF_QWEN_LAT_FUSED").ok().as_deref().map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => super::cc_major() >= 7,
    })
}

/// The compute capability the card's kernels are built for (`compute_89` -> 89); 0 when NVRTC takes its default.
fn arch_num(c: &Ctx) -> u32 {
    c.arch.and_then(|a| a.strip_prefix("compute_")).and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// A prompt chunk's experts, routed and shared, as grouped f16 tensor-core GEMMs straight from their raw slots
/// (`q4_xg_gu2` / `q4_xg_gu4`, `q4_xg_dn`, then `q4_exp_sum`; `Core::moe_grouped`): no dense copy of each
/// sub-batch's weights, f32 sums with the SwiGLU on them. The kernels are built for the m16n8k16 shape only, so
/// sm_80 and later; older cards keep the expanded planes and cuBLAS' batched GEMMs, as does
/// `CMF_QWEN_PROMPT_GROUPED=0`.
fn prompt_grouped(c: &Ctx) -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    let on = *V.get_or_init(|| !std::env::var("CMF_QWEN_PROMPT_GROUPED").is_ok_and(|v| v.trim() == "0"));
    on && arch_num(c) >= 80
}

/// A prompt chunk's NVFP4 experts on Blackwell's FP4 tensor cores (`q4_xf_*`): the weights enter the product as the file
/// stores them, the inputs rounded to NVFP4 in one term or in two (about 8 bits). The answer is the number of terms:
/// `CMF_QWEN_PROMPT_FP4` = 0 (f16 inputs), 1 or 2, two by default. Whether the card has them is `QFuncs::fp4`.
fn prompt_fp4() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| match std::env::var("CMF_QWEN_PROMPT_FP4").ok().as_deref().map(str::trim) {
        Some("0") => 0,
        Some("1") => 1,
        _ => 2,
    })
}

/// Rows of a chunk from which its experts take the FP4 form: `CMF_QWEN_PROMPT_FP4_MIN`.
fn xf_min() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_PROMPT_FP4_MIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// `CMF_QWEN_PROMPT_GROUPED_CHECK=1`: a chunk's experts both ways, grouped and through the batched GEMMs, with how
/// far apart each layer's outputs are on the log; the batched result goes on.
fn xg_check() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_PROMPT_GROUPED_CHECK").is_ok_and(|v| v.trim() == "1"))
}

/// The latent D / U matvecs of a decode step or a verify round in the small path's form (`q4_lat_mv2`);
/// `CMF_QWEN_LAT_MV=1` keeps `q4_lat_mv`.
fn lat_mv2() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !std::env::var("CMF_QWEN_LAT_MV").is_ok_and(|v| v.trim() == "1"))
}

/// `CMF_QWEN_LAT_MV2_I8=1`: the V100's int8 form of `q4_lat_mv2` (`q4_lat_mv2i`: the inputs quantized per 16
/// columns, `__dp4a`), in the fast precision only. Off by default: on four V100 it added about 3 % to a decode
/// after a short prompt and nothing after 6 or 24 thousand tokens, and about doubled the logits' distance from
/// the f32 reference.
fn lat_mv2_i8(c: &Ctx) -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    let on = *V.get_or_init(|| std::env::var("CMF_QWEN_LAT_MV2_I8").is_ok_and(|v| v.trim() == "1"));
    on && c.is_volta() && prec().0 == Gemm::Half
}

/// `CMF_QWEN_LAT_UNITS=1`: a round's latent picks grouped by expert on the card (`q4_lat_units`, `q4_lat_gu3` /
/// `q4_lat_dn3`), an expert two rows picked read once. Off by default: the four-row rounds of Edge0-145B pick
/// few experts twice, and gate/up took 68.6 us a layer against 54.3 per pick (PRO 6000).
fn lat_units() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_LAT_UNITS").is_ok_and(|v| v.trim() == "1"))
}

/// `CMF_QWEN_LAT_V=2`: the picks' kernels with `LAT_RPW` rows a warp in flight and 16-byte loads
/// (`q4_lat_gu2` / `q4_lat_dn2`, eight warps x LAT_RPW rows a block).
fn lat_v2() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_LAT_V").is_ok_and(|v| v.trim() == "2"))
}

impl Core {
    /// The picks' gate/up and down kernels (`lat_v2` picks the form) over `routes` picks.
    #[allow(clippy::too_many_arguments)]
    fn lat_gu_dn(&self, picks: u64, labels: u64, tbl: u64, xl: u64, act: u64, y: u64, ff: usize, l: usize, g: usize, topk: usize, routes: usize) -> Res<()> {
        let c = self.c;
        let q = self.q;
        if lat_units() && !c.is_volta() && routes <= 256 && l.is_multiple_of(32) && ff.is_multiple_of(32) {
            // the round's picks by expert, each expert read once for all its rows
            let s = &self.s;
            let nun = s.lmask.ptr + 4;
            go!(c, q.lat_units, (1u32, 1), 256; picks, routes as i32, s.lunits.ptr, nun);
            let rows = (routes / topk.max(1)).clamp(1, 8);
            let rb = 8 * def_value("LAT_U_RPW").unwrap_or(2);
            let (sgu, sdn) = (rows * (l / 32) * 36 * 4, rows * (ff / 32) * 36 * 4);
            unsafe {
                c.launch(q.lat_gu3, (ff.div_ceil(rb) as u32, routes as u32), 256, sgu, kargs!(s.lunits.ptr, nun, labels, tbl, xl, act, ff as i32, l as i32, g as i32, topk as i32))
            }?;
            unsafe { c.launch(q.lat_dn3, (l.div_ceil(rb) as u32, routes as u32), 256, sdn, kargs!(s.lunits.ptr, nun, tbl, act, y, ff as i32, l as i32)) }?;
            return Ok(());
        }
        // the V100 form of the same: sixteen rows a block, the inputs whole in shared memory
        let rows = routes / topk.max(1);
        if lat_units() && c.is_volta() && (2..=4).contains(&rows) && routes <= 64 && l.is_multiple_of(256) && ff.is_multiple_of(128) && ff <= 1024 {
            let s = &self.s;
            let nun = s.lmask.ptr + 4;
            go!(c, q.lat_units, (1u32, 1), 256; picks, routes as i32, s.lunits.ptr, nun);
            let (sgu, sdn) = (rows * l * 4, rows * ff * 4);
            unsafe {
                c.launch(q.lat_gu3, (ff.div_ceil(16) as u32, routes as u32), 256, sgu, kargs!(s.lunits.ptr, nun, labels, tbl, xl, act, ff as i32, l as i32, g as i32, topk as i32))
            }?;
            unsafe { c.launch(q.lat_dn3, (l.div_ceil(16) as u32, routes as u32), 256, sdn, kargs!(s.lunits.ptr, nun, tbl, act, y, ff as i32, l as i32)) }?;
            return Ok(());
        }
        let (fgu, fdn, rb, ss) = if lat_v2() {
            let rb = 8 * def_value("LAT_RPW").unwrap_or(4);
            (q.lat_gu2, q.lat_dn2, rb, 32 * 4)
        } else {
            (q.lat_gu, q.lat_dn, lat_rb(), 0)
        };
        let sh_gu = if ss > 0 { ss * ((l >> 5) | 1) } else { l * 4 };
        let sh_dn = if ss > 0 { ss * ((ff >> 5) | 1) } else { ff * 4 };
        unsafe {
            c.launch(fgu, (ff.div_ceil(rb) as u32, routes as u32), 256, sh_gu, kargs!(picks, labels, tbl, xl, act, ff as i32, l as i32, g as i32, topk as i32, rb as i32))
        }?;
        unsafe { c.launch(fdn, (l.div_ceil(rb) as u32, routes as u32), 256, sh_dn, kargs!(picks, tbl, act, y, ff as i32, l as i32, rb as i32)) }?;
        Ok(())
    }
}

/// Experts outside the bank a prompt batch carries up at once (its staging slots).
const LAT_STAGE: usize = 64;

/// `CMF_QWEN_LAT_BANK=<n>`: at most `n` latent experts on the card (a smaller card's split on a large one).
fn lat_bank_cap() -> Option<usize> {
    static V: OnceLock<Option<usize>> = OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_LAT_BANK").ok().and_then(|v| v.trim().parse::<usize>().ok()))
}

/// The card's bank of latent experts (Edge0). With the room, every expert of every layer; otherwise the
/// hottest by the routing profile (`Dev::lat_fill`) and the rest stay in the mapped file: a decode step or a
/// verify round computes their rows on the host's cores while the card runs the bank's, and a prompt chunk
/// carries them up through two pinned blocks for its batched GEMMs.
struct LatBank {
    buf: Buf,
    /// Bytes of a slot (gate, up, down, each padded to 16), of a gate/up payload and of a down payload.
    slot: usize,
    pg: usize,
    pd: usize,
    /// Slots of the bank and experts of the model.
    n: usize,
    total: usize,
    /// The host's scratch of a round: picks and latent rows down, the host's rows up.
    host: HostScratch,
    /// A prompt sub-batch's experts outside the bank: their slots on the card, two pinned blocks and the
    /// event of each block's last upload.
    dstage: Option<Buf>,
    pstage: Vec<Pinned>,
    ev: Vec<cs::CUevent>,
    flip: usize,
    /// Since the last report: picks the bank served and the host computed, the host's time (waiting for
    /// the card, its own rows), experts carried up for prompts and the time spent filling their blocks.
    hits: u64,
    miss: u64,
    wait_ms: f64,
    host_ms: f64,
    staged: u64,
    stage_ms: f64,
    /// `CMF_QWEN_LAT_PROFILE_SAVE=<path>`: the routing of every token counted per (layer, expert) and written
    /// there (the `CMF_QWEN_PROFILE` form) at every report and when the bank goes; the rows counted.
    prof: Option<(String, Vec<u32>, u64)>,
    ne: usize,
}

// SAFETY: the events and blocks are used under the device's state lock only, by one thread at a time.
unsafe impl Send for LatBank {}

impl Drop for LatBank {
    fn drop(&mut self) {
        self.save();
        for &e in &self.ev {
            let _ = unsafe { cu::event::synchronize(e) };
            let _ = unsafe { cu::event::destroy(e) };
        }
    }
}

impl LatBank {
    /// Count a layer's picks into the routing profile (when one is recorded).
    fn note(&mut self, li: usize, picks: &[i32], rows: usize) {
        let ne = self.ne;
        if let Some((_, counts, toks)) = self.prof.as_mut() {
            for &e in picks {
                if e >= 0 && (e as usize) < ne {
                    counts[li * ne + e as usize] = counts[li * ne + e as usize].saturating_add(1);
                }
            }
            if li == 0 {
                *toks += rows as u64;
            }
        }
    }

    /// Write the routing profile (the layout `CMF_QWEN_PROFILE` reads).
    fn save(&self) {
        let Some((path, counts, toks)) = self.prof.as_ref() else { return };
        let nl = counts.len() / self.ne.max(1);
        let mut out = Vec::with_capacity(32 + counts.len() * 4);
        out.extend_from_slice(b"CMFQ4PF\0");
        out.extend_from_slice(&(nl as u64).to_le_bytes());
        out.extend_from_slice(&(self.ne as u64).to_le_bytes());
        out.extend_from_slice(&toks.to_le_bytes());
        for &c in counts {
            out.extend_from_slice(&c.to_le_bytes());
        }
        if let Err(e) = std::fs::write(path, out) {
            eprintln!("qwen4 cuda: the latent routing profile was not written to {path}: {e}");
        }
    }

    /// One line of what the bank did since the last one (`CMF_QWEN_PROF`), then the counters restart.
    fn report(&mut self) {
        if self.hits + self.miss + self.staged == 0 {
            return;
        }
        let share = 100.0 * self.hits as f64 / (self.hits + self.miss).max(1) as f64;
        eprintln!(
            "qwen4 cuda: latent bank {} of {} experts: picks {} on the card ({share:.1} %), {} on the host ({:.1} ms waiting, {:.1} ms computing); {} experts carried up for prompts ({:.1} ms filling)",
            self.n, self.total, self.hits, self.miss, self.wait_ms, self.host_ms, self.staged, self.stage_ms
        );
        (self.hits, self.miss, self.wait_ms, self.host_ms, self.staged, self.stage_ms) = (0, 0, 0.0, 0.0, 0, 0.0);
    }
}

#[derive(Clone, Copy)]
struct Dims {
    h: usize,
    hc: usize,
    w: usize,
    eps: f64,
    /// The GDN output norm has its own epsilon.
    gdn_eps: f64,
    nv: usize,
    nk: usize,
    dk: usize,
    dv: usize,
    kk: usize,
    c_dim: usize,
    nh: usize,
    kvh: usize,
    hd: usize,
    groups: usize,
    ih: usize,
    idim: usize,
    keep: usize,
    cr: usize,
    rot: usize,
    nfreq: usize,
    ne: usize,
    inter: usize,
    /// Bytes of an expert's gate (and up) matrix in its slot, of its down matrix (NVFP4: padded to 16).
    sgu: usize,
    sd: usize,
    /// The codec of an expert: 2 (gate and up q2tp) or 4 (q4tp), the down matrix q4tp in both; `GB_NV`: all three NVFP4.
    gbits: usize,
    vocab: usize,
    ple_k: usize,
    ple_dil: usize,
}

struct Scratch {
    emb: Buf,
    hyper: Buf,
    normed: Buf,
    normed_h: Buf,
    low: Buf,
    lowh: Buf,
    /// The small path's chunk sums of the low-rank rows `[chunks][n][r]`.
    hcp: Buf,
    tick: Buf,
    iw: Buf,
    mix: Buf,
    s1: Buf,
    folded: Buf,
    folded_h: Buf,
    blk: Buf,
    z: Buf,
    qo: Buf,
    qq: Buf,
    ofh: Buf,
    ab: Buf,
    gb: Buf,
    kraw: Buf,
    qsa_pos: Buf,
    /// The index blocks a window past the budget keeps: bits a row (`q4_idx_bits*`), then the rows' blocks together
    /// (`q4_idx_union_g`).
    qsa_keep: Buf,
    /// A chunk's rows by expert while they are grouped on the card (`q4_xg_plan`).
    xg_cnt: Buf,
    /// A window's index scores counted by row and bin (`q4_idx_score2`), zero between two passes (`q4_idx_sel`).
    qsa_hist: Buf,
    iq: Buf,
    sbuf: Buf,
    sc: Buf,
    ple_in: Buf,
    ple_all: Buf,
    ple_h: Buf,
    logits: Buf,
    picks: Buf,
    wts: Buf,
    rowtok: Buf,
    tokrow: Buf,
    slots: Buf,
    units_meta: Buf,
    /// A small window's experts' input as int8 groups of 32 with their scale and sum (`q4_route_units2x`).
    xq8: Buf,
    xg: Buf,
    g: Buf,
    u: Buf,
    ah: Buf,
    d: Buf,
    wg: Buf,
    wu: Buf,
    wd: Buf,
    wq: Buf,
    out: Buf,
    /// Token ids of a window's rows.
    ids: Buf,
    /// A scored chunk's words (`Core::head_rows_score`), three a row of the largest chunk: the rows' target ids,
    /// then, packed behind them for one read-back, their log-probabilities and their most likely tokens.
    score: Buf,
    /// Latent layers: D's output `[n][G·L]` (f32 and the GEMM type), the experts' sums `[n][G·L]` (f32 and
    /// the GEMM type), the small path's per-pick act `[rows·topk][ff]` and down `[rows·topk][L]`, the
    /// sub-batch factors.
    lxl: Buf,
    lxlh: Buf,
    lacc: Buf,
    lacch: Buf,
    lact: Buf,
    ly: Buf,
    lf: Buf,
    /// The groups a small round picked (one word).
    lmask: Buf,
    /// U's partial sums by group `[G][n][hidden]`.
    lpart: Buf,
    /// A chunk's per-pick down rows `[n·topk][L]`, and the pick of each sub-batch row.
    lyc: Buf,
    lrp: Buf,
    /// A latent chunk's fused path: the units (expert slot, first row, rows), the rows' latent inputs and
    /// picks in expert order, and the rows' activations (f16).
    lunits: Buf,
    lrt: Buf,
    lrk: Buf,
    lah: Buf,
}

/// Page-locked host memory the expert uploads are staged in: a copy from it
/// is a plain DMA transfer, and the staging itself runs on several threads.
pub(super) struct Pinned {
    pub(super) ptr: *mut u8,
    pub(super) len: usize,
}

// SAFETY: the block is owned by one `Arena` and reached through `&mut` only.
unsafe impl Send for Pinned {}
unsafe impl Sync for Pinned {}

impl Pinned {
    pub(super) fn new(len: usize) -> Option<Self> {
        let ptr = unsafe { cu::malloc_host(len, 0) }.ok()? as *mut u8;
        (!ptr.is_null()).then_some(Self { ptr, len })
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        let _ = unsafe { cu::free_host(self.ptr as *mut c_void) };
    }
}

/// One expert on its way into the arena off the main stream (`Stagers`).
struct StageJob {
    key: u32,
    slot: u32,
    /// The slot's address on the card.
    dst: u64,
    /// Gate, up and down in the mapped file: address and bytes.
    parts: [(usize, usize); 3],
    /// The file pages are pinned: the card reads them in place.
    direct: bool,
}

struct StageShared {
    q: Mutex<VecDeque<StageJob>>,
    cv: Condvar,
    /// (key, slot, copied) of the experts whose bytes are on the card.
    done: Mutex<Vec<(u32, u32, bool)>>,
    stop: AtomicBool,
    busy_us: AtomicU64,
    ring_jobs: AtomicU64,
}

/// Threads that carry experts into the arena on streams of their own (`CMF_QWEN_STAGERS=<n>`; 0, the
/// default: the admissions ride the main stream, which gave the same aquarium speed within the noise and
/// the same answer from run to run). With the host computing the misses, an expert the windows keep
/// missing is copied behind the decode's back and joins the arena once every byte of it is on the card: the
/// main stream carries no upload and waits for none.
struct Stagers {
    sh: Arc<StageShared>,
    threads: Vec<std::thread::JoinHandle<()>>,
    /// The most experts on their way at once (`CMF_QWEN_STAGE_QUEUE`, default 64).
    cap: usize,
}

impl Stagers {
    /// `n0` / `cap0`: the stagers and the queue when the variables are unset (zero copy with swaps runs two
    /// stagers and lets a change of topic queue 256 experts).
    fn start(c: &'static Ctx, slot: usize, sgu: usize, n0: usize, cap0: usize) -> Option<Self> {
        let env = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<usize>().ok());
        let n = env("CMF_QWEN_STAGERS").unwrap_or(n0).min(8);
        if n == 0 {
            return None;
        }
        let cap = env("CMF_QWEN_STAGE_QUEUE").unwrap_or(cap0).max(1);
        let sh = Arc::new(StageShared {
            q: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
            done: Mutex::new(Vec::new()),
            stop: AtomicBool::new(false),
            busy_us: AtomicU64::new(0),
            ring_jobs: AtomicU64::new(0),
        });
        let mut threads = Vec::with_capacity(n);
        for _ in 0..n {
            let sh = sh.clone();
            let t = std::thread::Builder::new().name("cmf-qwen-stage".into()).spawn(move || stage_loop(c, sh, slot, sgu)).ok()?;
            threads.push(t);
        }
        Some(Self { sh, threads, cap })
    }
}

impl Drop for Stagers {
    fn drop(&mut self) {
        self.sh.stop.store(true, Ordering::Release);
        {
            // under the queue's lock: a stager between its check and its wait must not miss the call
            let _q = self.sh.q.lock().unwrap();
            self.sh.cv.notify_all();
        }
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// A stager: up to `RING` experts a turn go to the card on the thread's own stream. An expert on pinned file
/// pages is read by the card in place; any other passes through a page-locked ring of the thread.
fn stage_loop(c: &'static Ctx, sh: Arc<StageShared>, slot: usize, sgu: usize) {
    const RING: usize = 4;
    if c.current().is_err() {
        return;
    }
    let Ok(stream) = cu::stream::create(cu::stream::StreamKind::NonBlocking) else { return };
    let ring = Pinned::new(RING * slot);
    let offs = [0usize, sgu, 2 * sgu];
    let mut batch: Vec<StageJob> = Vec::with_capacity(RING);
    loop {
        {
            let mut q = sh.q.lock().unwrap();
            while q.is_empty() && !sh.stop.load(Ordering::Acquire) {
                q = sh.cv.wait(q).unwrap();
            }
            if sh.stop.load(Ordering::Acquire) {
                break;
            }
            while batch.len() < RING {
                match q.pop_front() {
                    Some(j) => batch.push(j),
                    None => break,
                }
            }
        }
        let t0 = Instant::now();
        let mut ok = [true; RING];
        for (i, j) in batch.iter().enumerate() {
            // SAFETY: the bytes are the mapped model's, which outlives the stagers (`Dev` stops them first)
            let parts = j.parts.map(|(a, n)| unsafe { std::slice::from_raw_parts(a as *const u8, n) });
            let fits = parts[0].len() <= sgu && parts[1].len() <= sgu && 2 * sgu + parts[2].len() <= slot;
            match &ring {
                Some(r) if !j.direct && fits => {
                    // SAFETY: slot `i` of the ring is this turn's alone, and the stream is drained before the next turn
                    let src = unsafe {
                        let at = r.ptr.add(i * slot);
                        for (p, o) in parts.iter().zip(offs) {
                            std::ptr::copy_nonoverlapping(p.as_ptr(), at.add(o), p.len());
                        }
                        std::slice::from_raw_parts(at as *const u8, 2 * sgu + parts[2].len())
                    };
                    ok[i] = unsafe { cu::memcpy_htod_async(j.dst, src, stream) }.is_ok();
                    sh.ring_jobs.fetch_add(1, Ordering::Relaxed);
                }
                _ => {
                    for (p, o) in parts.iter().zip(offs) {
                        ok[i] &= unsafe { cu::memcpy_htod_async(j.dst + o as u64, *p, stream) }.is_ok();
                    }
                }
            }
        }
        let landed = stage_wait(stream);
        sh.busy_us.fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        let mut done = sh.done.lock().unwrap();
        for (i, j) in batch.drain(..).enumerate() {
            done.push((j.key, j.slot, ok[i] && landed));
        }
    }
    let _ = unsafe { cu::stream::synchronize(stream) };
    drop(ring);
    let _ = unsafe { cu::stream::destroy(stream) };
}

/// Wait for a stager's stream by polling: the thread sleeps between looks and spins no core.
fn stage_wait(stream: cs::CUstream) -> bool {
    loop {
        match unsafe { cs::cuStreamQuery(stream) }.result() {
            Ok(()) => return true,
            Err(e) if e.0 == cs::CUresult::CUDA_ERROR_NOT_READY => std::thread::sleep(std::time::Duration::from_micros(50)),
            Err(_) => return false,
        }
    }
}

/// Windows and drafts an expert must have sat out, when its layer came up, before a background admission
/// takes its slot (`CMF_QWEN_STAGE_AGE`, default 2: the layer's last visit went without it).
fn stage_age() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_STAGE_AGE").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(2).max(1))
}

/// The host's scratch of a layer (`CMF_QWEN_CPU_EXPERTS`): the picks and the experts' input come down into it
/// and the missed experts' rows go up from it. Page-locked when the driver gives the memory (a transfer is then
/// a plain DMA the calling thread does not wait for), ordinary memory otherwise.
struct HostScratch {
    pin: Option<Pinned>,
    plain: Vec<u64>,
    /// Bytes of the three parts: picks, input rows, output rows.
    cap: [usize; 3],
}

impl HostScratch {
    fn new() -> Self {
        Self { pin: None, plain: Vec::new(), cap: [0; 3] }
    }

    /// Room for `picks` ids, `xs` input and `rows` output values: where the three parts start. `drain` runs
    /// before a block in use is replaced (a transfer from it may still be under way).
    fn parts(&mut self, picks: usize, xs: usize, rows: usize, drain: impl FnOnce() -> Res<()>) -> Res<(*mut i32, *mut f32, *mut f32)> {
        let need = [picks, xs, rows].map(|n| (n * 4).next_multiple_of(64));
        if need.iter().zip(&self.cap).any(|(n, c)| n > c) {
            drain()?;
            let cap = [need[0].max(self.cap[0]), need[1].max(self.cap[1]), need[2].max(self.cap[2])];
            let total: usize = cap.iter().sum();
            self.pin = Pinned::new(total);
            self.plain = if self.pin.is_none() { vec![0u64; total / 8] } else { Vec::new() };
            self.cap = cap;
        }
        let base = match &self.pin {
            Some(p) => p.ptr,
            None => self.plain.as_mut_ptr() as *mut u8,
        };
        // SAFETY: the three parts lie inside the block of `cap[0] + cap[1] + cap[2]` bytes
        Ok(unsafe { (base as *mut i32, base.add(self.cap[0]) as *mut f32, base.add(self.cap[0] + self.cap[1]) as *mut f32) })
    }
}

/// The file pages of the experts the arena keeps losing, pinned where they are
/// (`cuMemHostRegister`, read-only): an upload is one DMA straight from the
/// mapped file, with no copy through the staging first (RTX 5090: 19 us for
/// 880 KB against 54 us from pageable memory, and none of the 160 us copy).
/// Pinned pages cannot be dropped from the page cache, so only the experts
/// outside the prefilled arena are taken. A thread pins layer after layer;
/// `ready[li]` says when a layer's are pinned.
/// Host pages that stay in RAM for good: page-aligned spans of a read-only mapping registered with the driver
/// (`cuMemHostRegister`, read-only) from a background thread, in pieces of 1 GiB. A container that refuses
/// `mlock` (RLIMIT_MEMLOCK, no CAP_IPC_LOCK) still lets the driver pin. Returns at once; never unregistered.
pub(crate) static PLE_HOST_PINNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
pub(crate) fn pin_host_for_good(name: &'static str, spans: Vec<(usize, usize)>) {
    let Some(c) = ctx() else { return };
    let _ = std::thread::Builder::new().name("pin-host".into()).spawn(move || {
        if c.current().is_err() {
            return;
        }
        let t0 = Instant::now();
        let (mut pinned, mut failed) = (0usize, 0usize);
        let portable: u32 = u32::from(super::device_count() > 1);
        for (a, len) in spans {
            let mut at = a;
            let end = a + len;
            while at < end {
                let n = (end - at).min(1 << 30);
                // flag 8: the pages are read-only to the card; flag 1 (portable): pinned for every card's context,
                // when the layers or the copies of the model that read them lie on several
                let rc = unsafe { cs::cuMemHostRegister_v2(at as *mut c_void, n, 8 | portable) };
                if rc == cs::cudaError_enum::CUDA_SUCCESS {
                    pinned += n;
                } else {
                    failed += n;
                }
                at += n;
            }
        }
        if name == "n-gram table" && failed == 0 && pinned > 0 {
            PLE_HOST_PINNED.store(true, Ordering::Relaxed);
        }
        eprintln!(
            "qwen4 cuda: {name}: {:.1} GB pinned in RAM ({:.1} GB refused) in {:.1} s",
            pinned as f64 / 1e9,
            failed as f64 / 1e9,
            t0.elapsed().as_secs_f64()
        );
    });
}

struct Pins {
    /// Per layer, per expert: pinned once the layer is ready.
    sel: Vec<Vec<bool>>,
    ready: Arc<Vec<AtomicBool>>,
    done: Arc<Mutex<Vec<(usize, usize)>>>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Pins {
    /// `ranges[li]` = the page-aligned, disjoint (address, bytes) of layer `li`.
    fn start(c: &'static Ctx, sel: Vec<Vec<bool>>, ranges: Vec<Vec<(usize, usize)>>, wait: bool, shared: bool) -> Self {
        let ready: Arc<Vec<AtomicBool>> = Arc::new((0..ranges.len()).map(|_| AtomicBool::new(false)).collect());
        let done = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let (r2, d2, s2) = (ready.clone(), done.clone(), stop.clone());
        let run = move || {
            if c.current().is_err() {
                return;
            }
            let t0 = Instant::now();
            let (mut bytes, mut failed) = (0usize, 0usize);
            'layers: for (li, rs) in ranges.iter().enumerate() {
                let mut ok = true;
                for &(at, len) in rs {
                    if s2.load(Ordering::Acquire) {
                        break 'layers;
                    }
                    // flag 8: the pages are read-only to the card; 2: mapped into its address space (zero copy); 1: page-locked
                    // for every card (`Mate`)
                    let flags = 8 | if zero_copy() { 2 } else { 0 } | u32::from(shared);
                    let rc = unsafe { cs::cuMemHostRegister_v2(at as *mut c_void, len, flags) };
                    if rc == cs::cudaError_enum::CUDA_SUCCESS {
                        d2.lock().unwrap().push((at, len));
                        bytes += len;
                    } else {
                        ok = false;
                        failed += 1;
                        if failed == 1 {
                            eprintln!("qwen4 cuda: pinning experts of layer {li} failed ({rc:?}); they go through the staging");
                        }
                    }
                }
                // a layer with a failed range stays on the staging as a whole
                r2[li].store(ok, Ordering::Release);
            }
            if wait || std::env::var_os("CMF_QWEN_PROF").is_some() {
                eprintln!("qwen4 cuda: pinned {:.2} GiB of expert pages in {:.1} s", bytes as f64 / (1u64 << 30) as f64, t0.elapsed().as_secs_f64());
            }
        };
        let thread = std::thread::Builder::new().name("cmf-qwen-pin".into()).spawn(run).ok();
        // the thread binds the context itself; joined here, the pins are in place before the first request
        let thread = if wait {
            if let Some(t) = thread {
                let _ = t.join();
            }
            None
        } else {
            thread
        };
        Self { sel, ready, done, stop, thread }
    }

    fn has(&self, li: usize, e: usize) -> bool {
        self.ready.get(li).is_some_and(|f| f.load(Ordering::Acquire)) && self.sel[li].get(e).copied().unwrap_or(false)
    }
}

impl Drop for Pins {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        for &(at, _) in self.done.lock().unwrap().iter() {
            let _ = unsafe { cs::cuMemHostUnregister(at as *mut c_void) };
        }
    }
}

/// Threads that stage a small upload wave. A decode step misses an expert
/// or two a layer; one thread copies an expert in about a quarter of a
/// millisecond, and threads spawned for it would cost as much, so these stay
/// parked on their queues between waves.
struct CopyPool {
    tx: Vec<mpsc::Sender<(usize, usize, usize)>>,
    done: Mutex<mpsc::Receiver<()>>,
}

impl CopyPool {
    /// `CMF_QWEN_CUDA_COPY` = the number of threads (0: the caller alone).
    fn new() -> Option<Self> {
        let n = std::env::var("CMF_QWEN_CUDA_COPY")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()).min(8).saturating_sub(1));
        let (ack, done) = mpsc::channel::<()>();
        let mut tx = Vec::new();
        for _ in 0..n.min(32) {
            let (t, rx) = mpsc::channel::<(usize, usize, usize)>();
            let ack = ack.clone();
            let run = move || {
                for (dst, src, len) in rx {
                    // SAFETY: `run` keeps both ranges alive and to this piece
                    // alone until it has read the piece's answer.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                    if ack.send(()).is_err() {
                        break;
                    }
                }
            };
            if std::thread::Builder::new().name("cmf-qwen-copy".into()).spawn(run).is_ok() {
                tx.push(t);
            }
        }
        (!tx.is_empty()).then_some(Self { tx, done: Mutex::new(done) })
    }

    /// Copy the spans (to, from, bytes), the caller one share of them.
    /// `false`: a thread is gone and the spans are to be copied again.
    fn run(&self, spans: &[(usize, usize, usize)]) -> bool {
        let lanes = self.tx.len() + 1;
        let total: usize = spans.iter().map(|s| s.2).sum();
        let step = (total / lanes).next_multiple_of(4096).max(128 << 10);
        let done = self.done.lock().unwrap();
        let (mut sent, mut i) = (0usize, 0usize);
        let mut own: Vec<(usize, usize, usize)> = Vec::new();
        for &(dst, src, len) in spans {
            let mut at = 0;
            while at < len {
                let piece = (dst + at, src + at, step.min(len - at));
                at += piece.2;
                let w = i % lanes;
                i += 1;
                if w + 1 < lanes && self.tx[w].send(piece).is_ok() {
                    sent += 1;
                } else {
                    own.push(piece);
                }
            }
        }
        for &(dst, src, len) in &own {
            // SAFETY: a piece of the caller's spans, given to no thread.
            unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
        }
        (0..sent).all(|_| done.recv().is_ok())
    }
}

/// The expert arena: raw q4tp slots (gate, up, down) of (layer, expert).
///
/// A pass (one `forward` call) visits the layers in order, so the next use of
/// a resident expert is known up to whether its layer picks it again: an
/// expert of a layer ahead is due in this pass, one of a layer behind in the
/// next. A victim is the expert unused for the most passes, and among those
/// the one whose layer comes up last. A prompt that touches more experts than
/// the arena holds then re-reads only the overflow, where a plain LRU would
/// evict each layer just before its turn and re-read everything.
/// No host slot.
const NO_SLOT: u32 = u32::MAX;

/// The experts outside the arena in page-locked memory of the engine's own (`CMF_QWEN_TIER`): every routed expert is
/// then on the card or one read over the bus away, and no window waits for a disk or a page of the file. The two
/// tiers share the experts out: one that comes into the arena gives its host slot to one that leaves it, so the RAM
/// holds the experts the card does not, not all of them. A host slot has an arena slot's layout, and the kernels read
/// an expert in it in place through its triple (`unit_parts`); between windows the experts read so come up into the
/// arena and the ones unused the longest go down (`Arena::tier_round`), each way on a stream of its own.
/// Unlike the file's pages (`Pins`) it needs no `cuMemHostRegister` of a read-only mapping, which some drivers and
/// virtual machines refuse.
struct HostTier {
    blocks: Vec<Pinned>,
    /// Slots a block, bytes a slot, the bytes of a gate or an up.
    per: usize,
    slot: usize,
    sgu: usize,
    /// {gate, up, down} of every host slot as the card addresses them.
    dsc: Buf,
    cap: usize,
    ne: usize,
    /// The host slot of (layer, expert), and whose bytes a host slot has.
    at: Vec<u32>,
    key: Vec<u32>,
    free: Vec<u32>,
    /// Host slots whose expert the arena holds as well, given up from the front when a slot is needed: those of the
    /// experts come up lately stand before those of the experts copied down ahead of their eviction. An entry may be
    /// out of date (its expert has left the arena since): `take` passes over it.
    twins: VecDeque<u32>,
    /// Host slots the main stream may still read (`Arena::admit_layer_on`): twins once it has been waited for.
    settling: Vec<u32>,
    up: cs::CUstream,
    down: cs::CUstream,
    /// Copies under way: the event behind them, (expert, arena slot) up and (expert, host slot) down.
    ups: VecDeque<(cs::CUevent, Vec<(u32, u32)>)>,
    downs: VecDeque<(cs::CUevent, Vec<(u32, u32)>)>,
    events: Vec<cs::CUevent>,
    /// The arena's experts on their way down.
    going: HashSet<u32>,
    /// The slots a pass's missed experts land in by themselves (`q4_tier_plan`): (arena slot, its expert or `NO_SLOT`),
    /// the coldest experts with a copy here first; the list on the card, the layer's copies, and the page-locked
    /// block the counts and the list travel through. A host slot marked in `keep` is what the table will name when
    /// its expert loses its slot to a landing.
    /// `true`: an expert without a copy here, which trades places with the one that lands (`tier_trades`).
    land: Vec<(u32, u32, bool)>,
    /// The last pass's counts and its list are on their way into `pin` (`Arena::tier_fetch`); the event tells when they are there.
    fetched: Option<cs::CUevent>,
    /// Copies a round has decided on, not started yet: (expert, arena slot) up, (expert, host slot, arena slot) down
    /// (`Arena::tier_ship`).
    ship_up: Vec<(u32, u32)>,
    ship_down: Vec<(u32, u32, u32)>,
    land_cap: usize,
    land_dev: Buf,
    jobs: Buf,
    pin: Pinned,
    keep: Vec<bool>,
    /// Experts brought up between passes, taken down, landed inside a pass, and the misses past the list.
    moved: [u64; 4],
}

/// Bytes of a landing list of `cap` slots: its head, the slots, the old experts' addresses and cells, the takers.
fn land_bytes(cap: usize) -> usize {
    16 + 24 * cap
}

/// The same with a bit for each of the `cells` experts behind it: the ones whose host slot another stream reads.
fn land_room(cap: usize, cells: usize) -> usize {
    land_bytes(cap) + cells.div_ceil(32) * 4
}

impl HostTier {
    /// Room for `n` experts, for at most `cap` ever.
    fn new(c: &Ctx, n: usize, cap: usize, nl: usize, d: &Dims) -> Res<Self> {
        let slot = slot_bytes(d);
        let stream = || cu::stream::create(cu::stream::StreamKind::NonBlocking).map_err(derr);
        let land_cap = tier_land();
        let mut t = Self {
            land: Vec::new(),
            fetched: None,
            ship_up: Vec::new(),
            ship_down: Vec::new(),
            land_cap,
            land_dev: Buf::new(land_room(land_cap.max(1), nl * d.ne))?,
            jobs: Buf::new(16 + 16 * 128)?,
            pin: Pinned::new(land_room(land_cap.max(1), nl * d.ne) + nl * d.ne * 4).ok_or("qwen4 cuda: no page-locked memory for the landing list")?,
            keep: Vec::new(),
            blocks: Vec::new(),
            per: ((512usize << 20) / slot.max(1)).max(1),
            slot,
            sgu: d.sgu,
            dsc: Buf::new(cap.max(1) * 24)?,
            cap,
            ne: d.ne,
            at: vec![NO_SLOT; nl * d.ne],
            key: Vec::new(),
            free: Vec::new(),
            twins: VecDeque::new(),
            settling: Vec::new(),
            up: stream()?,
            down: stream()?,
            ups: VecDeque::new(),
            downs: VecDeque::new(),
            events: Vec::new(),
            going: HashSet::new(),
            moved: [0; 4],
        };
        while t.key.len() < n.min(cap) {
            t.grow(c)?;
        }
        Ok(t)
    }

    /// Another block of host slots.
    fn grow(&mut self, _c: &Ctx) -> Res<()> {
        let n = self.per.min(self.cap - self.key.len().min(self.cap));
        if n == 0 {
            return Err("qwen4 cuda: the host tier is at its size".into());
        }
        let b = Pinned::new(self.per * self.slot).ok_or("qwen4 cuda: no page-locked memory for the experts outside the arena")?;
        let mut dp: cs::CUdeviceptr = 0;
        // SAFETY: the block the driver has just page-locked, whole
        unsafe { cs::cuMemHostGetDevicePointer_v2(&mut dp, b.ptr as *mut c_void, 0) }.result().map_err(derr)?;
        let first = self.key.len();
        let (slot, sgu) = (self.slot as u64, self.sgu as u64);
        let triples: Vec<u64> = (0..n as u64).flat_map(|i| [0, sgu, 2 * sgu].map(|o| dp + i * slot + o)).collect();
        // SAFETY: `cap` triples fit the buffer; the copy is synchronous
        unsafe { super::htod(self.dsc.ptr + (first * 24) as u64, &triples) }?;
        self.key.resize(first + n, NO_SLOT);
        self.keep.resize(first + n, false);
        self.free.extend((first..first + n).rev().map(|h| h as u32));
        self.blocks.push(b);
        Ok(())
    }

    /// Another block, where the machine keeps 2 GB beside it.
    fn more(&mut self, c: &Ctx) -> Res<()> {
        let left = crate::expert_store::host_available_bytes().unwrap_or(u64::MAX);
        if left < (self.per * self.slot) as u64 + (2 << 30) {
            return Err("qwen4 cuda: no RAM for more experts outside the arena".into());
        }
        self.grow(c)
    }

    fn idx(&self, key: u32) -> usize {
        (key >> 16) as usize * self.ne + (key & 0xffff) as usize
    }

    /// The host slot of an expert of the backbone.
    fn of(&self, key: u32) -> Option<u32> {
        self.at.get(self.idx(key)).copied().filter(|&h| h != NO_SLOT)
    }

    fn ptr(&self, h: u32) -> *mut u8 {
        // SAFETY: `h` is a slot of a block that stands
        unsafe { self.blocks[h as usize / self.per].ptr.add(h as usize % self.per * self.slot) }
    }

    fn bytes(&self, h: u32) -> &[u8] {
        // SAFETY: a slot of page-locked memory that no copy writes while an expert owns it
        unsafe { std::slice::from_raw_parts(self.ptr(h), self.slot) }
    }

    /// What the address table names for the expert: its triple, marked as read in place. 0: not here.
    fn dev(&self, key: u32) -> u64 {
        self.of(key).map_or(0, |h| (self.dsc.ptr + h as u64 * 24) | (1u64 << 63))
    }

    fn set(&mut self, key: u32, h: u32) {
        let i = self.idx(key);
        self.at[i] = h;
        self.key[h as usize] = key;
    }

    /// A host slot to write into: a free one, else the first whose expert the arena (`map`) holds too.
    fn take(&mut self, map: &HashMap<u32, u32>) -> Option<u32> {
        if let Some(h) = self.free.pop() {
            return Some(h);
        }
        for _ in 0..self.twins.len() {
            let Some(h) = self.twins.pop_front() else { break };
            let key = self.key[h as usize];
            if self.keep[h as usize] {
                self.twins.push_back(h);
                continue;
            }
            if key != NO_SLOT && self.of(key) == Some(h) && map.contains_key(&key) {
                let i = self.idx(key);
                self.at[i] = NO_SLOT;
                self.key[h as usize] = NO_SLOT;
                return Some(h);
            }
        }
        None
    }

    fn event(&mut self) -> Res<cs::CUevent> {
        match self.events.pop() {
            Some(e) => Ok(e),
            None => cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr),
        }
    }
}

impl Drop for HostTier {
    fn drop(&mut self) {
        // nothing may still copy from or into the blocks when they go
        let evs = self.ups.drain(..).chain(self.downs.drain(..)).map(|x| x.0).chain(self.events.drain(..));
        let evs: Vec<cs::CUevent> = evs.collect();
        for st in [self.up, self.down] {
            let _ = unsafe { cu::stream::synchronize(st) };
            let _ = unsafe { cu::stream::destroy(st) };
        }
        for e in evs {
            let _ = unsafe { cu::event::destroy(e) };
        }
    }
}

/// The bytes of a mapped file and the file itself, for reads that go around the mapping's page faults.
struct FileOf {
    base: usize,
    len: usize,
    file: std::fs::File,
}

impl FileOf {
    fn new(f: &DenseFfn) -> Option<Self> {
        let model = f.gate_proj.model_arc()?;
        let b = model.primary_bytes();
        Some(Self { base: b.as_ptr() as usize, len: b.len(), file: std::fs::File::open(&model.path).ok()? })
    }

    /// The file's bytes `src` (a slice of the mapping) into `dst`.
    fn read(this: Option<&Self>, src: &[u8], dst: &mut [u8]) {
        #[cfg(unix)]
        if let Some(f) = this {
            let a = src.as_ptr() as usize;
            if a >= f.base && a + src.len() <= f.base + f.len && std::os::unix::fs::FileExt::read_exact_at(&f.file, dst, (a - f.base) as u64).is_ok() {
                return;
            }
        }
        #[cfg(not(unix))]
        let _ = this.map(|f| (f.base, f.len, &f.file));
        dst.copy_from_slice(src);
    }
}

/// `CMF_QWEN_TIER`: the experts outside the arena in page-locked memory ([`HostTier`]). Unset: for 8-bit experts, when
/// the RAM holds them with 4 GB to spare. `1`: for the other codecs as well; `0`: never.
fn host_tier(gbits: usize) -> (bool, bool) {
    match std::env::var("CMF_QWEN_TIER").ok().as_deref().map(str::trim) {
        Some("0") => (false, false),
        Some("1") => (true, true),
        _ => (gbits == GB_Q8 && std::env::var_os("CMF_QWEN_CUDA_REG").is_none() && !zero_copy(), false),
    }
}

/// Host slots beyond the experts outside the arena (`CMF_QWEN_TIER_SPARE`, default 400): copies on their way, and the
/// coldest experts of the arena copied down ahead, whose slots the next misses take at once.
fn tier_spare() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_TIER_SPARE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(400).max(16))
}

/// The arena's experts kept with a copy in the host tier ahead of the misses (`CMF_QWEN_TIER_AHEAD`, default 64) beside
/// the landing list.
fn tier_ahead() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_TIER_AHEAD").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(64))
}

/// Missed experts a pass may take into the arena by itself (`CMF_QWEN_TIER_LAND`, default 256; 0: every miss is read in
/// place and the hottest come up between passes). A read in place costs the bus what a copy costs, and the copy
/// serves the passes after it.
fn tier_land() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| std::env::var("CMF_QWEN_TIER_LAND").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256).min(4096))
}

/// Experts a round sends each way beside the pass that follows it: what the bus carries in the time of one.
const TIER_SHIP: usize = 32;

/// `CMF_QWEN_TIER_TRADE=0`: a missed expert lands only where the arena's old one has a copy in the host tier. By default it
/// may also trade places with one that has none: the bus carries both ways at once, and a change of topic, whose first
/// passes miss hundreds of experts, no longer waits for copies down, reading the same experts in place meanwhile.
fn tier_trades() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_TIER_TRADE"))
}

/// `CMF_QWEN_TIER_EARLY=0`: the arena is put in order for the next pass once that pass begins, not while the block drafter
/// writes the drafts for it (`Arena::adapt_early`).
fn tier_early() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_TIER_EARLY"))
}

/// `CMF_QWEN_TIER_CHECK=<file>`: when the file appears, the next pass checks the experts' bytes (`Arena::tier_check`).
fn tier_check_file() -> Option<&'static std::path::Path> {
    static V: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    V.get_or_init(|| std::env::var_os("CMF_QWEN_TIER_CHECK").map(Into::into)).as_deref()
}

/// Passes after which an expert's count of uses is worth half (`CMF_QWEN_TIER_HALF`, default 10): the arena gives up
/// the coldest by it. On a trace of 1 764 passes, answers of 500 tokens on four topics, 10 left 15.8 misses a pass, 20 16.8,
/// 30 18.3, 100 27.5; the best any rule could do is 6.7.
fn tier_decay() -> f32 {
    static V: OnceLock<f32> = OnceLock::new();
    *V.get_or_init(|| 0.5f32.powf(1.0 / std::env::var("CMF_QWEN_TIER_HALF").ok().and_then(|v| v.trim().parse::<f32>().ok()).filter(|&h| h > 0.0).unwrap_or(10.0)))
}

struct Arena {
    /// The background admissions' threads; dropped first, ahead of the arena's memory.
    stagers: Option<Stagers>,
    /// The experts outside the arena in page-locked memory of our own; with it `zc_full` stands while every
    /// backbone expert is in one of the two. Its copies end before the arena's memory goes.
    tier: Option<HostTier>,
    buf: ArenaMem,
    slot: usize,
    n: usize,
    used: usize,
    /// The slots the arena was made with (an elastic arena's `n` moves below it and back).
    n0: usize,
    key: Vec<u32>,
    /// Pass of the slot's last use.
    last: Vec<u64>,
    map: HashMap<u32, u32>,
    /// Layers of the model, the pass under way.
    nl: u64,
    pass: u64,
    /// The upload staging, the experts it holds, whether a copy from it may
    /// still be in flight.
    stage: Option<Pinned>,
    stage_cap: usize,
    pending: bool,
    pool: Option<CopyPool>,
    /// Victims the last scan found and did not use: (slot, its expert, its
    /// last use), the best last. One holds while its slot still has that
    /// expert, unused since.
    spare: Vec<(u32, u32, u64)>,
    /// Experts uploaded and evicted, the host time of the staging, the units
    /// of the small path and the picks they served (since the last report).
    admitted: u64,
    evicted: u64,
    stage_ms: f64,
    units: u64,
    pairs: u64,
    /// The pinned file pages of the experts (`CMF_QWEN_CUDA_REG`).
    pins: Option<Pins>,
    /// The neighbour's link for half of an absent expert.
    mate: Option<Mate>,
    /// Experts of the layers from this index on (the MTP head's) are never evicted.
    sticky_from: u32,
    /// The arena is in order for the next pass already (`adapt_early`).
    adapted: bool,
    /// How often each (layer, expert) was picked by the chunk of a prompt that runs as pass `.1`, and the experts a layer.
    asked: (Vec<u32>, u64, usize),
    /// A pass comes to a layer once (a looped stack comes again).
    once: bool,
    /// Slots whose expert a refill chose for the request: evicted only when nothing else can be.
    prot: Vec<bool>,
    /// How often each (layer, expert) was picked since the sequence began, while `hist_on`
    /// (the prompt's routing: `Dev::retarget` refills the arena from it).
    hist: Vec<u32>,
    hist_ne: usize,
    hist_on: bool,
    /// Decoding routes among the experts the arena holds (`CMF_QWEN_MASK=1`, set by `retarget`).
    masked: bool,
    /// The slot address of every (layer, expert) on the card, 0 for not in the arena
    /// (`[row][tbl_stride]`, a row a layer, the MTP head's after them): what the masked
    /// route and the lean path's units read. Rebuilt when `epoch` (a count of changes of
    /// the arena's contents) is ahead of `tbl_epoch`.
    tbl: Buf,
    tbl_stride: usize,
    tbl_ne: Vec<usize>,
    tbl_held: Vec<usize>,
    tbl_epoch: u64,
    epoch: u64,
    /// The heat of every backbone expert the host computed, `[layer][expert]`, as of the pass `heat_at`
    /// (`admit_hot`), and the hot misses left on the host for want of pinned pages.
    heat: Vec<f32>,
    heat_at: Vec<u64>,
    unpinned: u64,
    /// Experts on their way in through the stagers (their slots hold no key yet), the slots a failed or
    /// overtaken copy gave back, and the stagers' own list of runners-up for eviction.
    inflight: HashSet<u32>,
    free: Vec<u32>,
    bg_spare: Vec<(u32, u32, u64)>,
    /// (pass, layer): no slot was to be had; the layers before this one do not look again in that pass.
    bg_dry: (u64, usize),
    staged: u64,
    landed: u64,
    queue_full: u64,
    /// The MTP head's experts take slots by use as the backbone's do, the host computing the absent ones
    /// (`CMF_QWEN_HEAD_HOST=1`).
    head_host: bool,
    /// Zero-copy experts (`CMF_QWEN_ZERO_COPY`, on by default with pinned experts): the host address of every
    /// expert outside the arena whose three matrices lie in the file as a slot does (0 otherwise), and, once its
    /// layer is pinned, the device's address for it. The address table then names them, so a route over all the
    /// experts runs on the lean path and the kernels read the missing ones over the bus: nothing waits for the host.
    zc: Vec<Vec<[u64; 3]>>,
    zc_dev: Vec<Vec<u64>>,
    /// The three device addresses {gate, up, down} of each zero-copy expert, `[layer][expert]`; a table entry
    /// names its triple with bit 63 set (`unit_parts` in the kernels).
    zc_dsc: Option<Buf>,
    zc_ready: Vec<bool>,
    /// Every backbone layer pinned and mapped: the route covers all experts through the table.
    zc_full: bool,
    /// Zero copy with swaps (`zc_swaps`): the picks of each backbone layer counted on the card (`zc_use`) and
    /// those read in place (`zc_miss`), `[layer][tbl_stride]` u32, read and cleared after a window; the misses'
    /// decaying score on the host.
    zc_use: Option<Buf>,
    zc_miss: Option<Buf>,
    zc_score: Vec<f32>,
    zc_round: u64,
    /// Every expert of every backbone layer is in the arena (`whole`), as of the arena's epoch `whole_at`.
    whole: bool,
    whole_at: u64,
    /// Host-computed expert rows, experts and milliseconds (`CMF_QWEN_CPU_EXPERTS`), since the last report.
    cpu_rows: u64,
    cpu_experts: u64,
    cpu_ms: f64,
    /// Frequency sketch for TinyLFU eviction (`CMF_QWEN_TINYLFU=1`).
    lfu: TinyLfu,
    lfu_on: bool,
    /// The host path's time since the last report, by phase: the launches from the layer before to the route,
    /// the wait for the picks, the units and their launches, the admissions, the rows' upload and the sum.
    host_ms: [f64; 5],
    host_layers: u64,
    /// The layer whose host path returned last, and when.
    host_at: Option<(usize, Instant)>,
    /// Where the host's share of a layer meets the card.
    host: HostScratch,
    shared: Option<Shared>,
    /// The host takes its part though it has no fast kernel ([`cpu_beside`]); set once the pins are chosen.
    beside: bool,
}

/// `CMF_QWEN_ZC_TRACE=<file>`: the picks of every round for a study of the arena's policy: u32 round, u32 count, then
/// (cell, picks) u32 pairs, a cell being `layer * stride + expert`.
fn zc_trace(round: u64, stride: usize, used: &[u32]) {
    static F: OnceLock<Option<Mutex<std::fs::File>>> = OnceLock::new();
    let Some(f) = F.get_or_init(|| std::env::var_os("CMF_QWEN_ZC_TRACE").and_then(|p| std::fs::File::create(p).ok()).map(Mutex::new)) else { return };
    let _ = stride;
    let mut out: Vec<u8> = Vec::new();
    let cells: Vec<(u32, u32)> = used.iter().enumerate().filter(|x| *x.1 > 0).map(|(i, &u)| (i as u32, u)).collect();
    for v in [round as u32, cells.len() as u32].into_iter().chain(cells.into_iter().flat_map(|(a, b)| [a, b])) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let _ = std::io::Write::write_all(&mut *f.lock().unwrap(), &out);
}

/// Copy the experts' file bytes `parts` into the slot-sized `dst` slices, on
/// several threads for a wave and on the copy pool's for a few.
fn copy_jobs(pool: Option<&CopyPool>, jobs: &mut [(&mut [u8], [&[u8]; 3])], sgu: usize) {
    let wave = jobs.len();
    let copy = |group: &mut [(&mut [u8], [&[u8]; 3])]| {
        for (dst, parts) in group.iter_mut() {
            // a part may be shorter than its place (NVFP4's padding)
            for (k, p) in parts.iter().enumerate() {
                dst[k * sgu..k * sgu + p.len()].copy_from_slice(p);
            }
        }
    };
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(24).min(wave.div_ceil(4));
    if threads <= 1 {
        let spans: Vec<(usize, usize, usize)> = jobs
            .iter_mut()
            .flat_map(|(dst, parts)| {
                let to = dst.as_mut_ptr() as usize;
                [0, 1, 2].map(|k| (to + k * sgu, parts[k].as_ptr() as usize, parts[k].len()))
            })
            .collect();
        if !pool.is_some_and(|p| p.run(&spans)) {
            copy(jobs);
        }
    } else {
        let per = wave.div_ceil(threads);
        std::thread::scope(|sc| {
            for group in jobs.chunks_mut(per) {
                sc.spawn(|| copy(group));
            }
        });
    }
}

impl Arena {
    /// The table of slot addresses, rebuilt if the arena changed since.
    fn refresh_table(&mut self, c: &Ctx) -> Res<()> {
        let zc_changed = self.zc_poll();
        if self.tbl_epoch == self.epoch && !zc_changed {
            return Ok(());
        }
        let mut host = vec![0u64; self.tbl_ne.len() * self.tbl_stride];
        for (li, &ne) in self.tbl_ne.iter().enumerate() {
            let mut held = 0usize;
            for e in 0..ne {
                if let Some(&s) = self.map.get(&(((li as u32) << 16) | e as u32)) {
                    host[li * self.tbl_stride + e] = self.buf.ptr + (s as usize * self.slot) as u64;
                    held += 1;
                } else if let Some(a) = self.zc_at(li, e) {
                    host[li * self.tbl_stride + e] = a;
                    held += 1;
                }
            }
            self.tbl_held[li] = held;
        }
        unsafe { cu::memcpy_htod_async(self.tbl.ptr, &host, c.stream) }.map_err(derr)?;
        self.tbl_epoch = self.epoch;
        if std::env::var_os("CMF_QWEN_PROF").is_some() && self.masked {
            let main = &self.tbl_held[..self.main_layers().min(self.tbl_held.len())];
            let (lo, hi) = (main.iter().min().copied().unwrap_or(0), main.iter().max().copied().unwrap_or(0));
            eprintln!(
                "qwen4 cuda: address table at epoch {}: experts held a layer {lo}..{hi} (layers with 10 or fewer: {})",
                self.epoch,
                main.iter().filter(|&&h| h <= 10).count()
            );
        }
        Ok(())
    }

    /// Map the experts of the layers pinned since the last call (their device addresses); true when any changed.
    fn zc_poll(&mut self) -> bool {
        let Some(pins) = self.pins.as_ref() else { return false };
        let mut changed = false;
        let (mut want, mut got, mut first_err) = (0usize, 0usize, None);
        for li in 0..self.zc.len() {
            if self.zc_ready[li] || !pins.ready.get(li).is_some_and(|f| f.load(Ordering::Acquire)) {
                continue;
            }
            let ne = self.zc[li].len();
            let mut triples = vec![0u64; ne * 3];
            for (e, parts) in self.zc[li].iter().enumerate() {
                if parts[0] == 0 || !pins.sel[li].get(e).copied().unwrap_or(false) {
                    continue;
                }
                want += 1;
                let mut ok = true;
                for (k, &a) in parts.iter().enumerate() {
                    let mut dp: cs::CUdeviceptr = 0;
                    // SAFETY: a host address inside a range registered with the driver (DEVICEMAP)
                    let rc = unsafe { cs::cuMemHostGetDevicePointer_v2(&mut dp, a as *mut c_void, 0) };
                    if rc == cs::cudaError_enum::CUDA_SUCCESS && dp != 0 {
                        triples[e * 3 + k] = dp;
                    } else {
                        ok = false;
                        if first_err.is_none() {
                            first_err = Some(rc);
                        }
                    }
                }
                if ok {
                    got += 1;
                } else {
                    triples[e * 3..e * 3 + 3].fill(0);
                }
            }
            if let Some(dsc) = self.zc_dsc.as_ref() {
                let at = dsc.ptr + (li * ne * 24) as u64;
                // SAFETY: the triples of layer li go to their rows of the descriptor buffer; the copy is synchronous
                if unsafe { super::htod(at, &triples) }.is_ok() {
                    for e in 0..ne {
                        if triples[e * 3] != 0 {
                            self.zc_dev[li][e] = (at + (e * 24) as u64) | (1u64 << 63);
                        }
                    }
                }
            }
            self.zc_ready[li] = true;
            changed = true;
        }
        if want > 0 && got < want {
            eprintln!("qwen4 cuda: zero copy: {got} of {want} experts mapped for the card (first error {first_err:?})");
        }
        if changed {
            let main = self.main_layers().min(self.zc_ready.len());
            // only a layer whose every expert is on the card or mapped makes a full route
            let full = main > 0
                && self.zc_ready[..main].iter().all(|&r| r)
                && (0..main).all(|li| {
                    (0..self.zc_dev[li].len()).all(|e| self.zc_dev[li][e] != 0 || self.map.contains_key(&(((li as u32) << 16) | e as u32)))
                });
            if full && !self.zc_full {
                eprintln!("qwen4 cuda: every expert outside the arena is mapped for the card: the route covers them all on the lean path");
            }
            self.zc_full = full;
        }
        changed
    }

    /// The table row of layer `li` as a device address, when the route may use it: the
    /// route is masked and the layer holds more than `topk` experts, or `force` (the MTP
    /// head, whose experts all stay), or the arena holds the whole backbone (the table is
    /// then every expert's slot: the route's mask lets every expert through). 0: no.
    fn tbl_ptr(&mut self, c: &Ctx, li: usize, topk: usize, force: bool) -> Res<u64> {
        if !self.zc.is_empty() && !self.zc_full {
            self.refresh_table(c)?;
        }
        let whole = li < self.main_layers() && whole_route() && self.whole();
        if li >= self.tbl_ne.len() || !(self.masked || force || self.zc_full || whole) {
            return Ok(0);
        }
        self.refresh_table(c)?;
        if !force && self.tbl_held[li] <= topk {
            return Ok(0);
        }
        Ok(self.tbl.ptr + (li * self.tbl_stride * 8) as u64)
    }

    /// With every expert outside the arena mapped for the card (zero copy), the slots of `order` without an
    /// admission: an arena slot, or the expert's descriptor (the card reads it from its pinned file pages). The
    /// arena then stays as the profile filled it. False when not in that mode or an expert is neither: then
    /// `admit_layer`, which rewrites every entry of `order`.
    fn resolve_layer(&mut self, li: usize, order: &[usize], slot_of: &mut [u64]) -> bool {
        if !self.zc_full {
            return false;
        }
        let pass = self.pass;
        for &e in order {
            match self.map.get(&(((li as u32) << 16) | e as u32)) {
                Some(&s) => {
                    self.last[s as usize] = pass;
                    slot_of[e] = self.buf.ptr + (s as usize * self.slot) as u64;
                }
                None => match self.zc_at(li, e) {
                    Some(a) => slot_of[e] = a,
                    None => return false,
                },
            }
        }
        true
    }

    /// Zero copy with swaps: read the picks the windows since the last call counted (`q4_zc_note`), mark the
    /// arena's experts they used as used now, add the misses to their decaying score, and swap up to
    /// `zc_swap_n` of the hottest misses into the arena (`admit_layer`: the coldest evictable slots go). The
    /// address table follows at the next pass's refresh.
    fn zc_adapt(&mut self, c: &Ctx, layers: &[Layer], d: &Dims, q: &QFuncs) -> Res<()> {
        let (Some(ub), Some(mb)) = (self.zc_use.as_ref(), self.zc_miss.as_ref()) else { return Ok(()) };
        self.zc_round += 1;
        if self.tier.is_some() {
            let (up, cells) = (ub.ptr, self.main_layers().min(layers.len()) * self.tbl_stride);
            self.tier_round(c, up, cells)?;
            if let Some(f) = tier_check_file().filter(|f| f.exists()) {
                let _ = std::fs::remove_file(f);
                self.tier_check(layers, d)?;
            }
            go!(c, q.zero, (blocks(cells), 1), 256; up, cells as u64);
            return Ok(());
        }
        if !self.zc_round.is_multiple_of(zc_every()) {
            return Ok(());
        }
        let (stride, main) = (self.tbl_stride, self.main_layers().min(layers.len()));
        let cells = main * stride;
        let (mut used, mut miss) = (vec![0u32; cells], vec![0u32; cells]);
        let (up, mp) = (ub.ptr, mb.ptr);
        unsafe {
            cu::memcpy_dtoh_async(&mut used, up, c.stream).map_err(derr)?;
            cu::memcpy_dtoh_async(&mut miss, mp, c.stream).map_err(derr)?;
        }
        c.sync()?;
        go!(c, q.zero, (blocks(cells), 1), 256; up, cells as u64);
        go!(c, q.zero, (blocks(cells), 1), 256; mp, cells as u64);
        // what the stagers have put on the card since the last round joins the arena (the table follows)
        self.land();
        let pass = self.pass;
        let mut cand: Vec<(f32, usize, usize)> = Vec::new();
        for li in 0..main {
            for e in 0..stride.min(d.ne) {
                let i = li * stride + e;
                if used[i] > 0
                    && let Some(&s) = self.map.get(&(((li as u32) << 16) | e as u32))
                {
                    self.last[s as usize] = pass;
                }
                let sc = &mut self.zc_score[i];
                *sc = *sc * 0.75 + miss[i] as f32;
                let key = ((li as u32) << 16) | e as u32;
                if *sc >= zc_min() && !self.map.contains_key(&key) && !self.inflight.contains(&key) {
                    cand.push((*sc, li, e));
                }
            }
        }
        // `CMF_QWEN_ZC_LOG=1`: a line a round (`CMF_QWEN_PROF` would take the graphs off)
        if std::env::var_os("CMF_QWEN_ZC_LOG").is_some() {
            let (u, m) = (used.iter().map(|&x| x as u64).sum::<u64>(), miss.iter().map(|&x| x as u64).sum::<u64>());
            eprintln!("qwen4 cuda: zero copy round {}: {m} of {u} picks read in place, {} candidates to swap in", self.zc_round, cand.len());
        }
        if cand.is_empty() {
            return Ok(());
        }
        cand.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        cand.truncate(zc_swap_n());
        cand.sort_unstable_by_key(|&(_, li, e)| (li, e));
        let mut slot_of = vec![0u64; d.ne];
        let mut i = 0;
        while i < cand.len() {
            let li = cand[i].1;
            let order: Vec<usize> = cand[i..].iter().take_while(|x| x.1 == li).map(|x| x.2).collect();
            i += order.len();
            // on the stagers' streams (a slot unused for `stage_age` passes, the expert read in place until it
            // lands), else on the main stream ahead of the next window
            if self.stagers.is_some() {
                self.admit_bg(li, &order, &layers[li].moe.experts, d)?;
            } else {
                self.admit_layer(li, &order, &layers[li].moe.experts, d, c, &mut slot_of)?;
            }
            for &e in &order {
                self.zc_score[li * stride + e] = 0.0;
            }
        }
        Ok(())
    }

    /// The picks of a prompt chunk of `n` tokens at layer `li`, by expert: they count as the passes of an answer that
    /// routes as the prompt does (three rows a pass) would leave them.
    fn tier_asked(&mut self, li: usize, lists: &[Vec<u32>], n: usize) {
        if self.tier.is_none() || li >= self.main_layers() || n == 0 {
            return;
        }
        let decay = tier_decay();
        let old = decay.powf(n as f32 / 3.0);
        let full = (1.0 - old) / (1.0 - decay);
        for (e, l) in lists.iter().enumerate() {
            let i = li * self.tbl_stride + e;
            if i < self.zc_score.len() {
                let share = 1.0 - (-3.0 * l.len() as f32 / n as f32).exp();
                self.zc_score[i] = self.zc_score[i] * old + share * full;
            }
        }
    }

    /// The host tier's copies that have finished: an expert come up joins the arena, one gone down has its host slot.
    /// The caller has waited for the main stream. `wait`: for all of them.
    fn tier_land(&mut self, wait: bool) -> Res<()> {
        let Some(t) = self.tier.as_mut() else { return Ok(()) };
        for h in std::mem::take(&mut t.settling) {
            t.twins.push_front(h);
        }
        if wait {
            self.tier_ship()?;
        }
        let Some(t) = self.tier.as_mut() else { return Ok(()) };
        if wait {
            for st in [t.up, t.down] {
                unsafe { cu::stream::synchronize(st) }.map_err(derr)?;
            }
        }
        let over = |ev: cs::CUevent| -> Res<bool> {
            match unsafe { cs::cuEventQuery(ev) }.result() {
                Ok(()) => Ok(true),
                Err(e) if e.0 == cs::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
                Err(e) => Err(derr(e)),
            }
        };
        while let Some(&(ev, _)) = t.downs.front() {
            if !over(ev)? {
                break;
            }
            let Some((ev, v)) = t.downs.pop_front() else { break };
            t.events.push(ev);
            for (key, h) in v {
                t.going.remove(&key);
                t.set(key, h);
                t.twins.push_back(h);
                t.moved[1] += 1;
            }
        }
        while let Some(&(ev, _)) = t.ups.front() {
            if !over(ev)? {
                break;
            }
            let Some((ev, v)) = t.ups.pop_front() else { break };
            t.events.push(ev);
            for (key, s) in v {
                self.inflight.remove(&key);
                if self.map.contains_key(&key) {
                    // it has landed inside a pass meanwhile
                    self.free.push(s);
                    if let Some(h) = t.of(key) {
                        t.twins.push_front(h);
                    }
                    continue;
                }
                let su = s as usize;
                (self.key[su], self.last[su], self.prot[su]) = (key, self.pass, false);
                self.map.insert(key, s);
                self.admitted += 1;
                self.epoch += 1;
                t.moved[0] += 1;
                if let Some(h) = t.of(key) {
                    t.twins.push_front(h);
                }
            }
        }
        Ok(())
    }

    /// The copies of the last round start. A pass is launched first: a card has one queue of copies each way, and the few
    /// bytes a pass or a drafter waits for stood behind hundreds of megabytes of experts.
    fn tier_ship(&mut self) -> Res<()> {
        let slot = self.slot;
        let Some(t) = self.tier.as_mut() else { return Ok(()) };
        let ups = std::mem::take(&mut t.ship_up);
        if !ups.is_empty() {
            for &(key, s) in &ups {
                let h = t.of(key).ok_or("qwen4 cuda: an expert on its way up without a host slot")?;
                unsafe { cu::memcpy_htod_async(self.buf.ptr + (s as usize * slot) as u64, t.bytes(h), t.up) }.map_err(derr)?;
            }
            let ev = t.event()?;
            unsafe { cu::event::record(ev, t.up) }.map_err(derr)?;
            t.ups.push_back((ev, ups));
        }
        let downs = std::mem::take(&mut t.ship_down);
        if !downs.is_empty() {
            for &(_, h, s) in &downs {
                // SAFETY: a host slot `take` has given out, this copy its only user until `tier_land` names its expert
                let dst = unsafe { std::slice::from_raw_parts_mut(t.ptr(h), t.slot) };
                unsafe { cu::memcpy_dtoh_async(dst, self.buf.ptr + (s as usize * slot) as u64, t.down) }.map_err(derr)?;
            }
            let ev = t.event()?;
            unsafe { cu::event::record(ev, t.down) }.map_err(derr)?;
            t.downs.push_back((ev, downs.into_iter().map(|(key, h, _)| (key, h)).collect()));
        }
        Ok(())
    }

    /// Between two passes, under the host tier. What the last pass did comes back: the picks an expert had (its count of
    /// uses decays by the pass), the experts that landed in the arena by themselves (`q4_tier_plan`, which has named them
    /// in the address table already). Then the hottest experts outside the arena start on their way up for colder ones
    /// (after a prompt: what it asked for, `tier_asked`), the coldest with a copy in the host tier make the next
    /// landing list, and the coldest without one start on their way down. An expert on its way is read where it was
    /// until its copy is through (`tier_land`, a later round).
    fn tier_round(&mut self, c: &Ctx, used_at: u64, cells: usize) -> Res<()> {
        let (pass, stride, slot) = (self.pass, self.tbl_stride, self.slot);
        let key_of = |cell: u32| ((cell / stride as u32) << 16) | (cell % stride as u32);
        // (those of a pass that never was)
        self.tier_ship()?;
        let (landed, past);
        let used: Vec<u32> = {
            self.tier_fetch(c, used_at, cells)?;
            (landed, past) = self.tier_collect(c)?;
            let Some(t) = self.tier.as_ref() else { return Ok(()) };
            // SAFETY: `tier_fetch` has seen that the block holds them; its copy is through (`tier_collect`), the next is a later round's
            unsafe { std::slice::from_raw_parts(t.pin.ptr.add(land_room(t.land_cap, t.at.len())) as *const u32, cells) }.to_vec()
        };
        zc_trace(self.zc_round, stride, &used);
        // (after the landed: one that was on its way up as well gives the second slot back)
        self.tier_land(false)?;
        let decay = tier_decay();
        for (i, h) in self.zc_score.iter_mut().enumerate().take(cells) {
            *h *= decay;
            if used[i] > 0 {
                *h += 1.0;
                if let Some(&s) = self.map.get(&key_of(i as u32)) {
                    self.last[s as usize] = pass;
                }
            }
        }
        let Some(t) = self.tier.as_mut() else { return Ok(()) };
        // the arena's coldest, those the last pass used left out
        let front = t.land_cap + tier_ahead();
        let mut old: Vec<(f32, u32)> = Vec::with_capacity(self.n);
        for s in 0..self.n {
            let key = self.key[s];
            if key == u32::MAX || self.prot[s] || (key >> 16) >= self.sticky_from {
                continue;
            }
            let i = (key >> 16) as usize * stride + (key & 0xffff) as usize;
            if used[i] == 0 {
                old.push((self.zc_score[i], s as u32));
            }
        }
        let by = |a: &(f32, u32), b: &(f32, u32)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
        if front < old.len() {
            old.select_nth_unstable_by(front, by);
            old.truncate(front);
        }
        old.sort_unstable_by(by);
        let clean: Vec<(f32, u32)> = old.iter().copied().filter(|&(_, s)| t.of(self.key[s as usize]).is_some()).collect();
        let mut clean = clean.into_iter().peekable();
        // up: hotter than what goes by a use at least, or the two would trade places every pass
        let least = old.first().map_or(0.0, |x| x.0) + 1.0;
        let mut cand: Vec<(f32, u32)> = Vec::new();
        for (i, &h) in self.zc_score.iter().enumerate().take(cells) {
            if h >= least {
                let key = key_of(i as u32);
                if !self.map.contains_key(&key) && !self.inflight.contains(&key) {
                    cand.push((h, key));
                }
            }
        }
        cand.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        cand.truncate(zc_swap_n().min(TIER_SHIP));
        let mut ups: Vec<(u32, u32)> = Vec::with_capacity(cand.len());
        for &(heat, key) in &cand {
            if t.of(key).is_none() {
                continue;
            }
            let s = if let Some(s) = self.free.pop() {
                s
            } else if self.used < self.n {
                self.used += 1;
                self.used as u32 - 1
            } else if let Some((_, s)) = clean.next_if(|v| v.0 + 1.0 <= heat) {
                self.map.remove(&self.key[s as usize]);
                self.evicted += 1;
                s
            } else {
                break;
            };
            self.key[s as usize] = u32::MAX;
            self.epoch += 1;
            self.inflight.insert(key);
            ups.push((key, s));
        }
        if std::env::var_os("CMF_QWEN_ZC_LOG").is_some() {
            eprintln!(
                "qwen4 cuda: host tier round {}: {landed} landed, {past} past the list, {} on their way up, {} down",
                self.zc_round,
                self.inflight.len(),
                t.going.len()
            );
        }
        t.ship_up = ups;
        // the landing list: empty slots, then the coldest that have a copy in the host tier, then the coldest of the others
        let mut land: Vec<(u32, u32, bool)> = std::mem::take(&mut t.land);
        let mut others = old.iter().filter(|&&(_, s)| {
            let key = self.key[s as usize];
            key != u32::MAX && t.of(key).is_none() && !t.going.contains(&key)
        });
        let mut trading: HashSet<u32> = HashSet::new();
        while land.len() < t.land_cap {
            if let Some(s) = self.free.pop() {
                land.push((s, NO_SLOT, false));
            } else if self.used < self.n {
                self.used += 1;
                land.push((self.used as u32 - 1, NO_SLOT, false));
            } else if let Some((_, s)) = clean.next() {
                land.push((s, self.key[s as usize], false));
            } else if tier_trades()
                && let Some(&(_, s)) = others.next()
            {
                trading.insert(s);
                land.push((s, self.key[s as usize], true));
            } else {
                break;
            }
        }
        t.land = land;
        if t.land_cap > 0 {
            let cap = t.land.len();
            let mut b: Vec<u32> = Vec::with_capacity(land_room(cap, t.at.len()) / 4);
            b.extend([0, cap as u32, 0, 0]);
            for &(s, _, _) in &t.land {
                let a = self.buf.ptr + (s as usize * slot) as u64;
                b.extend([a as u32, (a >> 32) as u32]);
            }
            for i in 0..cap {
                let old = t.land[i].1;
                let a = if old == NO_SLOT { 0 } else { t.dev(old) };
                if let Some(h) = t.of(old).filter(|_| old != NO_SLOT) {
                    t.keep[h as usize] = true;
                }
                b.extend([a as u32, (a >> 32) as u32]);
            }
            b.extend(t.land.iter().map(|&(_, old, _)| if old == NO_SLOT { u32::MAX } else { (old >> 16) * stride as u32 + (old & 0xffff) }));
            b.extend(std::iter::repeat_n(u32::MAX, cap));
            let mut busy = vec![0u32; t.at.len().div_ceil(32)];
            for &key in &self.inflight {
                let i = (key >> 16) as usize * stride + (key & 0xffff) as usize;
                if let Some(w) = busy.get_mut(i / 32) {
                    *w |= 1 << (i % 32);
                }
            }
            b.extend(busy);
            // SAFETY: the counts and the last list have been read out of the block; the next round writes it after a wait
            let pin = unsafe { std::slice::from_raw_parts_mut(t.pin.ptr as *mut u32, b.len()) };
            pin.copy_from_slice(&b);
            unsafe { cu::memcpy_htod_async(t.land_dev.ptr, &*pin, c.stream) }.map_err(derr)?;
        }
        for &(_, s) in &old {
            if t.ship_down.len() >= TIER_SHIP {
                break;
            }
            let key = self.key[s as usize];
            // (a slot taken above has no key; one that may trade places inside the pass is not to be read beside it)
            if key == u32::MAX || t.of(key).is_some() || t.going.contains(&key) || trading.contains(&s) {
                continue;
            }
            let Some(h) = t.take(&self.map) else { break };
            t.going.insert(key);
            t.ship_down.push((key, h, s));
        }
        Ok(())
    }

    /// The last pass's counts of uses and its landing list start on their way to the host, behind it on the main stream.
    fn tier_fetch(&mut self, c: &Ctx, used_at: u64, cells: usize) -> Res<()> {
        let Some(t) = self.tier.as_mut().filter(|t| t.fetched.is_none()) else { return Ok(()) };
        let at = land_room(t.land_cap, t.at.len());
        if t.pin.len < at + cells * 4 {
            return Err("qwen4 cuda: the landing list's block is too small".into());
        }
        // SAFETY: two parts of the block that nothing reads or writes before the event has been waited for
        let (l, b) = unsafe {
            (std::slice::from_raw_parts_mut(t.pin.ptr as *mut u32, land_bytes(t.land.len()) / 4), std::slice::from_raw_parts_mut(t.pin.ptr.add(at) as *mut u32, cells))
        };
        unsafe { cu::memcpy_dtoh_async(b, used_at, c.stream) }.map_err(derr)?;
        if !t.land.is_empty() {
            unsafe { cu::memcpy_dtoh_async(l, t.land_dev.ptr, c.stream) }.map_err(derr)?;
        }
        let ev = t.event()?;
        unsafe { cu::event::record(ev, c.stream) }.map_err(derr)?;
        t.fetched = Some(ev);
        Ok(())
    }

    /// Before the block drafter starts: what the last pass did is on its way to the host. `true`: `adapt_early` may follow as
    /// soon as the drafter runs, and the processor's part of the change between two passes takes no time of its own.
    fn adapt_soon(&mut self, c: &Ctx, layers: usize) -> Res<bool> {
        if !tier_early() || !self.zc_full || self.adapted || self.tier.is_none() || tier_check_file().is_some_and(|f| f.exists()) {
            return Ok(false);
        }
        let Some(up) = self.zc_use.as_ref().map(|u| u.ptr) else { return Ok(false) };
        self.tier_fetch(c, up, self.main_layers().min(layers) * self.tbl_stride)?;
        Ok(true)
    }

    /// `zc_adapt` and the address table while the drafter runs, which reads no expert; the pass to come finds them done.
    fn adapt_early(&mut self, c: &Ctx, layers: usize, q: &QFuncs) -> Res<()> {
        let Some(up) = self.zc_use.as_ref().map(|u| u.ptr) else { return Ok(()) };
        let cells = self.main_layers().min(layers) * self.tbl_stride;
        self.zc_round += 1;
        self.tier_round(c, up, cells)?;
        go!(c, q.zero, (blocks(cells), 1), 256; up, cells as u64);
        self.adapted = true;
        self.refresh_table(c)
    }

    /// Wait for the last pass and take over what it landed: its experts have the slots of the list they
    /// took, whose old ones are in the host tier alone; the list is used up. Returns the landed and the misses past it.
    fn tier_collect(&mut self, c: &Ctx) -> Res<(u64, u64)> {
        let Some(t) = self.tier.as_mut() else { return Ok((0, 0)) };
        let list = std::mem::take(&mut t.land);
        // SAFETY: the head of the block is the list's; its copy is waited for before it is read
        let l = unsafe { std::slice::from_raw_parts_mut(t.pin.ptr as *mut u32, land_bytes(list.len()) / 4) };
        if let Some(ev) = t.fetched.take() {
            unsafe { cs::cuEventSynchronize(ev) }.result().map_err(derr)?;
            t.events.push(ev);
        } else {
            if !list.is_empty() {
                unsafe { cu::memcpy_dtoh_async(&mut *l, t.land_dev.ptr, c.stream) }.map_err(derr)?;
            }
            c.sync()?;
        }
        if list.is_empty() {
            return Ok((0, 0));
        }
        let stride = self.tbl_stride as u32;
        for &(_, old, trade) in &list {
            if old != NO_SLOT
                && !trade
                && let Some(h) = t.of(old)
            {
                t.keep[h as usize] = false;
            }
        }
        let (head, mut landed) = (l[0] as u64, 0u64);
        for (&(s, old, trade), &cell) in list.iter().zip(&l[(16 + 20 * list.len()) / 4..]) {
            if cell == u32::MAX {
                if old == NO_SLOT {
                    self.free.push(s);
                }
                continue;
            }
            let key = ((cell / stride) << 16) | (cell % stride);
            if old != NO_SLOT {
                self.map.remove(&old);
                self.evicted += 1;
            }
            (self.key[s as usize], self.last[s as usize], self.prot[s as usize]) = (key, self.pass, false);
            self.map.insert(key, s);
            self.admitted += 1;
            landed += 1;
            if trade {
                // the old one has the host slot of the one that landed (`q4_tier_copy`)
                if let Some(h) = t.of(key) {
                    let i = t.idx(key);
                    t.at[i] = NO_SLOT;
                    t.set(old, h);
                }
                t.moved[1] += 1;
                continue;
            }
            // (one on its way up as well still has that copy reading its host slot: `tier_land` gives the slot out)
            if let Some(h) = t.of(key).filter(|_| !self.inflight.contains(&key)) {
                t.twins.push_front(h);
            }
        }
        let past = head.saturating_sub(list.len() as u64);
        t.moved[2] += landed;
        t.moved[3] += past;
        Ok((landed, past))
    }

    /// The landing list is void: slots of it are about to go or to change hands.
    fn tier_unland(&mut self, c: &Ctx) -> Res<()> {
        // (the next pass puts the arena in order again)
        self.adapted = false;
        if self.tier.as_ref().is_none_or(|t| t.land.is_empty() && t.fetched.is_none()) {
            return Ok(());
        }
        self.tier_collect(c)?;
        c.sync()?;
        let Some(t) = self.tier.as_ref() else { return Ok(()) };
        // a list with no slot in it
        unsafe { cu::memset_d8_async(t.land_dev.ptr, 0, 16, c.stream) }.map_err(derr)
    }

    /// `CMF_QWEN_TIER_CHECK`: every expert of the arena and of the host tier against the file's bytes.
    fn tier_check(&self, layers: &[Layer], d: &Dims) -> Res<()> {
        let Some(t) = self.tier.as_ref() else { return Ok(()) };
        let offs = [0usize, d.sgu, 2 * d.sgu];
        let same = |key: u32, b: &[u8]| -> Res<bool> {
            let parts = expert_parts(&layers[(key >> 16) as usize].moe.experts[(key & 0xffff) as usize], d)?;
            Ok(parts.iter().zip(offs).all(|(p, o)| b[o..o + p.len()] == **p))
        };
        let (mut arena, mut host, mut bad) = (0, 0, Vec::new());
        let mut b = vec![0u8; self.slot];
        for (&key, &s) in self.map.iter().filter(|(k, _)| ((**k >> 16) as usize) < layers.len()) {
            unsafe { cu::memcpy_dtoh_sync(&mut b, self.buf.ptr + (s as usize * self.slot) as u64) }.map_err(derr)?;
            arena += 1;
            if !same(key, &b)? {
                bad.push(("arena", key >> 16, key & 0xffff));
            }
        }
        for (h, &key) in t.key.iter().enumerate().filter(|(h, k)| **k != NO_SLOT && t.of(**k) == Some(*h as u32)) {
            host += 1;
            if !same(key, t.bytes(h as u32))? {
                bad.push(("host", key >> 16, key & 0xffff));
            }
        }
        let missing = (0..layers.len() as u32).flat_map(|l| (0..d.ne as u32).map(move |e| (l << 16) | e)).filter(|k| !self.map.contains_key(k) && t.of(*k).is_none() && !self.inflight.contains(k)).count();
        eprintln!("qwen4 cuda: tier check after {} passes: {arena} experts in the arena, {host} in the host tier, {missing} nowhere, {} differ from the file {:?}", self.zc_round, bad.len(), &bad[..bad.len().min(8)]);
        Ok(())
    }

    /// The kernels that bring a layer's missed experts up inside the pass: (the list, the layer's copies), when the
    /// tier has a list.
    fn tier_landing(&self) -> Option<(u64, u64)> {
        self.tier.as_ref().filter(|t| t.land_cap > 0).map(|t| (t.land_dev.ptr, t.jobs.ptr))
    }

    /// The arena's slots from `from` on are about to go: their experts get host slots of their own first. The main
    /// stream has been waited for. When the RAM has no room the route falls back to admissions from the file.
    fn tier_vacate(&mut self, c: &Ctx, from: usize) -> Res<()> {
        if self.tier.is_none() {
            return Ok(());
        }
        self.tier_unland(c)?;
        self.tier_land(true)?;
        let Some(t) = self.tier.as_mut() else { return Ok(()) };
        for s in from..self.n {
            let key = self.key[s];
            if key == u32::MAX || (key >> 16) >= self.sticky_from {
                continue;
            }
            if t.of(key).is_some() {
                // from here on the host slot is its only one: `take` must not count it as a twin
                self.map.remove(&key);
                self.key[s] = u32::MAX;
                self.evicted += 1;
                continue;
            }
            // new slots before the last of those whose experts the arena holds as well: with none of these left no miss finds a
            // place. Not sooner: the RAM they would take holds the file's n-gram table (RTX PRO 4000 with 31 GB, `q8_2f`: 4 GB
            // more here cost a third of the decode speed after a long prompt)
            let grown = if t.free.is_empty() && t.twins.len() < t.ne { t.more(c) } else { Ok(()) };
            let Some(h) = t.take(&self.map) else {
                if self.zc_full {
                    eprintln!("{}: the experts that leave the arena are read from the file from now on", grown.err().unwrap_or_default());
                }
                self.zc_full = false;
                break;
            };
            // SAFETY: as in `tier_round`; the stream is waited for below
            let dst = unsafe { std::slice::from_raw_parts_mut(t.ptr(h), t.slot) };
            unsafe { cu::memcpy_dtoh_async(dst, self.buf.ptr + (s * self.slot) as u64, t.down) }.map_err(derr)?;
            t.set(key, h);
            self.map.remove(&key);
            self.key[s] = u32::MAX;
            self.evicted += 1;
        }
        self.epoch += 1;
        unsafe { cu::stream::synchronize(t.down) }.map_err(derr)
    }

    /// Before a prompt, whose layers may each miss as many experts as they have: `least` slots of the arena can be had, empty
    /// ones or ones of experts with a copy in the host tier; the coldest get theirs now. Without them a miss is read in place,
    /// again for every part of the prompt. The main stream has been waited for.
    fn tier_ready(&mut self, c: &Ctx, least: usize) -> Res<usize> {
        if self.tier.is_none() {
            return Ok(0);
        }
        self.tier_unland(c)?;
        self.tier_land(true)?;
        let (main, stride) = (self.main_layers(), self.tbl_stride);
        let empty = self.free.len() + (self.n - self.used.min(self.n));
        let Some(t) = self.tier.as_mut() else { return Ok(0) };
        let (mut there, mut cold) = (empty, Vec::new());
        for (&key, &s) in &self.map {
            let li = (key >> 16) as usize;
            if li >= main || key >> 16 >= self.sticky_from {
                continue;
            }
            if t.of(key).is_some() {
                there += 1;
            } else {
                cold.push((self.zc_score.get(li * stride + (key & 0xffff) as usize).copied().unwrap_or(0.0), key, s));
            }
        }
        let need = least.min(self.n / 2).saturating_sub(there).min(cold.len());
        if need == 0 {
            return Ok(0);
        }
        cold.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for &(_, key, s) in &cold[..need] {
            if t.free.is_empty() && t.more(c).is_err() {
                break;
            }
            let Some(h) = t.free.pop() else { break };
            // SAFETY: a free slot of page-locked memory, this copy its only user; the stream is waited for below
            let dst = unsafe { std::slice::from_raw_parts_mut(t.ptr(h), t.slot) };
            unsafe { cu::memcpy_dtoh_async(dst, self.buf.ptr + (s as usize * self.slot) as u64, t.down) }.map_err(derr)?;
            t.set(key, h);
            t.twins.push_back(h);
        }
        unsafe { cu::stream::synchronize(t.down) }.map_err(derr)?;
        Ok(need)
    }

    /// An elastic arena gives the card back at least `want` bytes (whole chunks) from its last slots, whose
    /// experts leave it; it keeps a layer's experts at the least. Returns the bytes given back.
    fn shrink(&mut self, c: &Ctx, want: u64) -> Res<u64> {
        let Some(vm) = self.buf.vm.as_ref() else { return Ok(0) };
        let (before, chunk) = (vm.mapped(), vm.chunk);
        let keep = before.saturating_sub((want as usize).next_multiple_of(chunk));
        let floor = self.hist_ne.max(256).min(self.n);
        let new_n = (keep / self.slot).clamp(floor, self.n);
        if new_n == self.n {
            return Ok(0);
        }
        // nothing on the stream may still read or fill the slots that go
        c.sync()?;
        self.land();
        self.tier_vacate(c, new_n)?;
        if !self.inflight.is_empty() {
            return Ok(0);
        }
        for s in new_n..self.n {
            let key = self.key[s];
            if key != u32::MAX {
                self.map.remove(&key);
                self.evicted += 1;
            }
        }
        self.key.truncate(new_n);
        self.last.truncate(new_n);
        self.prot.truncate(new_n);
        self.free.retain(|&s| (s as usize) < new_n);
        self.spare.retain(|&(s, _, _)| (s as usize) < new_n);
        self.bg_spare.retain(|&(s, _, _)| (s as usize) < new_n);
        self.used = self.used.min(new_n);
        self.n = new_n;
        self.epoch += 1;
        let vm = self.buf.vm.as_mut().ok_or("qwen4 cuda: the elastic arena lost its range")?;
        vm.unmap_to(new_n * self.slot);
        Ok(before.saturating_sub(vm.mapped()) as u64)
    }

    /// Temporarily borrow the last `k` mapped slots of the arena for scratch buffers (evicting any experts stored there),
    /// returning the device base pointer of the borrowed region. Must be paired with [`Arena::return_tail`].
    fn borrow_tail(&mut self, c: &Ctx, k: usize) -> Res<u64> {
        if k == 0 {
            return Ok(self.buf.ptr);
        }
        if self.n < k + 512 {
            return Err("qwen4 cuda: arena too small to borrow prompt tail".into());
        }
        c.sync()?;
        self.land();
        let new_n = self.n - k;
        self.tier_vacate(c, new_n)?;
        if !self.inflight.is_empty() {
            return Err("qwen4 cuda: inflight stagers while borrowing arena tail".into());
        }
        for s in new_n..self.n {
            let key = self.key[s];
            if key != u32::MAX {
                self.map.remove(&key);
                self.key[s] = u32::MAX;
                self.evicted += 1;
            }
            self.prot[s] = false;
        }
        self.free.retain(|&s| (s as usize) < new_n);
        self.spare.retain(|&(s, _, _)| (s as usize) < new_n);
        self.bg_spare.retain(|&(s, _, _)| (s as usize) < new_n);
        self.used = self.used.min(new_n);
        self.n = new_n;
        self.epoch += 1;
        Ok(self.buf.ptr + (new_n * self.slot) as u64)
    }

    /// Return the `k` borrowed slots at the end of the arena back to the free expert pool.
    fn return_tail(&mut self, c: &Ctx, k: usize) -> Res<()> {
        if k == 0 {
            return Ok(());
        }
        c.sync()?;
        self.land();
        let old_n = self.n;
        let new_n = old_n + k;
        for s in old_n..new_n {
            self.key[s] = u32::MAX;
            self.last[s] = 0;
            self.prot[s] = false;
        }
        self.n = new_n;
        self.epoch += 1;
        Ok(())
    }

    /// An elastic arena maps its slots back up to the count it was made with, as far as the card has room beside
    /// `ELASTIC_RESERVE`; they come back empty. Returns the bytes taken.
    fn regrow(&mut self) -> u64 {
        let Some(vm) = self.buf.vm.as_mut() else { return 0 };
        if self.n >= self.n0 {
            return 0;
        }
        let before = vm.mapped();
        let room = super::mem_free().unwrap_or(0).saturating_sub(elastic_reserve()) as usize;
        let target = (self.n0 * self.slot).min(before + room / vm.chunk * vm.chunk);
        // a chunk the card refuses ends the growth where it stands
        let _ = vm.map_to(target);
        let new_n = (vm.mapped() / self.slot).min(self.n0);
        if new_n > self.n {
            // the slots from the old count on are empty: `used` hands them out
            self.key.resize(new_n, u32::MAX);
            self.last.resize(new_n, 0);
            self.prot.resize(new_n, false);
            self.n = new_n;
            self.epoch += 1;
        }
        vm.mapped().saturating_sub(before) as u64
    }

    /// The slot of expert `e` of layer `li` when the arena holds it (marked used this pass); None: a miss.
    fn hit(&mut self, li: usize, e: usize) -> Option<u64> {
        let key = ((li as u32) << 16) | e as u32;
        if self.lfu_on {
            self.lfu.add(key);
        }
        let &s = self.map.get(&key)?;
        self.last[s as usize] = self.pass;
        Some(self.buf.ptr + (s as usize * self.slot) as u64)
    }

    /// The address the kernels read an expert outside the arena at, in place: in the host tier or its pinned file pages.
    fn zc_at(&self, li: usize, e: usize) -> Option<u64> {
        let a = match &self.tier {
            Some(t) if li < self.main_layers() => t.dev(((li as u32) << 16) | e as u32),
            Some(_) => 0,
            None => self.zc_dev.get(li).and_then(|v| v.get(e)).copied().unwrap_or(0),
        };
        (a != 0).then_some(a)
    }

    /// Whether the arena may give up the expert in a slot (`key`): always, unless the route covers every expert
    /// through zero copy, which holds only while each evicted expert stays mapped for the card.
    fn evictable(&self, key: u32) -> bool {
        if !self.zc_full {
            return true;
        }
        self.zc_at((key >> 16) as usize, (key & 0xffff) as usize).is_some()
    }

    /// Layers of the backbone (the rows before the MTP head's).
    fn main_layers(&self) -> usize {
        self.hist.len() / self.hist_ne.max(1)
    }

    /// Whether every expert of every backbone layer is in the arena: nothing a route of the backbone picks
    /// can miss, so no layer waits for the host to admit or to mask. Counted again only when the arena's
    /// contents changed (a held backbone stops changing them).
    fn whole(&mut self) -> bool {
        if self.whole_at != self.epoch {
            self.whole = self.holds_main();
            self.whole_at = self.epoch;
        }
        self.whole
    }

    /// `whole`, counted now.
    fn holds_main(&self) -> bool {
        let main = self.main_layers();
        let need = main * self.hist_ne;
        hold_all() && need > 0 && self.map.len() >= need && self.map.keys().filter(|&&k| ((k >> 16) as usize) < main).count() == need
    }

    /// Count the picks of a layer's step.
    fn note(&mut self, li: usize, picks: &[i32]) {
        if !self.hist_on || (li + 1) * self.hist_ne > self.hist.len() {
            return;
        }
        let row = &mut self.hist[li * self.hist_ne..(li + 1) * self.hist_ne];
        for &e in picks {
            if e >= 0 && (e as usize) < row.len() {
                row[e as usize] += 1;
                if self.lfu_on {
                    self.lfu.add(((li as u32) << 16) | e as u32);
                }
            }
        }
    }

    /// The experts the stagers have put on the card join the arena. One the main stream admitted meanwhile
    /// keeps its slot, and the copy's slot goes back to the free ones.
    fn land(&mut self) {
        let Some(st) = &self.stagers else { return };
        if self.inflight.is_empty() {
            return;
        }
        let done = std::mem::take(&mut *st.sh.done.lock().unwrap());
        if done.is_empty() {
            return;
        }
        for (key, s, ok) in done {
            self.inflight.remove(&key);
            let su = s as usize;
            if ok && !self.map.contains_key(&key) {
                self.key[su] = key;
                self.last[su] = self.pass;
                self.prot[su] = false;
                self.map.insert(key, s);
                self.admitted += 1;
                self.landed += 1;
            } else {
                self.free.push(s);
            }
        }
        self.epoch += 1;
    }

    /// A slot for an expert on its way in at layer `li`: a free one, else the slot of the expert unused the
    /// longest among those that sat out `min_age` visits of their layer. Its expert leaves the arena at once;
    /// the slot holds no key until the copy lands. None: the windows use every slot.
    fn victim(&mut self, li: usize, min_age: u64) -> Option<u32> {
        if let Some(s) = self.free.pop() {
            return Some(s);
        }
        if self.used < self.n {
            self.used += 1;
            return Some(self.used as u32 - 1);
        }
        while let Some((s, key, last)) = self.bg_spare.pop() {
            let su = s as usize;
            if self.key[su] == key && self.last[su] == last && !self.prot[su] && self.evictable(key) {
                self.map.remove(&key);
                self.key[su] = u32::MAX;
                self.evicted += 1;
                self.epoch += 1;
                return Some(s);
            }
        }
        let pass = self.pass;
        if self.bg_dry.0 == pass && li < self.bg_dry.1 {
            return None;
        }
        let (nl, lu) = (self.nl, li as u64);
        let mut cand: Vec<(u64, u32)> = Vec::new();
        for s in 0..self.n {
            let key = self.key[s];
            if key == u32::MAX || self.prot[s] || (key >> 16) >= self.sticky_from || !self.evictable(key) {
                continue;
            }
            let (j, lp) = ((key >> 16) as u64, self.last[s]);
            // passes the expert went unused when its layer came up: one this pass has used (a queued kernel
            // may still read it) counts none
            let age = if j <= lu { pass - lp } else { (pass - lp).saturating_sub(1) };
            if age < min_age {
                continue;
            }
            let dist = if j > lu { j - lu } else { nl - lu + j };
            let raw_sc = age * nl + dist;
            let sc = if self.lfu_on { (raw_sc << 4) / (self.lfu.est(key) as u64 + 1) } else { raw_sc };
            cand.push((sc, s as u32));
        }
        if cand.is_empty() {
            self.bg_dry = (pass, li + 4);
            return None;
        }
        let take = (1 + SPARE).min(cand.len());
        if take < cand.len() {
            cand.select_nth_unstable_by(take - 1, |a, b| b.cmp(a));
        }
        cand.truncate(take);
        cand.sort_unstable_by(|a, b| b.cmp(a));
        self.bg_spare.clear();
        for &(_, t) in cand[1..].iter().rev() {
            self.bg_spare.push((t, self.key[t as usize], self.last[t as usize]));
        }
        let su = cand[0].1 as usize;
        self.map.remove(&self.key[su]);
        self.key[su] = u32::MAX;
        self.evicted += 1;
        self.epoch += 1;
        Some(cand[0].1)
    }

    /// Hand the layer's experts `order` to the stagers, each with the slot it will land in.
    fn admit_bg(&mut self, li: usize, order: &[usize], experts: &[DenseFfn], d: &Dims) -> Res<()> {
        let Some(cap) = self.stagers.as_ref().map(|s| s.cap) else { return Ok(()) };
        let min_age = stage_age();
        let mut jobs: Vec<StageJob> = Vec::new();
        for &e in order {
            if self.inflight.len() >= cap {
                self.queue_full += 1;
                break;
            }
            let key = ((li as u32) << 16) | e as u32;
            if self.inflight.contains(&key) || self.map.contains_key(&key) {
                continue;
            }
            let Some(f) = experts.get(e) else { continue };
            let parts = expert_parts(f, d)?;
            let direct = self.pins.as_ref().is_some_and(|p| p.has(li, e));
            let Some(s) = self.victim(li, min_age) else { break };
            self.inflight.insert(key);
            self.staged += 1;
            jobs.push(StageJob { key, slot: s, dst: self.buf.ptr + (s as usize * self.slot) as u64, parts: parts.map(|p| (p.as_ptr() as usize, p.len())), direct });
        }
        if jobs.is_empty() {
            return Ok(());
        }
        let Some(st) = &self.stagers else { return Ok(()) };
        let many = jobs.len() > 1;
        st.sh.q.lock().unwrap().extend(jobs);
        if many {
            st.sh.cv.notify_all();
        } else {
            st.sh.cv.notify_one();
        }
        Ok(())
    }

    /// With the host computing the misses: the hottest of the layer's misses `miss`, up to the budget of
    /// `admit_policy`, go into the arena for the windows to come, in place of the experts unused the longest.
    /// The stagers carry them on streams of their own (`admit_bg`). Without the stagers the copies ride the
    /// main stream behind the layer's queued kernels while the host computes this window's rows, so only
    /// experts whose file pages are pinned are taken: one of them costs this thread three calls.
    fn admit_hot(&mut self, li: usize, miss: &[usize], experts: &[DenseFfn], d: &Dims, c: &Ctx) -> Res<()> {
        let (budget, least, decay) = admit_policy();
        let ne = self.hist_ne;
        let main = self.main_layers();
        // the heat's rows: the backbone's layers, then the MTP head's
        let (off, lne) = if li < main {
            (li * ne, ne)
        } else if li == main {
            (main * ne, self.tbl_ne.get(li).copied().unwrap_or(0))
        } else {
            return Ok(());
        };
        if budget == 0 || self.zc_full || off + lne > self.heat.len() {
            return Ok(());
        }
        let mut cand: Vec<(f32, usize)> = Vec::with_capacity(miss.len());
        for &e in miss.iter().filter(|&&e| e < lne) {
            let h = self.warm(off + e, decay);
            if h >= least {
                cand.push((h, e));
            }
        }
        // the head's experts stay; what is left has to outnumber a layer's picks by far
        let sticky = if self.sticky_from == u32::MAX { 0 } else { self.tbl_ne.get(main).copied().unwrap_or(0) };
        if cand.is_empty() || self.n < sticky + 4 * ne.min(64) + budget {
            return Ok(());
        }
        cand.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        if self.stagers.is_some() {
            let order: Vec<usize> = cand.iter().take(budget).map(|&(_, e)| e).collect();
            return self.admit_bg(li, &order, experts, d);
        }
        let mut order: Vec<usize> = Vec::with_capacity(budget);
        for &(_, e) in &cand {
            if order.len() == budget {
                break;
            }
            if self.pins.as_ref().is_some_and(|p| p.has(li, e)) {
                order.push(e);
            } else {
                self.unpinned += 1;
            }
        }
        if order.is_empty() {
            return Ok(());
        }
        let mut slot_of = vec![0u64; lne];
        self.admit_layer(li, &order, experts, d, c, &mut slot_of)
    }

    /// Another window has picked the expert: its heat, at `i` of all.
    fn warm(&mut self, i: usize, decay: f32) -> f32 {
        let idle = self.pass.saturating_sub(self.heat_at[i]).min(512) as i32;
        let h = self.heat[i] * decay.powi(idle) + 1.0;
        (self.heat[i], self.heat_at[i]) = (h, self.pass);
        h
    }

    /// Whether the layer's misses are shared between the host and the bus.
    fn shares(&self, li: usize) -> bool {
        let sticky = if self.sticky_from == u32::MAX { 0 } else { self.tbl_ne.get(self.main_layers()).copied().unwrap_or(0) };
        self.shared.is_some() && li < self.main_layers() && !self.zc_full && (li + 1) * self.hist_ne <= self.heat.len() && self.n >= sticky + 5 * self.hist_ne.min(64)
    }

    /// Of a layer's misses, in `rows` rows each, those the bus brings for this very step: they leave `miss`, the host
    /// computes the others meanwhile. The bus takes those picked most lately, which the next windows ask for again.
    fn by_bus(&mut self, li: usize, miss: &mut Vec<usize>, rows: impl Fn(usize) -> usize) -> Vec<usize> {
        if miss.is_empty() || !self.shares(li) {
            return Vec::new();
        }
        let (ne, decay) = (self.hist_ne, admit_policy().2);
        let mut by_heat: Vec<(bool, f32, usize)> = miss.iter().map(|&e| (self.pins.as_ref().is_some_and(|p| p.has(li, e)), 0.0, e)).collect();
        for m in &mut by_heat {
            m.1 = self.warm(li * ne + m.2, decay);
        }
        // the host's come first: those without page-locked bytes, then the coldest
        by_heat.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let Some(sh) = &mut self.shared else { return Vec::new() };
        sh.learn();
        let most = by_heat.iter().filter(|m| m.0).count();
        let of: Vec<usize> = by_heat.iter().map(|m| rows(m.2)).collect();
        let host = sh.pace.share(&of, most, 0.0);
        sh.pace.idle(host == 0, host == of.len() && most > 0);
        *miss = by_heat[..host].iter().map(|m| m.2).collect();
        by_heat[host..].iter().map(|m| m.2).collect()
    }

    /// The experts `order` over the bus on a stream of its own, for this very step.
    fn send(&mut self, li: usize, order: &[usize], experts: &[DenseFfn], d: &Dims, c: &Ctx, slot_of: &mut [u64]) -> Res<()> {
        let Some(sh) = &self.shared else { return Ok(()) };
        let (stream, clock) = (sh.stream, (sh.timed == 0).then_some(sh.clock));
        if let Some([t0, _]) = clock {
            unsafe { cu::event::record(t0, stream) }.map_err(derr)?;
        }
        self.admit_layer_on(li, order, experts, d, c, stream, slot_of)?;
        if let Some([_, t1]) = clock {
            unsafe { cu::event::record(t1, stream) }.map_err(derr)?;
        }
        if let Some(sh) = &mut self.shared {
            if clock.is_some() {
                sh.timed = order.len();
            }
            sh.count[0] += order.len() as u64;
        }
        Ok(())
    }

    /// Whether the host takes its part of the layer's misses though it has no fast kernel ([`cpu_beside`]): not
    /// while the layer's experts wait for their page locks, nor under a masked route, which has no misses.
    fn beside(&self, li: usize) -> bool {
        self.beside && !self.masked && self.shares(li) && self.pins.as_ref().is_some_and(|p| p.ready.get(li).is_some_and(|f| f.load(Ordering::Acquire)))
    }

    /// The experts of layer `li` that `n` rows will pick with a chance of nine in ten or better, by the uses counted so far
    /// (`zc_score`: the share of the windows of three rows that used one). Whole layers are too much even for
    /// a long prompt: 5 800 tokens picked 3 150 of the 4 350 experts outside the arena.
    fn likely(&self, li: usize, n: usize) -> Vec<usize> {
        if self.tier.is_none() || li >= self.main_layers() {
            return Vec::new();
        }
        let (at, full) = (li * self.tbl_stride, 1.0 / (1.0 - tier_decay()));
        let Some(row) = self.zc_score.get(at..at + self.hist_ne.min(self.tbl_stride)) else { return Vec::new() };
        // 1 - (1 - share) ^ (n / 3) >= 0.9
        let least = 1.0 - 0.1f32.powf(3.0 / n as f32);
        (0..row.len()).filter(|&e| row[e] / full >= least).collect()
    }

    /// Whether every expert of `miss` can come up by itself, without the staging: from pinned file pages or the host tier.
    fn all_pinned(&self, li: usize, miss: &[usize]) -> bool {
        self.pins.as_ref().is_some_and(|p| miss.iter().all(|&e| p.has(li, e)))
            || self.tier.as_ref().is_some_and(|t| miss.iter().all(|&e| t.of(((li as u32) << 16) | e as u32).is_some()))
    }

    fn admit_layer(&mut self, li: usize, order: &[usize], experts: &[DenseFfn], d: &Dims, c: &Ctx, slot_of: &mut [u64]) -> Res<()> {
        self.admit_layer_on(li, order, experts, d, c, c.stream, slot_of)
    }

    /// The picks of layer `li` in a chunk of a prompt, by expert: those of the layers it is through with leave first, the least
    /// picked before the others (`CMF_QWEN_PROMPT_LEAVE=0`: by their last use, as in an answer).
    fn asked_by(&mut self, li: usize, lists: &[Vec<u32>]) {
        static ON: OnceLock<bool> = OnceLock::new();
        if !self.once || !*ON.get_or_init(|| env_default_on("CMF_QWEN_PROMPT_LEAVE")) {
            return;
        }
        let (each, pass) = (lists.len(), self.pass);
        let (counts, at, ne) = &mut self.asked;
        if *at != pass || *ne != each {
            counts.clear();
            (*at, *ne) = (pass, each);
        }
        if counts.len() < (li + 1) * each {
            counts.resize((li + 1) * each, 0);
        }
        for (c, l) in counts[li * each..].iter_mut().zip(lists) {
            *c = l.len() as u32;
        }
    }

    /// The slots of the layer's experts `order` into `slot_of`, uploading the
    /// absent ones. Pinned transfers go on `stream` so callers can overlap DMA with compute.
    fn admit_layer_on(&mut self, li: usize, order: &[usize], experts: &[DenseFfn], d: &Dims, c: &Ctx, stream: cs::CUstream, slot_of: &mut [u64]) -> Res<()> {
        let (pass, slot) = (self.pass, self.slot);
        let mut miss: Vec<usize> = Vec::new();
        for &e in order {
            match self.map.get(&(((li as u32) << 16) | e as u32)) {
                Some(&s) => {
                    self.last[s as usize] = pass;
                    slot_of[e] = self.buf.ptr + (s as usize * slot) as u64;
                }
                None => miss.push(e),
            }
        }
        if miss.is_empty() {
            return Ok(());
        }
        self.tier_unland(c)?;
        self.epoch += 1;
        let mut slots: Vec<u32> = Vec::with_capacity(miss.len());
        // the slots the background admissions gave back
        while slots.len() < miss.len() {
            let Some(s) = self.free.pop() else { break };
            slots.push(s);
        }
        while slots.len() < miss.len() && self.used < self.n {
            slots.push(self.used as u32);
            self.used += 1;
        }
        let mut need = miss.len() - slots.len();
        while need > 0 {
            let Some((s, key, last)) = self.spare.pop() else { break };
            // (a looped stack comes to a layer again within a pass: what it has just found there stays)
            let here = (key >> 16) as usize == li && last == pass;
            if here || self.key[s as usize] != key || self.last[s as usize] != last || !self.evictable(key) {
                continue;
            }
            self.map.remove(&key);
            self.key[s as usize] = u32::MAX;
            self.evicted += 1;
            slots.push(s);
            need -= 1;
        }
        if need > 0 {
            let (nl, lu) = (self.nl, li as u64);
            // a prompt comes to its layers once a chunk
            let through = self.asked.1 == pass;
            let mut cand: Vec<(u64, u32)> = Vec::with_capacity(self.n);
            // the experts a refill chose for the request (`prot`) go last
            for allow_prot in [false, true] {
                cand.clear();
                for s in 0..self.n {
                    let key = self.key[s];
                    if key == u32::MAX || (self.prot[s] && !allow_prot) {
                        continue;
                    }
                    let (j, lp) = ((key >> 16) as u64, self.last[s]);
                    if (key >> 16) >= self.sticky_from || (j == lu && lp == pass) || !self.evictable(key) {
                        continue;
                    }
                    // passes the expert went unused when its layer came up
                    let age = if j <= lu { pass - lp } else { (pass - lp).saturating_sub(1) };
                    let dist = if j > lu { j - lu } else { nl - lu + j };
                    let raw_sc = age * nl + dist;
                    let sc = if through && j < lu {
                        let picked = self.asked.0.get(j as usize * self.asked.2 + (key & 0xffff) as usize).copied().unwrap_or(0);
                        u64::MAX - u64::from(picked)
                    } else if self.lfu_on {
                        (raw_sc << 4) / (self.lfu.est(key) as u64 + 1)
                    } else {
                        raw_sc
                    };
                    cand.push((sc, s as u32));
                }
                if cand.len() >= need {
                    break;
                }
            }
            if cand.len() < need && self.zc_full {
                // zero copy: what finds no slot stays where the card reads it in place
                for &e in &miss[slots.len() + cand.len()..] {
                    slot_of[e] = self.zc_at(li, e).ok_or("qwen4 cuda: an expert is neither on the card nor mapped for it")?;
                }
                miss.truncate(slots.len() + cand.len());
                need = cand.len();
            }
            if cand.len() < need {
                return Err("qwen4 cuda: the expert arena is smaller than one layer's experts".into());
            }
            // a decode step: the runners-up of this scan serve the next misses
            let take = if need <= SPARE_NEED { (need + SPARE).min(cand.len()) } else { need };
            if take < cand.len() {
                cand.select_nth_unstable_by(take - 1, |a, b| b.cmp(a));
            }
            cand.truncate(take);
            if take > need {
                cand.sort_unstable_by(|a, b| b.cmp(a));
            }
            for &(_, s) in &cand[..need] {
                self.map.remove(&self.key[s as usize]);
                self.key[s as usize] = u32::MAX;
                self.evicted += 1;
                slots.push(s);
            }
            self.spare.clear();
            for &(_, s) in cand[need..].iter().rev() {
                self.spare.push((s, self.key[s as usize], self.last[s as usize]));
            }
        }
        let t0 = Instant::now();
        let sgu = d.sgu;
        // (expert, arena slot) that go through the upload staging; the experts
        // whose file pages are pinned are one DMA per matrix, straight from the file
        let mut rest: Vec<(usize, u32)> = Vec::with_capacity(miss.len());
        for (&e, &s) in miss.iter().zip(&slots) {
            if let Some(t) = self.tier.as_mut()
                && let Some(h) = t.of(((li as u32) << 16) | e as u32)
            {
                unsafe { cu::memcpy_htod_async(self.buf.ptr + (s as usize * slot) as u64, t.bytes(h), stream) }.map_err(derr)?;
                t.settling.push(h);
                continue;
            }
            if self.pins.as_ref().is_some_and(|p| p.has(li, e)) {
                let parts = expert_parts(&experts[e], d)?;
                let base = self.buf.ptr + (s as usize * slot) as u64;
                if let Some(mate) = self.mate.as_mut().filter(|m| !m.off) {
                    // the first half over the own link, the second by way of the neighbour
                    let half = parts[1].len() / 2;
                    let (a, b) = parts[1].split_at(half);
                    let split = (|| {
                        mate.send(base + (sgu + half) as u64, b, stream)?;
                        unsafe { cu::memcpy_htod_async(base, parts[0], stream) }.map_err(derr)?;
                        unsafe { cu::memcpy_htod_async(base + sgu as u64, a, stream) }.map_err(derr)?;
                        mate.send(base + 2 * sgu as u64, parts[2], stream)
                    })();
                    match split {
                        Ok(()) => continue,
                        Err(e) => {
                            eprintln!("qwen4 cuda: an expert did not come by way of the other card ({e}); its link is left alone from now on");
                            mate.off = true;
                            c.current()?;
                        }
                    }
                }
                unsafe {
                    cu::memcpy_htod_async(base, parts[0], stream).map_err(derr)?;
                    cu::memcpy_htod_async(base + sgu as u64, parts[1], stream).map_err(derr)?;
                    cu::memcpy_htod_async(base + 2 * sgu as u64, parts[2], stream).map_err(derr)?;
                }
            } else {
                rest.push((e, s));
            }
        }
        let mut done = 0usize;
        while done < rest.len() {
            let Some(pin) = self.stage.as_mut() else {
                // no staging: pageable copies, staged by the driver one by one
                for &(e, s) in &rest {
                    let parts = expert_parts(&experts[e], d)?;
                    let base = self.buf.ptr + (s as usize * slot) as u64;
                    unsafe {
                        cu::memcpy_htod_async(base, parts[0], c.stream).map_err(derr)?;
                        cu::memcpy_htod_async(base + sgu as u64, parts[1], c.stream).map_err(derr)?;
                        cu::memcpy_htod_async(base + 2 * sgu as u64, parts[2], c.stream).map_err(derr)?;
                    }
                }
                break;
            };
            if self.pending {
                // the last wave is still read from the staging
                c.sync()?;
            }
            let wave = (rest.len() - done).min(self.stage_cap);
            // SAFETY: the block is `stage_cap` slots long and this is its only user.
            let st = unsafe { std::slice::from_raw_parts_mut(pin.ptr, pin.len) };
            // the wave goes in pieces: a piece is on its way over the bus while the next is copied
            const PIECE: usize = 24;
            let mut c0 = 0;
            while c0 < wave {
                let c1 = (c0 + PIECE).min(wave);
                {
                    let mut jobs: Vec<(&mut [u8], [&[u8]; 3])> = Vec::with_capacity(c1 - c0);
                    for (dst, &(e, _)) in st[c0 * slot..c1 * slot].chunks_mut(slot).zip(&rest[done + c0..done + c1]) {
                        jobs.push((dst, expert_parts(&experts[e], d)?));
                    }
                    copy_jobs(self.pool.as_ref(), &mut jobs, sgu);
                }
                for i in c0..c1 {
                    let base = self.buf.ptr + (rest[done + i].1 as usize * slot) as u64;
                    unsafe { cu::memcpy_htod_async(base, &st[i * slot..(i + 1) * slot], c.stream) }.map_err(derr)?;
                }
                c0 = c1;
            }
            self.pending = true;
            done += wave;
        }
        self.stage_ms += t0.elapsed().as_secs_f64() * 1e3;
        for (&e, &s) in miss.iter().zip(&slots) {
            let key = ((li as u32) << 16) | e as u32;
            self.key[s as usize] = key;
            self.last[s as usize] = pass;
            self.prot[s as usize] = false;
            self.map.insert(key, s);
            self.admitted += 1;
            slot_of[e] = self.buf.ptr + (s as usize * slot) as u64;
        }
        Ok(())
    }
}

/// The embedding table on the card for the MTP head's draft chain (`Seg::draft`: a cell's token row is read
/// there, so the chain runs with one wait a round instead of one a cell); None with `CMF_QWEN_MTP_DEVICE_DRAFT=0`
/// or a table that is not q8_2f.
fn draft_embed(globals: &Globals) -> Option<DevMat> {
    if std::env::var("CMF_QWEN_MTP_DEVICE_DRAFT").as_deref() == Ok("0") || globals.embed.mapped_q8_2f().is_none() {
        return None;
    }
    let bytes = globals.embed.mapped_bytes()?;
    dev_mat(7, bytes, globals.embed.rows(), globals.embed.cols()).ok()
}

/// `CMF_QWEN_MTP_FILL` (on by default; `=0` off): the MTP head's attention cache gets an entry at every position of
/// the sequence, as the reference drafter's first pass writes it (vLLM's EAGLE proposer runs the head over every
/// token the target has taken): position `i` pairs the main model's final state of row `i` with the embedding of
/// token `i + 1`. Without it the cells alone write that cache: a prompt's positions stay zero keys, which take a
/// share of every dense softmax and leave the indexer's blocks empty, the accepted positions keep the entries of the
/// chained draft states, and the one before the next round's first cell is never written after a round that took
/// every draft. A fill runs after each prompt chunk, decode step and settled window (`Core::mtp_keep`): one batched
/// pass of the head's input projections, its attention mix and its key, value and index-key rows, none of its
/// queries, experts or vocabulary head. It runs outside the step's graphs (`CMF_QWEN_CUDA_GRAPH`), after the pass's
/// logits or ids have come back, and writes the head's own cache and scratch rows that the next pass writes before
/// it reads them: the main model's text does not change, only the drafts do.
/// `=0` runs the head exactly as before the fill on the host chain (`CMF_QWEN_MTP_DEVICE_DRAFT=0`). The draft chain
/// on the card of Ampere and later drafts differently either way: its cells' token rows come from `q4_embed_q8`,
/// which only the V100 build compiled before, so every cell there read a stale row. An A/B of the fill flips this
/// switch alone; a comparison with figures measured before it sets `CMF_QWEN_MTP_DEVICE_DRAFT=0` on both sides.
fn mtp_fill() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !std::env::var("CMF_QWEN_MTP_FILL").is_ok_and(|v| v.trim() == "0"))
}

/// Bytes of one expert in the file.
fn slot_bytes(d: &Dims) -> usize {
    2 * d.sgu + d.sd
}

/// A host tier of `want` slots (never more than `all`) with every expert of the backbone the arena does not hold, read
/// from the file on a few threads.
fn fill_tier(c: &Ctx, arena: &Arena, layers: &[Layer], d: &Dims, want: usize, all: usize) -> Res<HostTier> {
    let mut t = HostTier::new(c, want, all, layers.len(), d)?;
    let mut jobs: Vec<(usize, [&[u8]; 3])> = Vec::new();
    for (li, l) in layers.iter().enumerate() {
        for (e, f) in l.moe.experts.iter().enumerate() {
            let key = ((li as u32) << 16) | e as u32;
            if arena.map.contains_key(&key) {
                continue;
            }
            let h = t.free.pop().ok_or("qwen4 cuda: the host tier is too small")?;
            t.set(key, h);
            jobs.push((t.ptr(h) as usize, expert_parts(f, d)?));
        }
    }
    // the arena's last ones have a copy here from the start: the first pass finds slots to land in
    let main = layers.len() as u32;
    let mut held: Vec<u32> = arena.map.keys().copied().filter(|&k| (k >> 16) < main).collect();
    held.sort_unstable_by_key(|&k| std::cmp::Reverse((k & 0xffff, k >> 16)));
    for key in held.into_iter().take(t.land_cap + tier_ahead()) {
        let Some(h) = t.free.pop() else { break };
        t.set(key, h);
        t.twins.push_back(h);
        jobs.push((t.ptr(h) as usize, expert_parts(&layers[(key >> 16) as usize].moe.experts[(key & 0xffff) as usize], d)?));
    }
    let file = layers.iter().find_map(|l| l.moe.experts.first()).and_then(FileOf::new);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 8);
    let offs = [0usize, d.sgu, 2 * d.sgu];
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                while let Some((to, parts)) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                    for (p, o) in parts.iter().zip(offs) {
                        // SAFETY: every job has a host slot of its own, and a part fits its place in it
                        let dst = unsafe { std::slice::from_raw_parts_mut((*to + o) as *mut u8, p.len()) };
                        FileOf::read(file.as_ref(), p, dst);
                    }
                }
            });
        }
    });
    Ok(t)
}

/// Whether the expert is an 8-bit one as a whole: gate, up and down in q8_2f (an 8-bit file). It is a tube on the
/// card like a hot expert's (`Build::tube_of`), resident from the load, and takes no arena slot.
fn whole8(f: &DenseFfn) -> bool {
    f.segs.is_empty() && f.gate_proj.mapped_q8_2f().is_some()
}

/// Whether the arena holds the expert: its own q2tp/q4tp triple (or raw q8_2f when `gbits == GB_Q8`), not a tube.
fn cold(f: &DenseFfn) -> bool {
    f.segs.is_empty() && !whole8(f)
}

fn is_arena_exp(f: &DenseFfn, d: &Dims) -> bool {
    f.segs.is_empty() && (d.gbits == GB_Q8 || !whole8(f))
}

/// The three matrices of an expert as the arena stores them.
fn expert_parts<'a>(f: &'a DenseFfn, d: &Dims) -> Res<[&'a [u8]; 3]> {
    if !matches!(f.act, Act::Silu) {
        return Err("qwen4 cuda: an expert without SiLU".into());
    }
    if f.segs.len() > 1 {
        return Err("qwen4 cuda: an expert with task tubes".into());
    }
    let part = |t: &'a QTensor, rows: usize, cols: usize, len: usize, bits: usize| -> Res<&'a [u8]> {
        let (kind, name) = match bits {
            2 => (t.mapped_q2tp().is_some(), "q2tp"),
            GB_NV => (t.is_nvfp4(), "nvfp4"),
            GB_Q8 => (t.mapped_q8_2f().is_some(), "q8_2f"),
            _ => (t.mapped_q4tp().is_some(), "q4tp"),
        };
        if t.rows() != rows || t.cols() != cols || !kind {
            return Err(format!("qwen4 cuda: an expert matrix is not {name} {rows}x{cols}"));
        }
        // the payload; its slot has the padding behind it
        let len = if bits == GB_NV {
            cortiq_core::nvfp4::nbytes(rows, cols).unwrap_or(len)
        } else if bits == GB_Q8 {
            rows * cols + 2 * rows + 2 * cols
        } else {
            len
        };
        match t.mapped_bytes() {
            Some(b) if b.len() == len => Ok(b),
            Some(b) => Err(format!("qwen4 cuda: an expert matrix of {} bytes, {len} expected", b.len())),
            None => Err("qwen4 cuda: an expert matrix without file bytes".into()),
        }
    };
    let dbits = if d.gbits == GB_NV { GB_NV } else if d.gbits == GB_Q8 { GB_Q8 } else { 4 };
    Ok([
        part(&f.gate_proj, d.inter, d.h, d.sgu, d.gbits)?,
        part(&f.up_proj, d.inter, d.h, d.sgu, d.gbits)?,
        part(&f.down_proj, d.h, d.inter, d.sd, dbits)?,
    ])
}

/// The routing this path reproduces: softmax over all experts, top-k,
/// renormalised, no bias, no temperature, unit scale, no mask, no grown experts.
fn moe_ok(m: &MoeFfn) -> bool {
    !m.router_sigmoid
        && m.norm_topk_prob
        && m.route_tau.is_none()
        && m.expert_bias.is_none()
        && (m.routed_scaling - 1.0).abs() <= 1e-6
        && m.mask.is_none()
        && m.per_expert_scale.is_none()
        && !m.router_input_norm
        && m.resonance.is_none()
        && m.grown.is_empty()
}

/// Weight placement while the device state is built.
struct Build {
    c: &'static Ctx,
    q: &'static QFuncs,
    half: bool,
    held: u64,
    /// Elements of the largest q8 or q4tp projection (the scratch plane's size).
    wq_elems: usize,
    /// Projections held as q4tp (kind 13), for the load report.
    q4t: usize,
    /// Small planes (`small_plane`) held f16, and all of them, for the load report.
    small16: [usize; 2],
    /// `CMF_QWEN_CUDA_RANGE`: report how the planes sit in the f16 range.
    range: bool,
    li: usize,
    /// Rows of a window's tape.
    tape: usize,
    /// The 8-bit tubes of a hot file: nine words each (body, row scale, column field of gate, up, down),
    /// and the matrices they point into.
    tube_desc: Vec<u64>,
    tube_keep: Vec<DevMat>,
    /// True when an 8-bit file's routed experts do not fit VRAM as resident tubes and use the `GB_Q8` arena instead.
    q8_arena: bool,
}

impl Build {
    fn buf(&mut self, bytes: usize) -> Res<Buf> {
        let b = Buf::new(bytes)?;
        self.held += b.bytes as u64;
        Ok(b)
    }

    /// `elems` zeroed f32.
    fn zeroed(&mut self, elems: usize) -> Res<Buf> {
        let b = self.buf(elems * 4)?;
        go!(self.c, self.q.zero, (blocks(elems), 1), 256; b.ptr, elems as u64);
        Ok(b)
    }

    /// `elems` zeroed f32 in an allocation of the driver's own: the attention
    /// state, replaced by a larger one as a session grows.
    fn zeroed_direct(&mut self, elems: usize) -> Res<Buf> {
        let b = Buf::direct(elems * 4)?;
        self.held += b.bytes as u64;
        go!(self.c, self.q.zero, (blocks(elems), 1), 256; b.ptr, elems as u64);
        Ok(b)
    }

    fn f32buf_u64(&mut self, d: &[u64]) -> Res<Buf> {
        let b = Buf::from_slice(d)?;
        self.held += b.bytes as u64;
        Ok(b)
    }

    fn f32buf(&mut self, d: &[f32]) -> Res<Buf> {
        let b = Buf::from_slice(d)?;
        self.held += b.bytes as u64;
        Ok(b)
    }

    fn i32buf(&mut self, d: &[i32]) -> Res<Buf> {
        let b = Buf::from_slice(d)?;
        self.held += b.bytes as u64;
        Ok(b)
    }

    /// The range report of a plane `[rows][cols]`.
    fn wstat(&self, name: &str, d: &[f32], cols: usize) {
        if !self.range || d.is_empty() || cols == 0 {
            return;
        }
        let (mut max, mut sub, mut e_all, mut e_sub) = (0f32, 0usize, 0f64, 0f64);
        let mut cmax = vec![0f32; cols];
        for row in d.chunks(cols) {
            for (c, &v) in cmax.iter_mut().zip(row) {
                let a = v.abs();
                max = max.max(a);
                *c = c.max(a);
                e_all += (a as f64) * (a as f64);
                if a > 0.0 && a < F16_MIN {
                    sub += 1;
                    e_sub += (a as f64) * (a as f64);
                }
            }
        }
        let small = cmax.iter().filter(|&&m| m < 8.0 * F16_MIN).count();
        let cmin = cmax.iter().copied().fold(f32::INFINITY, f32::min);
        eprintln!(
            "qwen4 cuda range L{} w {name}: max {max:.3e}, under the f16 normals {:.3} % of the values and {:.3e} of the energy; {small} of {cols} columns under 4.9e-4, smallest column max {cmin:.3e}",
            self.li,
            100.0 * sub as f64 / d.len() as f64,
            e_sub / e_all.max(1e-300),
        );
    }

    /// A small plane `d [rows][cols]` (`SmallPlane`): f16 in lane order when `f16_small` allows it, the small path
    /// is on and would read it by kind 16 (`read16`, the caller's say: the layer's other projections or widths
    /// let it; a plane the decode takes through a GEMM would be widened back every step and gain nothing), the
    /// card is not a V100, the width is a multiple of 256 and every value is an f16 one, else f32. Only the one
    /// copy goes to the card. A prompt's GEMM widens an f16 plane into the scratch plane, so that must hold it in
    /// f32, and `q4_h16_f32` takes a row per grid row, so under 65536 of them.
    fn small_plane(&mut self, d: &[f32], rows: usize, cols: usize, read16: bool, allow17: bool) -> Res<SmallPlane> {
        self.small16[1] += 1;
        if allow17
            && f16_small()
            && read16
            && small_on()
            && rows < 65536
            && cols.is_multiple_of(64)
            && d.len() == rows * cols
            && let Some(h) = f16_rows(d)
        {
            let buf = Buf::from_slice(&h)?;
            self.held += buf.bytes as u64;
            let es = if self.half { 2 } else { 4 };
            self.wq_elems = self.wq_elems.max((rows * cols * 4).div_ceil(es));
            self.small16[0] += 1;
            return Ok(SmallPlane { buf, rows, cols, kind: 17 });
        }
        if f16_small()
            && read16
            && small_on()
            && !self.c.is_volta()
            && rows < 65536
            && cols.is_multiple_of(256)
            && d.len() == rows * cols
            && let Some(h) = f16_lanes(d, cols)
        {
            let buf = Buf::from_slice(&h)?;
            self.held += buf.bytes as u64;
            let es = if self.half { 2 } else { 4 };
            self.wq_elems = self.wq_elems.max((rows * cols * 4).div_ceil(es));
            self.small16[0] += 1;
            return Ok(SmallPlane { buf, rows, cols, kind: 16 });
        }
        Ok(SmallPlane { buf: self.f32buf(d)?, rows, cols, kind: 4 })
    }

    /// A plane in the GEMM operand type (f16 under `fast`, else f32).
    fn plane_wt(&mut self, d: &[f32]) -> Res<Buf> {
        if !self.half {
            return self.f32buf(d);
        }
        let src = Buf::from_slice(d)?;
        let dst = self.buf(d.len() * 2)?;
        go!(self.c, self.q.to_wt, (blocks(d.len()), 1), 256; src.ptr, dst.ptr, d.len() as u64, 1i32);
        self.c.sync()?;
        Ok(dst)
    }

    fn dw(&mut self, t: &QTensor, name: &str) -> Res<DW> {
        if self.range {
            self.wstat(name, &host_rows(&[t]), t.cols());
        }
        if t.mapped_q8_2f().is_some()
            && t.cols().is_multiple_of(16)
            && let Some(bytes) = t.mapped_bytes()
        {
            let m = dev_mat(7, bytes, t.rows(), t.cols())?;
            self.held += m.held;
            self.wq_elems = self.wq_elems.max(t.rows() * t.cols());
            return Ok(DW::Q8(m));
        }
        if q4_trunk()
            && t.mapped_q4tp().is_some()
            && t.cols().is_multiple_of(32)
            && let Some(bytes) = t.mapped_bytes()
        {
            let m = q4t_mat(bytes, t.rows(), t.cols())?;
            self.held += m.held;
            self.q4t += 1;
            self.wq_elems = self.wq_elems.max(t.rows() * t.cols());
            return Ok(DW::Q4(m));
        }
        Ok(DW::Plane(self.plane_wt(&host_rows(&[t]))?))
    }

    fn hc(&mut self, g: &GatedResidual, d: &Dims, inject: bool) -> Res<Hc> {
        let lr = g.down.rows();
        if g.down.cols() != d.w || g.up.rows() != d.w || g.up.cols() != lr || g.norm.len() != d.w {
            return Err("qwen4 cuda: unexpected hyper-connection shapes".into());
        }
        let mut ts = vec![&g.down];
        match (&g.inject, inject) {
            (Some(i), true) if i.rows() == d.hc && i.cols() == d.w => ts.push(i),
            (None, false) => {}
            _ => return Err("qwen4 cuda: unexpected hyper-connection inject".into()),
        }
        let r = ts.iter().map(|t| t.rows()).sum();
        let (di, up) = (host_rows(&ts), host_rows(&[&g.up]));
        self.wstat("hc.down", &di, d.w);
        self.wstat("hc.up", &up, lr);
        self.wstat("hc.norm", &g.norm, d.w);
        let norm = self.f32buf(&g.norm)?;
        if hc_q8() && d.w.is_multiple_of(16) && lr.is_multiple_of(16) {
            // the two encodings side by side (each is one pass over 2M values on one core)
            let (dq, uq) = std::thread::scope(|sc| {
                let u = sc.spawn(|| hc_q8_bytes(&g.up, &up));
                (hc_q8_bytes(&g.down, &di[..lr * d.w]), u.join())
            });
            let uq = uq.map_err(|_| "qwen4 cuda: the hyper-connection q8 encoder failed".to_string())?;
            let (down, upm) = (dev_mat(7, &dq, lr, d.w)?, dev_mat(7, &uq, d.w, lr)?);
            self.held += down.held + upm.held;
            let inj = if r > lr { Some(self.plane_wt(&di[lr * d.w..])?) } else { None };
            // a prompt chunk expands each into the scratch plane, the inject rows after the down rows
            self.wq_elems = self.wq_elems.max(r * d.w).max(d.w * lr);
            return Ok(Hc { norm, w: HcW::Q8 { down, up: upm, inj }, r, lr });
        }
        Ok(Hc { norm, w: HcW::Plane { di: self.plane_wt(&di)?, up: self.plane_wt(&up)? }, r, lr })
    }

    fn gdn(&mut self, g: &GdnWeights, d: &Dims) -> Res<GdnW> {
        let vd = d.nv * d.dv;
        let ok = g.in_proj_qkv.rows() == d.c_dim
            && g.in_proj_qkv.cols() == d.h
            && g.in_proj_z.rows() == vd
            && g.in_proj_z.cols() == d.h
            && g.in_proj_a.rows() == d.nv
            && g.in_proj_b.rows() == d.nv
            && g.in_proj_a.cols() == d.h
            && g.in_proj_b.cols() == d.h
            && g.out_proj.rows() == d.h
            && g.out_proj.cols() == vd
            && g.conv1d.len() == d.c_dim * d.kk
            && g.a_log.len() == d.nv
            && g.dt_bias.len() == d.nv
            && g.norm.len() == d.dv;
        if !ok {
            return Err("qwen4 cuda: unexpected GDN shapes".into());
        }
        let qkv = self.dw(&g.in_proj_qkv, "gdn.qkv")?;
        let z = self.dw(&g.in_proj_z, "gdn.z")?;
        let out = self.dw(&g.out_proj, "gdn.out")?;
        // the small path reads a and b in the launch of qkv and z, so only when those two take it (`Core::gdn`)
        let read16 = qkv.mv().is_some() && z.mv().is_some();
        Ok(GdnW {
            ab: self.small_plane(&host_rows(&[&g.in_proj_a, &g.in_proj_b]), 2 * d.nv, d.h, read16, mv_f16_tc())?,
            qkv,
            z,
            out,
            conv: self.f32buf(&g.conv1d)?,
            a_log: self.f32buf(&g.a_log)?,
            dt_bias: self.f32buf(&g.dt_bias)?,
            norm: self.f32buf(&g.norm)?,
            ring: self.zeroed((d.kk - 1).max(1) * d.c_dim)?,
            s: self.zeroed(d.nv * d.dk * d.dv)?,
            ring2: self.zeroed((d.kk - 1).max(1) * d.c_dim)?,
            s2: self.zeroed(d.nv * d.dk * d.dv)?,
            t_s1: self.buf(self.tape * d.c_dim * 4)?,
            t_mix: self.buf(self.tape * d.c_dim * 4)?,
            t_gb: self.buf(self.tape * 2 * d.nv * 4)?,
            dirty: false,
        })
    }

    fn mtp(&mut self, p: &MtpParts, d: &Dims, li: usize, globals: &Globals) -> Res<MtpW> {
        let Mixer::Qsa(qw) = &p.layer.mixer else {
            return Err("the MTP layer is not QSA".into());
        };
        if p.layer.ple.is_some() || p.enorm.len() != d.h || p.hnorm.len() != d.w {
            return Err("unexpected MTP head shapes".into());
        }
        let ne = p.layer.moe.experts.len();
        let attn = self.hc(&p.layer.attn_hc, d, true)?;
        let mlp = self.hc(&p.layer.mlp_hc, d, true)?;
        let mix = Mix::Qsa(Box::new(self.qsa(qw, d)?));
        let moe = self.moe(&p.layer.moe, d, ne)?;
        let mixer = self.hc(p.mixer, d, false)?;
        let mut mat = |t: &QTensor| -> Res<DevMat> {
            let q4 = q4_trunk() && t.mapped_q4tp().is_some();
            if t.rows() != d.h || t.cols() != d.h || (t.mapped_q8_2f().is_none() && !q4) {
                return Err("an MTP projection is not q8_2f (or q4tp) hidden x hidden".into());
            }
            let bytes = t.mapped_bytes().ok_or_else(|| "an MTP projection has no file bytes".to_string())?;
            let m = if q4 { q4t_mat(bytes, t.rows(), t.cols())? } else { dev_mat(7, bytes, t.rows(), t.cols())? };
            self.held += m.held;
            self.q4t += q4 as usize;
            Ok(m)
        };
        let (fc_e, fc_h) = (mat(p.fc_e)?, mat(p.fc_h)?);
        // the draft chain on the card: it holds the embedding table there. A V100 takes it here, where it was
        // measured; Ampere and later take it after the arena, from what the arena leaves (`draft_embed`);
        // `CMF_QWEN_MTP_DEVICE_DRAFT=0` keeps the host chain
        let embed = if self.c.is_volta() { draft_embed(globals) } else { None };
        if let Some(em) = &embed {
            self.held += em.held;
        }
        Ok(MtpW {
            lw: LayerW { attn, mlp, mix, ple: None, moe, lat: None, alt: Vec::new() },
            li,
            mixer,
            fc_e,
            fc_h,
            embed,
            enorm: self.f32buf(p.enorm)?,
            hnorm: self.f32buf(p.hnorm)?,
            r_last: self.zeroed(d.w)?,
            r_pos: None,
            filled: 0,
            en: self.zeroed(d.h)?,
            e: self.zeroed(d.h)?,
            rn: self.zeroed(d.w)?,
            hs: self.zeroed(d.w)?,
            cells: self.buf(SMALL_ROWS * 4)?,
        })
    }

    fn qsa(&mut self, a: &QsaWeights, d: &Dims) -> Res<QsaW> {
        let kv = d.kvh * d.hd;
        let ok = a.q_proj.rows() == d.nh * 2 * d.hd
            && a.q_proj.cols() == d.h
            && a.k_proj.rows() == kv
            && a.k_proj.cols() == d.h
            && a.v_proj.rows() == kv
            && a.v_proj.cols() == d.h
            && a.o_proj.rows() == d.h
            && a.o_proj.cols() == d.nh * d.hd
            && a.index_qk.rows() == d.ih * d.idim + d.idim
            && a.index_qk.cols() == d.h
            && a.q_norm.len() == d.hd
            && a.k_norm.len() == d.hd
            && a.index_q_norm.len() == d.idim
            && a.index_k_norm.len() == d.idim;
        if !ok {
            return Err("qwen4 cuda: unexpected QSA shapes".into());
        }
        let cap = qsa_init_cap();
        Ok(QsaW {
            q: self.dw(&a.q_proj, "qsa.q")?,
            k: self.dw(&a.k_proj, "qsa.k")?,
            v: self.dw(&a.v_proj, "qsa.v")?,
            o: self.dw(&a.o_proj, "qsa.o")?,
            iqk: self.dw(&a.index_qk, "qsa.iqk")?,
            q_norm: self.f32buf(&a.q_norm)?,
            k_norm: self.f32buf(&a.k_norm)?,
            iq_norm: self.f32buf(&a.index_q_norm)?,
            ik_norm: self.f32buf(&a.index_k_norm)?,
            keys: self.zeroed_direct(cap * kv)?,
            vals: self.zeroed_direct(cap * kv)?,
            ikraw: self.zeroed_direct(cap * d.idim)?,
            bkey: self.zeroed_direct(ix_blocks(cap, d.cr) * d.idim)?,
            cap,
        })
    }

    /// The sequence state of the layer of `mix` for one extra pass of a looped stack: the buffers `gdn` / `qsa`
    /// make for the layer's own state, of the same sizes and as empty (the recurrent state zero, the attention
    /// cache of `FIRST_CELLS` cells, grown by `Core::qsa_room` as the layer's own is).
    fn state_set(&mut self, mix: &Mix, d: &Dims) -> Res<MixS> {
        Ok(match mix {
            Mix::Gdn(_) => MixS::Gdn {
                ring: self.zeroed((d.kk - 1).max(1) * d.c_dim)?,
                s: self.zeroed(d.nv * d.dk * d.dv)?,
                ring2: self.zeroed((d.kk - 1).max(1) * d.c_dim)?,
                s2: self.zeroed(d.nv * d.dk * d.dv)?,
                t_s1: self.buf(self.tape * d.c_dim * 4)?,
                t_mix: self.buf(self.tape * d.c_dim * 4)?,
                t_gb: self.buf(self.tape * 2 * d.nv * 4)?,
                dirty: false,
            },
            Mix::Qsa(_) => {
                let (kv, cap) = (d.kvh * d.hd, qsa_init_cap());
                MixS::Qsa {
                    keys: self.zeroed_direct(cap * kv)?,
                    vals: self.zeroed_direct(cap * kv)?,
                    ikraw: self.zeroed_direct(cap * d.idim)?,
                    bkey: self.zeroed_direct(ix_blocks(cap, d.cr) * d.idim)?,
                    cap,
                }
            }
        })
    }

    /// An f32 plane `v [rows][cols]` in column order (kind 4). Not through `small_plane`: that holds a plane of
    /// f16-exact values in f16, and the loop's planes stay the f32 the adapter loaded.
    fn f32_plane(&mut self, v: &[f32], rows: usize, cols: usize) -> Res<SmallPlane> {
        if v.len() != rows * cols || rows == 0 || cols == 0 {
            return Err(format!("qwen4 cuda: a loop plane of {} values is not {rows}x{cols}", v.len()));
        }
        Ok(SmallPlane { buf: self.f32buf(v)?, rows, cols, kind: 4 })
    }

    /// The loop adapter on the card of a run that starts at layer `l0` of the stack and holds the whole core
    /// (`sched` is its walk): the planes and gates the host's `qwen4_loop::entry` and `mix` read, uploaded as they
    /// are, and the rows of a step of at most `rows` tokens.
    fn loop_w(&mut self, a: &LoopAdapter, d: &Dims, l0: usize, sched: &[Visit], rows: usize) -> Res<LoopW> {
        let w = d.w;
        let gate = |g: &crate::qwen4_loop::Gate| -> Res<()> {
            if g.tanh.len() == w { Ok(()) } else { Err(format!("qwen4 cuda: a loop gate of {} values over a state of {w}", g.tanh.len())) }
        };
        let e = a.entry_w();
        if e.norm_a.len() != w || e.norm_s.len() != w || e.rank == 0 || e.a.len() != e.rank * 2 * w {
            return Err("qwen4 cuda: the loop's entry planes do not fit the stack".into());
        }
        // a row of entry_a: its first `w` columns meet the normalized exit, its last `w` the normalized anchor
        let (mut over_s, mut over_a) = (Vec::with_capacity(e.rank * w), Vec::with_capacity(e.rank * w));
        for row in e.a.chunks_exact(2 * w) {
            over_s.extend_from_slice(&row[..w]);
            over_a.extend_from_slice(&row[w..]);
        }
        let (norm_a, norm_s) = (self.f32buf(e.norm_a)?, self.f32buf(e.norm_s)?);
        let (ea_s, ea_a) = (self.f32_plane(&over_s, e.rank, w)?, self.f32_plane(&over_a, e.rank, w)?);
        let eb = self.f32_plane(e.b, w, e.rank)?;
        let nm = a.mixer_layers().len();
        let mut rank = e.rank;
        let mut mixers = Vec::with_capacity(nm);
        for m in 0..nm {
            let x = a.mixer_w(m);
            if x.norm.len() != w {
                return Err("qwen4 cuda: a loop mixer's norm does not fit the stack".into());
            }
            rank = rank.max(x.rank);
            mixers.push(LoopMixW { norm: self.f32buf(x.norm)?, a: self.f32_plane(x.a, x.rank, w)?, b: self.f32_plane(x.b, w, x.rank)? });
        }
        let mut gates = Vec::with_capacity(a.passes() - 1);
        for p in 1..a.passes() {
            let ps = a.pass(p);
            if ps.g.len() != nm || ps.dk.len() != nm {
                return Err("qwen4 cuda: a loop pass without a gate pair for every mixer".into());
            }
            gate(&ps.gs)?;
            gate(&ps.gm)?;
            let (mut g, mut dk) = (Vec::with_capacity(nm), Vec::with_capacity(nm));
            for m in 0..nm {
                gate(&ps.g[m])?;
                gate(&ps.dk[m])?;
                g.push(self.f32buf(&ps.g[m].tanh)?);
                dk.push(self.f32buf(&ps.dk[m].tanh)?);
            }
            gates.push(LoopGates {
                gs: self.f32buf(&ps.gs.tanh)?,
                gm: self.f32buf(&ps.gm.tanh)?,
                entry_idle: a.entry_idle(p),
                g,
                dk,
                mix_idle: (0..nm).map(|m| a.mix_idle(p, m)).collect(),
            });
        }
        let entry_live = gates.iter().any(|g| !g.entry_idle);
        Ok(LoopW {
            passes: a.passes(),
            last_loop: a.kv() == KvPolicy::LastLoop,
            set_of: (0..a.passes()).map(|p| a.state_set(p)).collect(),
            aside: sched.iter().map(|v| matches!(*v, Visit::Layer { li, pass } if a.sets_aside(l0 + li, pass))).collect(),
            cs: a.core().0 - l0,
            norm_a,
            norm_s,
            ea_s,
            ea_a,
            eb,
            mixers,
            gates,
            anchor: self.buf(rows * w * 4)?,
            sprev: self.buf(rows * w * 4)?,
            za: self.buf(rows * rank * 4)?,
            zs: self.buf(rows * rank * 4)?,
            z: self.buf(rows * rank * 4)?,
            entry_live,
        })
    }

    fn ple(&mut self, p: &PleWeights, d: &Dims) -> Res<PleW> {
        let pin = p.key_proj.cols();
        let ok = p.key_proj.rows() == d.w
            && p.value_proj.rows() == d.h
            && p.value_proj.cols() == pin
            && p.norm_key.len() == d.w
            && p.norm_query.len() == d.w
            && p.norm_conv.len() == d.w
            && p.conv.len() == d.w * d.ple_k;
        if !ok {
            return Err("qwen4 cuda: unexpected PLE shapes".into());
        }
        Ok(PleW {
            key: self.dw(&p.key_proj, "ple.key")?,
            value: self.dw(&p.value_proj, "ple.value")?,
            norm_key: self.f32buf(&p.norm_key)?,
            norm_query: self.f32buf(&p.norm_query)?,
            norm_conv: self.f32buf(&p.norm_conv)?,
            conv: self.f32buf(&p.conv)?,
            hist: self.zeroed(((d.ple_k - 1) * d.ple_dil).max(1) * d.w)?,
            pin,
            hist2: self.zeroed(((d.ple_k - 1) * d.ple_dil).max(1) * d.w)?,
            t_normed: self.buf(self.tape * d.w * 4)?,
            dirty: false,
        })
    }

    /// The expert's 8-bit tube on the card (`hot-bake`: gate, up and down at eight bits, the expert's own
    /// rows zero): its index, -1 for an expert without one.
    fn tube_of(&mut self, f: &DenseFfn, d: &Dims) -> Res<i32> {
        let (gate, up, down) = match f.segs.as_slice() {
            // an expert of an 8-bit file is a tube as a whole
            [] if whole8(f) => {
                if !matches!(f.act, Act::Silu) {
                    return Err("qwen4 cuda: an expert without SiLU".into());
                }
                (&f.gate_proj, &f.up_proj, &f.down_proj)
            }
            [] => return Ok(-1),
            [sg] if sg.width == d.inter => (&sg.gate, &sg.up, &sg.down),
            [_] => return Err("qwen4 cuda: a tube that is not a whole expert".into()),
            _ => return Err("qwen4 cuda: an expert with more than one tube".into()),
        };
        if gate.rows() != d.inter || up.rows() != d.inter || gate.cols() != d.h || up.cols() != d.h || down.rows() != d.h || down.cols() != d.inter {
            return Err("qwen4 cuda: a tube that is not a whole expert".into());
        }
        let mut desc = [0u64; 9];
        for (i, t) in [gate, up, down].into_iter().enumerate() {
            if t.mapped_q8_2f().is_none() {
                return Err("qwen4 cuda: a tube that is not q8_2f".into());
            }
            let bytes = t.mapped_bytes().ok_or_else(|| "qwen4 cuda: a tube without file bytes".to_string())?;
            let m = dev_mat(7, bytes, t.rows(), t.cols())?;
            self.held += m.held;
            desc[3 * i] = m.w.ptr;
            desc[3 * i + 1] = m.aux0();
            desc[3 * i + 2] = m.aux1();
            self.tube_keep.push(m);
        }
        self.tube_desc.extend(desc);
        Ok((self.tube_desc.len() / 9 - 1) as i32)
    }

    fn moe(&mut self, m: &MoeFfn, d: &Dims, ne: usize) -> Res<MoeW> {
        if !moe_ok(m) || m.experts.len() != ne || m.router.rows() != ne || m.router.cols() != d.h {
            return Err("qwen4 cuda: a router this path does not reproduce".into());
        }
        for e in m.experts.iter().filter(|e| self.q8_arena || !whole8(e)) {
            expert_parts(e, d)?;
        }
        if self.range {
            for (name, f) in m.experts.iter().take(1).map(|e| ("expert0", e)).chain(m.shared.iter().map(|(f, _)| ("shared", f))) {
                self.wstat(&format!("{name}.gate"), &host_rows(&[&f.gate_proj]), d.h);
                self.wstat(&format!("{name}.up"), &host_rows(&[&f.up_proj]), d.h);
                self.wstat(&format!("{name}.down"), &host_rows(&[&f.down_proj]), d.inter);
            }
        }
        let mut tubes = vec![-1i32; ne];
        if !self.q8_arena {
            for (e, f) in m.experts.iter().enumerate() {
                tubes[e] = self.tube_of(f, d)?;
            }
        }
        let shared_tube = match &m.shared {
            Some((f, _)) if !self.q8_arena => self.tube_of(f, d)?,
            _ => -1,
        };
        let has_tubes = shared_tube >= 0 || tubes.iter().any(|&t| t >= 0);
        let all_tubes = ne > 0 && tubes.iter().all(|&t| t >= 0) && (m.shared.is_none() || shared_tube >= 0);
        let mut ts = vec![&m.router];
        let (shared, gcol) = match &m.shared {
            Some((ffn, gate)) => {
                // an 8-bit shared expert is read from its tube unless `q8_arena` stores it in a raw `GB_Q8` slot
                let mut raw = Vec::with_capacity(2 * d.sgu + d.sd);
                if self.q8_arena || !whole8(ffn) {
                    for (p, end) in expert_parts(ffn, d)?.into_iter().zip([d.sgu, 2 * d.sgu, 2 * d.sgu + d.sd]) {
                        raw.extend_from_slice(p);
                        raw.resize(end, 0u8);
                    }
                }
                raw.resize(2 * d.sgu + d.sd, 0u8);
                let b = Buf::from_slice(&raw)?;
                self.held += b.bytes as u64;
                let gcol = match gate {
                    Some(g) if g.rows() == 1 && g.cols() == d.h => {
                        ts.push(g);
                        ne as i32
                    }
                    Some(_) => return Err("qwen4 cuda: unexpected shared-expert gate".into()),
                    None => -1,
                };
                (Some(b), gcol)
            }
            None => (None, -1),
        };
        let r = ts.iter().map(|t| t.rows()).sum();
        // the small path's router matvec runs with its unit kernels, which want these widths (`Core::moe`'s `fits`)
        let read16 = d.inter.is_multiple_of(32) && d.sgu.is_multiple_of(16);
        let router = self.small_plane(&host_rows(&ts), r, d.h, read16, mv_f16_tc() || router_f16_on())?;
        Ok(MoeW { router, shared, gcol, r, topk: m.top_k.min(ne), ne, tubes, shared_tube, has_tubes, all_tubes })
    }

    /// A latent layer: every routed expert goes to the card whole, NVFP4 as the file has it, each matrix
    /// padded to 16 bytes in its slot.
    fn moe_lat(&mut self, m: &MoeFfn, lat: &Latent, d: &Dims) -> Res<(LatW, MoeW)> {
        let ne = m.experts.len();
        if !moe_ok(m) || m.router.rows() != ne || m.router.cols() != d.h {
            return Err("qwen4 cuda: a latent router this path does not reproduce".into());
        }
        let (l, groups) = (lat.dim, lat.groups);
        let ff = m.experts.first().map_or(0, |e| e.gate_proj.rows());
        if ff == 0 || !ff.is_multiple_of(16) || !l.is_multiple_of(16) {
            return Err("qwen4 cuda: latent expert shapes".into());
        }
        let q8 = |t: &QTensor, what: &str| -> Res<DevMat> {
            if t.mapped_q8_2f().is_none() || !t.cols().is_multiple_of(16) {
                return Err(format!("qwen4 cuda: latent {what} is not q8_2f"));
            }
            let bytes = t.mapped_bytes().ok_or_else(|| format!("qwen4 cuda: latent {what} has no file bytes"))?;
            dev_mat(7, bytes, t.rows(), t.cols())
        };
        let dmat = q8(&lat.down, "D")?;
        let umat = q8(&lat.up, "U")?;
        let (shf, gate) = m.shared.as_ref().ok_or_else(|| "qwen4 cuda: a latent layer without a shared expert".to_string())?;
        let sh = [q8(&shf.gate_proj, "shared gate")?, q8(&shf.up_proj, "shared up")?, q8(&shf.down_proj, "shared down")?];
        for mm in [&dmat, &umat].into_iter().chain(sh.iter()) {
            self.held += mm.held;
            self.wq_elems = self.wq_elems.max(mm.rows * mm.cols);
        }
        let pg = cortiq_core::nvfp4::nbytes(ff, l).ok_or("qwen4 cuda: latent expert size")?;
        let pd = cortiq_core::nvfp4::nbytes(l, ff).ok_or("qwen4 cuda: latent expert size")?;
        // the experts go to the bank once the card's room is known (`Dev::lat_fill`); here their form is
        // checked and their globals kept
        let mut glob = Vec::with_capacity(ne);
        for (ei, e) in m.experts.iter().enumerate() {
            let mut gl = [0f32; 3];
            for (k, (t, rows, cols, len)) in [(&e.gate_proj, ff, l, pg), (&e.up_proj, ff, l, pg), (&e.down_proj, l, ff, pd)].into_iter().enumerate() {
                let ok = t.rows() == rows && t.cols() == cols && t.model_dtype() == Some(cortiq_core::TensorDtype::Nvfp4);
                let bytes = t
                    .mapped_bytes()
                    .filter(|b| ok && b.len() == len)
                    .ok_or_else(|| format!("qwen4 cuda: latent expert {ei} matrix {k} is not nvfp4 {rows}x{cols}"))?;
                gl[k] = cortiq_core::nvfp4::global(bytes, rows, cols);
            }
            glob.push(gl);
        }
        let tbl_host = vec![0u64; ne];
        let labels_host: Vec<i32> = lat.labels.iter().map(|&g| g as i32).collect();
        let tbl = self.f32buf_u64(&tbl_host)?;
        let labels = Buf::from_slice(&labels_host)?;
        let mut ts = vec![&m.router];
        let gcol = match gate {
            Some(g) if g.rows() == 1 && g.cols() == d.h => {
                ts.push(g);
                ne as i32
            }
            Some(_) => return Err("qwen4 cuda: unexpected shared-expert gate".into()),
            None => -1,
        };
        let r = ts.iter().map(|t| t.rows()).sum();
        let router = self.f32buf(&host_rows(&ts))?;
        let topk = m.top_k.min(ne);
        let lw = LatW {
            router,
            r,
            gcol,
            topk,
            ne,
            dmat,
            umat,
            sh,
            labels,
            tbl,
            tbl_host,
            glob,
            labels_host,
            l,
            groups,
            ff,
            all: false,
        };
        // the placeholder of the layer's MoeW: nothing of it is read
        let router = SmallPlane { buf: self.buf(16)?, rows: 0, cols: 0, kind: 4 };
        let ph = MoeW { router, shared: None, gcol: -1, r, topk, ne, tubes: vec![-1; ne], shared_tube: -1, has_tubes: false, all_tubes: false };
        Ok((lw, ph))
    }
}

/// Time by stage (with `CMF_QWEN_PROF`): each lap waits for the stream, unless `sync` is off.
struct Prof {
    t0: Instant,
    acc: [f64; STAGES.len()],
    /// Single-token calls since the last report.
    steps: usize,
    /// Wait for the stream at every stage (`CMF_QWEN_PROF=2` does not: the window then runs as it does
    /// without the profile, and only the host path's own clock means anything).
    sync: bool,
}

const STAGES: [&str; 10] = ["io", "ple", "hc", "gdn", "qsa", "route", "admit", "experts", "shared", "head"];

impl Prof {
    /// Print the stage times gathered since the last report, and start over.
    fn report(&mut self, arena: &mut Arena, what: String) {
        let line = STAGES.iter().zip(&self.acc).map(|(name, ms)| format!("{name} {ms:.1}")).collect::<Vec<_>>().join(" ");
        let host = if arena.cpu_rows > 0 {
            format!("; host experts {} ({} rows) in {:.1} ms", arena.cpu_experts, arena.cpu_rows, arena.cpu_ms)
        } else {
            String::new()
        };
        eprintln!(
            "qwen4 cuda: {what}: {line} ms; arena +{} -{} ({} hot misses without pinned pages), staged in {:.1} ms, {} units for {} picks{host}",
            arena.admitted, arena.evicted, arena.unpinned, arena.stage_ms, arena.units, arena.pairs
        );
        if arena.host_layers > 0 {
            let h = arena.host_ms;
            eprintln!(
                "qwen4 cuda: host path, {} layers: launches up to the route {:.2}, wait for the picks {:.2}, units and launches {:.2}, admissions {:.2}, kernel {:.2}, rows up and sum {:.2} ms",
                arena.host_layers, h[0], h[1], h[2], h[3], arena.cpu_ms, h[4]
            );
            if let Some(sh) = &mut arena.shared {
                let n = std::mem::take(&mut sh.count);
                eprintln!("qwen4 cuda: absent experts: {} by the bus, {} by the host; {:?}", n[0], n[1], sh.pace);
            }
        }
        if let Some(st) = &arena.stagers {
            let (busy, ring) = (st.sh.busy_us.swap(0, Ordering::Relaxed), st.sh.ring_jobs.swap(0, Ordering::Relaxed));
            eprintln!(
                "qwen4 cuda: host path admissions off the stream: {} sent, {} landed ({} through the ring), {} on their way, {} layers met a full queue, stagers busy {:.1} ms",
                arena.staged,
                arena.landed,
                ring,
                arena.inflight.len(),
                arena.queue_full,
                busy as f64 / 1e3
            );
        }
        (arena.staged, arena.landed, arena.queue_full) = (0, 0, 0);
        if let Some(k) = QTensor::moe_expert_rows_fast_prof_take() {
            eprintln!("qwen4 cuda: host kernel: {k}");
        }
        (arena.cpu_rows, arena.cpu_experts, arena.cpu_ms) = (0, 0, 0.0);
        (arena.host_ms, arena.host_layers) = ([0.0; 5], 0);
        self.acc = [0.0; STAGES.len()];
        self.steps = 0;
        arena.admitted = 0;
        arena.evicted = 0;
        arena.stage_ms = 0.0;
        arena.unpinned = 0;
        arena.units = 0;
        arena.pairs = 0;
    }
}

/// What the MTP draft head takes from the host: its hybrid layer (QSA mixer,
/// its own routed experts and shared expert), the mixer hyper-connection that
/// feeds the shared LM head, the two input projections and their norms.
pub(crate) struct MtpParts<'a> {
    pub layer: &'a Layer,
    pub mixer: &'a GatedResidual,
    pub enorm: &'a [f32],
    pub hnorm: &'a [f32],
    pub fc_e: &'a QTensor,
    pub fc_h: &'a QTensor,
}

/// The draft head on the card. A cell pairs the main model's final hyper
/// state at position p with the token at p + 1 and drafts the token at p + 2;
/// its attention state (a zeroed QSA cache of its own) is written by the cells
/// and, with `CMF_QWEN_MTP_FILL` (`mtp_fill`), at every position the main
/// model has taken by the fill (`Core::mtp_keep`).
struct MtpW {
    lw: LayerW,
    /// The layer's index in the expert arena's keys.
    li: usize,
    mixer: Hc,
    fc_e: DevMat,
    fc_h: DevMat,
    embed: Option<DevMat>,
    enorm: Buf,
    hnorm: Buf,
    /// The main model's final hyper state of the last position `[hc][hidden]`, the token count it was taken at.
    r_last: Buf,
    r_pos: Option<usize>,
    /// The positions below this have had their cache entry built from the main model's own state (by a fill, or by
    /// a round's first cell, which pairs `r_last` with the token sampled after it); the positions from here on may
    /// hold a chained cell's entry or a refused draft's. A pass's fill starts at the pass's first position when this
    /// has reached it, else at the position before it (`Core::mtp_keep`).
    filled: usize,
    en: Buf,
    e: Buf,
    rn: Buf,
    hs: Buf,
    /// The positions of a chain's cells (`qsa_row`).
    cells: Buf,
}

/// Everything a layer step needs besides the layer's own state.
struct Core {
    c: &'static Ctx,
    q: &'static QFuncs,
    d: Dims,
    hi: i32,
    es: usize,
    gw: Gemm,
    ga: Gemm,
    n_cap: usize,
    s: Scratch,
    invf: Buf,
    /// The prompt's interleaved MRoPE positions (`q4_mrope_pos`): `[n, (t, h, w) of positions 0..n]`, room for
    /// `ctx_cap()` positions, `n` 0 without images. Allocated once, so a captured graph keeps a live pointer.
    mpos: Buf,
    /// Whether `mpos` holds a table (`n` > 0).
    mpos_live: std::sync::atomic::AtomicBool,
    /// The MRoPE sections the kernels read: h | w << 8 (Qwen4: t 11, h 11, w 10).
    msec: i32,
    prof: Option<Mutex<Prof>>,
    /// `CMF_QWEN_CUDA_RANGE`: report the range of the GEMM operands.
    range: bool,
    /// The small path is on (`CMF_QWEN_CUDA_SMALL=0` turns it off).
    small: bool,
    tune: Tune,
    /// `CMF_QWEN_ROUTE_TAIL`: picks lighter than this share of the picked
    /// weight are dropped from a decode step's routing (not the exact model).
    tail: f32,
    /// The small copy of the vocabulary head that the drafts read (`Core::head_best`).
    scan: Option<head::HeadScan>,
    /// Rows of a window's tape.
    tape: usize,
    /// Rows of an expert sub-batch, experts of one, bytes of the attention score scratch and
    /// of the indexer's: smaller on a card that cannot spare them (`lean`).
    xr: usize,
    xb: usize,
    sbuf: usize,
    ds: usize,
    /// Decode steps and windows of a masked route (and the MTP head) build their expert units on
    /// the card and never wait for the host between the layers (`CMF_QWEN_CUDA_LEAN_ROUTE=0` off).
    /// Address of the tubes' descriptors (nine words each) on the card, and their copy on the host.
    tube_desc: u64,
    tube_host: Vec<u64>,
    /// Per-layer device table `[layers (+ mtp)][tube_tbl_stride]` of 8-bit tube descriptor pointers for device-side routing.
    tube_tbl: Option<Buf>,
    tube_tbl_stride: usize,
    /// 0: never, 1: always, 2: every other round (`CMF_QWEN_CUDA_LEAN_ROUTE=alt`: both ways in one process, for A/B timing).
    lean_mode: u8,
    /// Streams for a common window's branches, and whether one is being recorded.
    forks: Option<Forks>,
    forking: std::sync::atomic::AtomicBool,
    lean_flip: std::sync::atomic::AtomicBool,
    /// A window of more than `SMALL_ROWS` rows runs its experts on the unit kernels too
    /// (`CMF_QWEN_CUDA_MID=0` gives it the batched GEMMs).
    mid: bool,
    /// The LM head's `mv_multi` jobs on the card, `SMALL_ROWS` of them (job r writes row r of `s.out`); 0 on a
    /// card without the head.
    head_jobs: u64,
    /// Page-locked staging of a step's host rows.
    up: Option<UpPin>,
    /// Page-locked staging of small non-lean MoE `picks` downloads.
    picks_pin: Option<Pinned>,
    /// Dedicated non-blocking stream and sync events for overlapping prompt expert DMA with hit compute.
    dma: DmaPipe,
    /// Where the prompt's call under way ends (0: no such call): the attention state grows to it at once. Growing by the
    /// chunk, every layer waited for the card and copied its cache.
    room: AtomicUsize,
    /// Set while the attention's output of a prompt chunk goes beside `s.blk` (`Land::Later`): its inject weights lie behind it.
    aside: std::sync::atomic::AtomicBool,
    /// MoE layers that ran on the lean route (`Seg::run` learns from it which steps a graph may record).
    lean_hits: AtomicUsize,
}

/// What a mix does with the block outputs still to land in the hyper state (`Core::hc_mix_land`).
#[derive(Clone, Copy, PartialEq)]
enum Land {
    /// The last block's lands and the state is stored.
    Now,
    /// It is only read into this norm; the next block's output goes beside it.
    Later,
    /// The two land together.
    Both,
    /// A layer-major read keeps the previous FFN in the arena. Attention only reads it;
    /// the MLP lands it together with attention's output in the usual scratch.
    Prompt { block: u64, gates: u64, store: bool },
}

/// A prompt chunk's host rows on their way to the card while it runs the chunk before (`Dev::forward_parts` on one card):
/// the embedding rows, then every n-gram layer's. Two places on the card in turn, one stream of copies, and page-locked
/// pieces the rows are made in. Made in fresh memory and uploaded where they were used, they took the card's time and the
/// host's: 60 ms of 1,120 for a prompt of 27,000 tokens on a PRO 6000. Made where the card holds every expert (`Seg::ample_room`).
struct Ahead {
    stream: cs::CUstream,
    at: [Buf; 2],
    /// Behind a place's last copy of the embedding rows, and of the n-gram rows.
    there: [[cs::CUevent; 2]; 2],
    pin: Pinned,
    /// Behind the last copy out of a piece.
    out: Vec<cs::CUevent>,
    next: usize,
    /// The layers with n-gram rows, and how long those are.
    ple: Vec<(usize, usize)>,
}

unsafe impl Send for Ahead {}

/// Bytes of a piece of `Ahead`'s page-locked memory, and how many there are.
const AHEAD_PIECE: usize = 8 << 20;
const AHEAD_PIECES: usize = 6;

/// Makes rows of a prompt on the host: from its token `.0` on, the embedding rows (`None`) or the n-gram rows of a layer,
/// as many as fit the slice.
pub(crate) type FillRows<'a> = dyn Fn(usize, Option<usize>, &mut [f32]) + 'a;

impl Ahead {
    /// For chunks of up to `n` tokens of `h` values and the n-gram rows of `ple`.
    fn new(n: usize, h: usize, ple: Vec<(usize, usize)>) -> Res<Self> {
        let pin = Pinned::new(AHEAD_PIECE * AHEAD_PIECES).ok_or("no page-locked memory")?;
        let bytes = n * (h + ple.iter().map(|p| p.1).sum::<usize>()) * 4;
        let at = [Buf::new(bytes)?, Buf::new(bytes)?];
        let ev = || cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr);
        let stream = cu::stream::create(cu::stream::StreamKind::NonBlocking).map_err(derr)?;
        let mut a = Self { stream, at, there: [[std::ptr::null_mut(); 2]; 2], pin, out: Vec::with_capacity(AHEAD_PIECES), next: 0, ple };
        a.there = [[ev()?, ev()?], [ev()?, ev()?]];
        for _ in 0..AHEAD_PIECES {
            a.out.push(ev()?);
        }
        Ok(a)
    }

    /// Where the rows of a chunk of `n` tokens will lie in place `j % 2`. The card must be through with chunk `j - 2`.
    fn part(&self, j: usize, n: usize, h: usize) -> (DevPart, std::sync::mpsc::Sender<()>) {
        let (base, ev) = (self.at[j % 2].ptr, self.there[j % 2]);
        let (tx, rx) = std::sync::mpsc::channel();
        let mut off = n * h;
        let ple = self.ple.iter().map(|&(li, pin)| {
            off += n * pin;
            (li, base + ((off - n * pin) * 4) as u64)
        });
        (DevPart { n, emb: base, ple: ple.collect(), there: ev[0], ple_there: ev[1], ple_sent: std::sync::Mutex::new(rx) }, tx)
    }

    /// The `n` rows of `width` values from token `from` on to `to`, made by `fill` in page-locked pieces.
    fn send(&mut self, fill: &FillRows, what: Option<usize>, from: usize, n: usize, width: usize, to: u64) -> Res<()> {
        let per = AHEAD_PIECE / (width * 4);
        for a in (0..n).step_by(per) {
            let (i, rows) = (self.next, per.min(n - a));
            self.next = (i + 1) % AHEAD_PIECES;
            unsafe { cu::event::synchronize(self.out[i]) }.map_err(derr)?;
            // SAFETY: a piece whose last copy is through
            let piece = unsafe { std::slice::from_raw_parts_mut(self.pin.ptr.add(i * AHEAD_PIECE) as *mut f32, rows * width) };
            fill(from + a, what, piece);
            unsafe { cu::memcpy_htod_async(to + (a * width * 4) as u64, piece, self.stream) }.map_err(derr)?;
            unsafe { cu::event::record(self.out[i], self.stream) }.map_err(derr)?;
        }
        Ok(())
    }
}

impl Drop for Ahead {
    fn drop(&mut self) {
        let _ = unsafe { cu::stream::synchronize(self.stream) };
        for &e in self.out.iter().chain(self.there.iter().flatten()).filter(|e| !e.is_null()) {
            let _ = unsafe { cu::event::destroy(e) };
        }
        let _ = unsafe { cu::stream::destroy(self.stream) };
    }
}

/// Where a chunk's rows lie on the card (`Ahead::part`).
struct DevPart {
    n: usize,
    emb: u64,
    /// A layer of the stack and its n-gram rows.
    ple: Vec<(usize, u64)>,
    /// The copies of the embedding rows are through.
    there: cs::CUevent,
    /// Those of the n-gram rows; recorded once `ple_sent` says so.
    ple_there: cs::CUevent,
    ple_sent: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
}

unsafe impl Send for DevPart {}
unsafe impl Sync for DevPart {}

/// Owned CUDA stream + event pair for async prompt expert DMA overlap.
struct DmaPipe {
    stream: cs::CUstream,
    ready: cs::CUevent,
    done: cs::CUevent,
}

unsafe impl Send for DmaPipe {}
unsafe impl Sync for DmaPipe {}

impl DmaPipe {
    fn new() -> Res<Self> {
        let stream = cu::stream::create(cu::stream::StreamKind::NonBlocking).map_err(derr)?;
        let ready = match cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr) {
            Ok(e) => e,
            Err(e) => {
                let _ = unsafe { cu::stream::destroy(stream) };
                return Err(e);
            }
        };
        let done = match cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr) {
            Ok(e) => e,
            Err(e) => {
                let _ = unsafe { cu::event::destroy(ready) };
                let _ = unsafe { cu::stream::destroy(stream) };
                return Err(e);
            }
        };
        Ok(Self { stream, ready, done })
    }
}

impl Drop for DmaPipe {
    fn drop(&mut self) {
        let _ = unsafe { cu::event::destroy(self.done) };
        let _ = unsafe { cu::event::destroy(self.ready) };
        let _ = unsafe { cu::stream::destroy(self.stream) };
    }
}

/// The misses of a decode step's layer, shared between the host's cores and the bus so that both end together
/// (`CMF_QWEN_SHARE=0`, or a set `CMF_QWEN_ADMIT`: all of them to the host). What the bus brings is computed on the card
/// and stays there. More of them brought in behind the host's work, for the windows to come, made it slower: they
/// take the places of better ones (within 12 GB of a V100 117 tok/s with none, 114 with 1 ms of the bus a layer, 112
/// with 3). Nor did a larger part for the bus than ends with the host's help (127.5 against 128.4 tok/s).
struct Shared {
    /// The bus, its own stream beside the windows'.
    stream: cs::CUstream,
    pace: super::hyb::glm_loop::Pace,
    /// Around the last timed copies, and how many experts those were (0: none under way).
    clock: [cs::CUevent; 2],
    timed: usize,
    /// By the bus, by the host, since the last report.
    count: [u64; 2],
}

unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    fn new(stream: cs::CUstream, bytes: usize) -> Option<Self> {
        static ON: OnceLock<bool> = OnceLock::new();
        if !*ON.get_or_init(|| env_default_on("CMF_QWEN_SHARE") && std::env::var("CMF_QWEN_ADMIT").map_or(true, |v| v.trim().is_empty())) {
            return None;
        }
        let event = || cu::event::create(cs::CUevent_flags::CU_EVENT_DEFAULT).ok();
        let first = event()?;
        let Some(second) = event() else {
            // SAFETY: made above, used nowhere
            let _ = unsafe { cu::event::destroy(first) };
            return None;
        };
        // guesses until both have been timed: a bus of 20 GB/s, a memory of 60
        let ms = |gbs: f32| bytes as f32 / gbs / 1e6;
        let pace = super::hyb::glm_loop::Pace::guess(ms(20.0), ms(60.0));
        Some(Self { stream, pace, clock: [first, second], timed: 0, count: [0; 2] })
    }

    /// The bus's pace from the last timed copies, once they are through.
    fn learn(&mut self) {
        // SAFETY: the events are this struct's own
        if self.timed == 0 || unsafe { cs::cuEventQuery(self.clock[1]) }.result().is_err() {
            return;
        }
        let mut ms = 0f32;
        if unsafe { cs::cuEventElapsedTime(&mut ms, self.clock[0], self.clock[1]) }.result().is_ok() {
            self.pace.bus_took(self.timed, ms);
        }
        self.timed = 0;
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        for e in self.clock {
            // SAFETY: the events are this struct's own; the driver keeps one until the stream is through with it
            let _ = unsafe { cu::event::destroy(e) };
        }
    }
}

/// The second way of an absent expert into a card's arena: half of its bytes cross the bus of the neighbour, whose
/// link lies idle while this card has the window, and come over between the cards. Two V100 on x8 slots: 6.5 GB/s a
/// link, 11.4 both at once, 47.6 between the cards; an expert in 330 us instead of 500, four in 1.2 ms instead of 2.0.
/// Only page-locked experts go this way. `CMF_QWEN_MISS_SPLIT=0`: the card's own link alone.
struct Mate {
    c: &'static Ctx,
    own: &'static Ctx,
    /// The neighbour's: the pieces go to its places `buf` (`cap` bytes each) in turn.
    stream: cs::CUstream,
    buf: Option<Buf>,
    cap: usize,
    at: usize,
    /// A place holds its piece (`up`, on the neighbour's stream), and the piece has left it (`down`, on the taker's).
    up: Vec<cs::CUevent>,
    down: Vec<cs::CUevent>,
    used: Vec<bool>,
    /// A copy failed: the experts come over the own link from now on.
    off: bool,
}

// SAFETY: driver handles, used by the thread that has the device.
unsafe impl Send for Mate {}
unsafe impl Sync for Mate {}

impl Mate {
    const PLACES: usize = 6;

    /// For the arena of `own`, by way of `c`; None where the cards do not reach each other.
    fn new(own: &'static Ctx, c: &'static Ctx, cap: usize) -> Option<Self> {
        if !own.peer_with(c) {
            return None;
        }
        let event = || cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr);
        let events = || (0..Self::PLACES).map(|_| event()).collect::<Res<Vec<_>>>();
        let there = super::on_card(c, || -> Res<_> {
            c.current()?;
            Ok((Buf::new(cap * Self::PLACES)?, cu::stream::create(cu::stream::StreamKind::NonBlocking).map_err(derr)?, events()?))
        });
        let here = super::on_card(own, || own.current().and_then(|_| events()));
        match (there, here) {
            (Ok((buf, stream, up)), Ok(down)) => {
                Some(Self { c, own, stream, buf: Some(buf), cap, at: 0, up, down, used: vec![false; Self::PLACES], off: false })
            }
            _ => None,
        }
    }

    /// `src` (page-locked for both cards) to `dst` on the own card, in the order of `stream`. The own context is current
    /// before and after.
    fn send(&mut self, dst: u64, src: &[u8], stream: cs::CUstream) -> Res<()> {
        let Some(buf) = self.buf.as_ref().filter(|_| src.len() <= self.cap) else { return Err("a piece too long".into()) };
        let i = self.at;
        self.at = (i + 1) % Self::PLACES;
        let at = buf.ptr + (i * self.cap) as u64;
        let wait = |s: cs::CUstream, e: cs::CUevent| unsafe { cs::cuStreamWaitEvent(s, e, 0) }.result().map_err(derr);
        self.c.current()?;
        let there = (|| {
            if self.used[i] {
                wait(self.stream, self.down[i])?;
            }
            unsafe { cu::memcpy_htod_async(at, src, self.stream) }.map_err(derr)?;
            unsafe { cu::event::record(self.up[i], self.stream) }.map_err(derr)
        })();
        self.own.current()?;
        there?;
        wait(stream, self.up[i])?;
        unsafe { cs::cuMemcpyPeerAsync(dst, self.own.cuctx, at, self.c.cuctx, src.len(), stream) }.result().map_err(derr)?;
        unsafe { cu::event::record(self.down[i], stream) }.map_err(derr)?;
        self.used[i] = true;
        Ok(())
    }
}

impl Drop for Mate {
    fn drop(&mut self) {
        let _ = super::on_card(self.c, || {
            let _ = unsafe { cs::cuStreamSynchronize(self.stream) };
            self.buf = None;
            self.up.iter().for_each(|&e| drop(unsafe { cu::event::destroy(e) }));
            let _ = unsafe { cu::stream::destroy(self.stream) };
        });
        super::on_card(self.own, || self.down.iter().for_each(|&e| drop(unsafe { cu::event::destroy(e) })));
    }
}

/// `CMF_QWEN_MISS_SPLIT` (`Mate`): on where it was measured, a pair of V100 joined by NVLink (over PCIe the half that
/// goes by way of the neighbour would enter the card through the same bus as the other one); `1` turns it on
/// elsewhere, `0` off.
fn miss_split(c: &Ctx, other: &Ctx) -> bool {
    match std::env::var("CMF_QWEN_MISS_SPLIT").ok().as_deref().map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => c.is_volta() && c.nvlink_to(other),
    }
}

/// The logits of a sampled window's rows, page-locked: all of them follow the head's launch on the DMA stream, so the
/// host draws from row `r` while the later ones are on the bus, and nothing is copied a second time.
struct RowsPin {
    pin: Pinned,
    /// Signalled when the row is on the host.
    ev: Vec<cs::CUevent>,
    /// Rows of the last window here (0: none), and which of them came down, a bit a row.
    n: usize,
    held: u32,
}

impl RowsPin {
    fn new(vocab: usize) -> Option<Self> {
        let pin = Pinned::new(ROWS_KEPT * vocab * 4)?;
        let mut s = Self { pin, ev: Vec::with_capacity(ROWS_KEPT), n: 0, held: 0 };
        for _ in 0..ROWS_KEPT {
            s.ev.push(cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).ok()?);
        }
        Some(s)
    }
}

impl Drop for RowsPin {
    fn drop(&mut self) {
        for &e in &self.ev {
            let _ = unsafe { cu::event::destroy(e) };
        }
    }
}

/// Whether the card cuts rows of `vocab` values for such draws.
pub(crate) fn cuts_top(ask: &TopAsk, vocab: usize) -> bool {
    rows_top_on() && ask.temperature > 0.0 && vocab.is_multiple_of(4 * TOP_PARTS)
}

/// Values of a row that come down at the most, and the parts its sum comes in (`q4_rows_top`).
const TOP_CAP: usize = 256;
const TOP_PARTS: usize = 64;

/// What a sampled round's draws need to know before the window's rows are cut on the card.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TopAsk {
    pub temperature: f32,
    /// Tokens that may not be drawn, -1 behind the last.
    pub bar: [i32; 4],
}

/// The penalties a request's draws put on a row, for the rows cut on the card (`q4_rows_pen`).
#[derive(Clone, Debug)]
pub(crate) struct Penalty {
    pub repetition: f32,
    pub presence: f32,
    /// A bit a token of the vocabulary: those of the text so far.
    pub marks: Arc<Vec<u32>>,
    /// The window's drafts: the text before a row has those ahead of it too.
    pub held: Vec<u32>,
}

/// A row's end of `q4_rows_top` (`RowTopOut` there).
#[repr(C)]
#[derive(Clone, Copy)]
struct TopRow {
    count: u64,
    lmax: f32,
    bar: [f32; 4],
    pad: u32,
    sum: [f32; TOP_PARTS],
    id: [i32; TOP_CAP],
    val: [f32; TOP_CAP],
}

/// The few values of a window's rows that a sampler draws from, found on the card (`q4_rows_top`): 2.4 KB a row beside
/// the 1 MB of the row, and no pass over the vocabulary on the host. A row whose cut lies deeper is fetched whole.
struct RowsTop {
    dev: Buf,
    pin: Pinned,
    /// Rows of the last window here (0: none), and what they were cut for.
    n: usize,
    asks: [Option<TopAsk>; ROWS_KEPT],
    /// Counts the launches (`tag`).
    tag: u32,
    /// How far below its largest a row's values are taken, in temperatures.
    deep: f32,
    pen: Option<RowsPen>,
}

/// The rows with their penalties on, the most likely token of each, and what `q4_rows_pen` reads: a line a row, the marks of
/// the conversations.
struct RowsPen {
    rows: Buf,
    ids: Buf,
    tab: Buf,
    marks: Buf,
}

impl RowsTop {
    fn new() -> Option<Self> {
        let bytes = ROWS_KEPT * std::mem::size_of::<TopRow>();
        let dev = Buf::direct(bytes).ok()?;
        unsafe { cu::memset_d8_sync(dev.ptr, 0, bytes) }.ok()?;
        Some(Self { dev, pin: Pinned::new(bytes)?, n: 0, asks: [None; ROWS_KEPT], tag: 0, deep: 8.0, pen: None })
    }
}

/// `CMF_QWEN_ROWS_TOP=0`: a sampled round draws from whole rows.
fn rows_top_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_ROWS_TOP"))
}

/// `CMF_QWEN_ROWS_AHEAD=0`: a sampled round fetches its rows one by one, as it draws.
fn rows_ahead_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_default_on("CMF_QWEN_ROWS_AHEAD"))
}

/// Slots of `UpPin`: a step uploads its embedding rows, n-gram rows, QSA/DFlash metadata, and settle staging.
const UP_SLOTS: usize = 32;

/// Page-locked staging of a decode step's or a window's host rows (the embedding rows, a layer's n-gram rows):
/// the copy is a plain DMA in stream order, where a pageable one is staged by the driver on the calling thread
/// first. A ring of slots, each with the event of the last copy out of it: a slot is written again only once
/// that copy is through (steps ago by then: each step ends with a wait).
struct UpPin {
    pin: Pinned,
    slot: usize,
    ev: Vec<cs::CUevent>,
    next: AtomicUsize,
}

impl UpPin {
    fn new(slot: usize) -> Option<Self> {
        let slot = slot.next_multiple_of(256);
        let pin = Pinned::new(slot * UP_SLOTS)?;
        let mut up = Self { pin, slot, ev: Vec::with_capacity(UP_SLOTS), next: AtomicUsize::new(0) };
        for _ in 0..UP_SLOTS {
            up.ev.push(cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).ok()?);
        }
        Some(up)
    }
}

impl Drop for UpPin {
    fn drop(&mut self) {
        for &e in &self.ev {
            let _ = unsafe { cu::event::destroy(e) };
        }
    }
}

/// An instantiated graph of a run of a step's launches (`CMF_QWEN_CUDA_GRAPH=1`).
struct Graph(cs::CUgraphExec);

impl Drop for Graph {
    fn drop(&mut self) {
        let _ = unsafe { cs::cuGraphExecDestroy(self.0) };
    }
}

/// Stream capture guard that ends and destroys a partial graph if an error unwinds before `end`.
struct CaptureGuard(cs::CUstream, bool);

impl CaptureGuard {
    fn begin(stream: cs::CUstream) -> Res<Self> {
        unsafe { cs::cuStreamBeginCapture_v2(stream, cs::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) }
            .result()
            .map_err(derr)?;
        Ok(Self(stream, true))
    }

    fn end(mut self) -> Res<Graph> {
        self.1 = false;
        let mut g: cs::CUgraph = std::ptr::null_mut();
        unsafe { cs::cuStreamEndCapture(self.0, &mut g) }.result().map_err(derr)?;
        let mut ex: cs::CUgraphExec = std::ptr::null_mut();
        let made = unsafe { cs::cuGraphInstantiateWithFlags(&mut ex, g, 0) }.result();
        let _ = unsafe { cs::cuGraphDestroy(g) };
        made.map_err(derr)?;
        Ok(Graph(ex))
    }
}

impl Drop for CaptureGuard {
    fn drop(&mut self) {
        if self.1 {
            let mut g: cs::CUgraph = std::ptr::null_mut();
            unsafe {
                let _ = cs::cuStreamEndCapture(self.0, &mut g);
                if !g.is_null() {
                    let _ = cs::cuGraphDestroy(g);
                }
            }
        }
    }
}

/// Graphs kept for one run of a step (by its place, the rows, a window or not): this many pointer signatures
/// (the recurrent state's buffers trade places every step, so a run has two).
const GRAPH_SIGS: usize = 4;

/// Where `Seg::run` stands with its graphs. The runs of a step lie between its steps that cannot be in a graph
/// (a layer's n-gram rows come from the host; an attention mixer's launches depend on the position): a run is
/// opened at its first launch and closed at the next such step. Opened, it is either recorded (the stream is
/// captured until the close, then the graph is made and launched) or replayed (its graph is launched at once and
/// the run's launches are skipped; the host's own state moves on as they would have moved it).
struct GraphRun {
    on: bool,
    stream: cs::CUstream,
    /// Runs closed so far this step: the place of the next one.
    no: usize,
    rows: usize,
    hold: bool,
    /// The step's pointer signature: what a graph read and wrote that may change between steps.
    sig: Vec<u64>,
    /// 0: closed, 1: recording, 2: replaying.
    state: u8,
}

impl GraphRun {
    /// Before a launch of a run: open the run if it is not; false when its launches are skipped (replay).
    fn go(&mut self, graphs: &mut HashMap<(usize, usize, bool), Vec<(Vec<u64>, Graph)>>) -> Res<bool> {
        if !self.on {
            return Ok(true);
        }
        if self.state == 0 {
            let key = (self.no, self.rows, self.hold);
            if let Some((_, g)) = graphs.get(&key).and_then(|v| v.iter().find(|(s, _)| *s == self.sig)) {
                unsafe { cs::cuGraphLaunch(g.0, self.stream) }.result().map_err(derr)?;
                self.state = 2;
            } else {
                unsafe { cs::cuStreamBeginCapture_v2(self.stream, cs::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) }
                    .result()
                    .map_err(derr)?;
                self.state = 1;
            }
        }
        Ok(self.state != 2)
    }

    /// A step that cannot be in a graph comes: close the open run (a recorded one is made and launched).
    fn close(&mut self, graphs: &mut HashMap<(usize, usize, bool), Vec<(Vec<u64>, Graph)>>) -> Res<()> {
        if !self.on {
            return Ok(());
        }
        let was = std::mem::replace(&mut self.state, 0);
        let key = (self.no, self.rows, self.hold);
        self.no += 1;
        if was != 1 {
            return Ok(());
        }
        let mut g: cs::CUgraph = std::ptr::null_mut();
        unsafe { cs::cuStreamEndCapture(self.stream, &mut g) }.result().map_err(derr)?;
        let mut ex: cs::CUgraphExec = std::ptr::null_mut();
        let made = unsafe { cs::cuGraphInstantiateWithFlags(&mut ex, g, 0) }.result();
        let _ = unsafe { cs::cuGraphDestroy(g) };
        made.map_err(derr)?;
        let g = Graph(ex);
        unsafe { cs::cuGraphLaunch(g.0, self.stream) }.result().map_err(derr)?;
        let v = graphs.entry(key).or_default();
        if v.len() >= GRAPH_SIGS {
            v.remove(0);
        }
        v.push((self.sig.clone(), g));
        Ok(())
    }
}

impl Drop for GraphRun {
    /// A step that failed while a run was recorded leaves the stream out of capture.
    fn drop(&mut self) {
        if self.state == 1 {
            let mut g: cs::CUgraph = std::ptr::null_mut();
            unsafe {
                let _ = cs::cuStreamEndCapture(self.stream, &mut g);
                if !g.is_null() {
                    let _ = cs::cuGraphDestroy(g);
                }
            }
        }
    }
}

/// Why a run of layers `lo..hi` cannot take a looped stack: it holds a part of the core.
fn loop_cut_err(a: &LoopAdapter, lo: usize, hi: usize) -> String {
    let (cs, ce) = a.core();
    format!(
        "qwen4 cuda: the loop's core (layers {cs}..{}, T={} passes) is cut by a card's run of layers {lo}..{}: one card has to hold the whole core (CMF_CUDA_SPLIT names the cuts)",
        ce - 1,
        a.passes(),
        hi - 1
    )
}

/// The block drafter's sidecar and the target's embedding row of its mask token.
pub(crate) type FlashParts = (crate::dflash::Parts, Vec<f32>);

/// The device state of one sequence on one card: a run of the model's layers (all of them on a single
/// card), and on the last card the head.
struct Seg {
    k: Core,
    layers: Vec<LayerW>,
    /// The walk of a step over `layers`: each once in order, or under a loop adapter whose core this run holds
    /// the adapter's own walk (`LoopAdapter::schedule`: the core once a pass, the loop's acts between).
    sched: Vec<Visit>,
    /// The loop adapter, on the run that holds the core.
    lp: Option<LoopW>,
    /// The head's hyper-connection and the LM head: the segment that holds the last layer has them.
    head: Option<Hc>,
    lm: Option<DevMat>,
    arena: Arena,
    /// Indexer masks `[rows][mwords]`, grown on demand.
    maskb: Buf,
    held: u64,
    /// Keeps the mapped model (the pinned pages) alive until the arena is dropped.
    _keep: Option<Arc<cortiq_core::CmfModel>>,
    /// The tubes' matrices and descriptors.
    _tubes: (Vec<DevMat>, Option<Buf>),
    /// The buffer of `Core::head_jobs`.
    _head_jobs: Option<Buf>,
    /// The step's graphs (`CMF_QWEN_CUDA_GRAPH=1`, see `GraphRun`) by (run, rows, window), a few signatures each.
    graphs: HashMap<(usize, usize, bool), Vec<(Vec<u64>, Graph)>>,
    /// Partial-settle graphs (`CMF_QWEN_SETTLE_GRAPH=1`) by accepted row count `m`.
    settle_graphs: HashMap<usize, Vec<(Vec<u64>, Graph, Vec<Buf>)>>,
    /// (rows, window) whose last step without graphs kept every MoE layer on the lean route: no step of theirs
    /// waits for the host, so a graph may record it.
    lean_rows: HashSet<(usize, bool)>,
    /// Tokens the device state holds.
    pos: usize,
    /// The window (position, rows) a `spec` pass left to settle.
    pending: Option<(usize, usize)>,
    /// Host time (ms) the last pass took to queue its layers, before it waited for the card.
    launch_ms: f64,
    /// The MTP draft head (`CMF_QWEN_MTP=0` leaves it out).
    mtp: Option<MtpW>,
    /// Global index of this segment's first layer.
    l0: usize,
    /// The DFlash 2 block drafter of the sidecar beside the file (last card).
    flash: Option<dflash::Flash>,
    /// Tap staging on earlier cards when DFlash runs across multiple cards.
    tap_tx: Option<dflash::TapRelay>,
    /// Upstream tap receivers on the last card when DFlash runs across multiple cards.
    tap_rx: Vec<dflash::TapRecv>,
    /// Keep the stage rows of each chunk's last token (check mode).
    want_trace: bool,
    trace: Vec<(std::borrow::Cow<'static, str>, usize, Vec<f32>)>,
    /// The latent experts' bank (Edge0).
    lat: Option<LatBank>,
    /// Signalled on this segment's stream at the end of a piped `pass` so the next card waits without a host sync.
    done_ev: cs::CUevent,
    /// Signalled on this segment's stream after `s.ids` DtoH completes for `ids_pin`.
    head_ev: cs::CUevent,
    /// Pinned host bounce buffer for small-window logits D2H on the last card.
    logits_pin: Option<Pinned>,
    /// Pinned host bounce buffer for small-window predicted token ids D2H on the last card.
    ids_pin: Option<Pinned>,
    /// A sampled round's rows on their way to the host (`RowsPin`), made by the first such round.
    rows_pin: Option<RowsPin>,
    /// The next window's rows are drawn from on the host: send them down as soon as the head is through.
    want_rows: bool,
    /// The same rows cut to what a draw needs, and what the next window's draws ask for (`None`: whole rows).
    rows_top: Option<RowsTop>,
    want_top: Option<TopAsk>,
    want_pen: Option<Penalty>,
    /// The attention caches have their size for the whole context window (`ample_room`): they are never given back.
    ample: bool,
    ahead: Option<Ahead>,
    /// Slot index in `s.ple_all` for each layer that carries PLE weights.
    ple_slot: Vec<Option<usize>>,
    /// Elements per layer slot in `s.ple_all` (`SMALL_ROWS * pin_max`).
    ple_stride: usize,
    /// The teacher dump of `CMF_QWEN_TEACHER_DUMP` (the last card; see `Teacher`), None when it is off.
    teacher: Option<Teacher>,
    /// The conversations whose states the card holds beside the one in the layers.
    talks: talks::Talks,
}

unsafe impl Send for Seg {}

impl Drop for Seg {
    fn drop(&mut self) {
        // the stagers read the mapped model and write the arena: they stop before either goes
        self.arena.stagers = None;
        let _ = self.k.c.current();
        let _ = self.k.c.sync();
        let _ = unsafe { cu::stream::synchronize(self.k.dma.stream) };
        let _ = unsafe { cu::event::destroy(self.done_ev) };
        let _ = unsafe { cu::event::destroy(self.head_ev) };
        self.k.c.resident.fetch_sub(self.held, std::sync::atomic::Ordering::Relaxed);
    }
}

impl Seg {
    /// Place `layers` (a run of the model's layers, the first of them layer `l0` of the stack) on the card of
    /// `c`; with `last`, the head and the MTP head too. An `Err` leaves the model on the host path.
    #[allow(clippy::too_many_arguments)]
    fn new(c: &'static Ctx, globals: &Globals, layers: &[Layer], l0: usize, total_layers: usize, cfg: &Cfg, inv_freq: &[f32], n_cap: usize, mtp: Option<&MtpParts>, flash: Option<&FlashParts>, ring_slots: usize, last: bool) -> Res<Self> {
        // one user of the card at a time: the generic entry points take the same lock
        let _st = c.st.lock().unwrap();
        c.current()?;
        // what the card had free before this model, and one slab pool for its many small buffers
        let free0 = super::mem_free();
        let slabs = super::SlabScope::enter();
        let res0 = c.resident.load(std::sync::atomic::Ordering::Relaxed);
        // a kernel starts while the one before it drains: by default on compute capability 12 (Blackwell), where it
        // was measured; `CMF_QWEN_PDL=1` asks for it on 9.0, `=0` turns it off
        super::pdl_set(match std::env::var("CMF_QWEN_PDL").as_deref().map(str::trim) {
            Ok("1") => true,
            Ok("0") => false,
            _ => super::cc_major() >= 12,
        });
        let q = qf(c)?;
        if std::env::var("CMF_QWEN_NOP").is_ok_and(|v| v == "1") {
            super::nop_set(q.zero);
        }
        let (gw, ga) = prec();
        let ga = if ga == Gemm::Half { Gemm::Tf32 } else { ga };
        let half = gw == Gemm::Half;
        let es = if half { 2 } else { 4 };
        let g = &cfg.gdn;
        let first = layers.first().ok_or_else(|| "qwen4 cuda: no layers".to_string())?;
        // latent layers (Edge0) keep their experts out of the arena, which then serves the MTP head alone:
        // its geometry is the head's (or Qwen's 640-wide q4tp experts without a head)
        let latent = layers.iter().any(|l| l.latent.is_some());
        if latent && !layers.iter().all(|l| l.latent.is_some()) {
            return Err("qwen4 cuda: latent and full-width layers mixed".into());
        }
        let arena_moe = if latent { mtp.map(|p| &p.layer.moe) } else { Some(&first.moe) };
        let ne = first.moe.experts.len();
        let inter = arena_moe.and_then(|m| m.experts.first()).map_or(if latent { 640 } else { 0 }, |e| e.gate_proj.rows());
        let h = cfg.hidden;
        if ne == 0 || inter == 0 || !h.is_multiple_of(32) || !inter.is_multiple_of(32) || cfg.compress_ratio == 0 {
            return Err("qwen4 cuda: unexpected expert shapes".into());
        }
        // an 8-bit file's routed experts are tubes when they fit beside ~8 GiB of the stack and the states of the other
        // conversations; otherwise (`CMF_QWEN_TUBE_ARENA=1` or constrained VRAM) they run through the `GB_Q8` arena
        // while keeping the small shared experts resident on the card. The arena has the kernels of `ask()`: where those
        // are on it is the faster of the two and takes all of them (`CMF_QWEN_TUBE_ARENA=0`: tubes where they fit).
        let tube_bytes: u64 = layers
            .iter()
            .flat_map(|l| l.moe.experts.iter())
            .filter(|f| whole8(f))
            .map(|f| (f.gate_proj.rows() * f.gate_proj.cols() + f.up_proj.rows() * f.up_proj.cols() + f.down_proj.rows() * f.down_proj.cols()) as u64)
            .sum();
        let q8_arena = if tube_bytes > 0 {
            let force = std::env::var("CMF_QWEN_TUBE_ARENA").map_or(ask() && (h, inter) == (2048, 512), |v| v.trim() == "1");
            let free = super::mem_free().unwrap_or(u64::MAX);
            let cap = std::env::var("CMF_GPU_VRAM_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(free, |mb| free.min(mb << 20));
            let short = tube_bytes + (8 << 30) + (talks::talks_asked() as u64 - 1) * (640 << 20) > cap;
            if short {
                eprintln!(
                    "qwen4 cuda: 8-bit routed experts ({:.1} GiB) exceed card budget ({:.1} GiB); using GB_Q8 Arena{}",
                    tube_bytes as f64 / (1u64 << 30) as f64,
                    cap as f64 / (1u64 << 30) as f64,
                    if zero_copy() { " + ZeroCopy" } else { "" }
                );
            }
            force || short
        } else {
            false
        };
        // the experts' gate and up: q2tp (the 2-bit codec), q4tp, NVFP4, or raw q8_2f in arena mode
        let gbits = match arena_moe.and_then(|m| m.experts.first()) {
            Some(e) if e.gate_proj.mapped_q2tp().is_some() => 2,
            Some(e) if e.gate_proj.is_nvfp4() => GB_NV,
            Some(e) if q8_arena && whole8(e) => GB_Q8,
            _ => 4,
        };
        let d = Dims {
            h,
            hc: cfg.hc,
            w: h * cfg.hc,
            eps: cfg.eps,
            gdn_eps: g.rms_eps,
            nv: g.num_v_heads,
            nk: g.num_k_heads,
            dk: g.key_head_dim,
            dv: g.value_head_dim,
            kk: g.conv_kernel,
            c_dim: g.conv_dim(),
            nh: cfg.n_heads,
            kvh: cfg.n_kv_heads,
            hd: cfg.head_dim,
            groups: cfg.n_heads / cfg.n_kv_heads.max(1),
            ih: cfg.index_heads,
            idim: cfg.index_dim,
            keep: cfg.index_budget / cfg.compress_ratio,
            cr: cfg.compress_ratio,
            rot: cfg.rotary_dim,
            nfreq: inv_freq.len(),
            ne,
            inter,
            sgu: match gbits {
                2 => q2_bytes(inter, h),
                GB_NV => nv_bytes(inter, h),
                GB_Q8 => q8_bytes(inter, h),
                _ => q4_bytes(inter, h),
            },
            sd: match gbits {
                GB_NV => nv_bytes(h, inter),
                GB_Q8 => q8_bytes(h, inter),
                _ => q4_bytes(h, inter),
            },
            gbits,
            vocab: globals.lm_head.rows(),
            ple_k: cfg.ple_kernel.max(1),
            ple_dil: cfg.ple_dilation.max(1),
        };
        let topk = layers.iter().map(|l| l.moe.top_k.min(ne)).max().unwrap_or(1).max(1);
        let refuse = [
            (d.dk != 128, "GDN key head dim is not 128"),
            (d.dv > 256 || d.hd > 256 || d.idim > 256, "a head wider than 256"),
            (!g.output_gate_sigmoid, "GDN output gate is not a sigmoid"),
            (cfg.index_kv_heads != 1, "more than one indexer key head"),
            (d.kvh == 0 || !d.nh.is_multiple_of(d.kvh.max(1)), "query heads do not divide by key heads"),
            (ne > 1024 || topk > 32, "more than 1024 experts or top-k above 32"),
            (n_cap == 0 || n_cap > MAX_CHUNK, "chunk size out of range"),
            (d.c_dim != 2 * d.nk * d.dk + d.nv * d.dv, "GDN conv width"),
            (d.keep == 0 || d.ih == 0 || d.idim == 0, "indexer budget"),
            (globals.lm_head.cols() != h, "LM head width"),
            (inv_freq.is_empty(), "no rotary frequencies"),
        ];
        if let Some((_, why)) = refuse.iter().find(|(bad, _)| *bad) {
            return Err(format!("qwen4 cuda: {why}"));
        }
        // A looped stack (`qwen4_loop`): the run that holds the core walks it once a pass; a run before or after
        // the core walks its layers once, as a stock stack does. The anchor, the exits and every pass's state
        // are one card's, so a run with a part of the core is refused.
        let looped = match globals.looped.as_ref() {
            Some(a) => {
                let (cs, ce) = a.core();
                match crate::qwen4_loop::core_run(&[l0, l0 + layers.len()], (cs, ce)) {
                    Some(_) => Some(a),
                    None if ce <= l0 || cs >= l0 + layers.len() => None,
                    None => return Err(loop_cut_err(a, l0, l0 + layers.len())),
                }
            }
            None => None,
        };

        let range = std::env::var_os("CMF_QWEN_CUDA_RANGE").is_some();
        let tape = tape_rows(n_cap);
        let mut b =
            Build { c, q, half, held: 0, wq_elems: 16, q4t: 0, small16: [0; 2], range, li: 0, tape, tube_desc: Vec::new(), tube_keep: Vec::new(), q8_arena };
        let mut lws = Vec::with_capacity(layers.len());
        let (mut r_max, mut lr_max, mut pin_max, mut hist_max, mut rl_max) = (1usize, 1usize, 16usize, 1usize, 1usize);
        let mut ple_slot: Vec<Option<usize>> = Vec::with_capacity(layers.len());
        let mut n_ple = 0usize;
        // what the card holds by kind, for the load report: hyper-connections, GDN, QSA, PLE, routers and
        // shared experts, LM head, MTP head, prompt scratch, tables, the loop adapter with its step rows; and the
        // GDN and QSA layers there are
        let mut mem = [0u64; 10];
        let (mut n_gdn, mut n_qsa) = (0usize, 0usize);
        // the extra passes' state sets of a looped stack's core layers, by the layer's mixer
        let (mut loop_gdn, mut loop_qsa) = (0usize, 0usize);
        let mut lat_dims: Option<(usize, usize, usize)> = None;
        for (li, l) in layers.iter().enumerate() {
            b.li = li;
            let h0 = b.held;
            let attn = b.hc(&l.attn_hc, &d, true)?;
            let mlp = b.hc(&l.mlp_hc, &d, true)?;
            mem[0] += b.held - h0;
            let h0 = b.held;
            let (mix, kind) = match &l.mixer {
                Mixer::Gdn(w) => (Mix::Gdn(b.gdn(w, &d)?), 1),
                Mixer::Qsa(w) => (Mix::Qsa(Box::new(b.qsa(w, &d)?)), 2),
            };
            // a core layer under the per-loop cache: a state of its own for every extra pass
            let mut alt = Vec::new();
            if let Some(a) = looped
                && (a.core().0..a.core().1).contains(&(l0 + li))
            {
                for _ in 0..a.extra_sets() {
                    alt.push(b.state_set(&mix, &d)?);
                }
            }
            mem[kind] += b.held - h0;
            if kind == 1 {
                n_gdn += 1;
                loop_gdn += alt.len();
            } else {
                n_qsa += 1;
                loop_qsa += alt.len();
            }
            let h0 = b.held;
            let ple = match &l.ple {
                Some(p) => Some(b.ple(p, &d)?),
                None => None,
            };
            mem[3] += b.held - h0;
            let h0 = b.held;
            let (moe, lat) = match &l.latent {
                Some(lt) => {
                    let (lw, ph) = b.moe_lat(&l.moe, lt, &d)?;
                    lat_dims = Some((lw.l, lw.groups, lw.ff));
                    (ph, Some(lw))
                }
                None => (b.moe(&l.moe, &d, d.ne)?, None),
            };
            mem[4] += b.held - h0;
            r_max = r_max.max(attn.r).max(mlp.r);
            lr_max = lr_max.max(attn.lr).max(mlp.lr);
            rl_max = rl_max.max(moe.r);
            if let Some(p) = &ple {
                pin_max = pin_max.max(p.pin);
                hist_max = hist_max.max((d.ple_k - 1) * d.ple_dil * d.w);
                ple_slot.push(Some(n_ple));
                n_ple += 1;
            } else {
                ple_slot.push(None);
            }
            lws.push(LayerW { attn, mlp, mix, ple, moe, lat, alt });
        }
        let h0 = b.held;
        let head = if last { Some(b.hc(&globals.head_hc, &d, false)?) } else { None };
        mem[0] += b.held - h0;
        if let Some(head) = &head {
            r_max = r_max.max(head.r);
            lr_max = lr_max.max(head.lr);
        }
        let lm = if !last {
            None
        } else {
            let t = &globals.lm_head;
            let kind = if t.mapped_q8_2f().is_some() {
                7u8
            } else if t.mapped_q4tp().is_some() {
                6u8
            } else {
                return Err("qwen4 cuda: the LM head is neither q8_2f nor q4tp".into());
            };
            let bytes = t.mapped_bytes().ok_or_else(|| "qwen4 cuda: the LM head has no file bytes".to_string())?;
            let m = dev_mat(kind, bytes, t.rows(), t.cols())?;
            b.held += m.held;
            mem[5] += m.held;
            Some(m)
        };
        let invf = b.f32buf(inv_freq)?;
        let mpos = b.i32buf(&vec![0i32; 3 * ctx_cap() + 1])?;
        let h0 = b.held;
        // the MTP draft head, if the file carries one that fits this path
        let mtp_w = match mtp {
            Some(p) => match b.mtp(p, &d, layers.len(), globals) {
                Ok(m) => {
                    r_max = r_max.max(m.lw.attn.r).max(m.lw.mlp.r).max(m.mixer.r);
                    lr_max = lr_max.max(m.lw.attn.lr).max(m.lw.mlp.lr).max(m.mixer.lr);
                    rl_max = rl_max.max(m.lw.moe.r);
                    Some(m)
                }
                Err(e) => {
                    eprintln!("qwen4 cuda: the MTP head stays off: {e}");
                    None
                }
            },
            None => None,
        };
        // the block drafter, where the sidecar is one this stack takes
        let flash_w = flash.filter(|_| last && looped.is_none()).and_then(|(p, mask)| {
            let held = b.held;
            b.flash(p, &d, total_layers, mask).map_err(|e| eprintln!("qwen4 cuda: the DFlash drafter stays off: {e}")).ok().or_else(|| {
                b.held = held;
                None
            })
        });
        if let Some(f) = &flash_w {
            let (r, lr) = f.ranks();
            (r_max, lr_max) = (r_max.max(r), lr_max.max(lr));
        }
        // the drafts' own small copy of the vocabulary head
        let scan = lm.as_ref().filter(|_| mtp_w.is_some() || flash_w.is_some()).and_then(|m| {
            let file = layers.first().and_then(|l| l.moe.experts.first()).and_then(|f| f.gate_proj.model_arc());
            b.head_scan(m, file.as_ref().and_then(|f| f.vocab.as_deref()))
        });
        let tap_tx = if !last && looped.is_none() {
            flash.and_then(|(p, _)| {
                let held = b.held;
                b.flash_relay(p, &d, total_layers, l0, l0 + layers.len(), ring_slots)
                    .map_err(|e| eprintln!("qwen4 cuda: the DFlash tap relay stays off: {e}"))
                    .ok()
                    .flatten()
                    .or_else(|| {
                        b.held = held;
                        None
                    })
            })
        } else {
            None
        };
        mem[6] += b.held - h0;
        let topk = topk.max(mtp_w.as_ref().map_or(1, |m| m.lw.moe.topk));
        // the 8-bit tubes of a hot file: the descriptors the units point at
        let tube_host = b.tube_desc.clone();
        let tube_buf = if tube_host.is_empty() { None } else { Some(b.f32buf_u64(&tube_host)?) };
        // the lean path's units: two of four rows for every expert of the widest layer, and the shared expert's
        let head_ne = mtp_w.as_ref().map_or(0, |m| m.lw.moe.ne);
        let lean_units = SMALL_ROWS * (topk + 1) + 2;

        // a card that cannot spare the prompt scratch: sub-batches, score buffers and chunks shrink
        // (`CMF_QWEN_CUDA_LEAN=1` forces, `=0` forbids)
        let lean = match std::env::var("CMF_QWEN_CUDA_LEAN").ok().as_deref().map(str::trim) {
            Some("1") => true,
            Some("0") => false,
            _ => lean_card(),
        };
        let lean_nv = lean && lean_scratch_on() && d.gbits == GB_NV && prompt_grouped(c);
        let (xr, xb, sbuf_b, ds_b) = if lean_nv {
            (XR / 4, XB / 4, 96 << 20, DS_BUDGET / 4)
        } else if lean {
            // (a whole chunk's places, so that the card lays its units out itself: `moe_grouped_dev`)
            let places = if group_dev_on() && prompt_grouped(c) && matches!(d.gbits, 2 | 4 | GB_Q8) { n_cap * (topk + 1) * d.h * 4 } else { 0 };
            (XR / 4, XB / 4, (SBUF / 4).max(places.min(SBUF)), DS_BUDGET / 4)
        } else {
            (XR, XB, SBUF, DS_BUDGET)
        };
        let n = n_cap;
        let ow = (d.nv * d.dv).max(d.nh * d.hd);
        let s1w = d.c_dim.max(d.nh * 2 * d.hd).max(d.w);
        let mixw = d.w.max(d.c_dim).max(d.ih * d.idim);
        let tune = Tune::from_env();
        let h0 = b.held;
        let s = Scratch {
            emb: b.buf(n * d.h * 4)?,
            hyper: b.buf(n * d.w * 4)?,
            normed: b.buf(n * d.w * 4)?,
            normed_h: b.buf(n * d.w * es)?,
            low: b.buf(n * r_max * 4)?,
            lowh: b.buf((n * lr_max * es).max(n.min(SMALL_ROWS) * lr_max * 4))?,
            // the q8 down's chunk can be the smaller one (a multiple of 16), so the chunk count the larger
            hcp: {
                let cw0 = if hc_q8() { hcq_cw(&tune).min(tune.cw) } else { tune.cw };
                let cw_min = if hc_q8() && hc_tc() { cw0.min(HC_TC_CW) } else { cw0 }.min(d.w);
                // (and the norms and inject weights behind the parts of `hc_mix_two`)
                b.buf((d.w.div_ceil(cw_min) * r_max + 4 * d.hc) * n.min(SMALL_ROWS) * 4)?
            },
            iw: b.buf(n * d.hc * 4)?,
            tick: b.zeroed(1024)?,
            mix: b.buf(n * mixw * 4)?,
            s1: b.buf(n * s1w * 4)?,
            folded: b.buf(n * d.h * 4)?,
            folded_h: b.buf(n * d.h * es)?,
            blk: b.buf(n * d.h * 4)?,
            z: b.buf(n * ow * 4)?,
            qo: b.buf(n * ow * 4)?,
            qq: b.buf(n * ow * 4)?,
            ofh: b.buf((n * ow * es).max(n.min(SMALL_ROWS) * ow * 4))?,
            ab: b.buf(n * 2 * d.nv * 4)?,
            gb: b.buf(n * 2 * d.nv * 4)?,
            kraw: b.buf(n * d.kvh * d.hd * 4)?,
            // a position a conversation of a joint window
            qsa_pos: b.buf(4 * SMALL_ROWS + 32)?,
            qsa_keep: b.buf(QSA_BLOCKS / 8 * SMALL_ROWS + (QSA_BLOCKS + 1) * 4)?,
            qsa_hist: b.zeroed(IX_BINS * IX_ROWS)?,
            xg_cnt: b.zeroed(2 * XG_NE)?,
            iq: b.buf(n * d.ih * d.idim * 4)?,
            sbuf: b.buf(sbuf_b)?,
            sc: b.buf(ds_b / d.ih + 4096)?,
            ple_in: b.buf(n * pin_max * 4)?,
            ple_all: b.buf(n_ple.max(1) * SMALL_ROWS * pin_max * 4)?,
            ple_h: b.buf(n * pin_max * es)?,
            logits: b.buf(n * rl_max * 4)?,
            picks: b.buf(n * topk * 4)?,
            wts: b.buf(n * topk * 4)?,
            rowtok: b.buf(xr * 4)?,
            tokrow: b.buf(n * topk * 4)?,
            slots: b.buf((xb * 8).max(512 * unit_words() * 4).max(tape.max(SMALL_ROWS) * (topk + 1) * (unit_words() + 1) * 4).max((lean_units * unit_words() + SMALL_ROWS * (topk + 1)) * 4))?,
            units_meta: b.zeroed(16)?,
            xq8: b.buf(SMALL_ROWS * (d.h / 32) * 48)?,
            xg: b.buf(if lean_nv { 16 } else { xr * d.h * es })?,
            g: b.buf((if lean_nv { 0 } else { xr * d.inter * es }).max(n.max(tape.max(SMALL_ROWS) * (topk + 1) * unit_rows()).max(lean_units * unit_rows()) * d.inter * 4))?,
            u: b.buf(if lean_nv { n * d.inter * 4 } else { (xr * d.inter * es).max(n * d.inter * 4) })?,
            ah: b.buf(if lean_nv { n * d.inter * es } else { xr.max(n) * d.inter * es })?,
            d: b.buf((if lean_nv { 0 } else { xr * d.h * es }).max(n.max(tape.max(SMALL_ROWS) * (topk + 1) * unit_rows()).max(lean_units * unit_rows()) * d.h * 4))?,
            wg: b.buf(if lean_nv { 20 << 20 } else { xb * d.inter * d.h * es })?,
            wu: b.buf(if lean_nv { 20 << 20 } else { xb * d.inter * d.h * es })?,
            wd: b.buf(if lean_nv { 4 << 20 } else { xb * d.inter * d.h * es })?,
            wq: b.buf(b.wq_elems * es)?,
            out: b.buf(SMALL_ROWS * d.vocab * 4)?,
            ids: b.buf(n.max(SMALL_ROWS) * 4)?,
            score: b.buf(3 * n.max(SMALL_ROWS) * 4)?,
            lxl: b.buf(lat_dims.map_or(16, |(l, g, _)| n * g * l * 4))?,
            lxlh: b.buf(lat_dims.map_or(16, |(l, g, _)| n * g * l * es))?,
            lacc: b.buf(lat_dims.map_or(16, |(l, g, _)| n * g * l * 4))?,
            lacch: b.buf(lat_dims.map_or(16, |(l, g, _)| n * g * l * es))?,
            lact: b.buf(lat_dims.map_or(16, |(_, _, ff)| LAT_PICKS.max(tape.max(SMALL_ROWS) * topk) * ff * 4))?,
            ly: b.buf(lat_dims.map_or(16, |(l, _, _)| LAT_PICKS.max(tape.max(SMALL_ROWS) * topk) * l * 4))?,
            lf: b.buf(3 * xb * 4 + 64)?,
            lmask: b.buf(64)?,
            lpart: b.buf(lat_dims.map_or(16, |(_, g, _)| g * SMALL_ROWS * d.h * 4))?,
            lyc: b.buf(lat_dims.map_or(16, |(l, _, _)| n * topk * l * 4))?,
            lrp: b.buf(xr * 4)?,
            lunits: b.buf(lat_dims.map_or(16, |_| (n * topk / 64 + d.ne + 1) * 16))?,
            lrt: b.buf(lat_dims.map_or(16, |_| n * topk * 4))?,
            lrk: b.buf(lat_dims.map_or(16, |_| n * topk * 4))?,
            lah: b.buf(lat_dims.map_or(16, |(_, _, ff)| n * topk * ff * 2))?,
        };
        mem[7] += b.held - h0;
        // the loop adapter: its planes and gates, and the rows of a step (under the last-loop cache one row,
        // see `Seg::run`)
        let h0 = b.held;
        // the walk of a step: every layer once in order, or the adapter's own walk around the core
        let sched: Vec<Visit> = match looped {
            Some(a) => a.schedule(l0, layers.len()),
            None => (0..layers.len()).map(|li| Visit::Layer { li, pass: 0 }).collect(),
        };
        let lp = match looped {
            Some(a) => Some(b.loop_w(a, &d, l0, &sched, if a.kv() == KvPolicy::LastLoop { 1 } else { n })?),
            None => None,
        };
        mem[9] += b.held - h0;
        // the states of the conversations answered at once: before the arena, which takes what is left
        let h0 = b.held;
        let many = if looped.is_some() || latent || std::env::var_os("CMF_QWEN_TEACHER_DUMP").is_some() { 1 } else { talks::talks_asked() };
        let talks = b.talks(&lws, mtp_w.as_ref(), flash_w.as_ref(), &d, many)?;
        if many > 1 {
            eprintln!("qwen4 cuda: room for {many} conversations at once, {:.0} MiB for the states of {}", (b.held - h0) as f64 / (1u64 << 20) as f64, many - 1);
        }
        mem[8] += b.held - h0;
        let h0 = b.held;
        let maskb = b.buf(n * 64 * 4)?;

        // The arena takes what the card has left, as the driver reports it,
        // less what a session grows into (the attention state of a long
        // prompt, `CMF_QWEN_CUDA_GROW_MB`); under `CMF_GPU_VRAM_MB` no more
        // than that budget less the driver's context and what is taken so far.
        let slot = 2 * d.sgu + d.sd;
        let mib = |v: u64| v as f64 / (1u64 << 20) as f64;
        // Unnamed, the reserve is 1024 MiB for the stack's own attention caches (the MTP head's with them); the
        // caches of a looped stack's extra passes grow with the positions as those do, so it scales with them.
        let grow = match std::env::var("CMF_QWEN_CUDA_GROW_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
            Some(mb) => mb << 20,
            // the caches at the context window, and 1024 MiB at least (the prompt's own scratch grows too)
            None => crate::qwen4_loop::grow_reserve(1024 << 20, n_qsa + usize::from(mtp_w.is_some()), loop_qsa).max(
                qsa_grow_bytes(n_qsa + usize::from(mtp_w.is_some()) + loop_qsa, d.kvh * d.hd, d.idim, d.cr, ctx_cap()) + (256 << 20),
            ),
        };
        let free1 = super::mem_free();
        let vram_mb = std::env::var("CMF_GPU_VRAM_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        // what may still go on the card with `f` of it free (`f0` at the start)
        let left = |f: u64, f0: u64, grow: u64| -> u64 {
            let spare = f.saturating_sub((96 << 20) + grow);
            match vram_mb {
                Some(mb) => spare.min((mb << 20).saturating_sub(CTX_BYTES + (32 << 20) + res0 + f0.saturating_sub(f) + grow)),
                None => spare,
            }
        };
        // an elastic arena (`elastic_on`) leaves the caches' growth no reserve: they take its slots when they need them
        let tubes_only = !q8_arena && layers.iter().all(|l| l.moe.experts.iter().all(whole8));
        // (zero copy maps the experts outside the arena at load: one the arena gives up later has no mapping)
        let elastic = elastic_on() && !zero_copy() && !latent && !tubes_only && free0.is_some() && free1.is_some();
        let arena_grow = if elastic { elastic_reserve().min(grow) } else { grow };
        let room_for = |g: u64| match (free0, free1) {
            (Some(f0), Some(f1)) => left(f1, f0, g),
            _ => vram_budget().saturating_sub(c.resident.load(std::sync::atomic::Ordering::Relaxed) + b.held + (512 << 20) + g),
        };
        let (room, room_plain) = (room_for(arena_grow), room_for(grow));
        let mut slots = (room / slot as u64) as usize;
        if let Some(mb) = std::env::var("CMF_QWEN_CUDA_ARENA_MB").ok().and_then(|v| v.parse::<usize>().ok()) {
            slots = slots.min((mb << 20) / slot);
        }
        // every expert of these layers and the MTP head's beside them: the head keeps its experts for good
        // (`warm_mtp`), and under the backbone's count alone they pushed as many backbone experts out for good
        // (an 8-bit file's experts are tubes: its arena is a token one)
        let all = if tubes_only { head_ne.max(16) } else { ne * layers.len() + if hold_all() { head_ne } else { 0 } };
        slots = slots.min(all);
        if latent {
            // the arena holds the MTP head's experts only: all of them, the head routes over every one
            slots = slots.min(head_ne.max(16));
        }
        let least = if latent { head_ne } else if tubes_only { 1 } else { ne.max(256).min(ne * layers.len()) };
        if slots < least {
            return Err(format!("qwen4 cuda: room for {slots} experts only, a layer has {ne}"));
        }
        // one layer's experts of staging (`CMF_QWEN_CUDA_STAGE=0`: the driver's own)
        let stage_cap = ne.min(slots);
        let stage = if std::env::var("CMF_QWEN_CUDA_STAGE").is_ok_and(|v| v.trim() == "0") { None } else { Pinned::new(stage_cap * slot) };
        let tbl_rows = layers.len() + usize::from(mtp_w.is_some());
        let tbl_stride = ne.max(head_ne);
        let mut tbl_ne = vec![ne; layers.len()];
        if mtp_w.is_some() {
            tbl_ne.push(head_ne);
        }
        let tbl = b.buf(tbl_rows * tbl_stride * 8)?;
        let tube_tbl = if let Some(tb) = &tube_buf
            && tube_lean_on()
            && (lws.iter().any(|l| l.moe.all_tubes) || mtp_w.as_ref().is_some_and(|m| m.lw.moe.all_tubes))
        {
            let mut host_tbl = vec![0u64; tbl_rows * tbl_stride];
            for (li, lw) in lws.iter().enumerate() {
                for (e, &t) in lw.moe.tubes.iter().enumerate() {
                    if t >= 0 {
                        host_tbl[li * tbl_stride + e] = tb.ptr + t as u64 * 72;
                    }
                }
            }
            if let Some(m) = &mtp_w {
                for (e, &t) in m.lw.moe.tubes.iter().enumerate() {
                    if t >= 0 && m.li < tbl_rows {
                        host_tbl[m.li * tbl_stride + e] = tb.ptr + t as u64 * 72;
                    }
                }
            }
            Some(b.f32buf_u64(&host_tbl)?)
        } else {
            None
        };
        let tube_tbl_stride = if tube_tbl.is_some() { tbl_stride } else { 0 };
        mem[8] += b.held - h0;
        let buf = match elastic.then(|| VmMem::new(slots * slot, slots * slot, c.ordinal)) {
            Some(Ok(vm)) => {
                b.held += vm.mapped() as u64;
                ArenaMem { ptr: vm.ptr, _plain: None, vm: Some(vm) }
            }
            other => {
                if let Some(Err(e)) = other {
                    // the reserve comes back: the caches will grow beside the arena
                    eprintln!("qwen4 cuda: the elastic arena is refused ({e}); one allocation and the reserve instead");
                    let cap = (room_plain / slot as u64) as usize;
                    slots = slots.min(cap.max(least));
                }
                let one = b.buf(slots * slot)?;
                ArenaMem { ptr: one.ptr, _plain: Some(one), vm: None }
            }
        };
        // the latent experts' bank: what the card has left after the arena, less what a session grows into
        let lat_bank = match lat_dims {
            Some((l, _, ff)) => {
                let pad = |n: usize| n.div_ceil(16) * 16;
                let pg = cortiq_core::nvfp4::nbytes(ff, l).ok_or("qwen4 cuda: latent expert size")?;
                let pd = cortiq_core::nvfp4::nbytes(l, ff).ok_or("qwen4 cuda: latent expert size")?;
                let lslot = 2 * pad(pg) + pad(pd);
                let total = ne * layers.len();
                let free2 = super::mem_free();
                let room = match (free0, free2) {
                    (Some(f0), Some(f2)) => {
                        let spare = f2.saturating_sub((96 << 20) + grow);
                        match std::env::var("CMF_GPU_VRAM_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
                            Some(mb) => spare.min((mb << 20).saturating_sub(CTX_BYTES + (32 << 20) + res0 + f0.saturating_sub(f2) + grow)),
                            None => spare,
                        }
                    }
                    _ => vram_budget().saturating_sub(c.resident.load(std::sync::atomic::Ordering::Relaxed) + b.held + (512 << 20) + grow),
                };
                let mut nb = ((room / lslot as u64) as usize).min(total);
                if let Some(cap) = lat_bank_cap() {
                    nb = nb.min(cap);
                }
                let (mut dstage, mut pstage, mut ev) = (None, Vec::new(), Vec::new());
                if nb < total {
                    // a prompt batch's experts outside the bank come up through its own slots
                    let st = LAT_STAGE.max(xb) * lslot;
                    nb = nb.min((room.saturating_sub(st as u64) / lslot as u64) as usize);
                    dstage = Some(b.buf(st)?);
                    for _ in 0..2 {
                        pstage.push(Pinned::new(st).ok_or("qwen4 cuda: no page-locked memory for the latent staging")?);
                        ev.push(cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr)?);
                    }
                }
                let buf = b.buf(nb.max(1) * lslot)?;
                Some(LatBank {
                    buf,
                    slot: lslot,
                    pg,
                    pd,
                    n: nb,
                    total,
                    host: HostScratch::new(),
                    dstage,
                    pstage,
                    ev,
                    flip: 0,
                    hits: 0,
                    miss: 0,
                    wait_ms: 0.0,
                    host_ms: 0.0,
                    staged: 0,
                    stage_ms: 0.0,
                    prof: std::env::var("CMF_QWEN_LAT_PROFILE_SAVE").ok().map(|p| (p, vec![0u32; total], 0u64)),
                    ne,
                })
            }
            None => None,
        };
        // the draft chain's embedding table on Ampere and later, from what the experts left (a card that holds
        // them all has the room; one that does not keeps the host chain rather than lose slots to it); by default
        // for Qwen4-35B-A3B only, where it was measured (`CMF_QWEN_MTP_DEVICE_DRAFT=1` asks for it on the rest)
        let mut mtp_w = mtp_w;
        if let Some(m) = mtp_w.as_mut()
            && m.embed.is_none()
            && arch_major(c) >= 8
            && crate::qwen4_exp::measured_switch("CMF_QWEN_MTP_DEVICE_DRAFT")
            && lm.as_ref().is_some_and(|l| l.kind == 7)
            && let (Some(f0), Some(f2)) = (free0, super::mem_free())
            && left(f2, f0, grow) >= (globals.embed.rows() * (globals.embed.cols() + 4) + 4 * globals.embed.cols()) as u64 + (64 << 20)
            && let Some(em) = draft_embed(globals)
        {
            b.held += em.held;
            mem[6] += em.held;
            m.embed = Some(em);
        }
        // zero copy with swaps carries its swaps on the stagers' streams, beside the windows (`Arena::zc_adapt`)
        let stagers = if zc_swaps() {
            Stagers::start(c, slot, d.sgu, 2, 256)
        } else if cpu_experts() {
            Stagers::start(c, slot, d.sgu, 0, 64)
        } else {
            None
        };
        let mut arena = Arena {
            stagers,
            buf,
            slot,
            n: slots,
            n0: slots,
            used: 0,
            key: vec![u32::MAX; slots],
            last: vec![0; slots],
            map: HashMap::new(),
            nl: (layers.len() + usize::from(mtp_w.is_some())) as u64,
            pass: 0,
            stage,
            stage_cap,
            pending: false,
            pool: CopyPool::new(),
            spare: Vec::new(),
            admitted: 0,
            evicted: 0,
            stage_ms: 0.0,
            units: 0,
            pairs: 0,
            pins: None,
            mate: None,
            sticky_from: u32::MAX,
            adapted: false,
            asked: (Vec::new(), u64::MAX, 0),
            once: lp.is_none(),
            prot: vec![false; slots],
            hist: vec![0; layers.len() * ne],
            hist_ne: ne,
            hist_on: true,
            masked: false,
            tbl,
            tbl_stride,
            tbl_ne,
            tbl_held: vec![0; tbl_rows],
            tbl_epoch: 0,
            heat: vec![0.0; layers.len() * ne + head_ne],
            heat_at: vec![0; layers.len() * ne + head_ne],
            unpinned: 0,
            inflight: HashSet::new(),
            free: Vec::new(),
            bg_spare: Vec::new(),
            bg_dry: (u64::MAX, 0),
            staged: 0,
            landed: 0,
            queue_full: 0,
            head_host: false,
            zc: Vec::new(),
            zc_dev: Vec::new(),
            zc_dsc: None,
            zc_ready: Vec::new(),
            zc_full: false,
            tier: None,
            zc_use: None,
            zc_miss: None,
            zc_score: Vec::new(),
            zc_round: 0,
            whole: false,
            whole_at: 0,
            cpu_rows: 0,
            cpu_experts: 0,
            cpu_ms: 0.0,
            lfu: TinyLfu::new(slots),
            lfu_on: tinylfu_on(),
            host_ms: [0.0; 5],
            host_layers: 0,
            host_at: None,
            host: HostScratch::new(),
            shared: None,
            beside: false,
            epoch: 1,
        };
        // every expert of these layers goes in at load when the arena holds them all with the MTP head's beside
        // them: the first request meets no misses, and the backbone's route never waits for the host
        // (`Arena::whole`); `CMF_QWEN_HOLD_ALL=0` leaves the arena to fill by use
        if tubes_only {
            let n = b.tube_desc.len() / 9;
            eprintln!(
                "qwen4 cuda: the 8-bit experts of {} layers on {} as tubes ({n} experts, {:.1} GiB)",
                layers.len(),
                c.name,
                (n * 3 * d.inter * d.h) as f64 / (1u64 << 30) as f64
            );
        } else if hold_all() && !latent && slots >= all {
            let t0 = Instant::now();
            let mut slot_of = vec![0u64; ne];
            for (li, l) in layers.iter().enumerate() {
                // a hot expert is read from its tube, not from a slot
                let order: Vec<usize> = (0..ne).filter(|&e| is_arena_exp(&l.moe.experts[e], &d)).collect();
                arena.admit_layer(li, &order, &l.moe.experts, &d, c, &mut slot_of)?;
                c.sync()?;
                arena.pending = false;
            }
            eprintln!(
                "qwen4 cuda: every routed expert of {} layers on {} ({} experts, {:.1} GiB) in {:.1}s",
                layers.len(),
                c.name,
                arena.admitted,
                (arena.admitted as usize * slot) as f64 / (1u64 << 30) as f64,
                t0.elapsed().as_secs_f64()
            );
            (arena.admitted, arena.evicted, arena.stage_ms) = (0, 0, 0.0);
        }
        // the pinned expert pages (`Dev::prefill`) need the mapped model to outlive them
        let keep = layers.first().and_then(|l| l.moe.experts.first()).and_then(|f| f.gate_proj.model_arc());
        let done_ev = cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr)?;
        let head_ev = cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr)?;
        let logits_pin = if last { Pinned::new(d.vocab * 4) } else { None };
        let ids_pin = if last { Pinned::new(SMALL_ROWS * 4) } else { None };
        // the vocabulary head's `mv_multi` jobs, one a row of `s.out`, built once: a token no longer allocates
        // and frees them (each a wait for the card)
        let head_jobs = match lm.as_ref() {
            Some(m) => {
                let mut jobs = Vec::with_capacity(SMALL_ROWS);
                for r in 0..SMALL_ROWS {
                    let mut blk = 0u32;
                    push_job(&mut jobs, &mut blk, m, s.out.ptr + (r * d.vocab * 4) as u64, 0);
                }
                let jb = Buf::from_slice(&jobs)?;
                b.held += jb.bytes as u64;
                Some(jb)
            }
            None => None,
        };
        // page-locked staging of a step's host rows (its embedding rows, its n-gram rows) and of its logits
        // (`CMF_QWEN_UP_PIN=0`: the pageable copies)
        let up = if std::env::var("CMF_QWEN_UP_PIN").is_ok_and(|v| v.trim() == "0") { None } else { UpPin::new(SMALL_ROWS * d.h.max(pin_max) * 4) };
        let picks_pin = Pinned::new(4096);
        let dma = DmaPipe::new()?;
        if (cpu_experts() || cpu_beside()) && host_kind(d.gbits) && arena.stagers.is_none() {
            arena.shared = Shared::new(dma.stream, slot);
        }
        c.sync()?;
        c.resident.fetch_add(b.held, std::sync::atomic::Ordering::Relaxed);
        // the recurrent state and tape of a GDN layer, the attention cache of a QSA layer (the MTP head's too);
        // an extra pass of a looped stack's core layer holds the same again
        let gdn_state = (4 * (2 * (d.kk - 1).max(1) * d.c_dim + 2 * d.nv * d.dk * d.dv + tape * (2 * d.c_dim + 2 * d.nv))) as u64;
        let kv_cells = qsa_init_cap();
        let qsa_cache = (4 * (2 * kv_cells * d.kvh * d.hd + kv_cells * d.idim + ix_blocks(kv_cells, d.cr) * d.idim)) as u64;
        // what function this card runs: the line names the passes, the core, the cache policy and what the extra
        // passes hold here
        if let Some(a) = looped {
            let (cs, ce) = a.core();
            eprintln!(
                "qwen4 cuda: the loop runs on {}: T={} passes of layers {cs}..{} a token, cache {}, {} extra state sets ({} GDN states, {} attention caches of {kv_cells} cells: {:.0} MiB), adapter planes and step rows {:.0} MiB, {:.0} MiB left to grow into",
                c.name,
                a.passes(),
                ce - 1,
                a.kv().name(),
                a.extra_sets(),
                loop_gdn,
                loop_qsa,
                mib(gdn_state * loop_gdn as u64 + qsa_cache * loop_qsa as u64),
                mib(mem[9]),
                mib(grow),
            );
        }
        if super::debug() || std::env::var_os("CMF_QWEN_PROF").is_some() {
            eprintln!(
                "qwen4 cuda: {} layers on {}, {:.1} GiB held, arena {} of {} experts, chunk {}, weights {}, small path shared memory (matvec/hc/experts) {} KB",
                layers.len(),
                c.name,
                b.held as f64 / (1u64 << 30) as f64,
                slots,
                ne * layers.len(),
                n,
                if half { "f16" } else { "f32" },
                format!("{}/{}/{}", q.sm.mvb_max >> 10, q.sm.hc_max >> 10, q.sm.ex_max >> 10),
            );
            eprintln!(
                "qwen4 cuda: {} trunk projections held as q4tp (kind 13{}), q2tp gate/up inputs {}, {} of {} routers and GDN a/b planes f16 (kind 16{}), route {}",
                b.q4t,
                if q4_trunk() { "" } else { ", off: CMF_QWEN_Q4_TRUNK=0" },
                if q2_dp4a() { "int8 (CMF_QWEN_Q2_DP4A=1)" } else { "f32" },
                b.small16[0],
                b.small16[1],
                if f16_small() { "" } else { ", off: CMF_QWEN_F16_SMALL=0" },
                if route_warp(c.is_volta()) { "a warp a token" } else { "a block a token" },
            );
            eprintln!(
                "qwen4 cuda: card free {:.0} MiB at the start, {:.0} before the arena, {:.0} now; arena {:.0} MiB{}, {:.0} MiB left to grow into; {}",
                mib(free0.unwrap_or(0)),
                mib(free1.unwrap_or(0)),
                mib(super::mem_free().unwrap_or(0)),
                mib((slots * slot) as u64),
                if arena.buf.vm.is_some() { " (elastic: the caches take its slots as they grow)" } else { "" },
                mib(arena_grow),
                slabs.report(),
            );
            // every state set counts: the layers' own and, under a loop, the extra passes'
            let (gs, qc) = (gdn_state * (n_gdn + loop_gdn) as u64, qsa_cache * (n_qsa + loop_qsa) as u64);
            let mtp_kv = if mtp_w.is_some() { qsa_cache } else { 0 };
            let named: u64 = mem.iter().sum();
            let lost = free0.zip(free1).map_or(0, |(f0, f1)| f0.saturating_sub(f1));
            eprintln!(
                "qwen4 cuda: card memory before the arena, MiB: hyper-connections {:.0}, GDN weights {:.0} and state {:.0}, QSA weights {:.0} and attention cache {:.0} ({kv_cells} cells, f32), PLE {:.0}, routers and shared experts {:.0}, LM head {:.0}, MTP head {:.0} (its cache {:.0}), prompt scratch {:.0} (chunk {n}, tape {tape}), tables {:.0}{}; of the {:.0} MiB the card lost, {:.0} are the driver's (kernels, libraries, rounding)",
                mib(mem[0]),
                mib(mem[1].saturating_sub(gs)),
                mib(gs),
                mib(mem[2].saturating_sub(qc)),
                mib(qc),
                mib(mem[3]),
                mib(mem[4]),
                mib(mem[5]),
                mib(mem[6]),
                mib(mtp_kv),
                mib(mem[7]),
                mib(mem[8]),
                if looped.is_some() {
                    format!(
                        ", loop adapter and step rows {:.0} (of the state {:.0} and of the cache {:.0} are the extra passes')",
                        mib(mem[9]),
                        mib(gdn_state * loop_gdn as u64),
                        mib(qsa_cache * loop_qsa as u64)
                    )
                } else {
                    String::new()
                },
                mib(lost),
                mib(lost.saturating_sub(named)),
            );
        }
        // `CMF_QWEN_PROF=2`: no wait at the stages (their times then say nothing), the host path's own clock only
        let prof = std::env::var("CMF_QWEN_PROF").ok().map(|v| {
            QTensor::moe_expert_rows_fast_prof(true);
            Mutex::new(Prof { t0: Instant::now(), acc: [0.0; STAGES.len()], steps: 0, sync: v.trim() != "2" })
        });
        // the card with the vocabulary head writes the teacher dump (`CMF_QWEN_TEACHER_DUMP`)
        let teacher = if lm.is_some() { Teacher::open(&d) } else { None };
        Ok(Self {
            k: Core {
                c,
                q,
                d,
                hi: half as i32,
                es,
                gw,
                ga,
                n_cap: n,
                s,
                invf,
                mpos,
                mpos_live: std::sync::atomic::AtomicBool::new(false),
                msec: MROPE_SECTIONS[1] as i32 | (MROPE_SECTIONS[2] as i32) << 8,
                prof,
                range,
                small: small_on(),
                tune,
                tube_desc: tube_buf.as_ref().map_or(0, |t| t.ptr),
                tube_host,
                tube_tbl,
                tube_tbl_stride,
                lean_mode: match std::env::var("CMF_QWEN_CUDA_LEAN_ROUTE").ok().as_deref().map(str::trim) {
                    Some("0") => 0,
                    Some("alt") => 2,
                    _ => 1,
                },
                forks: Forks::new(),
                forking: std::sync::atomic::AtomicBool::new(false),
                lean_flip: std::sync::atomic::AtomicBool::new(false),
                xr,
                xb,
                sbuf: sbuf_b,
                ds: ds_b,
                mid: !std::env::var("CMF_QWEN_CUDA_MID").is_ok_and(|v| v.trim() == "0"),
                tail: std::env::var("CMF_QWEN_ROUTE_TAIL").ok().and_then(|v| v.trim().parse::<f32>().ok()).map_or(0.0, |t| t.clamp(0.0, 0.5)),
                scan,
                tape,
                head_jobs: head_jobs.as_ref().map_or(0, |b| b.ptr),
                up,
                picks_pin,
                dma,
                room: AtomicUsize::new(0),
                aside: std::sync::atomic::AtomicBool::new(false),
                lean_hits: AtomicUsize::new(0),
            },
            layers: lws,
            sched,
            lp,
            head,
            lm,
            arena,
            maskb,
            held: b.held,
            _keep: keep,
            _tubes: (std::mem::take(&mut b.tube_keep), tube_buf),
            _head_jobs: head_jobs,
            graphs: HashMap::new(),
            settle_graphs: HashMap::new(),
            lean_rows: HashSet::new(),
            pos: 0,
            pending: None,
            launch_ms: 0.0,
            mtp: mtp_w,
            l0,
            flash: flash_w,
            tap_tx,
            tap_rx: Vec::new(),
            want_trace: false,
            trace: Vec::new(),
            lat: lat_bank,
            done_ev,
            head_ev,
            logits_pin,
            ids_pin,
            rows_pin: None,
            want_rows: false,
            rows_top: None,
            want_pen: None,
            want_top: None,
            ample: false,
            ahead: None,
            ple_slot,
            ple_stride: SMALL_ROWS * pin_max,
            teacher,
            talks,
        })
    }

    /// Rows of the window that waits to be settled, one conversation's or several'.
    fn window(&self) -> Option<usize> {
        self.pending.map(|p| p.1).or(self.talks.window())
    }

    /// Largest chunk a call takes: one row under the last-loop cache of a looped stack, whose passes are
    /// defined token by token (see `run`), so a prompt comes row by row.
    pub(crate) fn chunk(&self) -> usize {
        if self.lp.as_ref().is_some_and(|l| l.last_loop) { 1 } else { self.k.n_cap }
    }

    /// Fill the latent bank: every expert when it has the room, otherwise the `ranked` `(layer, expert)`
    /// pairs first (hottest first) and then expert after expert across the layers; the layers' tables then
    /// point at their slots. Returns the experts placed (0 for a model without latent layers).
    pub(crate) fn lat_fill(&mut self, layers: &[Layer], ranked: &[(usize, usize)]) -> Res<usize> {
        let Self { k, layers: lws, lat, .. } = self;
        let Some(bank) = lat.as_mut() else { return Ok(0) };
        let c = k.c;
        let _st = c.st.lock().unwrap();
        c.current()?;
        let nl = lws.len();
        let ne = k.d.ne;
        if layers.len() != nl || bank.total != nl * ne {
            return Err("qwen4 cuda: the latent bank of other layers".into());
        }
        let mut chosen = vec![false; nl * ne];
        let mut list: Vec<usize> = Vec::with_capacity(bank.n);
        for &(l, e) in ranked {
            if list.len() >= bank.n {
                break;
            }
            if l < nl && e < ne && !chosen[l * ne + e] {
                chosen[l * ne + e] = true;
                list.push(l * ne + e);
            }
        }
        'fill: for e in 0..ne {
            for l in 0..nl {
                if list.len() >= bank.n {
                    break 'fill;
                }
                if !chosen[l * ne + e] {
                    chosen[l * ne + e] = true;
                    list.push(l * ne + e);
                }
            }
        }
        list.sort_unstable();
        let pad = |n: usize| n.div_ceil(16) * 16;
        let (slot, pg) = (bank.slot, bank.pg);
        let mut stage = vec![0u8; 64 * slot];
        let mut slot_of = vec![u32::MAX; nl * ne];
        for (ci, chunk) in list.chunks(64).enumerate() {
            for (j, &key) in chunk.iter().enumerate() {
                let x = &layers[key / ne].moe.experts[key % ne];
                for (m, t) in [&x.gate_proj, &x.up_proj, &x.down_proj].into_iter().enumerate() {
                    let src = t.mapped_bytes().ok_or("qwen4 cuda: a latent expert without file bytes")?;
                    let at = j * slot + m * pad(pg);
                    stage[at..at + src.len()].copy_from_slice(src);
                }
                slot_of[key] = (ci * 64 + j) as u32;
            }
            let dst = bank.buf.ptr + (ci * 64 * slot) as u64;
            unsafe { cu::memcpy_htod_sync(dst, &stage[..chunk.len() * slot]) }.map_err(derr)?;
        }
        for (li, lw) in lws.iter_mut().enumerate() {
            if let Some(lt) = lw.lat.as_mut() {
                for e in 0..ne {
                    let sl = slot_of[li * ne + e];
                    lt.tbl_host[e] = if sl == u32::MAX { 0 } else { bank.buf.ptr + sl as u64 * slot as u64 };
                }
                lt.all = lt.tbl_host.iter().all(|&a| a != 0);
                unsafe { cu::memcpy_htod_sync(lt.tbl.ptr, &lt.tbl_host) }.map_err(derr)?;
            }
        }
        Ok(list.len())
    }

    /// Rows a window can take back in part (the tape).
    pub(crate) fn tape(&self) -> usize {
        self.k.tape
    }

    /// How often each (layer, expert) was picked since the sequence began (`[layer][expert]`).
    pub(crate) fn route_hist(&self) -> &[u32] {
        &self.arena.hist
    }

    /// Whether the lean path is on for the round that has just run (the other way next round with `alt`).
    pub(crate) fn lean_was(&self) -> bool {
        match self.k.lean_mode {
            0 => false,
            1 => true,
            _ => !self.k.lean_flip.load(std::sync::atomic::Ordering::Relaxed),
        }
    }

    /// `CMF_QWEN_NCU=<round>`: the profiler's range around one speculation round (for
    /// `ncu --profile-from-start off`).
    pub(crate) fn profiler_range(&self, on: bool) {
        let _ = self.k.c.sync();
        // SAFETY: plain driver calls; they only mark a range for an attached profiler.
        unsafe {
            if on {
                let _ = cs::cuProfilerStart();
            } else {
                let _ = cs::cuProfilerStop();
            }
        }
        if on {
            super::kt_start();
        } else {
            super::kt_stop();
        }
    }

    /// The MTP head is on the card.
    pub(crate) fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// The prompt has run: refill the arena with what this request needs. Per layer
    /// the experts rank by `mix` of the prompt's own routing share and `1 - mix` of
    /// `pack` (a per-layer share, `[layer][expert]`, of the task's routing); the
    /// layers take the arena in turns by rank; what is not in it yet comes in, at most
    /// `max_swap` of them, for the experts the arena holds least worth. Returns (out, in).
    pub(crate) fn retarget(&mut self, layers: &[Layer], pack: Option<&[f32]>, mix: f32, max_swap: usize) -> Res<(u64, u64)> {
        let Self { k, arena, mtp, .. } = self;
        let (d, c) = (&k.d, k.c);
        let (nl, ne) = (layers.len(), d.ne);
        if arena.hist.len() != nl * ne || !arena.hist_on {
            return Ok((0, 0));
        }
        arena.hist_on = false;
        // the host tier's rounds bring up what the prompt asked for (`tier_asked`)
        if arena.tier.is_some() {
            return Ok((0, 0));
        }
        if arena.hist.iter().all(|&h| h == 0) {
            return Ok((0, 0));
        }
        let sticky = if arena.sticky_from == u32::MAX { 0 } else { mtp.as_ref().map_or(0, |m| layers.get(0).map_or(0, |_| m.lw.moe.ne)) };
        let cap = arena.n.saturating_sub(sticky);
        let per_layer: Vec<Vec<(f32, usize)>> = (0..nl)
            .map(|l| {
                let h = &arena.hist[l * ne..(l + 1) * ne];
                let hs = h.iter().map(|&x| x as f32).sum::<f32>().max(1.0);
                let mut v: Vec<(f32, usize)> = (0..ne)
                    .map(|e| (mix * h[e] as f32 / hs + (1.0 - mix) * pack.map_or(0.0, |p| p[l * ne + e]), e))
                    .filter(|&(sc, _)| sc > 0.0)
                    .collect();
                v.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                v
            })
            .collect();
        // the layers take the arena in turns, by rank
        let mut ranked: Vec<(usize, usize)> = Vec::with_capacity(cap);
        'fill: for r in 0..ne {
            for (l, v) in per_layer.iter().enumerate() {
                if let Some(&(_, e)) = v.get(r) {
                    if ranked.len() >= cap {
                        break 'fill;
                    }
                    ranked.push((l, e));
                }
            }
        }
        let _st = c.st.lock().unwrap();
        c.current()?;
        arena.pass += 1;
        let pass = arena.pass;
        let (adm0, ev0) = (arena.admitted, arena.evicted);
        let mut missing: Vec<Vec<usize>> = vec![Vec::new(); nl];
        let mut swaps = 0usize;
        for &(l, e) in &ranked {
            match arena.map.get(&(((l as u32) << 16) | e as u32)) {
                Some(&s) => arena.last[s as usize] = pass,
                None if swaps < max_swap && is_arena_exp(&layers[l].moe.experts[e], d) => {
                    missing[l].push(e);
                    swaps += 1;
                }
                None => {}
            }
        }
        let mut slot_of = vec![0u64; ne];
        for (li, order) in missing.iter().enumerate() {
            if order.is_empty() {
                continue;
            }
            arena.admit_layer(li, order, &layers[li].moe.experts, d, c, &mut slot_of)?;
            c.sync()?;
            arena.pending = false;
        }
        arena.prot.iter_mut().for_each(|p| *p = false);
        for &(l, e) in &ranked {
            if let Some(&s) = arena.map.get(&(((l as u32) << 16) | e as u32)) {
                arena.prot[s as usize] = true;
            }
        }
        // every layer must hold more than its top-k for a masked route
        if std::env::var("CMF_QWEN_MASK").as_deref() == Ok("1") {
            arena.masked = true;
        }
        let out = (arena.evicted - ev0, arena.admitted - adm0);
        arena.admitted = 0;
        arena.evicted = 0;
        arena.stage_ms = 0.0;
        Ok(out)
    }

    /// The host's expert workers on two NUMA nodes, the rows of every expert matrix split between them: the
    /// lower rows' weights in the memory of the node the process sits on, the upper rows' in the other
    /// node's, each computed by the threads of its node (`CMF_QWEN_CPU_NODES=1` keeps one node).
    ///
    /// WHY: a node has one memory bus. On 2 x EPYC 9554 a plain reader gets 220-230 GB/s on one node and
    /// 393-421 GB/s with 14 + 14 threads over both, each on weights of its own node; the expert kernel itself
    /// is bound by its arithmetic at 28 threads (273 us of a thread an expert at an idle bus), so the split
    /// did not move the aquarium's speed, and it keeps the far threads off the near bus. The weights are page-cache pages of the model
    /// file, which stay on the node that read them first: `Pool::place_file_pages` has the upper half of
    /// every matrix read again by the far node's threads where it is not there yet. It runs before anything
    /// pins the pages (a pinned page cannot leave the page cache), and a second start finds them placed.
    /// Where the pages will not go (another process maps the file) the experts stay on one node.
    pub(crate) fn host_nodes(&self, layers: &[Layer], ranked: &[(usize, usize)], main: Option<&crate::pool::Pool>) {
        if !cpu_experts() || !cpu_fast() || std::env::var("CMF_QWEN_CPU_NODES").is_ok_and(|v| v.trim() == "1") {
            return;
        }
        let d = &self.k.d;
        let total = layers.len() * d.ne;
        // the kernel halves a matrix by its 16-row blocks; an arena that holds every expert leaves the host none
        if d.gbits != 4 || d.inter % 32 != 0 || d.h % 32 != 0 || self.arena.n.saturating_sub(self.arena.used) >= total || self.arena.holds_main() {
            return;
        }
        // the nibble planes are the bytes a row costs (96 % of a matrix), row after row from the start
        let nib = [cortiq_core::quant::q4tp_sections(d.inter, d.h).0, cortiq_core::quant::q4tp_sections(d.h, d.inter).0];
        // hottest first, as the pins take them: what the RAM does not hold is not read for this
        let mut seen = vec![false; total];
        let by_heat = ranked.iter().copied().filter(|&(l, e)| l < layers.len() && e < d.ne);
        let by_index = (0..layers.len()).flat_map(|l| (0..d.ne).map(move |e| (l, e)));
        let (mut lo, mut hi): (Vec<&[u8]>, Vec<&[u8]>) = (Vec::new(), Vec::new());
        for (l, e) in by_heat.chain(by_index) {
            if std::mem::replace(&mut seen[l * d.ne + e], true) {
                continue;
            }
            let Some(f) = layers[l].moe.experts.get(e).filter(|f| is_arena_exp(f, d)) else {
                continue;
            };
            let Ok(parts) = expert_parts(f, d) else {
                continue;
            };
            for (b, nb) in [(parts[0], nib[0]), (parts[1], nib[0]), (parts[2], nib[1])] {
                if nb <= b.len() {
                    lo.push(&b[..nb / 2]);
                    hi.push(&b[nb / 2..nb]);
                }
            }
        }
        if lo.is_empty() {
            return;
        }
        let pool = cpu_pool();
        // the node most of the lower halves are on already is the home: a second start moves nothing
        let Some((home, far, nh, nf)) = pool.bind_two_nodes(crate::pool::file_pages_node(&lo)) else {
            return;
        };
        if let Some(p) = main {
            p.bind_node(home);
        }
        // as many experts as the pins will hold: every one of them when they are forced
        let room = if std::env::var("CMF_QWEN_CUDA_REG").is_ok_and(|v| v.trim() == "1") {
            total
        } else {
            crate::qwen4_exp::mem_available().saturating_sub(crate::qwen4_exp::ple_table_bytes(layers) + (4 << 30)) / slot_bytes(d).max(1)
        };
        let t0 = Instant::now();
        let placed = pool.place_file_pages(&lo, &hi, (home, far), 3 * room, &|bytes| {
            eprintln!(
                "qwen4 cuda: host experts: {:.1} GB of expert weights leave the page cache to be read again by the node that computes them",
                bytes as f64 / 1e9
            )
        });
        match placed {
            Some(p) if p.home >= 0.8 && p.far >= 0.8 => eprintln!(
                "qwen4 cuda: host experts on two NUMA nodes: {nh} threads on node {home} with the lower rows of every expert matrix ({:.0} % of a sample there), {nf} on node {far} with the upper rows ({:.0} %); {:.1} GB read again and {:.1} GB read first for it in {:.1}s",
                p.home * 100.0,
                p.far * 100.0,
                p.moved as f64 / 1e9,
                p.filled as f64 / 1e9,
                t0.elapsed().as_secs_f64()
            ),
            p => {
                pool.unbind_two_nodes();
                eprintln!(
                    "qwen4 cuda: host experts stay on one node: {}",
                    p.map_or("the expert weights are no file pages this process can place".to_string(), |p| format!(
                        "{:.0} % of the lower rows on node {home} and {:.0} % of the upper rows on node {far} after {:.1} GB read again",
                        p.home * 100.0,
                        p.far * 100.0,
                        p.moved as f64 / 1e9
                    ))
                );
            }
        }
    }

    /// `CMF_QWEN_CPU_BENCH=<calls>`: time the host kernel alone on this model's own experts, the ones the
    /// arena does not hold. A call is 14 experts for 21 (expert, token) pairs over a window's 4 rows, a layer
    /// after a layer: a pass over the layers reads 1.6 GB, so every call meets cold weights as a window's
    /// does. Every setting of `CMF_QWEN_CPU_BENCH_SET` (`<prefetch bytes>:<gate/up claim>:<down claim>`, comma
    /// separated) runs `calls` calls three times, the settings interleaved; a line a setting says the median
    /// and the best round and where the threads' time went.
    pub(crate) fn cpu_bench(&self, layers: &[Layer]) {
        let Some(calls) = std::env::var("CMF_QWEN_CPU_BENCH").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n > 0) else {
            return;
        };
        let d = &self.k.d;
        let (hid, ne) = (d.h, d.ne);
        if !QTensor::moe_expert_rows_fast_available() || layers.is_empty() || ne < 64 {
            eprintln!("qwen4 cuda: host kernel bench: no host kernel here");
            return;
        }
        const EXPERTS: usize = 14;
        const ROWS: usize = 4;
        // the pages of the experts outside the arena are pinned by a thread of their own: wait for it
        if let Some(pins) = self.arena.pins.as_ref() {
            let t0 = Instant::now();
            while !pins.ready.iter().all(|f| f.load(Ordering::Acquire)) && t0.elapsed().as_secs() < 120 {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
        }
        let mut seed = 0x9E37_79B9u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as usize
        };
        let mut sets: Vec<Vec<usize>> = Vec::with_capacity(layers.len());
        for (li, l) in layers.iter().enumerate() {
            let mut set: Vec<usize> = Vec::with_capacity(EXPERTS);
            for _ in 0..4096 {
                if set.len() == EXPERTS {
                    break;
                }
                let e = next() % ne.min(l.moe.experts.len());
                if !set.contains(&e) && is_arena_exp(&l.moe.experts[e], &self.k.d) && !self.arena.map.contains_key(&(((li as u32) << 16) | e as u32)) {
                    set.push(e);
                }
            }
            if set.len() < EXPERTS {
                eprintln!("qwen4 cuda: host kernel bench: layer {li} has no {EXPERTS} experts outside the arena");
                return;
            }
            sets.push(set);
        }
        // 14 experts, 21 pairs: one token, two tokens, one, two...
        let groups: Vec<Vec<usize>> = (0..EXPERTS).map(|i| if i % 2 == 0 { vec![i % ROWS] } else { vec![i % ROWS, (i + 2) % ROWS] }).collect();
        let n_pairs: usize = groups.iter().map(|g| g.len()).sum();
        let xs: Vec<f32> = (0..ROWS * hid).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
        let mut out = vec![0f32; n_pairs * hid];
        let pool = cpu_pool();
        let bytes: usize = {
            let x = &layers[0].moe.experts[sets[0][0]];
            EXPERTS * [&x.gate_proj, &x.up_proj, &x.down_proj].iter().map(|t| t.mapped_bytes().map_or(0, |b| b.len())).sum::<usize>()
        };
        let mut run = |n: usize, at: &mut usize| -> Option<f64> {
            let t0 = Instant::now();
            for _ in 0..n {
                let li = *at % layers.len();
                *at += 1;
                let ex = &layers[li].moe.experts;
                let experts: Vec<(&QTensor, &QTensor, &QTensor)> = sets[li].iter().map(|&e| (&ex[e].gate_proj, &ex[e].up_proj, &ex[e].down_proj)).collect();
                if !QTensor::moe_expert_rows_fast(&experts, &groups, &xs, &mut out, Some(pool)) {
                    return None;
                }
            }
            Some(t0.elapsed().as_secs_f64() / n as f64)
        };
        let set_env = std::env::var("CMF_QWEN_CPU_BENCH_SET").unwrap_or_else(|_| "0:2:8,1280:2:8,2560:2:8,5120:2:8,10240:2:8,0:1:4,0:4:16,0:1:8,0:2:16".into());
        let settings: Vec<[usize; 3]> = set_env
            .split(',')
            .filter_map(|v| {
                let p: Vec<usize> = v.split(':').filter_map(|x| x.trim().parse().ok()).collect();
                (p.len() == 3).then(|| [p[0], p[1].max(1), p[2].max(1)])
            })
            .collect();
        if settings.is_empty() {
            return;
        }
        let prof_was = QTensor::moe_expert_rows_fast_prof(true);
        let before: Vec<usize> = (0..3).map(|k| QTensor::moe_expert_rows_fast_tune(k, settings[0][k])).collect();
        let mut at = 0usize;
        // every expert's pages once, untimed
        if run(layers.len(), &mut at).is_none() {
            eprintln!("qwen4 cuda: host kernel bench: the kernel declined these experts");
        } else {
            let _ = QTensor::moe_expert_rows_fast_prof_take();
            let mut secs: Vec<Vec<f64>> = vec![Vec::new(); settings.len()];
            let mut lines: Vec<String> = vec![String::new(); settings.len()];
            for round in 0..3 {
                for (i, st) in settings.iter().enumerate() {
                    for (k, &v) in st.iter().enumerate() {
                        QTensor::moe_expert_rows_fast_tune(k, v);
                    }
                    if let Some(t) = run(calls, &mut at) {
                        secs[i].push(t);
                    }
                    let line = QTensor::moe_expert_rows_fast_prof_take().unwrap_or_default();
                    if round == 2 {
                        lines[i] = line;
                    }
                }
            }
            for (i, st) in settings.iter().enumerate() {
                let mut t = secs[i].clone();
                t.sort_by(|a, b| a.total_cmp(b));
                let (Some(&best), Some(&mid)) = (t.first(), t.get(t.len() / 2)) else {
                    continue;
                };
                eprintln!(
                    "qwen4 cuda: host kernel bench: prefetch {} claims {}:{}: {:.0} us a call of {EXPERTS} experts ({:.0} GB/s), best round {:.0} us; {}",
                    st[0],
                    st[1],
                    st[2],
                    mid * 1e6,
                    bytes as f64 / mid / 1e9,
                    best * 1e6,
                    lines[i].split("; ").skip(1).collect::<Vec<_>>().join("; "),
                );
            }
        }
        for (k, &v) in before.iter().enumerate() {
            QTensor::moe_expert_rows_fast_tune(k, v);
        }
        QTensor::moe_expert_rows_fast_prof(prof_was);
        let _ = QTensor::moe_expert_rows_fast_prof_take();
    }

    /// Put all the head's experts into the arena and keep them there: a draft
    /// cell then never waits for an upload. `head` is the head's host layer.
    pub(crate) fn warm_mtp(&mut self, head: &Layer) -> Res<usize> {
        let Self { k, arena, mtp, .. } = self;
        let Some(m) = mtp.as_ref() else { return Ok(0) };
        let (d, c) = (&k.d, k.c);
        // `CMF_QWEN_HEAD_HOST=1`: the head keeps no slots of its own. Its experts take them by use, as the
        // backbone's do, and the host computes the absent ones: a small arena gets the head's share back
        // for the backbone, and a draft cell pays a trip to the host.
        if std::env::var("CMF_QWEN_HEAD_HOST").is_ok_and(|v| v.trim() == "1") && cpu_experts() && host_kind(d.gbits) && !m.lw.moe.has_tubes {
            arena.head_host = true;
            return Ok(0);
        }
        let _st = c.st.lock().unwrap();
        c.current()?;
        let ne = head.moe.experts.len();
        // an 8-bit head's experts are tubes, on the card already (unless GB_Q8 arena mode is active)
        let order: Vec<usize> = (0..ne).filter(|&e| is_arena_exp(&head.moe.experts[e], d)).collect();
        let mut slot_of = vec![0u64; ne];
        arena.admit_layer(m.li, &order, &head.moe.experts, d, c, &mut slot_of)?;
        c.sync()?;
        arena.pending = false;
        arena.sticky_from = m.li as u32;
        arena.admitted = 0;
        arena.evicted = 0;
        arena.stage_ms = 0.0;
        Ok(ne)
    }

    /// Leave the MTP head out from now on.
    pub(crate) fn mtp_off(&mut self) {
        self.mtp = None;
    }

    /// Up to `kmax` greedy drafts of the MTP head for the tokens after `tok0`
    /// (the token at `pos`): cell `j` pairs the hyper state of position
    /// `pos - 1 + j` (the main model's for the first, the previous cell's after)
    /// with the token it has just been given. `head` is the head's host layer
    /// (its experts' file bytes). Ok(false): no head, or its state is not at `pos`.
    /// `recent`: the last accepted tokens, which pick the draft's vocabulary (see `draft_vocab`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft(
        &mut self,
        head: &Layer,
        embed: &dyn Fn(u32, &mut [f32]),
        tok0: u32,
        pos: usize,
        kmax: usize,
        recent: &[u32],
        out: &mut Vec<u32>,
    ) -> Res<bool> {
        let Self { k, arena, maskb, held, lm, mtp, pos: dpos, .. } = self;
        let k = &*k;
        let Some(m) = mtp.as_mut() else { return Ok(false) };
        let Some(lm) = lm.as_ref() else { return Ok(false) };
        if pos == 0 || *dpos != pos || m.r_pos != Some(pos) {
            return Ok(false);
        }
        let (d, s, c, q) = (&k.d, &k.s, k.c, k.q);
        let _st = c.st.lock().unwrap();
        c.current()?;
        arena.pass += 1;
        out.clear();
        let saved_prof = k.prof.as_ref().map(|p| {
            let p = p.lock().unwrap();
            (p.acc, p.steps)
        });
        let ids = k.draft_ids(recent);
        if let Some(emb_m) = m.embed.as_ref()
            && lm.kind == 7
            && k.small
            && (kmax + 1) * 4 <= s.ids.bytes
        {
            let first = [tok0 as i32];
            unsafe { cu::memcpy_htod_async(s.ids.ptr, &first, c.stream) }.map_err(derr)?;
            let _ = emb_m;
            let cells: Vec<i32> = (0..SMALL_ROWS).map(|j| (pos - 1 + j) as i32).collect();
            k.put_pin(m.cells.ptr, &cells)?;
            for j in 0..kmax {
                Self::draft_cell(k, arena, maskb, held, m, head, lm, j, pos - 1 + j, ids, None)?;
            }
            let mut got = vec![0i32; kmax];
            unsafe { cu::memcpy_dtoh_async(got.as_mut_slice(), s.ids.ptr + 4, c.stream) }.map_err(derr)?;
            c.sync()?;
            out.extend(got.iter().map(|&i| i.max(0) as u32));
        } else {
            let (mut tok, mut emb) = (tok0, vec![0.0f32; d.h]);
            for j in 0..kmax {
                let cell = pos - 1 + j;
                emb.iter_mut().for_each(|v| *v = 0.0);
                embed(tok, &mut emb);
                k.put_rows(s.emb.ptr, &emb)?;
                let src = if j == 0 { m.r_last.ptr } else { s.hyper.ptr };
                // e = fc_e(rms(embed) (1 + w_e)); h = fc_h per stream of rms(R) (1 + w_h); R' = h + e
                go!(c, q.grms, (1u32, 1), 256; s.emb.ptr, m.enorm.ptr, m.en.ptr, 0u64, d.h as i32, 1i32, d.eps, 0i32);
                k.mvb(&[SOp::mat(&m.fc_e, m.e.ptr)], m.en.ptr, d.h, d.h, 1)?;
                go!(c, q.grms, (1u32, 1), 256; src, m.hnorm.ptr, m.rn.ptr, 0u64, d.w as i32, 1i32, d.eps, 0i32);
                k.mvb(&[SOp::mat(&m.fc_h, m.hs.ptr)], m.rn.ptr, d.h, d.h, d.hc)?;
                go!(c, q.mtp_fuse, (blocks(d.w), 1), 256; m.hs.ptr, m.e.ptr, s.hyper.ptr, d.h as i32, d.hc as i32, 1i32);
                // the layer, one row at the cell's position
                k.hc_mix(&m.lw.attn, s.hyper.ptr, 1)?;
                if let Mix::Qsa(a) = &mut m.lw.mix {
                    let grown = k.qsa(a, maskb, cell, 1)?;
                    *held += grown;
                    c.resident.fetch_add(grown, std::sync::atomic::Ordering::Relaxed);
                }
                k.hc_mix_inj(&m.lw.mlp, s.hyper.ptr, 1, true)?;
                k.moe(&m.lw.moe, head, m.li, arena, 1, false)?;
                k.inject(1)?;
                // A host-resident embedding table needs one id back per
                // cell, not a full vocabulary pass. Use the device chain's
                // two-stage draft scan when available; only the target's
                // unchanged full head can accept the proposed token.
                if k.small && s.ids.bytes >= 12 && k.head_scans(lm, ids) {
                    k.hc_mix(&m.mixer, s.hyper.ptr, 1)?;
                    if !k.head_best(lm, s.folded.ptr, d.h, 1, ids, 1, s.ids.ptr)? {
                        k.head_id_dev(lm, s.ids.ptr, ids.plain(d.vocab), true)?;
                    }
                } else {
                    k.head_rows_launch(&m.mixer, lm, 1, ids.plain(d.vocab), true)?;
                }
                let mut best = [0i32];
                // SAFETY: the stream has written the leading id and we
                // wait for the transfer before reading or reusing it.
                unsafe { cu::memcpy_dtoh_async(&mut best[..], s.ids.ptr, c.stream) }.map_err(derr)?;
                c.sync()?;
                tok = best[0].max(0) as u32;
                out.push(tok);
            }
        }
        if kmax > 0 {
            // the first cell wrote the entry of `pos - 1` from `r_last` and the token sampled after it: the one a
            // fill would write there, so the settle after this round starts its fill at `pos`
            m.filled = m.filled.max(pos);
        }
        if let (Some(p), Some((acc, steps))) = (&k.prof, saved_prof) {
            let mut p = p.lock().unwrap();
            p.acc = acc;
            p.steps = steps;
        }
        Ok(true)
    }

    /// Cell `j` of the head's chain on the card, at position `cell`: from the token `s.ids[j]` its draft into
    /// `s.ids[j + 1]`, chosen among `ids`. The row the head read stays in `s.folded`, its logits in `s.out`;
    /// where drafts read the head in two steps (`Core::head_best`) and `top` is set (an address, a count), the record of the
    /// best ones goes there instead of both.
    #[allow(clippy::too_many_arguments)]
    fn draft_cell(k: &Core, arena: &mut Arena, maskb: &mut Buf, held: &mut u64, m: &mut MtpW, head: &Layer, lm: &DevMat, j: usize, cell: usize, ids: head::Ids, top: Option<(u64, usize)>) -> Res<()> {
        let (d, s, c, q) = (&k.d, &k.s, k.c, k.q);
        let emb_m = m.embed.as_ref().ok_or("qwen4 cuda: the MTP head has no embedding table on the card")?;
        go!(c, q.embed_q8, (1u32, 1), 256;
            emb_m.w.ptr, emb_m.aux0(), emb_m.aux1(), s.ids.ptr, j as i32, s.emb.ptr, emb_m.rows as i32, emb_m.cols as i32);
        let src = if j == 0 { m.r_last.ptr } else { s.hyper.ptr };
        go!(c, q.grms, (1u32, 1), 256; s.emb.ptr, m.enorm.ptr, m.en.ptr, 0u64, d.h as i32, 1i32, d.eps, 0i32);
        k.mvb(&[SOp::mat(&m.fc_e, m.e.ptr)], m.en.ptr, d.h, d.h, 1)?;
        go!(c, q.grms, (1u32, 1), 256; src, m.hnorm.ptr, m.rn.ptr, 0u64, d.w as i32, 1i32, d.eps, 0i32);
        k.mvb(&[SOp::mat(&m.fc_h, m.hs.ptr)], m.rn.ptr, d.h, d.h, d.hc)?;
        go!(c, q.mtp_fuse, (blocks(d.w), 1), 256; m.hs.ptr, m.e.ptr, s.hyper.ptr, d.h as i32, d.hc as i32, 1i32);
        k.hc_mix(&m.lw.attn, s.hyper.ptr, 1)?;
        if let Mix::Qsa(a) = &mut m.lw.mix {
            let grown = k.qsa_row(a, maskb, cell, m.cells.ptr + (j * 4) as u64)?;
            *held += grown;
            c.resident.fetch_add(grown, std::sync::atomic::Ordering::Relaxed);
        }
        k.hc_mix_inj(&m.lw.mlp, s.hyper.ptr, 1, true)?;
        k.moe(&m.lw.moe, head, m.li, arena, 1, false)?;
        k.inject(1)?;
        let id = s.ids.ptr + ((j + 1) * 4) as u64;
        k.hc_mix(&m.mixer, s.hyper.ptr, 1)?;
        // (a record of one id is three words: the next cells write over the two after the id)
        let (rec, n) = top.unwrap_or((id, 1));
        if (top.is_some() || (j + 4) * 4 <= s.ids.bytes) && k.head_best(lm, s.folded.ptr, d.h, 1, ids, n, rec)? {
            return Ok(());
        }
        k.head_id_dev(lm, id, ids.plain(d.vocab), true)
    }

    /// Up to `kmax` drafts after `anchor` (the token at `pos`, its embedding row `emb`): the MTP head's, then those of the
    /// block drafter that starts from it. `Ok(false)`: either is not at `pos`, or the head runs from the host here. The
    /// rest as in `Dev::flash_draft`.
    #[allow(clippy::too_many_arguments)]
    fn draft_behind(
        &mut self,
        head: &Layer,
        anchor: u32,
        emb: &[f32],
        pos: usize,
        kmax: usize,
        recent: &[u32],
        draw: Option<&DraftDraw>,
        out: &mut Vec<u32>,
        conf: &mut Vec<f32>,
        dist: &mut Vec<crate::sampler::Sparse>,
    ) -> Res<bool> {
        let Self { k, arena, maskb, held, lm, mtp, flash, pos: dpos, .. } = self;
        let k = &*k;
        let (Some(m), Some(f), Some(lm)) = (mtp.as_mut(), flash.as_mut(), lm.as_ref()) else { return Ok(false) };
        let ready = pos > 0 && *dpos == pos && m.r_pos == Some(pos) && m.embed.is_some() && lm.kind == 7 && k.small && k.flash_behind_at(f, pos);
        if kmax == 0 || !ready {
            return Ok(false);
        }
        let _st = k.c.st.lock().unwrap();
        k.c.current()?;
        arena.pass += 1;
        unsafe { cu::memcpy_htod_async(k.s.ids.ptr, &[anchor as i32], k.c.stream) }.map_err(derr)?;
        k.put_pin(m.cells.ptr, &[pos as i32 - 1])?;
        let vocab = k.draft_ids(recent);
        Self::draft_cell(k, arena, maskb, held, m, head, lm, 0, pos - 1, vocab, Some(f.first_row()))?;
        m.filled = m.filled.max(pos);
        let embed = m.embed.as_ref().ok_or("qwen4 cuda: the MTP head has no embedding table on the card")?;
        k.flash_draft_behind(f, lm, embed, anchor, emb, pos, kmax, vocab, draw, out, conf, dist)?;
        Ok(true)
    }

    /// Fill the arena with the experts a profile ranks hottest, `(layer,
    /// expert)`: the first tokens meet a warm arena. Returns how many went in.
    /// `ram`: the bytes of RAM still free for pinned pages and those of the n-gram table, one account for all
    /// cards (`Dev::prefill`); what this card pins is taken off the first.
    fn prefill(&mut self, layers: &[Layer], ranked: &[(usize, usize)], ram: &mut (usize, usize)) -> Res<usize> {
        let Self { k, arena, .. } = self;
        let (d, c) = (&k.d, k.c);
        if layers.len() != self.layers.len() {
            return Err("qwen4 cuda: prefill with other layers".into());
        }
        let _st = c.st.lock().unwrap();
        c.current()?;
        let mut by_layer: Vec<Vec<usize>> = vec![Vec::new(); layers.len()];
        // the free slots only: the MTP head's experts already hold theirs, and an admission past the room
        // would evict a hotter expert of an earlier layer
        let room = arena.n.saturating_sub(arena.used);
        if ranked.is_empty() && room > 0 && !arena.holds_main() {
            let mut left = room;
            'fill: for e in 0..d.ne {
                for (li, l) in layers.iter().enumerate() {
                    if left == 0 {
                        break 'fill;
                    }
                    if e < l.moe.experts.len() && is_arena_exp(&l.moe.experts[e], d) {
                        by_layer[li].push(e);
                        left -= 1;
                    }
                }
            }
        } else {
            for &(l, e) in ranked.iter().filter(|&&(l, e)| l < layers.len() && e < d.ne && is_arena_exp(&layers[l].moe.experts[e], d)).take(room) {
                by_layer[l].push(e);
            }
        }
        let mut slot_of = vec![0u64; d.ne];
        let mut n = 0;
        for (li, order) in by_layer.iter().enumerate() {
            if order.is_empty() {
                continue;
            }
            arena.admit_layer(li, order, &layers[li].moe.experts, d, c, &mut slot_of)?;
            c.sync()?;
            arena.pending = false;
            n += order.len();
        }
        arena.admitted = 0;
        arena.evicted = 0;
        arena.stage_ms = 0.0;
        // a backbone held whole (`Seg::new` loads it when it fits) leaves no expert outside the arena to pin
        if arena.holds_main() {
            return Ok(n);
        }
        // `CMF_QWEN_CUDA_REG=1`: the experts outside the prefilled arena (the ones it keeps
        // missing) get their file pages pinned, up to `CMF_QWEN_CUDA_REG_MB` (default: all of them).
        // Unset, they are pinned when the RAM holds them beside the n-gram table with 8 GB to spare (a prompt's
        // misses then never wait on the disk: on a 62 GB container the first requests ran 1.5-2x faster); `0`
        // never pins.
        let reg = std::env::var("CMF_QWEN_CUDA_REG").ok().map(|v| v.trim().to_string());
        let (tier, forced) = host_tier(d.gbits);
        if tier && arena.pins.is_none() && arena.tier.is_none() && !layers.iter().any(|l| l.moe.experts.iter().any(|f| !is_arena_exp(f, d))) {
            let all: usize = layers.iter().map(|l| l.moe.experts.len()).sum();
            let main = arena.main_layers() as u32;
            let outside = all - arena.map.keys().filter(|&&k| (k >> 16) < main).count().min(all);
            let want = (outside + tier_spare()).min(all);
            let (bytes, avail) = (want * slot_bytes(d), ram.0);
            // (0: a host that does not tell)
            if forced || avail >= bytes + (4 << 30) {
                let t0 = Instant::now();
                match fill_tier(c, arena, layers, d, want, all) {
                    Ok(t) => {
                        let cells = arena.main_layers() * arena.tbl_stride;
                        let (u, m) = (Buf::new(cells * 4)?, Buf::new(cells * 4)?);
                        for b in [&u, &m] {
                            go!(c, k.q.zero, (blocks(cells), 1), 256; b.ptr, cells as u64);
                        }
                        (arena.zc_use, arena.zc_miss) = (Some(u), Some(m));
                        arena.zc_score = vec![0.0; cells];
                        arena.tier = Some(t);
                        arena.zc_full = true;
                        arena.epoch += 1;
                        ram.0 = if ram.0 > 0 { ram.0.saturating_sub(bytes).max(1) } else { 0 };
                        eprintln!(
                            "qwen4 cuda: the {outside} experts outside the arena are in page-locked memory ({:.1} GB with the spare slots, {:.1} s; {:.1} GB of RAM were available): the card reads them in place, the hottest move into the arena between windows",
                            bytes as f64 / 1e9,
                            t0.elapsed().as_secs_f64(),
                            avail as f64 / 1e9
                        );
                        return Ok(n);
                    }
                    Err(e) => eprintln!("{e}: the experts outside the arena stay in the file's pages"),
                }
            } else {
                eprintln!(
                    "qwen4 cuda: {:.1} GB of experts outside the arena, {:.1} GB of RAM available: no room to page-lock them",
                    bytes as f64 / 1e9,
                    avail as f64 / 1e9
                );
            }
        }
        if reg.as_deref() != Some("0") && arena.stage.is_some() && arena.pins.is_none() {
            let budget = std::env::var("CMF_QWEN_CUDA_REG_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).map_or(usize::MAX, |mb| mb << 20);
            let mut sel: Vec<Vec<bool>> = vec![vec![true; d.ne]; layers.len()];
            // `CMF_QWEN_CUDA_REG_ALL=1`: the arena's own experts too (default on for lean cards when RAM fits)
            let reg_all_env = std::env::var("CMF_QWEN_CUDA_REG_ALL").ok().map(|v| v.trim().to_string());
            let mut reg_all = match reg_all_env.as_deref() {
                Some("1") => true,
                Some("0") => false,
                _ => lean_card(),
            };
            let exclude_arena = |sel: &mut [Vec<bool>]| {
                // the experts the arena holds now, not the profile's head: these two differ by what did not fit
                for &key in arena.map.keys() {
                    let (l, e) = ((key >> 16) as usize, (key & 0xffff) as usize);
                    if l < sel.len() && e < d.ne {
                        sel[l][e] = false;
                    }
                }
            };
            if reg_all && reg_all_env.is_none() {
                let (avail, table) = *ram;
                let all_arena: usize = layers
                    .iter()
                    .flat_map(|l| l.moe.experts.iter())
                    .filter(|f| is_arena_exp(f, d))
                    .count();
                // 0: the RAM is not known here (Windows, macOS): as before the check
                if avail > 0 && all_arena * slot_bytes(d) + table + (8 << 30) > avail {
                    reg_all = false;
                }
            }
            if !reg_all {
                exclude_arena(&mut sel);
                // zero copy: `CMF_QWEN_ZC_SPARE=<n>` pins up to n of the arena's coldest experts too, as far as the
                // RAM holds them beside the n-gram table with 8 GB to spare, so a refill (`CMF_QWEN_SELF_PACK=1`)
                // may trade them for what a request routes to. Off by default: the refill from the prompt's
                // routing left the aquarium's window as it was (35.4 vs 35.0 ms)
                if zero_copy() && !layers.iter().any(|l| l.moe.experts.iter().any(|f| !is_arena_exp(f, d))) {
                    let outside: usize = sel.iter().map(|v| v.iter().filter(|&&b| b).count()).sum();
                    let (avail, table) = *ram;
                    let room = avail.saturating_sub(table + (8 << 30) + outside * slot_bytes(d)) / slot_bytes(d).max(1);
                    // under swaps the arena's experts go out again: as many as the RAM holds stay readable in place
                    let cap = std::env::var("CMF_QWEN_ZC_SPARE").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(if zc_swaps() { usize::MAX } else { 0 });
                    let mut extra = 0usize;
                    // the arena's experts, hottest first where a profile ranked them
                    let mut held: Vec<(usize, usize)> = ranked
                        .iter()
                        .copied()
                        .filter(|&(l, e)| l < sel.len() && e < d.ne && arena.map.contains_key(&(((l as u32) << 16) | e as u32)))
                        .collect();
                    if ranked.is_empty() {
                        held = arena.map.keys().map(|&k| ((k >> 16) as usize, (k & 0xffff) as usize)).filter(|&(l, e)| l < sel.len() && e < d.ne).collect();
                        held.sort_unstable_by_key(|&(l, e)| (e, l));
                    }
                    for &(l, e) in held.iter().rev().take(room.min(cap)) {
                        sel[l][e] = true;
                        extra += 1;
                    }
                    if extra > 0 {
                        eprintln!("qwen4 cuda: zero copy: {extra} of the arena's coldest experts pinned too (the arena trades them per request)");
                    }
                }
            }
            // with the host computing the misses the pinned pages only feed the admissions (`admit_hot` takes
            // none without them: at 12 GB that was 87.9 against 98.4 tok/s), so the unset default pins what the
            // RAM holds beside the n-gram table with 4 GB to spare, the profile's hottest experts first
            let mut host_pins = false;
            if reg.is_none() && cpu_experts() {
                let (avail, table) = *ram;
                let outside: usize = sel.iter().map(|v| v.iter().filter(|&&b| b).count()).sum();
                let room = avail.saturating_sub(table + (4 << 30)) / slot_bytes(d).max(1);
                if room < outside {
                    let mut keep: Vec<Vec<bool>> = vec![vec![false; d.ne]; layers.len()];
                    let mut left = room;
                    let by_heat = ranked.iter().copied().filter(|&(l, e)| l < sel.len() && e < d.ne);
                    let by_index = (0..sel.len()).flat_map(|l| (0..d.ne).map(move |e| (l, e)));
                    for (l, e) in by_heat.chain(by_index) {
                        if left == 0 {
                            break;
                        }
                        if sel[l][e] && !keep[l][e] {
                            keep[l][e] = true;
                            left -= 1;
                        }
                    }
                    sel = keep;
                }
                host_pins = room > 0;
                eprintln!(
                    "qwen4 cuda: {} of {outside} experts outside the arena pinned for the admissions, hottest first (the n-gram table {:.1} GB, {:.1} GB of RAM available)",
                    room.min(outside),
                    table as f64 / 1e9,
                    avail as f64 / 1e9
                );
            }
            let (mut ranges, mut total) = (Vec::with_capacity(layers.len()), 0usize);
            let mut zc: Vec<Vec<[u64; 3]>> = vec![vec![[0u64; 3]; d.ne]; layers.len()];
            for (li, l) in layers.iter().enumerate() {
                // page runs of the layer's chosen experts, merged where they touch
                let mut runs: Vec<(usize, usize)> = Vec::new();
                for (e, f) in l.moe.experts.iter().enumerate() {
                    if !sel[li][e] {
                        continue;
                    }
                    // a hot expert is read from its tube, not from the file's pages
                    let Ok(parts) = (if is_arena_exp(f, d) { expert_parts(f, d) } else { Err(String::new()) }) else {
                        sel[li][e] = false;
                        continue;
                    };
                    if total >= budget {
                        sel[li][e] = false;
                        continue;
                    }
                    // the three matrices in the file: the card reads them in place through a descriptor
                    zc[li][e] = [parts[0].as_ptr() as u64, parts[1].as_ptr() as u64, parts[2].as_ptr() as u64];
                    for p in parts {
                        let a = p.as_ptr() as usize;
                        runs.push((a & !4095, (a + p.len() + 4095) & !4095));
                    }
                    total += slot_bytes(d);
                }
                runs.sort_unstable();
                let mut merged: Vec<(usize, usize)> = Vec::new();
                for (a, b) in runs {
                    match merged.last_mut() {
                        Some(last) if a <= last.1 => last.1 = last.1.max(b),
                        _ => merged.push((a, b)),
                    }
                }
                ranges.push(merged.into_iter().map(|(a, b)| (a, b - a)).collect::<Vec<_>>());
            }
            let (ram_free, table) = *ram;
            let fits = || {
                let avail = ram_free;
                let ok = avail >= total + table + (8 << 30);
                eprintln!(
                    "qwen4 cuda: {:.1} GB of experts outside the arena, the n-gram table {:.1} GB, {:.1} GB of RAM available: {}",
                    total as f64 / 1e9,
                    table as f64 / 1e9,
                    avail as f64 / 1e9,
                    if ok { "pinning them" } else { "left to the page cache" }
                );
                ok
            };
            if reg.as_deref() == Some("1") || host_pins || fits() {
                if ram.0 > 0 {
                    // (0 stands for a host that does not tell; an account used up is not that)
                    ram.0 = ram.0.saturating_sub(total).max(1);
                }
                arena.beside = cpu_beside() && sel.iter().zip(layers).all(|(s, l)| s.iter().take(l.moe.experts.len()).all(|&p| p));
                // an arena filled by index has to learn what is hot, which zero copy stops unless the swaps do it
                let zc_on = zero_copy() && (!ranked.is_empty() || zc_swaps()) && !layers.iter().any(|l| l.moe.experts.iter().any(|f| !is_arena_exp(f, d)));
                // zero copy waits for the pins: a prompt that came first would evict experts nobody maps
                arena.pins = Some(Pins::start(c, sel, ranges, zc_on, arena.mate.is_some()));
                if zc_on {
                    let n = zc.len();
                    let cand: usize = zc.iter().map(|v| v.iter().filter(|p| p[0] != 0).count()).sum();
                    arena.zc_dsc = Buf::new(n * d.ne * 24).ok();
                    eprintln!("qwen4 cuda: zero copy: {cand} experts can be read in place");
                    arena.zc_dev = vec![vec![0u64; d.ne]; n];
                    arena.zc_ready = vec![false; n];
                    arena.zc = zc;
                    // mapped now, so the first prompt's experts are read in place instead of evicting the arena's
                    arena.zc_poll();
                    if zc_swaps() {
                        let cells = arena.main_layers() * arena.tbl_stride;
                        arena.zc_use = Buf::new(cells * 4).ok();
                        arena.zc_miss = Buf::new(cells * 4).ok();
                        for b in [&arena.zc_use, &arena.zc_miss].into_iter().flatten() {
                            go!(c, k.q.zero, (blocks(cells), 1), 256; b.ptr, cells as u64);
                        }
                        arena.zc_score = vec![0.0; cells];
                        eprintln!("qwen4 cuda: zero copy with swaps: the hottest misses of each window come into the arena between windows");
                    }
                    if !arena.zc_full {
                        eprintln!("qwen4 cuda: zero copy: the route does not cover every expert; misses stay on the staging");
                    }
                }
            }
        }
        Ok(n)
    }

    /// Whether this segment has arena-backed experts outside VRAM without pinned host pages (not a latent stack:
    /// its experts lie in a bank of their own, `LatBank`, and the arena holds only the MTP head's).
    fn has_unpinned_spill(&self) -> bool {
        self.lat.is_none()
            && !self.arena.holds_main()
            && !self.layers.iter().all(|l| l.moe.all_tubes)
            && self.arena.pins.is_none()
            && self.arena.tier.is_none()
    }

    /// Bytes of the backbone's experts outside the arena.
    fn spill_bytes(&self) -> usize {
        let a = &self.arena;
        (a.main_layers() * a.hist_ne).saturating_sub(a.map.len()) * a.slot
    }

    /// On a card with memory to spare the attention caches and the index masks take their size for the whole context
    /// window before the first token: a cache that grows in the middle of a prompt makes the card wait for the host (50 ms
    /// of a first prompt of 27,000 tokens), and the captured windows are of no use after it. `CMF_QWEN_QSA_AMPLE=0`: off.
    /// `alone`: no other card holds a part of the stack, and a prompt's rows can go ahead of it (`Dev::forward_ahead`).
    fn ample_room(&mut self, alone: bool) -> Res<()> {
        if !env_default_on("CMF_QWEN_QSA_AMPLE") || !self.arena.holds_main() {
            return Ok(());
        }
        let k = &self.k;
        super::on_card(k.c, || {
            let _st = k.c.st.lock().unwrap();
            k.c.current()?;
            let (ctx, d) = (ctx_cap(), &k.d);
            let masks = k.n_cap * (ctx / d.cr).next_multiple_of(512) / 8;
            let ple: usize = self.layers.iter().filter_map(|l| l.ple.as_ref()).map(|p| p.pin).sum();
            let many = self.talks.count();
            let rows = (2 * k.n_cap * (d.h + ple) * 4) as u64;
            // (the places of a prompt's rows are a few dozen MiB: a card of 24 GB has those to spare as well. Without them it
            // stood 5 ms before every chunk and grew its caches in the middle of the prompt)
            if alone && ahead_on() && super::mem_free().unwrap_or(0) >= rows + (1 << 30) {
                let list = self.layers.iter().enumerate().filter_map(|(i, l)| l.ple.as_ref().map(|p| (i, p.pin))).collect();
                self.ahead = Ahead::new(k.n_cap, d.h, list).map_err(|e| eprintln!("qwen4 cuda: a prompt's rows are not sent ahead: {e}")).ok();
                let held = self.ahead.as_ref().map_or(0, |a| (a.at[0].bytes + a.at[1].bytes) as u64);
                self.held += held;
                k.c.resident.fetch_add(held, Ordering::Relaxed);
            }
            let need = kv_need(&self.layers, self.mtp.as_ref(), d, ctx, 0) + masks as u64 + rows;
            if super::mem_free().unwrap_or(0) < (2 * many as u64 + 1) * need + (4 << 30) {
                return Ok(());
            }
            let mut grown = 0u64;
            for lw in self.layers.iter_mut().chain(self.mtp.as_mut().map(|m| &mut m.lw)) {
                if let Mix::Qsa(a) = &mut lw.mix {
                    grown += k.qsa_room(a, 0, ctx)?;
                }
            }
            if self.maskb.bytes < masks {
                grown += (masks - self.maskb.bytes) as u64;
                self.maskb = Buf::new(masks)?;
            }
            self.held += grown;
            k.c.resident.fetch_add(grown, Ordering::Relaxed);
            self.ample = true;
            Ok(())
        })
    }

    /// Forget the sequence: recurrent state to zero, attention state empty.
    pub(crate) fn reset(&mut self) -> Res<()> {
        let k = &self.k;
        let _st = k.c.st.lock().unwrap();
        k.c.current()?;
        self.pending = None;
        self.arena.hist.iter_mut().for_each(|c| *c = 0);
        self.arena.hist_on = true;
        self.arena.masked = false;
        self.arena.prot.iter_mut().for_each(|p| *p = false);
        if let Some(t) = &mut self.teacher {
            t.moved(0);
        }
        if let Some(f) = &mut self.flash {
            f.forget();
        }
        if let Some(m) = &mut self.mtp {
            m.r_pos = None;
            m.filled = 0;
            if let Mix::Qsa(a) = &m.lw.mix {
                for (b, bytes) in [(&a.keys, a.keys.bytes), (&a.vals, a.vals.bytes), (&a.ikraw, a.ikraw.bytes), (&a.bkey, a.bkey.bytes)] {
                    go!(k.c, k.q.zero, (blocks(bytes / 4), 1), 256; b.ptr, (bytes / 4) as u64);
                }
            }
        }
        for l in &mut self.layers {
            if let Mix::Gdn(g) = &mut l.mix {
                g.dirty = false;
                let (ring, st) = ((k.d.kk - 1).max(1) * k.d.c_dim, k.d.nv * k.d.dk * k.d.dv);
                go!(k.c, k.q.zero, (blocks(ring), 1), 256; g.ring.ptr, ring as u64);
                go!(k.c, k.q.zero, (blocks(st), 1), 256; g.s.ptr, st as u64);
            }
            // every extra pass of a looped stack starts the sequence as the layer itself does: its recurrent state
            // zero, its attention cache read from position 0 on
            for set in &mut l.alt {
                if let MixS::Gdn { ring, s, dirty, .. } = set {
                    *dirty = false;
                    let (rn, st) = ((k.d.kk - 1).max(1) * k.d.c_dim, k.d.nv * k.d.dk * k.d.dv);
                    go!(k.c, k.q.zero, (blocks(rn), 1), 256; ring.ptr, rn as u64);
                    go!(k.c, k.q.zero, (blocks(st), 1), 256; s.ptr, st as u64);
                }
            }
            if let Some(p) = &mut l.ple {
                p.dirty = false;
                let hist = ((k.d.ple_k - 1) * k.d.ple_dil).max(1) * k.d.w;
                go!(k.c, k.q.zero, (blocks(hist), 1), 256; p.hist.ptr, hist as u64);
            }
        }
        self.pos = 0;
        Ok(())
    }
}

/// The device state of one sequence: the model's layers on one card, or cut in runs over several
/// (`CMF_CUDA_DEVICES=0,1,..`), each run a [`Seg`] on its card. A pass goes through the runs in order; between
/// two of them the hyper state (`[tokens][w]` f32) is copied card to card (NVLink where the cards have it),
/// after the card before has finished with it. Recurrent state, attention caches, n-gram inputs and experts
/// stay on the card of their layer; the head and the MTP head are on the last card.
pub(crate) struct Dev {
    segs: Vec<Seg>,
    /// `cut[i]..cut[i + 1]`: the layers of run `i`.
    cut: Vec<usize>,
    /// Tokens the device state holds.
    pub(crate) pos: usize,
    /// Host time (ms) the last pass took to queue its layers, before it waited for the cards.
    pub(crate) launch_ms: f64,
    /// Keep the stage rows of each chunk's last token (check mode).
    pub(crate) want_trace: bool,
    pub(crate) trace: Vec<(std::borrow::Cow<'static, str>, usize, Vec<f32>)>,
    /// Which MRoPE table the cards hold (`set_mrope`): the caller's key, 0 for none.
    mrope_key: usize,
}

impl Drop for Dev {
    /// A pass over several cards that stopped half-way may have left a later card's copy of an earlier card's
    /// rows in flight: every card finishes before any card's buffers go.
    fn drop(&mut self) {
        for seg in &self.segs {
            let c = seg.k.c;
            let _ = c.current();
            let _ = c.sync();
        }
    }
}

impl Dev {
    /// Place the model on the card, or on the cards of `CMF_CUDA_DEVICES`. An `Err` leaves the model on
    /// the host path.
    pub(crate) fn new(globals: &Globals, layers: &[Layer], cfg: &Cfg, inv_freq: &[f32], n_cap: usize, mtp: Option<&MtpParts>, flash: Option<&FlashParts>) -> Res<Self> {
        let (mut ords, _) = super::spread_ords();
        ords.truncate(layers.len().max(1));
        let mut cut = super::layer_cut(layers.len(), ords.len());
        if std::env::var("CMF_CUDA_SPLIT").is_err()
            && ords.len() >= 2
            && layers.len() >= ords.len() * 4
            && (mtp.is_some() || flash.is_some())
            && globals.looped.is_none()
        {
            let total_exp_bytes: u64 = layers
                .iter()
                .flat_map(|l| l.moe.experts.iter())
                .map(|f| {
                    let q = f.gate_proj.mapped_bytes().map_or(0, |b| b.len())
                        + f.up_proj.mapped_bytes().map_or(0, |b| b.len())
                        + f.down_proj.mapped_bytes().map_or(0, |b| b.len());
                    q as u64
                })
                .sum();
            let card_cap = std::env::var("CMF_GPU_VRAM_MB")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .map_or_else(vram_budget, |mb| vram_budget().min(mb << 20));
            let per_card_exp = total_exp_bytes / ords.len() as u64;
            if per_card_exp + (6 << 30) > card_cap {
                let last_cut = ords.len() - 1;
                if cut[last_cut] + 1 < cut[ords.len()] {
                    cut[last_cut] += 1;
                    eprintln!(
                        "qwen4 cuda: constrained cards ({:.1} GiB cap, {:.1} GiB experts/card); shifting 1 layer off last card -> cut {cut:?}",
                        card_cap as f64 / (1u64 << 30) as f64,
                        per_card_exp as f64 / (1u64 << 30) as f64
                    );
                }
            }
        }
        // a looped stack: one card holds the whole core, so a cut through it is refused before any card is filled
        // (the host path, which walks the passes too, then takes the sequence)
        if let Some(a) = globals.looped.as_ref()
            && crate::qwen4_loop::core_run(&cut, a.core()).is_none()
        {
            let through = cut.windows(2).find(|r| r[0] < a.core().1 && a.core().0 < r[1]).map_or((0, layers.len()), |r| (r[0], r[1]));
            return Err(loop_cut_err(a, through.0, through.1));
        }
        let multi_flash = ords.len() == 1 || multi_dflash_on();
        if flash.is_some() && !multi_flash {
            eprintln!("qwen4 cuda: the DFlash drafter stays off: disabled for multi-card stack (CMF_QWEN_MULTI_DFLASH=0)");
        }
        let flash = flash.filter(|_| multi_flash);
        let total_layers = layers.len();
        let ring_slots = if ords.len() > 1 { ords.len() + 2 } else { 1 };
        let mut segs: Vec<Seg> = Vec::with_capacity(ords.len());
        for (i, &o) in ords.iter().enumerate() {
            let c = super::ctx_at(o).map_err(|e| format!("qwen4 cuda: card {o}: {e}"))?;
            let last = i + 1 == ords.len();
            // Every call into a card's run goes through `on_card`: a helper that asks for "the thread's card"
            // (`vram_budget`, a dense matrix's upload) then gets this one. Without it a thread the engine had
            // pinned (a server slot) was switched to its own card in the middle of another card's build, and the
            // rest of that build's buffers went there: three runs' scratch on card 0, out of memory at 30 GB.
            segs.push(super::on_card(c, || Seg::new(c, globals, &layers[cut[i]..cut[i + 1]], cut[i], total_layers, cfg, inv_freq, n_cap, if last { mtp } else { None }, flash, ring_slots, last))?);
        }
        if segs.len() > 1 {
            if !segs.last().is_some_and(|s| s.flash.is_some()) {
                for s in &mut segs[..ords.len() - 1] {
                    s.tap_tx = None;
                }
            } else {
                let c_last = segs.last().unwrap().k.c;
                let mut rx = Vec::new();
                for s in &mut segs[..ords.len() - 1] {
                    if let Some(tr) = s.tap_tx.as_mut() {
                        let c_src = s.k.c;
                        let src_ptr = tr.stage.ptr;
                        let src_stride_bytes = tr.stride_bytes;
                        let done_ev = s.done_ev;
                        let k_local = tr.global_slots.len();
                        let tw_local = tr.tw_local;
                        let global_slots = tr.global_slots.clone();
                        let ack_armed = tr.ack_armed.clone();
                        let item = super::on_card(c_last, || -> Res<(dflash::TapRecv, cs::CUevent)> {
                            let _st = c_last.st.lock().unwrap();
                            c_last.current()?;
                            let dst = Buf::new(dflash::TAP_ROWS * tw_local * 2)?;
                            let slots_dev = Buf::from_slice(&global_slots)?;
                            let ack_ev = cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr)?;
                            Ok((
                                dflash::TapRecv {
                                    src_ctx: c_src.cuctx,
                                    src_ptr,
                                    src_stride_bytes,
                                    done_ev,
                                    k_local,
                                    tw_local,
                                    dst,
                                    slots_dev,
                                    ack_ev,
                                    ack_armed,
                                },
                                ack_ev,
                            ))
                        })?;
                        tr.ack_ev = item.1;
                        rx.push(item.0);
                    }
                }
                segs.last_mut().unwrap().tap_rx = rx;
            }
        }
        for i in 0..segs.len() {
            // two by two, so that a link serves one neighbour
            let j = if i ^ 1 < segs.len() { i ^ 1 } else { i.wrapping_sub(1) };
            if j < segs.len() && miss_split(segs[i].k.c, segs[j].k.c) && !segs[i].layers.iter().all(|l| l.moe.all_tubes) {
                let (own, other) = (segs[i].k.c, segs[j].k.c);
                segs[i].arena.mate = Mate::new(own, other, segs[i].k.d.sgu.max(segs[i].k.d.sd));
            }
        }
        let mut direct = false;
        if segs.len() > 1 {
            direct = true;
            for i in 1..segs.len() {
                direct &= segs[i].k.c.peer_with(segs[i - 1].k.c);
            }
            eprintln!(
                "qwen4 cuda: {} layers over {} cards {:?}, cut at {:?}; the state passes {}",
                layers.len(),
                segs.len(),
                ords,
                &cut[1..cut.len() - 1],
                if direct { "card to card" } else { "through the host (the cards cannot reach each other)" }
            );
        }
        let drafter = if segs.last().is_some_and(|s| s.flash.is_some()) {
            Some("dflash")
        } else if segs.last().is_some_and(|s| s.mtp.is_some()) {
            Some("mtp")
        } else {
            None
        };
        super::set_active_spread(ords.clone(), cut.clone(), direct, drafter);
        let alone = segs.len() == 1;
        for seg in &mut segs {
            seg.ample_room(alone)?;
            if seg.ample {
                // the other conversations' caches as well
                super::on_card(seg.k.c, || (1..seg.talks.count()).rev().chain([0]).try_for_each(|t| seg.room(t, ctx_cap()).map(|_| seg.select(t))))?;
            }
        }
        Ok(Self { segs, cut, pos: 0, launch_ms: 0.0, want_trace: false, trace: Vec::new(), mrope_key: 0 })
    }

    fn last(&self) -> &Seg {
        self.segs.last().expect("a device has a segment")
    }

    fn last_mut(&mut self) -> &mut Seg {
        self.segs.last_mut().expect("a device has a segment")
    }

    /// Largest chunk a call takes.
    pub(crate) fn chunk(&self) -> usize {
        self.segs.iter().map(Seg::chunk).min().unwrap_or(1)
    }

    /// Fill the latent banks: every card its own layers' experts (see [`Seg::lat_fill`]); `ranked` is
    /// `(layer, expert)` over the whole model. Returns the experts placed.
    pub(crate) fn lat_fill(&mut self, layers: &[Layer], ranked: &[(usize, usize)]) -> Res<usize> {
        let mut placed = 0;
        for (i, seg) in self.segs.iter_mut().enumerate() {
            let (lo, hi) = (self.cut[i], self.cut[i + 1]);
            let own: Vec<(usize, usize)> = ranked.iter().filter(|&&(l, _)| l >= lo && l < hi).map(|&(l, e)| (l - lo, e)).collect();
            placed += super::on_card(seg.k.c, || seg.lat_fill(&layers[lo..hi], &own))?;
        }
        Ok(placed)
    }

    /// Rows a window can take back in part (the tape).
    pub(crate) fn tape(&self) -> usize {
        self.segs.iter().map(Seg::tape).min().unwrap_or(0)
    }

    /// How often each (layer, expert) was picked since the sequence began (`[layer][expert]`): the arenas'
    /// counts, the cards' layers in order.
    pub(crate) fn route_hist(&self) -> std::borrow::Cow<'_, [u32]> {
        match self.segs.as_slice() {
            [one] => std::borrow::Cow::Borrowed(one.route_hist()),
            segs => std::borrow::Cow::Owned(segs.iter().flat_map(|s| s.route_hist().iter().copied()).collect()),
        }
    }

    /// Whether the lean path is on for the round that has just run.
    pub(crate) fn lean_was(&self) -> bool {
        self.last().lean_was()
    }

    /// `CMF_QWEN_NCU=<round>`: the profiler's range around one speculation round.
    pub(crate) fn profiler_range(&self, on: bool) {
        for seg in &self.segs[..self.segs.len() - 1] {
            let _ = seg.k.c.current().and_then(|_| seg.k.c.sync());
        }
        super::on_card(self.last().k.c, || self.last().profiler_range(on));
    }

    /// The MTP head is on the card.
    pub(crate) fn has_mtp(&self) -> bool {
        self.last().has_mtp()
    }

    /// The token ids of the passes to come, from position `pos0`, for the teacher dump (`Teacher`,
    /// `CMF_QWEN_TEACHER_DUMP`): a pass that stands dumps its rows when its positions are among them. Empty `ids`
    /// clear them. Nothing when the dump is off.
    pub(crate) fn teacher_ids(&mut self, pos0: usize, ids: &[u32]) {
        if let Some(t) = self.last_mut().teacher.as_mut() {
            t.feed(pos0, ids);
        }
    }

    /// The prompt has run: refill every card's arena with what this request needs of its layers (see
    /// [`Seg::retarget`]; `pack` is `[layer][expert]` over the whole model, `max_swap` shared by the cards'
    /// layer counts). Returns (out, in).
    pub(crate) fn retarget(&mut self, layers: &[Layer], pack: Option<&[f32]>, mix: f32, max_swap: usize) -> Res<(u64, u64)> {
        let nl = layers.len().max(1);
        let ne = pack.map_or(0, |p| p.len() / nl);
        let mut moved = (0u64, 0u64);
        for (i, seg) in self.segs.iter_mut().enumerate() {
            let (lo, hi) = (self.cut[i], self.cut[i + 1]);
            let own = pack.map(|p| &p[lo * ne..hi * ne]);
            let (out, inn) = super::on_card(seg.k.c, || seg.retarget(&layers[lo..hi], own, mix, (max_swap * (hi - lo)).div_ceil(nl)))?;
            moved = (moved.0 + out, moved.1 + inn);
        }
        Ok(moved)
    }

    /// The host's expert workers over two NUMA nodes (a model on one card; see [`Seg::host_nodes`]).
    pub(crate) fn host_nodes(&self, layers: &[Layer], ranked: &[(usize, usize)], main: Option<&crate::pool::Pool>) {
        if self.segs.len() == 1 {
            super::on_card(self.segs[0].k.c, || self.segs[0].host_nodes(layers, ranked, main));
        }
    }

    pub(crate) fn cpu_bench(&self, layers: &[Layer]) {
        if self.segs.len() == 1 {
            super::on_card(self.segs[0].k.c, || self.segs[0].cpu_bench(layers));
        }
    }

    /// Put the MTP head's experts on its card. Returns how many.
    pub(crate) fn warm_mtp(&mut self, head: &Layer) -> Res<usize> {
        let seg = self.last_mut();
        super::on_card(seg.k.c, || seg.warm_mtp(head))
    }

    pub(crate) fn mtp_off(&mut self) {
        let seg = self.last_mut();
        super::on_card(seg.k.c, || seg.mtp_off())
    }

    /// Draft up to `kmax` tokens after `tok0` with the MTP head (see [`Seg::draft`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft(&mut self, head: &Layer, embed: &dyn Fn(u32, &mut [f32]), tok0: u32, pos: usize, kmax: usize, recent: &[u32], out: &mut Vec<u32>) -> Res<bool> {
        let seg = self.last_mut();
        super::on_card(seg.k.c, || seg.draft(head, embed, tok0, pos, kmax, recent, out))
    }

    /// Whether the block drafter starts from the MTP head's draft (`draft_behind`).
    pub(crate) fn flash_behind(&self) -> bool {
        self.last().flash.as_ref().is_some_and(|f| f.is_behind())
    }

    /// See [`Seg::draft_behind`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_behind(
        &mut self,
        head: &Layer,
        anchor: u32,
        emb: &[f32],
        pos: usize,
        kmax: usize,
        recent: &[u32],
        draw: Option<&DraftDraw>,
        out: &mut Vec<u32>,
        conf: &mut Vec<f32>,
        dist: &mut Vec<crate::sampler::Sparse>,
    ) -> Res<bool> {
        let seg = self.last_mut();
        super::on_card(seg.k.c, || seg.draft_behind(head, anchor, emb, pos, kmax, recent, draw, out, conf, dist))
    }

    /// The block drafter's drafts a round, 0 without one.
    pub(crate) fn flash_len(&self) -> usize {
        self.last().flash.as_ref().map_or(0, |f| f.block - 1)
    }

    /// Whether experts come and go: the cards do not hold all of them.
    pub(crate) fn partly(&mut self) -> bool {
        self.segs.iter_mut().any(|s| !s.layers.iter().all(|l| l.moe.all_tubes) && !s.arena.whole())
    }

    /// Up to `kmax` drafts of the block drafter after `anchor` (the token at `pos`, its embedding row `emb`) and each
    /// one's share of its row's candidates. `recent`: the last accepted tokens (`draft_vocab`). `Ok(false)`: its
    /// context does not reach `pos`. `draw`: see `DraftDraw`; `dist` stays empty where the best candidates were taken.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn flash_draft(
        &mut self,
        anchor: u32,
        emb: &[f32],
        pos: usize,
        kmax: usize,
        recent: &[u32],
        draw: Option<&DraftDraw>,
        out: &mut Vec<u32>,
        conf: &mut Vec<f32>,
        dist: &mut Vec<crate::sampler::Sparse>,
    ) -> Res<bool> {
        let Seg { k, flash, lm, pos: at, arena, layers, .. } = self.last_mut();
        let (Some(f), Some(lm)) = (flash.as_mut(), lm.as_ref()) else { return Ok(false) };
        if *at != pos {
            return Ok(false);
        }
        super::on_card(k.c, || {
            let _st = k.c.st.lock().unwrap();
            k.c.current()?;
            let soon = arena.adapt_soon(k.c, layers.len())?;
            let mut beside = || if soon { arena.adapt_early(k.c, layers.len(), &k.q) } else { Ok(()) };
            k.flash_draft(f, lm, anchor, emb, pos, kmax, recent, draw, &mut beside, out, conf, dist)
        })
    }

    /// Whether another drafter writes the rounds from here on (`Flash::rest`).
    pub(crate) fn flash_rest(&mut self, rest: bool) {
        if let Some(f) = self.last_mut().flash.as_mut() {
            f.rest(rest);
        }
    }

    /// Leave the block drafter out from now on.
    pub(crate) fn flash_off(&mut self) {
        let last_idx = self.segs.len().saturating_sub(1);
        for (i, seg) in self.segs.iter_mut().enumerate() {
            super::on_card(seg.k.c, || {
                let _ = seg.k.c.current();
                let _ = seg.k.c.sync();
                // a recorded step copies the taps into the drafter's buffers
                seg.graphs.clear();
                seg.tap_tx = None;
                if i == last_idx {
                    seg.flash = None;
                    seg.tap_rx.clear();
                }
            });
        }
    }

    /// Fill every card's arena with the experts of its layers a profile ranks hottest (`ranked`:
    /// `(layer, expert)` over the whole model). Returns how many went in.
    pub(crate) fn prefill(&mut self, layers: &[Layer], ranked: &[(usize, usize)]) -> Res<usize> {
        let mut placed = 0;
        // read once: a card's pages may still be on their way into the driver when the next one asks
        let mut ram = (crate::qwen4_exp::mem_available(), crate::qwen4_exp::ple_table_bytes(layers));
        for (i, seg) in self.segs.iter_mut().enumerate() {
            let (lo, hi) = (self.cut[i], self.cut[i + 1]);
            let own: Vec<(usize, usize)> = ranked.iter().filter(|&&(l, _)| l >= lo && l < hi).map(|&(l, e)| (l - lo, e)).collect();
            placed += super::on_card(seg.k.c, || seg.prefill(&layers[lo..hi], &own, &mut ram))?;
        }
        Ok(placed)
    }

    /// True if any card holds unpinned experts outside its VRAM arena (so `cache_trim` must not drop them).
    pub(crate) fn has_unpinned_spill(&self) -> bool {
        self.segs.iter().any(|seg| seg.has_unpinned_spill())
    }

    /// Bytes of experts the page cache has to keep beside the n-gram table.
    pub(crate) fn spill_bytes(&self) -> usize {
        self.segs.iter().filter(|seg| seg.has_unpinned_spill()).map(|seg| seg.spill_bytes()).sum()
    }

    /// Forget the sequence: position 0, the recurrent state and the histories cleared.
    pub(crate) fn reset(&mut self) -> Res<()> {
        for seg in &mut self.segs {
            super::on_card(seg.k.c, || seg.reset())?;
        }
        self.pos = 0;
        Ok(())
    }

    /// One pass through the runs in order: the first takes the embedding rows, each next one the hyper
    /// state the one before left (its stream waited for), the last gives `out`.
    fn pass(&mut self, layers: &[Layer], emb: &[f32], ple: &dyn Fn(usize) -> Vec<Vec<f32>>, pos0: usize, hold: bool, out: Out) -> Res<()> {
        let ns = self.segs.len();
        if layers.len() != self.cut[ns] {
            return Err(format!("qwen4 cuda: {} layers for a device of {}", layers.len(), self.cut[ns]));
        }
        let Self { segs, cut, pos, launch_ms, want_trace, trace, .. } = self;
        trace.clear();
        *launch_ms = 0.0;
        let mut prev: Option<(&'static Ctx, u64, cs::CUevent, usize)> = None;
        let mut out = Some(out);
        for (i, seg) in segs.iter_mut().enumerate() {
            let (lo, hi) = (cut[i], cut[i + 1]);
            seg.want_trace = *want_trace;
            let input = match prev {
                None => In::Emb(emb),
                Some((from, ptr, ev, n)) => In::Peer { from, ptr, ev: Some(ev), n, emb },
            };
            let own = |li: usize| ple(li + lo);
            let o = if i + 1 == ns { out.take().unwrap_or(Out::None) } else { Out::Pipe };
            // `CMF_QWEN_KT_CHUNK=1`: the kernel times of a prompt's chunks, the first one left out
            let timed = pos0 > 0 && emb.len() / seg.k.d.h > SMALL_ROWS && std::env::var("CMF_QWEN_KT_CHUNK").is_ok_and(|v| v.trim() == "1");
            if timed {
                seg.profiler_range(true);
            }
            super::on_card(seg.k.c, || seg.run(&layers[lo..hi], input, &own, pos0, hold, o, None, 0))?;
            if timed {
                seg.profiler_range(false);
            }
            *launch_ms += seg.launch_ms;
            trace.extend(seg.trace.drain(..).map(|(what, li, v)| (what, li + lo, v)));
            prev = Some((seg.k.c, seg.k.s.hyper.ptr, seg.done_ev, emb.len() / seg.k.d.h));
        }
        *pos = segs[ns - 1].pos;
        Ok(())
    }

    /// How many cards the stack lies over.
    pub(crate) fn cards(&self) -> usize {
        self.segs.len()
    }

    /// A prompt of several chunks through the cards as a pipeline. One after another, each card waits three
    /// quarters of the time for the others; here every card has a thread of its own: it takes a chunk from
    /// the card before (a peer copy, after which that card goes on with its next chunk), runs its layers and
    /// hands the chunk on, so from the fourth chunk on all four cards work at once. A card sees the chunks in
    /// order: its recurrent state and histories move as in one pass after another. `next(j)` makes chunk
    /// `j`'s host rows on the calling thread while the cards run the chunks before it; the last card's last
    /// chunk gives `logits`. Whole chunks only: a chunk's cost is mostly the read of its experts' weights,
    /// the same for 400 rows as for 4000, so a chunk cut into parts is no faster than the cards in turn. `end`:
    /// the position behind the last chunk (`Core::room`).
    pub(crate) fn forward_parts(&mut self, layers: &[Layer], n_parts: usize, next: &mut dyn FnMut(usize) -> Res<Part>, pos0: usize, end: usize, logits: Option<&mut Vec<f32>>) -> Res<()> {
        use std::sync::mpsc::{Receiver, Sender, channel};
        let Self { segs, cut, pos, launch_ms, trace, .. } = self;
        let ns = segs.len();
        if layers.len() != cut[ns] {
            return Err(format!("qwen4 cuda: {} layers for a device of {}", layers.len(), cut[ns]));
        }
        let h = segs[0].k.d.h;
        let cut = &*cut;
        // where each card's finished chunk lies: the card after it copies from there
        let ups: Vec<(&'static Ctx, u64)> = segs.iter().map(|sg| (sg.k.c, sg.k.s.hyper.ptr)).collect();
        trace.clear();
        for sg in segs.iter() {
            sg.k.room.store(end.min(ctx_cap()), Ordering::Relaxed);
        }
        let mut out = Some(match logits {
            Some(l) => Out::Last(l),
            None => Out::None,
        });
        let (done_tx, done_rx) = channel::<()>();
        let (mut fed, mut prep_err): (usize, Option<String>) = (0, None);
        let done: Vec<Res<f64>> = std::thread::scope(|sc| {
            let mut hs = Vec::with_capacity(ns);
            let mut inbox: Vec<Sender<(usize, std::sync::Arc<Part>)>> = Vec::with_capacity(ns);
            // from the card before: "a chunk is final"; to the card before: "it is copied"
            let mut from_up: Option<(Receiver<()>, Sender<()>)> = None;
            for (i, seg) in segs.iter_mut().enumerate() {
                let (lo, hi) = (cut[i], cut[i + 1]);
                let last = i + 1 == ns;
                let (tx_ready, rx_ready) = channel::<()>();
                let (tx_taken, rx_taken) = channel::<()>();
                let (tx_work, rx_work) = channel::<(usize, std::sync::Arc<Part>)>();
                inbox.push(tx_work);
                let up = from_up.take();
                from_up = Some((rx_ready, tx_taken));
                let src = if i == 0 { None } else { Some(ups[i - 1]) };
                let mut o = if last { out.take() } else { None };
                let done_tx = last.then(|| done_tx.clone());
                let c = seg.k.c;
                let seg = SendMut(seg);
                let own_layers = SendLayers(&layers[lo..hi]);
                hs.push(sc.spawn(move || -> Res<f64> {
                    let (seg, own_layers) = (seg, own_layers);
                    let seg: &mut Seg = seg.0;
                    let own_layers: &[Layer] = own_layers.0;
                    super::on_card(c, || {
                        let mut ms = 0.0f64;
                        for j in 0..n_parts {
                            let (at, part) = rx_work.recv().map_err(|_| "qwen4 cuda: the prompt's rows stopped".to_string())?;
                            let n = part.emb.len() / h;
                            let input = match (src, &up) {
                                (Some((from, ptr)), Some((ready, _))) => {
                                    ready.recv().map_err(|_| "qwen4 cuda: the card before stopped".to_string())?;
                                    In::Peer { from, ptr, ev: None, n, emb: &part.emb }
                                }
                                _ => In::Emb(&part.emb),
                            };
                            let own = |li: usize| part.ple.get(li + lo).cloned().unwrap_or_default();
                            let oj = if last && j + 1 == n_parts { o.take().unwrap_or(Out::None) } else { Out::None };
                            let taken = || {
                                if let Some((_, t)) = &up {
                                    let _ = t.send(());
                                }
                            };
                            seg.run(own_layers, input, &own, at, false, oj, Some(&taken), j % (ns + 2))?;
                            ms += seg.launch_ms;
                            if last {
                                if let Some(d) = &done_tx {
                                    let _ = d.send(());
                                }
                            } else {
                                tx_ready.send(()).map_err(|_| "qwen4 cuda: the card after stopped".to_string())?;
                                rx_taken.recv().map_err(|_| "qwen4 cuda: the card after stopped".to_string())?;
                            }
                        }
                        Ok(ms)
                    })
                }));
            }
            drop(from_up);
            drop(done_tx);
            // the calling thread: a chunk's host rows while the cards run the ones before; no more than the
            // pipeline's depth and two ahead of the last card
            let (mut at, mut finished) = (pos0, 0usize);
            for j in 0..n_parts {
                while j - finished > ns + 1 {
                    if done_rx.recv().is_err() {
                        break;
                    }
                    finished += 1;
                }
                match next(j) {
                    Ok(part) => {
                        let n = part.emb.len() / h;
                        if n == 0 || part.emb.len() != n * h {
                            prep_err = Some(format!("qwen4 cuda: a chunk of {} floats for rows of {h}", part.emb.len()));
                            break;
                        }
                        let part = std::sync::Arc::new(part);
                        if inbox.iter().any(|tx| tx.send((at, part.clone())).is_err()) {
                            break;
                        }
                        at += n;
                        fed += 1;
                    }
                    Err(e) => {
                        prep_err = Some(e);
                        break;
                    }
                }
            }
            drop(inbox);
            hs.into_iter().map(|t| t.join().unwrap_or_else(|_| Err("qwen4 cuda: a card's thread panicked".into()))).collect()
        });
        for sg in segs.iter() {
            sg.k.room.store(0, Ordering::Relaxed);
        }
        // a card's own error names the cause; "stopped" lines are its echoes
        let mut total = 0.0;
        let mut err = prep_err;
        for r in done {
            match r {
                Ok(ms) => total += ms,
                Err(e) => {
                    if err.as_ref().is_none_or(|old| old.contains("stopped") && !e.contains("stopped")) {
                        err = Some(e);
                    }
                }
            }
        }
        if let Some(e) = err {
            return Err(e);
        }
        if fed != n_parts {
            return Err(format!("qwen4 cuda: {fed} of {n_parts} chunks went through the cards"));
        }
        *launch_ms = total;
        *pos = segs[ns - 1].pos;
        Ok(())
    }

    /// Whether one card reads its prompts with the next chunk's rows on their way (`forward_ahead`).
    pub(crate) fn sends_ahead(&self) -> bool {
        self.segs.len() == 1 && self.segs[0].ahead.is_some() && !self.want_trace && self.chunk() > SMALL_ROWS
    }

    /// `forward_parts` on one card, the chunks' rows made in page-locked memory and sent while the card runs the chunk
    /// before: `total` tokens at `pos0` in chunks of `chunk`. A chunk starts when its embedding rows are on their way; its
    /// n-gram rows follow while the card is in the layers before the one that takes them.
    pub(crate) fn forward_ahead(&mut self, layers: &[Layer], total: usize, chunk: usize, fill: &FillRows, pos0: usize, logits: Option<&mut Vec<f32>>) -> Res<()> {
        use std::sync::mpsc::channel;
        let Self { segs, pos, launch_ms, trace, .. } = self;
        let seg = &mut segs[0];
        let mut ahead = seg.ahead.take().ok_or("qwen4 cuda: no room for rows ahead")?;
        let (c, h, parts) = (seg.k.c, seg.k.d.h, total.div_ceil(chunk));
        trace.clear();
        seg.k.room.store((pos0 + total).min(ctx_cap()), Ordering::Relaxed);
        let (tx, rx) = channel::<(usize, DevPart)>();
        let (done_tx, done_rx) = channel::<()>();
        let mut out = Some(logits.map_or(Out::None, Out::Last));
        let own_layers = SendLayers(layers);
        let to_seg = SendMut(&mut *seg);
        let (sent, ran) = std::thread::scope(|sc| {
            let t = sc.spawn(move || -> Res<f64> {
                let (to_seg, own_layers) = (to_seg, own_layers);
                let (seg, layers): (&mut Seg, &[Layer]) = (to_seg.0, own_layers.0);
                super::on_card(c, || {
                    let mut ms = 0.0f64;
                    for j in 0..parts {
                        let (at, part) = rx.recv().map_err(|_| "qwen4 cuda: the prompt's rows stopped".to_string())?;
                        let o = if j + 1 == parts { out.take().unwrap_or(Out::None) } else { Out::None };
                        seg.run(layers, In::EmbDev(&part), &|_| Vec::new(), at, false, o, None, j % 3)?;
                        ms += seg.launch_ms;
                        let _ = done_tx.send(());
                    }
                    Ok(ms)
                })
            });
            let sent = super::on_card(c, || -> Res<()> {
                let mut done = 0usize;
                for j in 0..parts {
                    let (a, n) = (j * chunk, chunk.min(total - j * chunk));
                    // its place on the card is free once chunk `j - 2` is through
                    while j >= 2 && done < j - 1 {
                        done_rx.recv().map_err(|_| "qwen4 cuda: the card's thread stopped")?;
                        done += 1;
                    }
                    let (part, ple_sent) = ahead.part(j, n, h);
                    let (emb, there, ple, ple_there) = (part.emb, part.there, part.ple.clone(), part.ple_there);
                    ahead.send(fill, None, a, n, h, emb)?;
                    unsafe { cu::event::record(there, ahead.stream) }.map_err(derr)?;
                    tx.send((pos0 + a, part)).map_err(|_| "qwen4 cuda: the card's thread stopped")?;
                    for (i, &(li, to)) in ple.iter().enumerate() {
                        ahead.send(fill, Some(li), a, n, ahead.ple[i].1, to)?;
                    }
                    unsafe { cu::event::record(ple_there, ahead.stream) }.map_err(derr)?;
                    // one for every layer that asks
                    for _ in &ple {
                        let _ = ple_sent.send(());
                    }
                }
                Ok(())
            });
            drop(tx);
            (sent, t.join().unwrap_or_else(|_| Err("qwen4 cuda: the card's thread panicked".into())))
        });
        seg.k.room.store(0, Ordering::Relaxed);
        seg.ahead = Some(ahead);
        // the card's own error names the cause
        *launch_ms = match (ran, sent) {
            (Ok(ms), Ok(())) => ms,
            (Err(e), Err(s)) if e.contains("stopped") => return Err(s),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        *pos = segs[0].pos;
        Ok(())
    }

    /// Whether this device can run a layer-major prompt over `n` tokens in borrowed arena tail slots.
    pub(crate) fn can_layer_major(&self, n: usize) -> bool {
        // with a host tier one of a single chunk too: its experts come up while the layer's mixer runs (`Arena::likely`)
        let first = &self.segs[0];
        let pinned = !first.arena.zc_full && first.arena.pins.is_some() && first.k.ampere_prompt() && prompt_ahead_on() && prompt_overlap_on();
        let least = if first.arena.tier.is_some() || pinned { LAYER_MAJOR_LEAST } else { first.k.n_cap };
        self.segs.len() == 1 && n > least && self.takes_layer_major()
    }

    /// The same whatever the prompt's length: one card, which does not hold every expert.
    pub(crate) fn takes_layer_major(&self) -> bool {
        if !layer_major_prompt_on() || self.segs.len() != 1 || self.want_trace {
            return false;
        }
        let seg = &self.segs[0];
        !seg.arena.holds_main()
            && seg.lp.is_none()
            && seg.k.d.gbits != 0
            && seg.layers.iter().all(|l| l.lat.is_none() && !l.moe.has_tubes && seg.k.xg_per(&l.moe, seg.arena.slot, seg.k.n_cap) > 0)
    }

    /// Run a long prompt layer-major over all `n` tokens, borrowing temporary workspace from the arena tail and
    /// returning those slots before decode begins (`Ok(false)`: fallback to chunked `forward`).
    pub(crate) fn forward_layer_major(
        &mut self,
        layers: &[Layer],
        emb: &[f32],
        ple: &[Vec<Vec<f32>>],
        pos0: usize,
        logits: Option<&mut Vec<f32>>,
    ) -> Res<bool> {
        if !self.can_layer_major(emb.len() / self.segs[0].k.d.h) {
            return Ok(false);
        }
        let talk = self.segs[0].talks.cur();
        self.read_together(layers, &mut [Read { talk, pos0, emb, ple, logits }])
    }

    /// The prompts of several conversations (one of them the one in hand) in one layer-major pass: a layer's experts come
    /// to the card once for all of them. `Ok(false)`: nothing has run.
    pub(crate) fn read_together(&mut self, layers: &[Layer], reads: &mut [Read<'_>]) -> Res<bool> {
        if !self.takes_layer_major() {
            return Ok(false);
        }
        let seg = &mut self.segs[0];
        let home = seg.talks.cur();
        let ok = super::on_card(seg.k.c, || {
            let r = seg.forward_layer_major(layers, reads);
            seg.select(home);
            r
        })?;
        self.pos = seg.pos;
        Ok(ok)
    }

    /// The interleaved MRoPE positions of a prompt with images (`qwen4_vision::Media`), or none: the rotary
    /// kernels of every card turn position p by `table[p]` while p is inside it, by p itself past it. The table's
    /// tail sits at the plain positions (`sensenova::mrope_positions`), so decode needs nothing; a sequence without
    /// images clears it. `sections` is the model's `[t, h, w]`; the kernels hold Qwen4's.
    pub(crate) fn set_mrope(&mut self, key: usize, table: Option<(&[[i64; 3]], [usize; 3])>) -> Res<()> {
        use std::sync::atomic::Ordering;
        let key = if table.is_some() { key.max(1) } else { 0 };
        if key == self.mrope_key {
            return Ok(());
        }
        // a table half-written stays unknown: the next call writes it again
        self.mrope_key = usize::MAX;
        for seg in &self.segs {
            let k = &seg.k;
            match table {
                None if !k.mpos_live.load(Ordering::Relaxed) => {}
                None => {
                    let zero = [0i32];
                    super::on_card(k.c, || unsafe {
                        cu::memcpy_htod_async(k.mpos.ptr, &zero, k.c.stream).map_err(derr)?;
                        k.c.sync()
                    })?;
                    k.mpos_live.store(false, Ordering::Relaxed);
                }
                Some((pos, sections)) => {
                    if sections != MROPE_SECTIONS {
                        return Err(format!("qwen4 cuda: MRoPE sections {sections:?}, the kernels hold {MROPE_SECTIONS:?}"));
                    }
                    if 3 * pos.len() + 1 > k.mpos.bytes / 4 {
                        return Err(format!("qwen4 cuda: a prompt of {} positions past the context ({})", pos.len(), ctx_cap()));
                    }
                    let mut flat = Vec::with_capacity(3 * pos.len() + 1);
                    flat.push(pos.len() as i32);
                    for p in pos {
                        for &v in p {
                            flat.push(i32::try_from(v).map_err(|_| "qwen4 cuda: an MRoPE position past i32".to_string())?);
                        }
                    }
                    super::on_card(k.c, || unsafe {
                        cu::memcpy_htod_async(k.mpos.ptr, &flat, k.c.stream).map_err(derr)?;
                        k.c.sync()
                    })?;
                    k.mpos_live.store(true, Ordering::Relaxed);
                }
            }
        }
        self.mrope_key = key;
        Ok(())
    }

    /// Room for a vision tower beside the model: the elastic arena of the card the tower runs on (`ordinal`) gives
    /// up its last slots until `need` bytes are free; the next sequence from position 0 maps them back (they come
    /// back empty). Returns the bytes given and whether the arena is elastic (a card that cannot hold every expert:
    /// the tower's own buffers then leave the card after it, `gpu::vision_release`).
    pub(crate) fn make_room(&mut self, ordinal: i32, need: u64) -> Res<(u64, u64)> {
        let mut gave = 0u64;
        let mut free_after = u64::MAX;
        for seg in &mut self.segs {
            if seg.k.c.ordinal != ordinal {
                continue;
            }
            let c = seg.k.c;
            let (arena, held) = (&mut seg.arena, &mut seg.held);
            gave += super::on_card(c, || -> Res<u64> {
                let free = super::mem_free().unwrap_or(0);
                if free >= need {
                    return Ok(0);
                }
                let g = arena.shrink(c, need - free)?;
                *held = held.saturating_sub(g);
                c.resident.fetch_sub(g.min(c.resident.load(Ordering::Relaxed)), Ordering::Relaxed);
                Ok(g)
            })?;
            free_after = free_after.min(super::on_card(c, || super::mem_free().unwrap_or(0)));
        }
        if gave > 0 {
            eprintln!("qwen4 cuda: the vision tower takes {} MiB of the arena; it comes back with the prompt", gave >> 20);
        }
        Ok((gave, if free_after == u64::MAX { 0 } else { free_after }))
    }

    /// Run `n` tokens (their embedding rows `[n][h]`) at positions `pos0..`.
    /// `ple[layer][token]` are the layer's n-gram table rows (empty = the
    /// layer's side input is skipped). With `logits`, the last token's logits
    /// come back. After an `Err` the state is undefined: drop the device.
    pub(crate) fn forward(&mut self, layers: &[Layer], emb: &[f32], ple: &[Vec<Vec<f32>>], pos0: usize, logits: Option<&mut Vec<f32>>) -> Res<()> {
        let eager = |li: usize| ple.get(li).cloned().unwrap_or_default();
        self.pass(layers, emb, &eager, pos0, false, match logits {
            Some(l) => Out::Last(l),
            None => Out::None,
        })
    }

    /// `forward` with the n-gram rows of a layer asked for when the pass reaches it: the host
    /// gathers them (page faults in the table) while the card works on the layers before.
    pub(crate) fn forward_lazy(&mut self, layers: &[Layer], emb: &[f32], ple: &dyn Fn(usize) -> Vec<Vec<f32>>, pos0: usize, logits: Option<&mut Vec<f32>>) -> Res<()> {
        self.pass(layers, emb, ple, pos0, false, match logits {
            Some(l) => Out::Last(l),
            None => Out::None,
        })
    }

    /// `forward_lazy` of a chunk that is scored on the way: the chunk stands as a prompt's does (the same launches,
    /// the same state after it), and its rows `from..` are scored against `targets` (row `from + j` against
    /// `targets[j]`, the token that follows that row): `lp[j]` gets the natural log-probability of the target
    /// under the row's softmax, `arg[j]` the row's most likely token. The head runs on the last card. No logits
    /// come back.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_score(&mut self, layers: &[Layer], emb: &[f32], ple: &dyn Fn(usize) -> Vec<Vec<f32>>, pos0: usize, from: usize, targets: &[u32], lp: &mut Vec<f32>, arg: &mut Vec<u32>) -> Res<()> {
        self.pass(layers, emb, ple, pos0, false, Out::Score { from, targets, lp, arg })
    }

    /// A verify window: the chunk (at most `tape` rows) runs with the state
    /// left as it was; `ids` get every row's most likely token. `settle`
    /// then keeps the rows that stand.
    pub(crate) fn spec(&mut self, layers: &[Layer], emb: &[f32], ple: &dyn Fn(usize) -> Vec<Vec<f32>>, pos0: usize, ids: &mut Vec<u32>) -> Res<()> {
        self.pass(layers, emb, ple, pos0, true, Out::Rows(ids))
    }

    /// The logits of row `r` of the window `spec` ran (up to `ROWS_KEPT` rows), before it is settled: a sampled
    /// round draws from them.
    pub(crate) fn window_row<'a>(&'a mut self, r: usize, logits: &'a mut Vec<f32>) -> Res<&'a [f32]> {
        let seg = self.segs.last_mut().ok_or("qwen4 cuda: no card")?;
        let c = seg.k.c;
        if let (Some(rp), Some(n)) = (seg.rows_pin.as_ref(), seg.window())
            && rp.n == n
            && r < n
            && rp.held >> r & 1 == 1
        {
            let v = seg.k.d.vocab;
            super::on_card(c, || {
                c.current()?;
                unsafe { cu::event::synchronize(rp.ev[r]) }.map_err(derr)
            })?;
            // SAFETY: the block holds `ROWS_KEPT` rows, this one is down, and the next window that writes it
            // needs `&mut self`
            return Ok(unsafe { std::slice::from_raw_parts((rp.pin.ptr as *const f32).add(r * v), v) });
        }
        super::on_card(c, || {
            let _st = c.st.lock().unwrap();
            c.current()?;
            match seg.window() {
                Some(n) if n <= ROWS_KEPT && r < n => {
                    seg.k.logits_out(seg.k.s.out.ptr + (r * seg.k.d.vocab * 4) as u64, logits, seg.logits_pin.as_ref())
                }
                _ => Err("qwen4 cuda: no such window row".into()),
            }
        })?;
        Ok(logits)
    }

    /// Whether the next window's rows are drawn from on the host (`window_row`): they then start their way down
    /// with the window.
    pub(crate) fn rows_ahead(&mut self, on: bool, top: Option<TopAsk>, pen: Option<Penalty>) {
        if let Some(seg) = self.segs.last_mut() {
            seg.want_rows = on && rows_ahead_on();
            seg.want_top = top.filter(|t| on && cuts_top(t, seg.k.d.vocab));
            seg.want_pen = pen;
        }
    }

    /// Row `r` of the window `spec` ran as far as a draw needs it: its values from some depth up in `cand` (any order,
    /// no barred ones), the largest and the sum of exp((x - largest) / t) over the row. `None`: only the whole row
    /// (`window_row`) will do.
    pub(crate) fn window_top(&mut self, r: usize, cand: &mut Vec<(u32, f32)>) -> Option<(f32, f32)> {
        let seg = self.segs.last_mut()?;
        let n = seg.window()?;
        let rt = seg.rows_top.as_mut().filter(|t| t.n == n && r < n)?;
        let ask = rt.asks[r]?;
        // SAFETY: the block holds `ROWS_KEPT` rows, the first `n` came down with the window's ids; the next window that
        // writes them needs `&mut self`
        let row = unsafe { &*(rt.pin.ptr as *const TopRow).add(r) };
        let found = if (row.count >> 32) as u32 == rt.tag { row.count as u32 as usize } else { 0 };
        if found > TOP_CAP {
            // a flat row: the next ones less deep
            rt.deep = (rt.deep * 0.85).max(3.0);
            return None;
        }
        if found == 0 || !row.lmax.is_finite() {
            return None;
        }
        let barred = |id: i32| ask.bar.contains(&id);
        let mut sum: f64 = row.sum.iter().map(|&s| s as f64).sum();
        for v in row.bar.iter().filter(|v| v.is_finite()) {
            sum -= ((v - row.lmax) as f64 / ask.temperature as f64).exp();
        }
        cand.clear();
        cand.extend(row.id[..found].iter().zip(&row.val[..found]).filter(|c| !barred(*c.0)).map(|(&i, &v)| (i as u32, v)));
        // the largest is a barred token: what is left has another one
        let there = cand.iter().any(|c| c.1 == row.lmax);
        (there && sum > 0.0).then_some((row.lmax, sum as f32))
    }

    /// A draw did not find its row's cut among `window_top`'s values: the next windows take more of them.
    pub(crate) fn top_short(&mut self) {
        if let Some(rt) = self.segs.last_mut().and_then(|s| s.rows_top.as_mut()) {
            rt.deep = (rt.deep * 1.2).min(14.0);
        }
    }

    /// Keep the first `m` rows of the window `spec` ran: the recurrent state
    /// and the histories move on by `m` tokens, and the logits of row `m - 1`
    /// come back. `Ok(false)`: the window is too long for a partial settle
    /// (nothing changed; run the `m` tokens again with `forward`).
    pub(crate) fn settle(&mut self, m: usize, logits: &mut Vec<f32>) -> Res<bool> {
        let ns = self.segs.len();
        let mut kept = true;
        for (i, seg) in self.segs.iter_mut().enumerate() {
            let c = seg.k.c;
            kept &= if i + 1 == ns {
                super::on_card(c, || seg.settle(m, Some(&mut *logits), true))?
            } else {
                super::on_card(c, || seg.settle(m, None, false))?
            };
        }
        self.pos = self.segs[ns - 1].pos;
        Ok(kept)
    }

    /// Like `settle`, without downloading the `vocab` logits row or waiting on the stream:
    /// used on greedy rounds where `row_ids[a]` from `spec` is already the bonus token.
    pub(crate) fn settle_fast(&mut self, m: usize) -> Res<bool> {
        let ns = self.segs.len();
        let mut kept = true;
        for seg in self.segs.iter_mut() {
            let c = seg.k.c;
            kept &= super::on_card(c, || seg.settle(m, None, false))?;
        }
        self.pos = self.segs[ns - 1].pos;
        Ok(kept)
    }
}

/// What the driver's context takes of a card before the first buffer.
const CTX_BYTES: u64 = 512 << 20;

/// A prompt chunk's host rows for `Dev::forward_parts`: the tokens' embedding rows `[n][h]` and each
/// layer's n-gram table rows (`[layer][token]`, an empty layer skipped).
pub(crate) struct Part {
    pub emb: Vec<f32>,
    pub ple: Vec<Vec<Vec<f32>>>,
}

/// A prompt of several chunks goes through the cards as a pipeline (`Dev::forward_parts`);
/// `CMF_QWEN_PIPE=0` runs the cards one after another.
pub(crate) fn pipe_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !std::env::var("CMF_QWEN_PIPE").is_ok_and(|v| v.trim() == "0"))
}

/// A card's run handed to that card's thread for one prompt (`Dev::forward_parts`): nothing else touches it until
/// the threads are joined, and its device handles are the driver's, usable from any thread.
struct SendMut<'a>(&'a mut Seg);
// SAFETY: see above: one thread at a time, joined before the borrow ends.
unsafe impl Send for SendMut<'_> {}

/// That card's own layers for the same pass. A layer keeps scratch behind `RefCell`s, so the slice is not
/// `Sync`; the cards' slices are disjoint and the calling thread waits for the pass, so each layer still has
/// one thread.
struct SendLayers<'a>(&'a [Layer]);
// SAFETY: see above: disjoint slices, one thread each, joined before the borrow ends.
unsafe impl Send for SendLayers<'_> {}

/// A card whose budget leaves little beyond the weights: below 26 GiB.
pub(crate) fn lean_card() -> bool {
    vram_budget() < (26u64 << 30)
}

/// Rows of a window's tape: eight (a verify round), or `CMF_QWEN_CUDA_TAPE`
/// (up to 256; with the copy frames on, 256, or 64 on a lean card).
fn tape_rows(n_cap: usize) -> usize {
    let frames = std::env::var("CMF_QWEN_COPY_FRAME").is_ok_and(|v| !v.trim().is_empty() && v.trim() != "0");
    let want = std::env::var("CMF_QWEN_CUDA_TAPE")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(match frames {
            // a lean card keeps the short frames only: 192 rows of tape less is 500 MiB of experts more
            true if lean_card() => 64,
            true => 256,
            false => SMALL_ROWS,
        });
    want.clamp(SMALL_ROWS, 256).min(n_cap).max(1)
}

impl Core {
    /// `out [n][rows]` (f32) = `x [n][cols]` times the transpose of the
    /// row-major `w [rows][cols]`.
    #[allow(clippy::too_many_arguments)]
    fn gemm_w(&self, w: u64, rows: usize, cols: usize, x: u64, n: usize, out: u64, mode: Gemm) -> Res<()> {
        unsafe { self.c.gemm(true, false, rows, n, cols, 1.0, w, cols, x, cols, 0.0, out, rows, mode) }
    }

    /// `out [n][rows]` (f32) = `x [n][cols]` times a small plane's transpose, by cuBLAS in f32. An f16 plane is
    /// widened into the scratch plane in column order first: the values its f32 plane held, so the GEMM is the same.
    /// That widening is the price of the f16 plane outside the small path (a prompt's chunk, a copy frame's window
    /// over eight rows): one more launch a plane, its f16 bytes read and f32 bytes written, about 1 MB more traffic
    /// a 257 x 2048 router than the f32 plane's GEMM alone. `Build::small_plane` keeps planes the small path would
    /// not read in f16 as f32, so a decode never pays it.
    fn gemm_small(&self, p: &SmallPlane, x: u64, n: usize, out: u64) -> Res<()> {
        let w = match p.kind {
            16 | 17 => {
                let elems = p.rows * p.cols;
                if elems * 4 > self.s.wq.bytes {
                    return Err(format!("qwen4 cuda: the scratch plane cannot hold a {}x{} plane in f32", p.rows, p.cols));
                }
                let f = if p.kind == 17 { self.q.h17_f32 } else { self.q.h16_f32 };
                // a thread per 16-byte word, a row per grid row (`small_plane` keeps rows under 65536)
                go!(self.c, f, (blocks(p.cols / 8), p.rows as u32), 256;
                    p.buf.ptr, self.s.wq.ptr, p.rows as i32, p.cols as i32);
                self.s.wq.ptr
            }
            _ => p.buf.ptr,
        };
        self.gemm_w(w, p.rows, p.cols, x, n, out, Gemm::F32)
    }

    /// Multiply `s.folded` (or `s.folded_h` directly on `Gemm::Half` when `p.kind == 17` and `small_f16_gemm_on()`)
    /// by `p`'s transpose into `out`.
    fn gemm_small_folded(&self, p: &SmallPlane, n: usize, out: u64) -> Res<()> {
        if small_f16_gemm_on() && self.hi != 0 && p.kind == 17 && n >= 256 {
            return self.gemm_w(p.buf.ptr, p.rows, p.cols, self.s.folded_h.ptr, n, out, self.gw);
        }
        self.gemm_small(p, self.s.folded.ptr, n, out)
    }

    /// The softmax route of `n` token rows: of each row of `logits` (`r` apart) the top `topk` of its first `ne`,
    /// their indices into `picks` and their renormalised weights into `wts`, picks lighter than `tail` of the
    /// picked weight dropped, `mask` the table of allowed experts (0: all). The warp kernels where they cover the
    /// shape (`route_warp`), four tokens a block; else `q4_route`, a block a token.
    #[allow(clippy::too_many_arguments)]
    fn route(&self, logits: u64, picks: u64, wts: u64, n: usize, ne: usize, r: usize, topk: usize, tail: f32, mask: u64) -> Res<()> {
        let (c, q) = (self.c, self.q);
        if route_warp(c.is_volta()) && (1..=32).contains(&topk) && topk <= ne && ne <= 1024 {
            let f = if ne <= 256 {
                q.route_w8
            } else if ne <= 512 {
                q.route_w16
            } else {
                q.route_w32
            };
            let per = n.clamp(1, 4);
            go!(c, f, (n.div_ceil(per) as u32, 1), 32 * per;
                logits, picks, wts, ne as i32, r as i32, topk as i32, tail, mask, n as i32);
        } else {
            go!(c, q.route, (n as u32, 1), 256; logits, picks, wts, ne as i32, r as i32, topk as i32, tail, mask);
        }
        Ok(())
    }

    /// The projection as a dense plane in the GEMM operand type. A q8 or q4tp
    /// weight is expanded into the one scratch plane (valid until the next one).
    fn plane(&self, w: &DW, rows: usize, cols: usize) -> Res<u64> {
        self.plane_into(w, rows, cols, self.s.wq.ptr)
    }

    fn plane_into(&self, w: &DW, rows: usize, cols: usize, dst: u64) -> Res<u64> {
        match w {
            DW::Plane(b) => Ok(b.ptr),
            DW::Q8(m) => {
                go!(self.c, self.q.expand_q8, (blocks(rows * cols / 4), 1), 256;
                    m.w.ptr, m.aux0(), m.aux1(), dst, rows as i32, cols as i32, self.hi);
                Ok(dst)
            }
            DW::Q4(m) => {
                go!(self.c, self.q.expand_q4t, (blocks(rows * cols / 8), 1), 256;
                    m.w.ptr, m.aux0(), m.aux1(), dst, rows as i32, cols as i32, self.hi);
                Ok(dst)
            }
        }
    }

    /// A q8 matrix expanded into the one scratch plane (valid until the next q8 one).
    fn plane_q8(&self, m: &DevMat) -> Res<u64> {
        go!(self.c, self.q.expand_q8, (blocks(m.rows * m.cols / 4), 1), 256;
            m.w.ptr, m.aux0(), m.aux1(), self.s.wq.ptr, m.rows as i32, m.cols as i32, self.hi);
        Ok(self.s.wq.ptr)
    }

    /// Close stage `k` of the profile (waits for the stream).
    fn lap(&self, k: usize) -> Res<()> {
        if let Some(p) = &self.prof {
            let mut p = p.lock().unwrap();
            if p.sync {
                self.c.sync()?;
            }
            p.acc[k] += p.t0.elapsed().as_secs_f64() * 1e3;
            p.t0 = Instant::now();
        }
        Ok(())
    }

    fn grab(&self, ptr: u64, elems: usize) -> Res<Vec<f32>> {
        let mut v = vec![0.0f32; elems];
        unsafe { cu::memcpy_dtoh_async(&mut v, ptr, self.c.stream) }.map_err(derr)?;
        self.c.sync()?;
        Ok(v)
    }

    /// The range report of a GEMM operand buffer (debug).
    fn range(&self, what: &str, li: usize, ptr: u64, elems: usize) -> Res<()> {
        if !self.range || elems == 0 {
            return Ok(());
        }
        let v: Vec<f32> = if self.hi != 0 {
            let mut h = vec![0u16; elems];
            unsafe { cu::memcpy_dtoh_async(&mut h, ptr, self.c.stream) }.map_err(derr)?;
            self.c.sync()?;
            h.iter().map(|&x| h2f(x)).collect()
        } else {
            self.grab(ptr, elems)?
        };
        let (mut max, mut sat, mut sub, mut ss) = (0f32, 0usize, 0usize, 0f64);
        for &x in &v {
            let a = x.abs();
            max = max.max(a);
            sat += (a >= 65504.0) as usize;
            sub += (a > 0.0 && a < F16_MIN) as usize;
            ss += (a as f64) * (a as f64);
        }
        eprintln!(
            "qwen4 cuda range L{li} x {what}: max {max:.3e} rms {:.3e}, saturated {sat}, under the f16 normals {sub} of {elems}",
            (ss / elems as f64).sqrt()
        );
        Ok(())
    }

    /// Upload in stream order: a pageable copy waits for the queued kernels
    /// and is staged before the call returns.
    fn put<T: Copy>(&self, dst: u64, src: &[T]) -> Res<()> {
        unsafe { cu::memcpy_htod_async(dst, src, self.c.stream) }.map_err(derr)
    }

    /// Page-locked ring upload (`UpPin`): joins the stream without waiting for prior kernels.
    /// Falls back to pageable staging when empty or wider than a slot.
    fn put_pin<T: Copy>(&self, dst: u64, src: &[T]) -> Res<()> {
        if src.is_empty() {
            return Ok(());
        }
        let bytes = std::mem::size_of_val(src);
        let Some(up) = self.up.as_ref().filter(|u| bytes <= u.slot) else {
            return self.put(dst, src);
        };
        let i = up.next.fetch_add(1, Ordering::Relaxed) % UP_SLOTS;
        // the slot's last copy has left it (a step or more ago: this is a wait in name only)
        unsafe { cu::event::synchronize(up.ev[i]) }.map_err(derr)?;
        // SAFETY: slot `i` is `slot` bytes inside the block (256-byte aligned), no copy reads it now, and the caller holds the card
        let p = unsafe { std::slice::from_raw_parts_mut(up.pin.ptr.add(i * up.slot) as *mut T, src.len()) };
        p.copy_from_slice(src);
        unsafe { cu::memcpy_htod_async(dst, &*p, self.c.stream) }.map_err(derr)?;
        unsafe { cu::event::record(up.ev[i], self.c.stream) }.map_err(derr)
    }

    /// `put` of a step's host rows through the page-locked ring (`UpPin`).
    fn put_rows(&self, dst: u64, src: &[f32]) -> Res<()> {
        self.put_pin(dst, src)
    }

    /// `put` of small `u32` arrays (unit tables, QSA positions) through the page-locked ring (`UpPin`).
    fn put_u32_pin(&self, dst: u64, src: &[u32]) -> Res<()> {
        self.put_pin(dst, src)
    }

    /// The `vocab` logits at `src` into `logits`, through the page-locked `pin` when there is one.
    fn logits_out(&self, src: u64, logits: &mut Vec<f32>, pin: Option<&Pinned>) -> Res<()> {
        let (v, c) = (self.d.vocab, self.c);
        logits.clear();
        match pin.filter(|p| p.len >= v * 4) {
            Some(p) => {
                let dst = unsafe { std::slice::from_raw_parts_mut(p.ptr as *mut f32, v) };
                unsafe { cu::memcpy_dtoh_async(dst, src, c.stream) }.map_err(derr)?;
                c.sync()?;
                logits.extend_from_slice(dst);
            }
            None => {
                logits.resize(v, 0.0);
                unsafe { cu::memcpy_dtoh_async(logits.as_mut_slice(), src, c.stream) }.map_err(derr)?;
                c.sync()?;
            }
        }
        Ok(())
    }

    /// Whether `n` token rows go the small path.
    fn small(&self, n: usize) -> bool {
        self.small && n <= SMALL_ROWS
    }

    /// The small path's matvecs of one input: `ops[j].y [n][rows_j]` =
    /// `W_j x`, `x [n]` rows `xstride` values apart and `cols` wide. Up to
    /// five jobs a launch; the rows are split by what a block can stage.
    fn mvb(&self, ops: &[SOp], x: u64, xstride: usize, cols: usize, n: usize) -> Res<()> {
        self.mvb_x(ops, x, xstride, cols, n, false)
    }

    /// `mvb`; with `exact` (the vocabulary head) the f32 dot even in the fast precision.
    fn mvb_x(&self, ops: &[SOp], x: u64, xstride: usize, cols: usize, n: usize, exact: bool) -> Res<()> {
        let sm = &self.q.sm;
        let q4 = ops.iter().any(|o| o.kind == 13);
        let use_q = !exact && !q4 && mv_int8();
        // on the V100 a small f32 plane (the GDN's gate rows) goes along with the q8_2f jobs, a block a row
        // (`mvh_f32_v100`): one launch, and 1 us of the card where its own launch took 28
        let along = self.c.is_volta() && ops.iter().any(|o| o.kind == 7);
        // the f32 kernels take a row-major f16 plane for f32 rows
        let f16_rows = ops.iter().any(|o| o.kind == 17);
        let tc_kind = |o: &SOp| o.kind == 7 && !q4 || o.kind == 17 || (along && o.kind == 4 && o.rows <= 256);
        let all_tc = ops.iter().all(tc_kind);
        // the tensor-core launches: the q8_2f (and kind-17 f16) jobs in one launch of their own (no staged rows), the others after it
        // in the f32 code and its staging
        let tc = !exact
            && (f16_rows || !q4 && !use_q && n >= mv_tc_min_rows() && mv_tc())
            && cols.is_multiple_of(64)
            && xstride.is_multiple_of(4)
            && x.is_multiple_of(16)
            && ops.iter().any(tc_kind);
        if tc {
            if ops.len() > 5 {
                return Err(format!("qwen4 cuda: a small matvec of {} jobs over {cols} columns", ops.len()));
            }
            if !all_tc {
                let (tc_ops, rest): (Vec<SOp>, Vec<SOp>) = ops.iter().partition(|o| tc_kind(o));
                self.mvb_x(&tc_ops, x, xstride, cols, n, exact)?;
                return self.mvb_x_f32(&rest, x, xstride, cols, n, exact);
            }
            let mut jobs = [MvJob { w: 0, aux0: 0, aux1: 0, y: 0, res: 0, rows: 0, kind: 0, blk0: 0, rpb: 1 }; 5];
            let mut t0 = 0;
            while t0 < n {
                let nb = (n - t0).min(SMALL_ROWS);
                // the inputs staged: blocks of 256 threads and 16 rows for one or two inputs, of 512 threads and more rows for three or four
                let wide = nb > 2;
                let threads = if wide { 512usize } else { 256 };
                let sh = nb * cols * if mv_lo() { 8 } else { 4 } + threads * 16;
                let staged = ask() && nb <= ASK_ROWS && sh <= sm.mvs_max && ops.iter().any(|o| o.kind == 7);
                let mut blk = 0u32;
                for (j, o) in jobs.iter_mut().zip(ops) {
                    let rpb = match o.kind {
                        4 => 1,
                        7 if staged && !wide => 16,
                        7 if staged => if o.rows >= 4096 { 64 } else { 32 },
                        _ => mvh_rpb(o.rows, self.c.is_volta()),
                    };
                    *j = MvJob {
                        w: o.w,
                        aux0: o.aux0,
                        aux1: o.aux1,
                        y: o.y + (t0 * o.rows * 4) as u64,
                        res: 0,
                        rows: o.rows as i32,
                        kind: o.kind,
                        blk0: blk as i32,
                        rpb: rpb as i32,
                    };
                    blk += o.rows.div_ceil(rpb) as u32;
                }
                let (j0, j1, j2, j3, j4) = (jobs[0], jobs[1], jobs[2], jobs[3], jobs[4]);
                let xp = x + (t0 * xstride * 4) as u64;
                let (f, threads, sh) = if staged { (sm.mvs[nb - 1], threads as u32, sh) } else { (sm.mvh[nb - 1], 256, 0) };
                unsafe { self.c.launch(f, (blk, 1), threads, sh, kargs!(j0, j1, j2, j3, j4, ops.len() as i32, xp, xstride as i32, cols as i32)) }?;
                t0 += nb;
            }
            return Ok(());
        }
        self.mvb_x_f32(ops, x, xstride, cols, n, exact)
    }

    /// `mvb_x` on the f32 kernels (the int8-input and q4tp ones where those apply).
    fn mvb_x_f32(&self, ops: &[SOp], x: u64, xstride: usize, cols: usize, n: usize, exact: bool) -> Res<()> {
        let sm = &self.q.sm;
        if ops.iter().any(|o| o.kind == 17) {
            return Err("qwen4 cuda: a row-major f16 plane on kernels that do not read it".into());
        }
        let q4 = ops.iter().any(|o| o.kind == 13);
        let use_q = !exact && !q4 && mv_int8();
        let (fam, fam512) = if q4 {
            (&sm.mvt, &sm.mvt512)
        } else if use_q {
            (&sm.mvq, &sm.mvq512)
        } else {
            (&sm.mvb, &sm.mv512)
        };
        let all_q8 = ops.iter().all(|o| o.kind == 7);
        let per = if self.c.is_volta() && use_q && cols.is_multiple_of(16) {
            let qbytes = (cols >> 4) * 8 * 4;
            if all_q8 { qbytes } else { qbytes.max(cols * 4) }
        } else if q4 {
            mv_row_bytes(cols).max(mvt_row_bytes(cols))
        } else {
            mv_row_bytes(cols)
        };
        // kind 13 keeps its block's row ladders after the staged inputs
        let lad_max = if q4 { MV_RPB_MAX * MT_LAD * 4 } else { 0 };
        let cap = (sm.mvb_max.saturating_sub(lad_max) / per).min(SMALL_ROWS);
        if cap == 0 || ops.is_empty() || ops.len() > 5 {
            return Err(format!("qwen4 cuda: a small matvec of {} jobs over {cols} columns", ops.len()));
        }
        let mut jobs = [MvJob { w: 0, aux0: 0, aux1: 0, y: 0, res: 0, rows: 0, kind: 0, blk0: 0, rpb: 1 }; 5];
        // a launch with a big matrix runs 512 threads and about rows / 128 rows a block (up to 80): the inputs are
        // staged once for twice the rows (microbenchmark on the 5090: 10240 x 2560 23.7 -> 20.4 us, the vocabulary
        // head 429 -> 392 us); small matrices keep 256 threads
        let big = mv_wide() && ops.iter().any(|o| o.rows >= 4096);
        let mut t0 = 0;
        while t0 < n {
            let nb = (n - t0).min(cap);
            // the kernels of many rows hold too many registers for 512 threads
            let wide = big && fam512[nb - 1];
            let threads = if wide { 512u32 } else { 256 };
            let (mut blk, mut lad) = (0u32, 0usize);
            for (j, o) in jobs.iter_mut().zip(ops) {
                let rpb = if wide { (o.rows / 128).next_multiple_of(16).clamp(16, MV_RPB_MAX) } else { rows_per_block(o.rows) };
                if o.kind == 13 {
                    lad = lad.max(rpb * MT_LAD * 4);
                }
                *j = MvJob {
                    w: o.w,
                    aux0: o.aux0,
                    aux1: o.aux1,
                    y: o.y + (t0 * o.rows * 4) as u64,
                    res: 0,
                    rows: o.rows as i32,
                    kind: o.kind,
                    blk0: blk as i32,
                    rpb: rpb as i32,
                };
                blk += o.rows.div_ceil(rpb) as u32;
            }
            let (j0, j1, j2, j3, j4) = (jobs[0], jobs[1], jobs[2], jobs[3], jobs[4]);
            let xp = x + (t0 * xstride * 4) as u64;
            // the vocabulary head over several rows
            if ask() && !use_q && ops.len() == 1 && all_q8 && ops[0].rows >= 4096 && nb > 1 && nb * cols * 4 <= sm.mvs_max
                && cols.is_multiple_of(512) && xstride.is_multiple_of(4) && x.is_multiple_of(16) && ops[0].aux1.is_multiple_of(16)
            {
                let mut j = j0;
                j.rpb = 256;
                unsafe { self.c.launch(sm.mvf[nb - 1], (ops[0].rows.div_ceil(256) as u32, 1), 256, nb * cols * 4, kargs!(j, xp, xstride as i32, cols as i32)) }?;
                t0 += nb;
                continue;
            }
            unsafe {
                self.c.launch(
                    fam[nb - 1],
                    (blk, 1),
                    threads,
                    nb * per + lad,
                    kargs!(j0, j1, j2, j3, j4, ops.len() as i32, xp, xstride as i32, cols as i32),
                )
            }?;
            t0 += nb;
        }
        Ok(())
    }

    /// The hyper-connection fold of `n` tokens: `folded` (and its GEMM-typed
    /// copy), the inject weights in `iw`.
    fn hc_mix(&self, hc: &Hc, hyper: u64, n: usize) -> Res<()> {
        self.hc_mix_inj(hc, hyper, n, false)
    }

    /// Whether `hc_mix_inj` takes a small-path kernel that reads `s.normed` rather than `s.normed_h`.
    fn hc_small_will_fit(&self, hc: &Hc, n: usize) -> bool {
        if !self.small(n) {
            return false;
        }
        let (d, s, sm, t) = (&self.d, &self.s, &self.q.sm, &self.tune);
        match &hc.w {
            HcW::Q8 { inj, .. } => {
                let tc_fits = sm.hc_dqh.is_some()
                    && sm.hc_uqh4.is_some()
                    && !self.c.is_volta()
                    && {
                        let cw = HC_TC_CW.min(d.w);
                        let nch = d.w.div_ceil(cw);
                        let tiles = hc.lr / 16 + usize::from(hc.r > hc.lr);
                        d.hc == 4
                            && hc.lr.is_multiple_of(64)
                            && d.w.is_multiple_of(64)
                            && d.h.is_multiple_of(16)
                            && (hc.r == hc.lr || hc.r == hc.lr + d.hc)
                            && inj.is_some() == (hc.r > hc.lr)
                            && hc.r.is_multiple_of(4)
                            && nch <= 32
                            && tiles <= s.tick.bytes / 4
                            && n * hc.r <= s.low.bytes / 4
                            && nch * n * hc.r * 4 <= s.hcp.bytes
                    };
                tc_fits || self.hcq_small(hc, inj.is_some(), n).is_some()
            }
            HcW::Plane { .. } => {
                let per = if self.hi != 0 { 8 } else { 4 };
                let cw = t.cw.min(d.w);
                let nch = d.w.div_ceil(cw);
                let (dsh, ush) = (n * per * ((cw / per) | 1) * 4, n * per * ((hc.lr / per) | 1) * 4);
                d.w.is_multiple_of(per)
                    && cw.is_multiple_of(per)
                    && hc.lr.is_multiple_of(per)
                    && hc.r == hc.lr + d.hc
                    && dsh.max(ush) <= sm.hc_max
                    && nch <= 32
                    && n * hc.r <= s.low.bytes / 4
                    && nch * n * hc.r * 4 <= s.hcp.bytes
            }
        }
    }

    fn small_folded_h_ptr(&self, n: usize) -> u64 {
        let d = &self.d;
        if nv_tc_f16() && exp_x16_on() && self.exp_tc_on() && self.hi != 0 {
            return self.s.folded_h.ptr;
        }
        if hc_skip_h() && !self.range && self.small(n) && d.gbits != 0 && d.h.is_multiple_of(32) && d.inter.is_multiple_of(32) {
            0u64
        } else {
            self.s.folded_h.ptr
        }
    }

    /// Where a chunk's mixer or experts leave their output, and their inject weights: `s.blk` and `s.iw`, or in the dead
    /// f32 norm of a chunk whose mixes read the f16 one alone (`lands_late`).
    fn blk_at(&self) -> u64 {
        if self.aside.load(Ordering::Relaxed) { self.s.normed.ptr } else { self.s.blk.ptr }
    }

    fn iw_at(&self, n: usize) -> u64 {
        if self.aside.load(Ordering::Relaxed) { self.s.normed.ptr + (n * self.d.h * 4) as u64 } else { self.s.iw.ptr }
    }

    /// Whether a layer of `n` rows lands its two outputs in one launch (`q4_grms_late`; `CMF_QWEN_LATE=0`: each in the next
    /// norm's).
    fn lands_late(&self, attn: &Hc, mlp: &Hc, n: usize) -> bool {
        static V: OnceLock<bool> = OnceLock::new();
        let d = &self.d;
        *V.get_or_init(|| !std::env::var("CMF_QWEN_LATE").is_ok_and(|v| v.trim() == "0"))
            && self.up_folds(attn, n)
            && self.up_folds(mlp, n)
            && !self.range
            && self.s.normed.bytes >= n * (d.h + d.hc) * 4
    }

    /// `hc_mix`, with the previous block's `inject` folded into its first launch when `inj` is set.
    fn hc_mix_inj(&self, hc: &Hc, hyper: u64, n: usize, inj: bool) -> Res<()> {
        self.hc_mix_land(hc, hyper, n, inj, Land::Now)
    }

    /// `hc_mix_inj` under `land` (all but `Now` under `lands_late` alone).
    fn hc_mix_land(&self, hc: &Hc, hyper: u64, n: usize, inj: bool, land: Land) -> Res<()> {
        let (d, s) = (&self.d, &self.s);
        let nh = if hc_skip_h() && !self.range && self.hc_small_will_fit(hc, n) { 0u64 } else { s.normed_h.ptr };
        if nh == 0 && self.hc_mix_two(hc, hyper, n, inj)? {
            return Ok(());
        }
        // one float4 a thread: rows of up to 4096 values, aligned (CMF_QWEN_GRMS4=0 keeps the 256-thread kernels)
        let t4 = d.h.div_ceil(4).next_multiple_of(32);
        if let Land::Prompt { block, gates, store } = land {
            debug_assert!(self.up_folds(hc, n) && !self.aside.load(Ordering::Relaxed));
            go!(self.c, self.q.grms_late, ((n * d.hc) as u32, 1), t4;
                hyper, hc.norm.ptr, nh, d.h as i32, d.hc as i32, d.eps, block, gates,
                if store { s.blk.ptr } else { 0u64 }, s.iw.ptr, store as i32);
        } else if land != Land::Now {
            let both = land == Land::Both;
            let (b1, b2) = (if inj { s.blk.ptr } else { 0 }, if both { self.blk_at() } else { 0 });
            go!(self.c, self.q.grms_late, ((n * d.hc) as u32, 1), t4;
                hyper, hc.norm.ptr, nh, d.h as i32, d.hc as i32, d.eps, b1, s.iw.ptr, b2, self.iw_at(n), both as i32);
            self.aside.store(!both, Ordering::Relaxed);
        } else if d.h.is_multiple_of(4) && t4 <= 1024 && grms4() {
            let blk = if inj { s.blk.ptr } else { 0u64 };
            go!(self.c, self.q.grms_inj4, ((n * d.hc) as u32, 1), t4;
                hyper, hc.norm.ptr, if self.up_folds(hc, n) { 0u64 } else { s.normed.ptr }, nh, d.h as i32, d.hc as i32, d.eps, self.hi, blk, s.iw.ptr);
        } else if inj {
            go!(self.c, self.q.grms_inj, ((n * d.hc) as u32, 1), 256;
                hyper, hc.norm.ptr, s.normed.ptr, nh, d.h as i32, d.hc as i32, d.eps, self.hi, s.blk.ptr, s.iw.ptr);
        } else {
            go!(self.c, self.q.grms, ((n * d.hc) as u32, 1), 256;
                hyper, hc.norm.ptr, s.normed.ptr, nh, d.h as i32, d.hc as i32, d.eps, self.hi);
        }
        let (di, up) = match &hc.w {
            HcW::Plane { di, up } => (di, up),
            HcW::Q8 { down, up, inj } => return self.hc_mix_q8(hc, down, up, inj.as_ref(), n),
        };
        if self.small(n) {
            // two launches, the low-rank values kept in f32: the down rows by
            // column chunks, then their sums and the fold
            let (sm, t) = (&self.q.sm, &self.tune);
            let per = if self.hi != 0 { 8 } else { 4 };
            let cw = t.cw.min(d.w);
            let nch = d.w.div_ceil(cw);
            let (dsh, ush) = (n * per * ((cw / per) | 1) * 4, n * per * ((hc.lr / per) | 1) * 4);
            let fits = d.w.is_multiple_of(per)
                && cw.is_multiple_of(per)
                && hc.lr.is_multiple_of(per)
                && hc.r == hc.lr + d.hc
                && dsh.max(ush) <= sm.hc_max
                && nch <= 32
                && n * hc.r <= s.low.bytes / 4
                && nch * n * hc.r * 4 <= s.hcp.bytes;
            if fits {
                // the down rows on a grid of one wave (`hc_wave`), or a warp a row
                let need = hc.r.div_ceil(t.di_t / 32);
                let (fd, gd) = if hc_wave() {
                    (sm.hc_dw[n - 1], self.wave_groups(sm.hc_dw[n - 1], t.di_t, dsh, need, nch))
                } else {
                    (sm.hc_di[n - 1], need)
                };
                unsafe {
                    self.c.launch(
                        fd,
                        (gd as u32, nch as u32),
                        t.di_t as u32,
                        dsh,
                        kargs!(di.ptr, s.normed.ptr, s.hcp.ptr, hc.r as i32, d.w as i32, cw as i32, self.hi, s.low.ptr, s.iw.ptr, s.tick.ptr, hc.lr as i32, d.hc as i32),
                    )
                }?;
                let nl = hc.lr / per;
                if d.hc == 4 && nl <= 48 && !std::env::var("CMF_QWEN_HC_UP4").is_ok_and(|v| v.trim() == "0") {
                    let need = d.h.div_ceil(t.up_t / 32);
                    let (fu, gu) = if hc_wave() {
                        (sm.hc_uw4[n - 1], self.wave_blocks(sm.hc_uw4[n - 1], t.up_t, ush, need))
                    } else {
                        (sm.hc_up4[n - 1], need)
                    };
                    unsafe {
                        self.c.launch(
                            fu,
                            (gu as u32, 1),
                            t.up_t as u32,
                            ush,
                            kargs!(
                                up.ptr,
                                s.low.ptr,
                                s.normed.ptr,
                                s.folded.ptr,
                                self.small_folded_h_ptr(n),
                                d.h as i32,
                                hc.lr as i32,
                                hc.r as i32,
                                self.hi
                            ),
                        )
                    }?;
                    return Ok(());
                }
                unsafe {
                    self.c.launch(
                        sm.hc_up[n - 1],
                        (d.h.div_ceil(t.up_t / 32) as u32, 1),
                        t.up_t as u32,
                        ush,
                        kargs!(
                            up.ptr,
                            s.low.ptr,
                            s.iw.ptr,
                            s.normed.ptr,
                            s.folded.ptr,
                            self.small_folded_h_ptr(n),
                            d.h as i32,
                            d.hc as i32,
                            hc.lr as i32,
                            hc.r as i32,
                            nch as i32,
                            self.hi
                        ),
                    )
                }?;
                return Ok(());
            }
        }
        self.gemm_w(di.ptr, hc.r, d.w, s.normed_h.ptr, n, s.low.ptr, self.gw)?;
        go!(self.c, self.q.hc_low, (blocks(n * hc.r), 1), 256;
            s.low.ptr, s.lowh.ptr, self.iw_at(n), n as i32, hc.r as i32, hc.lr as i32, d.hc as f32, self.hi);
        if self.up_folds(hc, n) {
            return self.hc_up_fold(up.ptr, hc, n);
        }
        self.gemm_w(up.ptr, d.w, hc.lr, s.lowh.ptr, n, s.mix.ptr, self.gw)?;
        go!(self.c, self.q.hc_fold, (blocks(n * d.h), 1), 256;
            s.mix.ptr, s.normed.ptr, s.folded.ptr, s.folded_h.ptr, n as i32, d.h as i32, d.hc as i32, self.hi);
        Ok(())
    }

    /// Whether the mix of `n` rows ends in `q4_hc_uf`: a prompt chunk in the fast precision on compute capability 8.0
    /// and later (`CMF_QWEN_HC_UF=0`: the up GEMM and `q4_hc_fold`). It reads the normed rows in f16 alone.
    fn up_folds(&self, hc: &Hc, n: usize) -> bool {
        static V: OnceLock<bool> = OnceLock::new();
        let d = &self.d;
        *V.get_or_init(|| !std::env::var("CMF_QWEN_HC_UF").is_ok_and(|v| v.trim() == "0"))
            && n > SMALL_ROWS
            && self.hi != 0
            && arch_num(self.c) >= 80
            && d.hc == 4
            && d.h.is_multiple_of(64)
            && hc.lr.is_multiple_of(64)
            && hc.lr > 0
            && d.h.is_multiple_of(4)
            && d.h <= 4096
            && grms4()
    }

    /// The up product of `hc`'s plane `up` and the fold of `n` rows in one launch (`up_folds`).
    fn hc_up_fold(&self, up: u64, hc: &Hc, n: usize) -> Res<()> {
        let (d, s) = (&self.d, &self.s);
        unsafe {
            self.c.launch(
                self.q.hc_uf,
                (n.div_ceil(128) as u32, (d.h / 64) as u32),
                512,
                2 * (128 + 256) * 64 * 2,
                kargs!(s.lowh.ptr, up, s.normed_h.ptr, s.folded.ptr, s.folded_h.ptr, n as i32, d.h as i32, hc.lr as i32),
            )
        }
    }

    /// The row groups of a wave launch of a down kernel (`hc_wave`): as many as make `nch` column chunks of blocks of
    /// `f` (`threads` each, `smem` bytes of shared memory) the card holds at once, at most `need` (a warp a row: more
    /// would leave warps idle) and the words of the tick buffer; `need` when the driver cannot say.
    fn wave_groups(&self, f: cs::CUfunction, threads: usize, smem: usize, need: usize, nch: usize) -> usize {
        let held = blocks_per_sm(f, threads, smem) * self.q.sm.sms;
        let g = if held == 0 { need } else { (held / nch).min(need) };
        g.min(self.s.tick.bytes / 4).max(1)
    }

    /// The blocks of a wave launch of an up kernel (`hc_wave`): `need` (a warp a d) when the card holds them all at
    /// once, else as many as it holds, each taking an even share of the d.
    fn wave_blocks(&self, f: cs::CUfunction, threads: usize, smem: usize, need: usize) -> usize {
        let held = blocks_per_sm(f, threads, smem) * self.q.sm.sms;
        if held == 0 { need } else { need.min(held).max(1) }
    }

    /// The shape of the q8 mix's two small launches for `n` rows of `hc` (`inj`: it holds inject rows): the column
    /// chunk, the number of chunks, the shared bytes of the down and of the fold launch. None where `hc_mix_q8`
    /// expands the rows for GEMMs of `n` rows instead: the small path off or more than `SMALL_ROWS` rows, a module
    /// without the q8 kernels, a shape they refuse, or shared memory or scratch short of `n` rows.
    fn hcq_small(&self, hc: &Hc, inj: bool, n: usize) -> Option<(usize, usize, usize, usize)> {
        let (d, s, sm, t) = (&self.d, &self.s, &self.q.sm, &self.tune);
        if !self.small(n) || sm.hc_dq.is_none() || sm.hc_uq4.is_none() {
            return None;
        }
        let cw = hcq_cw(t).min(d.w);
        let nch = d.w.div_ceil(cw);
        let nl = hc.lr / 16;
        let (dsh, ush) = if self.c.is_volta() && prec().0 == Gemm::Half && hc_wave() {
            (n * (cw / 16) * 20, n * nl * 20)
        } else {
            (n * 16 * ((cw / 16) | 1) * 4, n * 16 * (nl | 1) * 4)
        };
        let fits = d.w.is_multiple_of(16)
            && cw.is_multiple_of(16)
            && hc.lr.is_multiple_of(16)
            && (hc.r == hc.lr + d.hc || hc.r == hc.lr)
            && inj == (hc.r > hc.lr)
            && d.hc == 4
            && nl <= 48
            && dsh.max(ush) <= sm.hcq_max
            && nch <= 32
            && hc.r.div_ceil(t.di_t / 32) <= s.tick.bytes / 4
            && n * hc.r <= s.low.bytes / 4
            && nch * n * hc.r * 4 <= s.hcp.bytes;
        fits.then_some((cw, nch, dsh, ush))
    }

    /// Whether a row of the head's mix of `n` rows (`hc_mix(head, .., n)`) is, to the bit, the mix of that row
    /// alone, which is what `head` runs. It is where both launches are the q8 small kernels': each token row has
    /// its own accumulators there, and the same lane takes the same words in the same order whatever the rows of
    /// the launch and its grid. Nowhere else: the plane small kernels fold the inject rows, which the head's mix
    /// does not have, so a plane-held head mixes by cuBLAS GEMMs of `n` rows, as does a q8 one those kernels do
    /// not take (`hcq_small`), and a GEMM's arithmetic may follow its shape.
    fn head_mix_apart(&self, head: &Hc, n: usize) -> bool {
        match &head.w {
            HcW::Q8 { inj, .. } => [n, 1].iter().all(|&k| self.hcq_small(head, inj.is_some(), k).is_some()),
            HcW::Plane { .. } => false,
        }
    }

    /// The mix of a window with its norm and the inject before it in two launches (`q4_hc_nd*`, `q4_hc_uf*`, and from
    /// `HC2_HALVES` rows on `q4_hc_ndh*`, `q4_hc_ufh*`), the streams updated by the second; false where the shapes are not those kernels'.
    fn hc_mix_two(&self, hc: &Hc, hyper: u64, n: usize, inj: bool) -> Res<bool> {
        let (d, s) = (&self.d, &self.s);
        let sm = &self.q.sm;
        let (Some(nd), Some(uf)) = (&sm.hc_nd, &sm.hc_uf) else { return Ok(false) };
        let HcW::Q8 { down, up, inj: rows } = &hc.w else { return Ok(false) };
        let half = if (HC2_HALVES..=SMALL_ROWS).contains(&n) && hc.lr == 256 && (2 * d.hc * n * hc.r + 3 * d.hc * n) * 4 <= s.hcp.bytes {
            sm.hc_ndh.as_ref().zip(sm.hc_ufh.as_ref())
        } else {
            None
        };
        let fits = (n <= HC2_ROWS || half.is_some())
            && self.small(n)
            && self.hi != 0
            && early_too(self.c, "CMF_QWEN_HC2")
            && (d.hc, d.h, d.w) == (4, 2048, 8192)
            && hc.lr.is_multiple_of(64)
            && (64..=320).contains(&hc.lr)
            && (hc.r == hc.lr || hc.r == hc.lr + d.hc)
            && rows.is_some() == (hc.r > hc.lr)
            && (d.hc * n * hc.r + 2 * d.hc * n) * 4 <= s.hcp.bytes;
        if !fits {
            return Ok(false);
        }
        let blk = if inj { s.blk.ptr } else { 0u64 };
        let tiles = hc.lr / 16 + usize::from(hc.r > hc.lr);
        if let Some((nd, uf)) = half {
            go!(self.c, nd[n - 1], (tiles as u32, 2 * d.hc as u32), 256;
                down.w.ptr, down.aux0(), down.aux1(), rows.as_ref().map_or(0u64, |b| b.ptr), hyper, blk, s.iw.ptr, hc.norm.ptr,
                s.hcp.ptr, hc.r as i32, hc.lr as i32, d.w as i32, d.h as i32, d.eps as f32);
            go!(self.c, uf[n - 1], ((d.h / 16) as u32, 1), 256;
                up.w.ptr, up.aux0(), up.aux1(), s.hcp.ptr, hyper, blk, hc.norm.ptr, s.iw.ptr, s.folded.ptr,
                self.small_folded_h_ptr(n), d.h as i32, hc.lr as i32, hc.r as i32, self.hi, d.eps as f32);
            return Ok(true);
        }
        go!(self.c, nd[n - 1], (tiles as u32, d.hc as u32), 256;
            down.w.ptr, down.aux0(), down.aux1(), rows.as_ref().map_or(0u64, |b| b.ptr), hyper, blk, s.iw.ptr, hc.norm.ptr,
            s.hcp.ptr, hc.r as i32, hc.lr as i32, d.w as i32, d.h as i32, d.eps as f32);
        go!(self.c, uf[n - 1], ((d.h / 16) as u32, 1), 256;
            up.w.ptr, up.aux0(), up.aux1(), s.hcp.ptr, hyper, blk, hc.norm.ptr, s.iw.ptr, s.folded.ptr,
            self.small_folded_h_ptr(n), d.h as i32, hc.lr as i32, hc.r as i32, self.hi);
        Ok(true)
    }

    /// The mix on q8 rows (`CMF_QWEN_HC_Q8=1`), after the norm: up to `SMALL_ROWS` rows in two launches
    /// (`q4_hc_dq*`, then the four-stream fold `q4_hc_uq4_*`; the head's mix, which has no inject rows, too). A
    /// prompt chunk, or a shape those kernels refuse, expands the rows into the scratch plane (the inject rows
    /// copied after the down rows) for the GEMMs.
    fn hc_mix_q8(&self, hc: &Hc, down: &DevMat, up: &DevMat, inj: Option<&Buf>, n: usize) -> Res<()> {
        let (d, s) = (&self.d, &self.s);
        if let (Some(dh), Some(uh)) = (&self.q.sm.hc_dqh, &self.q.sm.hc_uqh4)
            && self.small(n)
            && !self.c.is_volta()
        {
            let cw = HC_TC_CW.min(d.w);
            let nch = d.w.div_ceil(cw);
            let tiles = hc.lr / 16 + usize::from(hc.r > hc.lr);
            let fits = d.hc == 4
                && hc.lr.is_multiple_of(64)
                && d.w.is_multiple_of(64)
                && d.h.is_multiple_of(16)
                && (hc.r == hc.lr || hc.r == hc.lr + d.hc)
                && inj.is_some() == (hc.r > hc.lr)
                && hc.r.is_multiple_of(4)
                && nch <= 32
                && tiles <= s.tick.bytes / 4
                && n * hc.r <= s.low.bytes / 4
                && nch * n * hc.r * 4 <= s.hcp.bytes;
            if fits {
                let ip = inj.map_or(0u64, |b| b.ptr);
                unsafe {
                    self.c.launch(
                        dh[n - 1],
                        (tiles as u32, nch as u32),
                        256,
                        0,
                        kargs!(
                            down.w.ptr,
                            down.aux0(),
                            down.aux1(),
                            ip,
                            s.normed.ptr,
                            s.hcp.ptr,
                            hc.r as i32,
                            hc.lr as i32,
                            d.w as i32,
                            cw as i32,
                            self.hi,
                            s.low.ptr,
                            s.iw.ptr,
                            s.tick.ptr,
                            d.hc as i32
                        ),
                    )
                }?;
                unsafe {
                    self.c.launch(
                        uh[n - 1],
                        ((d.h / 16) as u32, 1),
                        256,
                        0,
                        kargs!(
                            up.w.ptr,
                            up.aux0(),
                            up.aux1(),
                            s.low.ptr,
                            s.normed.ptr,
                            s.folded.ptr,
                            self.small_folded_h_ptr(n),
                            d.h as i32,
                            hc.lr as i32,
                            hc.r as i32,
                            self.hi
                        ),
                    )
                }?;
                return Ok(());
            }
        }
        if let Some((cw, nch, dsh, ush)) = self.hcq_small(hc, inj.is_some(), n)
            && let (Some(dq), Some(uq4)) = (&self.q.sm.hc_dq, &self.q.sm.hc_uq4)
        {
            let (sm, t) = (&self.q.sm, &self.tune);
            let ip = inj.map_or(0u64, |b| b.ptr);
            // the down rows and the fold on grids of one wave (`hc_wave`), or a warp a row (a d)
            let (need_d, need_u) = (hc.r.div_ceil(t.di_t / 32), d.h.div_ceil(t.up_t / 32));
            let ((fd, gd), (fu, gu)) = match (&sm.hc_dqw, &sm.hc_uqw4) {
                (Some(dw), Some(uw)) if hc_wave() => (
                    (dw[n - 1], self.wave_groups(dw[n - 1], t.di_t, dsh, need_d, nch)),
                    (uw[n - 1], self.wave_blocks(uw[n - 1], t.up_t, ush, need_u)),
                ),
                _ => ((dq[n - 1], need_d), (uq4[n - 1], need_u)),
            };
            unsafe {
                self.c.launch(
                    fd,
                    (gd as u32, nch as u32),
                    t.di_t as u32,
                    dsh,
                    kargs!(
                        down.w.ptr,
                        down.aux0(),
                        down.aux1(),
                        ip,
                        s.normed.ptr,
                        s.hcp.ptr,
                        hc.r as i32,
                        hc.lr as i32,
                        d.w as i32,
                        cw as i32,
                        self.hi,
                        s.low.ptr,
                        s.iw.ptr,
                        s.tick.ptr,
                        d.hc as i32
                    ),
                )
            }?;
            unsafe {
                self.c.launch(
                    fu,
                    (gu as u32, 1),
                    t.up_t as u32,
                    ush,
                    kargs!(
                        up.w.ptr,
                        up.aux0(),
                        up.aux1(),
                        s.low.ptr,
                        s.normed.ptr,
                        s.folded.ptr,
                        self.small_folded_h_ptr(n),
                        d.h as i32,
                        hc.lr as i32,
                        hc.r as i32,
                        self.hi
                    ),
                )
            }?;
            return Ok(());
        }
        let wd = self.plane_q8(down)?;
        if let Some(b) = inj {
            let es = self.es;
            unsafe { cu::memcpy_dtod_async(wd + (hc.lr * d.w * es) as u64, b.ptr, (hc.r - hc.lr) * d.w * es, self.c.stream) }
                .map_err(derr)?;
        }
        self.gemm_w(wd, hc.r, d.w, s.normed_h.ptr, n, s.low.ptr, self.gw)?;
        go!(self.c, self.q.hc_low, (blocks(n * hc.r), 1), 256;
            s.low.ptr, s.lowh.ptr, self.iw_at(n), n as i32, hc.r as i32, hc.lr as i32, d.hc as f32, self.hi);
        // the up rows overwrite the plane only after the down GEMM read it (one stream)
        let wu = self.plane_q8(up)?;
        if self.up_folds(hc, n) {
            return self.hc_up_fold(wu, hc, n);
        }
        self.gemm_w(wu, d.w, hc.lr, s.lowh.ptr, n, s.mix.ptr, self.gw)?;
        go!(self.c, self.q.hc_fold, (blocks(n * d.h), 1), 256;
            s.mix.ptr, s.normed.ptr, s.folded.ptr, s.folded_h.ptr, n as i32, d.h as i32, d.hc as i32, self.hi);
        Ok(())
    }

    /// The down projections of `nu` units (`s.g` -> `s.d`): in the fast precision the int8 kernel with four lanes
    /// a row (`q4_exp_d4`, rows of up to 32 groups; `CMF_QWEN_EXP_D4=0` keeps `q4_exp_d`).
    /// The unit kernel of the experts' gate and up by their codec.
    fn exp_gu(&self) -> cs::CUfunction {
        let sm = &self.q.sm;
        match self.d.gbits {
            2 => sm.exp_gu2,
            GB_NV => sm.exp_gu5,
            _ => sm.exp_gu,
        }
    }

    /// Whether this file's NVFP4 experts run on the tensor-core unit kernels (`exp_tc`): their warps split a
    /// row's groups 4 / 2 ways in steps of 4, so the groups must divide by 16 and 8.
    fn exp_tc_on(&self) -> bool {
        let d = &self.d;
        d.gbits == GB_NV
            && exp_tc()
            && !self.c.is_volta()
            // a warp's share of a row's groups of 32 is whole steps of 4 groups: 8 / tiles warps share a row
            && d.h.is_multiple_of(32 * 4 * (8 / exp_tc_tiles().0))
            && d.inter.is_multiple_of(32 * 4 * (8 / exp_tc_tiles().1))
            && d.inter.is_multiple_of(exp_tc_grows())
            && d.h.is_multiple_of(exp_tc_drows())
            // the unit's inputs staged as BF16 within the default 48 KB of shared memory
            && (!nv_tc_xs() || unit_rows() * d.h.max(d.inter) * 2 <= (48 << 10))
    }

    /// Whether the experts have the shape of `exp_all`'s kernels.
    fn exp_all_fits(&self) -> bool {
        exp_all() && early_too(self.c, "CMF_QWEN_EXP_ALL") && self.hi != 0 && (self.d.h, self.d.inter) == (2048, 512)
    }

    /// The shared memory a block of the gate and up takes for units of up to `rows` rows: the staged inputs and the ladders
    /// of its rows. The int8 groups of the fast precision (`stage_q8`) are a third of the f32 ones, and with them three
    /// blocks of 512 threads fit a multiprocessor where two did.
    fn gate_sh(&self, rows: usize) -> usize {
        let (gg, lad) = (self.d.h >> 5, 2 * self.tune.g_rb * 32);
        let int8 = prec().0 == Gemm::Half && !matches!(self.d.gbits, 2 | GB_NV | GB_Q8);
        (rows * if int8 { gg * 12 } else { 32 * (gg | 1) + gg } + lad) * 4
    }

    /// Gate and up of `nu` units (`s.folded` -> `s.g`).
    fn exp_gate_up(&self, nu: usize, gsh: usize, meta: u64) -> Res<()> {
        self.exp_gate_up_at(0, nu, gsh, meta)
    }

    fn exp_gate_up_at(&self, base_u: usize, nu: usize, gsh: usize, _meta: u64) -> Res<()> {
        let (d, s, c, t) = (&self.d, &self.s, self.c, &self.tune);
        let slots_p = s.slots.ptr + (base_u * unit_words() * 4) as u64;
        let g_p = s.g.ptr + (base_u * unit_rows() * d.inter * 4) as u64;
        if self.exp_tc_on() {
            let x_p = if nv_tc_f16() && exp_x16_on() && self.hi != 0 { s.folded_h.ptr } else { s.folded.ptr };
            // (a unit list has room for every pick of the window: its length tells the rows)
            let all = self.exp_all_fits() && nu > (EXP_ALL_ROWS - 1) * 8 + 1;
            return unsafe {
                c.launch(
                    if all { self.q.sm.exp_gu7 } else { self.q.sm.exp_gu6 },
                    ((d.inter / exp_tc_grows()) as u32, nu as u32),
                    256,
                    if nv_tc_xs() { unit_rows() * d.h * 2 } else { 0 },
                    kargs!(slots_p, x_p, g_p, d.inter as i32, d.h as i32, 0i32),
                )
            };
        }
        if d.gbits == GB_Q8 {
            let rb = if c.is_volta() && d.inter.is_multiple_of(64) { 64usize } else { 16usize };
            let sh_q8 = 2 * unit_rows() * (d.h / 16) * 20;
            return unsafe {
                c.launch(
                    self.q.sm.exp_gu8,
                    (d.inter.div_ceil(rb) as u32, nu as u32),
                    256,
                    sh_q8,
                    kargs!(slots_p, s.folded.ptr, g_p, d.inter as i32, d.h as i32, rb as i32, d.sgu as u64),
                )
            };
        }
        unsafe {
            c.launch(
                self.exp_gu(),
                (d.inter.div_ceil(t.g_rb) as u32, nu as u32),
                t.g_t as u32,
                gsh,
                kargs!(slots_p, s.folded.ptr, g_p, d.inter as i32, d.h as i32, t.g_rb as i32),
            )
        }
    }

    fn exp_down(&self, nu: usize, dsh: usize, meta: u64) -> Res<()> {
        self.exp_down_at(0, nu, dsh, meta)
    }

    fn exp_down_at(&self, base_u: usize, nu: usize, dsh: usize, _meta: u64) -> Res<()> {
        let (d, s, c, sm, t) = (&self.d, &self.s, self.c, &self.q.sm, &self.tune);
        let gd = d.inter / 32;
        let slots_p = s.slots.ptr + (base_u * unit_words() * 4) as u64;
        let g_p = s.g.ptr + (base_u * unit_rows() * d.inter * 4) as u64;
        let d_p = s.d.ptr + (base_u * unit_rows() * d.h * 4) as u64;
        if self.exp_tc_on() {
            return unsafe {
                c.launch(
                    if self.exp_all_fits() { sm.exp_d7 } else { sm.exp_d6 },
                    ((d.h / exp_tc_drows()) as u32, nu as u32),
                    256,
                    if nv_tc_xs() { unit_rows() * d.inter * 2 } else { 0 },
                    kargs!(slots_p, g_p, d_p, d.inter as i32, d.h as i32, 0i32, d.sgu as u64),
                )
            };
        }
        if d.gbits == GB_Q8 && ask() && d.inter == 512 && d.h.is_multiple_of(64) && unit_rows() == 4 {
            go!(c, sm.exp_d9_8, ((d.h / 64) as u32, nu as u32), 256; slots_p, g_p, d_p, d.h as i32, d.sgu as u64);
            return Ok(());
        }
        if d.gbits == GB_Q8 {
            let rb = if c.is_volta() && nu >= 16 && d.h.is_multiple_of(64) {
                64usize
            } else if c.is_volta() && d.h.is_multiple_of(128) {
                128usize
            } else if d.h.is_multiple_of(32) {
                32usize
            } else {
                16usize
            };
            let sh_q8 = unit_rows() * (d.inter / 16) * 20;
            return unsafe {
                c.launch(
                    sm.exp_d8,
                    (d.h.div_ceil(rb) as u32, nu as u32),
                    256,
                    sh_q8,
                    kargs!(slots_p, g_p, d_p, d.inter as i32, d.h as i32, rb as i32, d.sgu as u64),
                )
            };
        }
        if d.gbits == GB_NV {
            // the rows staged as int8 groups of twelve words, or as floats in the exact precisions
            let (rb, sh) = (64usize, unit_rows() * d.inter * 4);
            if gd.div_ceil(4) > 8 || sh > sm.ex_max {
                return Err(format!("qwen4 cuda: NVFP4 experts {} wide", d.inter));
            }
            return unsafe {
                c.launch(
                    sm.exp_d5,
                    (d.h.div_ceil(rb) as u32, nu as u32),
                    256,
                    sh,
                    kargs!(slots_p, g_p, d_p, d.inter as i32, d.h as i32, rb as i32, d.sgu as u64),
                )
            };
        }
        if exp_d4_on() && d.inter.is_multiple_of(32) && gd.div_ceil(4) <= 8 {
            let rb = 64usize;
            let sh4 = (unit_rows() * gd * 12 + rb * 32) * 4;
            if sh4 <= sm.ex_max {
                return unsafe {
                    c.launch(
                        sm.exp_d4,
                        (d.h.div_ceil(rb) as u32, nu as u32),
                        256,
                        sh4,
                        kargs!(slots_p, g_p, d_p, d.inter as i32, d.h as i32, rb as i32, d.sgu as u64),
                    )
                };
            }
        }
        unsafe {
            c.launch(
                sm.exp_d,
                (d.h.div_ceil(t.d_rb) as u32, nu as u32),
                t.d_t as u32,
                dsh,
                kargs!(slots_p, g_p, d_p, d.inter as i32, d.h as i32, t.d_rb as i32, d.sgu as u64),
            )
        }
    }

    fn inject(&self, n: usize) -> Res<()> {
        self.inject_at(self.s.hyper.ptr, self.s.iw.ptr, n)
    }

    fn inject_at(&self, hyper: u64, iw: u64, n: usize) -> Res<()> {
        self.inject_from(hyper, self.s.blk.ptr, iw, n)
    }

    fn inject_from(&self, hyper: u64, blk: u64, iw: u64, n: usize) -> Res<()> {
        let d = &self.d;
        go!(self.c, self.q.inject, (blocks(n * d.w), 1), 256;
            hyper, blk, iw, n as i32, d.h as i32, d.hc as i32);
        Ok(())
    }

    /// One of a looped stack's acts between two layers, over `n` token rows (`Visit`): the function of
    /// `qwen4_loop::entry` and `qwen4_loop::mix` on the adapter's own planes and gates, row by row and stream by
    /// stream. The hyper state is whole when it runs (`Seg::run` lands a deferred inject first), and the scratch it
    /// writes (`normed`, `mix`) is dead between two layers: the next layer's norm launch rewrites the first, its
    /// mixer the second.
    ///
    /// ```text
    /// anchor:      anchor = hyper;  za = entry_a[:, w..] norm(anchor; norm_a)      (if some pass's entry is live)
    /// exit p:      sprev = hyper                                                  (if pass p + 1 follows)
    /// entry p:     ns = norm(sprev; norm_s);  z = entry_a[:, ..w] ns + za;  d = entry_b z
    ///              hyper = anchor + gs (ns rms(anchor) / rms(ns) - anchor) + gm d rms(anchor) / rms(d)
    /// mix p, m:    u = norm(sprev; norm_m);  d = mix_b (mix_a u)
    ///              hyper = hyper + dk hyper + g d rms(hyper) / rms(d)
    /// ```
    ///
    /// A module whose two gates are exactly zero launches no arithmetic: the entry copies the anchor (the host
    /// returns it bit for bit), the mixer is not called at all (`LoopW::launches`).
    fn loop_act(&self, l: &LoopW, act: Visit, n: usize) -> Res<()> {
        let (d, s, c, q) = (&self.d, &self.s, self.c, self.q);
        let eps = crate::qwen4_loop::EPS;
        // `n` rows `[w]` from one buffer to another: the tile kernel over one stream as wide as the state
        let copy = |from: u64, to: u64| -> Res<()> {
            go!(c, q.tile, (blocks(n * d.w), 1), 256; from, to, n as i32, d.w as i32, 1i32);
            Ok(())
        };
        // the modules' norm, a block per (row, stream): `to` = `from * rsqrt(mean(from^2) + eps) * (1 + w)`, f32 only
        let norm = |from: u64, w: &Buf, to: u64| -> Res<()> {
            go!(c, q.grms, ((n * d.hc) as u32, 1), 256; from, w.ptr, to, 0u64, d.h as i32, d.hc as i32, eps, 0i32);
            Ok(())
        };
        // `y [n][p.rows]` = the rows of `x [n][p.cols]` times the plane's transpose: the small path's f32 dot for a
        // few rows (never its int8 one; its blocks stage an input row in whole 16-column words, which sizes their
        // shared memory), cuBLAS in f32 for a chunk
        let times = |p: &SmallPlane, x: u64, y: u64| -> Res<()> {
            if self.small(n) && p.cols.is_multiple_of(16) {
                self.mvb_x(&[SOp::small(p, y)], x, p.cols, p.cols, n, true)
            } else {
                self.gemm_small(p, x, n, y)
            }
        };
        match act {
            Visit::Layer { .. } => Ok(()),
            Visit::Anchor => {
                copy(s.hyper.ptr, l.anchor.ptr)?;
                if l.entry_live {
                    // the anchor's half of the entry's low-rank row: the same for every pass of the step
                    norm(l.anchor.ptr, &l.norm_a, s.normed.ptr)?;
                    times(&l.ea_a, s.normed.ptr, l.za.ptr)?;
                }
                Ok(())
            }
            Visit::Exit { .. } => copy(s.hyper.ptr, l.sprev.ptr),
            Visit::Entry { pass } => {
                let g = &l.gates[pass - 1];
                if g.entry_idle {
                    return copy(l.anchor.ptr, s.hyper.ptr);
                }
                let rank = l.eb.cols;
                norm(l.sprev.ptr, &l.norm_s, s.normed.ptr)?;
                times(&l.ea_s, s.normed.ptr, l.zs.ptr)?;
                // z = zs + za, element by element (the fuse kernel over one stream of `rank` values)
                go!(c, q.mtp_fuse, (blocks(n * rank), 1), 256; l.zs.ptr, l.za.ptr, l.z.ptr, rank as i32, 1i32, n as i32);
                times(&l.eb, l.z.ptr, s.mix.ptr)?;
                go!(c, q.loop_entry, ((n * d.hc) as u32, 1), 256;
                    l.anchor.ptr, s.normed.ptr, s.mix.ptr, g.gs.ptr, g.gm.ptr, s.hyper.ptr, d.h as i32, d.hc as i32, eps);
                Ok(())
            }
            Visit::Mix { pass, mixer, .. } => {
                let (g, m) = (&l.gates[pass - 1], &l.mixers[mixer]);
                if g.mix_idle[mixer] {
                    return Ok(());
                }
                norm(l.sprev.ptr, &m.norm, s.normed.ptr)?;
                times(&m.a, s.normed.ptr, l.z.ptr)?;
                times(&m.b, l.z.ptr, s.mix.ptr)?;
                go!(c, q.loop_mix, ((n * d.hc) as u32, 1), 256;
                    s.hyper.ptr, s.mix.ptr, g.dk[mixer].ptr, g.g[mixer].ptr, d.h as i32, d.hc as i32, eps);
                Ok(())
            }
        }
    }

    /// The gated delta rule over `n` tokens: `blk` = the mixer's output.
    /// With `hold` (a window of at most `tape` rows) the pass keeps its inputs
    /// on the tape and leaves the new state aside: `Dev::settle` makes it (or a
    /// shorter prefix of it) current.
    fn gdn(&self, g: &mut GdnW, n: usize, hold: bool) -> Res<()> {
        self.gdn_with_planes(g, n, hold, None)
    }

    /// Across the chunks of a layer-major read, the experts' expansion planes are idle until
    /// all the mixer GEMMs have run on this stream. Keep wq free for HC, PLE and the router.
    fn gdn_read_planes(&self, g: &GdnW) -> Res<Option<[u64; 3]>> {
        let (d, s) = (&self.d, &self.s);
        let vd = d.nv * d.dv;
        let per = d.h * self.es;
        if d.c_dim > s.wg.bytes / per || vd > s.wu.bytes / per || vd > s.wd.bytes / per {
            return Ok(None);
        }
        Ok(Some([
            self.plane_into(&g.qkv, d.c_dim, d.h, s.wg.ptr)?,
            self.plane_into(&g.z, vd, d.h, s.wu.ptr)?,
            self.plane_into(&g.out, d.h, vd, s.wd.ptr)?,
        ]))
    }

    fn gdn_with_planes(&self, g: &mut GdnW, n: usize, hold: bool, planes: Option<[u64; 3]>) -> Res<()> {
        let own = GdnAt { row0: 0, n, ring: g.ring.ptr, s: g.s.ptr, ring2: g.ring2.ptr, s2: g.s2.ptr };
        self.gdn_parts_with_planes(g, n, hold, &[own], planes)?;
        gdn_moved(g, &self.d, hold);
        Ok(())
    }

    /// The rows `p` of a pass through the state they meet: the short convolution, the gates and the scan. `(s1, mix, gb)`:
    /// the pass's raw qkv rows, where their conv outputs and the gates go.
    fn gdn_state(&self, g: &GdnW, p: &GdnAt, (s1, mix, gb): (u64, u64, u64), on: cs::CUstream) -> Res<()> {
        let (d, s, c, q) = (&self.d, &self.s, self.c, self.q);
        let (n, row) = (p.n, |width: usize| (p.row0 * width * 4) as u64);
        let (s1, mix) = (s1 + row(d.c_dim), mix + row(d.c_dim));
        let (ab, gb) = (s.ab.ptr + row(2 * d.nv), gb + row(2 * d.nv));
        if prec().0 == Gemm::Half && def_value("F64OPS") != Some(1) && n <= 8 && d.kk > 1 && d.c_dim.is_multiple_of(128) && d.dk == 128 && d.nv <= 128 {
            go_on!(c, on, q.gdn_pre, ((n * (d.c_dim / 128)) as u32, 1), 128;
                s1, p.ring, g.conv.ptr, mix, p.ring2, ab, g.a_log.ptr, g.dt_bias.ptr, gb,
                n as i32, d.c_dim as i32, d.kk as i32, d.nk as i32, d.dk as i32, d.nv as i32);
        } else {
            if prec().0 == Gemm::Half && def_value("F64OPS") != Some(1) && d.kk == 4 && d.dk == 128 && d.c_dim.is_multiple_of(128) {
                go_on!(c, on, q.gdn_conv_prep4, ((n * (d.c_dim / 128)).div_ceil(4) as u32, 1), 128;
                    s1, p.ring, g.conv.ptr, mix, n as i32, d.c_dim as i32, d.nk as i32);
                let cap = d.kk - 1;
                go_on!(c, on, q.hist, (blocks(cap * d.c_dim), 1), 256;
                    p.ring, s1, p.ring2, cap as i32, d.c_dim as i32, n as i32);
            } else {
                go_on!(c, on, q.gdn_conv, (blocks(n * d.c_dim), 1), 256;
                    s1, p.ring, g.conv.ptr, mix, n as i32, d.c_dim as i32, d.kk as i32);
                if d.kk > 1 {
                    let cap = d.kk - 1;
                    go_on!(c, on, q.hist, (blocks(cap * d.c_dim), 1), 256;
                        p.ring, s1, p.ring2, cap as i32, d.c_dim as i32, n as i32);
                }
                go_on!(c, on, q.gdn_prep, ((n * 2 * d.nk) as u32, 1), 128; mix, d.c_dim as i32, d.nk as i32, d.dk as i32);
            }
            go_on!(c, on, q.gdn_gb, (blocks(n * d.nv), 1), 256;
                ab, g.a_log.ptr, g.dt_bias.ptr, gb, n as i32, d.nv as i32);
        }
        // the attention's query scratch is dead in a GDN layer
        scan(c, on, q, d, mix, gb, p.s, p.s2, s.qo.ptr + row(d.nv * d.dv), n, (s.qq.ptr, s.qq.bytes))
    }

    /// `f` for each of `n` parts that share nothing: side by side in a window that is being recorded (`may`), one after another
    /// otherwise.
    fn apart(&self, n: usize, may: bool, f: &dyn Fn(usize, cs::CUstream) -> Res<()>) -> Res<()> {
        let main = self.c.stream;
        let forks = self.forks.as_ref().filter(|k| may && n > 1 && n <= k.ev.len() && self.forking.load(Ordering::Relaxed));
        let Some(k) = forks else {
            return (0..n).try_for_each(|i| f(i, main));
        };
        unsafe { cu::event::record(k.ev[0], main) }.map_err(derr)?;
        for i in 1..n {
            unsafe { cs::cuStreamWaitEvent(k.st[i - 1], k.ev[0], 0) }.result().map_err(derr)?;
            f(i, k.st[i - 1])?;
            unsafe { cu::event::record(k.ev[i], k.st[i - 1]) }.map_err(derr)?;
        }
        f(0, main)?;
        for i in 1..n {
            unsafe { cs::cuStreamWaitEvent(main, k.ev[i], 0) }.result().map_err(derr)?;
        }
        Ok(())
    }

    /// `gdn` of rows that meet states of their own: `parts` cover the `n` rows in order.
    fn gdn_parts(&self, g: &GdnW, n: usize, hold: bool, parts: &[GdnAt]) -> Res<()> {
        self.gdn_parts_with_planes(g, n, hold, parts, None)
    }

    fn gdn_parts_with_planes(&self, g: &GdnW, n: usize, hold: bool, parts: &[GdnAt], planes: Option<[u64; 3]>) -> Res<()> {
        let (d, s, c, q) = (&self.d, &self.s, self.c, self.q);
        let vd = d.nv * d.dv;
        let small = self.small(n);
        let tape = hold && n <= self.tape;
        let (s1, mix, gb) = if tape { (g.t_s1.ptr, g.t_mix.ptr, g.t_gb.ptr) } else { (s.s1.ptr, s.mix.ptr, s.gb.ptr) };
        if small && let (Some(mq), Some(mz)) = (g.qkv.mv(), g.z.mv()) {
            let ops = [SOp::mat(mq, s1), SOp::mat(mz, s.z.ptr), SOp::small(&g.ab, s.ab.ptr)];
            self.mvb(&ops, s.folded.ptr, d.h, d.h, n)?;
        } else {
            let w = if let Some(p) = planes { p[0] } else { self.plane(&g.qkv, d.c_dim, d.h)? };
            self.gemm_w(w, d.c_dim, d.h, s.folded_h.ptr, n, s1, self.gw)?;
            let w = if let Some(p) = planes { p[1] } else { self.plane(&g.z, vd, d.h)? };
            self.gemm_w(w, vd, d.h, s.folded_h.ptr, n, s.z.ptr, self.gw)?;
            self.gemm_small_folded(&g.ab, n, s.ab.ptr)?;
        }
        // (a long part's control matrices take the one scratch)
        self.apart(parts.len(), parts.iter().all(|p| p.n <= SCAN_B_MIN), &|i, on| self.gdn_state(g, &parts[i], (s1, mix, gb), on))?;
        // the small path keeps the gated output in f32
        let direct = if small { g.out.mv() } else { None };
        let oh = if direct.is_some() { 0i32 } else { self.hi };
        if !small && prec().0 == Gemm::Half && def_value("F64OPS") != Some(1) && d.dv == 128 {
            go!(c, q.gdn_out4, ((n * d.nv).div_ceil(4) as u32, 1), 128;
                s.qo.ptr, s.z.ptr, g.norm.ptr, s.ofh.ptr, (n * d.nv) as i32, d.gdn_eps, oh);
        } else {
            go!(c, q.gdn_out, ((n * d.nv) as u32, 1), 128;
                s.qo.ptr, s.z.ptr, g.norm.ptr, s.ofh.ptr, d.dv as i32, d.gdn_eps, oh);
        }
        if let Some(m) = direct {
            return self.mvb(&[SOp::mat(m, s.blk.ptr)], s.ofh.ptr, vd, vd, n);
        }
        let w = if let Some(p) = planes { p[2] } else { self.plane(&g.out, d.h, vd)? };
        self.gemm_w(w, d.h, vd, s.ofh.ptr, n, self.blk_at(), self.gw)
    }

    /// Room in the attention state of `a` for the positions below `pos0 + n`: the buffers grow (by half at
    /// least, to whole blocks) and keep the cells before `pos0`. Returns the bytes they grew by.
    fn qsa_room(&self, a: &mut QsaW, pos0: usize, n: usize) -> Res<u64> {
        let (d, c, q) = (&self.d, self.c, self.q);
        let kv = d.kvh * d.hd;
        let mut grown = 0u64;
        if pos0 + n > a.cap {
            // by half, but not past the context window the arena left room for
            let cap = (pos0 + n).max((a.cap + a.cap / 2).min(ctx_cap())).max(self.room.load(Ordering::Relaxed)).next_multiple_of(d.cr);
            let mut regrow = |old: &mut Buf, bytes: usize, keep: usize| -> Res<()> {
                let nb = Buf::new(bytes)?;
                go!(c, q.zero, (blocks(bytes / 4), 1), 256; nb.ptr, (bytes / 4) as u64);
                if keep > 0 {
                    unsafe { cu::memcpy_dtod_async(nb.ptr, old.ptr, keep, c.stream) }.map_err(derr)?;
                }
                c.sync()?;
                grown += nb.bytes.saturating_sub(old.bytes) as u64;
                *old = nb;
                Ok(())
            };
            // the cells before `pos0` that the old buffers hold: the MTP head keeps a few cells and is asked
            // for a position far past them after a long prompt, where a copy of `pos0` cells read past the old
            // buffers' end and the head was lost for the session
            let kept = pos0.min(a.cap);
            regrow(&mut a.keys, cap * kv * 4, kept * kv * 4)?;
            regrow(&mut a.vals, cap * kv * 4, kept * kv * 4)?;
            regrow(&mut a.ikraw, cap * d.idim * 4, kept * d.idim * 4)?;
            regrow(&mut a.bkey, ix_blocks(cap, d.cr) * d.idim * 4, (kept / d.cr) * d.idim * 4)?;
            a.cap = cap;
        }
        Ok(grown)
    }

    /// The attention state of `a` back to a chunk's cells, empty (a sequence that starts again at position 0).
    /// Returns the bytes given back.
    fn qsa_shrink(&self, a: &mut QsaW) -> Res<u64> {
        let cap = qsa_init_cap();
        if a.cap <= cap {
            return Ok(0);
        }
        let (d, c, q) = (&self.d, self.c, self.q);
        let kv = d.kvh * d.hd;
        c.sync()?;
        let old = (a.keys.bytes + a.vals.bytes + a.ikraw.bytes + a.bkey.bytes) as u64;
        let fresh = |bytes: usize| -> Res<Buf> {
            let nb = Buf::direct(bytes)?;
            go!(c, q.zero, (blocks(bytes / 4), 1), 256; nb.ptr, (bytes / 4) as u64);
            Ok(nb)
        };
        // the old buffers go first: the card may have no room for both
        for b in [&mut a.keys, &mut a.vals, &mut a.ikraw, &mut a.bkey] {
            *b = Buf { ptr: 0, bytes: 0, owned: false, slab: None };
        }
        a.keys = fresh(cap * kv * 4)?;
        a.vals = fresh(cap * kv * 4)?;
        a.ikraw = fresh(cap * d.idim * 4)?;
        a.bkey = fresh(ix_blocks(cap, d.cr) * d.idim * 4)?;
        a.cap = cap;
        let new = (a.keys.bytes + a.vals.bytes + a.ikraw.bytes + a.bkey.bytes) as u64;
        Ok(old.saturating_sub(new))
    }

    /// The key rows of `n` tokens at `pos0..` (normed and rotated) from their raw projections in `kraw`.
    fn qsa_key_rows(&self, a: &QsaW, pos0: usize, n: usize) -> Res<()> {
        let (d, s, c, q) = (&self.d, &self.s, self.c, self.q);
        let kv = d.kvh * d.hd;
        go!(c, q.norm_rope, ((n * d.kvh) as u32, 1), d.hd.next_power_of_two() as u32;
            s.kraw.ptr, a.keys.ptr + (pos0 * kv * 4) as u64, a.k_norm.ptr, self.invf.ptr, d.kvh as i32, d.hd as i32,
            kv as u64, d.hd as u64, kv as u64, d.hd as u64, d.kvh as i32, 0u64,
            d.rot as i32, d.nfreq as i32, pos0 as i32, 1i32, 1i32, d.eps, self.mpos.ptr, self.msec);
        Ok(())
    }

    /// The indexer's keys of the blocks the positions `pos0..pos0 + n` complete: the mean of a block's raw keys.
    fn qsa_block_keys(&self, a: &QsaW, pos0: usize, n: usize) -> Res<()> {
        let (d, c, q) = (&self.d, self.c, self.q);
        let (b0, b1) = (pos0 / d.cr, (pos0 + n) / d.cr);
        if b1 > b0 {
            go!(c, q.norm_rope, ((b1 - b0) as u32, 1), d.idim.next_power_of_two() as u32;
                a.ikraw.ptr + (b0 * d.cr * d.idim * 4) as u64, a.bkey.ptr + (b0 * d.idim * 4) as u64, a.ik_norm.ptr,
                self.invf.ptr, 1i32, d.idim as i32, d.idim as u64, 0u64, d.idim as u64, d.idim as u64, 1i32, 0u64,
                d.rot as i32, d.nfreq as i32, (b0 * d.cr) as i32, d.cr as i32, d.cr as i32, d.eps, self.mpos.ptr, self.msec);
        }
        Ok(())
    }

    /// The attention state's rows alone of `n` tokens at `pos0..`, from `folded` (and `folded_h`): the keys, the
    /// values, the raw index keys and the keys of the blocks they complete. What `qsa` leaves for the queries after
    /// it, without the pass's own queries, indexer, scores or output: the MTP head's fill (`Core::mtp_keep`) writes
    /// its cache with it. Returns the bytes the state grew by.
    fn qsa_kv(&self, a: &mut QsaW, pos0: usize, n: usize) -> Res<u64> {
        let (d, s) = (&self.d, &self.s);
        let (kv, qi, es) = (d.kvh * d.hd, d.ih * d.idim, self.es);
        let grown = self.qsa_room(a, pos0, n)?;
        let (vals, ikraw) = (a.vals.ptr + (pos0 * kv * 4) as u64, a.ikraw.ptr + (pos0 * d.idim * 4) as u64);
        if self.small(n)
            && let (Some(mk), Some(mv), Some(mi)) = (a.k.mv(), a.v.mv(), a.iqk.mv())
        {
            // the three in one launch; of the indexer's matrix its key rows alone
            let ops = [SOp::mat(mk, s.kraw.ptr), SOp::mat(mv, vals), SOp::rows_of(mi, qi, d.idim, ikraw)];
            self.mvb(&ops, s.folded.ptr, d.h, d.h, n)?;
        } else {
            let w = self.plane(&a.k, kv, d.h)?;
            self.gemm_w(w, kv, d.h, s.folded_h.ptr, n, s.kraw.ptr, self.gw)?;
            let w = self.plane(&a.v, kv, d.h)?;
            self.gemm_w(w, kv, d.h, s.folded_h.ptr, n, vals, self.gw)?;
            let w = self.plane(&a.iqk, qi + d.idim, d.h)?;
            self.gemm_w(w + (qi * d.h * es) as u64, d.idim, d.h, s.folded_h.ptr, n, ikraw, self.gw)?;
        }
        self.qsa_key_rows(a, pos0, n)?;
        self.qsa_block_keys(a, pos0, n)?;
        Ok(grown)
    }

    /// Sparse attention over `n` tokens at `pos0..`: `blk` = the mixer's
    /// output. Returns the bytes its state grew by.
    fn qsa(&self, a: &mut QsaW, maskb: &mut Buf, pos0: usize, n: usize) -> Res<u64> {
        let (d, s, c, q) = (&self.d, &self.s, self.c, self.q);
        let (kv, qi, es) = (d.kvh * d.hd, d.ih * d.idim, self.es);
        let mut grown = self.qsa_room(a, pos0, n)?;
        // projections: s1 = [q | gate] per head (kept until the merge)
        let small = self.small(n);
        if small && let (Some(mq), Some(mk), Some(mv), Some(mi)) = (a.q.mv(), a.k.mv(), a.v.mv(), a.iqk.mv()) {
            // all five in one launch; the indexer's matrix is two jobs: its
            // query rows, then its key rows
            let iq = SOp::rows_of(mi, 0, qi, s.mix.ptr);
            let ik = SOp::rows_of(mi, qi, d.idim, a.ikraw.ptr + (pos0 * d.idim * 4) as u64);
            let ops = [SOp::mat(mq, s.s1.ptr), SOp::mat(mk, s.kraw.ptr), SOp::mat(mv, a.vals.ptr + (pos0 * kv * 4) as u64), iq, ik];
            self.mvb(&ops, s.folded.ptr, d.h, d.h, n)?;
        } else {
            let w = self.plane(&a.q, d.nh * 2 * d.hd, d.h)?;
            self.gemm_w(w, d.nh * 2 * d.hd, d.h, s.folded_h.ptr, n, s.s1.ptr, self.gw)?;
            let w = self.plane(&a.k, kv, d.h)?;
            self.gemm_w(w, kv, d.h, s.folded_h.ptr, n, s.kraw.ptr, self.gw)?;
            let w = self.plane(&a.v, kv, d.h)?;
            self.gemm_w(w, kv, d.h, s.folded_h.ptr, n, a.vals.ptr + (pos0 * kv * 4) as u64, self.gw)?;
            let w = self.plane(&a.iqk, qi + d.idim, d.h)?;
            self.gemm_w(w, qi, d.h, s.folded_h.ptr, n, s.mix.ptr, self.gw)?;
            self.gemm_w(w + (qi * d.h * es) as u64, d.idim, d.h, s.folded_h.ptr, n, a.ikraw.ptr + (pos0 * d.idim * 4) as u64, self.gw)?;
        }
        let (bq, bi) = (d.hd.next_power_of_two() as u32, d.idim.next_power_of_two() as u32);
        // query heads -> qq[((kvh n + t) groups + g) hd + d]
        go!(c, q.norm_rope, ((n * d.nh) as u32, 1), bq;
            s.s1.ptr, s.qq.ptr, a.q_norm.ptr, self.invf.ptr, d.nh as i32, d.hd as i32,
            (d.nh * 2 * d.hd) as u64, (2 * d.hd) as u64, (d.groups * d.hd) as u64, d.hd as u64, d.groups as i32,
            (n * d.groups * d.hd) as u64, d.rot as i32, d.nfreq as i32, pos0 as i32, 1i32, 1i32, d.eps, self.mpos.ptr, self.msec);
        // key heads -> the key rows of these positions
        self.qsa_key_rows(a, pos0, n)?;
        // indexer queries
        go!(c, q.norm_rope, ((n * d.ih) as u32, 1), bi;
            s.mix.ptr, s.iq.ptr, a.iq_norm.ptr, self.invf.ptr, d.ih as i32, d.idim as i32,
            qi as u64, d.idim as u64, qi as u64, d.idim as u64, d.ih as i32, 0u64,
            d.rot as i32, d.nfreq as i32, pos0 as i32, 1i32, 1i32, d.eps, self.mpos.ptr, self.msec);
        // keys of the blocks this chunk completes
        self.qsa_block_keys(a, pos0, n)?;
        // the indexer, for the tokens that see more complete blocks than the
        // budget keeps (every pass before the score passes: both use `sbuf`)
        let t_act0 = ((d.keep + 1) * d.cr - 1).saturating_sub(pos0);
        let (mut mask_p0, mut mwords) = (0usize, 0usize);
        // the sparse pass (`q4_qsa_sp_*`): a query's visible keys, at most `lmax`, instead of every key
        let sp_from = qsa_sparse_from();
        let lmax = d.keep * d.cr + d.cr;
        let sparse = sp_from > 0 && d.groups <= 32 && d.hd <= 256 && self.sbuf >= 4 * d.groups * lmax;
        let (mut sp_rows, mut sp_off) = (0usize, 0usize);
        if t_act0 < n {
            let nb = (pos0 + n) / d.cr;
            // the choice through a histogram (`idx2_on`) takes blocks of 512 scores
            let cap = nb.next_multiple_of(512);
            let by_hist = idx2_on() && n > SMALL_ROWS && (d.ih, d.idim) == (4, 128) && cap <= QSA_BLOCKS && 8 * cap * 4 <= s.sc.bytes;
            mwords = if by_hist { cap / 32 } else { nb.div_ceil(32) };
            mask_p0 = pos0 + t_act0;
            let per = nb.div_ceil(256).next_multiple_of(32);
            let nact = n - t_act0;
            // past `qsa_sparse_from()` tokens of context the visible keys' lists follow the mask rows
            sp_rows = if sparse && pos0 + n > sp_from { nact } else { 0 };
            sp_off = (nact * mwords * 4).next_multiple_of(64);
            let need = if sp_rows > 0 { sp_off + sp_rows * (lmax + 1) * 4 } else { nact * mwords * 4 };
            if need > maskb.bytes {
                c.sync()?;
                // the masks of the last chunk of this call, when more are to come
                let last = n * (self.room.load(Ordering::Relaxed) / d.cr).next_multiple_of(512) / 8;
                let nbuf = Buf::new((need * 3 / 2).max(last))?;
                grown += nbuf.bytes.saturating_sub(maskb.bytes) as u64;
                *maskb = nbuf;
            }
            let rmax = (self.ds / (d.ih * nb * 4)).max(1);
            let inv = 1.0 / (d.idim as f32).sqrt();
            let mut row = 0usize;
            while by_hist && row < nact {
                let r = IX_ROWS.min(s.sc.bytes / (cap * 4) / 8 * 8).min(nact - row);
                let at = (pos0 + t_act0 + row) as i32;
                go!(c, q.idx_score2_c, ((cap / 128) as u32, r.div_ceil(8) as u32), 128;
                    s.iq.ptr + ((t_act0 + row) * qi * 4) as u64, a.bkey.ptr, s.sc.ptr, s.qsa_hist.ptr, at, r as i32, d.cr as i32, cap as i32, inv);
                go!(c, q.idx_sel_c, (r as u32, 1), 512;
                    s.sc.ptr, s.qsa_hist.ptr, maskb.ptr + (row * mwords * 4) as u64, at, d.cr as i32, d.keep as i32, cap as i32);
                row += r;
            }
            while row < nact {
                let r = rmax.min(nact - row);
                let t = t_act0 + row;
                unsafe {
                    c.gemm(true, false, nb, r * d.ih, d.idim, 1.0, a.bkey.ptr, d.idim, s.iq.ptr + (t * qi * 4) as u64, d.idim, 0.0, s.sbuf.ptr, nb, Gemm::F32)
                }?;
                go!(c, q.idx_reduce, (blocks(r * nb), 1), 256; s.sbuf.ptr, s.sc.ptr, nb as i32, d.ih as i32, r as i32, inv);
                go!(c, q.idx_topk, (r as u32, 1), 256;
                    s.sc.ptr, maskb.ptr + (row * mwords * 4) as u64, nb as i32, mwords as i32, d.keep as i32,
                    (pos0 + t) as i32, d.cr as i32, per as i32);
                row += r;
            }
        }
        let (sp_list, sp_cnt) = (maskb.ptr + sp_off as u64, maskb.ptr + (sp_off + sp_rows * lmax * 4) as u64);
        if sp_rows > 0 {
            go!(c, q.qsa_vis, (sp_rows as u32, 1), 256;
                maskb.ptr, sp_list, sp_cnt, sp_rows as i32, mask_p0 as i32, mwords as i32, d.cr as i32, lmax as i32);
        }
        // a prompt chunk's queries past the budget: the blocks eight of them keep together (`q4_qsa_uatt`), after the
        // dense pass of those before. `sbuf` holds the context's keys and values in f16, then the tiles' lists
        let n_un = n - t_act0.min(n);
        let cells = (pos0 + n).next_multiple_of(4);
        let half = cells * kv * 2;
        let (tiles, tcap) = (n_un.div_ceil(8), (8 * (d.keep + 1)).min(cells / 4));
        let union = qsa_union()
            && sp_rows == 0
            && n_un >= 64
            && arch_num(c) >= 80
            && (d.cr, d.groups, d.hd) == (4, 8, 256)
            && cells <= a.cap
            && 2 * half + tiles * (2 * tcap + 2) * 4 <= self.sbuf;
        let ab_rows = union && qsa_ab();
        let n_dense = if union && !ab_rows { t_act0 } else { n };
        // scores, softmax and values per key head and run of tokens
        let budget = self.sbuf / (4 * d.groups);
        let scale = 1.0 / (d.hd as f32).sqrt();
        for kh in 0..d.kvh {
            let mut t0 = 0usize;
            while t0 < n_dense {
                let p = pos0 + t0;
                if sp_rows > 0 && p >= mask_p0 && p >= sp_from {
                    // every query of the run looks through the indexer: its visible keys alone
                    let r = (n - t0).min(self.sbuf / (4 * d.groups * lmax)).max(1);
                    let row0 = (p - mask_p0) as u64;
                    let (lst, cn) = (sp_list + row0 * (lmax * 4) as u64, sp_cnt + row0 * 4);
                    let qoff = ((kh * n + t0) * d.groups * d.hd * 4) as u64;
                    let koff = (kh * d.hd) as i32;
                    // few queries (a decode window): slices of 256 keys and of four heads, so the card has blocks
                    // to run side by side; a prompt chunk: a block a query
                    let (kper, gper) = if r <= 16 { (256usize, 4usize) } else { (lmax, d.groups) };
                    // `CMF_QWEN_QSA_AB=1`: the dense pass over the same rows first, and how far the two are apart
                    let ab = r <= 8 && qsa_ab();
                    let dense = if ab {
                        let l = p + r;
                        unsafe {
                            c.gemm(true, false, l, r * d.groups, d.hd, scale, a.keys.ptr + (kh * d.hd * 4) as u64, kv, s.qq.ptr + qoff, d.hd, 0.0, s.sbuf.ptr, l, self.ga)
                        }?;
                        go!(c, q.qsa_softmax, ((r * d.groups) as u32, 1), 256;
                            s.sbuf.ptr, maskb.ptr, l as i32, d.groups as i32, p as i32, mask_p0 as i32, mwords as i32,
                            d.keep as i32, d.cr as i32);
                        unsafe {
                            c.gemm(false, false, d.hd, r * d.groups, l, 1.0, a.vals.ptr + (kh * d.hd * 4) as u64, kv, s.sbuf.ptr, l, 0.0, s.qo.ptr + qoff, d.hd, self.ga)
                        }?;
                        Some(self.grab(s.qo.ptr + qoff, r * d.groups * d.hd)?)
                    } else {
                        None
                    };
                    unsafe {
                        c.launch(q.qsa_sp_score, (r as u32, lmax.div_ceil(kper) as u32), 256, d.groups * d.hd * 4,
                            kargs!(s.qq.ptr + qoff, a.keys.ptr, lst, cn, s.sbuf.ptr, d.groups as i32, d.hd as i32, kv as i32, koff, lmax as i32, scale, kper as i32))
                    }?;
                    go!(c, q.qsa_sp_soft, ((r * d.groups) as u32, 1), 256; s.sbuf.ptr, cn, d.groups as i32, lmax as i32);
                    // the slices' partial sums of a decode window lie in `sbuf` past the scores
                    let (gs, ks) = (d.groups.div_ceil(gper), lmax.div_ceil(kper));
                    let p_off = (r * d.groups * lmax * 4).next_multiple_of(64);
                    if r <= 16 && gper <= 8 && p_off + r * ks * d.groups * d.hd * 4 <= self.sbuf {
                        let part = s.sbuf.ptr + p_off as u64;
                        unsafe {
                            c.launch(q.qsa_sp_valp, (r as u32, (gs * ks) as u32), 256, gper * kper * 4,
                                kargs!(s.sbuf.ptr, a.vals.ptr, lst, cn, part, d.groups as i32, d.hd as i32, kv as i32, koff, lmax as i32,
                                       gper as i32, kper as i32, gs as i32, ks as i32))
                        }?;
                        go!(c, q.qsa_sp_vsum, (blocks(r * d.groups * d.hd), 1), 256;
                            part, s.qo.ptr + qoff, r as i32, d.groups as i32, d.hd as i32, ks as i32);
                    } else {
                        unsafe {
                            c.launch(q.qsa_sp_vals, (r as u32, gs as u32), 256, gper * 64 * 4,
                                kargs!(s.sbuf.ptr, a.vals.ptr, lst, cn, s.qo.ptr + qoff, d.groups as i32, d.hd as i32, kv as i32, koff, lmax as i32, gper as i32))
                        }?;
                    }
                    if let Some(dn) = dense {
                        let sp = self.grab(s.qo.ptr + qoff, r * d.groups * d.hd)?;
                        let (mut num, mut den, mut worst) = (0f64, 0f64, 0f32);
                        for (x, y) in sp.iter().zip(&dn) {
                            num += ((x - y) as f64).powi(2);
                            den += (*y as f64).powi(2);
                            worst = worst.max((x - y).abs());
                        }
                        eprintln!(
                            "qwen4 cuda: attention at {p} (+{r} rows, key head {kh}): the visible keys against every key, rel {:.2e}, largest difference {worst:.2e}",
                            (num / den.max(1e-30)).sqrt()
                        );
                    }
                    t0 += r;
                    continue;
                }
                let mut r = if self.ampere_prompt() { dense_tile(pos0, n_dense, n_dense - t0) } else { (n_dense - t0).min(2048) };
                while r > 1 && r * (p + r) > budget {
                    r -= r.div_ceil(8);
                }
                if r * (p + r) > budget {
                    return Err("qwen4 cuda: the prompt is longer than the attention scratch".into());
                }
                let l = p + r;
                let qoff = ((kh * n + t0) * d.groups * d.hd * 4) as u64;
                unsafe {
                    c.gemm(true, false, l, r * d.groups, d.hd, scale, a.keys.ptr + (kh * d.hd * 4) as u64, kv, s.qq.ptr + qoff, d.hd, 0.0, s.sbuf.ptr, l, self.ga)
                }?;
                go!(c, q.qsa_softmax, ((r * d.groups) as u32, 1), 256;
                    s.sbuf.ptr, maskb.ptr, l as i32, d.groups as i32, p as i32, mask_p0 as i32, mwords as i32,
                    d.keep as i32, d.cr as i32);
                unsafe {
                    c.gemm(false, false, d.hd, r * d.groups, l, 1.0, a.vals.ptr + (kh * d.hd * 4) as u64, kv, s.sbuf.ptr, l, 0.0, s.qo.ptr + qoff, d.hd, self.ga)
                }?;
                t0 += r;
            }
        }
        if union {
            let dense = if ab_rows { Some(self.grab(s.qo.ptr, d.kvh * n * d.groups * d.hd)?) } else { None };
            let (k16, v16) = (s.sbuf.ptr, s.sbuf.ptr + half as u64);
            let lists = v16 + half as u64;
            go!(c, q.qsa_half, (blocks(cells * kv / 4), 2), 256; a.keys.ptr, a.vals.ptr, k16, v16, (cells * kv / 4) as u64);
            go!(c, q.qsa_uni, (tiles as u32, 1), 256; maskb.ptr, lists, n_un as i32, mask_p0 as i32, mwords as i32, tcap as i32);
            unsafe {
                c.launch(q.qsa_uatt, (tiles as u32, d.kvh as u32), 256, QSA_UATT_SMEM,
                    kargs!(s.qq.ptr, k16, v16, lists, s.qo.ptr, n_un as i32, n as i32, t_act0 as i32, tcap as i32, d.kvh as i32))
            }?;
            if let Some(dn) = dense {
                let un = self.grab(s.qo.ptr, d.kvh * n * d.groups * d.hd)?;
                let words: Vec<f32> = self.grab(lists, tiles * (2 * tcap + 2))?;
                let kept: Vec<u32> = (0..tiles).map(|t| words[t * (2 * tcap + 2)].to_bits()).collect();
                let (mut num, mut den) = (0f64, 0f64);
                for (x, y) in un.iter().zip(&dn) {
                    num += ((x - y) as f64).powi(2);
                    den += (*y as f64).powi(2);
                }
                eprintln!(
                    "qwen4 cuda: attention at {pos0} (+{n} rows, {n_un} in tiles): the kept blocks against every key, rel {:.2e}; blocks a tile {} on average, {} at most",
                    (num / den.max(1e-30)).sqrt(),
                    kept.iter().map(|&k| k as usize).sum::<usize>() / tiles,
                    kept.iter().max().unwrap_or(&0)
                );
            }
        }
        let direct = if small { a.o.mv() } else { None };
        let oh = if direct.is_some() { 0i32 } else { self.hi };
        go!(c, q.qsa_merge, (blocks(n * d.nh * d.hd), 1), 256;
            s.qo.ptr, s.s1.ptr, s.ofh.ptr, n as i32, d.nh as i32, d.groups as i32, d.hd as i32, oh);
        if let Some(m) = direct {
            self.mvb(&[SOp::mat(m, s.blk.ptr)], s.ofh.ptr, d.nh * d.hd, d.nh * d.hd, n)?;
            return Ok(grown);
        }
        let w = self.plane(&a.o, d.h, d.nh * d.hd)?;
        self.gemm_w(w, d.h, d.nh * d.hd, s.ofh.ptr, n, self.blk_at(), self.gw)?;
        Ok(grown)
    }

    /// The slices of a window of `n` rows in `q4_qsa_win*`: eight index blocks each and one for its unfinished end, for every
    /// block the rows can keep out of `cap`. None where the shapes are not those kernels' or the slices have no room.
    fn qsa_slices(&self, n: usize, cap: Option<usize>) -> Option<usize> {
        let d = &self.d;
        let ks = cap.map_or(d.keep, |c| c.min(n * d.keep)).div_ceil(8) + 1;
        (self.q.sm.qsa_win.is_some()
            && (d.kvh, d.groups, d.hd, d.cr) == (2, 8, 256, 4)
            && ks <= 1024
            && n * d.nh * ks * (2 + d.hd) * 4 <= self.sbuf)
            .then_some(ks)
    }

    /// The bucket of index blocks a captured window that ends at `end` is made for, when its attention can look
    /// through the indexer inside the graph (`q4_idx_score_g`, `q4_idx_bits*`, `q4_idx_union_g`, `q4_qsa_win*`).
    fn qsa_long(&self, end: usize, n: usize) -> Option<usize> {
        let (d, s) = (&self.d, &self.s);
        let cap = (end / d.cr + 1).next_power_of_two().max(1024);
        (qsa_long_on()
            && (d.ih, d.idim) == (4, 128)
            && cap <= QSA_BLOCKS
            && n * cap * 4 <= s.sc.bytes
            && n * d.ih * d.idim * 4 <= s.mix.bytes
            && self.qsa_slices(n, Some(cap)).is_some())
        .then_some(cap)
    }

    /// `qsa` of one row at `pos0` in the launches of a window's (`qsa_graph`), where they fit: the indexer's and the
    /// attention's cost then hardly grow with the context. `at`: where the card reads `pos0`.
    fn qsa_row(&self, a: &mut QsaW, maskb: &mut Buf, pos0: usize, at: u64) -> Res<u64> {
        let (d, s) = (&self.d, &self.s);
        let dense = pos0 + 1 < (d.keep + 1) * d.cr;
        let long = if dense { None } else { self.qsa_long(pos0 + 1, 1) };
        let fits = self.small(1)
            && qsa_graph_on()
            && (dense || long.is_some())
            && self.qsa_slices(1, long).is_some()
            && d.idim * 4 <= s.qo.bytes
            && d.kvh * d.hd * 4 <= s.z.bytes
            && [&a.q, &a.k, &a.v, &a.iqk, &a.o].iter().all(|m| m.mv().is_some());
        if !fits {
            return self.qsa(a, maskb, pos0, 1);
        }
        let grown = self.qsa_room(a, pos0, 1)?;
        self.qsa_graph(a, 1, long, at)?;
        Ok(grown)
    }

    /// Graph-capturable QSA pass reading `pos0` from the card (address `at`): every position (dense causal), or with `long` the
    /// blocks the indexer keeps out of that many.
    fn qsa_graph(&self, a: &QsaW, n: usize, long: Option<usize>, at: u64) -> Res<()> {
        self.qsa_parts(a, n, &[QsaAt { row0: 0, n, at, long, keys: a.keys.ptr, vals: a.vals.ptr, ikraw: a.ikraw.ptr, bkey: a.bkey.ptr }])
    }

    /// `qsa_graph` of rows that meet caches of their own: `parts` cover the `n` rows in order, each at its own position.
    fn qsa_parts(&self, a: &QsaW, n: usize, parts: &[QsaAt]) -> Res<()> {
        let (d, s, c, q) = (&self.d, &self.s, self.c, self.q);
        let (kv, qi, qd) = (d.kvh * d.hd, d.ih * d.idim, d.nh * d.hd);
        let (Some(mq), Some(mk), Some(mv), Some(mi), Some(mo)) = (a.q.mv(), a.k.mv(), a.v.mv(), a.iqk.mv(), a.o.mv()) else {
            return Err("qwen4 cuda: qsa_graph requires small mv matrices".into());
        };
        let ik = SOp::rows_of(mi, qi, d.idim, s.qo.ptr);
        let iq = SOp::rows_of(mi, 0, qi, s.mix.ptr);
        let ops = [SOp::mat(mq, s.s1.ptr), SOp::mat(mk, s.kraw.ptr), SOp::mat(mv, s.z.ptr), ik, iq];
        self.mvb(&ops[..if parts.iter().any(|p| p.long.is_some()) { 5 } else { 4 }], s.folded.ptr, d.h, d.h, n)?;
        // a stretch of the scratch for each part: scores, their histogram, the blocks kept, the slices
        let mut at: Vec<[u64; 4]> = Vec::with_capacity(parts.len());
        let mut end = [0usize; 4];
        for p in parts {
            let cap = p.long.unwrap_or(0);
            at.push(end.map(|e| e as u64));
            end[0] += p.n * cap * 4;
            end[1] += p.n * IX_BINS * 4;
            end[2] += p.n * cap / 8 + (cap + 1) * 4;
            end[3] += self.qsa_slices(p.n, p.long).map_or(usize::MAX / 16, |ks| p.n * d.nh * ks * (2 + d.hd) * 4);
        }
        let may = end[0] <= s.sc.bytes && end[1] <= s.qsa_hist.bytes && end[2] <= s.qsa_keep.bytes && end[3] <= self.sbuf;
        if !may {
            at.fill([0; 4]);
        }
        // every part's rows into its caches first: the outputs then take the place of the raw index keys (`qo`)
        self.apart(parts.len(), may, &|i, on| {
            let p = &parts[i];
            let (n, at, row) = (p.n, p.at, |b: &Buf, width: usize| b.ptr + (p.row0 * width * 4) as u64);
            go_on!(c, on, q.qsa_scatter_g, (blocks(n * (kv + d.idim)), 1), 256;
                row(&s.z, kv), row(&s.qo, d.idim), p.vals, p.ikraw, at, n as i32, kv as i32, d.idim as i32);
            go_on!(c, on, q.norm_rope_g, ((n * d.nh) as u32, 1), d.hd.next_power_of_two() as u32;
                row(&s.s1, 2 * qd), row(&s.qq, qd), a.q_norm.ptr, self.invf.ptr, d.nh as i32, d.hd as i32,
                (d.nh * 2 * d.hd) as u64, (2 * d.hd) as u64, (d.groups * d.hd) as u64, d.hd as u64, d.groups as i32,
                (n * d.groups * d.hd) as u64, d.rot as i32, d.nfreq as i32, at, 0u64, 1i32, 1i32, d.eps, self.mpos.ptr, self.msec);
            go_on!(c, on, q.norm_rope_g, ((n * d.kvh) as u32, 1), d.hd.next_power_of_two() as u32;
                row(&s.kraw, kv), p.keys, a.k_norm.ptr, self.invf.ptr, d.kvh as i32, d.hd as i32,
                kv as u64, d.hd as u64, kv as u64, d.hd as u64, d.kvh as i32, 0u64,
                d.rot as i32, d.nfreq as i32, at, kv as u64, 1i32, 1i32, d.eps, self.mpos.ptr, self.msec);
            go_on!(c, on, q.qsa_bkey_g, ((n / d.cr + 1) as u32, 1), d.idim.next_power_of_two() as u32;
                p.ikraw, p.bkey, a.ik_norm.ptr, self.invf.ptr, d.idim as i32, d.rot as i32, d.nfreq as i32,
                at, n as i32, d.cr as i32, d.eps, self.mpos.ptr, self.msec);
            if p.long.is_some() {
                go_on!(c, on, q.norm_rope_g, ((n * d.ih) as u32, 1), d.idim.next_power_of_two() as u32;
                    row(&s.mix, qi), row(&s.iq, qi), a.iq_norm.ptr, self.invf.ptr, d.ih as i32, d.idim as i32,
                    qi as u64, d.idim as u64, qi as u64, d.idim as u64, d.ih as i32, 0u64,
                    d.rot as i32, d.nfreq as i32, at, 0u64, 1i32, 1i32, d.eps, self.mpos.ptr, self.msec);
            }
            Ok(())
        })?;
        self.apart(parts.len(), may, &|i, on| {
            let p = &parts[i];
            let [sc, hist, keep, sbuf] = at[i];
            let (sc, hist, keep, sbuf) = (s.sc.ptr + sc, s.qsa_hist.ptr + hist, s.qsa_keep.ptr + keep, s.sbuf.ptr + sbuf);
            let (n, at, row) = (p.n, p.at, |b: &Buf, width: usize| b.ptr + (p.row0 * width * 4) as u64);
            let (qq, qo) = (row(&s.qq, qd), row(&s.qo, qd));
            let kept = keep + (n * p.long.unwrap_or(0) / 8) as u64;
            if let Some(cap) = p.long {
                let (iq, inv) = (row(&s.iq, qi), 1.0 / (d.idim as f32).sqrt());
                if idx2_on() {
                    go_on!(c, on, q.idx_score2, ((cap / 128) as u32, 1), 128;
                        iq, p.bkey, sc, hist, at, n as i32, d.cr as i32, cap as i32, inv);
                    go_on!(c, on, q.idx_sel, (n as u32, 1), 512;
                        sc, hist, keep, at, d.cr as i32, d.keep as i32, cap as i32);
                } else {
                    go_on!(c, on, q.idx_score_g, ((cap / 16) as u32, 1), 64;
                        iq, p.bkey, sc, at, n as i32, d.cr as i32, cap as i32, inv);
                    let (bits, th) = if cap <= 8192 { (q.idx_bits8, 512) } else { (q.idx_bits32, 1024) };
                    go_on!(c, on, bits, (n as u32, 1), th;
                        sc, keep, at, d.cr as i32, d.keep as i32, cap as i32);
                }
                go_on!(c, on, q.idx_union_g, (1u32, 1), 256;
                    keep, kept, at, n as i32, (cap / 32) as i32);
            }
            if let (Some(win), Some(ks)) = (&self.q.sm.qsa_win, self.qsa_slices(n, p.long)) {
                // the slices' maxima and sums, then their outputs
                let (part_ml, part_o) = (sbuf, sbuf + (n * d.nh * ks * 8) as u64);
                let (ent, bits) = if p.long.is_some() { (kept, keep) } else { (0u64, 0u64) };
                unsafe {
                    c.launch_on(on, win[n.min(4) - 1], ((d.kvh * n.div_ceil(4)) as u32, ks as u32), 256, QSA_WIN_SMEM,
                        kargs!(qq, p.keys, p.vals, ent, bits, part_ml, part_o, at, n as i32,
                               (p.long.unwrap_or(0) / 32) as i32, ks as i32, 1.0 / (d.hd as f32).sqrt()))
                }?;
                go_on!(c, on, q.qsa_wsum, ((n * d.nh) as u32, 1), 256; part_ml, part_o, qo, ent, at, ks as i32);
            } else {
                self.qsa_rows(p, qq, qo)?;
            }
            go_on!(c, on, q.qsa_merge, (blocks(n * qd), 1), 256;
                qo, row(&s.s1, 2 * qd), row(&s.ofh, qd), n as i32, d.nh as i32, d.groups as i32, d.hd as i32, 0i32);
            Ok(())
        })?;
        self.mvb(&[SOp::mat(mo, s.blk.ptr)], s.ofh.ptr, qd, qd, n)
    }

    /// The same window's dense causal attention a row at a time (`q4_qsa_dec_part_g`): the queries `qq` to `qo`.
    fn qsa_rows(&self, p: &QsaAt, qq: u64, qo: u64) -> Res<()> {
        let (d, s, c, q) = (&self.d, &self.s, self.c, self.q);
        let (n, kv) = (p.n, d.kvh * d.hd);
        let mut ks = qsa_ks();
        while ks > 1 {
            let ml_b = (d.kvh * n * d.groups * ks * 8).next_multiple_of(64);
            let o_b = d.kvh * n * d.groups * ks * d.hd * 4;
            if ml_b + o_b <= self.sbuf {
                break;
            }
            ks /= 2;
        }
        let ml_bytes = if ks > 1 { (d.kvh * n * d.groups * ks * 8).next_multiple_of(64) } else { 0 };
        let (part_ml, part_o) = if ks > 1 { (s.sbuf.ptr, s.sbuf.ptr + ml_bytes as u64) } else { (0u64, 0u64) };
        let scale = 1.0 / (d.hd as f32).sqrt();
        unsafe {
            c.launch(
                q.qsa_dec_part_g,
                ((n * d.kvh) as u32, ks as u32),
                256,
                2 * 8 * d.hd * 4,
                kargs!(
                    qq,
                    p.keys,
                    p.vals,
                    qo,
                    part_ml,
                    part_o,
                    n as i32,
                    d.kvh as i32,
                    d.groups as i32,
                    d.hd as i32,
                    kv as i32,
                    p.at,
                    scale,
                    ks as i32
                ),
            )
        }?;
        if ks > 1 {
            go!(c, q.qsa_dec_sum, ((d.kvh * n * d.groups) as u32, 1), (d.hd / 4) as u32;
                part_ml, part_o, qo, n as i32, d.kvh as i32, d.groups as i32, d.hd as i32, ks as i32);
        }
        Ok(())
    }

    /// The n-gram side input of a layer, added to `hyper`; `rows[token]` are
    /// the table rows the host read.
    fn ple(&self, p: &mut PleW, rows: &[Vec<f32>], n: usize, hold: bool) -> Res<()> {
        self.ple_at(p, rows, n, hold, self.s.hyper.ptr)
    }

    fn ple_at(&self, p: &mut PleW, rows: &[Vec<f32>], n: usize, hold: bool, hyper: u64) -> Res<()> {
        if rows.len() != n || rows.iter().any(|r| r.len() != p.pin) {
            return Err("qwen4 cuda: unexpected PLE rows".into());
        }
        let mut flat = Vec::with_capacity(n * p.pin);
        for r in rows {
            flat.extend_from_slice(r);
        }
        self.put_rows(self.s.ple_in.ptr, &flat)?;
        self.ple_dev(p, self.s.ple_in.ptr, n, hold, hyper)
    }

    fn ple_dev(&self, p: &mut PleW, ple_in_ptr: u64, n: usize, hold: bool, hyper: u64) -> Res<()> {
        self.ple_parts(p, ple_in_ptr, n, hold, hyper, &[PleAt { row0: 0, n, hist: p.hist.ptr, hist2: p.hist2.ptr }])?;
        ple_moved(p, &self.d, hold);
        Ok(())
    }

    /// `ple_dev` of rows with histories of their own: `parts` cover the `n` rows in order.
    fn ple_parts(&self, p: &PleW, ple_in_ptr: u64, n: usize, hold: bool, hyper: u64, parts: &[PleAt]) -> Res<()> {
        let (d, s, c, q) = (&self.d, &self.s, self.c, self.q);
        let mvb = match (p.key.q8(), p.value.q8()) {
            (Some(mk), Some(mv))
                if self.small(n) && ple_mvb() && p.pin.is_multiple_of(16) && (mk.rows, mk.cols, mv.rows, mv.cols) == (d.w, p.pin, d.h, p.pin) =>
            {
                Some((mk, mv))
            }
            _ => None,
        };
        if let Some((mk, mv)) = mvb {
            // key and value in one small matvec, f32 from the int8 body: a decode step expanded both into a
            // plane for a one-row GEMM (`CMF_QWEN_PLE_MVB=0` keeps that way)
            self.mvb(&[SOp::q8(mk, s.mix.ptr), SOp::q8(mv, s.blk.ptr)], ple_in_ptr, p.pin, p.pin, n)?;
        } else {
            go!(c, q.to_wt, (blocks(n * p.pin), 1), 256; ple_in_ptr, s.ple_h.ptr, (n * p.pin) as u64, self.hi);
            let w = self.plane(&p.key, d.w, p.pin)?;
            self.gemm_w(w, d.w, p.pin, s.ple_h.ptr, n, s.mix.ptr, self.gw)?;
        }
        go!(c, q.grms, ((n * d.hc) as u32, 1), 256;
            s.mix.ptr, p.norm_key.ptr, s.s1.ptr, 0u64, d.h as i32, d.hc as i32, d.eps, 0i32);
        go!(c, q.grms, ((n * d.hc) as u32, 1), 256;
            hyper, p.norm_query.ptr, s.normed.ptr, 0u64, d.h as i32, d.hc as i32, d.eps, 0i32);
        if mvb.is_none() {
            let w = self.plane(&p.value, d.h, p.pin)?;
            self.gemm_w(w, d.h, p.pin, s.ple_h.ptr, n, s.blk.ptr, self.gw)?;
        }
        // mix = the gated value per stream
        go!(c, q.ple_gate, ((n * d.hc) as u32, 1), 256; s.s1.ptr, s.normed.ptr, s.blk.ptr, s.mix.ptr, d.h as i32, d.hc as i32);
        let normed = if hold && n <= self.tape { p.t_normed.ptr } else { s.normed.ptr };
        go!(c, q.grms, ((n * d.hc) as u32, 1), 256;
            s.mix.ptr, p.norm_conv.ptr, normed, 0u64, d.h as i32, d.hc as i32, d.eps, 0i32);
        let cap = (d.ple_k - 1) * d.ple_dil;
        for a in parts {
            let off = (a.row0 * d.w * 4) as u64;
            go!(c, q.ple_conv, (blocks(a.n * d.w), 1), 256;
                normed + off, a.hist, p.conv.ptr, s.mix.ptr + off, hyper + off, a.n as i32, d.w as i32, d.ple_k as i32, d.ple_dil as i32);
            if cap > 0 {
                go!(c, q.hist, (blocks(cap * d.w), 1), 256; a.hist, normed + off, a.hist2, cap as i32, d.w as i32, a.n as i32);
            }
        }
        Ok(())
    }

    /// The routed experts and the shared one over `n` tokens: `blk` = the
    /// block's output. Experts are grouped into strided batches by the number
    /// of tokens that picked them.
    fn moe(&self, lw: &MoeW, layer: &Layer, li: usize, arena: &mut Arena, n: usize, hold: bool) -> Res<()> {
        let (d, s, c, q) = (&self.d, &self.s, self.c, self.q);
        let topk = lw.topk;
        // a window of a few rows, or of a frame's many (`hold`), takes the unit kernels
        let small = self.small(n);
        if small || (hold && self.mid && n > SMALL_ROWS && n <= self.tape) {
            // an expert of the round once for all the rows that picked it,
            // straight from its raw slot: gate and up, down, the weighted sums
            let (sm, t) = (&q.sm, &self.tune);
            let kk = topk + lw.shared.is_some() as usize;
            let (gg, gd) = (d.h >> 5, d.inter >> 5);
            let room = sm.ex_max / 4;
            // rows of a unit by what a block can stage
            let ur_cap = unit_rows();
            let ur = if self.exp_tc_on() {
                if t.share { ur_cap } else { 1 }
            } else if d.gbits == GB_Q8 {
                let sh_per_row = 2 * (d.h / 16) * 20;
                if t.share { (sm.ex_max / sh_per_row.max(1)).min(ur_cap) } else { 1 }
            } else {
                [
                    if t.share { ur_cap } else { 1 },
                    room.saturating_sub(2 * t.g_rb * 32) / (32 * (gg | 1) + gg),
                    room.saturating_sub(t.d_rb * 32) / (32 * (gd | 1) + gd),
                ]
                .into_iter()
                .min()
                .unwrap_or(0)
            };
            let fits = d.h.is_multiple_of(32)
                && d.inter.is_multiple_of(32)
                && d.sgu.is_multiple_of(16)
                && arena.slot.is_multiple_of(16)
                && ur > 0
                && n * kk * (unit_words() + 1) * 4 <= s.slots.bytes
                && n * kk * unit_rows() * d.inter * 4 <= s.g.bytes
                && n * kk * unit_rows() * d.h * 4 <= s.d.bytes;
            if fits {
                let head = li >= arena.main_layers();
                // the host computes the misses: the route stays whole and the host path runs, with no table (a
                // backbone held whole has none: its route stays on the card)
                let whole = !head && whole_route() && arena.whole();
                let cpu_on = small && !whole && (cpu_experts() || arena.beside(li)) && (!head || arena.head_host) && host_kind(d.gbits) && !lw.has_tubes;
                if !cpu_on {
                    arena.land();
                }
                let use_tube_lean = lw.all_tubes && tube_lean_on() && self.tube_tbl.is_some();
                let tbl_p = if cpu_on {
                    0
                } else if use_tube_lean {
                    self.tube_tbl.as_ref().unwrap().ptr + (li * self.tube_tbl_stride * 8) as u64
                } else {
                    arena.tbl_ptr(c, li, topk, head)?
                };
                // the route is masked by the table in the backbone's layers; the head (and all-tube layers) routes over all its experts
                let mask_p = if head || use_tube_lean { 0u64 } else { tbl_p };
                let nsh = if lw.shared.is_some() { n.div_ceil(unit_rows()) } else { 0 };
                let nu = n * topk + nsh;
                let refs_at = s.slots.ptr + (nu * unit_words() * 4) as u64;
                let (tsh_gu, tsh_d) = if tube_dp4a_on() {
                    (2 * unit_rows() * (d.h / 16) * 20, unit_rows() * (d.inter / 16) * 20)
                } else {
                    (2 * unit_rows() * 16 * ((d.h / 16) | 1) * 4, unit_rows() * 16 * ((d.inter / 16) | 1) * 4)
                };
                let tbl_cap = if use_tube_lean { self.tube_tbl_stride } else { arena.tbl_stride };
                let lean_ok = small
                    && self.lean_on()
                    && (!lw.has_tubes || use_tube_lean)
                    && (!use_tube_lean || (d.inter.is_multiple_of(16) && d.h.is_multiple_of(16) && tsh_gu <= sm.ex_max && tsh_d <= sm.ex_max))
                    && tbl_p != 0
                    && ur == unit_rows()
                    && lw.ne <= tbl_cap
                    && refs_at + (n * kk * 4) as u64 <= s.slots.ptr + s.slots.bytes as u64
                    && nu * unit_rows() * d.inter * 4 <= s.g.bytes
                    && nu * unit_rows() * d.h * 4 <= s.d.bytes;
                let fused_route = lean_ok
                    && route_units_on()
                    && route_warp(c.is_volta())
                    && (1..=32).contains(&topk)
                    && topk <= lw.ne
                    && lw.ne <= 256;
                // the q4tp units that ask for their weights first, their input quantized by the launch that picks them
                let ask_exp = ask()
                    && fused_route
                    && topk == 8
                    && route2()
                    && small
                    && router_units_on()
                    && lw.router.kind == 17
                    && !use_tube_lean
                    && unit_rows() == 4
                    && (d.gbits == 4 || d.gbits == 2 && q2_dp4a() || d.gbits == GB_NV && !self.exp_tc_on())
                    && (d.h, d.inter) == (2048, 512)
                    && s.xq8.bytes >= n * (d.h / 32) * 48;
                let shared_at = if use_tube_lean && lw.shared_tube >= 0 {
                    self.tube_desc + lw.shared_tube as u64 * 72
                } else {
                    lw.shared.as_ref().map_or(0u64, |b| b.ptr)
                };
                // The host path cannot use route_units2x: there is no table of slots until
                // the host splits the misses. Its usual warp route can still pack the
                // same int8 inputs once for both waves, without touching the CPU's rows.
                let host_ask = sm.route_host_q8.filter(|_| {
                    cpu_on && mask_p == 0 && route_warp(c.is_volta())
                        && (1..=32).contains(&topk) && topk <= lw.ne && lw.ne <= 512
                        && (d.gbits, d.h, d.inter) == (4, 2048, 512) && unit_rows() == 4
                        && n <= SMALL_ROWS && s.xq8.bytes >= n * (d.h / 32) * 48
                });
                let route = || -> Res<()> {
                    if let Some(f) = host_ask {
                        go!(c, f, (1 + n as u32, 1), 256;
                            s.logits.ptr, s.picks.ptr, s.wts.ptr, lw.ne as i32, lw.r as i32, topk as i32,
                            self.tail, n as i32, s.folded.ptr, s.xq8.ptr);
                        Ok(())
                    } else {
                        self.route(s.logits.ptr, s.picks.ptr, s.wts.ptr, n, lw.ne, lw.r, topk, self.tail, mask_p)
                    }
                };
                if small && router_units_on() && lw.router.kind == 17 && d.h.is_multiple_of(8) {
                    if fused_route && topk == 8 && route2() {
                        unsafe {
                            c.launch(
                                sm.router_f16_4r[n - 1],
                                (lw.r.div_ceil(4) as u32, 1),
                                256,
                                0,
                                kargs!(lw.router.buf.ptr, s.folded.ptr, s.logits.ptr, lw.r as i32, d.h as i32),
                            )
                        }?;
                        if ask_exp {
                            go!(c, sm.route_units2x, (1 + n as u32, 1), 256;
                                s.logits.ptr, s.picks.ptr, s.wts.ptr, mask_p, tbl_p, shared_at, s.slots.ptr, refs_at,
                                n as i32, lw.ne as i32, lw.r as i32, self.tail, kk as i32, nu as i32, nsh as i32, s.units_meta.ptr,
                                s.folded.ptr, s.xq8.ptr, d.h as i32, match d.gbits { 4 => 0i32, 2 => 1, _ => 2 });
                        } else {
                            go!(c, sm.route_units2, (1u32, 1), 256;
                                s.logits.ptr, s.picks.ptr, s.wts.ptr, mask_p, tbl_p, shared_at, s.slots.ptr, refs_at,
                                n as i32, lw.ne as i32, lw.r as i32, self.tail, kk as i32, nu as i32, nsh as i32, s.units_meta.ptr);
                        }
                    } else if fused_route && s.tick.bytes >= 4 {
                        unsafe {
                            c.launch(
                                self.q.sm.router_units_f16[n - 1],
                                (lw.r.div_ceil(4) as u32, 1),
                                256,
                                0,
                                kargs!(
                                    lw.router.buf.ptr,
                                    s.folded.ptr,
                                    s.logits.ptr,
                                    lw.r as i32,
                                    d.h as i32,
                                    s.picks.ptr,
                                    s.wts.ptr,
                                    mask_p,
                                    tbl_p,
                                    shared_at,
                                    s.slots.ptr,
                                    refs_at,
                                    lw.ne as i32,
                                    topk as i32,
                                    self.tail,
                                    kk as i32,
                                    nu as i32,
                                    nsh as i32,
                                    s.units_meta.ptr,
                                    s.tick.ptr
                                ),
                            )
                        }?;
                    } else {
                        unsafe {
                            c.launch(
                                self.q.sm.router_f16_4r[n - 1],
                                (lw.r.div_ceil(4) as u32, 1),
                                256,
                                0,
                                kargs!(lw.router.buf.ptr, s.folded.ptr, s.logits.ptr, lw.r as i32, d.h as i32),
                            )
                        }?;
                        if fused_route {
                            go!(c, q.route_units, (1u32, 1), 256;
                                s.logits.ptr, s.picks.ptr, s.wts.ptr, mask_p, tbl_p, shared_at,
                                s.slots.ptr, refs_at, n as i32, lw.ne as i32, lw.r as i32, topk as i32,
                                self.tail, kk as i32, nu as i32, nsh as i32, s.units_meta.ptr);
                        } else {
                            route()?;
                        }
                    }
                } else {
                    if small {
                        if router_f16_on() && lw.router.kind == 17 && d.h.is_multiple_of(8) {
                            go!(c, q.router_f16, (lw.r as u32, 1), 128;
                                lw.router.buf.ptr, s.folded.ptr, s.logits.ptr, lw.r as i32, d.h as i32, n as i32);
                        } else {
                            self.mvb(&[SOp::small(&lw.router, s.logits.ptr)], s.folded.ptr, d.h, d.h, n)?;
                        }
                    } else {
                        self.gemm_small_folded(&lw.router, n, s.logits.ptr)?;
                    }
                    if fused_route {
                        go!(c, q.route_units, (1u32, 1), 256;
                            s.logits.ptr, s.picks.ptr, s.wts.ptr, mask_p, tbl_p, shared_at,
                            s.slots.ptr, refs_at, n as i32, lw.ne as i32, lw.r as i32, topk as i32,
                            self.tail, kk as i32, nu as i32, nsh as i32, s.units_meta.ptr);
                    } else {
                        route()?;
                    }
                }
                if !head
                    && !use_tube_lean
                    && tbl_p != 0
                    && arena.zc_full
                    && let (Some(ub), Some(mb)) = (&arena.zc_use, &arena.zc_miss)
                {
                    let row = (li * arena.tbl_stride * 4) as u64;
                    go!(c, q.zc_note, (1u32, 1), 128; s.picks.ptr, tbl_p, (n * topk) as i32, lw.ne as i32, ub.ptr + row, mb.ptr + row);
                }
                let mut lean_saved: Option<Vec<f32>> = None;
                if lean_ok {
                    // every pick is in the arena (or in the all-tube descriptor table): the units are built on the card and nothing waits for the host
                    if !fused_route {
                        go!(c, q.units, (1u32, 1), 256;
                            s.picks.ptr, tbl_p, shared_at, s.slots.ptr, refs_at, n as i32, topk as i32, kk as i32, lw.ne as i32, nu as i32, nsh as i32, s.units_meta.ptr);
                    }
                    if !head
                        && !use_tube_lean
                        && arena.zc_full
                        && nu <= 128
                        && let (Some((land, jobs)), Some(ub)) = (arena.tier_landing(), &arena.zc_use)
                    {
                        // the missed experts come up into the arena now, and the units name them there
                        go!(c, q.tier_plan, (1u32, 1), 128;
                            s.slots.ptr, s.picks.ptr, arena.tbl.ptr, ub.ptr, land, jobs, (li * arena.tbl_stride) as i32, lw.ne as i32, (n * topk) as i32, nu as i32);
                        const PIECES: usize = 16;
                        go!(c, q.tier_copy, ((n * topk * PIECES) as u32, 1), 256; jobs, arena.slot as u64, PIECES as i32);
                    }
                    if use_tube_lean {
                        let dp4a = tube_dp4a_on();
                        let rb_gu = if dp4a && c.is_volta() && d.inter.is_multiple_of(32) { 32usize } else { 16usize };
                        let rb_d = if dp4a && c.is_volta() && nu >= 16 && d.h.is_multiple_of(64) {
                            64usize
                        } else if dp4a && c.is_volta() && d.h.is_multiple_of(128) {
                            128usize
                        } else if dp4a && d.h.is_multiple_of(32) {
                            32usize
                        } else {
                            16usize
                        };
                        let (k_gu, k_d) = if dp4a { (sm.tube_gu_dp4a, sm.tube_d_dp4a) } else { (sm.tube_gu, sm.tube_d) };
                        unsafe {
                            c.launch(
                                k_gu,
                                (d.inter.div_ceil(rb_gu) as u32, nu as u32),
                                256,
                                tsh_gu,
                                kargs!(s.slots.ptr, s.folded.ptr, s.g.ptr, d.inter as i32, d.h as i32, rb_gu as i32, 0i32),
                            )
                        }?;
                        unsafe {
                            c.launch(
                                k_d,
                                (d.h.div_ceil(rb_d) as u32, nu as u32),
                                256,
                                tsh_d,
                                kargs!(s.slots.ptr, s.g.ptr, s.d.ptr, d.inter as i32, d.h as i32, rb_d as i32, 0i32),
                            )
                        }?;
                    } else if ask_exp {
                        let (gu, dn) = match d.gbits {
                            4 => (sm.exp_gu9, sm.exp_d9),
                            2 => (sm.exp_gu9_2, sm.exp_d9),
                            _ => (sm.exp_gu9_5, sm.exp_d9_5),
                        };
                        go!(c, gu, ((d.inter / 8) as u32, nu as u32), 256; s.slots.ptr, s.xq8.ptr, s.g.ptr, d.inter as i32);
                        go!(c, dn, ((d.h / 64) as u32, nu as u32), 256; s.slots.ptr, s.g.ptr, s.d.ptr, d.h as i32, d.sgu as u64);
                    } else {
                        let gsh = self.gate_sh(unit_rows());
                        let dsh = (unit_rows() * (32 * (gd | 1) + gd) + t.d_rb * 32) * 4;
                        self.exp_gate_up(nu, gsh, s.units_meta.ptr)?;
                        self.exp_down(nu, dsh, s.units_meta.ptr)?;
                    }
                    if exp_sum4_on() && d.h.is_multiple_of(4) {
                        go!(c, sm.exp_sum4, (blocks(n * (d.h / 4)), 1), 256;
                            refs_at, s.d.ptr, s.wts.ptr, s.logits.ptr, s.blk.ptr,
                            n as i32, kk as i32, topk as i32, d.h as i32, lw.r as i32, lw.gcol);
                    } else {
                        go!(c, sm.exp_sum, (blocks(n * d.h), 1), 256;
                            refs_at, s.d.ptr, s.wts.ptr, s.logits.ptr, s.blk.ptr,
                            n as i32, kk as i32, topk as i32, d.h as i32, lw.r as i32, lw.gcol);
                    }
                    if std::env::var_os("CMF_QWEN_LEAN_CHECK").is_none() {
                        self.lean_hits.fetch_add(1, Ordering::Relaxed);
                        return self.lap(7);
                    }
                    // check mode: keep the lean result, the host path runs too and the two are compared
                    c.sync()?;
                    lean_saved = Some(self.grab(s.blk.ptr, n * d.h)?);
                }
                let mut picks_own: Vec<i32> = Vec::new();
                let (mut xs_host, mut rows_host): (&[f32], &mut [f32]) = (&[], &mut []);
                let picks: &[i32] = if cpu_on {
                    // the host's share: the picks and the experts' input come down in the same wait, into the
                    // scratch the rows later go up from
                    let (pp, xp, rp) = arena.host.parts(n * topk, n * d.h, n * topk * d.h, || c.sync())?;
                    // SAFETY: the scratch lives as long as the arena and only this call uses it; the upload of
                    // the rows of the layer before ended by the wait below, ahead of any write here
                    let (pk, xs, rows) = unsafe {
                        (
                            std::slice::from_raw_parts_mut(pp, n * topk),
                            std::slice::from_raw_parts_mut(xp, n * d.h),
                            std::slice::from_raw_parts_mut(rp, n * topk * d.h),
                        )
                    };
                    unsafe { cu::memcpy_dtoh_async(&mut *pk, s.picks.ptr, c.stream) }.map_err(derr)?;
                    unsafe { cu::memcpy_dtoh_async(&mut *xs, s.folded.ptr, c.stream) }.map_err(derr)?;
                    (xs_host, rows_host) = (xs, rows);
                    pk
                } else if let Some(pin) = self.picks_pin.as_ref().filter(|p| p.len >= n * topk * 4) {
                    // SAFETY: exclusive card access; `wait_stream(c)?` below finishes the DtoH write before `picks` is read.
                    let pk = unsafe { std::slice::from_raw_parts_mut(pin.ptr as *mut i32, n * topk) };
                    unsafe { cu::memcpy_dtoh_async(&mut *pk, s.picks.ptr, c.stream) }.map_err(derr)?;
                    &*pk
                } else {
                    picks_own.resize(n * topk, 0);
                    unsafe { cu::memcpy_dtoh_async(&mut picks_own, s.picks.ptr, c.stream) }.map_err(derr)?;
                    &picks_own
                };
                let t_wait = Instant::now();
                if let Some((l0, t)) = arena.host_at
                    && cpu_on
                    && l0 + 1 == li
                {
                    arena.host_ms[0] += (t_wait - t).as_secs_f64() * 1e3;
                }
                wait_stream(c)?;
                let t_picks = Instant::now();
                if cpu_on {
                    arena.host_ms[1] += (t_picks - t_wait).as_secs_f64() * 1e3;
                    arena.host_layers += 1;
                }
                arena.pending = false;
                // what the stagers have brought in since the last layer is a hit from here on
                arena.land();
                arena.note(li, picks);
                self.lap(5)?;
                let valid = |e: i32| e >= 0 && (e as usize) < lw.ne;
                // the experts of the round in order of first pick, and the places each took
                let mut order: Vec<usize> = Vec::with_capacity(picks.len().min(lw.ne));
                let mut by_expert: Vec<Vec<usize>> = Vec::new();
                let mut flat_places = [0usize; 128];
                let mut flat_off = [0u8; 256];
                let mut flat_cnt = [0u8; 256];
                // The host and GPU must agree on the order of each expert's
                // rows. Reuse the bounded prefix table for both, without
                // allocating an inner vector per expert per decode layer.
                let use_flat = lw.ne <= 256 && picks.len() <= 128;
                if use_flat {
                    for &e in picks {
                        if valid(e) {
                            let e = e as usize;
                            if flat_cnt[e] == 0 {
                                order.push(e);
                            }
                            flat_cnt[e] += 1;
                        }
                    }
                    let mut cur = 0usize;
                    for &e in &order {
                        flat_off[e] = cur as u8;
                        cur += flat_cnt[e] as usize;
                        flat_cnt[e] = 0;
                    }
                    for (i, &e) in picks.iter().enumerate() {
                        if valid(e) {
                            let e = e as usize;
                            flat_places[flat_off[e] as usize + flat_cnt[e] as usize] = i / topk * kk + i % topk;
                            flat_cnt[e] += 1;
                        }
                    }
                } else {
                    by_expert = vec![Vec::new(); lw.ne];
                    for (i, &e) in picks.iter().enumerate() {
                        if valid(e) {
                            let e = e as usize;
                            if by_expert[e].is_empty() {
                                order.push(e);
                            }
                            by_expert[e].push(i / topk * kk + i % topk);
                        }
                    }
                }
                let places_of = |e: usize| -> &[usize] {
                    if use_flat {
                        let o = flat_off[e] as usize;
                        &flat_places[o..o + flat_cnt[e] as usize]
                    } else {
                        &by_expert[e]
                    }
                };
                let mut slot_of_s = [0u64; 256];
                let mut slot_of_v: Vec<u64> = Vec::new();
                let slot_of: &mut [u64] = if lw.ne <= 256 {
                    &mut slot_of_s[..lw.ne]
                } else {
                    slot_of_v.resize(lw.ne, 0);
                    &mut slot_of_v
                };
                // a hot expert is an 8-bit tube on the card: its own q2tp triple is not read
                let (hot, cold): (Vec<usize>, Vec<usize>) = order.iter().copied().partition(|&e| lw.tubes[e] >= 0);
                // the arena's misses for the host (`cpu_on`), or admitted
                let mut cpu_miss: Vec<usize> = Vec::new();
                let mut use_ov = false;
                let (q_first, q_second): (Vec<usize>, Vec<usize>) = if cpu_on {
                    let mut held = Vec::with_capacity(cold.len());
                    for &e in &cold {
                        match arena.hit(li, e) {
                            Some(a) => {
                                slot_of[e] = a;
                                held.push(e);
                            }
                            None => cpu_miss.push(e),
                        }
                    }
                    let over = arena.by_bus(li, &mut cpu_miss, |e| places_of(e).len());
                    if !over.is_empty() {
                        arena.send(li, &over, &layer.moe.experts, d, c, slot_of)?;
                        unsafe { cs::cuEventRecord(self.dma.done, self.dma.stream) }.result().map_err(derr)?;
                        use_ov = true;
                    }
                    (held, over)
                } else if decode_overlap_on() && !zc_swaps() && !arena.zc_full && !lw.has_tubes {
                    let (mut hit_e, mut miss_e) = (Vec::with_capacity(cold.len()), Vec::new());
                    let pass = arena.pass;
                    for &e in &cold {
                        match arena.map.get(&(((li as u32) << 16) | e as u32)) {
                            Some(&s) => {
                                arena.last[s as usize] = pass;
                                slot_of[e] = arena.buf.ptr + (s as usize * arena.slot) as u64;
                                hit_e.push(e);
                            }
                            None => miss_e.push(e),
                        }
                    }
                    if !miss_e.is_empty() && arena.all_pinned(li, &miss_e) && (!hit_e.is_empty() || (lw.shared.is_some() && lw.shared_tube < 0)) {
                        arena.admit_layer_on(li, &miss_e, &layer.moe.experts, d, c, self.dma.stream, slot_of)?;
                        unsafe { cs::cuEventRecord(self.dma.done, self.dma.stream) }.result().map_err(derr)?;
                        use_ov = true;
                        (hit_e, miss_e)
                    } else {
                        if !miss_e.is_empty() {
                            arena.admit_layer(li, &miss_e, &layer.moe.experts, d, c, slot_of)?;
                        }
                        hit_e.extend(miss_e);
                        (hit_e, Vec::new())
                    }
                } else {
                    // a prompt chunk reads each expert many times: under swaps its misses come in, as without zero copy
                    if (zc_swaps() && !small && arena.tier.is_none()) || !arena.resolve_layer(li, &cold, slot_of) {
                        arena.admit_layer(li, &cold, &layer.moe.experts, d, c, slot_of)?;
                    }
                    (cold, Vec::new())
                };
                self.lap(6)?;
                // the units, then for each (token, place) the row of the
                // partial outputs it takes
                let mut units: Vec<u32> = Vec::with_capacity(n * kk * (unit_words() + 1));
                let mut refs = vec![-1i32; n * kk];
                let (mut cmax, mut pairs) = (0usize, 0usize);
                let mut add = |slot: u64, places: &[usize]| {
                    for group in places.chunks(ur) {
                        let u = units.len() / unit_words();
                        units.extend([slot as u32, (slot >> 32) as u32]);
                        for j in 0..unit_rows() {
                            match group.get(j) {
                                Some(&p) => {
                                    units.push((p / kk) as u32);
                                    refs[p] = (u * unit_rows() + j) as i32;
                                }
                                None => units.push(u32::MAX),
                            }
                        }
                        cmax = cmax.max(group.len());
                        pairs += group.len();
                    }
                };
                let mut nu_q = 0usize;
                for &e in &q_first {
                    let pl = places_of(e);
                    add(slot_of[e], pl);
                    nu_q += pl.len().div_ceil(ur);
                }
                let shared_places: Vec<usize> = (0..n).map(|t| t * kk + topk).collect();
                if let (Some(sh), true) = (&lw.shared, lw.shared_tube < 0) {
                    add(sh.ptr, &shared_places);
                    nu_q += n.div_ceil(ur);
                }
                let nu_a = nu_q;
                for &e in &q_second {
                    let pl = places_of(e);
                    add(slot_of[e], pl);
                    nu_q += pl.len().div_ceil(ur);
                }
                // the tubes' units follow the q-units' (the tube kernels start at unit `nu_q`)
                for &e in &hot {
                    add(self.tube_desc + lw.tubes[e] as u64 * 72, places_of(e));
                }
                if lw.shared_tube >= 0 {
                    add(self.tube_desc + lw.shared_tube as u64 * 72, &shared_places);
                }
                let nu = units.len() / unit_words();
                // the host's rows of the partial outputs follow the units' rows
                let cpu_base = nu * unit_rows();
                let mut cpu_rows = 0usize;
                for &e in &cpu_miss {
                    for &p in places_of(e) {
                        refs[p] = (cpu_base + cpu_rows) as i32;
                        cpu_rows += 1;
                    }
                }
                if (cpu_base + cpu_rows) * d.h * 4 > s.d.bytes {
                    return Err("qwen4 cuda: the host's expert rows do not fit the partial outputs".into());
                }
                if nu == 0 && cpu_rows == 0 {
                    go!(c, q.zero, (blocks(n * d.h), 1), 256; s.blk.ptr, (n * d.h) as u64);
                    return self.lap(7);
                }
                arena.units += nu as u64;
                arena.pairs += pairs as u64;
                let refs_at = s.slots.ptr + (units.len() * 4) as u64;
                units.extend(refs.iter().map(|&r| r as u32));
                self.put_u32_pin(s.slots.ptr, &units)?;
                let gsh = self.gate_sh(cmax);
                let dsh = (cmax * (32 * (gd | 1) + gd) + t.d_rb * 32) * 4;
                let run_units = |first: usize, count: usize| -> Res<()> {
                    if host_ask.is_some() {
                        // Unit indices in the kernels are local to this wave. Their token
                        // indices still refer to the full window of prepacked inputs.
                        let slots = s.slots.ptr + (first * unit_words() * 4) as u64;
                        let gate = s.g.ptr + (first * unit_rows() * d.inter * 4) as u64;
                        let down = s.d.ptr + (first * unit_rows() * d.h * 4) as u64;
                        go!(c, sm.exp_gu9, ((d.inter / 8) as u32, count as u32), 256; slots, s.xq8.ptr, gate, d.inter as i32);
                        go!(c, sm.exp_d9, ((d.h / 64) as u32, count as u32), 256; slots, gate, down, d.h as i32, d.sgu as u64);
                        Ok(())
                    } else {
                        self.exp_gate_up_at(first, count, gsh, 0)?;
                        self.exp_down_at(first, count, dsh, 0)
                    }
                };
                if use_ov {
                    if nu_a > 0 {
                        run_units(0, nu_a)?;
                    }
                    unsafe { cs::cuStreamWaitEvent(c.stream, self.dma.done, 0) }.result().map_err(derr)?;
                    if nu_q > nu_a {
                        run_units(nu_a, nu_q - nu_a)?;
                    }
                } else if nu_q > 0 {
                    run_units(0, nu_q)?;
                }
                if nu > nu_q {
                    // the tubes: 16 rows a block, both matrices staged for every row of a unit
                    let dp4a = tube_dp4a_on();
                    let nt = nu - nu_q;
                    let rb_gu = if dp4a && c.is_volta() && d.inter.is_multiple_of(32) { 32usize } else { 16usize };
                    let rb_d = if dp4a && c.is_volta() && nt >= 16 && d.h.is_multiple_of(64) {
                        64usize
                    } else if dp4a && c.is_volta() && d.h.is_multiple_of(128) {
                        128usize
                    } else if dp4a && d.h.is_multiple_of(32) {
                        32usize
                    } else {
                        16usize
                    };
                    let tu = s.slots.ptr + (nu_q * unit_words() * 4) as u64;
                    let (tsh_gu, tsh_d, k_gu, k_d) = if dp4a {
                        (
                            2 * unit_rows() * (d.h / 16) * 20,
                            unit_rows() * (d.inter / 16) * 20,
                            sm.tube_gu_dp4a,
                            sm.tube_d_dp4a,
                        )
                    } else {
                        (
                            2 * unit_rows() * 16 * ((d.h / 16) | 1) * 4,
                            unit_rows() * 16 * ((d.inter / 16) | 1) * 4,
                            sm.tube_gu,
                            sm.tube_d,
                        )
                    };
                    unsafe {
                        c.launch(
                            k_gu,
                            (d.inter.div_ceil(rb_gu) as u32, (nu - nu_q) as u32),
                            256,
                            tsh_gu,
                            kargs!(tu, s.folded.ptr, s.g.ptr, d.inter as i32, d.h as i32, rb_gu as i32, nu_q as i32),
                        )
                    }?;
                    unsafe {
                        c.launch(
                            k_d,
                            (d.h.div_ceil(rb_d) as u32, (nu - nu_q) as u32),
                            256,
                            tsh_d,
                            kargs!(tu, s.g.ptr, s.d.ptr, d.inter as i32, d.h as i32, rb_d as i32, nu_q as i32),
                        )
                    }?;
                }
                let t_units = Instant::now();
                if cpu_on && !cpu_miss.is_empty() {
                    // behind the layer's kernels, under the host's work on this window's rows
                    if !arena.shares(li) {
                        arena.admit_hot(li, &cpu_miss, &layer.moe.experts, d, c)?;
                    }
                }
                let t_admit = Instant::now();
                if cpu_on {
                    arena.host_ms[2] += (t_units - t_picks).as_secs_f64() * 1e3;
                    arena.host_ms[3] += (t_admit - t_units).as_secs_f64() * 1e3;
                }
                let mut t_rows = t_admit;
                if cpu_rows > 0 {
                    // the card runs the held experts meanwhile
                    let t0 = Instant::now();
                    let rows = &mut rows_host[..cpu_rows * d.h];
                    let pool = if cpu_experts() { cpu_pool() } else { beside_pool() };
                    if !cpu_expert_rows(&layer.moe, &cpu_miss, places_of, kk, xs_host, d.h, rows, pool) {
                        return Err("qwen4 cuda: the CPU expert kernels do not cover this layer (CMF_QWEN_CPU_EXPERTS)".into());
                    }
                    t_rows = Instant::now();
                    arena.cpu_ms += (t_rows - t0).as_secs_f64() * 1e3;
                    if let Some(sh) = &mut arena.shared {
                        sh.pace.took(cpu_miss.iter().map(|&e| places_of(e).len()), (t_rows - t0).as_secs_f32() * 1e3);
                        sh.count[1] += cpu_miss.len() as u64;
                    }
                    self.put(s.d.ptr + (cpu_base * d.h * 4) as u64, rows)?;
                    arena.cpu_rows += cpu_rows as u64;
                    arena.cpu_experts += cpu_miss.len() as u64;
                }
                if exp_sum4_on() && d.h.is_multiple_of(4) {
                    go!(c, sm.exp_sum4, (blocks(n * (d.h / 4)), 1), 256;
                        refs_at, s.d.ptr, s.wts.ptr, s.logits.ptr, s.blk.ptr,
                        n as i32, kk as i32, topk as i32, d.h as i32, lw.r as i32, lw.gcol);
                } else {
                    go!(c, sm.exp_sum, (blocks(n * d.h), 1), 256;
                        refs_at, s.d.ptr, s.wts.ptr, s.logits.ptr, s.blk.ptr,
                        n as i32, kk as i32, topk as i32, d.h as i32, lw.r as i32, lw.gcol);
                }
                if let Some(a) = lean_saved {
                    c.sync()?;
                    let b = self.grab(s.blk.ptr, n * d.h)?;
                    let (mut worst, mut at) = (0f32, 0usize);
                    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                        if (x - y).abs() > worst {
                            (worst, at) = ((x - y).abs(), i);
                        }
                    }
                    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs()));
                    if worst > 1e-4 * scale.max(1e-6) {
                        eprintln!("qwen4 cuda: lean check layer {li} rows {n}: max diff {worst:e} at {at} (lean {} host {}), scale {scale:e}", a[at], b[at]);
                    }
                }
                if cpu_on {
                    let now = Instant::now();
                    arena.host_ms[4] += (now - t_rows).as_secs_f64() * 1e3;
                    arena.host_at = Some((li, now));
                }
                return self.lap(7);
            }
        }
        let half = self.hi != 0;
        // f16 activations: scaled down before the down projection, back up in it
        let (inv, alpha) = if half { (1.0f32 / 16.0, 16.0f32) } else { (1.0f32, 1.0f32) };
        self.gemm_small_folded(&lw.router, n, s.logits.ptr)?;
        let allow_p = if hold && li < arena.main_layers() { arena.tbl_ptr(c, li, topk, false)? } else { 0u64 };
        self.route(s.logits.ptr, s.picks.ptr, s.wts.ptr, n, lw.ne, lw.r, topk, 0.0, allow_p)?;
        if group_dev_on() && !hold && !xg_check() && lw.ne <= XG_NE && li < arena.main_layers() && arena.whole() && self.xg_per(lw, arena.slot, n) >= n {
            let tbl = arena.tbl_ptr(c, li, topk, false)?;
            if tbl != 0 && self.moe_grouped_dev(lw, tbl, n)? {
                return Ok(());
            }
        }
        let mut picks = vec![0i32; n * topk];
        unsafe { cu::memcpy_dtoh_async(&mut picks, s.picks.ptr, c.stream) }.map_err(derr)?;
        c.sync()?;
        // every copy out of the upload staging is through
        arena.pending = false;
        arena.note(li, &picks);
        self.lap(5)?;
        let mut lists: Vec<Vec<u32>> = vec![Vec::new(); lw.ne];
        for (i, &e) in picks.iter().enumerate() {
            if e >= 0 && (e as usize) < lw.ne {
                lists[e as usize].push(i as u32);
            }
        }
        arena.asked_by(li, &lists);
        arena.tier_asked(li, &lists, n);
        let mut order: Vec<usize> = (0..lw.ne).filter(|&e| !lists[e].is_empty()).collect();
        order.sort_by(|&x, &y| lists[y].len().cmp(&lists[x].len()).then(x.cmp(&y)));
        let mut slot_of = vec![0u64; lw.ne];
        // a hot expert's weights are its tube: no slot (the expansion skips slot 0), the tube is expanded instead
        let cold: Vec<usize> = order.iter().copied().filter(|&e| lw.tubes[e] < 0).collect();
        let per = self.xg_per(lw, arena.slot, n);
        let overlap = prompt_overlap_on()
            && per > 0
            && !xg_check()
            && (!arena.zc_full || arena.tier.is_some())
            && !arena.whole()
            && li < arena.main_layers();
        if overlap {
            let mut hit_order: Vec<usize> = Vec::with_capacity(cold.len());
            let mut miss_order: Vec<usize> = Vec::with_capacity(cold.len());
            let pass = arena.pass;
            for &e in &cold {
                match arena.map.get(&(((li as u32) << 16) | e as u32)) {
                    Some(&sl) => {
                        arena.last[sl as usize] = pass;
                        slot_of[e] = arena.buf.ptr + (sl as usize * arena.slot) as u64;
                        hit_order.push(e);
                    }
                    None => miss_order.push(e),
                }
            }
            if !hit_order.is_empty() && !miss_order.is_empty() && arena.all_pinned(li, &miss_order) {
                unsafe { cu::event::record(self.dma.ready, c.stream) }.map_err(derr)?;
                unsafe { cs::cuStreamWaitEvent(self.dma.stream, self.dma.ready, 0) }.result().map_err(derr)?;
                arena.admit_layer_on(li, &miss_order, &layer.moe.experts, d, c, self.dma.stream, &mut slot_of)?;
                unsafe { cu::event::record(self.dma.done, self.dma.stream) }.map_err(derr)?;
                self.lap(6)?;
                return self.moe_grouped_inner(
                    lw,
                    &lists,
                    &hit_order,
                    &slot_of,
                    n,
                    per,
                    Some((&miss_order, self.dma.done)),
                    GroupedIo { folded: s.folded.ptr, folded_h: s.folded_h.ptr, logits: s.logits.ptr, wts: s.wts.ptr, output: GroupedOutput::Block, places: 0 },
                );
            }
        } else if prompt_overlap_on()
            && per == 0
            && !arena.zc_full
            && !arena.whole()
            && li < arena.main_layers()
            && !cold.is_empty()
        {
            let mut hit_order: Vec<usize> = Vec::with_capacity(order.len());
            let mut miss_order: Vec<usize> = Vec::with_capacity(cold.len());
            let pass = arena.pass;
            for &e in &order {
                if lw.tubes[e] >= 0 {
                    hit_order.push(e);
                    continue;
                }
                match arena.map.get(&(((li as u32) << 16) | e as u32)) {
                    Some(&sl) => {
                        arena.last[sl as usize] = pass;
                        slot_of[e] = arena.buf.ptr + (sl as usize * arena.slot) as u64;
                        hit_order.push(e);
                    }
                    None => miss_order.push(e),
                }
            }
            if !hit_order.is_empty() && !miss_order.is_empty() && arena.all_pinned(li, &miss_order) {
                unsafe { cu::event::record(self.dma.ready, c.stream) }.map_err(derr)?;
                unsafe { cs::cuStreamWaitEvent(self.dma.stream, self.dma.ready, 0) }.result().map_err(derr)?;
                arena.admit_layer_on(li, &miss_order, &layer.moe.experts, d, c, self.dma.stream, &mut slot_of)?;
                unsafe { cu::event::record(self.dma.done, self.dma.stream) }.map_err(derr)?;
                self.lap(6)?;
                let mut first = true;
                first = self.run_prompt_experts(lw, &lists, &hit_order, &slot_of, n, li, first, half, inv, alpha)?;
                if first {
                    go!(c, q.zero, (blocks(n * d.h), 1), 256; s.blk.ptr, (n * d.h) as u64);
                }
                if let Some(sh) = &lw.shared {
                    self.run_prompt_shared(lw, sh, n, inv, alpha)?;
                }
                unsafe { cs::cuStreamWaitEvent(c.stream, self.dma.done, 0) }.result().map_err(derr)?;
                let _ = self.run_prompt_experts(lw, &lists, &miss_order, &slot_of, n, li, false, half, inv, alpha)?;
                self.lap(7)?;
                if lw.shared.is_some() {
                    self.lap(8)?;
                }
                return Ok(());
            }
        }
        // `hold` (the MTP head's step) keeps its experts in the arena already
        if !(li < arena.main_layers() && arena.resolve_layer(li, &cold, &mut slot_of)) {
            arena.admit_layer(li, &cold, &layer.moe.experts, d, c, &mut slot_of)?;
        }
        self.lap(6)?;
        // the grouped kernels read the slots in place: no expansion, no batched GEMMs (`prompt_grouped`)
        let mut xg_saved: Option<Vec<f32>> = None;
        if per > 0 {
            self.moe_grouped_inner(
                lw,
                &lists,
                &order,
                &slot_of,
                n,
                per,
                None,
                GroupedIo { folded: s.folded.ptr, folded_h: s.folded_h.ptr, logits: s.logits.ptr, wts: s.wts.ptr, output: GroupedOutput::Block, places: 0 },
            )?;
            if !xg_check() {
                return Ok(());
            }
            // check mode: keep the grouped result, the batched path runs too and the two are compared
            xg_saved = Some(self.grab(s.blk.ptr, n * d.h)?);
        }
        let first = self.run_prompt_experts(lw, &lists, &order, &slot_of, n, li, true, half, inv, alpha)?;
        if first {
            go!(c, q.zero, (blocks(n * d.h), 1), 256; s.blk.ptr, (n * d.h) as u64);
        }
        self.lap(7)?;
        if let Some(sh) = &lw.shared {
            self.run_prompt_shared(lw, sh, n, inv, alpha)?;
            self.lap(8)?;
        }
        if let Some(a) = xg_saved {
            let b = self.grab(s.blk.ptr, n * d.h)?;
            let (mut worst, mut at, mut dd, mut bb) = (0f32, 0usize, 0f64, 0f64);
            for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                if (x - y).abs() > worst {
                    (worst, at) = ((x - y).abs(), i);
                }
                dd += ((x - y) as f64).powi(2);
                bb += (*y as f64).powi(2);
            }
            let scale = b.iter().fold(0f32, |m, v| m.max(v.abs()));
            eprintln!(
                "qwen4 cuda: grouped check layer {li} rows {n}: rms diff / rms {:.3e}, max diff {worst:e} at {at} (grouped {} batched {}), scale {scale:e}",
                (dd / bb.max(1e-30)).sqrt(),
                a[at],
                b[at]
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_prompt_shared(&self, lw: &MoeW, sh: &Buf, n: usize, inv: f32, alpha: f32) -> Res<()> {
        let (d, s, c, q) = (&self.d, &self.s, self.c, self.q);
        if lw.shared_tube >= 0 {
            self.expand_tube(lw.shared_tube as usize, 0)?;
        } else {
            self.put(s.slots.ptr, &[sh.ptr])?;
            if d.gbits == GB_Q8 {
                go!(c, q.expand_exp_q8, (blocks(d.inter * d.h / 8), 3), 256;
                    s.slots.ptr, s.wg.ptr, s.wu.ptr, s.wd.ptr, d.inter as i32, d.h as i32, self.hi, d.sgu as u64, d.sd as u64);
            } else {
                go!(c, if d.gbits == GB_NV { q.expand_nv } else { q.expand_exp }, (blocks(d.inter * d.h / 8), 3), 256;
                    s.slots.ptr, s.wg.ptr, s.wu.ptr, s.wd.ptr, d.inter as i32, d.h as i32, self.hi, d.gbits as i32);
            }
        }
        // one GEMM per projection over all tokens, f32 results
        self.gemm_w(s.wg.ptr, d.inter, d.h, s.folded_h.ptr, n, s.g.ptr, self.gw)?;
        self.gemm_w(s.wu.ptr, d.inter, d.h, s.folded_h.ptr, n, s.u.ptr, self.gw)?;
        go!(c, q.act, (blocks(n * d.inter), 1), 256; s.g.ptr, s.u.ptr, s.ah.ptr, (n * d.inter) as u64, 0i32, self.hi, inv);
        unsafe { c.gemm(true, false, d.h, n, d.inter, alpha, s.wd.ptr, d.inter, s.ah.ptr, d.inter, 0.0, s.d.ptr, d.h, self.gw) }?;
        go!(c, q.shared_add, (blocks(n * d.h), 1), 256; s.blk.ptr, s.d.ptr, s.logits.ptr, n as i32, d.h as i32, lw.r as i32, lw.gcol);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_prompt_experts(
        &self,
        lw: &MoeW,
        lists: &[Vec<u32>],
        order: &[usize],
        slot_of: &[u64],
        n: usize,
        li: usize,
        mut first: bool,
        half: bool,
        inv: f32,
        alpha: f32,
    ) -> Res<bool> {
        let (d, s, c, q, sm) = (&self.d, &self.s, self.c, self.q, &self.q.sm);
        let topk = lw.topk;
        let dp4a_max = prompt_dp4a_max(self.c.is_volta());
        let (tsh_gu, tsh_d) = (2 * unit_rows() * (d.h / 16) * 20, unit_rows() * (d.inter / 16) * 20);
        let dp4a_ok = dp4a_max > 0
            && tube_dp4a_on()
            && !self.range
            && (lw.all_tubes || d.gbits == GB_Q8)
            && d.inter.is_multiple_of(16)
            && d.h.is_multiple_of(16)
            && tsh_gu <= sm.ex_max
            && tsh_d <= sm.ex_max;
        let mut big: Vec<usize> = Vec::with_capacity(order.len());
        let mut tail: Vec<usize> = Vec::new();
        if dp4a_ok {
            for &e in order {
                let len = lists[e].len();
                if len == 0 {
                    continue;
                }
                if len <= dp4a_max {
                    tail.push(e);
                } else {
                    big.push(e);
                }
            }
        } else {
            big.extend_from_slice(order);
        }
        let mut i = 0usize;
        while i < big.len() {
            let ne_max = lists[big[i]].len();
            if ne_max > self.xr {
                return Err("qwen4 cuda: an expert with more rows than the sub-batch".into());
            }
            let mut b = 1usize;
            while i + b < big.len() && b < self.xb && (b + 1) * ne_max <= self.xr {
                if b >= 8 && lists[big[i + b]].len() * 2 < ne_max {
                    break;
                }
                b += 1;
            }
            let rows = b * ne_max;
            let mut slots = vec![0u64; b];
            let mut tube_dscs = vec![0u64; b];
            let mut has_cold = false;
            let mut has_tubes = false;
            let mut rowtok = vec![-1i32; rows];
            let mut tokrow = vec![-1i32; n * topk];
            for j in 0..b {
                let e = big[i + j];
                slots[j] = slot_of[e];
                if slots[j] != 0 {
                    has_cold = true;
                }
                let t = lw.tubes[e];
                if t >= 0 {
                    tube_dscs[j] = self.tube_desc + t as u64 * 72;
                    has_tubes = true;
                }
                for (r, &entry) in lists[e].iter().enumerate() {
                    rowtok[j * ne_max + r] = (entry as usize / topk) as i32;
                    tokrow[entry as usize] = (j * ne_max + r) as i32;
                }
            }
            self.put_pin(s.rowtok.ptr, &rowtok)?;
            self.put_pin(s.tokrow.ptr, &tokrow)?;
            if has_cold {
                self.put_pin(s.slots.ptr, &slots)?;
                if d.gbits == GB_Q8 {
                    go!(c, q.expand_exp_q8, (blocks(d.inter * d.h / 8), (3 * b) as u32), 256;
                        s.slots.ptr, s.wg.ptr, s.wu.ptr, s.wd.ptr, d.inter as i32, d.h as i32, self.hi, d.sgu as u64, d.sd as u64);
                } else {
                    go!(c, if d.gbits == GB_NV { q.expand_nv } else { q.expand_exp }, (blocks(d.inter * d.h / 8), (3 * b) as u32), 256;
                        s.slots.ptr, s.wg.ptr, s.wu.ptr, s.wd.ptr, d.inter as i32, d.h as i32, self.hi, d.gbits as i32);
                }
            }
            if has_tubes {
                if d.inter.is_multiple_of(8) && d.h.is_multiple_of(8) {
                    self.put_pin(s.slots.ptr, &tube_dscs)?;
                    go!(c, q.expand_tubes, (blocks(d.inter * d.h / 8), (3 * b) as u32), 256;
                        s.slots.ptr, s.wg.ptr, s.wu.ptr, s.wd.ptr, d.inter as i32, d.h as i32, self.hi);
                } else {
                    for j in 0..b {
                        let t = lw.tubes[big[i + j]];
                        if t >= 0 {
                            self.expand_tube(t as usize, j)?;
                        }
                    }
                }
            }
            go!(c, q.gather, (blocks(rows * d.h), 1), 256; s.folded_h.ptr, s.rowtok.ptr, s.xg.ptr, rows as i32, d.h as i32, self.hi);
            let (gs, xs, as_, ds) = (d.inter * d.h, ne_max * d.h, ne_max * d.inter, ne_max * d.h);
            unsafe {
                if half {
                    gemm_batched_half(c, true, d.inter, ne_max, d.h, 1.0, s.wg.ptr, d.h, gs, s.xg.ptr, d.h, xs, s.g.ptr, d.inter, as_, b)?;
                    gemm_batched_half(c, true, d.inter, ne_max, d.h, 1.0, s.wu.ptr, d.h, gs, s.xg.ptr, d.h, xs, s.u.ptr, d.inter, as_, b)?;
                } else {
                    c.gemm_batched(true, d.inter, ne_max, d.h, 1.0, s.wg.ptr, d.h, gs, s.xg.ptr, d.h, xs, s.g.ptr, d.inter, as_, b, self.gw)?;
                    c.gemm_batched(true, d.inter, ne_max, d.h, 1.0, s.wu.ptr, d.h, gs, s.xg.ptr, d.h, xs, s.u.ptr, d.inter, as_, b, self.gw)?;
                }
            }
            go!(c, q.act, (blocks(rows * d.inter), 1), 256; s.g.ptr, s.u.ptr, s.ah.ptr, (rows * d.inter) as u64, self.hi, self.hi, inv);
            unsafe {
                if half {
                    gemm_batched_half(c, true, d.h, ne_max, d.inter, alpha, s.wd.ptr, d.inter, gs, s.ah.ptr, d.inter, as_, s.d.ptr, d.h, ds, b)?;
                } else {
                    c.gemm_batched(true, d.h, ne_max, d.inter, alpha, s.wd.ptr, d.inter, gs, s.ah.ptr, d.inter, as_, s.d.ptr, d.h, ds, b, self.gw)?;
                }
            }
            go!(c, q.scatter, (blocks(n * d.h), 1), 256;
                s.d.ptr, s.tokrow.ptr, s.wts.ptr, s.blk.ptr, n as i32, d.h as i32, topk as i32, self.hi, first as i32);
            if first && self.range {
                self.range("expert x", li, s.xg.ptr, rows * d.h)?;
                self.range("expert gate", li, s.g.ptr, rows * d.inter)?;
                self.range("expert up", li, s.u.ptr, rows * d.inter)?;
                self.range("expert act", li, s.ah.ptr, rows * d.inter)?;
                self.range("expert down", li, s.d.ptr, rows * d.h)?;
                self.range("expert w gate", li, s.wg.ptr, b * d.inter * d.h)?;
                self.range("expert w down", li, s.wd.ptr, b * d.inter * d.h)?;
            }
            first = false;
            i += b;
        }
        if !tail.is_empty() {
            let ur = unit_rows();
            let g_cap = s.g.bytes / (ur * d.inter * 4);
            let d_cap = s.d.bytes / (ur * d.h * 4);
            let sl_cap = s.slots.bytes / (unit_words() * 4);
            let bu_cap = g_cap.min(d_cap).min(sl_cap);
            if bu_cap == 0 {
                return Err("qwen4 cuda: no unit scratch for direct prompt dp4a".into());
            }
            let rb_gu = if c.is_volta() && !lw.all_tubes && d.inter.is_multiple_of(64) {
                64usize
            } else if c.is_volta() && d.inter.is_multiple_of(32) {
                32usize
            } else {
                16usize
            };
            let mut unit_items: Vec<(u64, &[u32])> = Vec::with_capacity(tail.len());
            for &e in &tail {
                let ptr = if lw.all_tubes {
                    self.tube_desc + lw.tubes[e] as u64 * 72
                } else {
                    slot_of[e]
                };
                if ptr == 0 {
                    continue;
                }
                for group in lists[e].chunks(ur) {
                    unit_items.push((ptr, group));
                }
            }
            let mut u0 = 0usize;
            while u0 < unit_items.len() {
                let nu = (unit_items.len() - u0).min(bu_cap);
                let rb_d = if c.is_volta() && nu >= 16 && d.h.is_multiple_of(64) {
                    64usize
                } else if c.is_volta() && d.h.is_multiple_of(128) {
                    128usize
                } else if d.h.is_multiple_of(32) {
                    32usize
                } else {
                    16usize
                };
                let mut units = Vec::with_capacity(nu * unit_words());
                let mut tokrow = vec![-1i32; n * topk];
                for (u, &(slot, group)) in unit_items[u0..u0 + nu].iter().enumerate() {
                    units.extend([slot as u32, (slot >> 32) as u32]);
                    for j in 0..ur {
                        match group.get(j) {
                            Some(&entry) => {
                                let eidx = entry as usize;
                                units.push((eidx / topk) as u32);
                                tokrow[eidx] = (u * ur + j) as i32;
                            }
                            None => units.push(u32::MAX),
                        }
                    }
                }
                self.put_u32_pin(s.slots.ptr, &units)?;
                self.put_pin(s.tokrow.ptr, &tokrow)?;
                if lw.all_tubes {
                    unsafe {
                        c.launch(
                            sm.tube_gu_dp4a,
                            (d.inter.div_ceil(rb_gu) as u32, nu as u32),
                            256,
                            tsh_gu,
                            kargs!(s.slots.ptr, s.folded.ptr, s.g.ptr, d.inter as i32, d.h as i32, rb_gu as i32, 0i32),
                        )
                    }?;
                    unsafe {
                        c.launch(
                            sm.tube_d_dp4a,
                            (d.h.div_ceil(rb_d) as u32, nu as u32),
                            256,
                            tsh_d,
                            kargs!(s.slots.ptr, s.g.ptr, s.d.ptr, d.inter as i32, d.h as i32, rb_d as i32, 0i32),
                        )
                    }?;
                } else {
                    unsafe {
                        c.launch(
                            sm.exp_gu8,
                            (d.inter.div_ceil(rb_gu) as u32, nu as u32),
                            256,
                            tsh_gu,
                            kargs!(s.slots.ptr, s.folded.ptr, s.g.ptr, d.inter as i32, d.h as i32, rb_gu as i32, d.sgu as u64),
                        )
                    }?;
                    unsafe {
                        c.launch(
                            sm.exp_d8,
                            (d.h.div_ceil(rb_d) as u32, nu as u32),
                            256,
                            tsh_d,
                            kargs!(s.slots.ptr, s.g.ptr, s.d.ptr, d.inter as i32, d.h as i32, rb_d as i32, d.sgu as u64),
                        )
                    }?;
                }
                go!(c, q.scatter, (blocks(n * d.h), 1), 256;
                    s.d.ptr, s.tokrow.ptr, s.wts.ptr, s.blk.ptr, n as i32, d.h as i32, topk as i32, 0i32, first as i32);
                first = false;
                u0 += nu;
            }
        }
        Ok(first)
    }

    /// Tokens a pass of `moe_grouped` takes; 0 when the grouped form does not apply to the layer: not
    /// `prompt_grouped`, the exact or tf32 precision (f32 operands), tubes (their 8-bit form has no grouped
    /// kernel), the range report (it reads the expanded planes), shapes the kernels do not tile (64 rows of
    /// gate/up, 128 of down a block) or slots off 16 bytes (`slot`: the arena's).
    fn xg_per(&self, lw: &MoeW, slot: usize, n: usize) -> usize {
        let (d, s) = (&self.d, &self.s);
        if self.hi == 0
            || lw.has_tubes
            || self.range
            || !prompt_grouped(self.c)
            || !matches!(d.gbits, 2 | 4 | GB_NV | GB_Q8)
            || (d.gbits == GB_Q8 && lw.shared_tube >= 0)
            || !d.inter.is_multiple_of(64)
            || !d.h.is_multiple_of(128)
            || !d.sgu.is_multiple_of(16)
            || !slot.is_multiple_of(16)
        {
            return 0;
        }
        let kk = lw.topk + lw.shared.is_some() as usize;
        let tm = self.xf_terms(n);
        let per = if tm > 0 {
            // FP4 prompt writes f16 places in `sbuf` and reserves quantized input + activation planes in `wg`.
            let sbuf_cap = s.sbuf.bytes / (kk * d.h * 2);
            let tp_cb = n * tm * d.h / 2;
            let tp_sb = (n * tm * d.h / 16).next_multiple_of(16);
            let tp_b = (tp_cb + tp_sb + n * 4).next_multiple_of(256);
            let per_row_b = tm * d.inter / 2 + tm * d.inter / 16 + 4;
            let wg_cap = s.wg.bytes.saturating_sub(tp_b + 512) / (kk * per_row_b).max(1);
            sbuf_cap.min(s.wu.bytes / (kk * d.inter * 2)).min(wg_cap)
        } else {
            (s.sbuf.bytes / (kk * d.h * 4)).min(s.wu.bytes / (kk * d.inter * 2))
        };
        if per == 0 || group_map_bytes(per * kk, lw.ne) > s.wd.bytes {
            return 0;
        }
        per
    }

    /// Terms a chunk of `n` rows gives its inputs on the FP4 tensor cores (`prompt_fp4`); 0: the f16 form. The planes of
    /// the rows and of their activations (9 places a token at the most the pass takes) must fit the idle gate plane.
    fn xf_terms(&self, n: usize) -> usize {
        let d = &self.d;
        if d.gbits != GB_NV || !d.inter.is_multiple_of(XF_WR / 2) || !d.h.is_multiple_of(XF_WR) || n < xf_min() {
            return 0;
        }
        if self.q.fp4 { prompt_fp4() } else { 0 }
    }

    /// A chunk's experts as grouped GEMMs straight from their slots (`prompt_grouped`), from the picks the
    /// host already holds: units of up to 64 of an expert's rows, the shared expert's first (every row of the
    /// pass), then the routed ones by `order` (most rows first); gate and up with the SwiGLU into f16
    /// activations by unit row, down into f32 rows by place (token, pick), then the weighted sums
    /// (`q4_exp_sum`: picks in order, the shared expert's sigmoid gate). Scratch it borrows: the place rows in
    /// the attention scores' `sbuf`, the activations in `wu` and the units and maps in `wd` (expansion planes
    /// this form leaves idle). A chunk whose places do not fit goes in passes of `per` tokens, each reading its
    /// experts again.
    #[allow(clippy::too_many_arguments)]
    fn moe_grouped_inner(
        &self,
        lw: &MoeW,
        lists: &[Vec<u32>],
        order: &[usize],
        slot_of: &[u64],
        n: usize,
        per: usize,
        overlap: Option<(&[usize], cs::CUevent)>,
        io: GroupedIo,
    ) -> Res<()> {
        let (d, s, c, q) = (&self.d, &self.s, self.c, self.q);
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            eprintln!(
                "qwen4 cuda: a chunk's experts run grouped from their slots ({per} tokens a pass; CMF_QWEN_PROMPT_GROUPED=0: the batched GEMMs){}",
                match self.xf_terms(n) {
                    0 => String::new(),
                    t => format!(", on the FP4 tensor cores (inputs in {t} NVFP4 term{})", if t == 1 { "" } else { "s" }),
                }
            );
        }
        let topk = lw.topk;
        let kk = topk + lw.shared.is_some() as usize;
        // the activations scaled into f16 and back as the batched path does (the same range); the sums stay f32
        let (inv, alpha) = (1.0f32 / 16.0, 16.0f32);
        // the FP4 tensor cores (`prompt_fp4`): the chunk's rows rounded to NVFP4 once, into an idle expansion plane;
        // a row of K values takes K / 2 + K / 16 bytes a term and its factor
        let tm = self.xf_terms(n);
        let per_quant = !matches!(io.output, GroupedOutput::Block) || (tm > 0 && n > per);
        let planes = |at: u64, rows: usize, cols: usize| -> (u64, u64, u64, usize) {
            let (cb, sb) = (rows * tm * cols / 2, (rows * tm * cols / 16).next_multiple_of(16));
            (at, at + cb as u64, at + (cb + sb) as u64, (cb + sb + rows * 4).next_multiple_of(256))
        };
        let quant = |x: u64, half: i32, p: (u64, u64, u64, usize), rows: usize, cols: usize| -> Res<()> {
            go!(c, q.xf_quant, (rows.div_ceil(4) as u32, 1), 128; x, p.0, p.1, p.2, rows as i32, cols as i32, half, tm as i32);
            Ok(())
        };
        let tp_full = planes(s.wg.ptr, if per_quant { per.min(n) } else { n }, d.h);
        if !per_quant && tm > 0 {
            quant(io.folded, 0, tp_full, n, d.h)?;
        }
        // an expert's rows (token, place) into units of 64 (`XF_UR` on the FP4 cores): the unit words, row -> token,
        // row -> place
        let ur = if tm > 0 { XF_UR } else { 64 };
        let unitize = |slot: u64, rows: &[(i32, i32)], units: &mut Vec<i32>, rt: &mut Vec<i32>, rk: &mut Vec<i32>| {
            for ch in rows.chunks(ur) {
                units.extend([slot as u32 as i32, (slot >> 32) as u32 as i32, rt.len() as i32, ch.len() as i32]);
                for &(t, p) in ch {
                    rt.push(t);
                    rk.push(p);
                }
            }
        };
        let mut tmp: Vec<(i32, i32)> = Vec::new();
        let mut build_group = |t0: usize, t1: usize, include_shared: bool, ord: &[usize], refs: &mut [i32]| -> Res<(Vec<i32>, Vec<i32>, Vec<i32>)> {
            let nt = t1 - t0;
            let (mut units, mut rt, mut rk) = (Vec::new(), Vec::with_capacity(nt * kk), Vec::with_capacity(nt * kk));
            if include_shared && let Some(sh) = &lw.shared {
                tmp.clear();
                tmp.extend((t0..t1).map(|t| (if per_quant { t - t0 } else { t } as i32, ((t - t0) * kk + topk) as i32)));
                unitize(sh.ptr, &tmp, &mut units, &mut rt, &mut rk);
            }
            for &e in ord {
                let l = &lists[e];
                let (a, b) = (l.partition_point(|&i| (i as usize) < t0 * topk), l.partition_point(|&i| (i as usize) < t1 * topk));
                if a == b {
                    continue;
                }
                if slot_of[e] == 0 {
                    return Err("qwen4 cuda: a picked expert without a slot".into());
                }
                tmp.clear();
                tmp.extend(l[a..b].iter().map(|&i| {
                    let (t, k) = (i as usize / topk, i as usize % topk);
                    (if per_quant { t - t0 } else { t } as i32, ((t - t0) * kk + k) as i32)
                }));
                unitize(slot_of[e], &tmp, &mut units, &mut rt, &mut rk);
            }
            for &p in &rk {
                refs[p as usize] = p;
            }
            Ok((units, rt, rk))
        };
        // In a layer-major pass the mixer has finished. Reuse its two large planes for the activations
        // and sums; the places of the larger group live in the borrowed tail until the next layer.
        let (act, places, sums) = if io.places != 0 { (&s.sbuf, io.places, s.mix.ptr) } else { (&s.wu, s.sbuf.ptr, s.blk.ptr) };
        let launch_group = |nu: usize, rows: usize, up: u64, rtp: u64, rkp: u64, tp: (u64, u64, u64, usize), fh: u64| -> Res<()> {
            if nu > 0 && tm > 0 {
                let ap = planes(s.wg.ptr + tp.3 as u64, rows, d.inter);
                if tp.3 + ap.3 > s.wg.bytes {
                    return Err("qwen4 cuda: the quantized activations do not fit their scratch".into());
                }
                self.xf_units(tm, nu, up, (rtp, rkp), (tp.0, tp.1, tp.2), || quant(s.wu.ptr, 1, ap, rows, d.inter), (ap.0, ap.1, ap.2), (inv, alpha))?;
            } else if nu > 0 {
                self.xg_units(nu, up, (rtp, rkp), fh, (inv, alpha), (act.ptr, places))?;
            }
            Ok(())
        };
        let mut t0 = 0usize;
        let mut waited = false;
        while t0 < n {
            let t1 = (t0 + per).min(n);
            let nt = t1 - t0;
            let tp = if per_quant { planes(s.wg.ptr, nt, d.h) } else { tp_full };
            if per_quant && tm > 0 {
                quant(io.folded + (t0 * d.h * 4) as u64, 0, tp, nt, d.h)?;
            }
            let fh = if per_quant { io.folded_h + (t0 * d.h * self.es) as u64 } else { io.folded_h };
            let mut refs = vec![-1i32; nt * kk];
            let (units_a, rt_a, rk_a) = build_group(t0, t1, true, order, &mut refs)?;
            let (units_b, rt_b, rk_b) = match overlap {
                Some((ord_b, _)) => build_group(t0, t1, false, ord_b, &mut refs)?,
                None => (Vec::new(), Vec::new(), Vec::new()),
            };
            let (nu_a, rows_a) = (units_a.len() / 4, rt_a.len());
            let (nu_b, rows_b) = (units_b.len() / 4, rt_b.len());
            if rows_a * d.inter * 2 > act.bytes || rows_b * d.inter * 2 > act.bytes {
                return Err("qwen4 cuda: the grouped experts' units do not fit their scratch".into());
            }
            let mut blob = Vec::with_capacity(
                units_a.len() + rt_a.len() + rk_a.len() + 3 + units_b.len() + rt_b.len() + rk_b.len() + refs.len(),
            );
            let off_u_a = blob.len();
            blob.extend_from_slice(&units_a);
            let off_rt_a = blob.len();
            blob.extend_from_slice(&rt_a);
            let off_rk_a = blob.len();
            blob.extend_from_slice(&rk_a);
            // `xg_gu*` and `xf_gu*` read each unit as `const int4*`: align `units_b` to 16 bytes
            while !blob.len().is_multiple_of(4) {
                blob.push(0);
            }
            let off_u_b = blob.len();
            blob.extend_from_slice(&units_b);
            let off_rt_b = blob.len();
            blob.extend_from_slice(&rt_b);
            let off_rk_b = blob.len();
            blob.extend_from_slice(&rk_b);
            let off_ref = blob.len();
            blob.extend_from_slice(&refs);
            if blob.len() * 4 > s.wd.bytes {
                return Err("qwen4 cuda: the grouped experts' units do not fit their scratch".into());
            }
            // Keep queuing the next pass while the GPU processes the previous one. A whole layer's
            // maps can exceed a ring slot; a single oversized put_pin falls back to a blocking upload.
            let words = self.up.as_ref().map_or(blob.len(), |up| up.slot / 4).max(1);
            for (i, part) in blob.chunks(words).enumerate() {
                self.put_pin(s.wd.ptr + (i * words * 4) as u64, part)?;
            }
            let ptr = |wo: usize| s.wd.ptr + (wo * 4) as u64;
            launch_group(nu_a, rows_a, ptr(off_u_a), ptr(off_rt_a), ptr(off_rk_a), tp, fh)?;
            if let Some((_, dma_done)) = overlap {
                if !waited {
                    unsafe { cs::cuStreamWaitEvent(c.stream, dma_done, 0) }.result().map_err(derr)?;
                    waited = true;
                }
                launch_group(nu_b, rows_b, ptr(off_u_b), ptr(off_rt_b), ptr(off_rk_b), tp, fh)?;
            }
            // the FP4 form leaves the places in f16
            let blk_dst = io.output.sums(t0, d.h, s.blk.ptr, sums);
            let (sum, sum_per) = if tm > 0 {
                (q.exp_sumh, 4)
            } else if exp_sum4_on() && d.h.is_multiple_of(4) {
                (q.sm.exp_sum4, 4)
            } else {
                (q.sm.exp_sum, 1)
            };
            go!(c, sum, (blocks(nt * d.h / sum_per), 1), 256;
                ptr(off_ref), places, io.wts + (t0 * topk * 4) as u64, io.logits + (t0 * lw.r * 4) as u64, blk_dst,
                nt as i32, kk as i32, topk as i32, d.h as i32, lw.r as i32, lw.gcol);
            if let GroupedOutput::Inject(p_hyper, p_iw) = io.output {
                self.inject_from(p_hyper + (t0 * d.w * 4) as u64, blk_dst, p_iw + (t0 * d.hc * 4) as u64, nt)?;
            }
            t0 = t1;
        }
        self.lap(7)
    }

    /// `moe_grouped_inner` of a whole chunk with the units laid out by the card (`q4_xg_count`, `q4_xg_plan`, `q4_xg_put`)
    /// from the picks where they are: nothing comes back to the host (on an A100 it waited 0.75 ms a layer for the lists of
    /// 3,100 rows, a tenth of the prompt's time). `tbl`: the slots of the layer's experts, all of them held. `false`: the
    /// tables do not fit the scratch.
    fn moe_grouped_dev(&self, lw: &MoeW, tbl: u64, n: usize) -> Res<bool> {
        let (d, s, c, q) = (&self.d, &self.s, self.c, self.q);
        let (topk, tm) = (lw.topk, self.xf_terms(n));
        let kk = topk + lw.shared.is_some() as usize;
        let ur = if tm > 0 { XF_UR } else { 64 };
        let (rows, nsh) = (n * kk, if lw.shared.is_some() { n.div_ceil(ur) } else { 0 });
        let nu = nsh + lw.ne.min(n * topk) + n * topk / ur;
        let plane = |at: u64, rows: usize, cols: usize| -> (u64, u64, u64, u64) {
            let (cb, sb) = (rows * tm * cols / 2, (rows * tm * cols / 16).next_multiple_of(16));
            (at, at + cb as u64, at + (cb + sb) as u64, at + (cb + sb + rows * 4).next_multiple_of(256) as u64)
        };
        let x = plane(s.wg.ptr, n, d.h);
        let a = plane(x.3, rows, d.inter);
        let (units, rt) = (s.wd.ptr, s.wd.ptr + (nu * 16) as u64);
        let (rk, refs, end) = (rt + (rows * 4) as u64, rt + (rows * 8) as u64, rt + (rows * 12) as u64);
        // (the f16 form quantizes nothing and leaves its places in f32)
        if tm > 0 && a.3 > s.wg.ptr + s.wg.bytes as u64
            || end > s.wd.ptr + s.wd.bytes as u64
            || rows * d.inter * 2 > s.wu.bytes
            || rows * d.h * if tm > 0 { 2 } else { 4 } > s.sbuf.bytes
        {
            return Ok(false);
        }
        let quant = |x: u64, half: i32, p: (u64, u64, u64, u64), rows: usize, cols: usize| -> Res<()> {
            go!(c, q.xf_quant, (rows.div_ceil(4) as u32, 1), 128; x, p.0, p.1, p.2, rows as i32, cols as i32, half, tm as i32);
            Ok(())
        };
        go!(c, q.xg_count, ((n * topk).div_ceil(4096) as u32, 1), 256; s.picks.ptr, s.xg_cnt.ptr, (n * topk) as i32, lw.ne as i32);
        go!(c, q.xg_plan, (1u32, 1), 256;
            s.xg_cnt.ptr, tbl, lw.shared.as_ref().map_or(0, |b| b.ptr), units, n as i32, lw.ne as i32, ur as i32, nsh as i32, nu as i32);
        go!(c, q.xg_put, (blocks(rows), 1), 256;
            s.picks.ptr, s.xg_cnt.ptr + (lw.ne * 4) as u64, rt, rk, refs, n as i32, topk as i32, kk as i32, lw.ne as i32);
        // the activations scaled into f16 and back, as `moe_grouped_inner` does
        let (inv, alpha) = (1.0f32 / 16.0, 16.0f32);
        if tm == 0 {
            self.xg_units(nu, units, (rt, rk), s.folded_h.ptr, (inv, alpha), (s.wu.ptr, s.sbuf.ptr))?;
            let (sum, per) = if exp_sum4_on() && d.h.is_multiple_of(4) { (q.sm.exp_sum4, 4) } else { (q.sm.exp_sum, 1) };
            go!(c, sum, (blocks(n * d.h / per), 1), 256;
                refs, s.sbuf.ptr, s.wts.ptr, s.logits.ptr, s.blk.ptr, n as i32, kk as i32, topk as i32, d.h as i32, lw.r as i32, lw.gcol);
            self.lap(7)?;
            return Ok(true);
        }
        quant(s.folded.ptr, 0, x, n, d.h)?;
        self.xf_units(tm, nu, units, (rt, rk), (x.0, x.1, x.2), || quant(s.wu.ptr, 1, a, rows, d.inter), (a.0, a.1, a.2), (inv, alpha))?;
        go!(c, q.exp_sumh, (blocks(n * d.h / 4), 1), 256;
            refs, s.sbuf.ptr, s.wts.ptr, s.logits.ptr, s.blk.ptr, n as i32, kk as i32, topk as i32, d.h as i32, lw.r as i32, lw.gcol);
        self.lap(7)?;
        Ok(true)
    }

    /// The measured single-card prompt path. Keep other sizes, devices and precisions on their existing schedules.
    fn ampere_prompt(&self) -> bool {
        let d = &self.d;
        (d.h, d.inter, d.gbits) == (2048, 512, 4) && arch_num(self.c) == 86 && self.gw == Gemm::Half
            && crate::qwen4_exp::measured_default()
    }

    /// The units `up` on the f16 tensor cores: gate and up from the f16 rows `x` into `out.0`, down into the places'
    /// f32 rows in `out.1`. `maps`: a unit's rows to the inputs and to the places.
    fn xg_units(&self, nu: usize, up: u64, maps: (u64, u64), x: u64, f: (f32, f32), out: (u64, u64)) -> Res<()> {
        let (d, c, q) = (&self.d, self.c, self.q);
        let (gu, dn) = match d.gbits {
            2 => (q.xg_gu2, q.xg_dn),
            GB_NV => (q.xg_gu5, q.xg_dn5),
            GB_Q8 => (q.xg_gu8, q.xg_dn8),
            _ => (q.xg_gu4, q.xg_dn),
        };
        // the same with fewer instructions a product, for experts of 2048 x 512 (q8_2f's gate and up gain nothing: the bus is busy)
        let two = ask() && (d.h, d.inter) == (2048, 512);
        // On SM86 the wide weight reads pay on the long reduction (gate/up), not the shorter down product.
        let ampere_gu = self.ampere_prompt() && crate::qwen4_exp::measured_switch("CMF_QWEN_ASK");
        let (gu, gw) = match d.gbits {
            2 if two => (q.xg2_gu2, XG2_NW),
            4 if two || ampere_gu => (q.xg2_gu4, XG2_NW),
            GB_NV if two => (q.xg2_gu5, XG2_NW),
            _ => (gu, 4),
        };
        let (dn, dw) = match d.gbits {
            GB_NV if two => (q.xg2_dn5, XG2_NW),
            GB_Q8 if two => (q.xg2_dn8, XG2_NW),
            _ if two => (q.xg2_dn4, XG2_NW),
            _ => (dn, 4),
        };
        let wide = matches!(arch_num(c), 86 | 89);
        let sh = |w: usize| if w != XG2_NW { 0 } else if wide { XG2_SHARED_WIDE } else { XG2_SHARED };
        unsafe {
            c.launch(gu, (nu as u32, (d.inter / (16 * gw)) as u32), 32 * gw as u32, sh(gw), kargs!(up, maps.0, x, out.0, d.inter as i32, d.h as i32, f.0))?;
            c.launch(dn, (nu as u32, (d.h / (32 * dw)) as u32), 32 * dw as u32, sh(dw), kargs!(up, maps.1, out.0, out.1, d.inter as i32, d.h as i32, d.gbits as i32, f.1))
        }
    }

    /// The units `up` on the FP4 tensor cores: gate and up from the quantized inputs `x` into `wu`, `quant` (the activations
    /// into the planes `a`), down into the places' rows of `sbuf`. `maps`: a unit's rows to the inputs and to the places.
    #[allow(clippy::too_many_arguments)]
    fn xf_units(&self, tm: usize, nu: usize, up: u64, maps: (u64, u64), x: (u64, u64, u64), quant: impl Fn() -> Res<()>, a: (u64, u64, u64), f: (f32, f32)) -> Res<()> {
        let (d, s, c, q) = (&self.d, &self.s, self.c, self.q);
        let (gu, dn) = if tm == 1 { (q.xf_gu1, q.xf_dn1) } else { (q.xf_gu2, q.xf_dn2) };
        let shared = 2 * (tm * XF_UR + XF_WR) * (64 + 16);
        unsafe {
            c.launch(gu, (nu as u32, (2 * d.inter / XF_WR) as u32), 512, shared, kargs!(up, maps.0, x.0, x.1, x.2, s.wu.ptr, d.inter as i32, d.h as i32, f.0))?;
            quant()?;
            c.launch(dn, (nu as u32, (d.h / XF_WR) as u32), 512, shared, kargs!(up, maps.1, a.0, a.1, a.2, s.sbuf.ptr, d.inter as i32, d.h as i32, f.1))
        }
    }

    /// A latent layer's MoE (Edge0): the route as the base model's, D, the routed experts in their
    /// groups' latent rows, U, the shared expert. A few rows take the per-pick kernels straight from the
    /// NVFP4 slots; a chunk expands each sub-batch's experts for the batched GEMMs.
    fn moe_lat(&self, lw: &LatW, layer: &Layer, bank: &mut LatBank, li: usize, n: usize) -> Res<()> {
        let (d, s, c, q) = (&self.d, &self.s, self.c, self.q);
        let (l, g, ff, ne, topk) = (lw.l, lw.groups, lw.ff, lw.ne, lw.topk);
        let gl = g * l;
        let small = self.small(n);
        if small {
            // the router and the shared expert's gate and up read the same rows: one launch
            self.mvb(
                &[SOp::f32(lw.router.ptr, lw.r, s.logits.ptr), SOp::q8(&lw.sh[0], s.g.ptr), SOp::q8(&lw.sh[1], s.u.ptr)],
                s.folded.ptr,
                d.h,
                d.h,
                n,
            )?;
        } else {
            self.gemm_w(lw.router.ptr, lw.r, d.h, s.folded.ptr, n, s.logits.ptr, Gemm::F32)?;
        }
        let tail = if small { self.tail } else { 0.0f32 };
        self.route(s.logits.ptr, s.picks.ptr, s.wts.ptr, n, ne, lw.r, topk, tail, 0)?;
        if bank.prof.is_some() {
            let mut pk = vec![0i32; n * topk];
            unsafe { cu::memcpy_dtoh_async(&mut pk, s.picks.ptr, c.stream) }.map_err(derr)?;
            c.sync()?;
            bank.note(li, &pk, n);
        }
        self.lap(5)?;
        let half = self.hi != 0;
        let (inv, alpha) = if half { (1.0f32 / 16.0, 16.0f32) } else { (1.0f32, 1.0f32) };
        if !small && n * topk <= LAT_PICKS && lw.all {
            // a short chunk: the dense parts as GEMMs, the experts straight from their slots
            let dp = self.plane_q8(&lw.dmat)?;
            self.gemm_w(dp, gl, d.h, s.folded_h.ptr, n, s.lxl.ptr, self.gw)?;
            self.lat_picks(lw, n)?;
            let acc_g = if half {
                go!(c, q.to_wt, (blocks(n * gl), 1), 256; s.lacc.ptr, s.lacch.ptr, (n * gl) as u64, 1i32);
                s.lacch.ptr
            } else {
                s.lacc.ptr
            };
            let up = self.plane_q8(&lw.umat)?;
            self.gemm_w(up, d.h, gl, acc_g, n, s.blk.ptr, self.gw)?;
            self.lap(7)?;
            return self.lat_shared_chunk(lw, n, inv, alpha);
        }
        if small {
            // D for the groups picked, the picks' gate/up and down straight from their slots, the groups'
            // sums, U over the groups picked (each matrix read once for every row of the round)
            // `CMF_QWEN_LAT_T=1`: where a window's expert stage goes (a wait after each part; the sums at exit)
            let lt = lat_t();
            let mut t0 = Instant::now();
            let mut tick = |i: usize| -> Res<()> {
                if lt {
                    c.sync()?;
                    LAT_T[i].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    t0 = Instant::now();
                }
                Ok(())
            };
            tick(5)?;
            go!(c, q.lat_gmask, (1u32, 1), 32; s.picks.ptr, lw.labels.ptr, s.lmask.ptr, n as i32, topk as i32);
            self.lat_mv(&lw.dmat, s.folded.ptr, d.h, s.lxl.ptr, gl, n, l, 0, 1280)?;
            tick(0)?;
            if lw.all {
                self.lat_picks(lw, n)?;
            } else {
                self.lat_picks_host(lw, layer, bank, n)?;
            }
            tick(1)?;
            self.lat_mv(&lw.umat, s.lacc.ptr, gl, s.lpart.ptr, d.h, n, l, 1, l / 2)?;
            tick(2)?;
            go!(c, q.lat_red, (blocks(n * d.h), 1), 256; s.lpart.ptr, s.lmask.ptr, s.blk.ptr, d.h as i32, d.h as i32, n as i32, g as i32);
            tick(3)?;
            if lt {
                let k = LAT_T[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if k.is_multiple_of(4800) {
                    let v: Vec<f64> = LAT_T.iter().map(|x| x.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e3 / k as f64).collect();
                    eprintln!(
                        "qwen4 cuda: a layer's latent experts in a window of {n} rows, µs: D {:.0}, picks {:.0}, U {:.0}, sum {:.0} (the router and the shared gate/up before them {:.0}); l {l}, groups {g}, ff {ff}, top {topk}, D {}x{}, U {}x{}",
                        v[0], v[1], v[2], v[3], v[5], gl, d.h, d.h, gl
                    );
                }
            }
            self.lap(7)?;
            // the shared expert at full width (its gate and up came with the router)
            go!(c, q.act, (blocks(n * ff), 1), 256; s.g.ptr, s.u.ptr, s.ah.ptr, (n * ff) as u64, 0i32, 0i32, 1.0f32);
            self.mvb(&[SOp::q8(&lw.sh[2], s.d.ptr)], s.ah.ptr, ff, ff, n)?;
            go!(c, q.shared_add, (blocks(n * d.h), 1), 256; s.blk.ptr, s.d.ptr, s.logits.ptr, n as i32, d.h as i32, lw.r as i32, lw.gcol);
            return self.lap(8);
        }
        // D over the chunk, its GEMM-typed copy for the gathers
        let dp = self.plane_q8(&lw.dmat)?;
        self.gemm_w(dp, gl, d.h, s.folded_h.ptr, n, s.lxl.ptr, self.gw)?;
        let xl_g = if half {
            go!(c, q.to_wt, (blocks(n * gl), 1), 256; s.lxl.ptr, s.lxlh.ptr, (n * gl) as u64, 1i32);
            s.lxlh.ptr
        } else {
            s.lxl.ptr
        };
        let mut picks = vec![0i32; n * topk];
        unsafe { cu::memcpy_dtoh_async(&mut picks, s.picks.ptr, c.stream) }.map_err(derr)?;
        c.sync()?;
        let mut lists: Vec<Vec<u32>> = vec![Vec::new(); ne];
        for (i, &e) in picks.iter().enumerate() {
            if e >= 0 && (e as usize) < ne {
                lists[e as usize].push(i as u32);
            }
        }
        if half && (lw.all || bank.dstage.is_some()) && lat_fused() && ff.is_multiple_of(64) && l.is_multiple_of(64) {
            // the rows in expert order, a unit per 64 of an expert's rows
            let (mut rt, mut rk) = (Vec::with_capacity(n * topk), Vec::with_capacity(n * topk));
            let mut exps: Vec<(usize, usize, usize)> = Vec::new();
            for (e, lst) in lists.iter().enumerate() {
                if lst.is_empty() {
                    continue;
                }
                exps.push((e, rt.len(), lst.len()));
                for &entry in lst {
                    rt.push((entry as usize / topk) as i32 * g as i32 + lw.labels_host[e]);
                    rk.push(entry as i32);
                }
            }
            self.put(s.lrt.ptr, &rt)?;
            self.put(s.lrk.ptr, &rk)?;
            // one launch with every expert in the bank; otherwise batches, each with up to LAT_STAGE experts
            // carried up from the host into the staging slots
            let cap = bank.dstage.as_ref().map_or(0, |b| b.bytes / bank.slot);
            let mut i = 0usize;
            while i < exps.len() {
                let mut units: Vec<i32> = Vec::new();
                let mut up: Vec<(usize, usize)> = Vec::new();
                while i < exps.len() {
                    let (e, off0, len) = exps[i];
                    let mut slot = lw.tbl_host[e];
                    if slot == 0 {
                        if up.len() >= cap {
                            break;
                        }
                        let ds = bank.dstage.as_ref().ok_or("qwen4 cuda: a latent expert outside the bank and no staging")?;
                        slot = ds.ptr + (up.len() * bank.slot) as u64;
                        up.push((e, up.len()));
                    }
                    for t0 in (0..len).step_by(64) {
                        units.extend([slot as u32 as i32, (slot >> 32) as u32 as i32, (off0 + t0) as i32, (len - t0).min(64) as i32]);
                    }
                    i += 1;
                }
                if units.is_empty() {
                    return Err("qwen4 cuda: a latent prompt batch without staging room".into());
                }
                if !up.is_empty() {
                    self.lat_stage(layer, bank, &up)?;
                }
                let nu = units.len() / 4;
                self.put(s.lunits.ptr, &units)?;
                unsafe { c.launch(q.lat_ggu, (nu as u32, (ff / 64) as u32), 128, 0, kargs!(s.lunits.ptr, s.lrt.ptr, xl_g, s.lah.ptr, ff as i32, l as i32)) }?;
                unsafe { c.launch(q.lat_gdn, (nu as u32, (l / 64) as u32), 128, 0, kargs!(s.lunits.ptr, s.lrk.ptr, s.lah.ptr, s.lyc.ptr, ff as i32, l as i32)) }?;
            }
            go!(c, q.lat_sum, (blocks(n * gl), 1), 256; s.picks.ptr, lw.labels.ptr, s.wts.ptr, s.lyc.ptr, s.lacc.ptr, n as i32, g as i32, l as i32, topk as i32);
            go!(c, q.to_wt, (blocks(n * gl), 1), 256; s.lacc.ptr, s.lacch.ptr, (n * gl) as u64, 1i32);
            let up = self.plane_q8(&lw.umat)?;
            self.gemm_w(up, d.h, gl, s.lacch.ptr, n, s.blk.ptr, self.gw)?;
            self.lap(7)?;
            let _ = li;
            return self.lat_shared_chunk(lw, n, inv, alpha);
        }
        let mut order: Vec<usize> = (0..ne).filter(|&e| !lists[e].is_empty()).collect();
        order.sort_by(|&x, &y| lists[y].len().cmp(&lists[x].len()).then(x.cmp(&y)));
        let mut i = 0usize;
        while i < order.len() {
            let ne_max = lists[order[i]].len();
            if ne_max > self.xr {
                return Err("qwen4 cuda: a latent expert with more rows than the sub-batch".into());
            }
            let mut b = 1usize;
            while i + b < order.len() && b < self.xb && (b + 1) * ne_max <= self.xr {
                if b >= 8 && lists[order[i + b]].len() * 2 < ne_max {
                    break;
                }
                b += 1;
            }
            let rows = b * ne_max;
            let mut slots = vec![0u64; b];
            let mut rowtok = vec![-1i32; rows];
            let mut rowpick = vec![-1i32; rows];
            // the sub-batch's GEMM alphas (the mean globals) and each expert's factor against them
            let (mut ag, mut au, mut ad) = (0f32, 0f32, 0f32);
            for j in 0..b {
                let gl3 = lw.glob[order[i + j]];
                (ag, au, ad) = (ag + gl3[0].abs(), au + gl3[1].abs(), ad + gl3[2].abs());
            }
            let nb = b as f32;
            let (ag, au, ad) = ((ag / nb).max(1e-30), (au / nb).max(1e-30), (ad / nb).max(1e-30));
            let mut f = vec![0f32; 3 * b];
            // the sub-batch's experts outside the bank: their staging slots, then one upload
            let mut up: Vec<(usize, usize)> = Vec::new();
            for j in 0..b {
                let e = order[i + j];
                slots[j] = lw.tbl_host[e];
                if slots[j] == 0 {
                    let ds = bank.dstage.as_ref().ok_or("qwen4 cuda: a latent expert outside the bank and no staging")?;
                    slots[j] = ds.ptr + (up.len() * bank.slot) as u64;
                    up.push((e, up.len()));
                }
                let gl3 = lw.glob[e];
                f[2 * j] = gl3[0] / ag;
                f[2 * j + 1] = gl3[1] / au;
                f[2 * b + j] = gl3[2] / ad;
                let grp = lw.labels_host[e];
                for (r, &entry) in lists[e].iter().enumerate() {
                    rowtok[j * ne_max + r] = (entry as usize / topk) as i32 * g as i32 + grp;
                    rowpick[j * ne_max + r] = entry as i32;
                }
            }
            if !up.is_empty() {
                self.lat_stage(layer, bank, &up)?;
            }
            self.put(s.slots.ptr, &slots)?;
            self.put(s.rowtok.ptr, &rowtok)?;
            self.put(s.lrp.ptr, &rowpick)?;
            self.put(s.lf.ptr, &f)?;
            go!(c, q.lat_expand, (blocks(ff * l / 8), (3 * b) as u32), 256;
                s.slots.ptr, s.wg.ptr, s.wu.ptr, s.wd.ptr, ff as i32, l as i32, self.hi);
            go!(c, q.gather, (blocks(rows * l), 1), 256; xl_g, s.rowtok.ptr, s.xg.ptr, rows as i32, l as i32, self.hi);
            let (gs, xs, as_, ds) = (ff * l, ne_max * l, ne_max * ff, ne_max * l);
            unsafe {
                if half {
                    gemm_batched_half(c, true, ff, ne_max, l, ag, s.wg.ptr, l, gs, s.xg.ptr, l, xs, s.g.ptr, ff, as_, b)?;
                    gemm_batched_half(c, true, ff, ne_max, l, au, s.wu.ptr, l, gs, s.xg.ptr, l, xs, s.u.ptr, ff, as_, b)?;
                } else {
                    c.gemm_batched(true, ff, ne_max, l, ag, s.wg.ptr, l, gs, s.xg.ptr, l, xs, s.g.ptr, ff, as_, b, self.gw)?;
                    c.gemm_batched(true, ff, ne_max, l, au, s.wu.ptr, l, gs, s.xg.ptr, l, xs, s.u.ptr, ff, as_, b, self.gw)?;
                }
            }
            go!(c, q.lat_act, (blocks(rows * ff), 1), 256; s.g.ptr, s.u.ptr, s.ah.ptr, s.lf.ptr, rows as i32, ne_max as i32, ff as i32, self.hi, self.hi, inv);
            unsafe {
                if half {
                    gemm_batched_half(c, true, l, ne_max, ff, alpha * ad, s.wd.ptr, ff, gs, s.ah.ptr, ff, as_, s.d.ptr, l, ds, b)?;
                } else {
                    c.gemm_batched(true, l, ne_max, ff, alpha * ad, s.wd.ptr, ff, gs, s.ah.ptr, ff, as_, s.d.ptr, l, ds, b, self.gw)?;
                }
            }
            go!(c, q.lat_put, (blocks(rows * l), 1), 256;
                s.d.ptr, s.lrp.ptr, s.lf.ptr + (2 * b * 4) as u64, s.lyc.ptr, rows as i32, l as i32, ne_max as i32, self.hi);
            i += b;
        }
        // the groups' sums over every pick of the chunk, in pick order
        go!(c, q.lat_sum, (blocks(n * gl), 1), 256; s.picks.ptr, lw.labels.ptr, s.wts.ptr, s.lyc.ptr, s.lacc.ptr, n as i32, g as i32, l as i32, topk as i32);
        // U over the groups' sums
        let acc_g = if half {
            go!(c, q.to_wt, (blocks(n * gl), 1), 256; s.lacc.ptr, s.lacch.ptr, (n * gl) as u64, 1i32);
            s.lacch.ptr
        } else {
            s.lacc.ptr
        };
        let up = self.plane_q8(&lw.umat)?;
        self.gemm_w(up, d.h, gl, acc_g, n, s.blk.ptr, self.gw)?;
        self.lap(7)?;
        let _ = li;
        self.lat_shared_chunk(lw, n, inv, alpha)
    }

    /// `y [n][rows]` = W x over the groups the round picked (`q4_lat_mv`), W q8_2f.
    #[allow(clippy::too_many_arguments)]
    fn lat_mv(&self, w: &DevMat, x: u64, xs: usize, y: u64, ys: usize, n: usize, glen: usize, mode: i32, ch: usize) -> Res<()> {
        let (c, q, s) = (self.c, self.q, &self.s);
        if lat_mv2() && (1..=8).contains(&n) && lat_mv2_i8(c) {
            // the V100 int8 form: the whole span in one chunk where its staging fits 48 KB, else the widest
            // divisor that does
            let span = if mode == 1 { glen } else { w.cols };
            let one_chunk = n * 2 * span <= 48 << 10 && span.is_multiple_of(16);
            let (ch2, rb) = if one_chunk {
                let rb = [64usize, 32, 16].into_iter().find(|&b| mode != 0 || glen.is_multiple_of(b)).unwrap_or(16);
                (span, rb)
            } else {
                let cw = (1..=span / 16)
                    .map(|k| span / k)
                    .find(|&cw| span.is_multiple_of(cw) && cw.is_multiple_of(16) && n * 2 * cw <= 48 << 10)
                    .unwrap_or(16);
                (cw, 8 * def_value("LAT_MV2_RPW").unwrap_or(2))
            };
            if (mode == 0 && !glen.is_multiple_of(rb)) || !w.cols.is_multiple_of(16) {
                return Err(format!("qwen4 cuda: latent matvec shape {}x{} group {glen}", w.rows, w.cols));
            }
            let gy = if mode == 1 { (w.cols / glen) as u32 } else { 1 };
            unsafe {
                c.launch(
                    q.lat_mv2i,
                    (w.rows.div_ceil(rb) as u32, gy),
                    256,
                    n * (ch2 / 16) * 8 * 4,
                    kargs!(w.w.ptr, w.aux0(), w.aux1(), x, xs as i32, y, ys as i32, w.rows as i32, w.cols as i32, n as i32, glen as i32, s.lmask.ptr, mode, ch2 as i32, rb as i32),
                )
            }?;
            let _ = ch;
            return Ok(());
        }
        if lat_mv2() && (1..=8).contains(&n) {
            // the chunk: the widest divisor of the columns (of a group in mode 1) whose staging fits 48 KB
            let span = if mode == 1 { glen } else { w.cols };
            let ch2 = (1..=span / 16)
                .map(|k| span / k)
                .find(|&cw| span.is_multiple_of(cw) && cw.is_multiple_of(16) && n * 5 * cw <= 48 << 10)
                .unwrap_or(16);
            let rb = 8 * def_value("LAT_MV2_RPW").unwrap_or(2);
            if (mode == 0 && !glen.is_multiple_of(rb)) || !w.cols.is_multiple_of(16) {
                return Err(format!("qwen4 cuda: latent matvec shape {}x{} group {glen}", w.rows, w.cols));
            }
            let gy = if mode == 1 { (w.cols / glen) as u32 } else { 1 };
            unsafe {
                c.launch(
                    q.lat_mv2,
                    (w.rows.div_ceil(rb) as u32, gy),
                    256,
                    n * (ch2 / 16) * 20 * 4,
                    kargs!(w.w.ptr, w.aux0(), w.aux1(), x, xs as i32, y, ys as i32, w.rows as i32, w.cols as i32, n as i32, glen as i32, s.lmask.ptr, mode, ch2 as i32),
                )
            }?;
            let _ = ch;
            return Ok(());
        }
        let rb = lat_mv_rb();
        if n > 8 || !w.cols.is_multiple_of(ch) || !ch.is_multiple_of(16) || (mode == 1 && !glen.is_multiple_of(ch)) || (mode == 0 && !glen.is_multiple_of(rb)) {
            return Err(format!("qwen4 cuda: latent matvec shape {}x{} chunk {ch} group {glen}", w.rows, w.cols));
        }
        // mode 1: one row of blocks per group of columns
        let gy = if mode == 1 { (w.cols / glen) as u32 } else { 1 };
        unsafe {
            c.launch(
                q.lat_mv,
                (w.rows.div_ceil(rb) as u32, gy),
                256,
                n * 16 * ((ch / 16) | 1) * 4,
                kargs!(w.w.ptr, w.aux0(), w.aux1(), x, xs as i32, y, ys as i32, w.rows as i32, w.cols as i32, n as i32, glen as i32, s.lmask.ptr, mode, ch as i32),
            )
        }?;
        Ok(())
    }

    /// The routed experts of `n` rows straight from their NVFP4 slots: every pick's gate/up and
    /// down, then the groups' sums into `lacc`.
    fn lat_picks(&self, lw: &LatW, n: usize) -> Res<()> {
        let (s, c, q) = (&self.s, self.c, self.q);
        let (l, g, ff, topk) = (lw.l, lw.groups, lw.ff, lw.topk);
        let routes = n * topk;
        self.lat_gu_dn(s.picks.ptr, lw.labels.ptr, lw.tbl.ptr, s.lxl.ptr, s.lact.ptr, s.ly.ptr, ff, l, g, topk, routes)?;
        go!(c, q.lat_sum, (blocks(n * g * l), 1), 256; s.picks.ptr, lw.labels.ptr, s.wts.ptr, s.ly.ptr, s.lacc.ptr, n as i32, g as i32, l as i32, topk as i32);
        Ok(())
    }

    /// `lat_picks` with part of the layer's experts outside the bank: the picks and the latent rows come
    /// down, the card runs the bank's picks while the host's cores compute the others, whose rows then go
    /// up to their picks' places before the groups' sums.
    fn lat_picks_host(&self, lw: &LatW, layer: &Layer, bank: &mut LatBank, n: usize) -> Res<()> {
        let (s, c, q) = (&self.s, self.c, self.q);
        let (l, g, ff, topk) = (lw.l, lw.groups, lw.ff, lw.topk);
        let (routes, gl) = (n * topk, g * l);
        let t0 = Instant::now();
        // the rows' block keeps room behind them for the picks' places and their unit factors
        let (pp, xp, rp) = bank.host.parts(routes, n * gl, routes * l + 2 * routes, || c.sync())?;
        // SAFETY: the scratch lives as long as the bank and only this call uses it; the uploads of the
        // layer before ended by the wait below, ahead of any write here
        let (pk, xs, rows) = unsafe {
            (
                std::slice::from_raw_parts_mut(pp, routes),
                std::slice::from_raw_parts_mut(xp, n * gl),
                std::slice::from_raw_parts_mut(rp, routes * l + 2 * routes),
            )
        };
        unsafe { cu::memcpy_dtoh_async(&mut *pk, s.picks.ptr, c.stream) }.map_err(derr)?;
        unsafe { cu::memcpy_dtoh_async(&mut *xs, s.lxl.ptr, c.stream) }.map_err(derr)?;
        wait_stream(c)?;
        let t1 = Instant::now();
        // the bank's picks on the card (the kernels pass over the others)
        self.lat_gu_dn(s.picks.ptr, lw.labels.ptr, lw.tbl.ptr, s.lxl.ptr, s.lact.ptr, s.ly.ptr, ff, l, g, topk, routes)?;
        // the host's picks, expert by expert in order of first pick
        let mut miss: Vec<(usize, usize)> = Vec::new();
        for (r, &e) in pk.iter().enumerate() {
            if e >= 0 && (e as usize) < lw.ne {
                if lw.tbl_host[e as usize] == 0 {
                    miss.push((e as usize, r));
                } else {
                    bank.hits += 1;
                }
            }
        }
        if !miss.is_empty() {
            miss.sort_by_key(|&(e, _)| e);
            let mut experts: Vec<(&QTensor, &QTensor, &QTensor)> = Vec::new();
            let mut groups: Vec<Vec<usize>> = Vec::new();
            let mut xin = vec![0f32; miss.len() * l];
            let mut last = usize::MAX;
            for (p, &(e, r)) in miss.iter().enumerate() {
                if e != last {
                    let x = &layer.moe.experts[e];
                    experts.push((&x.gate_proj, &x.up_proj, &x.down_proj));
                    groups.push(Vec::new());
                    last = e;
                }
                groups.last_mut().unwrap().push(p);
                let at = (r / topk) * gl + lw.labels_host[e] as usize * l;
                xin[p * l..(p + 1) * l].copy_from_slice(&xs[at..at + l]);
            }
            let m = miss.len();
            let (out, tail) = rows.split_at_mut(m * l);
            if !QTensor::nvfp4_latent_rows(&experts, &groups, &xin, out, Some(cpu_pool())) {
                return Err("qwen4 cuda: the host's latent experts are not nvfp4".into());
            }
            for (p, &(_, r)) in miss.iter().enumerate() {
                tail[p] = f32::from_bits(r as u32);
                tail[m + p] = 1.0;
            }
            self.put(s.lyc.ptr, &*out)?;
            self.put(s.lrp.ptr, &tail[..m])?;
            self.put(s.lf.ptr, &tail[m..2 * m])?;
            go!(c, q.lat_put, (blocks(m * l), 1), 256; s.lyc.ptr, s.lrp.ptr, s.lf.ptr, s.ly.ptr, m as i32, l as i32, 1i32, 0i32);
            bank.miss += m as u64;
        }
        bank.wait_ms += (t1 - t0).as_secs_f64() * 1e3;
        bank.host_ms += t1.elapsed().as_secs_f64() * 1e3;
        go!(c, q.lat_sum, (blocks(n * g * l), 1), 256; s.picks.ptr, lw.labels.ptr, s.wts.ptr, s.ly.ptr, s.lacc.ptr, n as i32, g as i32, l as i32, topk as i32);
        Ok(())
    }

    /// The experts `up` (expert, staging slot) of a prompt sub-batch, outside the bank: their file bytes
    /// into a pinned block (the one whose last upload has landed) on the host's cores, then one upload to the
    /// staging slots ahead of the sub-batch's expansion.
    fn lat_stage(&self, layer: &Layer, bank: &mut LatBank, up: &[(usize, usize)]) -> Res<()> {
        let c = self.c;
        let t0 = Instant::now();
        let f = bank.flip;
        bank.flip ^= 1;
        unsafe { cu::event::synchronize(bank.ev[f]) }.map_err(derr)?;
        let pin = &bank.pstage[f];
        let (slot, pg) = (bank.slot, bank.pg);
        if up.len() * slot > pin.len {
            return Err("qwen4 cuda: a latent sub-batch larger than its staging".into());
        }
        let pad = |n: usize| n.div_ceil(16) * 16;
        let base = pin.ptr as usize;
        // the payloads' places in the mapped file (the layer itself does not cross threads)
        let mut src: Vec<(usize, [(usize, usize); 3])> = Vec::with_capacity(up.len());
        for &(e, k) in up {
            let x = &layer.moe.experts[e];
            let mut parts = [(0usize, 0usize); 3];
            for (m, t) in [&x.gate_proj, &x.up_proj, &x.down_proj].into_iter().enumerate() {
                let b = t.mapped_bytes().ok_or("qwen4 cuda: a latent expert without file bytes")?;
                parts[m] = (b.as_ptr() as usize, b.len());
            }
            src.push((k, parts));
        }
        cpu_pool().run_rows(src.len(), &|a, b| {
            for &(k, parts) in &src[a..b] {
                for (m, (at, len)) in parts.into_iter().enumerate() {
                    // SAFETY: slot k of the pinned block is this worker's alone and holds the payload; the
                    // source lies in the model's mapping, alive for the layer's lifetime
                    unsafe { std::ptr::copy_nonoverlapping(at as *const u8, (base + k * slot + m * pad(pg)) as *mut u8, len) };
                }
            }
        });
        let ds = bank.dstage.as_ref().ok_or("qwen4 cuda: no latent staging")?;
        // SAFETY: the block stays put until the event below says the upload has landed
        let src = unsafe { std::slice::from_raw_parts(pin.ptr as *const u8, up.len() * slot) };
        unsafe { cu::memcpy_htod_async(ds.ptr, src, c.stream) }.map_err(derr)?;
        unsafe { cu::event::record(bank.ev[f], c.stream) }.map_err(derr)?;
        bank.staged += up.len() as u64;
        bank.stage_ms += t0.elapsed().as_secs_f64() * 1e3;
        let _ = bank.pd;
        Ok(())
    }

    /// The shared expert of a chunk: one GEMM per projection over all tokens, gated into `blk`.
    fn lat_shared_chunk(&self, lw: &LatW, n: usize, inv: f32, alpha: f32) -> Res<()> {
        let (d, s, c, q) = (&self.d, &self.s, self.c, self.q);
        let ff = lw.ff;
        let sg = self.plane_q8(&lw.sh[0])?;
        self.gemm_w(sg, ff, d.h, s.folded_h.ptr, n, s.g.ptr, self.gw)?;
        let su = self.plane_q8(&lw.sh[1])?;
        self.gemm_w(su, ff, d.h, s.folded_h.ptr, n, s.u.ptr, self.gw)?;
        go!(c, q.act, (blocks(n * ff), 1), 256; s.g.ptr, s.u.ptr, s.ah.ptr, (n * ff) as u64, 0i32, self.hi, inv);
        let sd = self.plane_q8(&lw.sh[2])?;
        unsafe { c.gemm(true, false, d.h, n, ff, alpha, sd, ff, s.ah.ptr, ff, 0.0, s.d.ptr, d.h, self.gw) }?;
        go!(c, q.shared_add, (blocks(n * d.h), 1), 256; s.blk.ptr, s.d.ptr, s.logits.ptr, n as i32, d.h as i32, lw.r as i32, lw.gcol);
        self.lap(8)
    }

    /// Tube `t` (a hot expert's gate, up and down at eight bits) as dense planes in the batched path's
    /// expert scratch, at the place of expert `j` of the sub-batch.
    fn expand_tube(&self, t: usize, j: usize) -> Res<()> {
        let (d, s, c, q) = (&self.d, &self.s, self.c, self.q);
        let w = &self.tube_host[t * 9..t * 9 + 9];
        let plane = (j * d.inter * d.h * self.es) as u64;
        for (m, dst) in [s.wg.ptr, s.wu.ptr, s.wd.ptr].into_iter().enumerate() {
            let (rows, cols) = if m == 2 { (d.h, d.inter) } else { (d.inter, d.h) };
            go!(c, q.expand_q8, (blocks(rows * cols / 4), 1), 256; w[3 * m], w[3 * m + 1], w[3 * m + 2], dst + plane, rows as i32, cols as i32, self.hi);
        }
        Ok(())
    }

    /// Whether the lean path is taken now.
    fn lean_on(&self) -> bool {
        match self.lean_mode {
            0 => false,
            1 => true,
            _ => self.lean_flip.load(std::sync::atomic::Ordering::Relaxed),
        }
    }

    /// Keep the final hyper state of row `row` for the MTP head, taken at `pos` tokens.
    fn keep_r(&self, m: &mut MtpW, row: usize, pos: usize) -> Res<()> {
        let (d, s, c) = (&self.d, &self.s, self.c);
        unsafe { cu::memcpy_dtod_async(m.r_last.ptr, s.hyper.ptr + (row * d.w * 4) as u64, d.w * 4, c.stream) }.map_err(derr)?;
        m.r_pos = Some(pos);
        Ok(())
    }

    /// After a pass of `rows` rows at `pos0` that stand (a prompt chunk, a decode step, the settled part of a
    /// window): keep the final state of its last row for the MTP head (`keep_r`), and with `fill` (`mtp_fill`) write
    /// the head's cache entries of the positions the pass completes, as the reference drafter's pass over the
    /// target's tokens does. The entry of position `i` pairs the main model's final state of row `i` with the
    /// embedding of token `i + 1` and sits at position `i`; `hyper` and `emb` hold the pass's rows, so rows
    /// `0..rows - 1` have both. The last row's partner is the token sampled after the pass: the next round's first
    /// cell writes that entry (or the next pass, here). The position before the pass is written too when nothing
    /// wrote it yet (`filled`): with `r_last`, the state the pass before kept, and the pass's first token (the next
    /// chunk of a prompt, a decode step after one without a round, a window of copied drafts). A window's rows past
    /// `rows` were refused: their entries stay to be written over, as the main model's attention rows do, and the
    /// rows that stand replace the entries the chained cells wrote at their positions.
    /// One batched pass over those positions: the head's input as a cell builds it (`e = fc_e(rms(embed))`, `h =
    /// fc_h(rms(R))` per stream, `R' = h + e`), its attention mix and the cache rows (`qsa_kv`); none of its queries,
    /// experts or vocabulary head. It reads the main model's final rows and writes the head's cache and scratch the
    /// next pass writes before it reads, so the main model's results do not change. Returns the bytes the head's
    /// cache grew by.
    fn mtp_keep(&self, m: &mut MtpW, pos0: usize, rows: usize, fill: bool) -> Res<u64> {
        let (d, s, c, q) = (&self.d, &self.s, self.c, self.q);
        // the positions start..end; `lead`: the one before the pass is among them
        let end = pos0 + rows - 1;
        let lead = usize::from(m.filled < pos0 && pos0 > 0 && m.r_pos == Some(pos0));
        let start = pos0 - lead;
        let n = end - start;
        if !fill || n == 0 {
            self.keep_r(m, rows - 1, pos0 + rows)?;
            if fill {
                m.filled = m.filled.max(end);
            }
            return Ok(0);
        }
        // a pass past the small path's rows takes the projections as GEMMs on the GEMM-typed copies
        let big = !self.small(n);
        let es = self.es;
        // rms(R) (1 + w_h) of the main model's states, `r_last` first when the position before the pass is filled
        let rn_h = |row: usize| if big { s.normed_h.ptr + (row * d.w * es) as u64 } else { 0u64 };
        if lead == 1 {
            go!(c, q.grms, (1u32, 1), 256; m.r_last.ptr, m.hnorm.ptr, s.normed.ptr, rn_h(0), d.w as i32, 1i32, d.eps, self.hi);
        }
        if n > lead {
            go!(c, q.grms, ((n - lead) as u32, 1), 256;
                s.hyper.ptr, m.hnorm.ptr, s.normed.ptr + (lead * d.w * 4) as u64, rn_h(lead), d.w as i32, 1i32, d.eps, self.hi);
        }
        // both read, the last row's state is kept before the head's input takes `hyper`
        self.keep_r(m, rows - 1, pos0 + rows)?;
        // rms(embed) (1 + w_e) of the tokens after those states: the pass's rows from `1 - lead` on
        let en_h = if big { s.folded_h.ptr } else { 0u64 };
        go!(c, q.grms, (n as u32, 1), 256;
            s.emb.ptr + ((1 - lead) * d.h * 4) as u64, m.enorm.ptr, s.folded.ptr, en_h, d.h as i32, 1i32, d.eps, self.hi);
        self.mtp_fc(&m.fc_e, s.folded.ptr, s.folded_h.ptr, n, s.blk.ptr, big)?;
        self.mtp_fc(&m.fc_h, s.normed.ptr, s.normed_h.ptr, n * d.hc, s.mix.ptr, big)?;
        go!(c, q.mtp_fuse, (blocks(n * d.w), 1), 256; s.mix.ptr, s.blk.ptr, s.hyper.ptr, d.h as i32, d.hc as i32, n as i32);
        self.hc_mix(&m.lw.attn, s.hyper.ptr, n)?;
        let grown = match &mut m.lw.mix {
            Mix::Qsa(a) => self.qsa_kv(a, start, n)?,
            Mix::Gdn(_) => 0,
        };
        m.filled = m.filled.max(end);
        Ok(grown)
    }

    /// `y [rows][h]` = one of the MTP head's input projections (h x h, in its file form) of `rows` rows `x`: the small
    /// path's matvec, or with `big` a GEMM on the expanded plane from `xh`, the GEMM-typed copy of `x`.
    fn mtp_fc(&self, w: &DevMat, x: u64, xh: u64, rows: usize, y: u64, big: bool) -> Res<()> {
        if big && let Some(p) = self.plane_mat(w)? {
            return self.gemm_w(p, w.rows, w.cols, xh, rows, y, self.gw);
        }
        self.mvb(&[SOp::mat(w, y)], x, w.cols, w.cols, rows)
    }

    /// A projection in its file form (q8_2f, kind 7, or q4tp, kind 13) expanded into the one scratch plane, as `plane`
    /// expands a `DW`; None when the plane is smaller than the matrix or the form is another.
    fn plane_mat(&self, m: &DevMat) -> Res<Option<u64>> {
        if m.rows * m.cols * self.es > self.s.wq.bytes {
            return Ok(None);
        }
        match m.kind {
            7 => self.plane_q8(m).map(Some),
            13 => {
                go!(self.c, self.q.expand_q4t, (blocks(m.rows * m.cols / 8), 1), 256;
                    m.w.ptr, m.aux0(), m.aux1(), self.s.wq.ptr, m.rows as i32, m.cols as i32, self.hi);
                Ok(Some(self.s.wq.ptr))
            }
            _ => Ok(None),
        }
    }

    /// The logits of the chunk's last token (`pin`: the page-locked buffer they come back through).
    fn head(&self, head: &Hc, lm: &DevMat, n: usize, logits: &mut Vec<f32>, pin: Option<&Pinned>) -> Res<()> {
        let (d, s) = (&self.d, &self.s);
        // the head's mix has no inject rows: nothing is written to `iw`
        self.hc_mix(head, s.hyper.ptr + ((n - 1) * d.w * 4) as u64, 1)?;
        if lm.kind == 7 && self.small && head_mvb() {
            // the small path's matvec in f32, as `head_rows_v` (the verify windows) runs it: the row scale goes on
            // after the warp's sum rather than on each lane's part (`CMF_QWEN_HEAD_MVB=0`: `mv_multi`)
            self.mvb_x(&[SOp::q8(lm, s.out.ptr)], s.folded.ptr, d.h, d.h, 1, true)?;
        } else {
            self.head_mv(lm, s.folded.ptr, 0)?;
        }
        self.logits_out(s.out.ptr, logits, pin)
    }

    /// `mv_multi` of the vocabulary head on the input row `x` into row `r` of `s.out`, by the job built at load
    /// (`head_jobs`), or by one made now on a card without them.
    fn head_mv(&self, lm: &DevMat, x: u64, r: usize) -> Res<()> {
        let c = self.c;
        let (nullp, no_act, cols_i, eps) = (0u64, -1i32, lm.cols as i32, 0f32);
        let blk = lm.rows.div_ceil(rows_per_block(lm.rows)) as u32;
        let (jp, made) = if self.head_jobs != 0 && r < SMALL_ROWS {
            (self.head_jobs + (r * std::mem::size_of::<MvJob>()) as u64, None)
        } else {
            let (mut jobs, mut b) = (Vec::new(), 0u32);
            push_job(&mut jobs, &mut b, lm, self.s.out.ptr + (r * self.d.vocab * 4) as u64, 0);
            let jb = Buf::from_slice(&jobs)?;
            (jb.ptr, Some(jb))
        };
        unsafe { c.launch(c.f.mv_multi, (blk, 1), 256, mv_shared_bytes(lm.cols), kargs!(jp, 1i32, x, nullp, no_act, nullp, eps, 0i32, cols_i)) }?;
        if made.is_some() {
            // a job made now is freed on return: its launch has to be through first
            c.sync()?;
        }
        Ok(())
    }

    fn argmax_into(&self, rows_ptr: u64, dst_id_ptr: u64, rows: usize, vp: usize) -> Res<()> {
        let (s, c, q) = (&self.s, self.c, self.q);
        const PARTS: usize = 64;
        if fast_argmax_on() && vp >= 4096 && rows * PARTS * 8 <= s.sbuf.bytes {
            let pval = s.sbuf.ptr;
            let pidx = s.sbuf.ptr + (rows * PARTS * 4) as u64;
            go!(c, q.argmax_p, (PARTS as u32, rows as u32), 256; rows_ptr, pval, pidx, vp as i32, PARTS as i32);
            go!(c, q.argmax_m, (rows as u32, 1), PARTS as u32; pval, pidx, dst_id_ptr, PARTS as i32);
        } else {
            go!(c, q.argmax, (rows as u32, 1), 1024; rows_ptr, dst_id_ptr, vp as i32);
        }
        Ok(())
    }

    /// The window's first `n` rows of logits as their draws see them, and the most likely token of each: `s.out` and `s.ids`,
    /// or the copies with the penalties of `of` on (a conversation's first row, its rows, its penalties).
    fn rows_drawn(&self, rt: &mut RowsTop, n: usize, of: &[(usize, usize, Option<&Penalty>)]) -> Res<(u64, u64)> {
        let (s, c, v) = (&self.s, self.c, self.d.vocab);
        if of.iter().all(|o| o.2.is_none()) {
            return Ok((s.out.ptr, s.ids.ptr));
        }
        let (words, line) = (v.div_ceil(32), 12);
        if rt.pen.is_none() {
            let b = |bytes: usize| Buf::direct(bytes);
            rt.pen = Some(RowsPen { rows: b(ROWS_KEPT * v * 4)?, ids: b(ROWS_KEPT * 4)?, tab: b(ROWS_KEPT * line * 4)?, marks: b(ROWS_KEPT * words * 4)? });
        }
        let p = rt.pen.as_ref().ok_or("qwen4 cuda: no room for the rows' penalties")?;
        let mut tab = vec![0u32; n * line];
        for (t, (row0, rows, pen)) in of.iter().enumerate() {
            let Some(pen) = pen else { continue };
            if pen.marks.len() != words || row0 + rows > n || pen.held.len() + 1 < *rows || *rows > 8 {
                return Err(format!("qwen4 cuda: penalties of {} words and {} drafts for {rows} rows", pen.marks.len(), pen.held.len()));
            }
            let at = p.marks.ptr + (t * words * 4) as u64;
            self.put_u32_pin(at, &pen.marks)?;
            for r in 0..*rows {
                let w = &mut tab[(row0 + r) * line..][..line];
                w[..5].copy_from_slice(&[at as u32, (at >> 32) as u32, pen.repetition.to_bits(), pen.presence.to_bits(), r as u32]);
                w[5..5 + r].copy_from_slice(&pen.held[..r]);
            }
        }
        self.put_u32_pin(p.tab.ptr, &tab)?;
        go!(c, self.q.rows_pen, (blocks(v / 4), n as u32), 256; s.out.ptr, p.rows.ptr, p.tab.ptr, (v / 4) as i32);
        self.argmax_into(p.rows.ptr, p.ids.ptr, n, v)?;
        Ok((p.rows.ptr, p.ids.ptr))
    }

    /// The most likely token of every row of the chunk, `n` of them: the
    /// logits of eight rows at a time go through `s.out` and a block-wide argmax.
    fn head_rows(&self, head: &Hc, lm: &DevMat, n: usize, ids: &mut Vec<u32>) -> Res<()> {
        self.head_rows_v(head, lm, n, ids, 0, false)
    }

    /// Launch the vocabulary head and argmax into `s.ids` without reading back to the host.
    fn head_rows_launch(&self, head: &Hc, lm: &DevMat, n: usize, vp: usize, draft: bool) -> Res<()> {
        let (d, s) = (&self.d, &self.s);
        let vp = if vp > 0 && vp < d.vocab && lm.kind == 7 && self.small { vp } else { d.vocab };
        self.hc_mix(head, s.hyper.ptr, n)?;
        let mut t0 = 0;
        while t0 < n {
            let rows = (n - t0).min(SMALL_ROWS);
            let x = s.folded.ptr + (t0 * d.h * 4) as u64;
            if lm.kind == 7 && self.small {
                let mut op = SOp::q8(lm, s.out.ptr);
                op.rows = vp;
                self.mvb_x(&[op], x, d.h, d.h, rows, !draft)?;
            } else {
                // the jobs built at load: no allocation (and free, a wait for the card) a row
                for r in 0..rows {
                    self.head_mv(lm, x + (r * d.h * 4) as u64, r)?;
                }
            }
            self.argmax_into(s.out.ptr, s.ids.ptr + (t0 * 4) as u64, rows, vp)?;
            t0 += rows;
        }
        Ok(())
    }

    /// `head_rows`, choosing among the first `vp` tokens of the vocabulary when `vp` is set (a draft: the
    /// frequent ids carry nearly all of its picks, and the head's matvec is a tenth of the bytes).
    /// A `draft` pass may use the int8 head too: what it picks is checked by the verify window.
    fn head_rows_v(&self, head: &Hc, lm: &DevMat, n: usize, ids: &mut Vec<u32>, vp: usize, draft: bool) -> Res<()> {
        let (s, c) = (&self.s, self.c);
        self.head_rows_launch(head, lm, n, vp, draft)?;
        let mut got = vec![0i32; n];
        unsafe { cu::memcpy_dtoh_async(got.as_mut_slice(), s.ids.ptr, c.stream) }.map_err(derr)?;
        c.sync()?;
        ids.clear();
        ids.extend(got.iter().map(|&i| i.max(0) as u32));
        Ok(())
    }

    /// The teacher-forced score of rows `from..n` of the chunk in `s.hyper`: row `from + j` against `targets[j]`.
    /// `lp[j]` gets the natural log-probability of that token under the row's softmax, `arg[j]` the row's most
    /// likely token (`q4_score`). A row's logits are made the way `head` makes those of a chunk's last row: the
    /// head's mix on the kernels one row takes, then the vocabulary matvec `head` picks for this LM head: the
    /// small path's f32 matvec for q8_2f under `head_mvb`, `mv_multi` otherwise (q4tp, the small path off,
    /// `CMF_QWEN_HEAD_MVB=0`). `head_rows_v` picks differently: the small matvec for q8_2f whatever `head_mvb`
    /// says. The rows go into `s.out`, where `q4_score` reads them, up to `score_group` a launch where the head's
    /// mix keeps the rows apart (`head_mix_apart`), else one a launch; the results come back in one read a
    /// chunk. `pin`: the page-locked buffer of the check's logits (`score_check`).
    #[allow(clippy::too_many_arguments)]
    fn head_rows_score(&self, head: &Hc, lm: &DevMat, n: usize, from: usize, targets: &[u32], lp: &mut Vec<f32>, arg: &mut Vec<u32>, pin: Option<&Pinned>) -> Res<()> {
        let (d, s, c, q) = (&self.d, &self.s, self.c, self.q);
        lp.clear();
        arg.clear();
        let m = n.saturating_sub(from);
        // the words of `s.score`: a target a row of the largest chunk, then the scored rows' two results
        let cap = s.score.bytes / 12;
        if from > n || targets.len() != m || m > cap {
            return Err(format!("qwen4 cuda: a score of rows {from}..{n} against {} targets (room for {cap})", targets.len()));
        }
        if m == 0 {
            return c.sync();
        }
        // an id outside the vocabulary has no logit: the kernel gives it a NaN, which the caller reports
        let tg: Vec<i32> = targets.iter().map(|&t| if (t as usize) < d.vocab { t as i32 } else { -1 }).collect();
        self.put(s.score.ptr, &tg)?;
        let (lp_at, arg_at) = (s.score.ptr + (cap * 4) as u64, s.score.ptr + ((cap + m) * 4) as u64);
        // Several rows go a launch only where the head's mix keeps every row's sums apart (`head_mix_apart`: the
        // q8 small kernels). The matvecs below keep them apart too (a warp a vocabulary row with an accumulator
        // a token row, or `mv_multi` once a row), so a row's logits are those of a launch of that row alone,
        // which is what `head` runs. Anywhere else (a plane-held head, a q8 one its small kernels do not take,
        // the small path off) the mix is GEMMs, whose arithmetic may follow the row count: the rows go one by
        // one, through the very launches `head` makes.
        let mvb = lm.kind == 7 && self.small && head_mvb();
        let (mut j0, mut rows) = (0, 0);
        while j0 < m {
            rows = (m - j0).min(score_group());
            if !self.head_mix_apart(head, rows) {
                rows = 1;
            }
            // the head's mix has no inject rows: nothing is written to `iw`, and `hyper` is only read
            self.hc_mix(head, s.hyper.ptr + ((from + j0) * d.w * 4) as u64, rows)?;
            if mvb {
                self.mvb_x(&[SOp::q8(lm, s.out.ptr)], s.folded.ptr, d.h, d.h, rows, true)?;
            } else {
                for r in 0..rows {
                    self.head_mv(lm, s.folded.ptr + (r * d.h * 4) as u64, r)?;
                }
            }
            go!(c, q.score, (rows as u32, 1), 1024;
                s.out.ptr, s.score.ptr + (j0 * 4) as u64, lp_at + (j0 * 4) as u64, arg_at + (j0 * 4) as u64, d.vocab as i32);
            j0 += rows;
        }
        let mut got = vec![0u32; 2 * m];
        unsafe { cu::memcpy_dtoh_async(got.as_mut_slice(), lp_at, c.stream) }.map_err(derr)?;
        c.sync()?;
        lp.extend(got[..m].iter().map(|&b| f32::from_bits(b)));
        arg.extend(got[m..].iter().map(|&i| (i as i32).max(0) as u32));
        if score_check() {
            // the chunk's last row is the last row of the last launch: its logits are still in `s.out`
            let mine = self.grab(s.out.ptr + ((rows - 1) * d.vocab * 4) as u64, d.vocab)?;
            let mut want = Vec::new();
            self.head(head, lm, n, &mut want, pin)?;
            let differ = mine.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let far = mine.iter().zip(&want).fold(0f32, |f, (a, b)| f.max((a - b).abs()));
            let top = want.iter().fold(f32::NEG_INFINITY, |t, &v| t.max(v)) as f64;
            let sum: f64 = want.iter().map(|&v| (v as f64 - top).exp()).sum();
            let host = targets.last().and_then(|&t| want.get(t as usize)).map_or(f64::NAN, |&x| (x as f64 - top) - sum.ln());
            eprintln!(
                "qwen4 cuda score check: the last of {n} rows: {differ} of {} logits differ in their bits from the head's (largest difference {far:.3e}); log-probability {:.9} on the card, {host:.9} on the host from the head's logits",
                d.vocab,
                lp[m - 1],
            );
        }
        Ok(())
    }

    /// The likeliest of the first `vp` ids for the row in `s.folded`, its id straight to `dst_id_ptr` on the device stream.
    fn head_id_dev(&self, lm: &DevMat, dst_id_ptr: u64, vp: usize, draft: bool) -> Res<()> {
        let (d, s) = (&self.d, &self.s);
        if lm.kind != 7 || !self.small {
            return Err("head_id_dev requires q8_2f lm_head and small path".into());
        }
        let mut op = SOp::q8(lm, s.out.ptr);
        op.rows = vp;
        self.mvb_x(&[op], s.folded.ptr, d.h, d.h, 1, !draft)?;
        self.argmax_into(s.out.ptr, dst_id_ptr, 1, vp)
    }
}

/// `Core::mtp_keep` after a pass of `rows` rows at `pos0` that stand, on the head of `mtp` if there is one. With the
/// fill on, a failure of it (the head's cache that cannot grow on a full card) turns the head off, as a failed draft
/// does, instead of failing the pass: the main model's state is whole, and the device would go with an `Err`.
fn mtp_keep_or_off(k: &Core, mtp: &mut Option<MtpW>, held: &mut u64, pos0: usize, rows: usize) -> Res<()> {
    let Some(m) = mtp.as_mut() else { return Ok(()) };
    match k.mtp_keep(m, pos0, rows, mtp_fill()) {
        Ok(grown) => {
            *held += grown;
            k.c.resident.fetch_add(grown, Ordering::Relaxed);
        }
        Err(e) if mtp_fill() => {
            eprintln!("qwen4 cuda: the MTP head's cache fill failed ({e}); the head stays off");
            *mtp = None;
        }
        Err(e) => return Err(e),
    }
    Ok(())
}

/// The files of the teacher dump (`Teacher`), in the order of `Teacher::files`.
const TEACHER_FILES: [&str; 5] = ["tokens.u32", "pos.u32", "prev.u32", "hyper.bf16", "topk.bin"];
/// `prev.u32` of a row at position 0 or after a position that was not dumped.
const NO_ROW: u32 = u32::MAX;
/// `meta.json`'s `format`. Format 1 kept the hyper state as f16 (`hyper.f16`, inf past 65504): a directory of another
/// format is refused, never appended to (its row count would be read as 0 and its files cut).
const TEACHER_FORMAT: &str = "cortiq qwen4 teacher dump 2";
/// `meta.json`'s counts of bad values (`Teacher::bad`): hyper values stored non-finite, the rows that hold one, the
/// rows whose logits held a NaN or +inf (their log-sum-exp is NaN).
const TEACHER_BAD_KEYS: [&str; 3] = ["hyper_nonfinite_values", "hyper_nonfinite_rows", "logit_bad_rows"];

/// f32 -> bf16 bits for `hyper.bf16`: round to nearest even, NaN stays a quiet NaN, a value past the bf16 range
/// (the f32 range) becomes +-inf.
fn teacher_bf16(v: f32) -> u16 {
    let u = v.to_bits();
    if u & 0x7fff_ffff > 0x7f80_0000 {
        return ((u >> 16) | 0x40) as u16;
    }
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

/// `CMF_QWEN_TEACHER_DUMP=<dir>`: the teacher dump for the MTP head's self-distillation (the head's drafts made to
/// match this quantized backbone). Off when unset or empty: then nothing of it runs (`Seg::teacher` is None).
///
/// Every pass of the CUDA path that stands (not a speculation window) and came with its token ids
/// (`Dev::teacher_ids`: the prompt chunks and plain decode steps of `qwen4_exp::cuda_run`, on one card or a
/// pipeline over several) appends a record a row to these files in `<dir>` (created when missing), little-endian,
/// the rows in the same order in every file:
///
/// - `tokens.u32`: the token id the row took (u32);
/// - `pos.u32`: its position in the sequence (u32; 0 = the sequence's first token);
/// - `prev.u32`: the row of these files that holds position `pos - 1` of the same sequence (u32), `u32::MAX` at
///   position 0 and after a position that was not dumped (a gap);
/// - `hyper.bf16`: the backbone's final hyper state after the row, `hc * hidden` bf16 (the f32 rounded to nearest
///   even: the f32 range, so a large residual activation stays finite where f16 overflows at 65520; 4 x 2048 for
///   Qwen4-35B-A3B), stream-major `[hc][hidden]` as `s.hyper` holds it: the `R` the MTP head reads (its fill,
///   `Core::mtp_keep`, takes the same rows);
/// - `topk.bin`: the backbone's logits of the row, the distribution of the token after it: `K` u32 ids, then their
///   `K` raw f32 logits (value descending, the lower id first among equal values), then one f32, the log-sum-exp
///   over the whole vocabulary (`p(id) = exp(logit - lse)`). `K` = `CMF_QWEN_TEACHER_TOPK` (default 64, at most
///   1024 and the vocabulary). The logits are a verify window's (`head_rows_v`): the head's mix of up to
///   `SMALL_ROWS` rows and the vocabulary head in f32; top-k and log-sum-exp on the card (`q4_tk_part`,
///   `q4_tk_merge`), so a row brings back `(2K + 1) * 4` bytes of them. A NaN or +inf logit is never in the top k
///   and makes the row's log-sum-exp NaN: the mark of a row to drop;
/// - `meta.json`: shapes, rows, this layout and the counts of bad values (`TEACHER_BAD_KEYS`), rewritten after every
///   pass that wrote rows. The counts are also printed at exit.
///
/// The MTP head's cell at position `i` takes `hyper` of the row at `i` and the embedding of the token at `i + 1`
/// and predicts the token at `i + 2`: its teacher is `topk` of the row at `i + 1`.
///
/// A row is written once: rows whose token follows the same row as one written before (`prev`, token) are not
/// written again (a prompt run again from position 0, the history replayed after a reset, a second sequence with the
/// same start: its first new row links to the rows it continues). Not dumped: a speculation window's rows
/// (`Dev::spec`, `Dev::settle`) and a pass without ids (the re-run of a window's rows); the rows after them start
/// with a gap. That memory lives in the process: a new process appends what it runs, as it runs it. The files
/// are appended to: a directory written with another format (`TEACHER_FORMAT`), `hc`, `hidden`, `vocab` or `K`
/// stops the run, and a row a
/// crash left half-written is cut on open. An error writing the files stops the process (a dump run that no longer
/// dumps only costs).
struct Teacher {
    dir: std::path::PathBuf,
    /// Logits kept a row, and the parts of a row the first stage of the top-k takes.
    k: usize,
    parts: usize,
    hc: usize,
    hidden: usize,
    vocab: usize,
    files: Vec<std::io::BufWriter<std::fs::File>>,
    /// Rows in the files, and at open.
    rows: u64,
    rows0: u64,
    /// Rows of this process found written already.
    skipped: u64,
    /// Seconds the dump took (the card's head and top-k, the copies, the writes).
    secs: f64,
    /// The row each position of the device's sequence was dumped as (`NO_ROW`: not dumped).
    cur: Vec<u32>,
    /// The row of (previous row, token).
    seen: HashMap<(u32, u32), u32>,
    /// The token ids of the passes to come, from position `base` (`Dev::teacher_ids`).
    base: usize,
    ids: Vec<u32>,
    /// The counts of `TEACHER_BAD_KEYS` this process wrote, and the directory's from before (its `meta.json`).
    bad: [u64; 3],
    bad0: [u64; 3],
    /// On the card: the first stage's candidates `[SMALL_ROWS][parts][2k]`, its (max, sum, NaN and +inf count)
    /// `[SMALL_ROWS][parts][3]`, the rows' records `[n_cap][2k + 1]`; made by the first pass that dumps.
    dev: Option<(Buf, Buf, Buf)>,
}

impl Teacher {
    /// The dump of `CMF_QWEN_TEACHER_DUMP` with the shapes of `d`, None when it is off. A directory it cannot use
    /// stops the process.
    fn open(d: &Dims) -> Option<Self> {
        let dir = std::env::var_os("CMF_QWEN_TEACHER_DUMP").filter(|v| !v.is_empty())?;
        let k = std::env::var("CMF_QWEN_TEACHER_TOPK")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(64)
            .clamp(1, 1024.min(d.vocab.max(1)));
        match Self::open_in(std::path::PathBuf::from(dir), k, d) {
            Ok(t) => Some(t),
            Err(e) => {
                eprintln!("qwen4 cuda: teacher dump (CMF_QWEN_TEACHER_DUMP): {e}; stopping");
                std::process::exit(2);
            }
        }
    }

    fn open_in(dir: std::path::PathBuf, k: usize, d: &Dims) -> Result<Self, String> {
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut t = Self {
            dir,
            k,
            parts: (d.vocab / 4096).clamp(1, 64),
            hc: d.hc,
            hidden: d.h,
            vocab: d.vocab,
            files: Vec::with_capacity(TEACHER_FILES.len()),
            rows: 0,
            rows0: 0,
            skipped: 0,
            secs: 0.0,
            cur: Vec::new(),
            seen: HashMap::new(),
            base: 0,
            ids: Vec::new(),
            bad: [0; 3],
            bad0: [0; 3],
            dev: None,
        };
        // a directory written before takes rows of the same format and shapes only
        let meta = t.dir.join("meta.json");
        if t.dir.join("hyper.f16").exists() {
            return Err(format!(
                "{} holds hyper.f16, a dump of format 1 (f16 hyper state): give the dump another directory",
                t.dir.display()
            ));
        }
        if let Ok(text) = std::fs::read_to_string(&meta) {
            let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", meta.display()))?;
            let format = v.get("format").and_then(serde_json::Value::as_str);
            if format != Some(TEACHER_FORMAT) {
                return Err(format!(
                    "{} is of format {}, this run writes {TEACHER_FORMAT:?}: give the dump another directory",
                    meta.display(),
                    format.map_or("none".to_string(), |f| format!("{f:?}"))
                ));
            }
            for (b, key) in t.bad0.iter_mut().zip(TEACHER_BAD_KEYS) {
                *b = v.get(key).and_then(serde_json::Value::as_u64).unwrap_or(0);
            }
            for (key, want) in [("hc", t.hc), ("hidden", t.hidden), ("vocab", t.vocab), ("topk", t.k)] {
                let got = v.get(key).and_then(serde_json::Value::as_u64);
                if got != Some(want as u64) {
                    return Err(format!(
                        "{} has {key} {}, this run {want}: another directory, or the same CMF_QWEN_TEACHER_TOPK",
                        meta.display(),
                        got.map_or("none".to_string(), |g| g.to_string())
                    ));
                }
            }
        }
        // the whole rows every file holds; the part of a row a crash left is cut
        let rec = t.rec_bytes();
        let paths: Vec<std::path::PathBuf> = TEACHER_FILES.iter().map(|f| t.dir.join(f)).collect();
        let rows = paths.iter().zip(rec).map(|(p, r)| std::fs::metadata(p).map_or(0, |m| m.len() / r)).min().unwrap_or(0);
        if rows >= NO_ROW as u64 {
            return Err(format!("{} holds {rows} rows, the most a dump indexes is {}", t.dir.display(), NO_ROW - 1));
        }
        for (p, r) in paths.iter().zip(rec) {
            let f = std::fs::OpenOptions::new().create(true).append(true).open(p).map_err(|e| format!("{}: {e}", p.display()))?;
            let len = f.metadata().map_err(|e| format!("{}: {e}", p.display()))?.len();
            if len != rows * r {
                f.set_len(rows * r).map_err(|e| format!("{}: {e}", p.display()))?;
            }
            t.files.push(std::io::BufWriter::with_capacity(1 << 20, f));
        }
        t.rows = rows;
        t.rows0 = rows;
        eprintln!(
            "qwen4 cuda: teacher dump to {}: tokens, positions, rows before, the final hyper state ({} x {} bf16) and the top {} logits of every row ({rows} rows there)",
            t.dir.display(),
            t.hc,
            t.hidden,
            t.k
        );
        Ok(t)
    }

    /// Bytes of a row in each file (`TEACHER_FILES`).
    fn rec_bytes(&self) -> [u64; 5] {
        [4, 4, 4, (self.hc * self.hidden * 2) as u64, ((2 * self.k + 1) * 4) as u64]
    }

    /// The token ids of the passes to come, from position `pos0` (empty: none).
    fn feed(&mut self, pos0: usize, ids: &[u32]) {
        self.base = pos0;
        self.ids.clear();
        self.ids.extend_from_slice(ids);
    }

    /// The device's sequence changed from position `pos` on without a dump.
    fn moved(&mut self, pos: usize) {
        self.cur.truncate(pos);
    }

    /// Append `bytes` to file `f` of `TEACHER_FILES`; an error stops the process.
    fn put(&mut self, f: usize, bytes: &[u8]) {
        use std::io::Write;
        if let Err(e) = self.files[f].write_all(bytes) {
            eprintln!("qwen4 cuda: teacher dump: {}: {e}; stopping", self.dir.join(TEACHER_FILES[f]).display());
            std::process::exit(2);
        }
    }

    /// The rows of a pass of `n` rows at `pos0` that stands (`Seg::run`, after the pass's own output, before the MTP
    /// fill writes `hyper`): the rows not written yet, when the pass's ids were fed.
    fn pass(&mut self, k: &Core, head: &Hc, lm: &DevMat, pos0: usize, n: usize, held: &mut u64) -> Res<()> {
        let ids: Vec<u32> = match pos0.checked_sub(self.base) {
            Some(off) if off + n <= self.ids.len() => self.ids[off..off + n].to_vec(),
            _ => {
                self.moved(pos0);
                return Ok(());
            }
        };
        let t0 = Instant::now();
        // positions before the pass that were not dumped are a gap
        self.cur.truncate(pos0);
        self.cur.resize(pos0, NO_ROW);
        let prev_of = |cur: &[u32], p: usize| if p == 0 { NO_ROW } else { cur[p - 1] };
        // the rows written before: the same token after the same row (once a row is new, so are the rows after it)
        let mut r0 = 0;
        while r0 < n {
            let p = pos0 + r0;
            let prev = prev_of(&self.cur, p);
            match self.seen.get(&(prev, ids[r0])) {
                Some(&row) if p == 0 || prev != NO_ROW => {
                    self.cur.push(row);
                    r0 += 1;
                }
                _ => break,
            }
        }
        self.skipped += r0 as u64;
        let m = n - r0;
        if m == 0 {
            return Ok(());
        }
        if self.rows + m as u64 >= NO_ROW as u64 {
            eprintln!("qwen4 cuda: teacher dump: {} would pass {} rows; stopping", self.dir.display(), NO_ROW - 1);
            std::process::exit(2);
        }
        let recs = self.device_rows(k, head, lm, r0, m, held)?;
        // the records of the rows r0.., by file
        let (mut tok, mut at, mut pv, mut tk) = (Vec::with_capacity(m * 4), Vec::with_capacity(m * 4), Vec::with_capacity(m * 4), Vec::with_capacity(recs.len() * 4));
        for (r, &id) in ids.iter().enumerate().skip(r0) {
            let p = pos0 + r;
            let prev = prev_of(&self.cur, p);
            let row = self.rows as u32;
            tok.extend_from_slice(&id.to_le_bytes());
            at.extend_from_slice(&(p as u32).to_le_bytes());
            pv.extend_from_slice(&prev.to_le_bytes());
            if p == 0 || prev != NO_ROW {
                self.seen.insert((prev, id), row);
            }
            self.cur.push(row);
            self.rows += 1;
        }
        for w in &recs {
            tk.extend_from_slice(&w.to_le_bytes());
        }
        self.put(0, &tok);
        self.put(1, &at);
        self.put(2, &pv);
        self.put(4, &tk);
        for f in 0..self.files.len() {
            if let Err(e) = std::io::Write::flush(&mut self.files[f]) {
                eprintln!("qwen4 cuda: teacher dump: {}: {e}; stopping", self.dir.join(TEACHER_FILES[f]).display());
                std::process::exit(2);
            }
        }
        self.write_meta();
        self.secs += t0.elapsed().as_secs_f64();
        Ok(())
    }

    /// Rows `r0..r0 + m` of the pass on the card: their logits' records (`[m][2k + 1]` words, `q4_tk_merge`) come
    /// back, their hyper state goes to `hyper.bf16`; the bad values are counted (`Teacher::bad`).
    fn device_rows(&mut self, k: &Core, head: &Hc, lm: &DevMat, r0: usize, m: usize, held: &mut u64) -> Res<Vec<u32>> {
        let (d, s, c, q) = (&k.d, &k.s, k.c, k.q);
        let rec = 2 * self.k + 1;
        if self.dev.is_none() {
            let bufs = (
                Buf::direct(SMALL_ROWS * self.parts * 2 * self.k * 4)?,
                Buf::direct(SMALL_ROWS * self.parts * 3 * 4)?,
                Buf::direct(k.n_cap * rec * 4)?,
            );
            let bytes = (bufs.0.bytes + bufs.1.bytes + bufs.2.bytes) as u64;
            *held += bytes;
            c.resident.fetch_add(bytes, Ordering::Relaxed);
            self.dev = Some(bufs);
        }
        let (cand, ms, out) = match &self.dev {
            Some((a, b, o)) => (a.ptr, b.ptr, o.ptr),
            None => return Err("qwen4 cuda: the teacher dump's buffers".into()),
        };
        // the head's mix and the vocabulary head of up to `SMALL_ROWS` rows at a time, as a verify window runs them
        // (`head_rows_v`), into `s.out`; then the rows' top-k and log-sum-exp
        let mut t0 = 0;
        while t0 < m {
            let rows = (m - t0).min(SMALL_ROWS);
            k.hc_mix(head, s.hyper.ptr + ((r0 + t0) * d.w * 4) as u64, rows)?;
            if lm.kind == 7 && k.small {
                k.mvb_x(&[SOp::q8(lm, s.out.ptr)], s.folded.ptr, d.h, d.h, rows, true)?;
            } else {
                for r in 0..rows {
                    k.head_mv(lm, s.folded.ptr + (r * d.h * 4) as u64, r)?;
                }
            }
            go!(c, q.tk_part, (self.parts as u32, rows as u32), 256; s.out.ptr, cand, ms, d.vocab as i32, self.parts as i32, self.k as i32);
            go!(c, q.tk_merge, (rows as u32, 1), 256; cand, ms, out + (t0 * rec * 4) as u64, self.parts as i32, self.k as i32);
            t0 += rows;
        }
        let mut recs = vec![0u32; m * rec];
        unsafe { cu::memcpy_dtoh_async(recs.as_mut_slice(), out, c.stream) }.map_err(derr)?;
        c.sync()?;
        // a NaN log-sum-exp: the row's logits held a NaN or +inf (`q4_tk_merge`)
        let lse_at = 2 * self.k;
        let bad_lse = recs.chunks_exact(rec).filter(|r| !f32::from_bits(r[lse_at]).is_finite()).count();
        self.bad[2] += bad_lse as u64;
        // the final hyper state, f32 on the card, bf16 in the file, a few hundred rows at a time
        let hb = m.min(256);
        let mut f = vec![0f32; hb * d.w];
        let mut bytes: Vec<u8> = Vec::with_capacity(hb * d.w * 2);
        let mut b0 = 0;
        while b0 < m {
            let rows = (m - b0).min(hb);
            let dst = &mut f[..rows * d.w];
            unsafe { cu::memcpy_dtoh_async(&mut *dst, s.hyper.ptr + ((r0 + b0) * d.w * 4) as u64, c.stream) }.map_err(derr)?;
            c.sync()?;
            bytes.clear();
            for row in dst.chunks_exact(d.w) {
                let mut nf = 0u64;
                for &v in row {
                    let h = teacher_bf16(v);
                    nf += u64::from((h & 0x7f80) == 0x7f80);
                    bytes.extend_from_slice(&h.to_le_bytes());
                }
                self.bad[0] += nf;
                self.bad[1] += u64::from(nf > 0);
            }
            self.put(3, &bytes);
            b0 += rows;
        }
        Ok(recs)
    }

    /// `meta.json`: the shapes, the rows and the files' layout (written aside, then moved over the old one).
    fn write_meta(&self) {
        let rec = self.rec_bytes();
        let none = NO_ROW;
        let mut v = serde_json::json!({
            "format": TEACHER_FORMAT,
            "hc": self.hc,
            "hidden": self.hidden,
            "vocab": self.vocab,
            "topk": self.k,
            "rows": self.rows,
            "endian": "little",
            "files": {
                "tokens.u32": { "bytes_per_row": rec[0], "layout": "u32: the token id the row took" },
                "pos.u32": { "bytes_per_row": rec[1], "layout": "u32: the row's position in its sequence (0 = the first token)" },
                "prev.u32": {
                    "bytes_per_row": rec[2],
                    "layout": format!("u32: the row of these files at position pos - 1 of the same sequence; {none} at position 0 and after a position that was not dumped (a gap)")
                },
                "hyper.bf16": {
                    "bytes_per_row": rec[3],
                    "layout": "hc * hidden bf16 (the high half of the f32, round to nearest even; NaN kept): the backbone's final hyper state after the row, [hc][hidden] stream-major, the R the MTP head reads"
                },
                "topk.bin": {
                    "bytes_per_row": rec[4],
                    "layout": format!("topk u32 ids, then topk f32 raw logits (value descending, the lower id first among equal values; an empty slot is id {none} with -inf; NaN and +inf never in it), then one f32: the log-sum-exp over the whole vocabulary, NaN when the row's logits held a NaN or +inf (a row to drop); the backbone's distribution of the token after the row, p(id) = exp(logit - lse)")
                }
            },
            "pairing": "the MTP head's cell at position i takes hyper of the row at i and the embedding of the token at i + 1 (the row whose prev is that row) and predicts the token at i + 2: its teacher is topk of the row at i + 1. A row's context is its chain of prev links back to position 0; a chain that ends in a gap (prev none at pos > 0) lacks its start",
            "written_once": "a row whose token follows the same row as a row written before in the same process is not written again; speculation windows and passes without ids are not dumped",
            "logits": "as a verify window computes them: the head's hyper-connection mix of up to 8 rows on the small path and the vocabulary head (q8_2f or q4tp) in f32; top-k and log-sum-exp on the card"
        });
        if let Some(o) = v.as_object_mut() {
            for ((key, b0), b) in TEACHER_BAD_KEYS.iter().zip(self.bad0).zip(self.bad) {
                o.insert((*key).to_string(), serde_json::json!(b0 + b));
            }
        }
        let tmp = self.dir.join("meta.json.tmp");
        let text = serde_json::to_string_pretty(&v).unwrap_or_default();
        if let Err(e) = std::fs::write(&tmp, text).and_then(|_| std::fs::rename(&tmp, self.dir.join("meta.json"))) {
            eprintln!("qwen4 cuda: teacher dump: {}: {e}; stopping", self.dir.join("meta.json").display());
            std::process::exit(2);
        }
    }
}

impl Drop for Teacher {
    fn drop(&mut self) {
        for f in &mut self.files {
            let _ = std::io::Write::flush(f);
        }
        let wrote = self.rows - self.rows0;
        if wrote > 0 || self.skipped > 0 {
            eprintln!(
                "qwen4 cuda: teacher dump: {wrote} rows written to {} ({} there now), {} found written already; {:.0} rows/s",
                self.dir.display(),
                self.rows,
                self.skipped,
                wrote as f64 / self.secs.max(1e-9)
            );
            let [vals, hrows, lrows] = self.bad;
            eprintln!(
                "qwen4 cuda: teacher dump: of the {wrote} rows written, {hrows} hold a non-finite hyper value ({vals} values), {lrows} have a NaN or +inf logit (NaN log-sum-exp: the reader drops them)"
            );
        }
    }
}

/// What a pass brings back.
enum Out<'a> {
    /// Nothing: the hyper state stays in the segment's scratch, final (the next segment takes it).
    None,
    /// Like `None`, but records `done_ev` on the stream without blocking the host on `c.sync()`.
    Pipe,
    /// The last row's logits.
    Last(&'a mut Vec<f32>),
    /// Every row's most likely token.
    Rows(&'a mut Vec<u32>),
    /// A chunk that stands, its rows `from..` scored: row `from + j` against `targets[j]` (the token the sequence
    /// has after that row). `lp[j]` gets the natural log-probability of the target under the row's softmax,
    /// `arg[j]` the row's most likely token.
    Score { from: usize, targets: &'a [u32], lp: &'a mut Vec<f32>, arg: &'a mut Vec<u32> },
}

/// Where each pass leaves its f32 sum. Only immediate injection can recycle the
/// same scratch rows: a deferred sum has to survive until the next layer.
#[derive(Clone, Copy)]
enum GroupedOutput {
    Block,
    Inject(u64, u64), // hyper state and injection weights
    Carry(u64),
}

impl GroupedOutput {
    fn sums(self, row: usize, h: usize, block: u64, scratch: u64) -> u64 {
        let offset = (row * h * 4) as u64;
        match self {
            Self::Block => block + offset,
            Self::Inject(..) => scratch,
            Self::Carry(dst) => dst + offset,
        }
    }
}

#[test]
fn grouped_output_keeps_deferred_rows_between_passes() {
    for row in [0, 2048, 4096, 6144] {
        let delta = row as u64 * 8192;
        assert_eq!(GroupedOutput::Block.sums(row, 2048, 64, 96), 64 + delta);
        assert_eq!(GroupedOutput::Inject(16, 32).sums(row, 2048, 64, 96), 96);
        assert_eq!(GroupedOutput::Carry(128).sums(row, 2048, 64, 96), 128 + delta);
    }
}

/// Input/output buffer pointers for [`Core::moe_grouped_inner`].
#[derive(Clone, Copy)]
struct GroupedIo {
    folded: u64,
    folded_h: u64,
    logits: u64,
    wts: u64,
    output: GroupedOutput,
    /// Nonzero for a larger layer-major pass: the places are in the arena and the mixer scratch is idle.
    places: u64,
}

/// Space in `wd` for the unit descriptors (at most one per expert plus one per 64 places)
/// and the token, pick and reference maps. Includes the shared expert and alignment padding.
fn group_map_bytes(places: usize, ne: usize) -> usize {
    16 * (places / 64 + ne + 2) + 12 * places
}

/// Limit a layer-major group to the two idle mixer planes and one bounded window of places.
/// Return zero if it would not remove a pass, or if the regular maps cannot describe it.
fn larger_group(n: usize, chunk: usize, kk: usize, ne: usize, act_rows: usize, sum_rows: usize, map_bytes: usize) -> usize {
    let rows = n.min(act_rows / kk).min(sum_rows).min(8192);
    if rows > chunk && n.div_ceil(rows) < n.div_ceil(chunk) && group_map_bytes(rows * kk, ne) <= map_bytes { rows } else { 0 }
}

#[test]
fn larger_group_fits_mixer_planes_and_maps() {
    let maps = group_map_bytes(7691 * 9, 256);
    let group = |n, acts, sums, wd| larger_group(n, 2048, 9, 256, acts, sums, wd);
    assert_eq!(group(7691, 7691 * 9, 7691, maps), 7691);
    assert_eq!(group(7691, 7691 * 9, 7691, maps - 1), 0);
    assert_eq!(group(7691, 4096 * 9, 7691, maps), 4096);
    assert_eq!(group(7691, 7691 * 9, 4096, maps), 4096);
    assert_eq!(group(7691, 2100 * 9, 7691, maps), 0);
    assert_eq!(group(2048, 7691 * 9, 7691, maps), 0);
    assert_eq!(group(32768, 32768 * 9, 32768, usize::MAX), 8192);
}

/// What a segment's pass starts from.
enum In<'a> {
    /// The tokens' embedding rows `[n][h]`: the first segment.
    Emb(&'a [f32]),
    /// The same with every host row of the chunk on the card already, or on its way (`Ahead`).
    EmbDev(&'a DevPart),
    /// The hyper state `[n][w]` (f32) the segment before left at `ptr` on the card of `from`; `emb` are the tokens'
    /// embedding rows on the host, which the last card's MTP fill pairs with that state (`Core::mtp_keep`).
    Peer { from: &'static Ctx, ptr: u64, ev: Option<cs::CUevent>, n: usize, emb: &'a [f32] },
}

/// A prompt, or the next part of one, that `Seg::forward_layer_major` reads: the conversation, where its tokens go on, their
/// embedding rows, a layer's n-gram rows (none: the layer's side input is skipped), and where its last logits go.
pub(crate) struct Read<'a> {
    pub talk: usize,
    pub pos0: usize,
    pub emb: &'a [f32],
    pub ple: &'a [Vec<Vec<f32>>],
    pub logits: Option<&'a mut Vec<f32>>,
}

/// Where a layer-major pass keeps the rows of all its tokens: borrowed slots of the arena.
struct ReadAt {
    hyper: u64,
    /// Only the form the grouped experts read: f32 for NVFP4 quantization, native otherwise.
    folded: u64,
    picks: u64,
    logits: u64,
    wts: u64,
    iw: u64,
    /// The rows the block drafter taps, a conversation's after another's (0: straight into the drafter's own).
    taps: u64,
    /// The terms of the experts' inputs (`Core::xf_terms`).
    tm: usize,
    topk: usize,
    /// Rows a mixer takes at a time.
    chunk: usize,
    places: u64,
    group: usize,
    /// Optional f32 sums between layers, indexed by global prompt row.
    pending: u64,
    fuse: bool,
}

/// The parts of `n` rows a mixer takes one after another, `cap` rows at most and all about as long: a last part of a few rows
/// would go the way of a decode step, which leaves the experts no f16 input.
fn read_parts(n: usize, cap: usize) -> impl Iterator<Item = (usize, usize)> {
    let part = if n <= cap { n } else { n.div_ceil(n.div_ceil(cap)).next_multiple_of(8).min(cap) }.max(1);
    (0..n).step_by(part).map(move |a| (a, (a + part).min(n)))
}

impl Seg {
    /// The card is made ready for `n` tokens of the conversation in hand from `pos0` on: its waiting taps, an open window that
    /// does not stand, and the room of its attention caches.
    fn read_room(&mut self, pos0: usize, n: usize) -> Res<()> {
        let Self { k, layers: lws, arena, held, pending, mtp, flash, .. } = self;
        let k = &*k;
        let (d, c) = (&k.d, k.c);
        if let Some(f) = flash.as_mut() {
            k.flash_late(f)?;
        }
        let kv_n = n + 64;
        if arena.buf.vm.is_some() {
            if pos0 == 0 && !roomy(arena) {
                let mut back = 0u64;
                for lw in lws.iter_mut() {
                    if let Mix::Qsa(a) = &mut lw.mix {
                        back += k.qsa_shrink(a)?;
                    }
                }
                *held = held.saturating_sub(back);
                c.resident.fetch_sub(back.min(c.resident.load(Ordering::Relaxed)), Ordering::Relaxed);
                let got = arena.regrow();
                *held += got;
                c.resident.fetch_add(got, Ordering::Relaxed);
            }
            let kv_g = kv_need(lws, mtp.as_ref(), d, pos0 + kv_n, 0);
            if kv_g > 0 {
                let need = kv_g + ELASTIC_MARGIN;
                let free = super::mem_free().unwrap_or(u64::MAX);
                if free < need {
                    let n_was = arena.n;
                    let gave = arena.shrink(c, need - free)?;
                    if gave > 0 {
                        *held = held.saturating_sub(gave);
                        c.resident.fetch_sub(gave.min(c.resident.load(Ordering::Relaxed)), Ordering::Relaxed);
                        eprintln!(
                            "qwen4 cuda: the attention caches take {} MiB of the arena for positions to {}: {} of its {} slots stay",
                            gave >> 20,
                            pos0 + n,
                            arena.n,
                            n_was
                        );
                    }
                }
            }
        }
        for lw in lws.iter_mut().chain(mtp.as_mut().map(|m| &mut m.lw)) {
            if let Mix::Qsa(a) = &mut lw.mix {
                let g = k.qsa_room(a, pos0, kv_n)?;
                *held += g;
                c.resident.fetch_add(g, Ordering::Relaxed);
            }
        }
        if pending.take().is_some() {
            for lw in lws.iter_mut() {
                if let Mix::Gdn(g) = &mut lw.mix {
                    g.dirty = false;
                }
                for set in &mut lw.alt {
                    if let MixS::Gdn { dirty, .. } = set {
                        *dirty = false;
                    }
                }
                if let Some(p) = &mut lw.ple {
                    p.dirty = false;
                }
            }
        }
        Ok(())
    }

    /// Run prompts layer-major, all their tokens through a layer before the next one, in workspace borrowed from the tail of
    /// `arena`: each spilled expert is admitted at most once per layer instead of once per chunk and conversation.
    /// `Ok(false)`: nothing has run. The conversation in hand may be another one afterwards.
    fn forward_layer_major(&mut self, layers: &[Layer], reads: &mut [Read<'_>]) -> Res<bool> {
        let h = self.k.d.h;
        let rows: Vec<usize> = reads.iter().map(|r| r.emb.len() / h).collect();
        let n: usize = rows.iter().sum();
        let several = reads.len() > 1;
        if layers.len() != self.layers.len()
            || reads.is_empty()
            || reads.iter().zip(&rows).any(|(r, &n)| {
                n <= SMALL_ROWS || r.emb.len() != n * h || r.talk >= self.talks.count() || r.pos0 != self.talks.pos_of(r.talk, self.pos)
            })
        {
            return Ok(false);
        }
        let c = self.k.c;
        let _st = c.st.lock().unwrap();
        c.current()?;
        for (r, &n) in reads.iter().zip(&rows) {
            self.select(r.talk);
            self.read_room(r.pos0, n)?;
        }
        let (at, need_slots) = {
            let Self { k, layers: lws, arena, flash, .. } = self;
            let d = &k.d;
            let tm = k.xf_terms(n);
            let r_max = lws.iter().map(|l| l.moe.r).max().unwrap_or(d.ne);
            let topk = lws.iter().map(|l| l.moe.topk).max().unwrap_or(8);
            let align = |x: usize| x.next_multiple_of(256);
            let sz_hyper = align(n * d.w * 4);
            let sz_folded = align(n * d.h * if tm == 0 { k.es } else { 4 });
            let sz_picks = align(n * topk * 4);
            let sz_logits = align(n * r_max * 4);
            let sz_wts = align(n * topk * 4);
            let sz_iw = align(n * d.hc * 4);
            let sz_taps = flash.as_ref().filter(|_| several).map_or(0, |f| align(rows.iter().map(|&n| dflash::Flash::kept(n)).sum::<usize>() * f.taps().1));
            let total_b = sz_hyper + sz_folded + sz_picks + sz_logits + sz_wts + sz_iw + sz_taps;
            // Without a host tier, zero-copy may still have unmapped residents in the tail.
            // Do not evict those experts to make room for a larger group.
            let group = if k.ampere_prompt() && (!arena.zc_full || arena.tier.is_some()) {
                larger_group(n, k.n_cap, topk + 1, d.ne, k.s.sbuf.bytes / (d.inter * 2), k.s.mix.bytes / (d.h * 4), k.s.wd.bytes)
            } else {
                0
            };
            let extra = group * (topk + 1) * d.h * 4;
            let wider = group > 0 && arena.n >= (total_b + extra).div_ceil(arena.slot) + 1024;
            let used = total_b + if wider { extra } else { 0 };
            // Keep the single sum per token, not four copies of the updated residual. Bound
            // the temporary loan and preserve the arena's headroom on smaller cards.
            let fuse = std::env::var("CMF_QWEN_FUSE_INJ").map_or(true, |v| v != "0");
            let carry = fuse && (LAYER_MAJOR_LEAST + 1..=8192).contains(&n)
                && k.ampere_prompt() && (!arena.zc_full || arena.tier.is_some())
                && arena.n >= (used + n * d.h * 4).div_ceil(arena.slot) + 1024
                && rows.iter().all(|&rn| read_parts(rn, k.n_cap).all(|(a, b)| b - a > SMALL_ROWS))
                && lws.iter().all(|l| k.lands_late(&l.attn, &l.mlp, n.min(k.n_cap)));
            let need_slots = (used + if carry { n * d.h * 4 } else { 0 }).div_ceil(arena.slot);
            if arena.n < need_slots + 512 || !lws.iter().all(|l| k.xg_per(&l.moe, arena.slot, n.min(k.n_cap)) > 0) {
                return Ok(false);
            }
            arena.pass += 1;
            let hyper = arena.borrow_tail(c, need_slots)?;
            let t0 = Instant::now();
            let moved = arena.tier_ready(c, d.ne)?;
            if k.prof.is_some() {
                eprintln!("qwen4 cuda: room for a layer's experts: {moved} copied down, {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
            }
            static SAID_LM: AtomicBool = AtomicBool::new(false);
            if !SAID_LM.swap(true, Ordering::Relaxed) {
                eprintln!("qwen4 cuda: layer-major prompt ({n} tokens, {need_slots} borrowed arena slots)");
            }
            let folded = hyper + sz_hyper as u64;
            let picks = folded + sz_folded as u64;
            let logits = picks + sz_picks as u64;
            let wts = logits + sz_logits as u64;
            let iw = wts + sz_wts as u64;
            let taps = if sz_taps > 0 { iw + sz_iw as u64 } else { 0 };
            let places = if wider { hyper + total_b as u64 } else { 0 };
            let pending = if carry { hyper + used as u64 } else { 0 };
            (ReadAt { hyper, folded, picks, logits, wts, iw, taps, tm, topk, chunk: k.n_cap, places, group, pending, fuse }, need_slots)
        };
        let timed = std::env::var("CMF_QWEN_KT_CHUNK").is_ok_and(|v| v.trim() == "1");
        if timed {
            self.profiler_range(true);
        }
        let res = self.read_layers(layers, reads, &rows, &at).and_then(|()| self.read_ends(reads, &rows, &at));
        if timed {
            self.profiler_range(false);
        }
        if res.is_err() {
            // A failed mixer can leave the DMA stream ahead of its matching wait on the main stream.
            let _ = unsafe { cu::stream::synchronize(self.k.dma.stream) };
        }
        let ret = self.arena.return_tail(c, need_slots);
        res?;
        ret?;
        Ok(true)
    }

    /// The layers of `forward_layer_major`.
    fn read_layers(&mut self, layers: &[Layer], reads: &[Read<'_>], rows: &[usize], at: &ReadAt) -> Res<()> {
        let Self { k, layers: lws, arena, maskb, held, l0, flash, talks, .. } = self;
        let k = &*k;
        let (d, s, c, q) = (&k.d, &k.s, k.c, k.q);
        let n: usize = rows.iter().sum();
        // No in-flight Land::Later from a preceding pass owns this prompt's scratch.
        k.aside.store(false, Ordering::Relaxed);
        // every conversation's first row, and the first of its rows for the drafter
        let mut starts = Vec::with_capacity(rows.len());
        let (mut row0, mut tap_row) = (0, 0);
        for &n in rows {
            starts.push((row0, tap_row));
            row0 += n;
            tap_row += dflash::Flash::kept(n);
        }
        for (r, &(row0, _)) in reads.iter().zip(&starts) {
            for (t0, t1) in read_parts(r.emb.len() / d.h, at.chunk) {
                let nt = t1 - t0;
                k.put_rows(s.emb.ptr, &r.emb[t0 * d.h..t1 * d.h])?;
                go!(c, q.tile, (blocks(nt * d.h), 1), 256; s.emb.ptr, at.hyper + ((row0 + t0) * d.w * 4) as u64, nt as i32, d.h as i32, d.hc as i32);
            }
        }
        let mut all_picks = vec![0i32; n * at.topk];
        let sticky = if arena.sticky_from == u32::MAX { 0 } else { arena.tbl_ne.get(arena.main_layers()).copied().unwrap_or(0) };
        let full = k.ampere_prompt() && n > LAYER_MAJOR_LEAST && arena.tier.is_none() && arena.pins.is_some() && !arena.zc_full;
        let fuse = at.fuse;
        let overlap = !xg_check() && prompt_overlap_on();
        // experts brought before the routes, those of them no row picked, experts brought after
        let mut brought = [0usize; 3];
        for (li, (lw, layer)) in lws.iter_mut().zip(layers.iter()).enumerate() {
            let topk = lw.moe.topk;
            let mut slot_of = vec![0u64; lw.moe.ne];
            let mut coming = vec![false; lw.moe.ne];
            if overlap && prompt_ahead_on() {
                // The pinned file has no tier scores. For long prompts transfer a whole layer's missing
                // experts on the DMA stream while the mixer runs, provided its slots can all be retained.
                let want = if full && lw.moe.ne <= arena.n.saturating_sub(sticky) {
                    (0..lw.moe.ne).collect()
                } else {
                    arena.likely(li, n)
                };
                let away: Vec<usize> = want.iter().copied().filter(|&e| !arena.map.contains_key(&(((li as u32) << 16) | e as u32))).collect();
                if !away.is_empty() && arena.all_pinned(li, &away) {
                    // (the layer before may still read the slots that go)
                    unsafe { cu::event::record(k.dma.ready, c.stream) }.map_err(derr)?;
                    unsafe { cs::cuStreamWaitEvent(k.dma.stream, k.dma.ready, 0) }.result().map_err(derr)?;
                    arena.admit_layer_on(li, &want, &layer.moe.experts, d, c, k.dma.stream, &mut slot_of)?;
                    unsafe { cu::event::record(k.dma.done, k.dma.stream) }.map_err(derr)?;
                    brought[0] += away.len();
                    away.iter().for_each(|&e| coming[e] = true);
                }
            }
            let gdn_planes = match &lw.mix {
                Mix::Gdn(g) if n > at.chunk && k.ampere_prompt() => k.gdn_read_planes(g)?,
                _ => None,
            };
            for ((r, &rn), &(row0, tap_row)) in reads.iter().zip(rows).zip(&starts) {
                // this layer's state of the conversation, for its rows
                talks.trade_layer(r.talk, li, lw);
                let tap0 = rn - dflash::Flash::kept(rn);
                let ran = (|| -> Res<()> {
                    for (t0, t1) in read_parts(rn, at.chunk) {
                        let (nt, g0) = (t1 - t0, row0 + t0);
                        let h_ptr = at.hyper + (g0 * d.w * 4) as u64;
                        let mut pending = at.pending != 0 && li > 0;
                        let block = at.pending + (g0 * d.h * 4) as u64;
                        let gates = at.iw + (g0 * d.hc * 4) as u64;
                        if let Some(p) = &mut lw.ple
                            && let Some(rows) = r.ple.get(li).filter(|r| r.len() == rn)
                        {
                            // PLE consumes the updated state, not the state before the previous FFN.
                            if pending {
                                k.inject_from(h_ptr, block, gates, nt)?;
                                pending = false;
                            }
                            k.ple_at(p, &rows[t0..t1], nt, false, h_ptr)?;
                        }
                        if pending {
                            k.hc_mix_land(&lw.attn, h_ptr, nt, false, Land::Prompt { block, gates, store: false })?;
                        } else {
                            k.hc_mix(&lw.attn, h_ptr, nt)?;
                        }
                        if let Some(f) = flash.as_ref()
                            && t1 > tap0
                        {
                            let s0 = t0.max(tap0);
                            let to = if at.taps == 0 { f.taps().0 } else { at.taps + (tap_row * f.taps().1) as u64 };
                            k.flash_tap_to(f, *l0 + li, s.folded.ptr + ((s0 - t0) * d.h * 4) as u64, t1 - s0, to, s0 - tap0)?;
                        }
                        match &mut lw.mix {
                            Mix::Gdn(g) => k.gdn_with_planes(g, nt, false, gdn_planes)?,
                            Mix::Qsa(a) => {
                                let gr = k.qsa(a, maskb, r.pos0 + t0, nt)?;
                                *held += gr;
                                c.resident.fetch_add(gr, Ordering::Relaxed);
                            }
                        }
                        if !fuse {
                            k.inject_at(h_ptr, s.iw.ptr, nt)?;
                        }
                        if pending {
                            k.hc_mix_land(&lw.mlp, h_ptr, nt, true, Land::Prompt { block, gates, store: true })?;
                        } else {
                            k.hc_mix_inj(&lw.mlp, h_ptr, nt, fuse)?;
                        }
                        let (src, es) = if at.tm == 0 { (s.folded_h.ptr, k.es) } else { (s.folded.ptr, 4) };
                        unsafe { cu::memcpy_dtod_async(at.folded + (g0 * d.h * es) as u64, src, nt * d.h * es, c.stream) }.map_err(derr)?;
                        unsafe { cu::memcpy_dtod_async(at.iw + (g0 * d.hc * 4) as u64, s.iw.ptr, nt * d.hc * 4, c.stream) }.map_err(derr)?;
                        let lp = at.logits + (g0 * lw.moe.r * 4) as u64;
                        let wp = at.wts + (g0 * topk * 4) as u64;
                        k.gemm_small_folded(&lw.moe.router, nt, lp)?;
                        k.route(lp, at.picks + (g0 * topk * 4) as u64, wp, nt, lw.moe.ne, lw.moe.r, topk, 0.0, 0)?;
                    }
                    Ok(())
                })();
                talks.trade_layer(r.talk, li, lw);
                ran?;
            }
            // All chunks and conversations route in stream order. Only the layer's expert lists need the picks on the host.
            unsafe { cu::memcpy_dtoh_async(&mut all_picks[..n * topk], at.picks, c.stream) }.map_err(derr)?;
            c.sync()?;
            arena.note(li, &all_picks[..n * topk]);
            let valid = |e: i32| e >= 0 && (e as usize) < lw.moe.ne;
            let mut order: Vec<usize> = Vec::with_capacity(lw.moe.ne);
            let mut lists: Vec<Vec<u32>> = vec![Vec::new(); lw.moe.ne];
            for (i, &e) in all_picks[..n * topk].iter().enumerate() {
                if valid(e) {
                    let e = e as usize;
                    if lists[e].is_empty() {
                        order.push(e);
                    }
                    lists[e].push(i as u32);
                }
            }
            order.sort_unstable_by(|&a, &b| lists[b].len().cmp(&lists[a].len()));
            arena.asked_by(li, &lists);
            arena.tier_asked(li, &lists, n);
            let per = if at.places != 0 { at.group } else { k.xg_per(&lw.moe, arena.slot, n.min(k.n_cap)).min(k.n_cap) };
            let io = GroupedIo {
                folded: at.folded,
                folded_h: at.folded,
                logits: at.logits,
                wts: at.wts,
                output: if at.pending != 0 && li + 1 < layers.len() {
                    GroupedOutput::Carry(at.pending)
                } else {
                    GroupedOutput::Inject(at.hyper, at.iw)
                },
                places: at.places,
            };
            let ahead = coming.contains(&true);
            brought[1] += coming.iter().zip(&lists).filter(|(c, l)| **c && l.is_empty()).count();
            let mut ran_ov = false;
            // If the whole layer has already landed, splitting it into hits and late units only adds launches.
            let landed = full && ahead && unsafe { cs::cuEventQuery(k.dma.done) }.result().is_ok();
            if overlap && !landed {
                // the experts there already run while the others are on their way
                let (mut hit_order, mut late_order, mut miss_order) = (Vec::with_capacity(order.len()), Vec::new(), Vec::new());
                let pass = arena.pass;
                for &e in &order {
                    match arena.map.get(&(((li as u32) << 16) | e as u32)) {
                        Some(&sl) => {
                            arena.last[sl as usize] = pass;
                            slot_of[e] = arena.buf.ptr + (sl as usize * arena.slot) as u64;
                            if coming[e] { late_order.push(e) } else { hit_order.push(e) }
                        }
                        None => miss_order.push(e),
                    }
                }
                brought[2] += miss_order.len();
                if !(late_order.is_empty() && miss_order.is_empty()) && (ahead || !hit_order.is_empty()) && arena.all_pinned(li, &miss_order) {
                    if !miss_order.is_empty() {
                        unsafe { cu::event::record(k.dma.ready, c.stream) }.map_err(derr)?;
                        unsafe { cs::cuStreamWaitEvent(k.dma.stream, k.dma.ready, 0) }.result().map_err(derr)?;
                        arena.admit_layer_on(li, &miss_order, &layer.moe.experts, d, c, k.dma.stream, &mut slot_of)?;
                        unsafe { cu::event::record(k.dma.done, k.dma.stream) }.map_err(derr)?;
                    }
                    late_order.append(&mut miss_order);
                    k.moe_grouped_inner(&lw.moe, &lists, &hit_order, &slot_of, n, per, Some((&late_order, k.dma.done)), io)?;
                    ran_ov = true;
                }
            }
            if !ran_ov {
                if ahead {
                    unsafe { cs::cuStreamWaitEvent(c.stream, k.dma.done, 0) }.result().map_err(derr)?;
                }
                arena.admit_layer(li, &order, &layer.moe.experts, d, c, &mut slot_of)?;
                k.moe_grouped_inner(&lw.moe, &lists, &order, &slot_of, n, per, None, io)?;
            }
        }
        if std::env::var_os("CMF_QWEN_PROF").is_some() {
            eprintln!("qwen4 cuda: {n} tokens of {} prompts read; experts brought before the routes {}, not picked of them {}, brought after {}", rows.len(), brought[0], brought[1], brought[2]);
        }
        Ok(())
    }

    /// What follows the layers, a conversation at a time: the drafters' rows, the last token's logits, the position.
    fn read_ends(&mut self, reads: &mut [Read<'_>], rows: &[usize], at: &ReadAt) -> Res<()> {
        let (mut row0, mut tap_row) = (0, 0);
        for (r, &n) in reads.iter_mut().zip(rows) {
            self.select(r.talk);
            let Self { k, head, lm, held, pos, mtp, flash, logits_pin, .. } = self;
            let k = &*k;
            let (d, s, c) = (&k.d, &k.s, k.c);
            let hyper = at.hyper + (row0 * d.w * 4) as u64;
            if let Some(f) = flash.as_mut() {
                let m_tap = dflash::Flash::kept(n);
                let tap0 = n - m_tap;
                if at.taps != 0 {
                    let (own, row) = f.taps();
                    unsafe { cu::memcpy_dtod_async(own, at.taps + (tap_row * row) as u64, m_tap * row, c.stream) }.map_err(derr)?;
                }
                for (a, b) in read_parts(m_tap, at.chunk) {
                    k.flash_tap_head(f, head.as_ref(), hyper + ((tap0 + a) * d.w * 4) as u64, b - a, a, false)?;
                }
                k.flash_keep(f, r.pos0, n)?;
                tap_row += m_tap;
            }
            if let Some(lg) = r.logits.as_deref_mut() {
                let (head, lm) = head.as_ref().zip(lm.as_ref()).ok_or("qwen4 cuda: this card does not hold the model's head")?;
                unsafe { cu::memcpy_dtod_async(s.hyper.ptr, hyper + ((n - 1) * d.w * 4) as u64, d.w * 4, c.stream) }.map_err(derr)?;
                k.head(head, lm, 1, lg, logits_pin.as_ref().filter(|_| k.up.is_some()))?;
            } else {
                c.sync()?;
            }
            // the draft head's rows, a chunk at a time as after a chunk's own pass
            for (t0, t1) in read_parts(n, at.chunk) {
                if mtp.is_none() {
                    break;
                }
                unsafe { cu::memcpy_dtod_async(s.hyper.ptr, hyper + (t0 * d.w * 4) as u64, (t1 - t0) * d.w * 4, c.stream) }.map_err(derr)?;
                k.put_rows(s.emb.ptr, &r.emb[t0 * d.h..t1 * d.h])?;
                mtp_keep_or_off(k, mtp, held, r.pos0 + t0, t1 - t0)?;
            }
            *pos = r.pos0 + n;
            row0 += n;
        }
        Ok(())
    }

    /// Run `n` tokens at positions `pos0..` through this segment's layers. `ple(layer)[token]` are a
    /// layer's n-gram table rows (empty = the layer's side input is skipped). With `hold` the pass is a
    /// window: at most `tape` rows, the state left as it was until `settle` keeps the rows that stand.
    /// After an `Err` the state is undefined: drop the device.
    /// `taken`: called once the input is on this card (a peer copy that has finished): the card before may
    /// then go on with its next part.
    #[allow(clippy::too_many_arguments)]
    fn run(&mut self, layers: &[Layer], input: In, ple: &dyn Fn(usize) -> Vec<Vec<f32>>, pos0: usize, hold: bool, out: Out, taken: Option<&dyn Fn()>, tap_slot: usize) -> Res<()> {
        let Self { k, layers: lws, head, lm, arena, maskb, held, pos, pending, want_trace, trace, mtp, l0, flash, tap_tx, tap_rx, launch_ms, lat, done_ev, head_ev, logits_pin, ids_pin, rows_pin, want_rows, rows_top, want_top, want_pen, ample, ple_slot, ple_stride, graphs, lean_rows, teacher, sched, lp, .. } =
            self;
        let t_run = Instant::now();
        let k = &*k;
        let (sched, lp) = (&*sched, lp.as_ref());
        let (d, s, c, q) = (&k.d, &k.s, k.c, k.q);
        let n = match &input {
            In::Emb(emb) => emb.len() / d.h,
            In::EmbDev(p) => p.n,
            In::Peer { n, .. } => *n,
        };
        let whole = match &input {
            In::Emb(emb) => emb.len() == n * d.h,
            In::EmbDev(_) | In::Peer { .. } => true,
        };
        if n == 0 || n > k.n_cap || !whole || layers.len() != lws.len() || pos0 != *pos {
            return Err(format!("qwen4 cuda: a chunk of {n} tokens at {pos0} (state at {})", *pos));
        }
        if hold && n > k.tape {
            return Err(format!("qwen4 cuda: a window of {n} rows, the tape holds {}", k.tape));
        }
        // a score is of rows that stand, one target a scored row: refused before the state moves
        if let Out::Score { from, targets, .. } = &out
            && (hold || *from > n || targets.len() != n - *from)
        {
            return Err(format!("qwen4 cuda: a score of rows {from}..{n} against {} targets{}", targets.len(), if hold { " in a window" } else { "" }));
        }
        // The last-loop cache is defined token by token: every pass of a token starts from the state the token
        // found, and pass 0 of the next token reads what this token's last pass left. A chunk walked layer by
        // layer would give every row's pass 0 the rows before it from pass 0, which is another function, and a
        // window would have to take back a token's last pass alone. So a step is one row that stands
        // (`Seg::chunk` says so to the caller, which cuts a prompt into rows).
        if lp.is_some_and(|l| l.last_loop) && (n != 1 || hold) {
            return Err(format!("qwen4 cuda: the last-loop cache takes one standing row a step, not {n}{}", if hold { " in a window" } else { "" }));
        }
        let _st = c.st.lock().unwrap();
        c.current()?;
        // a prompt goes on from an answer: its taps come where those that wait would pass through
        if n > SMALL_ROWS
            && let Some(f) = flash.as_mut()
        {
            k.flash_late(f)?;
        }
        if tap_slot == 0
            && let Some(tr) = tap_tx.as_ref()
            && tr.ack_armed.swap(false, std::sync::atomic::Ordering::AcqRel)
        {
            unsafe { cs::cuStreamWaitEvent(c.stream, tr.ack_ev, 0) }.result().map_err(derr)?;
        }
        // zero copy with swaps: the last window's hottest misses come into the arena before this pass
        if arena.zc_full && arena.zc_use.is_some() {
            if !std::mem::take(&mut arena.adapted) {
                arena.zc_adapt(c, layers, &k.d, &k.q)?;
            }
        }
        // An elastic arena makes the room this pass's attention caches grow into before it starts: a sequence from
        // position 0 gives the caches' cells back and the arena its slots, and a pass whose caches will not fit
        // beside `ELASTIC_MARGIN` takes the arena's last slots
        if arena.buf.vm.is_some() {
            if pos0 == 0 && !hold && !roomy(arena) {
                let mut back = 0u64;
                // caches of the whole window's size stay as they are (`ample_room`)
                for lw in lws.iter_mut().chain(mtp.as_mut().map(|m| &mut m.lw)) {
                    if let Mix::Qsa(a) = &mut lw.mix
                        && !*ample
                    {
                        back += k.qsa_shrink(a)?;
                    }
                }
                *held = held.saturating_sub(back);
                c.resident.fetch_sub(back.min(c.resident.load(Ordering::Relaxed)), Ordering::Relaxed);
                let got = arena.regrow();
                *held += got;
                c.resident.fetch_add(got, Ordering::Relaxed);
            }
            elastic_room(k, lws, mtp.as_ref(), arena, held, pos0 + n + 16, pos0 + n)?;
        }
        if let Some(rp) = rows_pin.as_mut() {
            rp.n = 0;
        }
        if let Some(rt) = rows_top.as_mut() {
            rt.n = 0;
        }
        if pending.take().is_some() {
            // a window nobody settled: its results are void
            for lw in lws.iter_mut() {
                if let Mix::Gdn(g) = &mut lw.mix {
                    g.dirty = false;
                }
                // in every extra pass's state too
                for set in &mut lw.alt {
                    if let MixS::Gdn { dirty, .. } = set {
                        *dirty = false;
                    }
                }
                if let Some(p) = &mut lw.ple {
                    p.dirty = false;
                }
            }
        }
        arena.pass += 1;
        if let Some(p) = &k.prof {
            let mut p = p.lock().unwrap();
            if n > 1 && p.steps > 0 {
                // the single tokens before this chunk get their own line
                let what = format!("{} single tokens to {pos0}", p.steps);
                p.report(arena, what);
            }
            p.t0 = Instant::now();
        }
        trace.clear();
        let tr = *want_trace;
        // a stage's row of the chunk's last token
        let last = |ptr: u64, width: usize| k.grab(ptr + ((n - 1) * width * 4) as u64, width);
        // the tokens' embedding rows on the host when this card takes another card's state (for the MTP fill)
        let mut peer_emb: Option<&[f32]> = None;
        // the inject that closes a block is folded into the norm launch that opens the next one
        // (CMF_QWEN_FUSE_INJ=0 keeps them apart); a layer's PLE reads the hyper state, so it flushes first
        let fuse = !tr && std::env::var("CMF_QWEN_FUSE_INJ").map(|v| v != "0").unwrap_or(true);
        // `CMF_QWEN_CUDA_GRAPH=1`: the step's runs of launches as graphs, when nothing in them waits for the host
        // (every MoE layer on the lean route the last time these rows ran without them) or reads a host pointer
        let tubes_lean = tube_lean_on() && k.tube_tbl.is_some() && lws.iter().all(|l| l.moe.all_tubes);
        let graph = graph_on()
            && tap_slot == 0
            // rows sent ahead come with events of another stream, which no graph takes
            && !matches!(input, In::EmbDev(_))
            && k.small(n)
            && !tr
            && !k.range
            && k.prof.is_none()
            && k.lean_mode == 1
            && lat.is_none()
            && !super::KT_ON.load(Ordering::Relaxed)
            && std::env::var_os("CMF_QWEN_LEAN_CHECK").is_none()
            // under zero copy with swaps an expert on its way is read in place until it lands, between passes
            && (arena.inflight.is_empty() || (arena.zc_full && arena.zc_use.is_some()))
            // every expert outside the arena mapped for the card (zero copy, `zc_full`) or held in 8-bit tubes
            // routes as a whole arena does: the units come from the address table, current before every capture and replay
            && (arena.zc_full || tubes_lean || (arena.zc.is_empty() && arena.whole()))
            && (whole_route() || tubes_lean)
            && lean_rows.contains(&(n, hold))
            && lws.iter().all(|l| {
                l.lat.is_none()
                    && (!l.moe.has_tubes || tubes_lean)
                    && !matches!(&l.mix, Mix::Gdn(g) if g.qkv.q8().is_none() || g.z.q8().is_none() || g.out.q8().is_none())
            });
        let qsa_long = if k.small(n) && pos0 + n >= (d.keep + 1) * d.cr { k.qsa_long(pos0 + n, n) } else { None };
        let qsa_fast = k.small(n)
            && !tr
            && !k.range
            && qsa_graph_on()
            && d.groups <= 8
            && d.hd <= 256
            && d.hd.is_multiple_of(32)
            && (d.kvh * d.hd).is_multiple_of(4)
            && (pos0 + n < (d.keep + 1) * d.cr || (graph && qsa_long.is_some()))
            && n * d.idim * 4 <= s.qo.bytes
            && n * d.kvh * d.hd * 4 <= s.z.bytes
            && lws.iter().all(|l| match &l.mix {
                Mix::Qsa(a) => {
                    pos0 + n <= a.cap && a.q.mv().is_some() && a.k.mv().is_some() && a.v.mv().is_some() && a.iqk.mv().is_some() && a.o.mv().is_some()
                }
                _ => true,
            });
        let ple_graph = graph && ple_graph_on() && n <= SMALL_ROWS;
        let tile_in_graph = ple_graph && matches!(input, In::Emb(_));
        let head_in_graph = ple_graph && matches!(out, Out::Rows(_)) && teacher.is_none() && head.is_some() && lm.is_some();
        let hits0 = k.lean_hits.load(Ordering::Relaxed);
        // a graph's n-gram rows are read before the step: where its runs break (or which PLE history buffers run)
        // is part of the signature
        let mut ple_rows: Vec<Option<Vec<Vec<f32>>>> = Vec::new();
        // (a looped stack takes them in a layer's first pass alone)
        let ple_late = ple_graph && arena.tier.is_some() && lp.is_none() && ple_late_on();
        let mut gr = GraphRun { on: graph, stream: c.stream, no: 0, rows: n, hold, sig: Vec::new(), state: 0 };
        if graph {
            // the address table is current before a capture: its refresh is a pageable upload
            arena.refresh_table(c)?;
            if qsa_fast {
                gr.sig.push((1u64 << 61) | 1 | (qsa_long.unwrap_or(0) as u64) << 1);
            }
            if tile_in_graph {
                gr.sig.push((1u64 << 60) | 1);
            }
            if head_in_graph {
                gr.sig.push((1u64 << 59) | 1);
            }
            if ple_graph {
                gr.sig.push((1u64 << 58) | 1);
            }
            // the units read the slots from the table at run time: under swaps the arena's changes need no new graph
            if !(arena.zc_full && arena.zc_use.is_some()) {
                gr.sig.push(arena.epoch);
            }
            for (li, lw) in lws.iter().enumerate() {
                let late = ple_late && lw.ple.is_some();
                let rows = lw.ple.as_ref().filter(|_| !late).map(|_| ple(li)).filter(|r| !r.is_empty());
                if rows.is_some() || late {
                    gr.sig.push((1u64 << 63) | (late as u64) << 32 | li as u64);
                    if ple_graph && let Some(p) = &lw.ple {
                        gr.sig.extend([p.hist.ptr, p.hist2.ptr]);
                    }
                }
                ple_rows.push(rows);
                // the recurrent state's buffers trade places every step
                match &lw.mix {
                    Mix::Gdn(g) => gr.sig.extend([g.s.ptr, g.s2.ptr, g.ring.ptr, g.ring2.ptr]),
                    Mix::Qsa(a) if qsa_fast => gr.sig.extend([a.keys.ptr, a.vals.ptr, a.ikraw.ptr, a.bkey.ptr]),
                    Mix::Qsa(_) => {}
                }
                // and so do those of every extra pass of a looped stack, each on its own: a run that visits the
                // layer in pass p read and wrote pass p's buffers
                for set in &lw.alt {
                    match set {
                        MixS::Gdn { s, s2, ring, ring2, .. } => gr.sig.extend([s.ptr, s2.ptr, ring.ptr, ring2.ptr]),
                        MixS::Qsa { keys, vals, ikraw, bkey, .. } if qsa_fast => gr.sig.extend([keys.ptr, vals.ptr, ikraw.ptr, bkey.ptr]),
                        MixS::Qsa { .. } => {}
                    }
                }
            }
            // the pass count and the cache policy fix which launches a run of the walk holds
            if let Some(l) = lp {
                gr.sig.push((1u64 << 62) | ((l.last_loop as u64) << 32) | l.passes as u64);
            }
        }
        let wait_done_ev = matches!(input, In::Peer { ev: Some(_), .. });
        let on_dev = if let In::EmbDev(p) = &input { Some(*p) } else { None };
        match input {
            In::EmbDev(p) => {
                c.wait_event(p.there)?;
                unsafe { cu::memcpy_dtod_async(s.emb.ptr, p.emb, n * d.h * 4, c.stream) }.map_err(derr)?;
                go!(c, q.tile, (blocks(n * d.h), 1), 256; s.emb.ptr, s.hyper.ptr, n as i32, d.h as i32, d.hc as i32);
                if tr {
                    trace.push(("embedding".into(), 0, last(s.emb.ptr, d.h)?));
                }
            }
            In::Emb(emb) => {
                k.put_rows(s.emb.ptr, emb)?;
                if !tile_in_graph {
                    go!(c, q.tile, (blocks(n * d.h), 1), 256; s.emb.ptr, s.hyper.ptr, n as i32, d.h as i32, d.hc as i32);
                }
                if tr {
                    trace.push(("embedding".into(), 0, last(s.emb.ptr, d.h)?));
                }
            }
            // the state the card before finished with (its stream was waited for), card to card
            In::Peer { from, ptr, ev, emb, .. } => {
                peer_emb = Some(emb);
                if let Some(ev) = ev {
                    c.wait_event(ev)?;
                }
                c.copy_from(s.hyper.ptr, from, ptr, n * d.w * 4)?;
                if taken.is_some() {
                    c.sync()?;
                }
            }
        }
        if let Some(f) = taken {
            f();
        }
        k.lap(0)?;
        if qsa_fast {
            k.put_u32_pin(s.qsa_pos.ptr, &[pos0 as u32])?;
        }
        // layer li's rows into their place on the card
        let send_ple = |li: usize, p: &PleW, rows: &[Vec<f32>]| -> Res<()> {
            if rows.len() != n || rows.iter().any(|r| r.len() != p.pin) {
                return Err("qwen4 cuda: unexpected PLE rows".into());
            }
            let slot = ple_slot[li].ok_or("qwen4 cuda: missing PLE slot")?;
            k.put_rows(s.ple_all.ptr + (slot * *ple_stride * 4) as u64, &rows.concat())
        };
        if ple_graph {
            for (li, lw) in lws.iter().enumerate() {
                if let (Some(p), Some(rows)) = (&lw.ple, ple_rows[li].as_ref()) {
                    send_ple(li, p, rows)?;
                }
            }
        }
        if tile_in_graph && gr.go(graphs)? {
            go!(c, q.tile, (blocks(n * d.h), 1), 256; s.emb.ptr, s.hyper.ptr, n as i32, d.h as i32, d.hc as i32);
        }
        k.aside.store(false, Ordering::Relaxed);
        let mut pend = false;
        for (step, &visit) in sched.iter().enumerate() {
            let (li, pass) = match visit {
                Visit::Layer { li, pass } => (li, pass),
                // one of the loop's own acts between two layers (the walk has them only under an adapter)
                act => {
                    let l = lp.ok_or("qwen4 cuda: a loop act in the walk of a stack without an adapter")?;
                    // it reads or writes the whole hyper state: the inject the block before left for the next
                    // norm launch lands first, and that norm then runs without one
                    if pend {
                        if gr.go(graphs)? {
                            k.inject(n)?;
                        }
                        pend = false;
                    }
                    if l.launches(act) && gr.go(graphs)? {
                        k.loop_act(l, act, n)?;
                    }
                    if tr {
                        match act {
                            Visit::Anchor => trace.push(("loop_anchor".into(), l.cs, last(l.anchor.ptr, d.w)?)),
                            Visit::Entry { pass } => trace.push((format!("loop_entry_p{pass}").into(), l.cs, last(s.hyper.ptr, d.w)?)),
                            Visit::Mix { pass, li, .. } => trace.push((format!("loop_mix_p{pass}").into(), li, last(s.hyper.ptr, d.w)?)),
                            _ => {}
                        }
                    }
                    continue;
                }
            };
            let (lw, layer) = (&mut lws[li], &layers[li]);
            if ple_late && lw.ple.is_some() {
                if std::mem::take(&mut pend) && gr.go(graphs)? {
                    k.inject(n)?;
                }
                gr.close(graphs)?;
            } else if lp.is_none() && talks::GRAPH_CUTS.contains(&li) {
                // the first layers' graph goes ahead of the others'
                gr.close(graphs)?;
            }
            // an extra pass under the per-loop cache runs the layer on that pass's own state, traded in here and
            // back after the visit (an `Err` in between ends the device: its callers drop it)
            let set = lp.map_or(0, |l| l.state_set(pass));
            if set > 0 {
                lw.swap_state(set - 1);
            }
            // under the last-loop cache a core layer's pass before the token's last leaves the recurrent state as
            // it found it
            let aside = lp.is_some_and(|l| l.aside[step]);
            // a stage's name in the trace: its own in pass 0, with the pass number in an extra pass
            let lab = |what: &'static str| pass_label(what, pass);
            if ple_late && let Some(p) = &lw.ple {
                // (the layers below run meanwhile)
                let rows = ple(li);
                send_ple(li, p, &rows)?;
                ple_rows[li] = Some(rows);
            }
            if let Some(p) = &mut lw.ple
                && let Some((o, &(_, at))) = on_dev.and_then(|o| o.ple.iter().find(|p| p.0 == li).map(|p| (o, p)))
            {
                if pend {
                    k.inject(n)?;
                    pend = false;
                }
                o.ple_sent.lock().unwrap().recv().map_err(|_| "qwen4 cuda: the prompt's n-gram rows stopped")?;
                c.wait_event(o.ple_there)?;
                k.ple_dev(p, at, n, hold, s.hyper.ptr)?;
                if tr {
                    trace.push((lab("post_ple"), li, last(s.hyper.ptr, d.w)?));
                }
                k.lap(1)?;
            } else if let Some(p) = &mut lw.ple
                && on_dev.is_none()
                && let rows = if graph { ple_rows[li].take().unwrap_or_default() } else { ple(li) }
                && !rows.is_empty()
            {
                if pend {
                    if gr.go(graphs)? {
                        k.inject(n)?;
                    }
                    pend = false;
                }
                if ple_graph {
                    let slot = ple_slot[li].ok_or("qwen4 cuda: missing PLE slot")?;
                    let ple_in_ptr = s.ple_all.ptr + (slot * *ple_stride * 4) as u64;
                    if gr.go(graphs)? {
                        k.ple_dev(p, ple_in_ptr, n, hold, s.hyper.ptr)?;
                    } else {
                        ple_moved(p, d, hold);
                    }
                } else {
                    // the rows come from the host: the run before ends here
                    gr.close(graphs)?;
                    k.ple(p, &rows, n, hold)?;
                }
                if tr {
                    trace.push((lab("post_ple"), li, last(s.hyper.ptr, d.w)?));
                }
                k.lap(1)?;
            }
            // the attention's half reads the state and leaves it; the experts' half lands both outputs
            let late = fuse && !tr && lp.is_none() && k.lands_late(&lw.attn, &lw.mlp, n);
            let before = pend;
            if gr.go(graphs)? {
                k.hc_mix_land(&lw.attn, s.hyper.ptr, n, pend, if late { Land::Later } else { Land::Now })?;
                if let Some(f) = flash.as_ref() {
                    k.flash_tap(f, *l0 + li, n)?;
                } else if let Some(tr) = tap_tx.as_ref() {
                    k.flash_tap_relay(tr, li, n, tap_slot)?;
                }
            }
            pend = false;
            if k.range {
                k.range("attn normed", li, s.normed_h.ptr, n * d.w)?;
                if !k.small(n) {
                    k.range("attn low", li, s.lowh.ptr, n * lw.attn.lr)?;
                }
                k.range("attn folded", li, s.folded_h.ptr, n * d.h)?;
            }
            if tr {
                trace.push((lab("attn_in"), li, last(s.folded.ptr, d.h)?));
            }
            k.lap(2)?;
            match &mut lw.mix {
                Mix::Gdn(g) => {
                    // `aside`: the pass writes the next state and ring beside the current ones, as a window
                    // does, and they are not made current: the pass after it reads the same state and writes
                    // over them. No window is open (the last-loop cache takes none), so nothing waits to settle.
                    let h = hold || aside;
                    if gr.go(graphs)? {
                        k.gdn(g, n, h)?;
                    } else {
                        gdn_moved(g, d, h);
                    }
                    if aside {
                        g.dirty = false;
                    }
                    if !k.small(n) {
                        k.range("gdn out", li, s.ofh.ptr, n * d.nv * d.dv)?;
                    }
                    k.lap(3)?;
                }
                Mix::Qsa(a) => {
                    if qsa_fast {
                        if gr.go(graphs)? {
                            k.qsa_graph(a, n, qsa_long, s.qsa_pos.ptr)?;
                        }
                    } else {
                        // its launches depend on the position
                        gr.close(graphs)?;
                        let grown = k.qsa(a, maskb, pos0, n)?;
                        *held += grown;
                        c.resident.fetch_add(grown, std::sync::atomic::Ordering::Relaxed);
                    }
                    if !k.small(n) {
                        k.range("qsa out", li, s.ofh.ptr, n * d.nh * d.hd)?;
                    }
                    k.lap(4)?;
                }
            }
            if tr {
                trace.push((lab("attn_out"), li, last(s.blk.ptr, d.h)?));
            }
            if !fuse && gr.go(graphs)? {
                k.inject(n)?;
            }
            if tr {
                trace.push((lab("post_attn"), li, last(s.hyper.ptr, d.w)?));
            }
            if gr.go(graphs)? {
                if late {
                    k.hc_mix_land(&lw.mlp, s.hyper.ptr, n, before, Land::Both)?;
                } else {
                    k.hc_mix_inj(&lw.mlp, s.hyper.ptr, n, fuse)?;
                }
            }
            if k.range {
                k.range("moe normed", li, s.normed_h.ptr, n * d.w)?;
                if !k.small(n) {
                    k.range("moe low", li, s.lowh.ptr, n * lw.mlp.lr)?;
                }
                k.range("moe folded", li, s.folded_h.ptr, n * d.h)?;
            }
            if tr {
                trace.push((lab("moe_in"), li, last(s.folded.ptr, d.h)?));
            }
            k.lap(2)?;
            match &lw.lat {
                Some(lt) => k.moe_lat(lt, layer, lat.as_mut().ok_or("qwen4 cuda: a latent layer without its bank")?, li, n)?,
                // a replayed run skips the host's part of the lean route too: the table is current, nothing lands
                None => {
                    if gr.go(graphs)? {
                        k.moe(&lw.moe, layer, li, arena, n, hold)?;
                        if pf_probe_on() {
                            pf_probe_step(c, s, d, layers, li, n, lw.moe.topk);
                        }
                    }
                }
            }
            if tr {
                trace.push((lab("moe_out"), li, last(s.blk.ptr, d.h)?));
            }
            if fuse {
                pend = true;
            } else if gr.go(graphs)? {
                k.inject(n)?;
            }
            if tr {
                trace.push((lab("post_moe"), li, last(s.hyper.ptr, d.w)?));
            }
            if set > 0 {
                lw.swap_state(set - 1);
            }
        }
        if pend && gr.go(graphs)? {
            k.inject(n)?;
        }
        if head_in_graph && gr.go(graphs)? {
            let (hh, lmh) = head.as_ref().zip(lm.as_ref()).ok_or_else(|| "qwen4 cuda: this card does not hold the model's head".to_string())?;
            k.head_rows_launch(hh, lmh, n, 0, false)?;
            if let Some(f) = flash.as_ref() {
                k.flash_tap_head(f, None, 0, n, 0, true)?;
            }
        }
        gr.close(graphs)?;
        if graph_on() && !graph {
            // every MoE call of the walk: a looped stack calls a core layer's once a pass
            let moe_calls = sched.iter().filter(|v| matches!(v, Visit::Layer { .. })).count();
            if k.lean_hits.load(Ordering::Relaxed) - hits0 == moe_calls {
                lean_rows.insert((n, hold));
            } else {
                lean_rows.remove(&(n, hold));
            }
        }
        *launch_ms = t_run.elapsed().as_secs_f64() * 1e3;
        arena.tier_ship()?;
        let tail = || head.as_ref().zip(lm.as_ref()).ok_or_else(|| "qwen4 cuda: this card does not hold the model's head".to_string());
        let mut deferred_ids: Option<&mut Vec<u32>> = None;
        // the rows the head reads, for a drafter that taps them; a window's head mixes them itself
        if let Some(f) = flash.as_ref().filter(|_| !matches!(out, Out::Rows(_))) {
            k.flash_tap_head(f, head.as_ref(), s.hyper.ptr, n, 0, false)?;
        }
        match out {
            Out::Last(lg) => {
                let (head, lm) = tail()?;
                k.head(head, lm, n, lg, logits_pin.as_ref().filter(|_| k.up.is_some()))?;
                if tr {
                    trace.push(("head_in".into(), layers.len(), k.grab(s.folded.ptr, d.h)?));
                    trace.push(("logits".into(), layers.len(), lg.clone()));
                }
            }
            Out::Rows(ids) => {
                if !head_in_graph {
                    let (head, lm) = tail()?;
                    k.head_rows_launch(head, lm, n, 0, false)?;
                    if let Some(f) = flash.as_ref() {
                        k.flash_tap_head(f, None, 0, n, 0, true)?;
                    }
                }
                if n <= SMALL_ROWS && teacher.is_none() && !tr && k.prof.is_none() && let Some(pin) = ids_pin.as_ref() {
                    // SAFETY: `pin` is owned by `Seg`, holds `SMALL_ROWS * 4` pinned bytes, and `head_ev` is synchronized below before `ids` is read.
                    let dst = unsafe { std::slice::from_raw_parts_mut(pin.ptr as *mut i32, n) };
                    if let Some(ask) = want_top.filter(|_| hold && n <= ROWS_KEPT) {
                        if rows_top.is_none() {
                            *rows_top = RowsTop::new();
                        }
                        if let Some(rt) = rows_top.as_mut() {
                            rt.tag += 1;
                            let (t, [b0, b1, b2, b3]) = (ask.temperature, ask.bar);
                            let (rows, best) = k.rows_drawn(rt, n, &[(0, n, want_pen.as_ref())])?;
                            go!(c, k.q.rows_top, (TOP_PARTS as u32, n as u32), 256;
                                rows, best, rt.dev.ptr, d.vocab as i32, 1.0f32 / t, rt.deep * t, 30.0f32 * t, rt.tag, b0, b1, b2, b3);
                            let bytes = n * std::mem::size_of::<TopRow>();
                            // SAFETY: the block holds `ROWS_KEPT` rows; `head_ev` below is waited for before they are read
                            let to = unsafe { std::slice::from_raw_parts_mut(rt.pin.ptr as *mut u8, bytes) };
                            unsafe { cu::memcpy_dtoh_async(to, rt.dev.ptr, c.stream) }.map_err(derr)?;
                            (rt.n, rt.asks) = (n, [Some(ask); ROWS_KEPT]);
                        }
                    }
                    unsafe { cu::memcpy_dtoh_async(dst, s.ids.ptr, c.stream) }.map_err(derr)?;
                    unsafe { cu::event::record(*head_ev, c.stream) }.map_err(derr)?;
                    deferred_ids = Some(ids);
                    if *want_rows && hold && n <= ROWS_KEPT && rows_top.as_ref().is_none_or(|t| t.n == 0) {
                        if rows_pin.is_none() {
                            *rows_pin = RowsPin::new(d.vocab);
                        }
                        if let Some(rp) = rows_pin.as_mut() {
                            // off the main stream, which goes on to the drafter's cache; a row nobody drew from may be
                            // overwritten by the next draft while it is copied, and the next window sends its own
                            unsafe { cs::cuStreamWaitEvent(k.dma.stream, *head_ev, 0) }.result().map_err(derr)?;
                            for r in 0..n {
                                // SAFETY: row r of the block; the copies of the window before ended ahead of these on the same stream
                                let dst = unsafe { std::slice::from_raw_parts_mut((rp.pin.ptr as *mut f32).add(r * d.vocab), d.vocab) };
                                unsafe { cu::memcpy_dtoh_async(dst, s.out.ptr + (r * d.vocab * 4) as u64, k.dma.stream) }.map_err(derr)?;
                                unsafe { cu::event::record(rp.ev[r], k.dma.stream) }.map_err(derr)?;
                            }
                            (rp.n, rp.held) = (n, u32::MAX);
                        }
                    }
                } else {
                    let mut got = vec![0i32; n];
                    unsafe { cu::memcpy_dtoh_async(got.as_mut_slice(), s.ids.ptr, c.stream) }.map_err(derr)?;
                    c.sync()?;
                    ids.clear();
                    ids.extend(got.iter().map(|&i| i.max(0) as u32));
                }
            }
            Out::Score { from, targets, lp, arg } => {
                let (head, lm) = tail()?;
                k.head_rows_score(head, lm, n, from, targets, lp, arg, logits_pin.as_ref().filter(|_| k.up.is_some()))?
            }
            Out::None => c.sync()?,
            Out::Pipe => c.record_event(*done_ev)?,
        }
        k.lap(9)?;
        // the teacher dump (`CMF_QWEN_TEACHER_DUMP`): the rows of a pass that stands, before the MTP fill writes `hyper`
        if !hold && let Some(t) = teacher.as_mut() {
            match head.as_ref().zip(lm.as_ref()) {
                Some((hh, lmh)) => t.pass(k, hh, lmh, pos0, n, held)?,
                None => t.moved(pos0),
            }
        }
        // the last of several cards: the MTP fill (here, or in the window's settle) pairs the final states with the
        // embedding rows, which only the first card took
        if mtp.is_some()
            && mtp_fill()
            && let Some(e) = peer_emb.filter(|e| e.len() >= n * d.h)
        {
            k.put_rows(s.emb.ptr, &e[..n * d.h])?;
        }
        // the block drafter's context: a window's rows before it is known which of them stand
        if let Some(f) = flash.as_mut() {
            k.flash_recv_taps(f, tap_rx, n, tap_slot, wait_done_ev)?;
            k.flash_keep(f, pos0, n)?;
        }
        if let Some(ids) = deferred_ids {
            unsafe { cu::event::synchronize(*head_ev) }.map_err(derr)?;
            // SAFETY: `ids_pin` holds `SMALL_ROWS * 4` pinned bytes populated above and `head_ev` has completed.
            let src = unsafe { std::slice::from_raw_parts(ids_pin.as_ref().unwrap().ptr as *const i32, n) };
            ids.clear();
            ids.extend(src.iter().map(|&i| i.max(0) as u32));
        }
        if hold {
            *pending = Some((pos0, n));
        } else {
            *pos = pos0 + n;
            mtp_keep_or_off(k, mtp, held, pos0, n)?;
            k.lean_flip.fetch_xor(true, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(p) = &k.prof {
            let mut p = p.lock().unwrap();
            if hold {
                p.report(arena, format!("{n} rows at {pos0} (window)"));
            } else if n > 1 {
                p.report(arena, format!("{n} tokens at {pos0}"));
            } else {
                p.steps += 1;
                if p.steps >= 64 {
                    let what = format!("{} single tokens to {}", p.steps, pos0 + 1);
                    p.report(arena, what);
                }
            }
            if let Some(bank) = lat.as_mut()
                && (n > 1 || p.steps == 0)
            {
                bank.report();
            }
        }
        if let Some(bank) = lat.as_mut()
            && bank.prof.is_some()
            && n > 1
        {
            bank.save();
        }
        Ok(())
    }
}

impl Seg {
    /// Keep the first `m` rows of the window `spec` ran: the recurrent state
    /// and the histories move on by `m` tokens, and the logits of row `m - 1`
    /// come back. `Ok(false)`: the window is too long for a partial settle
    /// (nothing changed; run the `m` tokens again with `forward`).
    fn settle(&mut self, m: usize, logits: Option<&mut Vec<f32>>, sync: bool) -> Res<bool> {
        let Self { k, layers: lws, head, lm, held, pending, pos, mtp, flash, logits_pin, teacher, settle_graphs, talks, .. } = self;
        let k = &*k;
        let (d, s, c, q) = (&k.d, &k.s, k.c, k.q);
        let Some((pos0, n)) = pending.take() else {
            return Err("qwen4 cuda: no window to settle".into());
        };
        if m == 0 || m > n || pos0 != *pos {
            return Err(format!("qwen4 cuda: settle {m} of {n} rows at {pos0} (state at {})", *pos));
        }
        let part = m < n;
        if part && n > k.tape {
            return Ok(false);
        }
        // a part of a joint window: its rows of the tapes start further on, and no recorded settle is its own
        let joint = talks.part_row();
        let row = |width: usize| (joint.unwrap_or(0) * width * 4) as u64;
        let fast_accept = !part && logits.is_none() && mtp.is_none() && !sync;
        let _st = if fast_accept {
            None
        } else {
            let st = c.st.lock().unwrap();
            c.current()?;
            Some(st)
        };
        let apply_state = |lws: &mut [LayerW], launch: bool| -> Res<()> {
            for lw in lws.iter_mut() {
                // the layer's own state, then that of every extra pass of a looped stack, traded in for its turn: each
                // pass of the window wrote its own tape and its own next state, and each moves on by the same `m`
                // rows, so every set holds the same positions after the settle
                for set in 0..=lw.alt.len() {
                    if set > 0 {
                        lw.swap_state(set - 1);
                    }
                    if let Mix::Gdn(g) = &mut lw.mix
                        && g.dirty
                    {
                        if launch && part {
                            if d.kk > 1 {
                                let cap = d.kk - 1;
                                go!(c, q.hist, (blocks(cap * d.c_dim), 1), 256;
                                    g.ring.ptr, g.t_s1.ptr + row(d.c_dim), g.ring2.ptr, cap as i32, d.c_dim as i32, m as i32);
                            }
                            scan(c, c.stream, q, d, g.t_mix.ptr + row(d.c_dim), g.t_gb.ptr + row(2 * d.nv), g.s.ptr, g.s2.ptr, s.qo.ptr, m, (s.qq.ptr, s.qq.bytes))?;
                        }
                        std::mem::swap(&mut g.s, &mut g.s2);
                        if d.kk > 1 {
                            std::mem::swap(&mut g.ring, &mut g.ring2);
                        }
                        g.dirty = false;
                    }
                    if set > 0 {
                        lw.swap_state(set - 1);
                    }
                }
                if let Some(p) = &mut lw.ple
                    && p.dirty
                {
                    let cap = (d.ple_k - 1) * d.ple_dil;
                    if cap > 0 {
                        if launch && part {
                            go!(c, q.hist, (blocks(cap * d.w), 1), 256;
                                p.hist.ptr, p.t_normed.ptr + row(d.w), p.hist2.ptr, cap as i32, d.w as i32, m as i32);
                        }
                        std::mem::swap(&mut p.hist, &mut p.hist2);
                    }
                    p.dirty = false;
                }
            }
            Ok(())
        };
        if part && joint.is_none() && graph_on() && settle_graph_on() && !super::KT_ON.load(Ordering::Relaxed) {
            let mut sig = Vec::new();
            for (li, lw) in lws.iter_mut().enumerate() {
                for set in 0..=lw.alt.len() {
                    if set > 0 {
                        lw.swap_state(set - 1);
                    }
                    if let Mix::Gdn(g) = &lw.mix
                        && g.dirty
                    {
                        sig.extend([li as u64, set as u64, g.s.ptr, g.s2.ptr, g.ring.ptr, g.ring2.ptr]);
                    }
                    if set > 0 {
                        lw.swap_state(set - 1);
                    }
                }
                if let Some(p) = &lw.ple
                    && p.dirty
                    && (d.ple_k - 1) * d.ple_dil > 0
                {
                    sig.extend([(1u64 << 63) | li as u64, p.hist.ptr, p.hist2.ptr]);
                }
            }
            if sig.is_empty() {
                apply_state(lws, true)?;
            } else if let Some((_, gr, _)) = settle_graphs.get(&m).and_then(|v| v.iter().find(|(s, _, _)| *s == sig)) {
                unsafe { cs::cuGraphLaunch(gr.0, c.stream) }.result().map_err(derr)?;
                apply_state(lws, false)?;
            } else {
                let batch_ok = settle_batch_on()
                    && d.dk == 128
                    && d.dv.is_multiple_of(16)
                    && d.nk > 0
                    && d.nv.is_multiple_of(d.nk)
                    && m <= SCAN_B_MIN;
                let mut tbls = Vec::new();
                let (mut gdn_hist, mut gdn_scan, mut ple_hist) = (Vec::<u64>::new(), Vec::<u64>::new(), Vec::<u64>::new());
                if batch_ok {
                    for lw in lws.iter_mut() {
                        for set in 0..=lw.alt.len() {
                            if set > 0 {
                                lw.swap_state(set - 1);
                            }
                            if let Mix::Gdn(g) = &lw.mix
                                && g.dirty
                            {
                                if d.kk > 1 {
                                    gdn_hist.extend([g.ring.ptr, g.t_s1.ptr, g.ring2.ptr]);
                                }
                                gdn_scan.extend([g.t_mix.ptr, g.t_gb.ptr, g.s.ptr, g.s2.ptr]);
                            }
                            if set > 0 {
                                lw.swap_state(set - 1);
                            }
                        }
                        if let Some(p) = &lw.ple
                            && p.dirty
                            && (d.ple_k - 1) * d.ple_dil > 0
                        {
                            ple_hist.extend([p.hist.ptr, p.t_normed.ptr, p.hist2.ptr]);
                        }
                    }
                    if !gdn_hist.is_empty() {
                        tbls.push(Buf::from_slice(&gdn_hist)?);
                    }
                    if !gdn_scan.is_empty() {
                        tbls.push(Buf::from_slice(&gdn_scan)?);
                    }
                    if !ple_hist.is_empty() {
                        tbls.push(Buf::from_slice(&ple_hist)?);
                    }
                }
                let cap = CaptureGuard::begin(c.stream)?;
                if batch_ok {
                    let mut ti = 0usize;
                    if !gdn_hist.is_empty() {
                        let ng = gdn_hist.len() / 3;
                        let gcap = d.kk - 1;
                        go!(c, q.hist_batch, (blocks(gcap * d.c_dim), ng as u32), 256;
                            tbls[ti].ptr, ng as i32, gcap as i32, d.c_dim as i32, m as i32);
                        ti += 1;
                    }
                    if !gdn_scan.is_empty() {
                        let ng = gdn_scan.len() / 4;
                        go!(c, q.gdn_settle_p, ((ng * d.nv) as u32, (d.dv / 16) as u32), 128;
                            tbls[ti].ptr, ng as i32, m as i32, d.c_dim as i32, d.nv as i32, d.nk as i32, d.dk as i32, d.dv as i32);
                        ti += 1;
                    }
                    if !ple_hist.is_empty() {
                        let np = ple_hist.len() / 3;
                        let pcap = (d.ple_k - 1) * d.ple_dil;
                        go!(c, q.hist_batch, (blocks(pcap * d.w), np as u32), 256;
                            tbls[ti].ptr, np as i32, pcap as i32, d.w as i32, m as i32);
                    }
                    apply_state(lws, false)?;
                } else {
                    apply_state(lws, true)?;
                }
                let gr = cap.end()?;
                unsafe { cs::cuGraphLaunch(gr.0, c.stream) }.result().map_err(derr)?;
                let v = settle_graphs.entry(m).or_default();
                if v.len() >= GRAPH_SIGS {
                    v.remove(0);
                }
                v.push((sig, gr, tbls));
            }
        } else if part
            && joint.is_some()
            && settle_batch_on()
            && d.dk == 128
            && d.dv.is_multiple_of(16)
            && d.nk > 0
            && d.nv.is_multiple_of(d.nk)
            && m <= SCAN_B_MIN
            && lws.iter().all(|l| l.alt.is_empty())
            && let Some(table) = talks.settle_table(lws.len())
        {
            // a part of a joint window moves all its layers in three launches too: from its own rows of the tapes
            let (mut hist, mut state, mut ple) = (Vec::<u64>::new(), Vec::<u64>::new(), Vec::<u64>::new());
            for lw in lws.iter() {
                if let Mix::Gdn(g) = &lw.mix
                    && g.dirty
                {
                    if d.kk > 1 {
                        hist.extend([g.ring.ptr, g.t_s1.ptr + row(d.c_dim), g.ring2.ptr]);
                    }
                    state.extend([g.t_mix.ptr + row(d.c_dim), g.t_gb.ptr + row(2 * d.nv), g.s.ptr, g.s2.ptr]);
                }
                if let Some(p) = &lw.ple
                    && p.dirty
                    && (d.ple_k - 1) * d.ple_dil > 0
                {
                    ple.extend([p.hist.ptr, p.t_normed.ptr + row(d.w), p.hist2.ptr]);
                }
            }
            let (at_state, at_ple) = (table + 8 * hist.len() as u64, table + 8 * (hist.len() + state.len()) as u64);
            k.put_pin(table, &[hist.as_slice(), state.as_slice(), ple.as_slice()].concat())?;
            if !hist.is_empty() {
                let cap = d.kk - 1;
                go!(c, q.hist_batch, (blocks(cap * d.c_dim), (hist.len() / 3) as u32), 256;
                    table, (hist.len() / 3) as i32, cap as i32, d.c_dim as i32, m as i32);
            }
            if !state.is_empty() {
                let ng = state.len() / 4;
                go!(c, q.gdn_settle_p, ((ng * d.nv) as u32, (d.dv / 16) as u32), 128;
                    at_state, ng as i32, m as i32, d.c_dim as i32, d.nv as i32, d.nk as i32, d.dk as i32, d.dv as i32);
            }
            if !ple.is_empty() {
                let cap = (d.ple_k - 1) * d.ple_dil;
                go!(c, q.hist_batch, (blocks(cap * d.w), (ple.len() / 3) as u32), 256;
                    at_ple, (ple.len() / 3) as i32, cap as i32, d.w as i32, m as i32);
            }
            apply_state(lws, false)?;
        } else {
            apply_state(lws, true)?;
        }
        // the logits of row m - 1 (the segment with the head)
        match logits {
            Some(logits) if n <= SMALL_ROWS => k.logits_out(s.out.ptr + ((m - 1) * d.vocab * 4) as u64, logits, logits_pin.as_ref())?,
            Some(logits) => {
                let (head, lm) = head.as_ref().zip(lm.as_ref()).ok_or_else(|| "qwen4 cuda: this card does not hold the model's head".to_string())?;
                k.head(head, lm, m, logits, logits_pin.as_ref().filter(|_| k.up.is_some()))?;
            }
            None => {
                if sync {
                    c.sync()?;
                }
            }
        }
        *pos = pos0 + m;
        if let Some(f) = flash.as_mut() {
            f.stand(pos0 + m);
        }
        // a window's rows are not dumped: the teacher's sequence has a gap from here
        if let Some(t) = teacher.as_mut() {
            t.moved(pos0);
        }
        // the rows that stand fill the head's cache at their positions
        mtp_keep_or_off(k, mtp, held, pos0, m)?;
        k.lean_flip.fetch_xor(true, std::sync::atomic::Ordering::Relaxed);
        Ok(true)
    }
}
