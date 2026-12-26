//! Mistral 5 / NemoChonk (`mistral_large5`) on CUDA, beside the hybrid arm whose
//! quantized matvecs, grouped MoE kernels, and repacked card layouts it borrows
//! (`crate::nemochonk` defines the exact semantics).
//!
//! Architecture:
//! * Wide Residual (`num_residuals = 3`): `nc_wide_read_norm`, `nc_wide_read_norm2`, `nc_wide_write`.
//! * Gated Delta Product (`num_householder = 3`): depthwise causal conv1d + SiLU (`nc_gdp_conv_silu`),
//!   register-resident recurrence `S[Dv, Dk]` + bounded decay + fused `RMSNormGated(norm_before_gate=false)`
//!   (`nc_gdp_scan`).
//! * DSA Sparse MQA (`n_kv_heads = 1`, `NoPE`): FP16 K/V/IK caches (`nc_dsa_kv_put`),
//!   LayerNorm indexer (`nc_layernorm`, `nc_dsa_indexer_score`, `nc_dsa_indexer_select`),
//!   sparse/dense causal attention (`nc_dsa_attn`).
//! * Shortcut Latent MoE + Clamped ReLU²: sigmoid router + bias (`logit` or `score` space),
//!   CUDA-graph-friendly decode job build (`nc_router_topk_jobs`), grouped prefill (`nc_moe_group`),
//!   and 3-tier expert placement (VRAM arena -> mapped pinned/VMM `HostArena` -> optional CPU `Pool`).

use super::super::htod;
use super::*;
use crate::glm_loop::No;
use crate::nemochonk::{Cfg, Check, FfnBlock, Globals, Layer, LogitRows, Mixer, Round, clamped_relu2};
use crate::nemochonk_host::{
    ExpertBytes, cpu_exact_decode, eval_host_split, hold_experts, host_pool, load_nc_profile, nc_profile_load_path, read_cold,
    release_experts, stage_in_turn,
};
use crate::nemochonk_talks::{self as talks, Card, Draft, Model, Part, Seg, Stack};
use crate::glm_loop_talks::Seats;
use crate::pool::Pool;
use crate::qtensor::QTensor;
use std::collections::HashMap;
use std::sync::Mutex;
use lanes::Lane;
use std::sync::atomic::Ordering;

mod lanes;
mod movers;
mod pool;
mod places;
mod span;
mod topics;

/// The experts `nemochonk_host` holds, pinned for the card.
pub(super) fn pin_held(model: &Arc<CmfModel>) {
    span::pin(model);
}

const SRC: &str = include_str!("../nemochonk.cu");

pub(crate) fn spec_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("CMF_NC_SPEC").as_deref() != Ok("0")
            && std::env::var("CMF_MTP").as_deref() != Ok("0")
    })
}

fn mtp_h_post() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("CMF_NC_MTP_H").as_deref(), Ok("pre")))
}

fn mtp_h_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_MTP_ORDER").as_deref() == Ok("he"))
}

fn bmax() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let by_card = match super::super::card_total() >> 30 {
            g if g >= 40 => 512,
            // four V100: 13 % faster over 1500 tokens than 256, 6 % over 3300; 64 and 512 are slower than both
            _ => 128,
        };
        std::env::var("CMF_NC_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .or_else(span::block_rows)
            .map_or(by_card, |n| n.clamp(NMAX, 2048))
    })
}

fn nc_graphs_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("CMF_NC_GRAPH").as_deref() != Ok("0")
            && std::env::var("CMF_CUDA_GRAPH").as_deref() != Ok("0")
            && !prof()
    })
}

fn prof() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_PROF").as_deref() == Ok("1"))
}

/// `CMF_NC_PDL=1`: programmatic dependent launch (compute capability 9 and up), a kernel starts while the one before it
/// drains. Off until it is measured on such a card.
fn pdl_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("CMF_NC_PDL").as_deref() == Ok("1") && super::super::cc_major() >= 9;
        if on {
            super::super::pdl_set(true);
        }
        on
    })
}

/// Whether the experts' matrices take the kernels that read their jobs and weights before the wait for the kernel
/// ahead (`hy_mmpkp`). Not under [`pdl_on`]: the router's kernel writes those jobs just before.
fn exp_pf() -> bool {
    pf_on() && !pdl_on()
}

fn host_cpu_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_HOST_CPU").as_deref() == Ok("1"))
}

fn host_gpu_decode() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_HOST_GPU").as_deref() == Ok("1"))
}

fn exp_cache_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_EXP_CACHE").as_deref() != Ok("0"))
}

fn cache_admit_hits() -> u32 {
    static H: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *H.get_or_init(|| {
        std::env::var("CMF_NC_CACHE_ADMIT")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .map_or(2, |n| n.clamp(1, 8))
    })
}

/// `CMF_NC_CACHE_AGE=N` (default 160): the use counts of a layer's experts are
/// halved every N picks a slot. A smaller N forgets sooner, so more experts move
/// between host memory and the cards.
fn cache_age() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("CMF_NC_CACHE_AGE")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map_or(160, |n| n.clamp(1, 1024))
    })
}

/// Which experts the cards hold: those used most of late (`heat`, a count that fades over [`HEAT_STEPS`] steps, with a
/// little of the long record in it), by default over several cards under 40 GB (measured on four V100);
/// `CMF_NC_CACHE_POLICY=lfu` or a `CMF_NC_CACHE_AGE`, and elsewhere: whole counts, halved now and then.
fn cache_policy_heat() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("CMF_NC_CACHE_POLICY").as_deref() {
        Ok("heat") => true,
        Ok(_) => false,
        Err(_) => std::env::var_os("CMF_NC_CACHE_AGE").is_none() && span::by_default(),
    })
}

fn heat_env(name: &str, or: f32) -> f32 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(or)
}

/// How many steps a use stays warm: after this many it counts for 1/e.
fn heat_steps() -> f32 {
    static N: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *N.get_or_init(|| heat_env("CMF_NC_HEAT_STEPS", 30.0).clamp(1.0, 4096.0))
}

/// How much warmer than the one it replaces an expert must be.
fn heat_margin() -> f32 {
    static N: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *N.get_or_init(|| heat_env("CMF_NC_HEAT_MARGIN", 1.3).clamp(1.0, 16.0))
}

/// Moves a layer may start in one step.
fn heat_cap() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| heat_env("CMF_NC_HEAT_CAP", 8.0).clamp(1.0, 64.0) as usize)
}

/// Rows of a usual step: this many tokens of a prompt fade the counts as one step does.
const HEAT_ROWS: f32 = 2.7;
/// The long record fades over this many steps; a profile starts it as if it had just been made.
const HEAT_OLD: f32 = 3000.0;
/// What a use of the long record counts for beside one of late: enough to order what has not been asked for lately.
const HEAT_LONG: f32 = 0.0004;

fn cache_policy_tinylfu() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("CMF_NC_CACHE_POLICY").as_deref(), Ok("lru")))
}

fn wmma_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_WMMA").as_deref() != Ok("0"))
}

fn tp_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_TP").as_deref() != Ok("0"))
}

fn async_promo_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_ASYNC_PROMO").as_deref() != Ok("0"))
}

fn moe_overlap_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_MOE_OVERLAP").as_deref() != Ok("0"))
}

/// `CMF_NC_PREFETCH=1`: experts a later layer may want are sent to the cards
/// ahead of it. Off by default: the copies hold up the cards' own work.
fn prefetch_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_PREFETCH").as_deref() == Ok("1"))
}

fn prefetch_lookahead() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CMF_NC_PREFETCH_LOOKAHEAD")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1)
            .clamp(1, 4)
    })
}

fn prefetch_m() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CMF_NC_PREFETCH_M")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16)
            .clamp(1, 32)
    })
}

fn prefetch_max() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CMF_NC_PREFETCH_MAX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4)
            .clamp(1, 16)
    })
}

fn prefetch_min_layer() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CMF_NC_PREFETCH_MIN_LAYER")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16)
    })
}

fn cache_slots_override() -> Option<usize> {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CMF_NC_CACHE_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
    })
}

fn dynamic_slots_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_DYNAMIC_SLOTS").as_deref() != Ok("0"))
}

fn nc_profile_save_path() -> Option<std::path::PathBuf> {
    std::env::var("CMF_NC_PROFILE_SAVE")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && s != "0")
        .map(std::path::PathBuf::from)
}

/// How many of `slots` each layer gets, from its experts' recorded use: as
/// many as it has among the `slots` most used experts of all the layers. What
/// a short record leaves over is spread evenly.
fn slots_by_use(rows: &[&[u64]], slots: usize) -> Vec<f64> {
    let mut used: Vec<(u64, usize)> =
        rows.iter().enumerate().flat_map(|(l, row)| row.iter().filter(|&&c| c > 0).map(move |&c| (c, l))).collect();
    used.sort_unstable_by(|a, b| b.cmp(a));
    used.truncate(slots);
    let mut share = vec![(slots - used.len()) as f64 / rows.len().max(1) as f64; rows.len()];
    for &(_, l) in &used {
        share[l] += 1.0;
    }
    share
}

/// Compact files already round expert widths to tiles of 256 neurons.
/// Keep their natural slot sizes instead of rounding them up a second
/// time. For many distinct sizes keep the coarser classes, so that an
/// incoming expert still has enough interchangeable slots to choose from.
fn size_slots(need: &mut [Vec<usize>], largest: usize, compact: bool) {
    if compact {
        let sizes: std::collections::HashSet<_> = need.iter().flatten().copied().collect();
        if sizes.len() <= 32 {
            return;
        }
    }
    let step = (largest / 16).next_multiple_of(4096).max(4096);
    for b in need.iter_mut().flatten() {
        *b = b.next_multiple_of(step).min(largest);
    }
}

/// Slots for experts of different widths, by card and layer: the experts in the order of their use (`used`), each with
/// a slot of its own size (`need`) on the card that holds the least of its layer, until nothing fits; `most` slots a
/// layer.
fn slots_by_size(need: &[Vec<usize>], used: Option<&[Vec<u64>]>, room: &[usize], most: usize) -> Vec<Vec<Vec<usize>>> {
    let count = |l: usize, e: usize| used.and_then(|u| u.get(l)?.get(e)).copied().unwrap_or(0);
    let mut order: Vec<(std::cmp::Reverse<u64>, usize, usize)> =
        need.iter().enumerate().flat_map(|(l, n)| (0..n.len()).map(move |e| (std::cmp::Reverse(count(l, e)), e, l))).collect();
    order.sort_unstable();
    let mut out = vec![vec![Vec::new(); need.len()]; room.len()];
    let mut left = room.to_vec();
    let mut held = vec![vec![0usize; need.len()]; room.len()];
    for (_, e, l) in order {
        let b = need[l][e];
        if out.iter().map(|c| c[l].len()).sum::<usize>() >= most {
            continue;
        }
        let share = |k: usize| held[k][l] as f64 / room[k].max(1) as f64;
        if let Some(k) = (0..room.len()).filter(|&k| left[k] >= b).min_by(|&a, &b| share(a).total_cmp(&share(b))) {
            left[k] -= b;
            held[k][l] += b;
            out[k][l].push(b);
        }
    }
    out
}

// Copy only counters while holding the cache locks. Serializing 18k entries
// and replacing the file must not stall the next token or a cache promotion.
type Profile = Vec<(usize, Vec<u64>)>;

fn snapshot(layers: &[LayerD]) -> Profile {
    layers.iter().enumerate().filter_map(|(li, ld)| {
        let FfnD::Moe(m) = &ld.ffn else { return None };
        Some((li, m.cache.as_ref()?.lock().unwrap().prof_counts.clone()))
    }).collect()
}

fn save_nc_profile(path: &std::path::Path, profile: &Profile) -> std::io::Result<()> {
    use std::fmt::Write as _;
    let mut out = String::from("# nc_profile v1\n");
    let mut total = 0u64;
    for (li, counts) in profile {
        for (e, &cnt) in counts.iter().enumerate() {
            if cnt > 0 {
                let _ = writeln!(out, "{li}\t{e}\t{cnt}");
                total = total.saturating_add(cnt);
            }
        }
    }
    if total == 0 {
        return Ok(());
    }
    let tmp = path.with_extension("nc_profile.tmp");
    std::fs::write(&tmp, out)?;
    std::fs::rename(&tmp, path)?;
    tracing::info!("mistral_large5: saved routing profile {} ({total} picks)", path.display());
    Ok(())
}

fn prefetch_q() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CMF_NC_PREFETCH_Q")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2)
            .max(1)
    })
}

struct RestorePrimary<'a>(&'a Ctx);

impl Drop for RestorePrimary<'_> {
    fn drop(&mut self) {
        let _ = self.0.current();
    }
}

/// `CMF_NC_CPU_FUSED=1`: a decode step's host experts one a thread. By default
/// the threads share every expert's rows: a layer misses a few experts, fewer
/// than the threads, and one a thread leaves the rest of them idle.
fn cpu_fused_decode() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_CPU_FUSED").as_deref() == Ok("1"))
}

/// Share AVX2 weight unpacking across short host-expert batches. Measured on V100.
fn cpu_short_panels() -> bool {
    static ON: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    ON.get_or_init(|| match std::env::var("CMF_NC_SHORT_PANELS").as_deref() {
        Ok("0") => Some(false),
        Ok("1") => Some(true),
        _ => None,
    })
    .unwrap_or_else(super::super::volta)
}

fn partial_pin_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_HYB_PARTIAL_PIN").as_deref() == Ok("1"))
}

fn cards_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_CARDS").as_deref() != Ok("0"))
}

fn spread_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_SPREAD").as_deref() == Ok("all"))
}

fn moe_k16(rows: usize) -> usize {
    let _ = rows;
    let auto = (super::super::cc_major() >= 7) as usize;
    match std::env::var("CMF_NC_KS").as_deref() {
        Ok("8") => 0,
        Ok("16") => 1,
        _ => auto,
    }
}

fn promo_q_decode() -> usize {
    static Q: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *Q.get_or_init(|| {
        std::env::var("CMF_NC_PROMO_Q")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(8)
    })
}

/// Experts on their way to a card at once. Under `heat` a place is empty from the moment its next expert joins the line, so
/// the line is short.
fn promo_q_prefill() -> usize {
    static Q: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *Q.get_or_init(|| {
        std::env::var("CMF_NC_PROMO_PREFILL_Q")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(if cache_policy_heat() { 3 } else { 48 })
    })
}

fn evict_fadvise_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_EVICT_FADVISE").as_deref() == Ok("1"))
}

/// `CMF_NC_PIN=P`: the P % most used experts of a layer's cache stay on the cards for good, and their pages of the
/// file go back to the system as soon as they are there. With more experts than cards the host computes the others from
/// the page cache, which then holds those instead of second copies. 0: off.
fn pin_percent() -> usize {
    static P: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("CMF_NC_PIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0).min(100))
}

fn prefault_on(is_decode: bool) -> bool {
    static MODE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let mode = *MODE.get_or_init(|| match std::env::var("CMF_NC_PREFAULT").as_deref() {
        Ok("1") => Some(true),
        Ok("0") => Some(false),
        _ => None,
    });
    mode.unwrap_or(!is_decode)
}

fn buf_direct_slice<T: Copy>(v: &[T]) -> Res<Buf> {
    let bytes = std::mem::size_of_val(v);
    let b = Buf::direct(bytes.max(64))?;
    if !v.is_empty() {
        unsafe { htod(b.ptr, v)? };
    }
    Ok(b)
}

const STAGES: [&str; 10] = [
    "wide",
    "gdp_proj",
    "gdp_core",
    "dsa_proj",
    "dsa_core",
    "moe_route",
    "moe_routed",
    "moe_shared",
    "dense_ffn",
    "head",
];
static DEC_NS: [std::sync::atomic::AtomicU64; 10] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 10];
static DEC_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BIG_NS: [std::sync::atomic::AtomicU64; 10] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 10];

fn st(c: &Ctx, i: usize, is_big: bool, t: &mut std::time::Instant) -> Res<()> {
    if prof() {
        c.sync()?;
        let arr = if is_big { &BIG_NS } else { &DEC_NS };
        arr[i].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        *t = std::time::Instant::now();
    }
    Ok(())
}

struct RouterSkew {
    total_picks: u64,
    vram_hits: u64,
    vram_slots: Vec<usize>,
    counts: Vec<Vec<u32>>,
}

static ROUTER_SKEW: Mutex<Option<RouterSkew>> = Mutex::new(None);
static CACHE_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CACHE_MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CACHE_PROMOS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CACHE_ADMIT_REJECTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PREFETCH_SENT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PREFETCH_COMMIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PREFETCH_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn record_router_skew(li: usize, pidx: &[i32], homes: &[ExpHome]) {
    let mut guard = ROUTER_SKEW.lock().unwrap();
    let rs = guard.get_or_insert_with(|| RouterSkew {
        total_picks: 0,
        vram_hits: 0,
        vram_slots: Vec::new(),
        counts: Vec::new(),
    });
    if rs.counts.len() <= li {
        rs.counts.resize_with(li + 1, Vec::new);
        rs.vram_slots.resize(li + 1, 0);
    }
    if rs.counts[li].len() != homes.len() {
        rs.counts[li].resize(homes.len(), 0);
        rs.vram_slots[li] = homes
            .iter()
            .filter(|h| matches!(h, ExpHome::PrimaryVram | ExpHome::Peer(_)))
            .count();
    }
    for &p in pidx {
        let e = p as usize;
        if e < homes.len() {
            rs.total_picks += 1;
            if matches!(homes[e], ExpHome::PrimaryVram | ExpHome::Peer(_)) {
                rs.vram_hits += 1;
            }
            rs.counts[li][e] += 1;
        }
    }
}

fn prof_report_dec() {
    let calls = DEC_CALLS.load(Ordering::Relaxed).max(1);
    let tot: u64 = DEC_NS.iter().map(|v| v.load(Ordering::Relaxed)).sum();
    let row: Vec<String> = STAGES
        .iter()
        .zip(&DEC_NS)
        .filter(|(_, v)| v.load(Ordering::Relaxed) > 0)
        .map(|(n, v)| format!("{n} {:.3}", v.load(Ordering::Relaxed) as f64 / 1e6 / calls as f64))
        .collect();
    tracing::info!(
        "mistral_large5 CUDA decode ({calls} tok, {:.2} ms/tok, {:.1} tok/s): {}",
        tot as f64 / 1e6 / calls as f64,
        1e9 * calls as f64 / tot.max(1) as f64,
        row.join(" | ")
    );
    if let Some(rs) = ROUTER_SKEW.lock().unwrap().as_ref()
        && rs.total_picks > 0
    {
        let mut oracle_hits = 0u64;
        let mut unique_sum = 0usize;
        let mut exp_sum = 0usize;
        let mut active_layers = 0usize;
        for (counts, &slots) in rs.counts.iter().zip(&rs.vram_slots) {
            if counts.is_empty() {
                continue;
            }
            active_layers += 1;
            exp_sum += counts.len();
            unique_sum += counts.iter().filter(|&&c| c > 0).count();
            let mut sorted = counts.clone();
            sorted.sort_unstable_by(|a, b| b.cmp(a));
            oracle_hits += sorted.iter().take(slots).map(|&c| c as u64).sum::<u64>();
        }
        let nlayers = active_layers.max(1);
        tracing::info!(
            "mistral_large5 router skew ({calls} tok): static_vram_hit={:.1}% | top_vram_oracle_hit={:.1}% | unique_experts_avg={:.1}/{}",
            100.0 * rs.vram_hits as f64 / rs.total_picks as f64,
            100.0 * oracle_hits as f64 / rs.total_picks as f64,
            unique_sum as f64 / nlayers as f64,
            exp_sum / nlayers
        );
    }
    let ch = CACHE_HITS.load(Ordering::Relaxed);
    let cm = CACHE_MISSES.load(Ordering::Relaxed);
    if ch + cm > 0 {
        tracing::info!(
            "mistral_large5 exp_cache ({calls} tok): hit_rate={:.1}% (hits={ch}, misses={cm}, promos={}, rejects={}, policy={})",
            100.0 * ch as f64 / (ch + cm) as f64,
            CACHE_PROMOS.load(Ordering::Relaxed),
            CACHE_ADMIT_REJECTS.load(Ordering::Relaxed),
            if cache_policy_tinylfu() { "tinylfu" } else { "lru" },
        );
    }
    let pfs = PREFETCH_SENT.load(Ordering::Relaxed);
    if pfs > 0 {
        let pfc = PREFETCH_COMMIT.load(Ordering::Relaxed);
        let pfh = PREFETCH_HITS.load(Ordering::Relaxed);
        tracing::info!(
            "mistral_large5 prefetch ({calls} tok): sent={pfs} committed={pfc} hit={pfh} (hit_rate={:.1}%, lookahead={}, M={}, max={}, min_layer={})",
            100.0 * pfh as f64 / pfc.max(1) as f64,
            prefetch_lookahead(),
            prefetch_m(),
            prefetch_max(),
            prefetch_min_layer(),
        );
    }
}

fn prof_report_big(n: usize) {
    let tot: u64 = BIG_NS.iter().map(|v| v.load(Ordering::Relaxed)).sum();
    let row: Vec<String> = STAGES
        .iter()
        .zip(&BIG_NS)
        .filter(|(_, v)| v.load(Ordering::Relaxed) > 0)
        .map(|(name, v)| format!("{name} {:.2}", v.swap(0, Ordering::Relaxed) as f64 / 1e6))
        .collect();
    tracing::info!(
        "mistral_large5 CUDA prompt ({n} tok, {:.2} ms, {:.1} tok/s): {}",
        tot as f64 / 1e6,
        1e9 * n as f64 / tot.max(1) as f64,
        row.join(" | ")
    );
}

/// `CMF_NC_STAT=1`: where a decode step's time goes, by host clocks alone (no
/// stream sync, the step runs as it does without it). Printed every 64 steps.
/// Nanoseconds: wait for the routed picks, page-in of cold host experts, host
/// experts (page-in included), push of their sum, cache bookkeeping, tail
/// wait, whole step.
static STAT_NS: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];
/// Steps, rows, picks, picks off the cards, host experts, layers with host
/// work, promotions.
static STAT_N: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

fn stat_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = matches!(std::env::var("CMF_NC_STAT").as_deref(), Ok("1" | "2"));
        crate::qtensor::HOST_PROF_ON.store(on, Ordering::Relaxed);
        on
    })
}

fn stat_ns(i: usize, t: std::time::Instant) {
    if stat_on() {
        STAT_NS[i].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

fn stat_n(i: usize, n: usize) {
    if stat_on() {
        STAT_N[i].fetch_add(n as u64, Ordering::Relaxed);
    }
}

/// `CMF_NC_KT=N`: every Nth draft round's verify is timed kernel by kernel
/// (`CMF_KT_GRID`, `CMF_KT_LINE`).
fn kt_step() -> bool {
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    static AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let every = *EVERY.get_or_init(|| std::env::var("CMF_NC_KT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    every > 0 && (AT.fetch_add(1, Ordering::Relaxed) + 1) % every == 0
}

fn stat_each() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_STAT").as_deref() == Ok("2"))
}

/// `CMF_NC_STAT=2`: what each step took, a line a step.
fn stat_line(n: usize) {
    static LAST: Mutex<[u64; 17]> = Mutex::new([0; 17]);
    if !stat_each() {
        return;
    }
    let mut now = [0u64; 17];
    now.iter_mut().zip(STAT_NS.iter().chain(&STAT_N)).for_each(|(a, v)| *a = v.load(Ordering::Relaxed));
    let mut last = LAST.lock().unwrap();
    let k = STAT_NS.len();
    // the counters begin anew every 64 steps
    let by = |i: usize| if now[k] < last[k] { now[i] } else { now[i] - last[i] };
    let ms = |i: usize| by(i) as f64 / 1e6;
    eprintln!(
        "nc step n={n} ms={:.2} wait={:.2} host={:.2} push={:.2} off={} layers={} came={} widest={} logits={:.2} sent={:.1} busy={:.2} first={:.2} pieces={}",
        ms(6), ms(0), ms(2), ms(3), by(k + 4), by(k + 5), by(k + 6), by(k + 7), ms(7),
        movers::SENT[0].swap(0, Ordering::Relaxed) as f64 / 1e6, movers::SENT[1].swap(0, Ordering::Relaxed) as f64 / 1e6,
        movers::SENT[2].swap(0, Ordering::Relaxed) as f64 / 1e6, movers::SENT[3].swap(0, Ordering::Relaxed)
    );
    *last = now;
}

/// One step of `n` rows is over: counts it and prints the last 64.
fn stat_step(n: usize, t: std::time::Instant) {
    if !stat_on() {
        return;
    }
    stat_ns(6, t);
    stat_n(1, n);
    stat_line(n);
    if (STAT_N[0].fetch_add(1, Ordering::Relaxed) + 1) % 64 != 0 {
        return;
    }
    let ns: Vec<f64> = STAT_NS.iter().map(|v| v.swap(0, Ordering::Relaxed) as f64 / 64e6).collect();
    let c: Vec<u64> = STAT_N.iter().map(|v| v.swap(0, Ordering::Relaxed)).collect();
    let per = |v: u64| v as f64 / 64.0;
    // what the host's thread does goes on beside the step's own work: only the wait for it counts
    let host = if ns[8] > 0.0 { ns[8] } else { ns[0] + ns[2] };
    let h: Vec<f64> = crate::qtensor::HOST_PROF.iter().map(|v| v.swap(0, Ordering::Relaxed) as f64).collect();
    tracing::info!(
        "nc host, per step: {:.1} jobs of {:.1} ms in all, {:.2} threads at work in them, a thread's first stretch {:.0} us after the start",
        h[3] / 64.0, h[0] / 64e6, h[1] / h[0].max(1.0), h[2] / h[3].max(1.0) / 1e3 / (host_pool().n_workers() + 1) as f64
    );
    tracing::info!(
        "nc stat, per step of {:.2} rows: {:.1} ms = wait picks {:.1} + page-in {:.1} + host experts {:.1} + push {:.2} + cache {:.2} (and {:.2} beside) + tail {:.1} + rest {:.1}, waited {:.1} for the host's thread | hit {:.1}% | off the cards {:.1} picks, {:.1} experts in {:.1} layers | promotions {:.1}",
        per(c[1]), ns[6], ns[0], ns[1], ns[2] - ns[1], ns[3], ns[4], KEEP_NS.swap(0, Ordering::Relaxed) as f64 / 64e6, ns[5], ns[6] - host - ns[3] - ns[4] - ns[5], ns[8],
        100.0 * (1.0 - c[3] as f64 / c[2].max(1) as f64), per(c[3]), per(c[4]), per(c[5]), per(c[6])
    );
}

struct Fx {
    wide_init: cs::CUfunction,
    wide_read_norm: cs::CUfunction,
    wide_read_norm2: cs::CUfunction,
    wide_read_all: cs::CUfunction,
    wide_readout_norm: cs::CUfunction,
    mtp_cat_norm: cs::CUfunction,
    rmsnorm_planes: cs::CUfunction,
    add_rmsnorm_planes: cs::CUfunction,
    wide_write: cs::CUfunction,
    wide_write_read_norm: cs::CUfunction,
    to_planes: cs::CUfunction,
    clamped_relu2: cs::CUfunction,
    fmv: cs::CUfunction,
    fmv2: cs::CUfunction,
    gdp_conv_silu: cs::CUfunction,
    gdp_conv_silu_qkv: cs::CUfunction,
    gdp_scan: cs::CUfunction,
    gdp_steps: cs::CUfunction,
    gdp_conv_rows: cs::CUfunction,
    gdp_conv_keep: cs::CUfunction,
    layernorm: cs::CUfunction,
    dsa_kv_put: cs::CUfunction,
    dsa_indexer_score: cs::CUfunction,
    dsa_indexer_select: cs::CUfunction,
    dsa_attn: cs::CUfunction,
    dsa_attn4: cs::CUfunction,
    dsa_take: cs::CUfunction,
    dsa_weights: cs::CUfunction,
    dsa_index_sum: cs::CUfunction,
    to_half: cs::CUfunction,
    router_topk_jobs: cs::CUfunction,
    remote_decode_jobs: cs::CUfunction,
    moe_group: cs::CUfunction,
    moe_group_relu2: cs::CUfunction,
    moe_gather_planes: cs::CUfunction,
    moe_combine_norm: cs::CUfunction,
    expand: cs::CUfunction,
    span_gather: cs::CUfunction,
    span_ladder: cs::CUfunction,
    span_jobs: cs::CUfunction,
    span_acc: cs::CUfunction,
    span_norm: cs::CUfunction,
    argmax_rows: cs::CUfunction,
    argmax_parts: cs::CUfunction,
    argmax_finish: cs::CUfunction,
    pick_chance: cs::CUfunction,
    copy_rows_2d: cs::CUfunction,
    q4tp_wmma: cs::CUfunction,
    field_h2: cs::CUfunction,
    moe_gather_h2: cs::CUfunction,
    /// `nc_q4_wmma_*`: two tiles a block (the experts' first matrix), one (the second).
    q4_wmma: [cs::CUfunction; 2],
    /// `nc_i8_wmma_*`: one tile a block over 8 warps, two over 16.
    i8_wmma: [cs::CUfunction; 2],
}

fn gw_of(t: &QTensor) -> Option<(Arc<CmfModel>, GraphW<'static>)> {
    let (model, idx, kind, _) = t.graph_weight()?;
    if !matches!(kind, 0 | 6 | 7 | 9) {
        return None;
    }
    Some((
        model.clone(),
        GraphW {
            idx,
            kind,
            row_scale: &[],
            data: &[],
            prism: crate::gpu::GraphPrismOp::None,
            affine: false,
        },
    ))
}

fn mat(c: &Ctx, st: &mut State, t: &QTensor) -> Res<Arc<DevMat>> {
    let (model, gw) = gw_of(t).ok_or("mistral_large5 matrix outside Q4TiledP / Q2TiledP / Q8_2f")?;
    hmat(c, st, &model, &gw, t.rows(), t.cols())
}

fn dev_bytes(t: &QTensor) -> usize {
    match gw_of(t) {
        Some((model, gw)) => card_bytes(&model, gw.idx, t.rows(), t.cols()),
        None => 0,
    }
}

fn f32b(v: &[f32]) -> Res<Buf> {
    Buf::from_slice(v)
}

fn zeroed(bytes: usize, stream: cs::CUstream) -> Res<Buf> {
    let b = Buf::new(bytes.max(64))?;
    unsafe { cu::memset_d8_async(b.ptr, 0, b.bytes, stream).map_err(derr)? };
    Ok(b)
}

fn job_zero() -> HyJob {
    HyJob {
        w: 0,
        aux0: 0,
        aux1: 0,
        y: 0,
        res: 0,
        rows: 0,
        kind: 0,
        blk0: 0,
        ystride: 0,
        xoff: 0,
        nr: 0,
        lim: 0.0,
        pad: 0,
        ocf: 0,
    }
}

fn job(m: &DevMat, rows: usize) -> HyJob {
    HyJob {
        w: m.w.ptr,
        aux0: m.aux0(),
        aux1: m.aux1(),
        rows: rows as i32,
        kind: m.kind as i32,
        ..job_zero()
    }
}

/// A job's kind: its own columns in `pad` (`JOB_COLS`).
const OWN_COLS: i32 = 0x10000;

/// `j` for a matrix of `cols` columns in a launch of `full`.
fn own_cols(j: HyJob, cols: usize, full: usize) -> HyJob {
    if cols == full { j } else { HyJob { kind: j.kind | OWN_COLS, pad: cols as i32, ..j } }
}

/// An expert's two jobs, of as many neurons as it has (`NARROW_EXPERTS`: fewer than the layer's `exp_dim`).
fn exp_jobs(m1: &DevMat, m2: &DevMat, exp_dim: usize) -> (HyJob, HyJob) {
    (job(m1, m1.rows), own_cols(job(m2, m2.rows), m2.cols, exp_dim))
}

struct WideD {
    read: Buf,
    write: Buf,
    ret: Buf,
}

struct TpShard {
    card: usize,
    rc: Option<&'static Ctx>,
    set: std::mem::ManuallyDrop<MmaSet>,
    slices: std::mem::ManuallyDrop<Vec<(Arc<DevMat>, u64, usize, usize)>>,
}

impl Drop for TpShard {
    fn drop(&mut self) {
        let _on = self.rc.map(super::super::CardGuard::enter);
        unsafe {
            std::mem::ManuallyDrop::drop(&mut self.set);
            std::mem::ManuallyDrop::drop(&mut self.slices);
        }
    }
}

struct Tp4Set {
    shards: Vec<TpShard>,
}

struct GdpSpecBufs {
    s_snap: Buf,
    conv_q_snap: Buf,
    conv_k_snap: Buf,
    conv_v_snap: Buf,
    tape_q: Buf,
    tape_k: Buf,
    tape_v: Buf,
    tape_decay: Buf,
    tape_beta: Buf,
}

struct GdpD {
    proj: Tp4Set,
    wo: Tp4Set,
    w_decay: Buf,
    w_beta: Buf,
    q_conv: Buf,
    k_conv: Buf,
    v_conv: Buf,
    o_norm: Buf,
    a_log: Buf,
    dt_bias: Buf,
    // Persistent recurrent state
    conv_q: Buf,
    conv_k: Buf,
    conv_v: Buf,
    s: Buf,
    spec: Option<GdpSpecBufs>,
}

struct IndexerD {
    wq_b: MmaSet,
    wq_b_mat: Arc<DevMat>,
    wk: Buf,
    weights_proj: Buf,
    q_in_norm_w: Buf,
    q_in_norm_b: Buf,
    k_norm_w: Buf,
    k_norm_b: Buf,
    ik_cache: Buf,
}

struct DsaD {
    qkv: Tp4Set,
    wo: Tp4Set,
    indexer: Option<IndexerD>,
    use_sparse: bool,
    k_cache: Buf,
    v_cache: Buf,
}

enum MixerD {
    Gdp(Box<GdpD>),
    Dsa(Box<DsaD>),
}

struct CacheSlot {
    card: usize,
    base_ptr: u64,
    bytes: usize,
    resident: Option<usize>,
    last_used: u64,
    promoting: bool,
    prefetched_unused: bool,
    /// The profile's core (`pin_percent`): stays on the card, its pages of the file are given back.
    pinned: bool,
    /// Its memory is with the conversation or a long prompt ([`pool`]); `promoting` meanwhile, so that nothing goes there.
    lent: bool,
}

/// Per-MoE-layer dynamic hot-expert TinyLFU/LRU cache spanning primary and peer GPUs.
struct LayerExpCache {
    /// The slot each expert takes, in bytes; all the same unless the file leaves dead neurons out.
    need: Vec<usize>,
    homes: Vec<ExpHome>,
    exp_to_slot: Vec<Option<usize>>,
    hit_count: Vec<u32>,
    freq: Vec<u16>,
    /// The uses of late and of old ([`cache_policy_heat`]).
    heat: Vec<f32>,
    slow: Vec<f32>,
    /// The uses to come by the topics of past answers, and the number of that forecast.
    ahead: Vec<f32>,
    told: u32,
    /// The numbers of slots without a place ([`places`]).
    gone: Vec<usize>,
    prof_counts: Vec<u64>,
    /// The experts without a copy in the host's memory: they stay on the cards.
    only: Vec<bool>,
    age_ops: u32,
    admit_rejects: u64,
    inflight_exps: Vec<bool>,
    slots: Vec<CacheSlot>,
    tick: u64,
    free_count: usize,
    next_rr: usize,
    hits: u64,
    misses: u64,
    promotions: u64,
}

impl LayerExpCache {
    /// The slot's expert is not to leave the cards.
    fn stays(&self, s: &CacheSlot) -> bool {
        s.pinned || s.resident.is_some_and(|e| self.only[e])
    }

    /// Whether a free slot is large enough for `e`.
    fn has_room(&self, e: usize) -> bool {
        self.free_count > 0 && self.slots.iter().any(|s| s.resident.is_none() && !s.promoting && s.bytes >= self.need[e])
    }

    /// The free slot for `e`: the smallest that holds it, from the one after the last taken on; `ok` may refuse some.
    fn free_slot(&mut self, e: usize, ok: impl Fn(usize, &CacheSlot) -> bool) -> Option<usize> {
        let n = self.slots.len();
        let found = (0..n)
            .map(|step| (self.next_rr + step) % n)
            .filter(|&i| {
                let s = &self.slots[i];
                s.resident.is_none() && !s.promoting && s.bytes >= self.need[e] && ok(i, s)
            })
            .min_by_key(|&i| self.slots[i].bytes)?;
        self.next_rr = (found + 1) % n;
        Some(found)
    }

    /// Whether `new_e` may take slot `sidx` from the expert in it: used more, or as much when the slot has not been
    /// read for 16 steps (`ties`).
    fn may_take(&self, new_e: usize, sidx: usize, ties: bool) -> bool {
        let Some(prev) = self.slots[sidx].resident else { return true };
        if cache_policy_heat() {
            return self.score(new_e) > self.score(prev) * heat_margin();
        }
        let stale = ties && self.tick.saturating_sub(self.slots[sidx].last_used) >= 16;
        self.freq[new_e] > self.freq[prev] || (self.freq[new_e] == self.freq[prev] && stale)
    }

    /// What an expert is worth on a card.
    fn score(&self, e: usize) -> f32 {
        if cache_policy_heat() {
            self.heat[e] + HEAT_LONG * self.slow[e] + self.ahead.get(e).copied().unwrap_or(0.0)
        } else {
            self.freq[e] as f32
        }
    }

    /// [`Self::score`] as a whole number that keeps the order; never 0 for an expert that was asked for.
    fn worth(&self, e: usize) -> u32 {
        if cache_policy_heat() { (self.score(e) * 256.0).ceil() as u32 } else { self.freq[e] as u32 }
    }

    /// The order in which slots are given up: the least worth, then the smallest, then the longest unread.
    fn colder(&self, a: &CacheSlot, b: &CacheSlot) -> std::cmp::Ordering {
        let worth = |s: &CacheSlot| s.resident.map_or(-1.0, |e| self.score(e));
        worth(a).total_cmp(&worth(b)).then_with(|| (a.bytes, a.last_used).cmp(&(b.bytes, b.last_used)))
    }

    /// Lets the uses fade by `steps`.
    fn fade(&mut self, steps: f32) {
        let (a, b) = ((-steps / heat_steps()).exp(), (-steps / HEAT_OLD).exp());
        self.heat.iter_mut().for_each(|h| *h *= a);
        self.slow.iter_mut().for_each(|h| *h *= b);
    }

    /// `uses` of `e` among `tokens` of a prompt: as much warmth as the last tokens of it would leave.
    fn warm(&mut self, e: usize, uses: u32, tokens: usize) {
        let uses = uses as f32 * (heat_steps() * HEAT_ROWS / tokens.max(1) as f32).min(1.0);
        self.heat[e] += uses;
        self.slow[e] += uses;
    }

    fn record_access(&mut self, e: usize) {
        self.freq[e] = self.freq[e].saturating_add(1);
        self.heat[e] += 1.0;
        self.slow[e] += 1.0;
        if let Some(p) = self.prof_counts.get_mut(e) {
            *p = p.saturating_add(1);
        }
        self.age_ops += 1;
        let period = (self.slots.len() as u32 * cache_age()).max(512);
        if self.age_ops >= period {
            for f in &mut self.freq {
                *f >>= 1;
            }
            self.age_ops = 0;
        }
    }
}

/// A layer's shared expert.
enum SharedD {
    /// On the first card, its two matrices as sets and as they are.
    Whole { s0: MmaSet, s1: MmaSet, mats: [Arc<DevMat>; 2] },
    /// The rows of each of its two matrices over the other cards: the first
    /// card has the whole trunk to run, they have time between their experts.
    Split(Box<[Tp4Set; 2]>),
}

struct MoeD {
    shortcut_read: Buf,
    shortcut_norm: Buf,
    gate: Buf,
    bias: Buf,
    norm: Buf,
    down: MmaSet,
    up: MmaSet,
    shared: SharedD,
    mats: [Arc<DevMat>; 2], // down, up
    w1_tab: Buf,
    w2_tab: Buf,
    w1_tab_dev: Buf,
    w2_tab_dev: Buf,
    kd: (Option<usize>, Option<usize>),
    kd_dev: (Option<usize>, Option<usize>),
    homes: Vec<ExpHome>,
    cache: Option<Mutex<LayerExpCache>>,
    has_host_arena: bool,
    has_cpu_pool: bool,
    has_cpu_big: bool,
    has_cpu_dec: bool,
    _exp_mats: Vec<Arc<DevMat>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExpHome {
    PrimaryVram,
    Peer(usize),
    HostArena,
    CpuPool,
}

enum FfnD {
    None,
    Dense {
        w1: Tp4Set,
        w2: Tp4Set,
    },
    Moe(Box<MoeD>),
}

struct LayerD {
    attn_wr: WideD,
    input_norm: Buf,
    mixer: MixerD,
    ffn_wr: Option<WideD>,
    post_norm: Option<Buf>,
    ffn: FfnD,
}

struct Big {
    x16: Buf,
    m16: Buf,
    /// q4tp tiles to f16 rows ([`expander`]).
    expand: cs::CUfunction,
    wd: Buf,
    wd_elems: usize,
    pos: Buf,
    src: Buf,
    xg: [Buf; 2],
    w1_act: Buf,
    w2_act: Buf,
    jmax: usize,
    nk_max: usize,
}

#[derive(Default)]
struct CpuOverflowScratch {
    pidx: Vec<i32>,
    pwt: Vec<f32>,
    lat: Vec<f32>,
    extra: Vec<f32>,
    x_e: Vec<f32>,
    h_e: Vec<f32>,
    y_e: Vec<f32>,
    by_exp: Vec<Vec<(usize, f32)>>,
    picks_cpu: Vec<(usize, f32)>,
    homes_snap: Vec<ExpHome>,
    active_buf: Vec<(usize, usize, usize)>,
    prefault_exps: Vec<usize>,
}

struct RemoteLayerTab {
    w1_tab: Buf,
    w2_tab: Buf,
    kd: (Option<usize>, Option<usize>),
    has_exps: bool,
    /// Where a slot starts and its bytes.
    slot_bases: Vec<(u64, usize)>,
    _mats: Vec<Arc<DevMat>>,
}

struct RemoteNc {
    c: &'static Ctx,
    fx: Fx,
    hfx: Arc<HFuncs>,
    arena: Buf,
    pool: pool::Pool,
    stage: Option<Buf>,
    layers: Vec<Option<RemoteLayerTab>>,
    mtp: Option<RemoteLayerTab>,
    mtp_arena: Option<Buf>,
    pidx: Buf,
    w1_act: Buf,
    w2_act: Buf,
    lat_p: [Buf; 2],
    y1: Buf,
    qp: [Buf; 2],
    dec_pos: Buf,
    dec_src: Buf,
    dec_xg: [Buf; 2],
    dec_lat_f: Buf,
    lat_f: Option<Buf>,
    pos: Option<Buf>,
    src: Option<Buf>,
    xg: Option<[Buf; 2]>,
    tp_wd: Option<Buf>,
    tp_wd_elems: usize,
    tp_x16: Option<Buf>,
    tp_y: Option<Buf>,
    ev: cs::CUevent,
    /// By lane: this card's experts of a layer are done, and its rows of the shared expert's first and second matrix.
    ev_lane: [[cs::CUevent; 3]; 2],
    big_on: bool,
}

unsafe impl Send for RemoteNc {}

impl Drop for RemoteNc {
    fn drop(&mut self) {
        let _on = super::super::CardGuard::enter(self.c);
        let _ = self.c.sync();
        self.c.resident.fetch_sub(self.arena.bytes as u64, Ordering::Relaxed);
        self.layers.clear();
        self.mtp = None;
        if let Some(a) = self.mtp_arena.take() {
            self.c.resident.fetch_sub(a.bytes as u64, Ordering::Relaxed);
        }
        self.stage = None;
        self.tp_wd = None;
        self.tp_x16 = None;
        self.tp_y = None;
        unsafe {
            let _ = cu::event::destroy(self.ev);
            for ev in self.ev_lane.into_iter().flatten() {
                let _ = cu::event::destroy(ev);
            }
        }
    }
}

struct PromoTask {
    li: usize,
    slot_idx: usize,
    new_e: usize,
    card: usize,
    base_ptr: u64,
    slot_bytes: usize,
    ew1_idx: usize,
    ew1_rows: usize,
    ew1_cols: usize,
    ew2_idx: usize,
    ew2_rows: usize,
    ew2_cols: usize,
    /// Columns of `w2` in the launches (`OWN_COLS` when this one has fewer).
    exp_dim: usize,
    is_prefetch: bool,
    /// Event recorded on the card's compute stream right after clearing the
    /// evicted slot's job-table entries. `promo_stream` waits on it before
    /// overwriting `base_ptr`.
    wait_ev: Option<cs::CUevent>,
}

// SAFETY: `CUevent` is an opaque CUDA driver handle valid across host threads
// once created on the target card's context; ownership transfers to the worker
// (or is destroyed immediately if enqueue fails).
unsafe impl Send for PromoTask {}

fn record_evict_event(stream: cs::CUstream) -> Res<cs::CUevent> {
    let ev = cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr)?;
    if let Err(e) = unsafe { cu::event::record(ev, stream) } {
        unsafe {
            let _ = cu::event::destroy(ev);
        }
        return Err(derr(e));
    }
    Ok(ev)
}

fn destroy_event(ev: Option<cs::CUevent>) {
    if let Some(e) = ev {
        unsafe {
            let _ = cu::event::destroy(e);
        }
    }
}

fn prefill_active_mask(picks: &[i32], e_cnt: usize) -> Vec<bool> {
    let mut picked = vec![false; e_cnt];
    for &p in picks {
        let e = p as usize;
        if e < e_cnt {
            picked[e] = true;
        }
    }
    picked
}

impl PromoTask {
    #[allow(clippy::too_many_arguments)]
    fn new(
        li: usize,
        slot_idx: usize,
        new_e: usize,
        slot: &CacheSlot,
        [ew1, ew2]: [&QTensor; 2],
        cfg: &Cfg,
        is_prefetch: bool,
        wait_ev: Option<cs::CUevent>,
    ) -> Self {
        Self {
            li,
            slot_idx,
            new_e,
            card: slot.card,
            base_ptr: slot.base_ptr,
            slot_bytes: slot.bytes,
            ew1_idx: ew1.model_idx().unwrap(),
            ew1_rows: ew1.rows(),
            ew1_cols: ew1.cols(),
            ew2_idx: ew2.model_idx().unwrap(),
            ew2_rows: ew2.rows(),
            ew2_cols: ew2.cols(),
            exp_dim: cfg.exp_hidden_dim,
            is_prefetch,
            wait_ev,
        }
    }
}

struct ReadyPromo {
    ok: bool,
    li: usize,
    card: usize,
    slot_idx: usize,
    new_e: usize,
    ew1_idx: usize,
    ew2_idx: usize,
    j1: HyJob,
    j2: HyJob,
    is_prefetch: bool,
}

struct AsyncPromoter {
    tx: Option<std::sync::mpsc::Sender<PromoTask>>,
    /// By card: the experts on their way there.
    inflight: Arc<[std::sync::atomic::AtomicUsize]>,
    ready: Arc<Mutex<Vec<ReadyPromo>>>,
    ready_count: Arc<std::sync::atomic::AtomicUsize>,
    job_stage: Option<HostArena>,
    job_ring: std::sync::atomic::AtomicUsize,
    mover: Option<std::thread::JoinHandle<()>>,
}

impl Drop for AsyncPromoter {
    fn drop(&mut self) {
        self.tx = None;
        if let Some(h) = self.mover.take() {
            let _ = h.join();
        }
    }
}

/// The upkeep of the layers' expert caches (counts, the choice of what to replace, clearing the replaced expert's jobs)
/// on a thread of its own, while the step's thread goes on to the next layer. `CMF_NC_CACHE_THREAD=0`: in the step.
struct CacheKeeper {
    tx: Option<std::sync::mpsc::Sender<KeepTask>>,
    left: Arc<std::sync::atomic::AtomicUsize>,
    failed: Arc<Mutex<Option<String>>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

/// A layer's picks for the keeper. The pointers are good until [`KeeperIdle`] of the step that sent them is dropped.
struct KeepTask {
    c: *const Ctx,
    d: *const Dev,
    m_cpu: *const crate::nemochonk::MoeLayer,
    layers: *const [Layer],
    cfg: *const Cfg,
    li: usize,
    n: usize,
    len: usize,
    picks: [i32; 160],
}

// SAFETY: the step's thread keeps what the pointers name alive and waits for the keeper before it changes any of it;
// the caches are behind their own locks.
unsafe impl Send for KeepTask {}

impl CacheKeeper {
    fn new() -> Option<Self> {
        if std::env::var("CMF_NC_CACHE_THREAD").as_deref() == Ok("0") {
            return None;
        }
        let (tx, rx) = std::sync::mpsc::channel::<KeepTask>();
        let left = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let failed = Arc::new(Mutex::new(None));
        let (left_w, failed_w) = (left.clone(), failed.clone());
        let handle = std::thread::Builder::new()
            .name("nc-cache".into())
            .spawn(move || {
                while let Ok(t) = rx.recv() {
                    let t0 = std::time::Instant::now();
                    // SAFETY: see `KeepTask`
                    let (c, d, m_cpu, layers, cfg) = unsafe { (&*t.c, &*t.d, &*t.m_cpu, &*t.layers, &*t.cfg) };
                    let res = c.current().and_then(|()| match &d.layers[t.li].ffn {
                        FfnD::Moe(m) => match &m.cache {
                            Some(mtx) => update_cache_decode(c, d, t.li, m, m_cpu, layers, cfg, &t.picks[..t.len], t.n, mtx),
                            None => Ok(()),
                        },
                        _ => Ok(()),
                    });
                    if let Err(e) = res {
                        failed_w.lock().unwrap().get_or_insert(e);
                    }
                    if stat_on() {
                        KEEP_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    left_w.fetch_sub(1, Ordering::Release);
                }
            })
            .ok()?;
        Some(Self { tx: Some(tx), left, failed, handle: Some(handle) })
    }

    /// `false`: the keeper is gone, the step does it itself.
    #[allow(clippy::too_many_arguments)]
    fn send(
        &self,
        c: &Ctx,
        d: &Dev,
        li: usize,
        m_cpu: &crate::nemochonk::MoeLayer,
        layers: &[Layer],
        cfg: &Cfg,
        picks: &[i32],
        n: usize,
    ) -> bool {
        let (Some(tx), true) = (&self.tx, picks.len() <= 160) else { return false };
        let mut t = KeepTask { c, d, m_cpu, layers, cfg, li, n, len: picks.len(), picks: [0; 160] };
        t.picks[..picks.len()].copy_from_slice(picks);
        self.left.fetch_add(1, Ordering::Relaxed);
        if tx.send(t).is_err() {
            self.left.fetch_sub(1, Ordering::Relaxed);
            return false;
        }
        true
    }
}

impl Drop for CacheKeeper {
    fn drop(&mut self) {
        self.tx = None;
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Waits at the end of a step for the keeper to finish the step's layers: the next step must see their caches and the
/// cards' job tables as they are then.
struct KeeperIdle<'a>(Option<&'a CacheKeeper>);

impl Drop for KeeperIdle<'_> {
    fn drop(&mut self) {
        let Some(k) = self.0 else { return };
        let mut spins = 0u32;
        while k.left.load(Ordering::Acquire) > 0 {
            spins += 1;
            if spins < 2000 {
                std::hint::spin_loop();
            } else if k.handle.as_ref().is_none_or(|h| h.is_finished()) {
                // it panicked: nobody counts down any more, and the steps after this one do the upkeep themselves
                break;
            } else {
                std::thread::yield_now();
            }
        }
    }
}

static KEEP_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

const MTP_LAZY_CAP: usize = 256;

struct MtpD {
    depth: usize,
    norm_e: Buf,
    norm_h: Buf,
    linear: MmaSet,
    _linear_mat: Arc<DevMat>,
    norm: Buf,
    attn_norm: Buf,
    dsa: DsaD,
    ffn_norm: Buf,
    moe: MoeD,
    _exp_arena: Option<Buf>,
    h_last: Buf,
    h_cur: Buf,
    h_batch: Buf,
    cat_p: [Buf; 2],
    fin_raw: Buf,
    emb_mtp: Buf,
    lazy_h: Buf,
    lazy_e: Buf,
    /// Of each seat, the position of the first row that waits in `lazy_h` and `lazy_e`, and how many do.
    lazy: Vec<(usize, usize)>,
}

struct Dev {
    keeper: Option<CacheKeeper>,
    promoter: Option<AsyncPromoter>,
    model: Arc<CmfModel>,
    file: Option<std::fs::File>,
    fx: Fx,
    hfx: Arc<HFuncs>,
    layers: Vec<LayerD>,
    mtp: Option<MtpD>,
    remotes: Vec<RemoteNc>,
    cache_arena: Option<Buf>,
    /// Each card's memory that moves, and how far it reaches now.
    pools: Vec<pool::Pool>,
    held: pool::Held,
    topics: Option<topics::Topics>,
    places: Mutex<places::Places>,
    cache_stage: Option<Buf>,
    ev_route: cs::CUevent,
    ev_cpu: cs::CUevent,
    ev_tp: cs::CUevent,
    head: Tp4Set,
    norm: Buf,
    wide_readout: Buf,
    rows: usize,
    /// Positions of one conversation at most, and of all together.
    cap: usize,
    all: usize,
    big: Option<Big>,
    /// Long prompts by spans ([`span::span_rows`]).
    span: Option<span::Span>,
    has_cpu_overflow: bool,
    has_vram_overflow: bool,
    cpu_scr: Mutex<CpuOverflowScratch>,
    cpu_stage: Option<HostArena>,
    /// Room for a second group of rows beside the first ([`lanes`]).
    second: Option<lanes::Second>,
    /// The thread for the host's experts.
    host: Option<lanes::Host>,
    pf_target: Vec<Option<usize>>,
    pf_lg: Option<Buf>,
    pf_host: Option<HostArena>,
    // Shared scratch buffers
    emb: Buf,
    streams: Buf,
    x: Buf,
    xp: [Buf; 2],
    sc_x: Buf,
    sc_xp: [Buf; 2],
    mix_out: Buf,
    ffn_out: Buf,
    // GDP scratch
    q_f: Buf,
    k_f: Buf,
    v_f: Buf,
    gate_f: Buf,
    decay_raw: Buf,
    beta_raw: Buf,
    qc_f: Buf,
    kc_f: Buf,
    vc_f: Buf,
    gdp_o: Buf,
    gdp_op: [Buf; 2],
    // DSA scratch
    mq_f: Buf,
    mk_f: Buf,
    mv_f: Buf,
    q_in_f: Buf,
    q_in_p: [Buf; 2],
    iq_f: Buf,
    ik_f: Buf,
    ik_n_f: Buf,
    iw_f: Buf,
    ix_scores: Buf,
    sel_pos: Buf,
    sel_cnt: Buf,
    dsa_o: Buf,
    dsa_op: [Buf; 2],
    // FFN / MoE scratch
    dh: Buf,
    dh_p: [Buf; 2],
    lat_f: Buf,
    lat_p: [Buf; 2],
    lg: Buf,
    pidx: Buf,
    pwt: Buf,
    w1_act: Buf,
    w2_act: Buf,
    y1: Buf,
    qp: [Buf; 2],
    y2: Buf,
    acc_norm: Buf,
    acc_p: [Buf; 2],
    sh_h: Buf,
    sh_p: [Buf; 2],
    sh_out: Buf,
    extra_acc: Buf,
    dec_pos: Buf,
    dec_src: Buf,
    dec_xg: [Buf; 2],
    argmax_ids: Buf,
    // Output
    fin: Buf,
    fin_p: [Buf; 2],
    logits: Buf,
    /// Where a check's logits go; taken anew while somebody still reads the last ones.
    logits_host: Vec<Arc<HostArena>>,
    seats: Seats,
    /// Where each seat's recurrent state stands, and where it can go back to.
    stood: Vec<usize>,
    marks: Vec<Option<Mark>>,
    /// A long prompt is between two of its layers; something else has run there.
    spanning: bool,
    mixed: bool,
    /// The last part of a prompt that is not read to its end.
    read_at: Option<std::time::Instant>,
    cr: Buf,
    vocab: usize,
    graphs: HashMap<(usize, usize, usize), GraphRec>,
    prof_step: u64,
    profile_writer: Option<ProfileWriter>,
}
unsafe impl Send for Dev {}

fn admits(g: &Globals, layers: &[Layer], cfg: &Cfg) -> Res<()> {
    let ok_geom = cfg.dim % 32 == 0
        && cfg.gdp_qk_hd % 32 == 0
        && cfg.gdp_v_hd % 8 == 0
        && cfg.gdp_v_hd <= 256
        && cfg.gdp_conv_k <= 8
        && cfg.mqa_hd % 32 == 0
        && cfg.mqa_hd <= 256
        && cfg.ix_hd <= 128
        && cfg.num_residuals <= 8
        && cfg.num_experts <= 1024
        && cfg.top_k <= 16
        && cfg.latent_dim % 32 == 0
        && cfg.exp_hidden_dim % 32 == 0
        && cfg.hidden_dim % 32 == 0;
    if !ok_geom {
        return Err("geometry outside mistral_large5 CUDA limits".into());
    }
    let chk = |t: &QTensor, what: &str| {
        if t.cols() % 32 == 0 && gw_of(t).is_some() {
            Ok(())
        } else {
            Err(format!("{what} ({}x{}) unsupported on CUDA", t.rows(), t.cols()))
        }
    };
    chk(&g.lm_head, "lm_head")?;
    for (li, l) in layers.iter().enumerate() {
        match &l.mixer {
            Mixer::Gdp(gdp) => {
                chk(&gdp.wq, &format!("layer {li} gdp.wq"))?;
                chk(&gdp.wk, &format!("layer {li} gdp.wk"))?;
                chk(&gdp.wv, &format!("layer {li} gdp.wv"))?;
                chk(&gdp.wo_gate, &format!("layer {li} gdp.wo_gate"))?;
                chk(&gdp.wo, &format!("layer {li} gdp.wo"))?;
            }
            Mixer::Dsa(d) => {
                chk(&d.wq, &format!("layer {li} self_attn.wq"))?;
                chk(&d.wk, &format!("layer {li} self_attn.wk"))?;
                chk(&d.wv, &format!("layer {li} self_attn.wv"))?;
                chk(&d.wo, &format!("layer {li} self_attn.wo"))?;
                if let Some(ix) = &d.indexer {
                    chk(&ix.wq_b, &format!("layer {li} indexer.wq_b"))?;
                }
            }
        }
        match &l.ffn {
            FfnBlock::None => {}
            FfnBlock::Dense { w1, w2 } => {
                chk(w1, &format!("layer {li} mlp.w1"))?;
                chk(w2, &format!("layer {li} mlp.w2"))?;
            }
            FfnBlock::Moe(m) => {
                chk(&m.down, &format!("layer {li} mlp.down"))?;
                chk(&m.up, &format!("layer {li} mlp.up"))?;
                chk(&m.shared[0], &format!("layer {li} mlp.shared.w1"))?;
                chk(&m.shared[1], &format!("layer {li} mlp.shared.w2"))?;
                for (e, [w1, w2]) in m.experts.iter().enumerate() {
                    chk(w1, &format!("layer {li} exp {e} w1"))?;
                    chk(w2, &format!("layer {li} exp {e} w2"))?;
                }
            }
        }
    }
    Ok(())
}

fn mem_available_bytes() -> Option<usize> {
    let mi = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb = mi
        .lines()
        .find(|l| l.starts_with("MemAvailable:"))?
        .split_whitespace()
        .nth(1)?
        .parse::<u64>()
        .ok()?;
    Some((kb << 10).min(usize::MAX as u64) as usize)
}

fn host_pin_budget(hroom: usize) -> usize {
    if let Some(mb) = std::env::var("CMF_HYB_PIN_MAX_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        return (mb << 20).min(hroom);
    }
    let half_avail = mem_available_bytes().map_or(hroom / 2, |m| m / 2);
    half_avail.min(hroom / 4 * 3)
}

/// Drop clean OS pagecache pages for tensors already uploaded to device VRAM
/// via `evict_ranges` (`madvise(MADV_DONTNEED)` + `posix_fadvise(POSIX_FADV_DONTNEED)`).
fn drop_mmap_idx(model: &CmfModel, idx: usize) {
    #[cfg(target_os = "linux")]
    if evict_fadvise_on()
        && let Some(entry) = model.tensors.get(idx)
        && let Some(abs) = model.entry_abs_offset(entry)
    {
        model.evict_ranges(&[(abs, entry.nbytes as usize)]);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (model, idx);
}

fn drop_mmap_pages(model: &CmfModel, qt: &QTensor) {
    if let Some(idx) = qt.model_idx() {
        drop_mmap_idx(model, idx);
    }
}

fn p2p_zerocopy() -> bool {
    static ZC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ZC.get_or_init(|| std::env::var("CMF_NC_P2P_ZEROCOPY").as_deref() != Ok("0"))
}

struct PeerPlan {
    c: &'static Ctx,
    exp_bytes: usize,
    layer_exps: Vec<Vec<usize>>,
    /// A layer's slots on the card, in bytes.
    layer_slots: Vec<Vec<usize>>,
    slot_bytes: usize,
    stage_bytes: usize,
    tp_max_rows: usize,
    tp_big: bool,
}

struct Placement {
    use_arenas: bool,
    primary_exp_bytes: usize,
    use_exp_cache: bool,
    cache_stage_bytes: usize,
    primary_layer_slots: Vec<Vec<usize>>,
    /// The slot each expert takes, by layer.
    slot_need: Vec<Vec<usize>>,
    host_cap: usize,
    use_host_arena: bool,
    use_tp: bool,
    /// The layers' shared experts are on the other cards (`SharedD::Split`).
    split_shared: bool,
    tp_dense_bytes: usize,
    non_tp_dense_bytes: usize,
    tp_per_card_bytes: usize,
    exp_home: Vec<Vec<ExpHome>>,
    peers: Vec<PeerPlan>,
}

fn uniform_moe_kd(m: &crate::nemochonk::MoeLayer) -> (Option<usize>, Option<usize>) {
    let one = |which: usize| -> Option<usize> {
        let d0 = gw_of(&m.experts.first()?[which]).and_then(|(_, gw)| kd_of(gw.kind as i32))?;
        m.experts
            .iter()
            .all(|pair| gw_of(&pair[which]).and_then(|(_, gw)| kd_of(gw.kind as i32)) == Some(d0))
            .then_some(d0)
    };
    (one(0), one(1))
}

#[allow(clippy::too_many_arguments)]
fn plan_placement(
    c: &Ctx,
    st: &mut State,
    g: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    rows: usize,
    cap: usize,
    all: usize,
    big_on: bool,
) -> Res<Placement> {
    let mut dense = 0usize;
    let mut tp_dense = 0usize;
    let mut non_tp_dense = 0usize;
    let (mut shared_dense, mut shared_ok) = (0usize, true);
    // the projections of the mixers beside a choice of experts: (bytes, most rows), see `proj_on_peers`
    let mut proj_dense = (0usize, 0usize);
    let mut tp_group_max_rows: Vec<usize> = Vec::new();
    let mut max_dense_stage = 0usize;
    let mut exp_bytes = vec![0usize; layers.len()];
    let mut nmat = 4usize;

    let tp_group_stats = |tensors: &[&QTensor]| -> (usize, usize, usize, bool) {
        let mut group_bytes = 0usize;
        let mut group_max = 0usize;
        let mut group_rows = 0usize;
        let mut eligible = true;
        for &t in tensors {
            let b = dev_bytes(t);
            group_bytes += b;
            group_max = group_max.max(b);
            let ok_dt = t.model_dtype().is_some_and(|dt| {
                matches!(
                    dt,
                    cortiq_core::TensorDtype::Q4TiledP
                        | cortiq_core::TensorDtype::Q8_2f
                        | cortiq_core::TensorDtype::Q8Row
                )
            });
            if !ok_dt || t.rows() < 16 {
                eligible = false;
            }
            group_rows += t.rows();
        }
        (group_bytes, group_max, group_rows, eligible && group_rows >= 256)
    };

    macro_rules! rec_group {
        ($tensors:expr) => {{
            let (gb, gm, gr, tp_ok) = tp_group_stats($tensors);
            dense += gb;
            max_dense_stage = max_dense_stage.max(gm);
            if tp_ok {
                tp_dense += gb;
                tp_group_max_rows.push(gr);
            } else {
                non_tp_dense += gb;
            }
        }};
    }

    // `lm_head` runs with `n = 1`, always eligible for TP=4 sharding if >= 256 rows.
    rec_group!(&[&g.lm_head]);

    for (li, l) in layers.iter().enumerate() {
        match &l.mixer {
            Mixer::Gdp(gdp) => {
                let proj = [&gdp.wq, &gdp.wk, &gdp.wv, &gdp.wo_gate];
                rec_group!(&proj);
                if let (FfnBlock::Moe(_), (bytes, _, rows, true)) = (&l.ffn, tp_group_stats(&proj)) {
                    proj_dense = (proj_dense.0 + bytes, proj_dense.1.max(rows));
                }
                let wo_b = dev_bytes(&gdp.wo);
                dense += wo_b;
                non_tp_dense += wo_b;
                max_dense_stage = max_dense_stage.max(wo_b);
                nmat += 5;
            }
            Mixer::Dsa(d) => {
                rec_group!(&[&d.wq, &d.wk, &d.wv]);
                let wo_b = dev_bytes(&d.wo);
                dense += wo_b;
                non_tp_dense += wo_b;
                max_dense_stage = max_dense_stage.max(wo_b);
                nmat += 4;
                if let Some(ix) = &d.indexer {
                    let b = dev_bytes(&ix.wq_b);
                    dense += b;
                    non_tp_dense += b;
                    max_dense_stage = max_dense_stage.max(b);
                    nmat += 1;
                }
            }
        }
        match &l.ffn {
            FfnBlock::None => {}
            FfnBlock::Dense { w1, w2 } => {
                rec_group!(&[w1]);
                rec_group!(&[w2]);
                nmat += 2;
            }
            FfnBlock::Moe(m) => {
                for t in [&m.down, &m.up, &m.shared[0], &m.shared[1]] {
                    let b = dev_bytes(t);
                    dense += b;
                    non_tp_dense += b;
                    max_dense_stage = max_dense_stage.max(b);
                }
                for t in &m.shared {
                    shared_dense += dev_bytes(t);
                    shared_ok &= tp_group_stats(&[t]).3;
                }
                nmat += 4 + 2 * m.experts.len();
                exp_bytes[li] = m
                    .experts
                    .iter()
                    .map(|[w1, w2]| dev_bytes(w1) + dev_bytes(w2) + 512)
                    .sum();
            }
        }
    }

    // KV + GDP states
    let q_dim = cfg.gdp_qk_heads * cfg.gdp_qk_hd;
    let k_dim = cfg.gdp_qk_heads * cfg.gdp_nh * cfg.gdp_qk_hd;
    let v_dim = cfg.gdp_v_heads * cfg.gdp_nh * cfg.gdp_v_hd;
    let hist = cfg.gdp_conv_k.saturating_sub(1);
    let mut kv_and_state = 0usize;
    let use_spec = spec_on();
    for l in layers {
        match &l.mixer {
            Mixer::Gdp(_) => {
                kv_and_state += 4
                    * talks::seats()
                    * ((q_dim + k_dim + v_dim) * hist
                        + cfg.gdp_v_heads * cfg.gdp_v_hd * cfg.gdp_qk_hd);
                if use_spec {
                    kv_and_state += 4
                        * (talks::talks() * (cfg.gdp_v_heads * cfg.gdp_v_hd * cfg.gdp_qk_hd + (q_dim + k_dim + v_dim) * hist)
                            + (q_dim + k_dim + v_dim + cfg.gdp_v_heads + cfg.gdp_v_heads * cfg.gdp_nh) * talks::rows());
                }
            }
            Mixer::Dsa(d) => {
                let cap = pool::first_positions(all);
                kv_and_state += 2 * cap * cfg.mqa_kv_heads * cfg.mqa_hd * 2;
                if d.indexer.is_some() {
                    kv_and_state += cap * cfg.ix_hd * 2;
                }
            }
        }
    }
    let wd_cap_bytes = if big_on { 64 << 20 } else { 0 };
    // Include temporary repack8 staging (`lm_head` raw int8 upload) + logits buffer so
    // `head_mat` and scratch allocations never OOM when VRAM is partially occupied.
    let dec_grp_bytes = NMAX * cfg.top_k * 8
        + NMAX * cfg.top_k * cfg.latent_dim * 4
        + NMAX * cfg.top_k * (cfg.latent_dim + cfg.exp_hidden_dim) / 8
        + NMAX * 4;
    let scratch_est = max_dense_stage
        + NMAX * g.lm_head.rows() * 4
        + rows * cfg.dim * 64
        + rows * cfg.exp_hidden_dim * 16
        + dec_grp_bytes
        + (if big_on { pool::score_bytes(span::score_rows(rows), cap, pool::first_positions(all)) } else { cap * 4 })
        + wd_cap_bytes
        + span::room(cfg, layers, rows, 0, super::super::device_list().len())
        + (576 << 20);
    let reserve = match std::env::var("CMF_HYB_RESERVE_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        Some(mb) => mb << 20,
        None => scratch_est,
    };

    let all_exp: usize = exp_bytes.iter().sum();
    let free = super::super::card_free();
    let room = free.saturating_sub(kv_and_state + reserve);

    let mut peer_ctxs: Vec<(&'static Ctx, usize)> = Vec::new();
    let has_moe = all_exp > 0;
    // what the conversation and a long prompt may take later, from places of experts
    let grows = pool::grows(cfg, layers, rows, all);
    if has_moe && cards_on() && (dense + all_exp + grows > room || spread_all()) {
        let nk_buf = if big_on { span::expert_rows(rows) * cfg.top_k } else { NMAX * cfg.top_k };
        let jmax = if big_on {
            (cfg.num_experts + nk_buf.div_ceil(64) + 1).max(NMAX * cfg.top_k)
        } else {
            NMAX * cfg.top_k
        };
        let hj = std::mem::size_of::<HyJob>();
        let peer_scratch = nk_buf * 4
            + jmax * hj * 2
            + NMAX * cfg.latent_dim * 4
            + NMAX * cfg.top_k * 8
            + NMAX * cfg.top_k * cfg.latent_dim * 4
            + NMAX * cfg.top_k * (cfg.latent_dim + cfg.exp_hidden_dim) / 8
            + NMAX * cfg.latent_dim * 4
            + nk_buf * cfg.exp_hidden_dim * 8
            + if big_on {
                rows * cfg.latent_dim * 4 + nk_buf * 8 + nk_buf * cfg.latent_dim * 4
            } else {
                0
            }
            + span::room(cfg, layers, rows, 1, super::super::device_list().len())
            + (512 << 20);
        for &o in super::super::device_list().iter().skip(1) {
            if o == c.ordinal {
                continue;
            }
            let rc = match super::super::ctx_at(o) {
                Ok(rc) => rc,
                Err(e) => {
                    tracing::warn!("mistral_large5 on CUDA: card {o} unavailable ({e})");
                    continue;
                }
            };
            let _ = c.current();
            if !c.peer_with(rc) {
                tracing::warn!(
                    "mistral_large5 on CUDA: card {o} left out (no P2P access with card {})",
                    c.ordinal
                );
                continue;
            }
            let free_r = {
                let _on = super::super::CardGuard::enter(rc);
                super::super::card_free()
            };
            let room_r = free_r.saturating_sub(peer_scratch);
            if room_r >= (64 << 20) {
                peer_ctxs.push((rc, room_r));
            }
        }
        let _ = c.current();
    }

    // Reserve VRAM for native depth-3 MTP sidecar across all cards (100% resident, 0 CPU misses).
    // Only reserve/allocate when speculative decoding is enabled (`CMF_NC_SPEC != 0`).
    let mtp_cfg = g.mtp.as_ref().filter(|_| spec_on());
    let (mtp_primary_reserve, mtp_peer_reserve) = if let Some(mtp) = mtp_cfg {
        let nc = 1 + peer_ctxs.len();
        let mqa_kv_dim = cfg.mqa_kv_heads * cfg.mqa_hd;
        let cap = pool::first_positions(all);
        let mtp_kv = 2 * cap * mqa_kv_dim * 2
            + if mtp.dsa.indexer.is_some() { cap * cfg.ix_hd * 2 } else { 0 };
        let mut mtp_dense = dev_bytes(&mtp.linear)
            + dev_bytes(&mtp.dsa.wq)
            + dev_bytes(&mtp.dsa.wk)
            + dev_bytes(&mtp.dsa.wv)
            + dev_bytes(&mtp.dsa.wo)
            + mtp.dsa.indexer.as_ref().map_or(0, |ix| dev_bytes(&ix.wq_b))
            + dev_bytes(&mtp.moe.down)
            + dev_bytes(&mtp.moe.up)
            + dev_bytes(&mtp.moe.shared[0])
            + dev_bytes(&mtp.moe.shared[1])
            + (rows * cfg.dim * 12)
            + (2 * MTP_LAZY_CAP * cfg.dim * 4)
            + NMAX * 2 * cfg.dim * 4
            + (64 << 20);
        let mut mtp_exp_card = vec![0usize; nc];
        for (e, [w1, w2]) in mtp.moe.experts.iter().enumerate() {
            mtp_exp_card[e % nc] += dev_bytes(w1) + dev_bytes(w2) + 512;
        }
        mtp_dense += mtp_kv + mtp_exp_card[0];
        let mut peer_res = vec![0usize; peer_ctxs.len()];
        for (pi, slot) in peer_res.iter_mut().enumerate() {
            *slot = mtp_exp_card[pi + 1] + (8 << 20);
        }
        (mtp_dense, peer_res)
    } else {
        (0, vec![0usize; peer_ctxs.len()])
    };
    let room = room.saturating_sub(mtp_primary_reserve);
    for (p, &mr) in peer_ctxs.iter_mut().zip(&mtp_peer_reserve) {
        p.1 = p.1.saturating_sub(mr);
    }

    if dense + all_exp <= room && peer_ctxs.is_empty() && cache_slots_override().is_none() {
        let exp_home = layers
            .iter()
            .map(|l| match &l.ffn {
                FfnBlock::Moe(m) => vec![ExpHome::PrimaryVram; m.experts.len()],
                _ => Vec::new(),
            })
            .collect();
        return Ok(Placement {
            use_arenas: false,
            primary_exp_bytes: all_exp,
            use_exp_cache: false,
            slot_need: Vec::new(),
            cache_stage_bytes: 0,
            primary_layer_slots: Vec::new(),
            host_cap: 0,
            use_host_arena: false,
            use_tp: false,
            split_shared: false,
            tp_dense_bytes: 0,
            non_tp_dense_bytes: dense,
            tp_per_card_bytes: 0,
            exp_home,
            peers: Vec::new(),
        });
    }

    let n_cards = 1 + peer_ctxs.len();
    let head_rows = g.lm_head.rows();
    let mut tp_max_rows = 64usize;
    for &gr in &tp_group_max_rows {
        if gr != head_rows {
            let shard_r = gr.div_ceil(n_cards).div_ceil(16) * 16;
            tp_max_rows = tp_max_rows.max(shard_r);
        }
    }
    let n_peers = peer_ctxs.len();
    let may_split = shared_ok && shared_dense > 0 && n_peers >= 2 && split_shared_on();
    if may_split {
        let shard_r = cfg.exp_hidden_dim.max(cfg.dim).div_ceil(n_peers).div_ceil(16) * 16;
        tp_max_rows = tp_max_rows.max(shard_r);
    }
    let proj_peers = proj_on_peers(n_peers) && proj_dense.0 > 0;
    if proj_peers {
        tp_max_rows = tp_max_rows.max(proj_dense.1.div_ceil(n_peers).div_ceil(16) * 16);
    }
    let tp_big_scratch = if big_on {
        (16usize << 20)
            + (rows * cfg.dim.max(cfg.hidden_dim) * 2 + 64)
            + (rows * tp_max_rows * 4 + 64)
            + (8usize << 20)
    } else {
        0
    };
    let tp_align_pad = 192usize << 20;
    let split_all = if proj_peers { tp_dense - proj_dense.0 } else { tp_dense };
    let tp_first = if n_cards > 1 && tp_dense > 0 {
        split_all.div_ceil(n_cards) + tp_align_pad.min(tp_dense)
    } else {
        0
    };
    let tp_per_card = tp_first + if proj_peers { proj_dense.0.div_ceil(n_peers) } else { 0 };
    let use_tp = tp_on()
        && !peer_ctxs.is_empty()
        && p2p_zerocopy()
        && tp_dense > 0
        && room >= non_tp_dense + tp_first
        && peer_ctxs
            .iter()
            .all(|&(_, r)| r >= tp_per_card + tp_big_scratch + (64 << 20));

    // beside the rows: the matrices' column fields and the rows a step puts through them
    let shared_per_peer = shared_dense.div_ceil(n_peers.max(1)) + (128usize << 20);
    let split_shared = use_tp
        && may_split
        && peer_ctxs.iter().all(|&(_, r)| r >= tp_per_card + tp_big_scratch + shared_per_peer + (64 << 20));
    if split_shared {
        non_tp_dense -= shared_dense;
    }

    let (primary_dense_use, tp_per_card_bytes) = if use_tp {
        for &mut (_, ref mut r) in &mut peer_ctxs {
            *r = r.saturating_sub(tp_per_card + tp_big_scratch + if split_shared { shared_per_peer } else { 0 });
        }
        (non_tp_dense + tp_first, tp_per_card)
    } else {
        (dense, 0)
    };

    if primary_dense_use > room {
        return Err(format!(
            "mistral_large5 CUDA: {:.2} GB dense trunk exceeds {:.2} GB free card room beside {:.2} GB caches",
            primary_dense_use as f64 / 1e9,
            room as f64 / 1e9,
            kv_and_state as f64 / 1e9
        ));
    }

    let primary_left = room - primary_dense_use;
    let mut caps = Vec::with_capacity(1 + peer_ctxs.len());
    caps.push(primary_left);
    for &(_, r) in &peer_ctxs {
        caps.push(r);
    }

    let total_vram_room: usize = caps.iter().sum();
    let mut max_exp_pair = 0usize;
    let mut slot_need: Vec<Vec<usize>> = vec![Vec::new(); layers.len()];
    let mut moe_layers = Vec::new();
    let mut all_tiledp_exps = has_moe;
    for (li, l) in layers.iter().enumerate() {
        if let FfnBlock::Moe(m) = &l.ffn {
            if m.experts.is_empty() {
                all_tiledp_exps = false;
                continue;
            }
            moe_layers.push(li);
            for [ew1, ew2] in &m.experts {
                let d1 = ew1.model_dtype();
                let d2 = ew2.model_dtype();
                if !matches!(
                    d1,
                    Some(cortiq_core::TensorDtype::Q4TiledP | cortiq_core::TensorDtype::Q2TiledP)
                ) || !matches!(
                    d2,
                    Some(cortiq_core::TensorDtype::Q4TiledP | cortiq_core::TensorDtype::Q2TiledP)
                ) {
                    all_tiledp_exps = false;
                }
                let pair_b = (dev_bytes(ew1) + dev_bytes(ew2) + 4096).next_multiple_of(4096);
                max_exp_pair = max_exp_pair.max(pair_b);
                slot_need[li].push(pair_b);
            }
        }
    }

    let cache_slot_bytes = max_exp_pair;
    let narrow = slot_need.iter().flatten().any(|&b| b < cache_slot_bytes);
    if narrow {
        // The movers and the prompt path use one byte per scale code.
        size_slots(&mut slot_need, cache_slot_bytes, !super::cc5() && span::by_default());
    }
    let cache_stage_bytes = (cache_slot_bytes * 2).max(256 << 10);
    let force_slots = cache_slots_override();
    let can_cache_slots = !moe_layers.is_empty()
        && all_tiledp_exps
        && (all_exp + grows > total_vram_room || force_slots.is_some())
        && exp_cache_on()
        && !host_gpu_decode()
        && !host_cpu_only();

    if can_cache_slots {
        let stage_res = if async_promo_on() {
            cache_stage_bytes * 2
        } else {
            cache_stage_bytes
        };
        let mut card_slots = vec![0usize; caps.len()];
        for (k, &cap_k) in caps.iter().enumerate() {
            let avail = cap_k.saturating_sub(stage_res);
            card_slots[k] = avail / cache_slot_bytes;
        }
        if let Some(fs) = force_slots {
            let want_tot = fs.saturating_mul(moe_layers.len());
            let mut left = want_tot;
            for cs in &mut card_slots {
                let take = (*cs).min(left);
                *cs = take;
                left -= take;
            }
        }
        if card_slots.iter().sum::<usize>() >= moe_layers.len() {
            let mut layer_card_slots = vec![vec![0usize; layers.len()]; caps.len()];
            // Optional demand-weighted per-layer slot allocation when a routing profile is loaded.
            let loaded_prof = nc_profile_load_path(&g.model.path)
                .and_then(|p| load_nc_profile(&p, layers.len(), cfg.num_experts));
            let by_size = narrow.then(|| {
                let avail: Vec<usize> = caps.iter().map(|&b| b.saturating_sub(stage_res)).collect();
                let used = loaded_prof.as_ref().filter(|_| dynamic_slots_on());
                slots_by_size(&slot_need, used.map(Vec::as_slice), &avail, force_slots.unwrap_or(usize::MAX))
            });
            let tot_slots: usize = card_slots.iter().sum();
            let weights: Option<Vec<f64>> = loaded_prof.as_ref().filter(|_| dynamic_slots_on() && force_slots.is_none()).map(|prof| {
                let rows: Vec<&[u64]> = moe_layers.iter().map(|&li| prof[li].as_slice()).collect();
                slots_by_use(&rows, tot_slots)
            });
            for (k, &ns) in card_slots.iter().enumerate() {
                if ns == 0 {
                    continue;
                }
                if let Some(ws) = &weights {
                    let wsum: f64 = ws.iter().sum();
                    let min_per = (ns / moe_layers.len() / 2).max(usize::from(ns >= moe_layers.len()));
                    let max_per = cfg.num_experts;
                    let mut alloc: Vec<usize> = ws
                        .iter()
                        .map(|&w| ((w / wsum) * ns as f64).round() as usize)
                        .map(|v| v.clamp(min_per, max_per))
                        .collect();
                    let mut cur: usize = alloc.iter().sum();
                    let mut order: Vec<usize> = (0..moe_layers.len()).collect();
                    order.sort_by(|&a, &b| ws[b].total_cmp(&ws[a]));
                    while cur > ns {
                        let mut changed = false;
                        for &mi in order.iter().rev() {
                            if cur == ns {
                                break;
                            }
                            if alloc[mi] > min_per {
                                alloc[mi] -= 1;
                                cur -= 1;
                                changed = true;
                            }
                        }
                        if !changed {
                            break;
                        }
                    }
                    while cur < ns {
                        let mut changed = false;
                        for &mi in &order {
                            if cur == ns {
                                break;
                            }
                            if alloc[mi] < max_per {
                                alloc[mi] += 1;
                                cur += 1;
                                changed = true;
                            }
                        }
                        if !changed {
                            break;
                        }
                    }
                    for (mi, &li) in moe_layers.iter().enumerate() {
                        layer_card_slots[k][li] = alloc[mi];
                    }
                } else {
                    let base = ns / moe_layers.len();
                    let rem = ns % moe_layers.len();
                    for (mi, &li) in moe_layers.iter().enumerate() {
                        layer_card_slots[k][li] = base + usize::from(mi < rem);
                    }
                }
            }

            let mut card_layer_slots: Vec<Vec<Vec<usize>>> = by_size.unwrap_or_else(|| {
                layer_card_slots.iter().map(|row| row.iter().map(|&n| vec![cache_slot_bytes; n]).collect()).collect()
            });
            let card_slots: Vec<usize> = card_layer_slots.iter().map(|c| c.iter().map(Vec::len).sum()).collect();
            let card_bytes: Vec<usize> = card_layer_slots.iter().map(|c| c.iter().flatten().sum()).collect();
            let (tot_slots, tot_exp_bytes) = (card_slots.iter().sum::<usize>(), card_bytes.iter().sum::<usize>());
            let (primary_slots, primary_exp_bytes) = (card_slots[0], card_bytes[0]);
            let dev_cap = if use_tp {
                non_tp_dense + nmat * 256
            } else {
                dense + nmat * 256
            };
            let a = Buf::new(dev_cap)?;
            ARENA.with(|x| x.set((a.ptr, dev_cap, 0)));
            st.hyb.arenas.push(a);

            let exp_home = layers
                .iter()
                .map(|l| match &l.ffn {
                    FfnBlock::Moe(m) => vec![ExpHome::CpuPool; m.experts.len()],
                    _ => Vec::new(),
                })
                .collect();

            let mut peers = Vec::with_capacity(peer_ctxs.len());
            let mut peer_summary = Vec::new();
            for (pi, &(rc, _)) in peer_ctxs.iter().enumerate() {
                let ps = card_slots[1 + pi];
                let pe = card_bytes[1 + pi];
                if ps > 0 || use_tp {
                    peer_summary.push(format!("card {}: {} slots ({:.2} GB)", rc.ordinal, ps, pe as f64 / 1e9));
                    peers.push(PeerPlan {
                        c: rc,
                        exp_bytes: pe,
                        layer_exps: vec![Vec::new(); layers.len()],
                        layer_slots: std::mem::take(&mut card_layer_slots[1 + pi]),
                        slot_bytes: cache_slot_bytes,
                        stage_bytes: cache_stage_bytes,
                        tp_max_rows,
                        tp_big: use_tp && big_on,
                    });
                }
            }

            let tot_vram_gb = (dense + tot_exp_bytes) as f64 / 1e9;
            let tp_desc = if use_tp {
                let shared = if split_shared {
                    format!(", shared experts on the other {} ({:.2} GB/card)", peers.len(), shared_dense as f64 / peers.len() as f64 / 1e9)
                } else {
                    String::new()
                };
                format!("TP={} ({:.2} GB/card){shared}", 1 + peers.len(), tp_dense as f64 / (1 + peers.len()) as f64 / 1e9)
            } else {
                "TP=1".to_string()
            };
            tracing::info!(
                "mistral_large5 on CUDA: {:.2} GB primary card {} ({:.2} GB dense, {} + {:.2} GB / {} cache slots){}, dynamic {} VRAM cache: {} slots ({:.1}/layer, {:.1}% capacity, {:.2} GB total), {:.2} GB experts on CPU mmap Pool (Tier-3), {:.2} GB caches",
                (primary_dense_use + primary_exp_bytes) as f64 / 1e9,
                c.ordinal,
                primary_dense_use as f64 / 1e9,
                tp_desc,
                primary_exp_bytes as f64 / 1e9,
                primary_slots,
                if peer_summary.is_empty() {
                    String::new()
                } else {
                    format!(" + [{}]", peer_summary.join(", "))
                },
                if cache_policy_tinylfu() { "TinyLFU" } else { "LRU" },
                tot_slots,
                tot_slots as f64 / moe_layers.len() as f64,
                100.0 * tot_exp_bytes as f64 / all_exp.max(1) as f64,
                tot_vram_gb,
                all_exp as f64 / 1e9,
                kv_and_state as f64 / 1e9
            );

            return Ok(Placement {
                use_arenas: true,
                primary_exp_bytes,
                use_exp_cache: true,
                cache_stage_bytes,
                primary_layer_slots: std::mem::take(&mut card_layer_slots[0]),
                slot_need,
                host_cap: 0,
                use_host_arena: false,
                use_tp,
                split_shared,
                tp_dense_bytes: tp_dense,
                non_tp_dense_bytes: non_tp_dense,
                tp_per_card_bytes,
                exp_home,
                peers,
            });
        }
    }

    let mut assigned = vec![0usize; caps.len()];
    let mut card_layer_exps = vec![vec![Vec::<usize>::new(); layers.len()]; caps.len()];
    let mut exp_home: Vec<Vec<ExpHome>> = Vec::with_capacity(layers.len());
    let mut host_need = 0usize;
    for (li, l) in layers.iter().enumerate() {
        let FfnBlock::Moe(m) = &l.ffn else {
            exp_home.push(Vec::new());
            continue;
        };
        let mut lh = Vec::with_capacity(m.experts.len());
        for (e, [ew1, ew2]) in m.experts.iter().enumerate() {
            let need_e = dev_bytes(ew1) + dev_bytes(ew2) + 512;
            let best = (0..caps.len())
                .filter(|&k| assigned[k] + need_e <= caps[k])
                .min_by(|&a, &b| {
                    let fa = assigned[a] as f64 / caps[a].max(1) as f64;
                    let fb = assigned[b] as f64 / caps[b].max(1) as f64;
                    fa.total_cmp(&fb).then(a.cmp(&b))
                });
            if let Some(k) = best {
                assigned[k] += need_e;
                card_layer_exps[k][li].push(e);
                lh.push(if k == 0 { ExpHome::PrimaryVram } else { ExpHome::Peer(k - 1) });
            } else {
                host_need += need_e;
                lh.push(ExpHome::CpuPool);
            }
        }
        exp_home.push(lh);
    }

    let hroom = host_room();
    let pin_budget = host_pin_budget(hroom);
    let mut pinned_bytes = 0usize;
    let full_host_cap = if host_need > 0 {
        host_need + host_need / 64 + (64 << 20)
    } else {
        0
    };
    let can_full_pin = host_need > 0 && !host_cpu_only() && full_host_cap <= pin_budget;
    if can_full_pin {
        pinned_bytes = host_need;
        for lh in &mut exp_home {
            for h in lh {
                if *h == ExpHome::CpuPool {
                    *h = ExpHome::HostArena;
                }
            }
        }
    } else if host_need > 0 && !host_cpu_only() && partial_pin_enabled() {
        let max_pinned = pin_budget.saturating_sub(64 << 20) * 64 / 65;
        if max_pinned >= (256 << 20) {
            let mut cursor = vec![0usize; layers.len()];
            loop {
                let mut progressed = false;
                for (li, l) in layers.iter().enumerate() {
                    let FfnBlock::Moe(m) = &l.ffn else {
                        continue;
                    };
                    while cursor[li] < m.experts.len() {
                        let e = cursor[li];
                        cursor[li] += 1;
                        if exp_home[li][e] != ExpHome::CpuPool {
                            continue;
                        }
                        let [ew1, ew2] = &m.experts[e];
                        let need_e = dev_bytes(ew1) + dev_bytes(ew2) + 512;
                        if pinned_bytes + need_e <= max_pinned {
                            exp_home[li][e] = ExpHome::HostArena;
                            pinned_bytes += need_e;
                            progressed = true;
                            break;
                        }
                    }
                }
                if !progressed {
                    break;
                }
            }
        }
    }

    let mut use_host_arena = pinned_bytes > 0;
    let host_cap = if use_host_arena {
        pinned_bytes + pinned_bytes / 64 + (64 << 20)
    } else {
        0
    };

    let dev_cap = if use_tp {
        non_tp_dense + assigned[0] + nmat * 256
    } else {
        dense + assigned[0] + nmat * 256
    };
    let a = Buf::new(dev_cap)?;
    ARENA.with(|x| x.set((a.ptr, dev_cap, 0)));
    st.hyb.arenas.push(a);

    if use_host_arena {
        match HostArena::big(host_cap) {
            Ok(h) => {
                ARENA_HOST.with(|x| x.set((h.dev, host_cap, 0)));
                st.hyb.host_arenas.push(h);
            }
            Err(e) => {
                tracing::warn!(
                    "mistral_large5 HostArena({} MB) declined ({e}); falling back to CPU pool",
                    host_cap >> 20
                );
                use_host_arena = false;
                pinned_bytes = 0;
                for lh in &mut exp_home {
                    for h in lh {
                        if *h == ExpHome::HostArena {
                            *h = ExpHome::CpuPool;
                        }
                    }
                }
            }
        }
    }

    let mut peers = Vec::with_capacity(peer_ctxs.len());
    let mut peer_summary = Vec::new();
    for (pi, &(rc, _)) in peer_ctxs.iter().enumerate() {
        let pe = assigned[1 + pi];
        let cnt: usize = card_layer_exps[1 + pi].iter().map(Vec::len).sum();
        if cnt > 0 || use_tp {
            peer_summary.push(format!("card {}: {} experts ({:.2} GB)", rc.ordinal, cnt, pe as f64 / 1e9));
            peers.push(PeerPlan {
                c: rc,
                exp_bytes: pe,
                layer_exps: std::mem::take(&mut card_layer_exps[1 + pi]),
                layer_slots: Vec::new(),
                slot_bytes: 0,
                stage_bytes: 0,
                tp_max_rows,
                tp_big: use_tp && big_on,
            });
        }
    }

    let on_cards: usize = assigned.iter().sum();
    let p_cnt: usize = card_layer_exps[0].iter().map(Vec::len).sum();
    let cpu_pool_bytes = host_need.saturating_sub(pinned_bytes);
    let host_desc = match (pinned_bytes > 0, cpu_pool_bytes > 0) {
        (true, true) => format!(
            "{:.2} GB in HostArena + {:.2} GB on CPU mmap Pool (Tier-3)",
            pinned_bytes as f64 / 1e9,
            cpu_pool_bytes as f64 / 1e9
        ),
        (true, false) => format!("{:.2} GB experts in mapped host memory (HostArena)", pinned_bytes as f64 / 1e9),
        (false, true) => format!("{:.2} GB experts on CPU mmap Pool (Tier-3)", cpu_pool_bytes as f64 / 1e9),
        (false, false) => "0.00 GB experts none".to_string(),
    };
    tracing::info!(
        "mistral_large5 on CUDA: {:.2} GB primary card {} ({:.2} GB dense + {:.2} GB / {} experts){}, {:.1}% experts across {} GPU(s), {}, {:.2} GB caches",
        (primary_dense_use + assigned[0]) as f64 / 1e9,
        c.ordinal,
        primary_dense_use as f64 / 1e9,
        assigned[0] as f64 / 1e9,
        p_cnt,
        if peer_summary.is_empty() {
            String::new()
        } else {
            format!(" + [{}]", peer_summary.join(", "))
        },
        100.0 * on_cards as f64 / all_exp.max(1) as f64,
        1 + peers.len(),
        host_desc,
        kv_and_state as f64 / 1e9
    );

    Ok(Placement {
        use_arenas: true,
        primary_exp_bytes: assigned[0],
        use_exp_cache: false,
        slot_need: Vec::new(),
        cache_stage_bytes: 0,
        primary_layer_slots: Vec::new(),
        host_cap,
        use_host_arena,
        use_tp,
        split_shared,
        tp_dense_bytes: tp_dense,
        non_tp_dense_bytes: non_tp_dense,
        tp_per_card_bytes,
        exp_home,
        peers,
    })
}

fn compile_fx(c: &Ctx, cfg: &Cfg) -> Res<Fx> {
    let module = compile(
        SRC,
        vec![
            format!("-DQK_HD={}", cfg.gdp_qk_hd),
            format!("-DV_HD={}", cfg.gdp_v_hd),
            format!("-DMQA_HD={}", cfg.mqa_hd),
        ],
        c.arch,
    )?;
    Ok(Fx {
        wide_init: func(module, "nc_wide_init")?,
        wide_read_norm: func(module, "nc_wide_read_norm")?,
        wide_read_norm2: func(module, "nc_wide_read_norm2")?,
        wide_read_all: func(module, "nc_wide_read_all")?,
        wide_readout_norm: func(module, "nc_wide_readout_norm")?,
        mtp_cat_norm: func(module, "nc_mtp_cat_norm")?,
        rmsnorm_planes: func(module, "nc_rmsnorm_planes")?,
        add_rmsnorm_planes: func(module, "nc_add_rmsnorm_planes")?,
        wide_write: func(module, "nc_wide_write")?,
        wide_write_read_norm: func(module, "nc_wide_write_read_norm")?,
        to_planes: func(module, "nc_to_planes")?,
        clamped_relu2: func(module, "nc_clamped_relu2_planes")?,
        fmv: func(module, "nc_fmv")?,
        fmv2: func(module, "nc_fmv2")?,
        gdp_conv_silu: func(module, "nc_gdp_conv_silu")?,
        gdp_conv_silu_qkv: func(module, "nc_gdp_conv_silu_qkv")?,
        gdp_scan: func(module, "nc_gdp_scan")?,
        gdp_steps: func(module, "nc_gdp_steps")?,
        gdp_conv_rows: func(module, "nc_gdp_conv_rows")?,
        gdp_conv_keep: func(module, "nc_gdp_conv_keep")?,
        layernorm: func(module, "nc_layernorm")?,
        dsa_kv_put: func(module, "nc_dsa_kv_put")?,
        dsa_indexer_score: func(module, "nc_dsa_indexer_score")?,
        dsa_indexer_select: func(module, "nc_dsa_indexer_select")?,
        dsa_attn: func(module, "nc_dsa_attn")?,
        dsa_attn4: func(module, "nc_dsa_attn4")?,
        dsa_take: func(module, "nc_dsa_take")?,
        dsa_weights: func(module, "nc_dsa_weights")?,
        dsa_index_sum: func(module, "nc_dsa_index_sum")?,
        to_half: func(module, "nc_to_half")?,
        router_topk_jobs: func(module, "nc_router_topk_jobs")?,
        remote_decode_jobs: func(module, "nc_remote_decode_jobs")?,
        moe_group: func(module, "nc_moe_group")?,
        moe_group_relu2: func(module, "nc_moe_group_relu2")?,
        moe_gather_planes: func(module, "nc_moe_gather_planes")?,
        moe_combine_norm: func(module, "nc_moe_combine_norm")?,
        expand: func(module, "nc_expand")?,
        span_gather: func(module, "nc_span_gather")?,
        span_ladder: func(module, "nc_span_ladder")?,
        span_jobs: func(module, "nc_span_jobs")?,
        span_acc: func(module, "nc_span_acc")?,
        span_norm: func(module, "nc_span_norm")?,
        argmax_rows: func(module, "nc_argmax_rows")?,
        argmax_parts: func(module, "nc_argmax_parts")?,
        argmax_finish: func(module, "nc_argmax_finish")?,
        pick_chance: func(module, "nc_pick_chance")?,
        copy_rows_2d: func(module, "nc_copy_rows_2d")?,
        q4tp_wmma: func(module, "nc_q4tp_wmma_8")?,
        field_h2: func(module, "nc_field_h2")?,
        moe_gather_h2: func(module, "nc_moe_gather_h2")?,
        q4_wmma: [func(module, "nc_q4_wmma_2_4")?, func(module, "nc_q4_wmma_1_4")?],
        i8_wmma: [func(module, "nc_i8_wmma_1_8")?, func(module, "nc_i8_wmma_2_16")?],
    })
}

impl Drop for Dev {
    fn drop(&mut self) {
        self.keeper = None;
        self.promoter = None;
        release_experts(self.model.uid());
        // No older checkpoint can race with the final synchronous write.
        drop(self.profile_writer.take());
        if let Some(save_path) = nc_profile_save_path() {
            let _ = save_nc_profile(&save_path, &snapshot(&self.layers));
        }
        if let Some(c) = super::super::ctx() {
            let _ = c.current();
            let _ = c.sync();
        }
        self.second = None;
        self.host = None;
        self.remotes.clear();
        unsafe {
            let _ = cu::event::destroy(self.ev_route);
            let _ = cu::event::destroy(self.ev_cpu);
            let _ = cu::event::destroy(self.ev_tp);
        }
    }
}

impl RemoteNc {
    fn build(
        plan: &PeerPlan,
        model: &Arc<CmfModel>,
        layers: &[Layer],
        cfg: &Cfg,
        rows: usize,
        big_on: bool,
    ) -> Res<Self> {
        let rc = plan.c;
        let _on = super::super::CardGuard::enter(rc);
        let hfx = {
            let mut r_st = rc.st.lock().unwrap();
            match r_st.hyb.funcs.values().next() {
                Some(f) => f.clone(),
                None => {
                    let f = Arc::new(load_funcs(rc, 1, 128)?);
                    r_st.hyb.funcs.insert((1, 128), f.clone());
                    f
                }
            }
        };
        let fx = compile_fx(rc, cfg)?;

        let lat_dim = cfg.latent_dim;
        let exp_dim = cfg.exp_hidden_dim;
        let top_k = cfg.top_k;
        let hj = std::mem::size_of::<HyJob>();
        let nk_buf = if big_on { span::expert_rows(rows) * top_k } else { NMAX * top_k };
        let jmax = if big_on {
            (cfg.num_experts + nk_buf.div_ceil(64) + 1).max(NMAX * top_k)
        } else {
            NMAX * top_k
        };

        let peer_cap = if plan.slot_bytes > 0 {
            plan.exp_bytes.max(4096)
        } else {
            (plan.exp_bytes + plan.layer_exps.iter().map(Vec::len).sum::<usize>() * 512).max(4096)
        };
        let mut pool = pool::Pool::default();
        let arena = if plan.slot_bytes > 0 { pool.places(rc, peer_cap)? } else { Buf::direct(peer_cap)? };
        let places = pool::laid_out(&plan.layer_slots);
        let stage = if plan.slot_bytes > 0 {
            Some(Buf::direct(plan.stage_bytes)?)
        } else {
            None
        };
        rc.resident.fetch_add(arena.bytes as u64, Ordering::Relaxed);

        struct PeerArenaEnd;
        impl Drop for PeerArenaEnd {
            fn drop(&mut self) {
                ARENA.with(|x| x.set((0, 0, 0)));
                ARENA_HOST.with(|x| x.set((0, 0, 0)));
                ARENA_EXP_DEV.with(|x| x.set(usize::MAX));
                EXPERT_MAT.with(|x| x.set(false));
            }
        }
        let _arena_end = PeerArenaEnd;
        ARENA.with(|x| x.set((arena.ptr, peer_cap, 0)));
        ARENA_HOST.with(|x| x.set((0, 0, 0)));
        ARENA_EXP_DEV.with(|x| x.set(usize::MAX));
        EXPERT_MAT.with(|x| x.set(false));

        let one_kd = |tab: &[HyJob]| {
            let active: Vec<&HyJob> = tab.iter().filter(|j| j.rows > 0).collect();
            let d = active.first().and_then(|j| kd_of(j.kind & 0xFF))?;
            active
                .iter()
                .all(|j| kd_of(j.kind & 0xFF) == Some(d))
                .then_some(d)
        };

        let mut peer_layers = Vec::with_capacity(layers.len());
        for (li, l) in layers.iter().enumerate() {
            let FfnBlock::Moe(m) = &l.ffn else {
                peer_layers.push(None);
                continue;
            };
            if plan.slot_bytes > 0 {
                let slots = plan.layer_slots.get(li).map_or(&[][..], Vec::as_slice);
                if slots.is_empty() {
                    peer_layers.push(None);
                    continue;
                }
                let mut slot_bases = Vec::with_capacity(slots.len());
                for (&bytes, &at) in slots.iter().zip(&places[li]) {
                    slot_bases.push((arena.ptr + at as u64, bytes));
                }
                let w1_jobs = vec![job_zero(); m.experts.len()];
                let w2_jobs = vec![job_zero(); m.experts.len()];
                peer_layers.push(Some(RemoteLayerTab {
                    w1_tab: buf_direct_slice(&w1_jobs)?,
                    w2_tab: buf_direct_slice(&w2_jobs)?,
                    kd: uniform_moe_kd(m),
                    has_exps: true,
                    slot_bases,
                    _mats: Vec::new(),
                }));
                continue;
            }
            let mine = &plan.layer_exps[li];
            if mine.is_empty() {
                peer_layers.push(None);
                continue;
            }
            let mut is_mine = vec![false; m.experts.len()];
            for &e in mine {
                is_mine[e] = true;
            }
            let mut w1_jobs = vec![job_zero(); m.experts.len()];
            let mut w2_jobs = vec![job_zero(); m.experts.len()];
            let mut mats = Vec::with_capacity(mine.len() * 2);
            for (e, [ew1, ew2]) in m.experts.iter().enumerate() {
                if !is_mine[e] {
                    continue;
                }
                let (_, g1) = gw_of(ew1).ok_or("peer expert w1 unsupported")?;
                let (_, g2) = gw_of(ew2).ok_or("peer expert w2 unsupported")?;
                let m1 = Arc::new(one_dev(rc, &hfx, model, &g1, ew1.rows(), ew1.cols(), None)?);
                let m2 = Arc::new(one_dev(rc, &hfx, model, &g2, ew2.rows(), ew2.cols(), None)?);
                drop_mmap_pages(model, ew1);
                drop_mmap_pages(model, ew2);
                (w1_jobs[e], w2_jobs[e]) = exp_jobs(&m1, &m2, exp_dim);
                mats.push(m1);
                mats.push(m2);
            }
            let kd = (one_kd(&w1_jobs), one_kd(&w2_jobs));
            peer_layers.push(Some(RemoteLayerTab {
                w1_tab: buf_direct_slice(&w1_jobs)?,
                w2_tab: buf_direct_slice(&w2_jobs)?,
                kd,
                has_exps: true,
                slot_bases: Vec::new(),
                _mats: mats,
            }));
        }

        let pidx = Buf::direct(nk_buf * 4 + 64)?;
        let w1_act = Buf::direct(jmax * hj + 64)?;
        let w2_act = Buf::direct(jmax * hj + 64)?;
        let lat_p = [Buf::direct(NMAX * lat_dim * 2 + 64)?, Buf::direct(NMAX * lat_dim * 2 + 64)?];
        let y1 = Buf::direct(nk_buf * exp_dim * 4 + 64)?;
        let dec_nk = NMAX * top_k;
        // (the scales of FP16 planes go behind the rows of the second plane: `launch_grouped_experts`)
        let qp = [Buf::direct(nk_buf * exp_dim * 2 + 64)?, Buf::direct(nk_buf * exp_dim * 2 + dec_nk * exp_dim / 8 + 64)?];
        let dec_pos = Buf::direct(dec_nk * 4 + 64)?;
        let dec_src = Buf::direct(dec_nk * 4 + 64)?;
        let dec_xg = [
            Buf::direct(dec_nk * lat_dim * 2 + 64)?,
            Buf::direct(dec_nk * lat_dim * 2 + dec_nk * lat_dim / 8 + 64)?,
        ];
        let dec_lat_f = Buf::direct(NMAX * lat_dim * 4 + 64)?;
        let (lat_f, pos, src, xg) = if big_on {
            (
                Some(Buf::direct(rows * lat_dim * 4 + 64)?),
                Some(Buf::direct(nk_buf * 4 + 64)?),
                Some(Buf::direct(nk_buf * 4 + 64)?),
                Some([Buf::direct(nk_buf * lat_dim * 2 + 64)?, Buf::direct(nk_buf * lat_dim * 2 + 64)?]),
            )
        } else {
            (None, None, None, None)
        };
        let (tp_wd, tp_wd_elems, tp_x16, tp_y) = if plan.tp_big {
            let wd_elems = (16usize << 20) / 2;
            (
                Some(Buf::direct(wd_elems * 2 + 64)?),
                wd_elems,
                Some(Buf::direct(rows * cfg.dim.max(cfg.hidden_dim) * 2 + 64)?),
                Some(Buf::direct(rows * plan.tp_max_rows.max(64) * 4 + 64)?),
            )
        } else {
            (None, 0, None, None)
        };
        let new_ev = || cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr);
        let ev = new_ev()?;
        let ev_lane = [[new_ev()?, new_ev()?, new_ev()?], [new_ev()?, new_ev()?, new_ev()?]];
        rc.sync()?;

        Ok(Self {
            c: rc,
            fx,
            hfx,
            arena,
            pool,
            stage,
            layers: peer_layers,
            mtp: None,
            mtp_arena: None,
            pidx,
            w1_act,
            w2_act,
            lat_p,
            y1,
            qp,
            dec_pos,
            dec_src,
            dec_xg,
            dec_lat_f,
            lat_f,
            pos,
            src,
            xg,
            tp_wd,
            tp_wd_elems,
            tp_x16,
            tp_y,
            ev,
            ev_lane,
            big_on,
        })
    }
}

/// The projection of a mixer beside a choice of experts is the other cards' work alone (two of them at least), done while
/// the first card chooses. `CMF_NC_PROJ_PEERS=0`: every card has its part, after the choice, as elsewhere than over cards
/// under 40 GB by default.
fn proj_on_peers(peers: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = || match std::env::var("CMF_NC_PROJ_PEERS").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => span::by_default(),
    };
    peers >= 2 && *ON.get_or_init(on) && route_first()
}

/// `CMF_NC_SPLIT_SHARED=0`: the shared experts stay on the first card.
fn split_shared_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_SPLIT_SHARED").as_deref() != Ok("0"))
}

/// The shared expert on the first card: the first matrix with its clamped
/// ReLU^2 into `sh_p`, the second into `out`.
fn shared_whole(m0: Arc<DevMat>, m1: Arc<DevMat>, sh_p: &[Buf; 2], out: u64, cfg: &Cfg) -> Res<SharedD> {
    let (h, dim) = (cfg.exp_hidden_dim, cfg.dim);
    let s0 = mmaset_kind_lim(&[(&m0, sh_p[0].ptr, sh_p[1].ptr, h, h)], 6 | 0x8000, cfg.clamp_scale)?;
    let s1 = mmaset(&[(&m1, out, 0, dim, dim)])?;
    Ok(SharedD::Whole { s0, s1, mats: [m0, m1] })
}

fn build(c: &Ctx, st: &mut State, g: &Globals, layers: &[Layer], cfg: &Cfg) -> Res<Dev> {
    admits(g, layers, cfg)?;
    let _ = pdl_on();
    let slabs = super::super::SlabScope::enter();
    let hfx = match st.hyb.funcs.values().next() {
        Some(f) => f.clone(),
        None => {
            let f = Arc::new(load_funcs(c, 1, 128)?);
            st.hyb.funcs.insert((1, 128), f.clone());
            f
        }
    };
    let fx = compile_fx(c, cfg)?;

    let big_on = bmax() > NMAX && prec().0 == Gemm::Half;
    let rows = if big_on { bmax() } else { NMAX };
    let cap = crate::nemochonk::context().min(cfg.max_pos).max(16);
    let all = talks::pool(cap, pool::on());

    struct ArenaEnd;
    impl Drop for ArenaEnd {
        fn drop(&mut self) {
            ARENA.with(|x| x.set((0, 0, 0)));
            ARENA_HOST.with(|x| x.set((0, 0, 0)));
            ARENA_EXP_DEV.with(|x| x.set(usize::MAX));
            EXPERT_MAT.with(|x| x.set(false));
        }
    }
    let _arena_end = ArenaEnd;
    let placement = plan_placement(c, st, g, layers, cfg, rows, cap, all, big_on)?;

    let mut remotes: Vec<RemoteNc> = if placement.peers.is_empty() {
        Vec::new()
    } else {
        std::thread::scope(|sc| {
            let hs: Vec<_> = placement
                .peers
                .iter()
                .map(|pp| sc.spawn(|| RemoteNc::build(pp, &g.model, layers, cfg, rows, big_on)))
                .collect();
            let mut out = Vec::with_capacity(hs.len());
            for h in hs {
                out.push(h.join().map_err(|_| "peer builder panicked".to_string())??);
            }
            Ok::<Vec<RemoteNc>, String>(out)
        })?
    };
    let _ = c.current();
    let more_pools: Vec<pool::Pool> = remotes.iter_mut().map(|r| std::mem::take(&mut r.pool)).collect();
    let mut own_pool = pool::Pool::default();
    let cache_arena = if placement.use_exp_cache && placement.primary_exp_bytes > 0 {
        Some(own_pool.places(c, placement.primary_exp_bytes)?)
    } else {
        None
    };
    let cache_stage = if placement.use_exp_cache {
        Some(Buf::direct(placement.cache_stage_bytes)?)
    } else {
        None
    };
    let places = pool::laid_out(&placement.primary_layer_slots);

    let dim = cfg.dim;
    let vocab = g.lm_head.rows();
    let q_dim = cfg.gdp_qk_heads * cfg.gdp_qk_hd;
    let k_dim = cfg.gdp_qk_heads * cfg.gdp_nh * cfg.gdp_qk_hd;
    let v_dim = cfg.gdp_v_heads * cfg.gdp_nh * cfg.gdp_v_hd;
    let o_dim = cfg.gdp_v_heads * cfg.gdp_v_hd;
    let mqa_q_dim = cfg.mqa_heads * cfg.mqa_hd;
    let mqa_kv_dim = cfg.mqa_kv_heads * cfg.mqa_hd;
    let ix_q_dim = cfg.ix_nh * cfg.ix_hd;
    let lat_dim = cfg.latent_dim;
    let exp_dim = cfg.exp_hidden_dim;
    let top_k = cfg.top_k;
    let num_experts = cfg.num_experts;
    let hist = cfg.gdp_conv_k.saturating_sub(1);
    let max_ffn = cfg.hidden_dim.max(exp_dim);

    let f4 = |n: usize| Buf::new(n.max(16) * 4);
    let h2 = |n: usize| Buf::new(n.max(16) * 2 + 64);

    let emb = f4(rows * dim)?;
    let streams = f4(rows * cfg.num_residuals * dim)?;
    let x = f4(rows * dim)?;
    let xp = [h2(rows * dim)?, h2(rows * dim)?];
    let sc_x = f4(rows * dim)?;
    let sc_xp = [h2(rows * dim)?, h2(rows * dim)?];
    let mix_out = f4(rows * dim)?;
    let ffn_out = f4(rows * dim)?;

    // GDP scratch
    let q_f = f4(rows * q_dim)?;
    let k_f = f4(rows * k_dim)?;
    let v_f = f4(rows * v_dim)?;
    let gate_f = f4(rows * o_dim)?;
    let decay_raw = f4(rows * cfg.gdp_v_heads)?;
    let beta_raw = f4(rows * cfg.gdp_v_heads * cfg.gdp_nh)?;
    let qc_f = f4(rows * q_dim)?;
    let kc_f = f4(rows * k_dim)?;
    let vc_f = f4(rows * v_dim)?;
    let gdp_o = f4(rows * o_dim)?;
    let gdp_op = [h2(rows * o_dim)?, h2(rows * o_dim)?];

    // DSA scratch
    let mq_f = f4(rows * mqa_q_dim)?;
    let mk_f = f4(rows * mqa_kv_dim)?;
    let mv_f = f4(rows * mqa_kv_dim)?;
    let q_in_f = f4(rows * dim)?;
    let q_in_p = [h2(rows * dim)?, h2(rows * dim)?];
    let iq_f = f4(rows * ix_q_dim)?;
    let ik_f = f4(rows * cfg.ix_hd)?;
    let ik_n_f = f4(rows * cfg.ix_hd)?;
    let iw_f = f4(rows * cfg.ix_nh)?;
    let ix_scores = if big_on && pool::on() {
        own_pool.talk(c, span::score_rows(rows) * 4, NMAX * cap * 4, all)?
    } else {
        f4(if big_on { span::score_rows(rows) } else { rows } * cap)?
    };
    let sel_pos = f4(rows * cfg.ix_topk)?;
    let sel_cnt = f4(rows)?;
    let dsa_o = f4(rows * mqa_q_dim)?;
    let dsa_op = [h2(rows * mqa_q_dim)?, h2(rows * mqa_q_dim)?];

    // FFN / MoE scratch
    let dh = f4(rows * max_ffn)?;
    let dh_p = [h2(rows * max_ffn)?, h2(rows * max_ffn)?];
    let (pidx, pwt, lat_f) = route_buffers(rows, cfg)?;
    let lat_p = [h2(rows * lat_dim)?, h2(rows * lat_dim)?];
    let lg = f4(rows * num_experts)?;
    let dec_nk = NMAX * top_k;
    let hj = std::mem::size_of::<HyJob>();
    let w1_act = Buf::new(dec_nk.max(1) * hj + 64)?;
    let w2_act = Buf::new(dec_nk.max(1) * hj + 64)?;
    let nk_buf = if big_on { span::expert_rows(rows) * top_k } else { dec_nk };
    let y1 = f4(nk_buf * exp_dim)?;
    let qp = [h2(nk_buf * exp_dim)?, h2(nk_buf * exp_dim + dec_nk * exp_dim / 16)?];
    let y2 = f4(nk_buf * lat_dim)?;
    let acc_norm = f4(rows * lat_dim)?;
    let acc_p = [h2(rows * lat_dim)?, h2(rows * lat_dim)?];
    let sh_h = f4(rows * exp_dim)?;
    let sh_p = [h2(rows * exp_dim)?, h2(rows * exp_dim)?];
    let sh_out = f4(rows * dim)?;
    let extra_acc = f4(rows * lat_dim)?;
    let dec_pos = f4(dec_nk)?;
    let dec_src = f4(dec_nk)?;
    let dec_xg = [h2(dec_nk * lat_dim)?, h2(dec_nk * lat_dim + dec_nk * lat_dim / 16)?];
    // IDs and probabilities first; then one aligned (score, ID) pair per tile and row.
    let argmax_ids = f4(2 * NMAX * (1 + argmax_parts(vocab)))?;

    let fin = f4(rows * dim)?;
    let fin_p = [h2(rows * dim)?, h2(rows * dim)?];
    let logits = f4(NMAX * vocab)?;
    let cr = f4(4 * talks::rows())?;

    let head_spec = [(&g.lm_head, logits.ptr, vocab)];
    let head = Tp4Set::build(c, st, &hfx, &remotes, &g.model, &head_spec, false, placement.use_tp, None)?;
    let norm = f32b(&g.norm)?;
    let wide_readout = f32b(&g.wide_readout_logit)?;

    let big = if big_on {
        let wd_elems = (64usize << 20) / 2;
        let jmax = num_experts + nk_buf.div_ceil(64) + 1;
        Some(Big {
            x16: h2(rows * dim)?,
            m16: h2(rows * max_ffn.max(mqa_q_dim).max(o_dim).max(lat_dim))?,
            expand: expander(&fx, &hfx),
            wd: Buf::new(wd_elems * 2 + 64)?,
            wd_elems,
            pos: f4(nk_buf)?,
            src: f4(nk_buf)?,
            xg: [h2(nk_buf * lat_dim)?, h2(nk_buf * lat_dim)?],
            w1_act: Buf::new(jmax * hj + 64)?,
            w2_act: Buf::new(jmax * hj + 64)?,
            jmax,
            nk_max: nk_buf,
        })
    } else {
        None
    };

    let mut has_cpu_overflow = false;
    let mut has_vram_overflow = false;
    let mut layer_ds = Vec::with_capacity(layers.len());
    for (li, l) in layers.iter().enumerate() {
        let attn_wr = WideD {
            read: f32b(&l.attn_wr.read_logit)?,
            write: f32b(&l.attn_wr.write_logit)?,
            ret: f32b(&l.attn_wr.retention_logit)?,
        };
        let input_norm = f32b(&l.input_norm)?;
        let mixer = match &l.mixer {
            Mixer::Gdp(gdp) => {
                let first = placement.use_tp && proj_on_peers(remotes.len()) && matches!(l.ffn, FfnBlock::Moe(_));
                let proj = Tp4Set::build_from(
                    usize::from(first),
                    c,
                    st,
                    &hfx,
                    &remotes,
                    &g.model,
                    &[
                        (&gdp.wq, q_f.ptr, q_dim),
                        (&gdp.wk, k_f.ptr, k_dim),
                        (&gdp.wv, v_f.ptr, v_dim),
                        (&gdp.wo_gate, gate_f.ptr, o_dim),
                    ],
                    placement.use_tp,
                    None,
                )?;
                let wo_set = Tp4Set::build(
                    c,
                    st,
                    &hfx,
                    &remotes,
                    &g.model,
                    &[(&gdp.wo, mix_out.ptr, dim)],
                    big_on,
                    false,
                    None,
                )?;
                let spec = if spec_on() {
                    Some(GdpSpecBufs {
                        s_snap: zeroed(talks::talks() * cfg.gdp_v_heads * cfg.gdp_v_hd * cfg.gdp_qk_hd * 4, c.stream)?,
                        conv_q_snap: zeroed(talks::talks() * q_dim * hist * 4, c.stream)?,
                        conv_k_snap: zeroed(talks::talks() * k_dim * hist * 4, c.stream)?,
                        conv_v_snap: zeroed(talks::talks() * v_dim * hist * 4, c.stream)?,
                        tape_q: f4(talks::rows() * q_dim)?,
                        tape_k: f4(talks::rows() * k_dim)?,
                        tape_v: f4(talks::rows() * v_dim)?,
                        tape_decay: f4(talks::rows() * cfg.gdp_v_heads)?,
                        tape_beta: f4(talks::rows() * cfg.gdp_v_heads * cfg.gdp_nh)?,
                    })
                } else {
                    None
                };
                MixerD::Gdp(Box::new(GdpD {
                    proj,
                    wo: wo_set,
                    w_decay: f32b(&gdp.w_decay)?,
                    w_beta: f32b(&gdp.w_beta)?,
                    q_conv: f32b(&gdp.q_conv)?,
                    k_conv: f32b(&gdp.k_conv)?,
                    v_conv: f32b(&gdp.v_conv)?,
                    o_norm: f32b(&gdp.o_norm)?,
                    a_log: f32b(&gdp.a_log)?,
                    dt_bias: f32b(&gdp.dt_bias)?,
                    conv_q: zeroed(talks::seats() * q_dim * hist * 4, c.stream)?,
                    conv_k: zeroed(talks::seats() * k_dim * hist * 4, c.stream)?,
                    conv_v: zeroed(talks::seats() * v_dim * hist * 4, c.stream)?,
                    s: zeroed(talks::seats() * cfg.gdp_v_heads * cfg.gdp_v_hd * cfg.gdp_qk_hd * 4, c.stream)?,
                    spec,
                }))
            }
            Mixer::Dsa(d) => {
                let qkv = Tp4Set::build(
                    c,
                    st,
                    &hfx,
                    &remotes,
                    &g.model,
                    &[
                        (&d.wq, mq_f.ptr, mqa_q_dim),
                        (&d.wk, mk_f.ptr, mqa_kv_dim),
                        (&d.wv, mv_f.ptr, mqa_kv_dim),
                    ],
                    big_on,
                    placement.use_tp,
                    None,
                )?;
                let wo_set = Tp4Set::build(
                    c,
                    st,
                    &hfx,
                    &remotes,
                    &g.model,
                    &[(&d.wo, mix_out.ptr, dim)],
                    big_on,
                    false,
                    None,
                )?;
                let indexer = match &d.indexer {
                    Some(ix) => {
                        let wqb = mat(c, st, &ix.wq_b)?;
                        drop_mmap_pages(&g.model, &ix.wq_b);
                        let wqb_set = mmaset(&[(&wqb, iq_f.ptr, 0, ix_q_dim, ix_q_dim)])?;
                        let ik_cache = own_pool.talk(c, cfg.ix_hd * 2, 0, all)?;
                        c.kv_bytes.fetch_add(ik_cache.bytes as u64, Ordering::Relaxed);
                        Some(IndexerD {
                            wq_b: wqb_set,
                            wq_b_mat: wqb,
                            wk: f32b(&ix.wk)?,
                            weights_proj: f32b(&ix.weights_proj)?,
                            q_in_norm_w: f32b(&ix.q_in_norm_w)?,
                            q_in_norm_b: f32b(&ix.q_in_norm_b)?,
                            k_norm_w: f32b(&ix.k_norm_w)?,
                            k_norm_b: f32b(&ix.k_norm_b)?,
                            ik_cache,
                        })
                    }
                    None => None,
                };
                let k_cache = own_pool.talk(c, mqa_kv_dim * 2, 0, all)?;
                let v_cache = own_pool.talk(c, mqa_kv_dim * 2, 0, all)?;
                c.kv_bytes
                    .fetch_add((k_cache.bytes + v_cache.bytes) as u64, Ordering::Relaxed);
                MixerD::Dsa(Box::new(DsaD {
                    qkv,
                    wo: wo_set,
                    indexer,
                    use_sparse: d.use_sparse,
                    k_cache,
                    v_cache,
                }))
            }
        };

        let ffn_wr = l
            .ffn_wr
            .as_ref()
            .map(|wr| -> Res<WideD> {
                Ok(WideD {
                    read: f32b(&wr.read_logit)?,
                    write: f32b(&wr.write_logit)?,
                    ret: f32b(&wr.retention_logit)?,
                })
            })
            .transpose()?;
        let post_norm = l.post_norm.as_ref().map(|v| f32b(v)).transpose()?;

        let ffn = match &l.ffn {
            FfnBlock::None => FfnD::None,
            FfnBlock::Dense { w1, w2 } => {
                let s1 = Tp4Set::build(
                    c,
                    st,
                    &hfx,
                    &remotes,
                    &g.model,
                    &[(w1, dh.ptr, cfg.hidden_dim)],
                    big_on,
                    placement.use_tp,
                    Some((dh_p[0].ptr, dh_p[1].ptr, cfg.clamp_scale)),
                )?;
                let s2 = Tp4Set::build(
                    c,
                    st,
                    &hfx,
                    &remotes,
                    &g.model,
                    &[(w2, ffn_out.ptr, dim)],
                    big_on,
                    placement.use_tp,
                    None,
                )?;
                FfnD::Dense {
                    w1: s1,
                    w2: s2,
                }
            }
            FfnBlock::Moe(m) => {
                let md = mat(c, st, &m.down)?;
                let mu = mat(c, st, &m.up)?;
                let shared = if placement.split_shared {
                    let part = |st: &mut State, t: &QTensor, y: u64, rows: usize, relu2| {
                        Tp4Set::build_from(1, c, st, &hfx, &remotes, &g.model, &[(t, y, rows)], true, relu2)
                    };
                    SharedD::Split(Box::new([
                        part(st, &m.shared[0], sh_h.ptr, exp_dim, Some((sh_p[0].ptr, sh_p[1].ptr, cfg.clamp_scale)))?,
                        part(st, &m.shared[1], sh_out.ptr, dim, None)?,
                    ]))
                } else {
                    shared_whole(mat(c, st, &m.shared[0])?, mat(c, st, &m.shared[1])?, &sh_p, sh_out.ptr, cfg)?
                };
                for t in [&m.down, &m.up, &m.shared[0], &m.shared[1]] {
                    drop_mmap_pages(&g.model, t);
                }
                let down = mmaset(&[(&md, lat_f.ptr, 0, lat_dim, lat_dim)])?;
                let up = mmaset(&[(&mu, ffn_out.ptr, 0, dim, dim)])?;

                let mut w1_jobs = Vec::with_capacity(m.experts.len());
                let mut w2_jobs = Vec::with_capacity(m.experts.len());
                let mut w1_jobs_dev = Vec::with_capacity(m.experts.len());
                let mut w2_jobs_dev = Vec::with_capacity(m.experts.len());
                let mut exp_mats = Vec::new();
                let homes = &placement.exp_home[li];
                let mut has_host_arena = false;
                let mut has_cpu_pool = false;
                let mut cache = None;

                if placement.use_exp_cache {
                    has_cpu_overflow = true;
                    has_vram_overflow = true;
                    has_cpu_pool = true;
                    w1_jobs.resize(m.experts.len(), job_zero());
                    w2_jobs.resize(m.experts.len(), job_zero());
                    w1_jobs_dev.resize(m.experts.len(), job_zero());
                    w2_jobs_dev.resize(m.experts.len(), job_zero());

                    let mut card_iters: Vec<Vec<(usize, u64, usize)>> = Vec::with_capacity(1 + remotes.len());
                    let mut c0 = Vec::new();
                    if let Some(ca) = &cache_arena {
                        for (i, &bytes) in placement.primary_layer_slots.get(li).into_iter().flatten().enumerate() {
                            c0.push((0usize, ca.ptr + places[li][i] as u64, bytes));
                        }
                    }
                    card_iters.push(c0);
                    for (pi, rm) in remotes.iter().enumerate() {
                        let cp = rm.layers[li].as_ref().map_or_else(Vec::new, |rl| {
                            rl.slot_bases.iter().map(|&(p, bytes)| (pi + 1, p, bytes)).collect()
                        });
                        card_iters.push(cp);
                    }
                    let max_len = card_iters.iter().map(Vec::len).max().unwrap_or(0);
                    let mut slots = Vec::new();
                    for idx in 0..max_len {
                        for cv in &card_iters {
                            if let Some(&(card, base_ptr, bytes)) = cv.get(idx) {
                                slots.push(CacheSlot {
                                    card,
                                    base_ptr,
                                    bytes,
                                    resident: None,
                                    last_used: 0,
                                    promoting: false,
                                    prefetched_unused: false,
                                    pinned: false,
                                    lent: false,
                                });
                            }
                        }
                    }
                    let free_count = slots.len();
                    cache = Some(Mutex::new(LayerExpCache {
                        need: placement.slot_need[li].clone(),
                        homes: homes.clone(),
                        exp_to_slot: vec![None; m.experts.len()],
                        hit_count: vec![0u32; m.experts.len()],
                        freq: vec![0u16; m.experts.len()],
                        heat: vec![0f32; m.experts.len()],
                        slow: vec![0f32; m.experts.len()],
                        ahead: Vec::new(),
                        told: 0,
                        gone: Vec::new(),
                        prof_counts: vec![0u64; m.experts.len()],
                        only: vec![false; m.experts.len()],
                        age_ops: 0,
                        admit_rejects: 0,
                        inflight_exps: vec![false; m.experts.len()],
                        slots,
                        tick: 0,
                        free_count,
                        next_rr: 0,
                        hits: 0,
                        misses: 0,
                        promotions: 0,
                    }));
                } else {
                    for ([ew1, ew2], &home) in m.experts.iter().zip(homes) {
                        match home {
                            ExpHome::PrimaryVram => {
                                EXPERT_MAT.with(|x| x.set(false));
                                ARENA_EXP_DEV.with(|x| x.set(usize::MAX));
                                let m1 = mat(c, st, ew1)?;
                                let m2 = mat(c, st, ew2)?;
                                drop_mmap_pages(&g.model, ew1);
                                drop_mmap_pages(&g.model, ew2);
                                let (j1, j2) = exp_jobs(&m1, &m2, exp_dim);
                                w1_jobs.push(j1);
                                w2_jobs.push(j2);
                                w1_jobs_dev.push(j1);
                                w2_jobs_dev.push(j2);
                                exp_mats.push(m1);
                                exp_mats.push(m2);
                            }
                            ExpHome::HostArena => {
                                EXPERT_MAT.with(|x| x.set(true));
                                ARENA_EXP_DEV.with(|x| x.set(0));
                                let m1 = mat(c, st, ew1)?;
                                let m2 = mat(c, st, ew2)?;
                                let in_vram = !st
                                    .hyb
                                    .host_arenas
                                    .iter()
                                    .any(|h| h.holds(m1.w.ptr) || h.holds(m2.w.ptr));
                                let (j1, j2) = exp_jobs(&m1, &m2, exp_dim);
                                w1_jobs.push(j1);
                                w2_jobs.push(j2);
                                if in_vram {
                                    drop_mmap_pages(&g.model, ew1);
                                    drop_mmap_pages(&g.model, ew2);
                                    w1_jobs_dev.push(j1);
                                    w2_jobs_dev.push(j2);
                                } else {
                                    if host_gpu_decode() {
                                        drop_mmap_pages(&g.model, ew1);
                                        drop_mmap_pages(&g.model, ew2);
                                    }
                                    has_vram_overflow = true;
                                    has_host_arena = true;
                                    w1_jobs_dev.push(job_zero());
                                    w2_jobs_dev.push(job_zero());
                                }
                                exp_mats.push(m1);
                                exp_mats.push(m2);
                            }
                            ExpHome::Peer(_) => {
                                w1_jobs.push(job_zero());
                                w2_jobs.push(job_zero());
                                w1_jobs_dev.push(job_zero());
                                w2_jobs_dev.push(job_zero());
                            }
                            ExpHome::CpuPool => {
                                has_cpu_overflow = true;
                                has_vram_overflow = true;
                                has_cpu_pool = true;
                                w1_jobs.push(job_zero());
                                w2_jobs.push(job_zero());
                                w1_jobs_dev.push(job_zero());
                                w2_jobs_dev.push(job_zero());
                            }
                        }
                    }
                    EXPERT_MAT.with(|x| x.set(false));
                    ARENA_EXP_DEV.with(|x| x.set(usize::MAX));
                }

                let one_kd = |tab: &[HyJob]| {
                    let active: Vec<&HyJob> = tab.iter().filter(|j| j.rows > 0).collect();
                    let d = active.first().and_then(|j| kd_of(j.kind & 0xFF))?;
                    active
                        .iter()
                        .all(|j| kd_of(j.kind & 0xFF) == Some(d))
                        .then_some(d)
                };
                let kd = if placement.use_exp_cache {
                    uniform_moe_kd(m)
                } else {
                    (one_kd(&w1_jobs), one_kd(&w2_jobs))
                };
                let kd_dev = (one_kd(&w1_jobs_dev), one_kd(&w2_jobs_dev));
                let has_cpu_big = has_cpu_pool;
                let has_cpu_dec = if host_gpu_decode() {
                    has_cpu_pool
                } else {
                    has_host_arena || has_cpu_pool
                };

                FfnD::Moe(Box::new(MoeD {
                    shortcut_read: f32b(&m.shortcut_read_logit)?,
                    shortcut_norm: f32b(&m.shortcut_norm)?,
                    gate: f32b(&m.gate)?,
                    bias: f32b(&m.router_biases)?,
                    norm: f32b(&m.norm)?,
                    down,
                    up,
                    shared,
                    mats: [md, mu],
                    w1_tab: Buf::from_slice(&w1_jobs)?,
                    w2_tab: Buf::from_slice(&w2_jobs)?,
                    w1_tab_dev: Buf::from_slice(&w1_jobs_dev)?,
                    w2_tab_dev: Buf::from_slice(&w2_jobs_dev)?,
                    kd,
                    kd_dev,
                    homes: homes.clone(),
                    cache,
                    has_host_arena,
                    has_cpu_pool,
                    has_cpu_big,
                    has_cpu_dec,
                    _exp_mats: exp_mats,
                }))
            }
        };

        layer_ds.push(LayerD {
            attn_wr,
            input_norm,
            mixer,
            ffn_wr,
            post_norm,
            ffn,
        });
    }

    tracing::debug!(
        "mistral_large5 on CUDA built in {}; {} layers, ctx={}, rows={}",
        slabs.report(),
        layer_ds.len(),
        cap,
        rows
    );

    let cpu_stage = if has_cpu_overflow || has_vram_overflow {
        HostArena::new(cpu_stage_bytes(rows, cfg)).ok()
    } else {
        None
    };
    let ev_route = cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr)?;
    let ev_cpu = cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr)?;
    let ev_tp = cu::event::create(cs::CUevent_flags::CU_EVENT_DISABLE_TIMING).map_err(derr)?;
    let _ = placement.primary_exp_bytes;
    let _ = placement.host_cap;
    let _ = placement.use_host_arena;
    let _ = placement.tp_dense_bytes;
    let _ = placement.non_tp_dense_bytes;
    let _ = placement.tp_per_card_bytes;
    let promoter = if placement.use_exp_cache && async_promo_on() {
        Some(AsyncPromoter::new(&g.model, &fx, &hfx, &remotes, placement.cache_stage_bytes)?)
    } else {
        None
    };
    let mut pf_target = vec![None; layer_ds.len()];
    let (pf_lg, pf_host) = if placement.use_exp_cache && promoter.is_some() && prefetch_on() {
        let moe_lis: Vec<usize> = layer_ds
            .iter()
            .enumerate()
            .filter_map(|(li, ld)| matches!(&ld.ffn, FfnD::Moe(m) if m.cache.is_some()).then_some(li))
            .collect();
        let la = prefetch_lookahead();
        let min_l = prefetch_min_layer();
        for (p, &li) in moe_lis.iter().enumerate() {
            if p + la < moe_lis.len() {
                let dst = moe_lis[p + la];
                if dst >= min_l {
                    pf_target[li] = Some(dst);
                }
            }
        }
        let pf_bytes = NMAX * cfg.num_experts * 4;
        let lg_b = Buf::new(pf_bytes.max(64))?;
        let host_b = HostArena::new(pf_bytes.next_multiple_of(256)).ok();
        let n_pf = pf_target.iter().filter(|x| x.is_some()).count();
        tracing::info!(
            "mistral_large5 zero-shot lookahead prefetch enabled: {n_pf} layers (lookahead={la}, M={}, max={}, min_layer={min_l}, q={})",
            prefetch_m(),
            prefetch_max(),
            prefetch_q(),
        );
        (Some(lg_b), host_b)
    } else {
        (None, None)
    };

    // Build optional 4-GPU VRAM-resident native depth-3 MTP drafter (`has_cpu_dec = false`).
    let mtp_d = if let Some(mtp) = g.mtp.as_ref().filter(|_| spec_on()) {
        ARENA.with(|x| x.set((0, 0, 0)));
        ARENA_HOST.with(|x| x.set((0, 0, 0)));
        ARENA_EXP_DEV.with(|x| x.set(usize::MAX));
        EXPERT_MAT.with(|x| x.set(false));

        let n_cards = 1 + remotes.len();
        let h_last = zeroed(talks::seats() * dim * 4, c.stream)?;
        let h_cur = zeroed(rows * dim * 4, c.stream)?;
        let h_batch = zeroed(NMAX * dim * 4, c.stream)?;
        let cat_p = [h2(NMAX * 2 * dim)?, h2(NMAX * 2 * dim)?];
        let fin_raw = zeroed(rows * dim * 4, c.stream)?;
        let emb_mtp = zeroed(rows * dim * 4, c.stream)?;
        let lazy_h = zeroed(talks::seats() * lazy_cap() * dim * 4, c.stream)?;
        let lazy_e = zeroed(talks::seats() * lazy_cap() * dim * 4, c.stream)?;

        let lin_mat = mat(c, st, &mtp.linear)?;
        drop_mmap_pages(&mtp.file, &mtp.linear);
        let linear = mmaset(&[(&lin_mat, h_cur.ptr, 0, dim, dim)])?;

        let dsa_qkv = Tp4Set::build(
            c,
            st,
            &hfx,
            &[],
            &mtp.file,
            &[
                (&mtp.dsa.wq, mq_f.ptr, mqa_q_dim),
                (&mtp.dsa.wk, mk_f.ptr, mqa_kv_dim),
                (&mtp.dsa.wv, mv_f.ptr, mqa_kv_dim),
            ],
            false,
            false,
            None,
        )?;
        let dsa_wo = Tp4Set::build(
            c,
            st,
            &hfx,
            &[],
            &mtp.file,
            &[(&mtp.dsa.wo, mix_out.ptr, dim)],
            false,
            false,
            None,
        )?;
        let dsa_ix = match &mtp.dsa.indexer {
            Some(ix) => {
                let wqb = mat(c, st, &ix.wq_b)?;
                drop_mmap_pages(&mtp.file, &ix.wq_b);
                let wqb_set = mmaset(&[(&wqb, iq_f.ptr, 0, ix_q_dim, ix_q_dim)])?;
                let ik_cache = own_pool.talk(c, cfg.ix_hd * 2, 0, all)?;
                c.kv_bytes.fetch_add(ik_cache.bytes as u64, Ordering::Relaxed);
                Some(IndexerD {
                    wq_b: wqb_set,
                    wq_b_mat: wqb,
                    wk: f32b(&ix.wk)?,
                    weights_proj: f32b(&ix.weights_proj)?,
                    q_in_norm_w: f32b(&ix.q_in_norm_w)?,
                    q_in_norm_b: f32b(&ix.q_in_norm_b)?,
                    k_norm_w: f32b(&ix.k_norm_w)?,
                    k_norm_b: f32b(&ix.k_norm_b)?,
                    ik_cache,
                })
            }
            None => None,
        };
        let mtp_k_cache = own_pool.talk(c, mqa_kv_dim * 2, 0, all)?;
        let mtp_v_cache = own_pool.talk(c, mqa_kv_dim * 2, 0, all)?;
        c.kv_bytes
            .fetch_add((mtp_k_cache.bytes + mtp_v_cache.bytes) as u64, Ordering::Relaxed);
        let dsa = DsaD {
            qkv: dsa_qkv,
            wo: dsa_wo,
            indexer: dsa_ix,
            use_sparse: mtp.dsa.use_sparse,
            k_cache: mtp_k_cache,
            v_cache: mtp_v_cache,
        };

        let md = mat(c, st, &mtp.moe.down)?;
        let mu = mat(c, st, &mtp.moe.up)?;
        let ms0 = mat(c, st, &mtp.moe.shared[0])?;
        let ms1 = mat(c, st, &mtp.moe.shared[1])?;
        for t in [&mtp.moe.down, &mtp.moe.up, &mtp.moe.shared[0], &mtp.moe.shared[1]] {
            drop_mmap_pages(&mtp.file, t);
        }
        let down = mmaset(&[(&md, lat_f.ptr, 0, lat_dim, lat_dim)])?;
        let up = mmaset(&[(&mu, ffn_out.ptr, 0, dim, dim)])?;
        let shared = shared_whole(ms0, ms1, &sh_p, sh_out.ptr, cfg)?;

        let one_kd = |tab: &[HyJob]| {
            let active: Vec<&HyJob> = tab.iter().filter(|j| j.rows > 0).collect();
            let d = active.first().and_then(|j| kd_of(j.kind & 0xFF))?;
            active
                .iter()
                .all(|j| kd_of(j.kind & 0xFF) == Some(d))
                .then_some(d)
        };

        // Primary card experts (`e % n_cards == 0`).
        let mut c0_bytes = 0usize;
        for (e, [w1, w2]) in mtp.moe.experts.iter().enumerate() {
            if e % n_cards == 0 {
                c0_bytes += dev_bytes(w1) + dev_bytes(w2) + 512;
            }
        }
        let mtp_exp_arena = if c0_bytes > 0 {
            let ab = Buf::direct(c0_bytes.max(4096))?;
            ARENA.with(|x| x.set((ab.ptr, ab.bytes, 0)));
            Some(ab)
        } else {
            None
        };
        let mut w1_jobs = Vec::with_capacity(mtp.moe.experts.len());
        let mut w2_jobs = Vec::with_capacity(mtp.moe.experts.len());
        let mut exp_mats = Vec::new();
        let mut homes = Vec::with_capacity(mtp.moe.experts.len());
        for (e, [ew1, ew2]) in mtp.moe.experts.iter().enumerate() {
            let card = e % n_cards;
            if card == 0 {
                let m1 = mat(c, st, ew1)?;
                let m2 = mat(c, st, ew2)?;
                drop_mmap_pages(&mtp.file, ew1);
                drop_mmap_pages(&mtp.file, ew2);
                let (j1, j2) = exp_jobs(&m1, &m2, exp_dim);
                w1_jobs.push(j1);
                w2_jobs.push(j2);
                exp_mats.push(m1);
                exp_mats.push(m2);
                homes.push(ExpHome::PrimaryVram);
            } else {
                w1_jobs.push(job_zero());
                w2_jobs.push(job_zero());
                homes.push(ExpHome::Peer(card - 1));
            }
        }
        ARENA.with(|x| x.set((0, 0, 0)));

        // Peer card experts (`e % n_cards == pi + 1`), built in parallel across peers.
        std::thread::scope(|sc| -> Res<()> {
            let mut handles = Vec::with_capacity(remotes.len());
            for (pi, rm) in remotes.iter_mut().enumerate() {
                let target_card = pi + 1;
                let mtp_ref = mtp;
                let cfg_ref = cfg;
                handles.push(sc.spawn(move || -> Res<()> {
                    let _on = super::super::CardGuard::enter(rm.c);
                    let mut p_bytes = 0usize;
                    for (e, [w1, w2]) in mtp_ref.moe.experts.iter().enumerate() {
                        if e % n_cards == target_card {
                            p_bytes += dev_bytes(w1) + dev_bytes(w2) + 512;
                        }
                    }
                    if p_bytes == 0 {
                        return Ok(());
                    }
                    let arena = Buf::direct(p_bytes.max(4096))?;
                    rm.c.resident.fetch_add(arena.bytes as u64, Ordering::Relaxed);
                    struct PAEnd;
                    impl Drop for PAEnd {
                        fn drop(&mut self) {
                            ARENA.with(|x| x.set((0, 0, 0)));
                            ARENA_HOST.with(|x| x.set((0, 0, 0)));
                            ARENA_EXP_DEV.with(|x| x.set(usize::MAX));
                            EXPERT_MAT.with(|x| x.set(false));
                        }
                    }
                    let _end = PAEnd;
                    ARENA.with(|x| x.set((arena.ptr, arena.bytes, 0)));
                    ARENA_HOST.with(|x| x.set((0, 0, 0)));
                    ARENA_EXP_DEV.with(|x| x.set(usize::MAX));
                    EXPERT_MAT.with(|x| x.set(false));

                    let mut pw1 = vec![job_zero(); mtp_ref.moe.experts.len()];
                    let mut pw2 = vec![job_zero(); mtp_ref.moe.experts.len()];
                    let mut pmats = Vec::new();
                    let mut r_st = rm.c.st.lock().unwrap();
                    for (e, [ew1, ew2]) in mtp_ref.moe.experts.iter().enumerate() {
                        if e % n_cards != target_card {
                            continue;
                        }
                        let m1 = mat(rm.c, &mut r_st, ew1)?;
                        let m2 = mat(rm.c, &mut r_st, ew2)?;
                        drop_mmap_pages(&mtp_ref.file, ew1);
                        drop_mmap_pages(&mtp_ref.file, ew2);
                        (pw1[e], pw2[e]) = exp_jobs(&m1, &m2, cfg_ref.exp_hidden_dim);
                        pmats.push(m1);
                        pmats.push(m2);
                    }
                    drop(r_st);
                    let kd = (one_kd(&pw1), one_kd(&pw2));
                    rm.mtp = Some(RemoteLayerTab {
                        w1_tab: buf_direct_slice(&pw1)?,
                        w2_tab: buf_direct_slice(&pw2)?,
                        kd,
                        has_exps: true,
                        slot_bases: Vec::new(),
                        _mats: pmats,
                    });
                    rm.mtp_arena = Some(arena);
                    rm.c.sync()?;
                    Ok(())
                }));
            }
            for h in handles {
                h.join().map_err(|_| "mtp peer builder panicked".to_string())??;
            }
            Ok(())
        })?;
        c.current()?;

        let kd = (one_kd(&w1_jobs), one_kd(&w2_jobs));
        let w1_tab = Buf::from_slice(&w1_jobs)?;
        let w2_tab = Buf::from_slice(&w2_jobs)?;
        let w1_tab_dev = Buf::from_slice(&w1_jobs)?;
        let w2_tab_dev = Buf::from_slice(&w2_jobs)?;
        let moe = MoeD {
            shortcut_read: zeroed(16, c.stream)?,
            shortcut_norm: zeroed(16, c.stream)?,
            gate: f32b(&mtp.moe.gate)?,
            bias: f32b(&mtp.moe.router_biases)?,
            norm: f32b(&mtp.moe.norm)?,
            down,
            up,
            shared,
            mats: [md, mu],
            w1_tab,
            w2_tab,
            w1_tab_dev,
            w2_tab_dev,
            kd,
            kd_dev: kd,
            homes,
            cache: None,
            has_host_arena: false,
            has_cpu_pool: false,
            has_cpu_big: false,
            has_cpu_dec: false,
            _exp_mats: exp_mats,
        };
        tracing::info!(
            "mistral_large5 MTP on CUDA: depth={}, {} experts resident across {n_cards} card(s) (0 CPU overflow)",
            mtp.depth,
            mtp.moe.experts.len()
        );
        Some(MtpD {
            depth: mtp.depth,
            norm_e: f32b(&mtp.norm_e)?,
            norm_h: f32b(&mtp.norm_h)?,
            linear,
            _linear_mat: lin_mat,
            norm: f32b(&mtp.norm)?,
            attn_norm: f32b(&mtp.attn_norm)?,
            dsa,
            ffn_norm: f32b(&mtp.ffn_norm)?,
            moe,
            _exp_arena: mtp_exp_arena,
            h_last,
            h_cur,
            h_batch,
            cat_p,
            fin_raw,
            emb_mtp,
            lazy_h,
            lazy_e,
            lazy: vec![(0, 0); talks::seats()],
        })
    } else {
        None
    };

    let mut dev = Dev {
        keeper: if promoter.is_some() { CacheKeeper::new() } else { None },
        promoter,
        model: g.model.clone(),
        file: std::fs::File::open(&g.model.path).ok(),
        fx,
        hfx,
        layers: layer_ds,
        mtp: mtp_d,
        remotes,
        cache_arena,
        pools: std::iter::once(own_pool).chain(more_pools).collect(),
        held: pool::Held::new(all),
        topics: None,
        places: Mutex::default(),
        cache_stage,
        ev_route,
        ev_cpu,
        ev_tp,
        head,
        norm,
        wide_readout,
        rows,
        cap,
        big,
        span: None,
        has_cpu_overflow,
        has_vram_overflow,
        cpu_scr: Mutex::default(),
        cpu_stage,
        second: None,
        host: None,
        pf_target,
        pf_lg,
        pf_host,
        emb,
        streams,
        x,
        xp,
        sc_x,
        sc_xp,
        mix_out,
        ffn_out,
        q_f,
        k_f,
        v_f,
        gate_f,
        decay_raw,
        beta_raw,
        qc_f,
        kc_f,
        vc_f,
        gdp_o,
        gdp_op,
        mq_f,
        mk_f,
        mv_f,
        q_in_f,
        q_in_p,
        iq_f,
        ik_f,
        ik_n_f,
        iw_f,
        ix_scores,
        sel_pos,
        sel_cnt,
        dsa_o,
        dsa_op,
        dh,
        dh_p,
        lat_f,
        lat_p,
        lg,
        pidx,
        pwt,
        w1_act,
        w2_act,
        y1,
        qp,
        y2,
        acc_norm,
        acc_p,
        sh_h,
        sh_p,
        sh_out,
        extra_acc,
        dec_pos,
        dec_src,
        dec_xg,
        argmax_ids,
        fin,
        fin_p,
        logits,
        logits_host: Vec::new(),
        seats: Seats::new(talks::seats(), all, cap),
        stood: vec![0; talks::seats()],
        marks: (0..talks::seats()).map(|_| None).collect(),
        spanning: false,
        mixed: false,
        read_at: None,
        all,
        cr,
        vocab,
        graphs: HashMap::new(),
        prof_step: 0,
        profile_writer: nc_profile_save_path().and_then(ProfileWriter::new),
    };
    if span::span_rows() > 0 && dev.big.is_some() {
        let mut pools = std::mem::take(&mut dev.pools);
        match span::Span::new(&dev, layers, cfg, &mut pools) {
            Ok(s) => dev.span = Some(s),
            Err(e) => tracing::warn!("mistral_large5: long prompts go in blocks of {rows} rows, not in spans: {e}"),
        }
        dev.pools = pools;
        let _ = c.current();
    }
    if placement.use_exp_cache
        && let Some(pp) = nc_profile_load_path(&g.model.path)
        && let Some(prof) = load_nc_profile(&pp, layers.len(), cfg.num_experts)
    {
        if topics::on() && cache_policy_heat() {
            let to = nc_profile_save_path().map(|p| topics::path(&p));
            dev.topics = topics::Topics::new(&prof, cfg.num_experts, Some(topics::path(&pp)), to);
        }
        let t0 = std::time::Instant::now();
        let (mut warmed, mut pinned) = (0usize, 0usize);
        // each layer's experts with their slots, those of them that stay pinned, and the tensors to read
        type Fill = (usize, Vec<(usize, usize)>, Vec<usize>);
        let (mut fills, mut reads): (Vec<Fill>, Vec<Vec<usize>>) = Default::default();
        for (li, ld) in dev.layers.iter().enumerate() {
            let (FfnD::Moe(m), FfnBlock::Moe(m_cpu)) = (&ld.ffn, &layers[li].ffn) else { continue };
            let Some(cmtx) = &m.cache else { continue };
            let mut cache = cmtx.lock().unwrap();
            let row = &prof[li];
            let mut order: Vec<usize> = (0..m_cpu.experts.len().min(row.len()))
                .filter(|&e| row[e] > 0)
                .collect();
            order.sort_unstable_by(|&a, &b| row[b].cmp(&row[a]));
            let max_c = row.iter().copied().max().unwrap_or(1).max(1);
            let total: u64 = row.iter().sum();
            for (e, &cnt) in row.iter().enumerate() {
                if e < cache.prof_counts.len() {
                    cache.prof_counts[e] = cnt;
                    if cnt > 0 {
                        // Seed TinyLFU frequency in [1, 64] so hot-core experts start protected.
                        let scaled = ((cnt as f64 / max_c as f64) * 63.0).round() as u16 + 1;
                        cache.freq[e] = scaled;
                        cache.slow[e] = cnt as f32 / total.max(1) as f32 * HEAT_OLD * HEAT_ROWS * cfg.top_k as f32;
                    }
                }
            }
            let nslots = cache.slots.len();
            let mut batch: Vec<(usize, usize)> = Vec::new();
            // the most used ones that fit, each in the smallest free slot that holds it, on the card with the least to do for
            // the layer, then read in the file's order
            let mut load = vec![0f32; 1 + dev.remotes.len()];
            let mut taken: Vec<bool> = cache.slots.iter().map(|s| s.resident.is_some()).collect();
            for &e in &order {
                let fits = |i: &usize| !taken[*i] && cache.slots[*i].bytes >= cache.need[e];
                let then = |i: usize| load[cache.slots[i].card] + row[e] as f32 * places::weight(cache.slots[i].card);
                let better = |&a: &usize, &b: &usize| cache.slots[a].bytes.cmp(&cache.slots[b].bytes).then(then(a).total_cmp(&then(b)));
                if let Some(sidx) = (0..nslots).filter(fits).min_by(better) {
                    load[cache.slots[sidx].card] = then(sidx);
                    taken[sidx] = true;
                    batch.push((sidx, e));
                }
            }
            let core: Vec<usize> = batch.iter().take(nslots * pin_percent() / 100).map(|&(_, e)| e).collect();
            let at = |e: usize| m_cpu.experts[e][0].model_idx().and_then(|i| g.model.tensors.get(i)).map_or((usize::MAX, u64::MAX), |t| (t.shard, t.off));
            batch.sort_by_key(|&(_, e)| at(e));
            reads.push(batch.iter().flat_map(|&(_, e)| m_cpu.experts[e].iter().filter_map(|w| w.model_idx())).collect());
            fills.push((li, batch, core));
        }
        // read in whole stretches: the uploads would fault the mapping in 4 KiB at a time
        stage_in_turn(&g.model, dev.file.as_ref(), &reads, |k| {
            let (li, batch, core) = &fills[k];
            let li = *li;
            let (FfnD::Moe(m), FfnBlock::Moe(m_cpu)) = (&dev.layers[li].ffn, &layers[li].ffn) else { return };
            let Some(cmtx) = &m.cache else { return };
            let mut cache = cmtx.lock().unwrap();
            let batch_sz = ((1 + dev.remotes.len()) * 4).max(1);
            for chunk in batch.chunks(batch_sz) {
                if let Err(e) = promote_batch_parallel(c, &dev, li, m, m_cpu, cfg, chunk, &mut cache) {
                    tracing::warn!("mistral_large5: pre-warming layer {li} stopped, its other experts stay with the host: {e}");
                    break;
                }
                warmed += chunk.len();
                let mut pages = Vec::new();
                for &(sidx, e) in chunk.iter().filter(|(_, e)| core.contains(e)) {
                    cache.slots[sidx].pinned = true;
                    pages.extend(m_cpu.experts[e].iter().filter_map(|t| {
                        let t = g.model.tensors.get(t.model_idx()?)?;
                        Some((g.model.entry_abs_offset(t)?, t.nbytes as usize))
                    }));
                }
                pinned += pages.len() / 2;
                g.model.evict_ranges(&pages);
            }
        });
        for rm in &dev.remotes {
            let _on = super::super::CardGuard::enter(rm.c);
            let _ = rm.c.sync();
        }
        let _ = c.current();
        let _ = c.sync();
        tracing::info!(
            "mistral_large5: pre-warmed {warmed} cache slots ({pinned} pinned) from routing profile in {:.2}s",
            t0.elapsed().as_secs_f64()
        );
        // the experts no card holds, the most used first, and those the caches will give up first: each layer's least used
        // ones, the layers in turn, for every layer has a cache of its own
        let (mut missed, mut spare) = (Vec::new(), Vec::new());
        let caches = || {
            dev.layers.iter().zip(layers).zip(&prof).filter_map(|((ld, l), prof)| match (&ld.ffn, &l.ffn) {
                (FfnD::Moe(m), FfnBlock::Moe(m_cpu)) => Some((m.cache.as_ref()?.lock().unwrap(), m_cpu, prof)),
                _ => None,
            })
        };
        for (cache, m_cpu, prof) in caches() {
            let mut on_card = Vec::new();
            for (e, w) in m_cpu.experts.iter().enumerate() {
                let idxs = [w[0].model_idx(), w[1].model_idx()];
                if cache.homes[e] == ExpHome::CpuPool {
                    missed.push((prof[e], idxs));
                } else if cache.exp_to_slot[e].is_some() {
                    on_card.push((prof[e], idxs));
                }
            }
            on_card.sort_by_key(|&(cnt, _)| cnt);
            spare.extend(on_card.into_iter().zip(0u64..).map(|((_, idxs), rank)| (rank, idxs)));
        }
        missed.sort_by_key(|&(cnt, _)| std::cmp::Reverse(cnt));
        spare.sort_by_key(|&(rank, _)| rank);
        let tensors = |v: Vec<(u64, [Option<usize>; 2])>| v.into_iter().flat_map(|(_, w)| w).flatten().collect::<Vec<_>>();
        // with a sixth of the cards' experts free to go, the others stayed there through every change of subject: 37 off the
        // cards a step, 28 with half of them
        hold_experts(&g.model, &tensors(missed), &tensors(spare), cache_policy_heat());
        if span::span_rows() > 0 {
            span::pin(&g.model);
        }
        // an expert without a copy in memory stays on its card: the cards and the memory together keep them all
        let held = ExpertBytes::of(&g.model);
        for (mut cache, m_cpu, _) in caches() {
            for e in cache.slots.iter().filter_map(|s| s.resident).collect::<Vec<_>>() {
                cache.only[e] = m_cpu.experts[e][1].model_idx().is_some_and(|i| !held.spares(i));
            }
        }
    }
    pool::settle(&mut dev);
    Ok(dev)
}

impl Dev {
    /// Scores of the index between one row and the next: a block's rows stand closer than a step's ([`pool::score_bytes`]).
    fn score_stride(&self, n: usize) -> i32 {
        (if n > NMAX { self.held.positions } else { self.cap }) as i32
    }
}

/// The kernel that turns q4tp tiles into f16 rows; the packed rung codes (`cc5`) are the shared one's to read.
fn expander(fx: &Fx, hfx: &HFuncs) -> cs::CUfunction {
    if super::cc5() { hfx.expand_pr } else { fx.expand }
}

#[allow(clippy::too_many_arguments)]
unsafe fn wmul_ldc_raw(
    c: &Ctx,
    fx: &HFuncs,
    expand: cs::CUfunction,
    wd_ptr: u64,
    wd_elems: usize,
    m: &DevMat,
    x_f16: u64,
    y_f32: u64,
    ldc: usize,
    n: usize,
) -> Res<()> {
    let (rows_i, cols_i, wd) = (m.rows as i32, m.cols as i32, wd_ptr);
    let ntile = m.rows.div_ceil(16);
    let band = (wd_elems / m.cols / 16).max(1);
    let mut t0 = 0usize;
    unsafe {
        while t0 < ntile {
            let nt = band.min(ntile - t0);
            let (r0, nr) = (t0 * 16, (nt * 16).min(m.rows - t0 * 16));
            let threads = (nt * (m.cols / 32) * 32) as u64;
            let (t0_i, nt_i) = (t0 as i32, nt as i32);
            if m.kind == 5 || m.kind == 15 {
                let dual_i = (m.kind == 15) as i32;
                c.launch(
                    fx.expand_i8,
                    (threads.div_ceil(256) as u32, 1),
                    256,
                    0,
                    kargs!(m.w.ptr, m.aux1(), m.aux0(), wd, rows_i, cols_i, t0_i, nt_i, dual_i),
                )?;
            } else if m.kind == 1 || m.kind == 9 {
                let aff_i = (m.kind == 9) as i32;
                c.launch(
                    fx.expand_q2,
                    (threads.div_ceil(256) as u32, 1),
                    256,
                    0,
                    kargs!(m.w.ptr, m.aux0(), m.aux1(), wd, rows_i, cols_i, t0_i, nt_i, aff_i),
                )?;
            } else {
                c.launch(
                    expand,
                    (threads.div_ceil(256) as u32, 1),
                    256,
                    0,
                    kargs!(m.w.ptr, m.aux0(), m.aux1(), wd, rows_i, cols_i, t0_i, nt_i),
                )?;
            }
            c.gemm(
                true,
                false,
                nr,
                n,
                m.cols,
                1.0,
                wd,
                m.cols,
                x_f16,
                m.cols,
                0.0,
                y_f32 + (r0 * 4) as u64,
                ldc,
                Gemm::Half,
            )?;
            t0 += nt;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn wmul(
    c: &Ctx,
    fx: &HFuncs,
    b: &Big,
    m: &DevMat,
    x_f16: u64,
    y_f32: u64,
    n: usize,
) -> Res<()> {
    unsafe { wmul_ldc_raw(c, fx, b.expand, b.wd.ptr, b.wd_elems, m, x_f16, y_f32, m.rows, n) }
}

/// Upload and repack row slice `[r0..r0+nr]` of a `Q4TiledP` / `Q8_2f` / `Q8Row` matrix onto the current card.
fn one_dev_rows(
    c: &Ctx,
    fx: &HFuncs,
    model: &CmfModel,
    gw: &GraphW,
    total_rows: usize,
    r0: usize,
    nr: usize,
    cols: usize,
) -> Res<DevMat> {
    use cortiq_core::TensorDtype;
    use cortiq_core::quant::q4tp_sections;
    if r0 % 16 != 0 || nr == 0 || r0 + nr > total_rows || (nr % 16 != 0 && r0 + nr != total_rows) {
        return Err(format!("one_dev_rows invalid slice [{r0}..+{nr}] of {total_rows}"));
    }
    let entry = model.tensors.get(gw.idx).ok_or("tensor index out of range")?;
    let bytes = model.entry_bytes(entry);
    let _arena_guard = CacheArenaGuard::enter();
    ARENA.with(|x| x.set((0, 0, 0)));
    ARENA_HOST.with(|x| x.set((0, 0, 0)));
    ARENA_EXP_DEV.with(|x| x.set(usize::MAX));
    EXPERT_MAT.with(|x| x.set(false));

    match entry.dtype {
        TensorDtype::Q4TiledP => {
            let gpr = cols / 32;
            let (params_off, codes_off, stride) = q4tp_sections(total_rows, cols);
            let nib = &bytes[r0 * gpr * 16..(r0 + nr) * gpr * 16];
            let params = &bytes[params_off + r0 * 4..params_off + (r0 + nr) * 4];
            let codes = &bytes[codes_off + r0 * stride..codes_off + (r0 + nr) * stride];
            let (t, cc, ld) = repack_rows_on_card(c, fx, nib, params, codes, stride, nr, cols)?;
            Ok(DevMat {
                kind: 6,
                rows: nr,
                cols,
                w: Arc::new(t),
                aux0: Some(cc),
                aux1: Some(ld),
                held: (nr * gpr * 16 + nr * 4 + nr * stride) as u64,
            })
        }
        TensorDtype::Q8_2f | TensorDtype::Q8Row => {
            let (body, rs, cf) = q8_parts(entry.dtype, bytes, total_rows, cols)?;
            let body_s = &body[r0 * cols..(r0 + nr) * cols];
            let rs_s = &rs[r0 * 2..(r0 + nr) * 2];
            let (w, rs_b, cf_b) = repack8_on_card(c, fx, &[(body_s, rs_s, cf)], nr, cols)?;
            Ok(DevMat {
                kind: 5,
                rows: nr,
                cols,
                held: w.bytes as u64,
                w: Arc::new(w),
                aux0: cf_b,
                aux1: Some(rs_b),
            })
        }
        other => Err(format!("one_dev_rows unsupported dtype {other:?}")),
    }
}

/// The most rows `nc_i8_wmma_*` takes: a row is two of the tensor cores' eight columns. Up to twice as many rows go in
/// two launches (`CMF_NC_I8_ROWS=4`: only the four, the FP32 sums past them).
const I8_WMMA_ROWS: usize = 4;

fn i8_wmma_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| if std::env::var("CMF_NC_I8_ROWS").as_deref() == Ok("4") { I8_WMMA_ROWS } else { 2 * I8_WMMA_ROWS })
}

unsafe fn run_mmaset_nc(
    c: &Ctx,
    hfx: &HFuncs,
    fx: &Fx,
    set: &MmaSet,
    planes: &Planes,
    cols: usize,
    n: usize,
) -> Res<()> {
    if wmma_on()
        && c.is_volta()
        && (2..=8).contains(&n)
        && set.kd == Some(0)
        && set.pre.is_none()
        && set.blr.is_none()
        && set.blocks[0] > 0
    {
        return unsafe {
            c.launch(
                fx.q4tp_wmma,
                (set.blocks[0], 1),
                256,
                0,
                kargs!(
                    set.bufs[0].ptr,
                    set.n,
                    planes.p0,
                    planes.p1,
                    planes.p2,
                    planes.stride as i32,
                    n as i32,
                    cols as i32
                ),
            )
        };
    }
    if let Some(pre) = set.pre.as_ref().filter(|p| {
        wmma_on()
            && c.is_volta()
            && n <= i8_wmma_rows()
            && set.kd == Some(1)
            && set.blr.is_none()
            && p.ents.iter().all(|e| e.1 <= 1)
    }) {
        // The rows under their fields as two FP16 planes each, the scales of their groups behind
        // the rows in use of the second plane (a plane has room for `NMAX` rows).
        const { assert!(NMAX * 2 >= I8_WMMA_ROWS * 4 + 1) };
        let sc = pre.p1.ptr + (I8_WMMA_ROWS * 2 * pre.width * 2) as u64;
        let (n_i, ps_i, os_i) = (n as i32, planes.stride as i32, pre.width as i32);
        for &(cf, fields, cols_j, at) in &pre.ents {
            let cf = if fields == 0 { 0u64 } else { cf };
            let groups = n * cols_j / 32;
            unsafe {
                c.launch(
                    fx.field_h2,
                    (groups.div_ceil(8) as u32, 1),
                    256,
                    0,
                    kargs!(planes.p0, planes.p1, ps_i, cf, cols_j as i32, n_i, pre.p0.ptr, pre.p1.ptr, os_i, at as i32, sc),
                )?;
            }
        }
        // V100, two rows, us a launch (this / the FP32 sums): 7168 x 5632 62 / 116 with one tile a
        // block, 5632 x 7168 64 / 126 with two over 16 warps
        let wide = (cols >= 7168) as usize;
        for at in (0..n).step_by(I8_WMMA_ROWS) {
            let rows_at = ((n - at).min(I8_WMMA_ROWS) | at << 16) as i32;
            let (x, s) = ((at * pre.width * 2) as u64, (at * (pre.width >> 5) * 4) as u64);
            unsafe {
                c.launch(
                    fx.i8_wmma[wide],
                    (set.blocks[wide], 1),
                    [256, 512][wide],
                    0,
                    kargs!(set.bufs[wide].ptr, set.n, pre.p0.ptr + x, pre.p1.ptr + x, sc + s, os_i, rows_at, cols as i32),
                )?;
            }
        }
        return Ok(());
    }
    // past those rows as before: the general Volta kernels take 5 to 16 rows as one FP16 plane and change the answers
    unsafe { set.run_at(c, hfx, planes, cols, n, 0) }
}

impl Tp4Set {
    #[allow(clippy::too_many_arguments)]
    fn build(
        c: &Ctx,
        st: &mut State,
        hfx: &Arc<HFuncs>,
        remotes: &[RemoteNc],
        model: &Arc<CmfModel>,
        specs: &[(&QTensor, u64, usize)],
        _need_big: bool,
        use_tp: bool,
        relu2: Option<(u64, u64, f32)>,
    ) -> Res<Self> {
        Self::build_from(0, c, st, hfx, remotes, model, specs, use_tp, relu2)
    }

    /// [`Self::build`] over the cards from `first` on: 1 leaves the first card out.
    #[allow(clippy::too_many_arguments)]
    fn build_from(
        first: usize,
        c: &Ctx,
        st: &mut State,
        hfx: &Arc<HFuncs>,
        remotes: &[RemoteNc],
        model: &Arc<CmfModel>,
        specs: &[(&QTensor, u64, usize)],
        use_tp: bool,
        relu2: Option<(u64, u64, f32)>,
    ) -> Res<Self> {
        let total_rows: usize = specs.iter().map(|&(t, _, _)| t.rows()).sum();
        let all_sliceable = specs.iter().all(|&(t, _, _)| {
            t.rows() >= 16
                && gw_of(t).is_some()
                && t.model_dtype().is_some_and(|dt| {
                    matches!(
                        dt,
                        cortiq_core::TensorDtype::Q4TiledP
                            | cortiq_core::TensorDtype::Q8_2f
                            | cortiq_core::TensorDtype::Q8Row
                    )
                })
        });
        if !use_tp || remotes.is_empty() || total_rows < 256 || !all_sliceable {
            if first > 0 {
                return Err("a matrix meant for the other cards cannot be cut in rows".into());
            }
            let mut slices = Vec::with_capacity(specs.len());
            let mut mats_keep = Vec::with_capacity(specs.len());
            for &(t, y_base, tot_rows) in specs {
                let dm = mat(c, st, t)?;
                drop_mmap_pages(model, t);
                slices.push((dm.clone(), y_base, 0usize, tot_rows));
                mats_keep.push(dm);
            }
            let set = if let Some((p0_base, p1_base, clamp_scale)) = relu2 {
                let job_specs: Vec<JobSpec> = slices
                    .iter()
                    .map(|(dm, _, r0, tot_rows)| {
                        (&**dm, p0_base + (*r0 * 2) as u64, p1_base + (*r0 * 2) as u64, *tot_rows, dm.rows)
                    })
                    .collect();
                mmaset_kind_lim(&job_specs, 6 | 0x8000, clamp_scale)?
            } else {
                let job_specs: Vec<JobSpec> = slices
                    .iter()
                    .map(|(dm, y_base, r0, tot_rows)| (&**dm, *y_base + (*r0 * 4) as u64, 0u64, *tot_rows, dm.rows))
                    .collect();
                mmaset(&job_specs)?
            };
            return Ok(Self {
                shards: vec![TpShard {
                    card: 0,
                    rc: None,
                    set: std::mem::ManuallyDrop::new(set),
                    slices: std::mem::ManuallyDrop::new(slices),
                }],
            });
        }

        let n_cards = 1 + remotes.len();
        let target = total_rows.div_ceil(n_cards - first).div_ceil(16) * 16;
        let mut cur_spec = 0usize;
        let mut cur_row = 0usize;
        let mut card_ranges: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); n_cards];
        for (card, ranges) in card_ranges.iter_mut().enumerate().skip(first) {
            let mut need = if card + 1 == n_cards { usize::MAX } else { target };
            while need > 0 && cur_spec < specs.len() {
                let mat_rows = specs[cur_spec].0.rows();
                let rem = mat_rows - cur_row;
                if rem == 0 {
                    cur_spec += 1;
                    cur_row = 0;
                    continue;
                }
                let take = if rem <= need {
                    rem
                } else {
                    let aligned = (need / 16) * 16;
                    if aligned > 0 { aligned } else { rem.min(16) }
                };
                ranges.push((cur_spec, cur_row, take));
                cur_row += take;
                need = need.saturating_sub(take);
                if cur_row == mat_rows {
                    cur_spec += 1;
                    cur_row = 0;
                }
            }
        }

        struct SpecMeta {
            model: Arc<CmfModel>,
            gw: GraphW<'static>,
            mat_rows: usize,
            cols: usize,
            y_base: u64,
            tot_rows: usize,
        }
        let mut metas = Vec::with_capacity(specs.len());
        for &(t, y_base, tot_rows) in specs {
            let (m_ref, gw) = gw_of(t).ok_or("tp shard matrix unsupported")?;
            metas.push(SpecMeta {
                model: m_ref,
                gw,
                mat_rows: t.rows(),
                cols: t.cols(),
                y_base,
                tot_rows,
            });
        }
        let peer_infos: Vec<(&'static Ctx, Arc<HFuncs>)> =
            remotes.iter().map(|rm| (rm.c, rm.hfx.clone())).collect();
        let build_card_shard = |card: usize,
                                card_ctx: &Ctx,
                                card_hfx: &HFuncs,
                                rc_opt: Option<&'static Ctx>,
                                ranges: Vec<(usize, usize, usize)>|
         -> Res<TpShard> {
            let _on = rc_opt.map(super::super::CardGuard::enter);
            let mut slices = Vec::with_capacity(ranges.len());
            for (sidx, r0, nr) in ranges {
                let sm = &metas[sidx];
                let dm = Arc::new(one_dev_rows(
                    card_ctx,
                    card_hfx,
                    &sm.model,
                    &sm.gw,
                    sm.mat_rows,
                    r0,
                    nr,
                    sm.cols,
                )?);
                slices.push((dm, sm.y_base, r0, sm.tot_rows));
            }
            let set = if let Some((p0_base, p1_base, clamp_scale)) = relu2 {
                let job_specs: Vec<JobSpec> = slices
                    .iter()
                    .map(|(dm, _, r0, tot_rows)| {
                        (&**dm, p0_base + (*r0 * 2) as u64, p1_base + (*r0 * 2) as u64, *tot_rows, dm.rows)
                    })
                    .collect();
                mmaset_kind_lim(&job_specs, 6 | 0x8000, clamp_scale)?
            } else {
                let job_specs: Vec<JobSpec> = slices
                    .iter()
                    .map(|(dm, y_base, r0, tot_rows)| {
                        (&**dm, *y_base + (*r0 * 4) as u64, 0u64, *tot_rows, dm.rows)
                    })
                    .collect();
                mmaset(&job_specs)?
            };
            Ok(TpShard {
                card,
                rc: rc_opt,
                set: std::mem::ManuallyDrop::new(set),
                slices: std::mem::ManuallyDrop::new(slices),
            })
        };

        let mut iter = card_ranges.into_iter().enumerate();
        let card0_ranges = iter.next().map(|(_, r)| r).unwrap_or_default();
        let peer_ranges: Vec<(usize, Vec<(usize, usize, usize)>)> =
            iter.filter(|(_, r)| !r.is_empty()).collect();

        let mut shards = std::thread::scope(|sc| -> Res<Vec<TpShard>> {
            let mut handles = Vec::with_capacity(peer_ranges.len());
            let work = &build_card_shard;
            for (card, ranges) in peer_ranges {
                let (rc, rhfx) = &peer_infos[card - 1];
                let rc = *rc;
                let rhfx = rhfx.clone();
                handles.push(sc.spawn(move || work(card, rc, &rhfx, Some(rc), ranges)));
            }
            let mut out = Vec::with_capacity(1 + handles.len());
            if !card0_ranges.is_empty() {
                out.push(build_card_shard(0, c, hfx, None, card0_ranges)?);
            }
            for h in handles {
                out.push(h.join().map_err(|_| "tp shard builder panicked".to_string())??);
            }
            Ok(out)
        })?;
        shards.sort_unstable_by_key(|s| s.card);
        c.current()?;
        for &(t, _, _) in specs {
            drop_mmap_pages(model, t);
        }
        Ok(Self { shards })
    }

    /// The same rows of the same matrices, written elsewhere: to `y`, or to the planes of `relu2`.
    fn beside(&self, y: u64, relu2: Option<(u64, u64, f32)>) -> Res<Self> {
        let one = |s: &TpShard| {
            let _on = s.rc.map(super::super::CardGuard::enter);
            let set = match relu2 {
                Some((p0, p1, lim)) => {
                    let at = |p: u64, r0: usize| p + (r0 * 2) as u64;
                    let specs: Vec<JobSpec> = s.slices.iter().map(|(dm, _, r0, rows)| (&**dm, at(p0, *r0), at(p1, *r0), *rows, dm.rows)).collect();
                    mmaset_kind_lim(&specs, 6 | 0x8000, lim)?
                }
                None => {
                    let specs: Vec<JobSpec> = s.slices.iter().map(|(dm, _, r0, rows)| (&**dm, y + (*r0 * 4) as u64, 0u64, *rows, dm.rows)).collect();
                    mmaset(&specs)?
                }
            };
            let slices = s.slices.iter().map(|(dm, _, r0, rows)| (dm.clone(), y, *r0, *rows)).collect();
            Ok(TpShard { card: s.card, rc: s.rc, set: std::mem::ManuallyDrop::new(set), slices: std::mem::ManuallyDrop::new(slices) })
        };
        Ok(Self { shards: self.shards.iter().map(one).collect::<Res<_>>()? })
    }

    /// All of it on the first card.
    fn on_first(&self) -> bool {
        self.shards.len() == 1 && self.shards[0].card == 0
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_with_local_tail<F>(
        &self,
        c: &Ctx,
        hfx: &HFuncs,
        fx: &Fx,
        remotes: &[RemoteNc],
        ev_tp: cs::CUevent,
        planes: &Planes,
        cols: usize,
        n: usize,
        local_tail: F,
    ) -> Res<()>
    where
        F: FnOnce() -> Res<()>,
    {
        self.mark(c, ev_tp)?;
        unsafe {
            self.send(c, remotes, ev_tp, planes, cols, n)?;
            self.take(c, hfx, fx, remotes, planes, cols, n, local_tail)
        }
    }

    /// What the other cards read is complete at this point of the first card's stream.
    fn mark(&self, c: &Ctx, ev_tp: cs::CUevent) -> Res<()> {
        if self.on_first() { Ok(()) } else { c.record_event(ev_tp) }
    }

    /// The other cards' part of [`Self::run_with_local_tail`], begun once the first card has come to [`Self::mark`].
    unsafe fn send(
        &self,
        c: &Ctx,
        remotes: &[RemoteNc],
        ev_tp: cs::CUevent,
        planes: &Planes,
        cols: usize,
        n: usize,
    ) -> Res<()> {
        if !self.on_first() {
            let _restore = RestorePrimary(c);
            for sh in &self.shards {
                if sh.card == 0 {
                    continue;
                }
                let rm = &remotes[sh.card - 1];
                rm.c.current()?;
                rm.c.wait_event(ev_tp)?;
                unsafe { run_mmaset_nc(rm.c, &rm.hfx, &rm.fx, &sh.set, planes, cols, n)? };
                rm.c.record_event(rm.ev)?;
            }
        }
        Ok(())
    }

    /// The first card's part, `local_tail`, and the wait for what [`Self::send`] began.
    #[allow(clippy::too_many_arguments)]
    unsafe fn take<F>(
        &self,
        c: &Ctx,
        hfx: &HFuncs,
        fx: &Fx,
        remotes: &[RemoteNc],
        planes: &Planes,
        cols: usize,
        n: usize,
        local_tail: F,
    ) -> Res<()>
    where
        F: FnOnce() -> Res<()>,
    {
        for sh in &self.shards {
            if sh.card == 0 {
                unsafe { run_mmaset_nc(c, hfx, fx, &sh.set, planes, cols, n)? };
            }
        }
        local_tail()?;
        for sh in &self.shards {
            if sh.card > 0 {
                c.wait_event(remotes[sh.card - 1].ev)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run(
        &self,
        c: &Ctx,
        hfx: &HFuncs,
        fx: &Fx,
        remotes: &[RemoteNc],
        ev_tp: cs::CUevent,
        planes: &Planes,
        cols: usize,
        n: usize,
    ) -> Res<()> {
        unsafe { self.run_with_local_tail(c, hfx, fx, remotes, ev_tp, planes, cols, n, || Ok(())) }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_big(
        &self,
        c: &Ctx,
        hfx: &HFuncs,
        b: &Big,
        remotes: &[RemoteNc],
        ev_tp: cs::CUevent,
        x_f16: u64,
        cols: usize,
        n: usize,
    ) -> Res<()> {
        let (evs, same) = (|card: usize| remotes[card - 1].ev, |y: u64| y);
        unsafe {
            if !self.on_first() {
                c.record_event(ev_tp)?;
                self.send_big(c, remotes, ev_tp, &evs, &same, x_f16, cols, n)?;
            }
            self.take_big(c, hfx, b, &evs, &same, x_f16, n)
        }
    }

    /// The other cards' part of [`Self::run_big`], begun once `from` has passed: `n` rows at `x_f16` of the first card, the
    /// results where `to` puts what the matrices write; `done(card)` passes when they are there.
    #[allow(clippy::too_many_arguments)]
    unsafe fn send_big(
        &self,
        c: &Ctx,
        remotes: &[RemoteNc],
        from: cs::CUevent,
        done: &dyn Fn(usize) -> cs::CUevent,
        to: &dyn Fn(u64) -> u64,
        x_f16: u64,
        cols: usize,
        n: usize,
    ) -> Res<()> {
        {
            let _restore = RestorePrimary(c);
            for sh in &self.shards {
                if sh.card == 0 {
                    continue;
                }
                let rm = &remotes[sh.card - 1];
                rm.c.current()?;
                rm.c.wait_event(from)?;
                let tp_wd = rm.tp_wd.as_ref().ok_or("peer tp_wd missing")?;
                let tp_x16 = rm.tp_x16.as_ref().ok_or("peer tp_x16 missing")?;
                let tp_y = rm.tp_y.as_ref().ok_or("peer tp_y missing")?;
                rm.c.copy_from(tp_x16.ptr, c, x_f16, n * cols * 2)?;
                for (mat, y_base, r0, tot_rows) in &*sh.slices {
                    if n * mat.rows * 4 > tp_y.bytes {
                        return Err(format!("peer tp_y overflow: {} rows * {n}", mat.rows));
                    }
                    unsafe {
                        wmul_ldc_raw(
                            rm.c,
                            &rm.hfx,
                            expander(&rm.fx, &rm.hfx),
                            tp_wd.ptr,
                            rm.tp_wd_elems,
                            mat,
                            tp_x16.ptr,
                            tp_y.ptr,
                            mat.rows,
                            n,
                        )?;
                        let tot = (n * mat.rows) as u64;
                        rm.c.launch(
                            rm.fx.copy_rows_2d,
                            (tot.div_ceil(256) as u32, 1),
                            256,
                            0,
                            kargs!(
                                tp_y.ptr,
                                to(*y_base) + (*r0 * 4) as u64,
                                mat.rows as i32,
                                *tot_rows as i32,
                                n as i32
                            ),
                        )?;
                    }
                }
                rm.c.record_event(done(sh.card))?;
            }
        }
        Ok(())
    }

    /// The first card's part of [`Self::run_big`], and its wait for the others'.
    #[allow(clippy::too_many_arguments)]
    unsafe fn take_big(
        &self,
        c: &Ctx,
        hfx: &HFuncs,
        b: &Big,
        done: &dyn Fn(usize) -> cs::CUevent,
        to: &dyn Fn(u64) -> u64,
        x_f16: u64,
        n: usize,
    ) -> Res<()> {
        for sh in &self.shards {
            if sh.card == 0 {
                for (mat, y_base, r0, tot_rows) in &*sh.slices {
                    unsafe {
                        wmul_ldc_raw(
                            c,
                            hfx,
                            b.expand,
                            b.wd.ptr,
                            b.wd_elems,
                            mat,
                            x_f16,
                            to(*y_base) + (*r0 * 4) as u64,
                            *tot_rows,
                            n,
                        )?;
                    }
                }
            }
        }
        for sh in &self.shards {
            if sh.card > 0 {
                c.wait_event(done(sh.card))?;
            }
        }
        Ok(())
    }
}

/// Where the picks, weights, latent rows and host's sums start, and where the stage ends.
fn cpu_stage_offsets(rows: usize, cfg: &Cfg) -> (usize, usize, usize, usize, usize) {
    let nk_bytes = (rows * cfg.top_k * 4).next_multiple_of(256);
    let lat_bytes = (rows * cfg.latent_dim * 4).next_multiple_of(256);
    let pidx_off = 0usize;
    let pwt_off = pidx_off + nk_bytes;
    let lat_off = pwt_off + nk_bytes;
    let extra_off = lat_off + lat_bytes;
    (pidx_off, pwt_off, lat_off, extra_off, extra_off + lat_bytes)
}

/// Bytes of a stage for `rows` rows.
fn cpu_stage_bytes(rows: usize, cfg: &Cfg) -> usize {
    cpu_stage_offsets(rows, cfg).4
}

/// One allocation in the host stage's order. The picks own the allocation;
/// weights and latent rows are views with the same lifetime on each lane.
fn route_buffers(rows: usize, cfg: &Cfg) -> Res<(Buf, Buf, Buf)> {
    let (_, weights, lat, end, _) = cpu_stage_offsets(rows, cfg);
    let pidx = Buf::new(end)?;
    let pwt = pidx.view(weights, lat - weights);
    let lat_f = pidx.view(lat, end - lat);
    Ok((pidx, pwt, lat_f))
}

/// Use the last word of the payload as a polling hint instead of scheduling
/// a second DtoH for four bytes. Only the event proves the copy is finished.
fn enqueue_cpu_overflow_inputs(c: &Ctx, ln: &Lane, cfg: &Cfg, n: usize) -> Res<bool> {
    if n <= ln.stage_rows
        && let Some(st) = ln.stage
    {
        let (_, w, lat, ..) = cpu_stage_offsets(ln.stage_rows, cfg);
        debug_assert_eq!(ln.pidx + w as u64, ln.pwt);
        debug_assert_eq!(ln.pidx + lat as u64, ln.lat_f);
        let bytes = lat + n * cfg.latent_dim * 4;
        let payload = st.host_mut(0, bytes).ok_or("cpu_stage payload")?;
        let at = bytes.checked_sub(4).ok_or("empty cpu_stage payload")?;
        payload[at..].fill(0xff);
        // SAFETY: the lane owns both allocations through the event below.
        unsafe { get_async(payload, ln.pidx, c.stream)? };
        c.record_event(ln.ev_cpu)?;
        return Ok(true);
    }
    Ok(false)
}

/// Wait for the stage's last word (when staged async) or fall back to stream sync, then copy into `scr`.
fn finish_cpu_overflow_inputs(
    c: &Ctx,
    ln: &Lane,
    cfg: &Cfg,
    n: usize,
    staged: bool,
    scr: &mut CpuOverflowScratch,
) -> Res<()> {
    let nk = n * cfg.top_k;
    let lat_dim = cfg.latent_dim;
    scr.pidx.resize(nk, 0);
    scr.pwt.resize(nk, 0.0);
    scr.lat.resize(n * lat_dim, 0.0);
    if staged
        && n <= ln.stage_rows
        && let Some(st) = ln.stage
    {
        let (pidx_off, pwt_off, lat_off, ..) = cpu_stage_offsets(ln.stage_rows, cfg);
        ln.arrived(lat_off + n * lat_dim * 4)?;
        let p_buf = st.host_read(pidx_off, nk * 4).ok_or("cpu_stage pidx read")?;
        let w_buf = st.host_read(pwt_off, nk * 4).ok_or("cpu_stage pwt read")?;
        let l_buf = st.host_read(lat_off, n * lat_dim * 4).ok_or("cpu_stage lat read")?;
        unsafe {
            let p_src = std::slice::from_raw_parts(p_buf.as_ptr().cast::<i32>(), nk);
            let w_src = std::slice::from_raw_parts(w_buf.as_ptr().cast::<f32>(), nk);
            let l_src = std::slice::from_raw_parts(l_buf.as_ptr().cast::<f32>(), n * lat_dim);
            scr.pidx.copy_from_slice(p_src);
            scr.pwt.copy_from_slice(w_src);
            scr.lat.copy_from_slice(l_src);
        }
        return Ok(());
    }
    unsafe {
        cu::memcpy_dtoh_async(&mut scr.pidx, ln.pidx, c.stream).map_err(derr)?;
        cu::memcpy_dtoh_async(&mut scr.pwt, ln.pwt, c.stream).map_err(derr)?;
        cu::memcpy_dtoh_async(&mut scr.lat, ln.lat_f, c.stream).map_err(derr)?;
    }
    c.sync()?;
    Ok(())
}

/// Fast decode (`n == 1`) staged DtoH check: copies `pidx` first and skips `pwt`/`lat` when all hits are in VRAM.
#[allow(clippy::too_many_arguments)]
fn finish_cpu_overflow_decode(
    c: &Ctx,
    ln: &Lane,
    cfg: &Cfg,
    staged: bool,
    homes: &[ExpHome],
    gpu_runs_host: bool,
    scr: &mut CpuOverflowScratch,
    dec_picks_out: &mut [i32; 32],
    want_picks: bool,
) -> Res<(bool, usize)> {
    let nk = cfg.top_k;
    let lat_dim = cfg.latent_dim;
    let is_cpu = |h: ExpHome| -> bool {
        if gpu_runs_host {
            h == ExpHome::CpuPool
        } else {
            matches!(h, ExpHome::HostArena | ExpHome::CpuPool)
        }
    };
    scr.pidx.resize(nk, 0);
    if staged
        && 1 <= ln.stage_rows
        && let Some(st) = ln.stage
    {
        let (pidx_off, pwt_off, lat_off, ..) = cpu_stage_offsets(ln.stage_rows, cfg);
        ln.arrived(lat_off + lat_dim * 4)?;
        let p_buf = st.host_read(pidx_off, nk * 4).ok_or("cpu_stage pidx read")?;
        unsafe {
            let p_src = std::slice::from_raw_parts(p_buf.as_ptr().cast::<i32>(), nk);
            scr.pidx.copy_from_slice(p_src);
        }
        let picks_len = if want_picks {
            let k = nk.min(dec_picks_out.len());
            dec_picks_out[..k].copy_from_slice(&scr.pidx[..k]);
            k
        } else {
            0
        };
        let has_cpu = scr.pidx[..nk]
            .iter()
            .any(|&p| (p as usize) < homes.len() && is_cpu(homes[p as usize]));
        if !has_cpu {
            return Ok((false, picks_len));
        }
        scr.pwt.resize(nk, 0.0);
        scr.lat.resize(lat_dim, 0.0);
        let w_buf = st.host_read(pwt_off, nk * 4).ok_or("cpu_stage pwt read")?;
        let l_buf = st.host_read(lat_off, lat_dim * 4).ok_or("cpu_stage lat read")?;
        unsafe {
            let w_src = std::slice::from_raw_parts(w_buf.as_ptr().cast::<f32>(), nk);
            let l_src = std::slice::from_raw_parts(l_buf.as_ptr().cast::<f32>(), lat_dim);
            scr.pwt.copy_from_slice(w_src);
            scr.lat.copy_from_slice(l_src);
        }
        return Ok((true, picks_len));
    }
    finish_cpu_overflow_inputs(c, ln, cfg, 1, staged, scr)?;
    let picks_len = if want_picks {
        let k = nk.min(dec_picks_out.len());
        dec_picks_out[..k].copy_from_slice(&scr.pidx[..k]);
        k
    } else {
        0
    };
    let has_cpu = scr.pidx[..nk]
        .iter()
        .any(|&p| (p as usize) < homes.len() && is_cpu(homes[p as usize]));
    Ok((has_cpu, picks_len))
}

/// Pure-CPU batched matmul helper for overflow experts (avoids `QTensor::matmat` CUDA re-entry).
fn eval_host_matmat(
    model: &CmfModel,
    w: &QTensor,
    x: &[f32],
    b: usize,
    out: &mut [f32],
    pool: Option<&Pool>,
) {
    if let (
        Some(idx),
        Some(dt @ (cortiq_core::TensorDtype::Q4TiledP | cortiq_core::TensorDtype::Q2TiledP)),
    ) = (w.model_idx(), w.model_dtype())
        && crate::qtensor::tiledp_matmat_host_panels(
            dt,
            &ExpertBytes::of(model).get(idx),
            x,
            b,
            w.rows(),
            w.cols(),
            out,
            pool,
            b > 1 && cpu_short_panels(),
        )
    {
        return;
    }
    crate::gpu::cpu_scope(|| w.matmat(x, b, out, pool));
}

/// Expert `pair` on the calling thread, for the latent rows `x`; `h`: room for what is between its matrices.
#[allow(clippy::too_many_arguments)]
fn host_expert(
    model: &CmfModel,
    held: &ExpertBytes<'_>,
    pair: &[QTensor; 2],
    cfg: &Cfg,
    exact: bool,
    x: &[f32],
    h: &mut Vec<f32>,
    out: &mut [f32],
) {
    use cortiq_core::TensorDtype::{Q2TiledP, Q4TiledP};
    let [w1, w2] = pair;
    let (lat_dim, inter) = (cfg.latent_dim, w1.rows());
    let b = x.len() / lat_dim;
    if h.len() < b * inter {
        h.resize(b * inter, 0.0);
    }
    let h = &mut h[..b * inter];
    let act = |h: &mut [f32]| h.iter_mut().for_each(|v| *v = clamped_relu2(*v, cfg.clamp_scale));
    if b == 1
        && let (Some(i1), Some(d1 @ (Q4TiledP | Q2TiledP)), Some(i2), Some(d2 @ (Q4TiledP | Q2TiledP))) =
            (w1.model_idx(), w1.model_dtype(), w2.model_idx(), w2.model_dtype())
        && (!exact || (d1 == Q4TiledP && d2 == Q4TiledP))
        && crate::qtensor::tiledp_rows_host(d1, held.get(i1), x, inter, lat_dim, h, None, exact)
    {
        act(h);
        if crate::qtensor::tiledp_rows_host(d2, held.get(i2), h, lat_dim, inter, out, None, exact) {
            return;
        }
    }
    eval_host_matmat(model, w1, x, b, h, None);
    act(h);
    eval_host_matmat(model, w2, h, b, out, None);
}

/// Reads the experts of a layer that are not in the page cache ([`read_cold`]).
fn prefault_cold_experts(
    model: &CmfModel,
    file: Option<&std::fs::File>,
    m_cpu: &crate::nemochonk::MoeLayer,
    experts: &[usize],
) {
    let Some(file) = file else { return };
    let idxs: Vec<usize> =
        experts.iter().filter_map(|&e| m_cpu.experts.get(e)).flatten().filter_map(|w| w.model_idx()).collect();
    read_cold(model, file, &idxs);
}

/// Evaluate CPU overflow experts (`cpu_pred(home[e]) == true`) using reusable scratch.
/// Returns `true` if any expert ran on CPU and `scr.extra` holds nonzero contributions.
#[allow(clippy::too_many_arguments)]
fn eval_cpu_overflow_moe(
    model: &CmfModel,
    file: Option<&std::fs::File>,
    m_cpu: &crate::nemochonk::MoeLayer,
    homes: &[ExpHome],
    for_big: bool,
    cfg: &Cfg,
    n: usize,
    scr: &mut CpuOverflowScratch,
) -> bool {
    let is_cpu = |h: ExpHome| -> bool {
        if for_big {
            h == ExpHome::CpuPool
        } else {
            matches!(h, ExpHome::HostArena | ExpHome::CpuPool)
        }
    };
    let lat_dim = cfg.latent_dim;
    let held = ExpertBytes::of(model);

    if n == 1 {
        scr.picks_cpu.clear();
        for p in 0..cfg.top_k {
            let e = scr.pidx[p] as usize;
            if e < homes.len() && is_cpu(homes[e]) {
                scr.picks_cpu.push((e, scr.pwt[p]));
            }
        }
        if scr.picks_cpu.is_empty() {
            return false;
        }
        if file.is_some() && prefault_on(true) {
            let mut exps = [0usize; 32];
            let k = scr.picks_cpu.len().min(exps.len());
            for (dst, &(e, _)) in exps[..k].iter_mut().zip(&scr.picks_cpu[..k]) {
                *dst = e;
            }
            let t_page = std::time::Instant::now();
            prefault_cold_experts(model, file, m_cpu, &exps[..k]);
            stat_ns(1, t_page);
        }
        scr.extra.resize(lat_dim, 0.0);
        scr.extra[..lat_dim].fill(0.0);
        let pool = host_pool();
        let m = scr.picks_cpu.len();
        let width = |e: usize| m_cpu.experts[e][0].rows();
        let all_q4_or_q2 = scr.picks_cpu.iter().all(|&(e, _)| {
            let [w1, w2] = &m_cpu.experts[e];
            w1.model_idx().is_some()
                && w2.model_idx().is_some()
                && matches!(
                    w1.model_dtype(),
                    Some(cortiq_core::TensorDtype::Q4TiledP | cortiq_core::TensorDtype::Q2TiledP)
                )
                && matches!(
                    w2.model_dtype(),
                    Some(cortiq_core::TensorDtype::Q4TiledP | cortiq_core::TensorDtype::Q2TiledP)
                )
        });
        let all_q4 = all_q4_or_q2
            && scr.picks_cpu.iter().all(|&(e, _)| {
                let [w1, w2] = &m_cpu.experts[e];
                w1.model_dtype() == Some(cortiq_core::TensorDtype::Q4TiledP)
                    && w2.model_dtype() == Some(cortiq_core::TensorDtype::Q4TiledP)
            });
        // the exact rows are q4tp's; q2tp experts, and those of a q2tp and a q4tp matrix (`q2tp-v2`), are integer rows
        // either way
        let exact = cpu_exact_decode() && all_q4;
        let can_tiledp = if exact {
            all_q4
        } else {
            all_q4_or_q2 && crate::qtensor::a8w8_enabled()
        };

        let add_picks = |extra: &mut [f32], outputs: &[f32]| {
            for (&(_, w), y) in scr.picks_cpu.iter().zip(outputs.chunks_exact(lat_dim)) {
                for (a, &v) in extra.iter_mut().zip(y) {
                    *a += w * v;
                }
            }
        };

        // As for verification, let each worker apply clamped_relu2 to the W1 rows it
        // just wrote. Keep the single-row scalar reference when FMA is off, and
        // keep the original pick order (including the order of the weighted sum).
        #[cfg(target_arch = "x86_64")]
        if exact
            && !cpu_fused_decode()
            && crate::qtensor::q4tp_host_fma_enabled(lat_dim)
            && scr
                .picks_cpu
                .iter()
                .all(|&(e, _)| crate::qtensor::q4tp_host_groups_enabled(width(e)))
        {
            scr.active_buf.clear();
            for (i, &(e, _)) in scr.picks_cpu.iter().enumerate() {
                scr.active_buf.push((e, i, 1));
            }
            if eval_host_split(
                model,
                m_cpu,
                &scr.active_buf,
                &[],
                &scr.lat[..lat_dim],
                cfg,
                exact,
                pool,
                &mut scr.h_e,
                &mut scr.y_e,
            ) {
                add_picks(&mut scr.extra, &scr.y_e);
                return true;
            }
        }

        if m == 1 && can_tiledp {
            let e = scr.picks_cpu[0].0;
            let [w1, w2] = &m_cpu.experts[e];
            let inter = w1.rows();
            let dt1 = w1.model_dtype().unwrap();
            let idx1 = w1.model_idx().unwrap();
            let dt2 = w2.model_dtype().unwrap();
            let idx2 = w2.model_idx().unwrap();
            scr.h_e.resize(inter, 0.0);
            scr.y_e.resize(lat_dim, 0.0);
            if crate::qtensor::tiledp_rows_host(
                dt1,
                held.get(idx1),
                &scr.lat[..lat_dim],
                inter,
                lat_dim,
                &mut scr.h_e[..inter],
                Some(pool),
                exact,
            ) {
                for v in &mut scr.h_e[..inter] {
                    *v = clamped_relu2(*v, cfg.clamp_scale);
                }
                if crate::qtensor::tiledp_rows_host(
                    dt2,
                    held.get(idx2),
                    &scr.h_e[..inter],
                    lat_dim,
                    inter,
                    &mut scr.y_e[..lat_dim],
                    Some(pool),
                    exact,
                ) {
                    add_picks(&mut scr.extra, &scr.y_e);
                    return true;
                }
            }
        }

        if m >= 6 && can_tiledp && cpu_fused_decode() {
            #[derive(Clone, Copy)]
            struct MutPtr(*mut f32);
            unsafe impl Send for MutPtr {}
            unsafe impl Sync for MutPtr {}

            scr.y_e.resize(m * lat_dim, 0.0);
            let y_ptr = MutPtr(scr.y_e.as_mut_ptr());
            let picks = &scr.picks_cpu;
            let lat = &scr.lat[..lat_dim];
            let next = std::sync::atomic::AtomicUsize::new(0);
            let ok = std::sync::atomic::AtomicBool::new(true);
            pool.run(&|_, _| {
                let y_dst = y_ptr;
                let mut hidden = Vec::new();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= m {
                        break;
                    }
                    let e = picks[i].0;
                    let [w1, w2] = &m_cpu.experts[e];
                    let inter = w1.rows();
                    hidden.resize(inter, 0.0f32);
                    let h_e = &mut hidden[..];
                    let dt1 = w1.model_dtype().unwrap();
                    let idx1 = w1.model_idx().unwrap();
                    let dt2 = w2.model_dtype().unwrap();
                    let idx2 = w2.model_idx().unwrap();
                    if !crate::qtensor::tiledp_rows_host(
                        dt1,
                        held.get(idx1),
                        lat,
                        inter,
                        lat_dim,
                        h_e,
                        None,
                        exact,
                    ) {
                        ok.store(false, Ordering::Relaxed);
                        break;
                    }
                    for v in h_e.iter_mut() {
                        *v = clamped_relu2(*v, cfg.clamp_scale);
                    }
                    let out_slice = unsafe {
                        std::slice::from_raw_parts_mut(y_dst.0.add(i * lat_dim), lat_dim)
                    };
                    if !crate::qtensor::tiledp_rows_host(
                        dt2,
                        held.get(idx2),
                        h_e,
                        lat_dim,
                        inter,
                        out_slice,
                        None,
                        exact,
                    ) {
                        ok.store(false, Ordering::Relaxed);
                        break;
                    }
                }
            });
            if ok.load(Ordering::Relaxed) {
                add_picks(&mut scr.extra, &scr.y_e);
                return true;
            }
        }

        let can_batch = m > 1 && can_tiledp;
        if can_batch {
            let hidden: usize = scr.picks_cpu.iter().map(|&(e, _)| width(e)).sum();
            scr.h_e.resize(hidden, 0.0);
            scr.y_e.resize(m * lat_dim, 0.0);
            let lat = &scr.lat[..lat_dim];
            let mut ok = {
                let mut sets: Vec<crate::qtensor::HostRows<'_>> = Vec::with_capacity(m);
                let mut rest = &mut scr.h_e[..];
                for &(e, _) in &scr.picks_cpu {
                    let w1 = &m_cpu.experts[e][0];
                    let (out, tail) = rest.split_at_mut(w1.rows());
                    rest = tail;
                    let dt = w1.model_dtype().unwrap();
                    let idx = w1.model_idx().unwrap();
                    sets.push(crate::qtensor::HostRows {
                        dtype: dt,
                        bytes: held.get(idx),
                        rows: w1.rows(),
                        x: 0,
                        out,
                    });
                }
                crate::qtensor::tiledp_rows_host_many(&mut sets, &[lat], lat_dim, Some(pool), exact)
            };
            if ok {
                for v in &mut scr.h_e[..hidden] {
                    *v = clamped_relu2(*v, cfg.clamp_scale);
                }
                let mut xs: Vec<&[f32]> = Vec::with_capacity(m);
                let mut rest = &scr.h_e[..hidden];
                for &(e, _) in &scr.picks_cpu {
                    let (own, tail) = rest.split_at(width(e));
                    xs.push(own);
                    rest = tail;
                }
                let mut sets: Vec<crate::qtensor::HostRows<'_>> = Vec::with_capacity(m);
                for (i, (&(e, _), out)) in scr.picks_cpu.iter().zip(scr.y_e.chunks_mut(lat_dim)).enumerate() {
                    let w2 = &m_cpu.experts[e][1];
                    let dt = w2.model_dtype().unwrap();
                    let idx = w2.model_idx().unwrap();
                    sets.push(crate::qtensor::HostRows {
                        dtype: dt,
                        bytes: held.get(idx),
                        rows: lat_dim,
                        x: i,
                        out,
                    });
                }
                ok = crate::qtensor::tiledp_rows_host_own(&mut sets, &xs, Some(pool), exact);
            }
            if ok {
                add_picks(&mut scr.extra, &scr.y_e);
                return true;
            }
        }

        let lat = &scr.lat[..lat_dim];
        scr.y_e.resize(lat_dim, 0.0);
        crate::gpu::cpu_scope(|| {
            for &(e, w) in &scr.picks_cpu {
                let [w1, w2] = &m_cpu.experts[e];
                let inter = w1.rows();
                scr.h_e.resize(inter, 0.0);
                w1.matvec(lat, &mut scr.h_e[..inter], Some(pool));
                for v in &mut scr.h_e[..inter] {
                    *v = clamped_relu2(*v, cfg.clamp_scale);
                }
                w2.matvec(&scr.h_e[..inter], &mut scr.y_e[..lat_dim], Some(pool));
                for (a, &v) in scr.extra[..lat_dim].iter_mut().zip(&scr.y_e[..lat_dim]) {
                    *a += w * v;
                }
            }
        });
        return true;
    }

    if scr.by_exp.len() < cfg.num_experts {
        scr.by_exp.resize_with(cfg.num_experts, Vec::new);
    }
    for v in &mut scr.by_exp[..cfg.num_experts] {
        v.clear();
    }
    let mut any = false;
    for t in 0..n {
        for p in 0..cfg.top_k {
            let e = scr.pidx[t * cfg.top_k + p] as usize;
            if e < homes.len() && is_cpu(homes[e]) {
                scr.by_exp[e].push((t, scr.pwt[t * cfg.top_k + p]));
                any = true;
            }
        }
    }
    if !any {
        return false;
    }
    let extra_len = n * lat_dim;
    scr.extra.resize(extra_len, 0.0);
    scr.extra[..extra_len].fill(0.0);
    let pool = host_pool();
    {
        let mut active = std::mem::take(&mut scr.active_buf);
        active.clear();
        let mut tot_rows = 0usize;
        for (e, list) in scr.by_exp[..cfg.num_experts].iter().enumerate() {
            if !list.is_empty() {
                active.push((e, tot_rows, list.len()));
                tot_rows += list.len();
            }
        }
        if file.is_some() && prefault_on(n <= NMAX) && !active.is_empty() {
            scr.prefault_exps.clear();
            scr.prefault_exps.extend(active.iter().map(|&(e, _, _)| e));
            let t_page = std::time::Instant::now();
            prefault_cold_experts(model, file, m_cpu, &scr.prefault_exps);
            if n <= NMAX {
                stat_ns(1, t_page);
            }
        }
        let exact = cpu_exact_decode();
        let split = n <= NMAX
            && !active.is_empty()
            && active.len() < 4 * pool.n_workers()
            && !cpu_fused_decode()
            && eval_host_split(
                model, m_cpu, &active, &scr.by_exp, &scr.lat[..n * lat_dim], cfg, exact, pool, &mut scr.h_e, &mut scr.y_e,
            );
        if split {
            for &(e, row_off, _) in &active {
                for (j, &(t, w)) in scr.by_exp[e].iter().enumerate() {
                    let dst = &mut scr.extra[t * lat_dim..(t + 1) * lat_dim];
                    let src = &scr.y_e[(row_off + j) * lat_dim..(row_off + j + 1) * lat_dim];
                    for (a, &v) in dst.iter_mut().zip(src) {
                        *a += w * v;
                    }
                }
            }
        } else if active.len() >= 4 {
            #[derive(Clone, Copy)]
            struct MutPtr(*mut f32);
            unsafe impl Send for MutPtr {}
            unsafe impl Sync for MutPtr {}

            active.sort_unstable_by(|a, b| b.2.cmp(&a.2));
            scr.y_e.resize(tot_rows * lat_dim, 0.0);
            let y_ptr = MutPtr(scr.y_e.as_mut_ptr());
            let by_exp = &scr.by_exp;
            let lat = &scr.lat;
            let active_ref = &active;
            let next = std::sync::atomic::AtomicUsize::new(0);
            pool.run(&|_, _| {
                thread_local! {
                    static XE: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
                    static HE: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
                }
                let y_dst = y_ptr;
                XE.with(|xe_cell| {
                    HE.with(|he_cell| {
                        let mut x_e = xe_cell.borrow_mut();
                        let mut h_e = he_cell.borrow_mut();
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= active_ref.len() {
                                break;
                            }
                            let (e, row_off, b) = active_ref[i];
                            let list = &by_exp[e];
                            let out_slice = unsafe {
                                std::slice::from_raw_parts_mut(y_dst.0.add(row_off * lat_dim), b * lat_dim)
                            };
                            x_e.clear();
                            for &(t, _) in list {
                                x_e.extend_from_slice(&lat[t * lat_dim..(t + 1) * lat_dim]);
                            }
                            host_expert(model, &held, &m_cpu.experts[e], cfg, exact, &x_e, &mut h_e, out_slice);
                        }
                    });
                });
            });
            for &(e, row_off, _) in &active {
                for (j, &(t, w)) in by_exp[e].iter().enumerate() {
                    let dst = &mut scr.extra[t * lat_dim..(t + 1) * lat_dim];
                    let src = &scr.y_e[(row_off + j) * lat_dim..(row_off + j + 1) * lat_dim];
                    for (a, &v) in dst.iter_mut().zip(src) {
                        *a += w * v;
                    }
                }
            }
        } else {
            for &(e, _, b) in &active {
                let list = &scr.by_exp[e];
                let [w1, w2] = &m_cpu.experts[e];
                scr.x_e.resize(b * lat_dim, 0.0);
                for (j, &(t, _)) in list.iter().enumerate() {
                    scr.x_e[j * lat_dim..(j + 1) * lat_dim]
                        .copy_from_slice(&scr.lat[t * lat_dim..(t + 1) * lat_dim]);
                }
                let inter = w1.rows();
                scr.h_e.resize(b * inter, 0.0);
                eval_host_matmat(model, w1, &scr.x_e[..b * lat_dim], b, &mut scr.h_e[..b * inter], Some(pool));
                for v in &mut scr.h_e[..b * inter] {
                    *v = clamped_relu2(*v, cfg.clamp_scale);
                }
                scr.y_e.resize(b * lat_dim, 0.0);
                eval_host_matmat(model, w2, &scr.h_e[..b * inter], b, &mut scr.y_e[..b * lat_dim], Some(pool));
                for (j, &(t, w)) in list.iter().enumerate() {
                    let dst = &mut scr.extra[t * lat_dim..(t + 1) * lat_dim];
                    let src = &scr.y_e[j * lat_dim..(j + 1) * lat_dim];
                    for (a, &v) in dst.iter_mut().zip(src) {
                        *a += w * v;
                    }
                }
            }
        }
        scr.active_buf = active;
    }
    true
}

/// The host's sums for the cards: the address where the launch that adds them reads them.
fn push_extra_acc(c: &Ctx, ln: &Lane, cfg: &Cfg, n: usize, extra: &[f32]) -> Res<u64> {
    let bytes = n * cfg.latent_dim * 4;
    if n <= ln.stage_rows
        && let Some(st) = ln.stage
    {
        let (_, _, _, extra_off, _) = cpu_stage_offsets(ln.stage_rows, cfg);
        let dst = st.host_mut(extra_off, bytes).ok_or("cpu_stage extra")?;
        unsafe {
            let f_dst = std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<f32>(), n * cfg.latent_dim);
            f_dst.copy_from_slice(&extra[..n * cfg.latent_dim]);
            put_async(ln.extra, dst, c.stream)?;
        }
        return Ok(ln.extra);
    }
    unsafe { htod(ln.extra, &extra[..n * cfg.latent_dim])? };
    Ok(ln.extra)
}

/// CPU fallback for Tier-3 overflow routed experts.
#[allow(clippy::too_many_arguments)]
fn run_cpu_overflow_moe(
    c: &Ctx,
    d: &Dev,
    m_cpu: &crate::nemochonk::MoeLayer,
    homes: &[ExpHome],
    cfg: &Cfg,
    n: usize,
) -> Res<()> {
    let ln = &d.lane();
    let staged = enqueue_cpu_overflow_inputs(c, ln, cfg, n)?;
    let mut scr = d.cpu_scr.lock().unwrap();
    finish_cpu_overflow_inputs(c, ln, cfg, n, staged, &mut scr)?;
    if eval_cpu_overflow_moe(&d.model, d.file.as_ref(), m_cpu, homes, true, cfg, n, &mut scr) {
        push_extra_acc(c, ln, cfg, n, &scr.extra)?;
    } else {
        unsafe {
            cu::memset_d8_async(d.extra_acc.ptr, 0, n * cfg.latent_dim * 4, c.stream)
                .map_err(derr)?;
        }
    }
    Ok(())
}

struct CacheArenaGuard {
    arena: (u64, usize, usize),
    host: (u64, usize, usize),
    exp_dev: usize,
    exp_mat: bool,
    stage: (u64, usize, usize),
}

impl CacheArenaGuard {
    fn enter() -> Self {
        Self {
            arena: ARENA.with(|x| x.get()),
            host: ARENA_HOST.with(|x| x.get()),
            exp_dev: ARENA_EXP_DEV.with(|x| x.get()),
            exp_mat: EXPERT_MAT.with(|x| x.get()),
            stage: STAGE.with(|x| x.get()),
        }
    }
}

impl Drop for CacheArenaGuard {
    fn drop(&mut self) {
        ARENA.with(|x| x.set(self.arena));
        ARENA_HOST.with(|x| x.set(self.host));
        ARENA_EXP_DEV.with(|x| x.set(self.exp_dev));
        EXPERT_MAT.with(|x| x.set(self.exp_mat));
        STAGE.with(|x| x.set(self.stage));
    }
}

/// Repack and upload expert `new_e` into cache slot `slot_idx`, evicting any prior resident.
#[allow(clippy::too_many_arguments)]
fn promote_into_slot(
    c: &Ctx,
    d: &Dev,
    li: usize,
    m: &MoeD,
    m_cpu: &crate::nemochonk::MoeLayer,
    cfg: &Cfg,
    slot_idx: usize,
    new_e: usize,
    cache: &mut LayerExpCache,
) -> Res<()> {
    let card = cache.slots[slot_idx].card;
    let base_ptr = cache.slots[slot_idx].base_ptr;
    let old_e = cache.slots[slot_idx].resident;
    let [ew1, ew2] = &m_cpu.experts[new_e];
    let (_, g1) = gw_of(ew1).ok_or("cache expert w1 unsupported")?;
    let (_, g2) = gw_of(ew2).ok_or("cache expert w2 unsupported")?;
    let hj = std::mem::size_of::<HyJob>();

    let (card_ctx, card_hfx, card_stage, w1_tab_ptr, w2_tab_ptr, new_home, guard) = if card == 0 {
        let stg = d.cache_stage.as_ref().ok_or("primary cache_stage missing")?;
        (
            c,
            &d.hfx,
            stg,
            m.w1_tab.ptr,
            m.w2_tab.ptr,
            ExpHome::PrimaryVram,
            None,
        )
    } else {
        let pi = card - 1;
        let rm = &d.remotes[pi];
        let rl = rm.layers[li].as_ref().ok_or("peer cache layer missing")?;
        let stg = rm.stage.as_ref().ok_or("peer cache stage missing")?;
        let g = super::super::CardGuard::enter(rm.c);
        (
            rm.c,
            &rm.hfx,
            stg,
            rl.w1_tab.ptr,
            rl.w2_tab.ptr,
            ExpHome::Peer(pi),
            Some(g),
        )
    };

    let _arena_guard = CacheArenaGuard::enter();
    ARENA.with(|x| x.set((base_ptr, cache.slots[slot_idx].bytes, 0)));
    ARENA_HOST.with(|x| x.set((0, 0, 0)));
    ARENA_EXP_DEV.with(|x| x.set(usize::MAX));
    EXPERT_MAT.with(|x| x.set(false));

    STAGE.with(|x| x.set((card_stage.ptr, card_stage.bytes, 0)));
    let held = ExpertBytes::of(&d.model);
    let m1 = one_dev(card_ctx, card_hfx, &d.model, &g1, ew1.rows(), ew1.cols(), Some(held.get(g1.idx)))?;
    STAGE.with(|x| x.set((card_stage.ptr, card_stage.bytes, 0)));
    let m2 = one_dev(card_ctx, card_hfx, &d.model, &g2, ew2.rows(), ew2.cols(), Some(held.get(g2.idx)))?;
    let (j1, j2) = exp_jobs(&m1, &m2, cfg.exp_hidden_dim);

    if let Some(prev) = old_e {
        unsafe {
            htod(w1_tab_ptr + (prev * hj) as u64, &[job_zero()])?;
            htod(w2_tab_ptr + (prev * hj) as u64, &[job_zero()])?;
        }
    }
    unsafe {
        htod(w1_tab_ptr + (new_e * hj) as u64, &[j1])?;
        htod(w2_tab_ptr + (new_e * hj) as u64, &[j2])?;
    }
    if let Some(prev) = old_e {
        cache.homes[prev] = ExpHome::CpuPool;
        cache.exp_to_slot[prev] = None;
        cache.hit_count[prev] /= 2;
    } else {
        cache.free_count -= 1;
    }
    drop_mmap_pages(&d.model, ew1);
    drop_mmap_pages(&d.model, ew2);
    drop(_arena_guard);
    drop(guard);

    cache.slots[slot_idx].resident = Some(new_e);
    cache.slots[slot_idx].last_used = cache.tick;
    cache.homes[new_e] = new_home;
    cache.exp_to_slot[new_e] = Some(slot_idx);
    cache.promotions += 1;
    if prof() {
        CACHE_PROMOS.fetch_add(1, Ordering::Relaxed);
    }
    Ok(())
}

/// Promote a batch of `(slot_idx, new_e)` pairs in parallel across all GPUs holding target slots. After a failure none
/// of the batch is on a card: the jobs some card already had are taken back, or the host would compute those too.
#[allow(clippy::too_many_arguments)]
fn promote_batch_parallel(
    c: &Ctx,
    d: &Dev,
    li: usize,
    m: &MoeD,
    m_cpu: &crate::nemochonk::MoeLayer,
    cfg: &Cfg,
    jobs: &[(usize, usize)],
    cache: &mut LayerExpCache,
) -> Res<()> {
    let done = promote_batch(c, d, li, m, m_cpu, cfg, jobs, cache);
    if done.is_err() {
        let hj = std::mem::size_of::<HyJob>();
        for &(slot_idx, new_e) in jobs {
            let (_on, w1, w2) = match cache.slots[slot_idx].card {
                0 => (None, m.w1_tab.ptr, m.w2_tab.ptr),
                card => {
                    let rm = &d.remotes[card - 1];
                    let Some(rl) = rm.layers[li].as_ref() else { continue };
                    (Some(super::super::CardGuard::enter(rm.c)), rl.w1_tab.ptr, rl.w2_tab.ptr)
                }
            };
            let old = cache.slots[slot_idx].resident.take();
            cache.free_count += usize::from(old.is_some());
            for e in old.into_iter().chain([new_e]) {
                unsafe {
                    let _ = htod(w1 + (e * hj) as u64, &[job_zero()]);
                    let _ = htod(w2 + (e * hj) as u64, &[job_zero()]);
                }
                cache.homes[e] = ExpHome::CpuPool;
                cache.exp_to_slot[e] = None;
            }
        }
    }
    done
}

#[allow(clippy::too_many_arguments)]
fn promote_batch(
    c: &Ctx,
    d: &Dev,
    li: usize,
    m: &MoeD,
    m_cpu: &crate::nemochonk::MoeLayer,
    cfg: &Cfg,
    jobs: &[(usize, usize)],
    cache: &mut LayerExpCache,
) -> Res<()> {
    if jobs.is_empty() {
        return Ok(());
    }
    if jobs.len() == 1 {
        let (slot_idx, new_e) = jobs[0];
        return promote_into_slot(c, d, li, m, m_cpu, cfg, slot_idx, new_e, cache);
    }

    let n_cards = 1 + d.remotes.len();
    struct SlotJob {
        slot_idx: usize,
        new_e: usize,
        base_ptr: u64,
        bytes: usize,
        old_e: Option<usize>,
        new_home: ExpHome,
    }
    let mut by_card: Vec<Vec<SlotJob>> = (0..n_cards).map(|_| Vec::new()).collect();
    for &(slot_idx, new_e) in jobs {
        let card = cache.slots[slot_idx].card;
        let new_home = if card == 0 {
            ExpHome::PrimaryVram
        } else {
            ExpHome::Peer(card - 1)
        };
        by_card[card].push(SlotJob {
            slot_idx,
            new_e,
            base_ptr: cache.slots[slot_idx].base_ptr,
            bytes: cache.slots[slot_idx].bytes,
            old_e: cache.slots[slot_idx].resident,
            new_home,
        });
    }

    let hj = std::mem::size_of::<HyJob>();
    let model = &d.model;
    let card_work = |card_ctx: &Ctx,
                     card_hfx: &HFuncs,
                     stage_ptr: u64,
                     stage_bytes: usize,
                     w1_tab_ptr: u64,
                     w2_tab_ptr: u64,
                     items: &[SlotJob],
                     guard_ctx: Option<&'static Ctx>|
     -> Res<()> {
        if items.is_empty() {
            return Ok(());
        }
        let _guard = guard_ctx.map(super::super::CardGuard::enter);
        let _arena_guard = CacheArenaGuard::enter();
        ARENA_HOST.with(|x| x.set((0, 0, 0)));
        ARENA_EXP_DEV.with(|x| x.set(usize::MAX));
        EXPERT_MAT.with(|x| x.set(false));
        let held = ExpertBytes::of(model);

        for job_item in items {
            let [ew1, ew2] = &m_cpu.experts[job_item.new_e];
            let (_, g1) = gw_of(ew1).ok_or("cache expert w1 unsupported")?;
            let (_, g2) = gw_of(ew2).ok_or("cache expert w2 unsupported")?;
            ARENA.with(|x| x.set((job_item.base_ptr, job_item.bytes, 0)));
            STAGE.with(|x| x.set((stage_ptr, stage_bytes, 0)));
            let m1 = one_dev(card_ctx, card_hfx, model, &g1, ew1.rows(), ew1.cols(), Some(held.get(g1.idx)))?;
            STAGE.with(|x| x.set((stage_ptr, stage_bytes, 0)));
            let m2 = one_dev(card_ctx, card_hfx, model, &g2, ew2.rows(), ew2.cols(), Some(held.get(g2.idx)))?;
            let (j1, j2) = exp_jobs(&m1, &m2, cfg.exp_hidden_dim);
            if let Some(prev) = job_item.old_e {
                unsafe {
                    htod(w1_tab_ptr + (prev * hj) as u64, &[job_zero()])?;
                    htod(w2_tab_ptr + (prev * hj) as u64, &[job_zero()])?;
                }
            }
            unsafe {
                htod(w1_tab_ptr + (job_item.new_e * hj) as u64, &[j1])?;
                htod(w2_tab_ptr + (job_item.new_e * hj) as u64, &[j2])?;
            }
        }
        Ok(())
    };

    let active_cards = by_card.iter().filter(|v| !v.is_empty()).count();
    if active_cards <= 1 {
        for (card, items) in by_card.iter().enumerate() {
            if items.is_empty() {
                continue;
            }
            if card == 0 {
                let stg = d.cache_stage.as_ref().ok_or("primary cache_stage missing")?;
                card_work(c, &d.hfx, stg.ptr, stg.bytes, m.w1_tab.ptr, m.w2_tab.ptr, items, None)?;
            } else {
                let pi = card - 1;
                let rm = &d.remotes[pi];
                let rl = rm.layers[li].as_ref().ok_or("peer cache layer missing")?;
                let stg = rm.stage.as_ref().ok_or("peer cache stage missing")?;
                card_work(rm.c, &rm.hfx, stg.ptr, stg.bytes, rl.w1_tab.ptr, rl.w2_tab.ptr, items, Some(rm.c))?;
            }
        }
    } else {
        std::thread::scope(|sc| -> Res<()> {
            let mut handles = Vec::new();
            for (pi, rm) in d.remotes.iter().enumerate() {
                let items = &by_card[pi + 1];
                if items.is_empty() {
                    continue;
                }
                let rl = rm.layers[li].as_ref().ok_or("peer cache layer missing")?;
                let stg = rm.stage.as_ref().ok_or("peer cache stage missing")?;
                let rc = rm.c;
                let rhfx = rm.hfx.clone();
                let stg_ptr = stg.ptr;
                let stg_bytes = stg.bytes;
                let w1_ptr = rl.w1_tab.ptr;
                let w2_ptr = rl.w2_tab.ptr;
                let work = &card_work;
                handles.push(sc.spawn(move || {
                    work(rc, &rhfx, stg_ptr, stg_bytes, w1_ptr, w2_ptr, items, Some(rc))
                }));
            }
            if !by_card[0].is_empty() {
                let stg = d.cache_stage.as_ref().ok_or("primary cache_stage missing")?;
                card_work(c, &d.hfx, stg.ptr, stg.bytes, m.w1_tab.ptr, m.w2_tab.ptr, &by_card[0], None)?;
            }
            for h in handles {
                h.join().map_err(|_| "cache promote thread panicked".to_string())??;
            }
            Ok(())
        })?;
    }

    for items in &by_card {
        for job_item in items {
            if let Some(prev) = job_item.old_e {
                cache.homes[prev] = ExpHome::CpuPool;
                cache.exp_to_slot[prev] = None;
                cache.hit_count[prev] /= 2;
            } else {
                cache.free_count -= 1;
            }
            cache.slots[job_item.slot_idx].resident = Some(job_item.new_e);
            cache.slots[job_item.slot_idx].last_used = cache.tick;
            cache.homes[job_item.new_e] = job_item.new_home;
            cache.exp_to_slot[job_item.new_e] = Some(job_item.slot_idx);
            cache.promotions += 1;
            if prof() {
                CACHE_PROMOS.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    Ok(())
}

/// Whether an expert can go to a card beside the steps (`AsyncPromoter`).
fn in_background(expert: &[QTensor; 2]) -> bool {
    use cortiq_core::TensorDtype::{Q2TiledP, Q4TiledP};
    expert.iter().all(|w| w.model_idx().is_some() && matches!(w.model_dtype(), Some(Q4TiledP | Q2TiledP)))
}

impl AsyncPromoter {
    fn new(model: &Arc<CmfModel>, fx: &Fx, hfx0: &Arc<HFuncs>, remotes: &[RemoteNc], stage_bytes: usize) -> Res<Self> {
        let c0 = super::super::ctx().ok_or("async promoter primary ctx missing")?;
        let first = movers::Target(c0, hfx0.clone(), fx.span_ladder);
        let cards: Vec<_> = std::iter::once(first).chain(remotes.iter().map(|rm| movers::Target(rm.c, rm.hfx.clone(), rm.fx.span_ladder))).collect();
        let inflight: Arc<[std::sync::atomic::AtomicUsize]> = cards.iter().map(|_| Default::default()).collect();
        let ready = Arc::new(Mutex::new(Vec::<ReadyPromo>::new()));
        let ready_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let job_stage = HostArena::new(256 * 1024).ok();
        let (tx, rx) = std::sync::mpsc::channel::<PromoTask>();
        let (model, on_way, to, count) = (model.clone(), inflight.clone(), ready.clone(), ready_count.clone());
        let mover = std::thread::Builder::new()
            .name("nc-movers".into())
            .spawn(move || {
                let done = |r: ReadyPromo| {
                    let card = r.card;
                    to.lock().unwrap().push(r);
                    count.fetch_add(1, Ordering::Release);
                    on_way[card].fetch_sub(1, Ordering::Relaxed);
                };
                if let Err(e) = movers::run(cards, stage_bytes, &model, &rx, done) {
                    tracing::warn!("mistral_large5: no experts go to the cards beside the steps: {e}");
                    rx.iter().for_each(|t| destroy_event(t.wait_ev));
                }
            })
            .map_err(|e| format!("spawn the movers: {e}"))?;
        Ok(Self { tx: Some(tx), inflight, ready, ready_count, job_stage, job_ring: Default::default(), mover: Some(mover) })
    }

    fn inflight_of(&self, card: usize) -> usize {
        if card < self.inflight.len() {
            self.inflight[card].load(Ordering::Relaxed)
        } else {
            usize::MAX
        }
    }

    fn can_accept(&self, card: usize, max_inflight: usize) -> bool {
        card < self.inflight.len()
            && self.inflight[card].load(Ordering::Relaxed) < max_inflight
    }

    fn enqueue(&self, task: PromoTask) -> bool {
        let card = task.card;
        let Some(tx) = self.tx.as_ref().filter(|_| card < self.inflight.len()) else { return false };
        self.inflight[card].fetch_add(1, Ordering::Relaxed);
        if tx.send(task).is_err() {
            self.inflight[card].fetch_sub(1, Ordering::Relaxed);
            return false;
        }
        true
    }
}

fn drain_ready_promos(c: &Ctx, d: &Dev) -> Res<()> {
    let Some(promoter) = &d.promoter else {
        return Ok(());
    };
    if promoter.ready_count.load(Ordering::Acquire) == 0 {
        return Ok(());
    }
    let mut ready = {
        let mut q = promoter.ready.lock().unwrap();
        if q.is_empty() {
            promoter.ready_count.store(0, Ordering::Release);
            return Ok(());
        }
        let take = q.len().min(512);
        let out = q.drain(..take).collect::<Vec<_>>();
        promoter.ready_count.store(q.len(), Ordering::Release);
        out
    };
    ready.sort_unstable_by_key(|r| (r.card, r.li));
    let hj = std::mem::size_of::<HyJob>();
    let _restore = RestorePrimary(c);
    let mut cur_card = usize::MAX;
    let (mut cur_stream, mut cur_c) = (c.stream, c);
    let mut evict_batch: Vec<(usize, usize)> = Vec::new();
    for rp in ready {
        if rp.card != cur_card {
            if rp.card == 0 {
                c.current()?;
                (cur_stream, cur_c) = (c.stream, c);
            } else if rp.card - 1 < d.remotes.len() {
                let rm = &d.remotes[rp.card - 1];
                rm.c.current()?;
                (cur_stream, cur_c) = (rm.c.stream, rm.c);
            }
            cur_card = rp.card;
        }
        let Some(layer) = d.layers.get(rp.li) else {
            continue;
        };
        let FfnD::Moe(m) = &layer.ffn else {
            continue;
        };
        let Some(cache_mtx) = &m.cache else {
            continue;
        };
        if rp.ok {
            let (w1p, w2p) = if rp.card == 0 {
                (m.w1_tab.ptr, m.w2_tab.ptr)
            } else if let Some(rl) = d.remotes.get(rp.card - 1).and_then(|rm| rm.layers[rp.li].as_ref()) {
                (rl.w1_tab.ptr, rl.w2_tab.ptr)
            } else {
                continue;
            };
            let mut staged = false;
            if let Some(js) = &promoter.job_stage
                && js.len >= 2 * hj
            {
                let max_slots = js.len / (2 * hj);
                let off = (promoter.job_ring.fetch_add(1, Ordering::Relaxed) % max_slots) * 2 * hj;
                let pair = [rp.j1, rp.j2];
                let src_bytes = unsafe {
                    std::slice::from_raw_parts((pair.as_ptr()).cast::<u8>(), 2 * hj)
                };
                if let Some(dst) = js.host_mut(off, 2 * hj) {
                    dst.copy_from_slice(src_bytes);
                }
                if let Some(ro) = js.host_read(off, 2 * hj) {
                    unsafe {
                        put_async(w1p + (rp.new_e * hj) as u64, &ro[..hj], cur_stream)?;
                        put_async(w2p + (rp.new_e * hj) as u64, &ro[hj..], cur_stream)?;
                    }
                    staged = true;
                }
            }
            if !staged {
                unsafe {
                    htod(w1p + (rp.new_e * hj) as u64, &[rp.j1])?;
                    htod(w2p + (rp.new_e * hj) as u64, &[rp.j2])?;
                }
            }
        }
        let mut cache = cache_mtx.lock().unwrap();
        if rp.slot_idx < cache.slots.len() {
            cache.slots[rp.slot_idx].promoting = false;
        }
        if rp.new_e < cache.inflight_exps.len() {
            cache.inflight_exps[rp.new_e] = false;
        }
        if rp.ok {
            #[cfg(target_os = "linux")]
            if evict_fadvise_on() {
                for idx in [rp.ew1_idx, rp.ew2_idx] {
                    if let Some(entry) = d.model.tensors.get(idx)
                        && let Some(abs) = d.model.entry_abs_offset(entry)
                    {
                        evict_batch.push((abs, entry.nbytes as usize));
                    }
                }
            }
            let new_home = if rp.card == 0 {
                ExpHome::PrimaryVram
            } else {
                ExpHome::Peer(rp.card - 1)
            };
            cache.slots[rp.slot_idx].resident = Some(rp.new_e);
            if rp.is_prefetch {
                cache.slots[rp.slot_idx].last_used = cache.tick.saturating_sub(4);
                cache.slots[rp.slot_idx].prefetched_unused = true;
                if prof() {
                    PREFETCH_COMMIT.fetch_add(1, Ordering::Relaxed);
                }
            } else {
                cache.slots[rp.slot_idx].last_used = cache.tick;
                cache.slots[rp.slot_idx].prefetched_unused = false;
            }
            stat_n(6, 1);
            cache.homes[rp.new_e] = new_home;
            cache.exp_to_slot[rp.new_e] = Some(rp.slot_idx);
            cache.promotions += 1;
            if prof() {
                CACHE_PROMOS.fetch_add(1, Ordering::Relaxed);
            }
        } else {
            if rp.slot_idx < cache.slots.len() {
                cache.slots[rp.slot_idx].resident = None;
                cache.slots[rp.slot_idx].prefetched_unused = false;
            }
            cache.free_count += 1;
        }
    }
    if !evict_batch.is_empty() {
        d.model.evict_ranges(&evict_batch);
    }
    Ok(())
}

/// The jobs of expert `e` of layer `li` leave card `card`'s tables, behind every launch that reads them: the event after which
/// nothing reads its weights any more.
fn drop_jobs(c: &Ctx, d: &Dev, li: usize, m: &MoeD, card: usize, e: usize) -> Res<cs::CUevent> {
    let hj = std::mem::size_of::<HyJob>();
    let _on = (card > 0).then(|| super::super::CardGuard::enter(d.remotes[card - 1].c));
    let (c, tabs) = if card == 0 {
        (c, [m.w1_tab.ptr, m.w2_tab.ptr])
    } else {
        let rm = &d.remotes[card - 1];
        let rl = rm.layers[li].as_ref().ok_or("a card without the layer's tables")?;
        (rm.c, [rl.w1_tab.ptr, rl.w2_tab.ptr])
    };
    let tabs = tabs.map(|t| t + (e * hj) as u64);
    // SAFETY: the entries of `e` in tables of all the layer's experts, in the card's own context.
    for t in tabs {
        unsafe { cu::memset_d8_async(t, 0, hj, c.stream) }.map_err(derr)?;
    }
    record_evict_event(c.stream)
}

/// Slot `sidx` gives up its expert, and `new_e` starts on its way there from the host's memory. False: the card's line is full.
#[allow(clippy::too_many_arguments)]
fn swap_in(
    c: &Ctx,
    d: &Dev,
    li: usize,
    m: &MoeD,
    m_cpu: &crate::nemochonk::MoeLayer,
    cfg: &Cfg,
    cache: &mut LayerExpCache,
    sidx: usize,
    new_e: usize,
) -> Res<bool> {
    let (Some(promoter), Some(prev)) = (&d.promoter, cache.slots[sidx].resident) else { return Ok(false) };
    let ev = drop_jobs(c, d, li, m, cache.slots[sidx].card, prev)?;
    cache.homes[prev] = ExpHome::CpuPool;
    cache.exp_to_slot[prev] = None;
    if !cache_policy_tinylfu() {
        cache.hit_count[prev] /= 2;
    }
    cache.slots[sidx].resident = None;
    cache.slots[sidx].promoting = true;
    cache.slots[sidx].prefetched_unused = false;
    cache.inflight_exps[new_e] = true;
    let [ew1, ew2] = &m_cpu.experts[new_e];
    let task = PromoTask::new(li, sidx, new_e, &cache.slots[sidx], [ew1, ew2], cfg, false, Some(ev));
    if promoter.enqueue(task) {
        return Ok(true);
    }
    destroy_event(Some(ev));
    cache.free_count += 1;
    cache.slots[sidx].promoting = false;
    cache.inflight_exps[new_e] = false;
    Ok(false)
}


/// Update decode LRU timestamps and promote missing hot experts into VRAM cache slots.
#[allow(clippy::too_many_arguments)]
fn update_cache_decode(
    c: &Ctx,
    d: &Dev,
    li: usize,
    m: &MoeD,
    m_cpu: &crate::nemochonk::MoeLayer,
    layers: &[Layer],
    cfg: &Cfg,
    picks: &[i32],
    n: usize,
    cache_mtx: &Mutex<LayerExpCache>,
) -> Res<()> {
    let mut cache = cache_mtx.lock().unwrap();
    if cache.slots.is_empty() {
        return Ok(());
    }
    cache.tick += 1;
    let tick = cache.tick;
    cache.fade(1.0);
    if let Some(t) = &d.topics {
        t.collect(li, picks);
        let cache = &mut *cache;
        t.tell(li, &mut cache.told, &mut cache.ahead);
    }
    let mut misses_arr = [0usize; 128];
    let mut misses_len = 0usize;
    let mut hits_tok = 0u64;
    let mut misses_tok = 0u64;
    for &p in picks {
        let e = p as usize;
        if e >= cache.homes.len() {
            continue;
        }
        cache.hit_count[e] = cache.hit_count[e].saturating_add(1);
        cache.record_access(e);
        if let Some(sidx) = cache.exp_to_slot[e] {
            if cache.slots[sidx].prefetched_unused {
                cache.slots[sidx].prefetched_unused = false;
                if prof() {
                    PREFETCH_HITS.fetch_add(1, Ordering::Relaxed);
                }
            }
            cache.slots[sidx].last_used = tick;
            cache.hits += 1;
            hits_tok += 1;
        } else {
            cache.misses += 1;
            misses_tok += 1;
            if misses_len < misses_arr.len()
                && !misses_arr[..misses_len].contains(&e)
                && !cache.inflight_exps[e]
            {
                misses_arr[misses_len] = e;
                misses_len += 1;
            }
        }
    }
    if prof() {
        CACHE_HITS.fetch_add(hits_tok, Ordering::Relaxed);
        CACHE_MISSES.fetch_add(misses_tok, Ordering::Relaxed);
    }
    if d.promoter.is_some() && places::on() {
        drop(cache);
        return places::turn(c, d, layers, cfg, li, &misses_arr[..misses_len]);
    }
    if misses_len == 0 {
        return Ok(());
    }

    let use_tinylfu = cache_policy_tinylfu();
    let admit = cache_admit_hits().max(1);
    let misses = &mut misses_arr[..misses_len];
    if use_tinylfu {
        misses.sort_unstable_by(|&a, &b| cache.score(b).total_cmp(&cache.score(a)));
    } else {
        misses.sort_unstable_by(|&a, &b| cache.hit_count[b].cmp(&cache.hit_count[a]));
    }
    if let Some(promoter) = &d.promoter {
        if misses.iter().all(|&e| in_background(&m_cpu.experts[e])) {
            let max_free = (4 * n).min(32);
            let max_evict = if cache_policy_heat() { heat_cap() } else { n.min(4) };
            let pq = if n > 1 || cache_policy_heat() { promo_q_prefill() } else { promo_q_decode() };
            let mut queued = 0usize;
            for &new_e in misses.iter() {
                if cache.has_room(new_e) {
                    if queued >= max_free {
                        break;
                    }
                    if let Some(sidx) = cache.free_slot(new_e, |_, s| promoter.can_accept(s.card, pq)) {
                        let [ew1, ew2] = &m_cpu.experts[new_e];
                        let task = PromoTask::new(li, sidx, new_e, &cache.slots[sidx], [ew1, ew2], cfg, false, None);
                        cache.free_count -= 1;
                        cache.slots[sidx].promoting = true;
                        cache.slots[sidx].prefetched_unused = false;
                        cache.inflight_exps[new_e] = true;
                        if !promoter.enqueue(task) {
                            cache.free_count += 1;
                            cache.slots[sidx].promoting = false;
                            cache.inflight_exps[new_e] = false;
                        } else {
                            queued += 1;
                        }
                    }
                } else {
                    if queued >= max_evict {
                        break;
                    }
                    let hot_ok = if cache_policy_heat() {
                        true
                    } else if use_tinylfu {
                        cache.freq[new_e] >= admit as u16
                    } else {
                        cache.hit_count[new_e] >= admit
                    };
                    if !hot_ok {
                        break;
                    }
                    let victim = if use_tinylfu {
                        cache
                            .slots
                            .iter()
                            .enumerate()
                            .filter(|(_, s)| {
                                !s.promoting
                                    && !cache.stays(s)
                                    && s.bytes >= cache.need[new_e]
                                    && s.last_used + 2 <= tick
                                    && promoter.can_accept(s.card, pq)
                                    && s.resident
                                        .is_some_and(|re| !picks.iter().any(|&p| p as usize == re))
                            })
                            .min_by(|(_, a), (_, b)| cache.colder(a, b))
                            .map(|(i, _)| i)
                    } else {
                        cache
                            .slots
                            .iter()
                            .enumerate()
                            .filter(|(_, s)| {
                                !s.promoting
                                    && !cache.stays(s)
                                    && s.bytes >= cache.need[new_e]
                                    && s.last_used + 2 <= tick
                                    && promoter.can_accept(s.card, pq)
                                    && s.resident
                                        .is_some_and(|re| !picks.iter().any(|&p| p as usize == re))
                            })
                            .min_by_key(|(_, s)| s.last_used)
                            .map(|(i, _)| i)
                    };
                    if let Some(sidx) = victim {
                        if use_tinylfu {
                            if !cache.may_take(new_e, sidx, true) {
                                cache.admit_rejects += 1;
                                if prof() {
                                    CACHE_ADMIT_REJECTS.fetch_add(1, Ordering::Relaxed);
                                }
                                break;
                            }
                        }
                        if swap_in(c, d, li, m, m_cpu, cfg, &mut cache, sidx, new_e)? {
                            queued += 1;
                        }
                    } else {
                        break;
                    }
                    if queued >= max_evict {
                        break;
                    }
                }
            }
            return Ok(());
        }
    }

    let mut avail_free = cache.free_count;
    let mut jobs: Vec<(usize, usize)> = Vec::new();
    for &new_e in misses.iter() {
        if avail_free > 0 && cache.has_room(new_e) {
            let hot_ok = if use_tinylfu {
                cache.freq[new_e] >= admit as u16
            } else {
                cache.hit_count[new_e] >= admit
            };
            if jobs.len() >= 4 || !hot_ok {
                break;
            }
            if let Some(sidx) = cache.free_slot(new_e, |i, _| !jobs.iter().any(|&(s, _)| s == i)) {
                avail_free -= 1;
                jobs.push((sidx, new_e));
            }
        } else {
            let hot_ok = if use_tinylfu {
                cache.freq[new_e] >= admit as u16
            } else {
                cache.hit_count[new_e] >= admit + 1
            };
            if !jobs.is_empty() || !hot_ok {
                break;
            }
            let victim = if use_tinylfu {
                cache
                    .slots
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| {
                        !s.promoting
                            && !cache.stays(s)
                            && s.bytes >= cache.need[new_e]
                            && s.last_used + 2 <= tick
                            && s.resident
                                .is_some_and(|re| !picks.iter().any(|&p| p as usize == re))
                    })
                    .min_by(|(_, a), (_, b)| cache.colder(a, b))
                    .map(|(i, _)| i)
            } else {
                cache
                    .slots
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| {
                        !s.promoting
                            && !cache.stays(s)
                            && s.bytes >= cache.need[new_e]
                            && s.resident
                                .is_some_and(|re| !picks.iter().any(|&p| p as usize == re))
                    })
                    .min_by_key(|(_, s)| s.last_used)
                    .map(|(i, _)| i)
            };
            if let Some(sidx) = victim {
                if use_tinylfu {
                    if !cache.may_take(new_e, sidx, true) {
                        cache.admit_rejects += 1;
                        if prof() {
                            CACHE_ADMIT_REJECTS.fetch_add(1, Ordering::Relaxed);
                        }
                        break;
                    }
                }
                jobs.push((sidx, new_e));
            }
            break;
        }
    }
    promote_batch_parallel(c, d, li, m, m_cpu, cfg, &jobs, &mut cache)
}

/// Seed empty cache slots after prefill using top-frequency active experts in layer `li`.
#[allow(clippy::too_many_arguments)]
fn update_cache_prefill(
    c: &Ctx,
    d: &Dev,
    li: usize,
    m: &MoeD,
    m_cpu: &crate::nemochonk::MoeLayer,
    cfg: &Cfg,
    mut freq: Vec<(usize, usize)>,
    picks: &[i32],
    cache_mtx: &Mutex<LayerExpCache>,
) -> Res<()> {
    let mut cache = cache_mtx.lock().unwrap();
    if freq.is_empty() {
        return Ok(());
    }
    let use_tinylfu = cache_policy_tinylfu();
    if cache.free_count == 0 && !use_tinylfu {
        return Ok(());
    }
    cache.tick += 1;
    let tick = cache.tick;
    let tokens = picks.len() / cfg.top_k.max(1);
    cache.fade(tokens as f32 / HEAT_ROWS);
    let active_picked = prefill_active_mask(picks, cache.homes.len());
    for (e, &is_active) in active_picked.iter().enumerate() {
        if is_active
            && let Some(sidx) = cache.exp_to_slot[e]
        {
            cache.slots[sidx].last_used = tick;
        }
    }
    for &(e, cnt) in &freq {
        if e < cache.hit_count.len() {
            cache.hit_count[e] = cache.hit_count[e].saturating_add(cnt as u32);
            let capped = cnt.min(8) as u16;
            cache.freq[e] = cache.freq[e].saturating_add(capped);
            cache.warm(e, capped as u32, tokens);
        }
        if let Some(sidx) = cache.exp_to_slot[e] {
            cache.slots[sidx].last_used = tick;
        }
    }
    if let Some(t) = &d.topics {
        t.prompt(li, freq.iter().map(|&(e, n)| (e, n as u32)), tokens);
        let cache = &mut *cache;
        t.tell(li, &mut cache.told, &mut cache.ahead);
    }
    freq.sort_unstable_by(|a, b| b.1.cmp(&a.1));
    if let Some(promoter) = &d.promoter {
        let waits = |e: usize| e < cache.homes.len() && cache.exp_to_slot[e].is_none() && !cache.inflight_exps[e];
        if !freq.iter().any(|&(e, _)| waits(e) && cache.has_room(e)) {
            let max_evict = 4usize;
            let mut queued = 0usize;
            for (e, _cnt) in freq {
                if queued >= max_evict {
                    break;
                }
                if e >= cache.homes.len() || cache.exp_to_slot[e].is_some() || cache.inflight_exps[e] {
                    continue;
                }
                let [ew1, ew2] = &m_cpu.experts[e];
                if !in_background(&m_cpu.experts[e]) {
                    continue;
                }
                let victim = cache
                    .slots
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| {
                        !s.promoting
                            && !cache.stays(s)
                            && s.bytes >= cache.need[e]
                            && s.last_used + 2 <= tick
                            && promoter.can_accept(s.card, promo_q_prefill())
                            && s.resident.is_some_and(|re| re >= active_picked.len() || !active_picked[re])
                    })
                    .min_by(|(_, a), (_, b)| cache.colder(a, b))
                    .map(|(i, _)| i);
                if let Some(sidx) = victim {
                    let prev = cache.slots[sidx].resident.unwrap();
                    if !cache.may_take(e, sidx, false) {
                        cache.admit_rejects += 1;
                        if prof() {
                            CACHE_ADMIT_REJECTS.fetch_add(1, Ordering::Relaxed);
                        }
                        break;
                    }
                    let card = cache.slots[sidx].card;
                    let hj = std::mem::size_of::<HyJob>();
                    let ev = {
                        let _guard = if card > 0 {
                            Some(super::super::CardGuard::enter(d.remotes[card - 1].c))
                        } else {
                            None
                        };
                        let stream = if card == 0 { c.stream } else { d.remotes[card - 1].c.stream };
                        let (w1p, w2p) = if card == 0 {
                            (m.w1_tab.ptr, m.w2_tab.ptr)
                        } else {
                            let rl = d.remotes[card - 1].layers[li].as_ref().unwrap();
                            (rl.w1_tab.ptr, rl.w2_tab.ptr)
                        };
                        unsafe {
                            cu::memset_d8_async(w1p + (prev * hj) as u64, 0, hj, stream)
                                .map_err(derr)?;
                            cu::memset_d8_async(w2p + (prev * hj) as u64, 0, hj, stream)
                                .map_err(derr)?;
                        }
                        record_evict_event(stream)?
                    };
                    cache.homes[prev] = ExpHome::CpuPool;
                    cache.exp_to_slot[prev] = None;
                    cache.slots[sidx].resident = None;
                    cache.slots[sidx].promoting = true;
                    cache.inflight_exps[e] = true;
                    let task = PromoTask::new(li, sidx, e, &cache.slots[sidx], [ew1, ew2], cfg, false, Some(ev));
                    if !promoter.enqueue(task) {
                        let _guard = if card > 0 {
                            Some(super::super::CardGuard::enter(d.remotes[card - 1].c))
                        } else {
                            None
                        };
                        destroy_event(Some(ev));
                        cache.free_count += 1;
                        cache.slots[sidx].promoting = false;
                        cache.inflight_exps[e] = false;
                    } else {
                        queued += 1;
                    }
                } else {
                    break;
                }
            }
            return Ok(());
        }
        let max_promos = cache.free_count.min(96);
        let mut queued = 0usize;
        for (e, _cnt) in freq {
            if queued >= max_promos || cache.free_count == 0 {
                break;
            }
            if e >= cache.homes.len() || cache.exp_to_slot[e].is_some() || cache.inflight_exps[e] {
                continue;
            }
            let [ew1, ew2] = &m_cpu.experts[e];
            if !in_background(&m_cpu.experts[e]) {
                continue;
            }
            if let Some(sidx) = cache.free_slot(e, |_, s| promoter.can_accept(s.card, promo_q_prefill())) {
                let task = PromoTask::new(li, sidx, e, &cache.slots[sidx], [ew1, ew2], cfg, false, None);
                cache.free_count -= 1;
                cache.slots[sidx].promoting = true;
                cache.inflight_exps[e] = true;
                if !promoter.enqueue(task) {
                    cache.free_count += 1;
                    cache.slots[sidx].promoting = false;
                    cache.inflight_exps[e] = false;
                } else {
                    queued += 1;
                }
            }
        }
        return Ok(());
    }

    let max_promos = cache.free_count.min(48);
    let mut jobs: Vec<(usize, usize)> = Vec::with_capacity(max_promos);
    for (e, cnt) in freq {
        if jobs.len() >= max_promos || cnt < 2 {
            break;
        }
        if e >= cache.homes.len() || cache.exp_to_slot[e].is_some() || cache.inflight_exps[e] {
            continue;
        }
        if let Some(sidx) = cache.free_slot(e, |i, _| !jobs.iter().any(|&(s, _)| s == i)) {
            jobs.push((sidx, e));
        }
    }
    promote_batch_parallel(c, d, li, m, m_cpu, cfg, &jobs, &mut cache)
}

#[derive(Clone, Copy)]
struct OvMoeState {
    cpu_staged: bool,
    run_cpu_dec: bool,
    gpu_runs_host: bool,
    has_peers: bool,
    bpj_w1: i32,
    bpj_w2: i32,
    kd_use: (Option<usize>, Option<usize>),
    pf_target: Option<usize>,
    /// The host's thread has it.
    asked: bool,
}

/// Launch MoE router gate, latent down-projection, top-k job setup, `ev_route`, and CPU staging.
#[allow(clippy::too_many_arguments)]
unsafe fn launch_moe_route_decode(
    c: &Ctx,
    d: &Dev,
    ln: &Lane,
    li: usize,
    m: &MoeD,
    cfg: &Cfg,
    sc_planes: &Planes,
    n: usize,
) -> Res<OvMoeState> {
    let f = &d.fx;
    let hfx = &d.hfx;
    let dim = cfg.dim;
    let e_cnt = cfg.num_experts;
    let top_k = cfg.top_k;
    let lat_dim = cfg.latent_dim;
    let exp_dim = cfg.exp_hidden_dim;
    let bias_in_score = cfg.router_bias_in_score_space as i32;
    let bpj_w1 = exp_dim.div_ceil(16) as i32;
    let bpj_w2 = lat_dim.div_ceil(16) as i32;
    let nk = n * top_k;
    let (n_i, dim_i, e_i, k_i, lat_i, exp_i) = (
        n as i32,
        dim as i32,
        e_cnt as i32,
        top_k as i32,
        lat_dim as i32,
        exp_dim as i32,
    );
    let (one_f, nul) = (1.0f32, 0u64);
    let run_cpu_dec = m.has_cpu_dec;
    if let (true, Some(cache)) = (run_cpu_dec, &m.cache) {
        // where the experts are for these launches: whatever moves later, the host does the ones that are nowhere now
        ln.scr.lock().unwrap().homes_snap.clone_from(&cache.lock().unwrap().homes);
    }
    let gpu_runs_host = host_gpu_decode() && m.has_host_arena;
    let (w1_tab_ptr, w2_tab_ptr, kd_use) = if gpu_runs_host || !m.has_host_arena {
        (m.w1_tab.ptr, m.w2_tab.ptr, m.kd)
    } else {
        (m.w1_tab_dev.ptr, m.w2_tab_dev.ptr, m.kd_dev)
    };
    let has_peers = d.remotes.iter().any(|r| r.layers[li].is_some());
    unsafe {
        c.launch(
            f.fmv,
            (e_cnt.div_ceil(8) as u32, n as u32),
            256,
            0,
            kargs!(m.gate.ptr, e_i, dim_i, d.sc_x.ptr, d.lg.ptr, one_f, n_i),
        )?;
        run_mmaset_nc(c, hfx, f, ln.down(li, m), sc_planes, dim, n)?;
        // Grouped experts on every card consume lat_f directly.
        let (w1_act_ptr, w2_act_ptr, qp0_ptr, qp1_ptr, y2_ptr) = if n == 1 {
            let tot = (n * lat_dim) as u64;
            c.launch(
                f.to_planes,
                (tot.div_ceil(256) as u32, 1),
                256,
                0,
                kargs!(ln.lat_f, ln.lat_p[0], ln.lat_p[1], nul, tot),
            )?;
            (d.w1_act.ptr, d.w2_act.ptr, d.qp[0].ptr, d.qp[1].ptr, ln.y2.ptr)
        } else {
            (nul, nul, nul, nul, nul)
        };
        c.launch(
            f.router_topk_jobs,
            (n as u32, 1),
            256,
            0,
            kargs!(
                d.lg.ptr,
                m.bias.ptr,
                w1_tab_ptr,
                w2_tab_ptr,
                ln.pidx,
                ln.pwt,
                w1_act_ptr,
                w2_act_ptr,
                qp0_ptr,
                qp1_ptr,
                y2_ptr,
                n_i,
                e_i,
                k_i,
                cfg.routed_scale,
                bias_in_score,
                lat_i,
                exp_i,
                bpj_w1,
                bpj_w2,
                cfg.clamp_scale
            ),
        )?;
        if run_cpu_dec {
            // Zero `y2` before recording `ev_route` so peer P2P writes never race with memset.
            cu::memset_d8_async(ln.y2.ptr, 0, nk * lat_dim * 4, c.stream).map_err(derr)?;
        }
        if has_peers {
            c.record_event(d.ev_route)?;
        }
    }
    let mut pf_target = None;
    if run_cpu_dec
        && n <= NMAX
        && !ln.two
        && let Some(target_li) = d.pf_target.get(li).copied().flatten()
        && d.promoter.is_some()
        && let (Some(pf_lg), Some(pf_host)) = (&d.pf_lg, &d.pf_host)
        && let Some(FfnD::Moe(m_next)) = d.layers.get(target_li).map(|ld| &ld.ffn)
        && m_next.cache.is_some()
    {
        let pf_bytes = n * e_cnt * 4;
        if let Some(dst) = pf_host.host_mut(0, pf_bytes) {
            unsafe {
                c.launch(
                    f.fmv,
                    (e_cnt.div_ceil(8) as u32, n as u32),
                    256,
                    0,
                    kargs!(m_next.gate.ptr, e_i, dim_i, d.sc_x.ptr, pf_lg.ptr, one_f, n_i),
                )?;
                get_async(dst, pf_lg.ptr, c.stream)?;
            }
            pf_target = Some(target_li);
        }
    }
    let cpu_staged = if run_cpu_dec {
        enqueue_cpu_overflow_inputs(c, ln, cfg, n)?
    } else {
        false
    };
    Ok(OvMoeState {
        cpu_staged,
        run_cpu_dec,
        gpu_runs_host,
        has_peers,
        bpj_w1,
        bpj_w2,
        kd_use,
        pf_target,
        asked: false,
    })
}

/// Queue zero-shot lookahead prefetches (`W_gate[target_li] @ sc_x[li] + bias[target_li]`)
/// into `AsyncPromoter` using the scores already copied onto pinned `pf_host` alongside `ev_cpu`.
fn enqueue_lookahead_prefetch(
    c: &Ctx,
    d: &Dev,
    target_li: usize,
    m_next: &MoeD,
    m_cpu_next: &crate::nemochonk::MoeLayer,
    cfg: &Cfg,
    n: usize,
) -> Res<()> {
    let (Some(promoter), Some(pf_host), Some(cache_mtx)) = (&d.promoter, &d.pf_host, &m_next.cache) else {
        return Ok(());
    };
    let e_cnt = cfg.num_experts;
    let pf_bytes = n * e_cnt * 4;
    let Some(raw) = pf_host.host_read(0, pf_bytes) else {
        return Ok(());
    };
    let logits = unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<f32>(), n * e_cnt) };
    let mut best_scores = vec![f32::NEG_INFINITY; e_cnt];
    for r in 0..n {
        let row = &logits[r * e_cnt..(r + 1) * e_cnt];
        for (e, bs) in best_scores.iter_mut().enumerate() {
            let bias = m_cpu_next.router_biases.get(e).copied().unwrap_or(0.0);
            let s = row[e] + bias;
            if s > *bs {
                *bs = s;
            }
        }
    }
    let m_top = (prefetch_m() + 6 * n.saturating_sub(1)).min(32).min(e_cnt);
    let mut order: Vec<usize> = (0..e_cnt).collect();
    let mid = m_top.saturating_sub(1);
    order.select_nth_unstable_by(mid, |&a, &b| best_scores[b].total_cmp(&best_scores[a]));
    order.truncate(m_top);
    order.sort_unstable_by(|&a, &b| best_scores[b].total_cmp(&best_scores[a]));

    let pf_q = prefetch_q();
    let max_pf = prefetch_max();
    let mut cache = cache_mtx.lock().unwrap();
    if cache.slots.is_empty() {
        return Ok(());
    }
    let tick = cache.tick;
    let mut queued = 0usize;

    for &new_e in &order {
        if queued >= max_pf {
            break;
        }
        if new_e >= cache.homes.len()
            || cache.exp_to_slot[new_e].is_some()
            || cache.inflight_exps[new_e]
        {
            continue;
        }
        let [ew1, ew2] = &m_cpu_next.experts[new_e];
        if !in_background(&m_cpu_next.experts[new_e]) {
            continue;
        }
        let free_slot = cache
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                s.resident.is_none() && !s.promoting && s.bytes >= cache.need[new_e] && promoter.can_accept(s.card, pf_q)
            })
            .min_by_key(|(_, s)| (s.bytes, promoter.inflight_of(s.card)))
            .map(|(i, _)| (i, false));
        let pick = free_slot.or_else(|| {
            cache
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| {
                    !s.promoting
                        && !cache.stays(s)
                        && s.bytes >= cache.need[new_e]
                        && s.last_used + 4 <= tick
                        && promoter.can_accept(s.card, pf_q)
                        && s.resident.is_some_and(|re| {
                            !order.contains(&re)
                                && (s.prefetched_unused
                                    || cache.freq[re] <= 1
                                    || tick.saturating_sub(s.last_used) >= 8)
                        })
                })
                .min_by_key(|(_, s)| {
                    let re = s.resident.unwrap();
                    (
                        promoter.inflight_of(s.card),
                        !s.prefetched_unused,
                        cache.freq[re],
                        s.bytes,
                        s.last_used,
                    )
                })
                .map(|(i, _)| (i, true))
        });
        let Some((sidx, is_evict)) = pick else {
            break;
        };
        let card = cache.slots[sidx].card;
        let hj = std::mem::size_of::<HyJob>();
        let (prev_opt, wait_ev) = if is_evict {
            let prev = cache.slots[sidx].resident.unwrap();
            let ev = {
                let _guard = if card > 0 {
                    Some(super::super::CardGuard::enter(d.remotes[card - 1].c))
                } else {
                    None
                };
                let stream = if card == 0 { c.stream } else { d.remotes[card - 1].c.stream };
                let (w1p, w2p) = if card == 0 {
                    (m_next.w1_tab.ptr, m_next.w2_tab.ptr)
                } else {
                    let rl = d.remotes[card - 1].layers[target_li].as_ref().unwrap();
                    (rl.w1_tab.ptr, rl.w2_tab.ptr)
                };
                unsafe {
                    cu::memset_d8_async(w1p + (prev * hj) as u64, 0, hj, stream).map_err(derr)?;
                    cu::memset_d8_async(w2p + (prev * hj) as u64, 0, hj, stream).map_err(derr)?;
                }
                record_evict_event(stream)?
            };
            cache.homes[prev] = ExpHome::CpuPool;
            cache.exp_to_slot[prev] = None;
            cache.slots[sidx].resident = None;
            (Some(prev), Some(ev))
        } else {
            cache.free_count -= 1;
            (None, None)
        };
        cache.slots[sidx].promoting = true;
        cache.slots[sidx].prefetched_unused = false;
        cache.inflight_exps[new_e] = true;
        let task = PromoTask::new(target_li, sidx, new_e, &cache.slots[sidx], [ew1, ew2], cfg, true, wait_ev);
        if !promoter.enqueue(task) {
            let _guard = if wait_ev.is_some() && card > 0 {
                Some(super::super::CardGuard::enter(d.remotes[card - 1].c))
            } else {
                None
            };
            destroy_event(wait_ev);
            cache.slots[sidx].promoting = false;
            cache.inflight_exps[new_e] = false;
            if prev_opt.is_none() {
                cache.free_count += 1;
            }
        } else {
            queued += 1;
            PREFETCH_SENT.fetch_add(1, Ordering::Relaxed);
        }
    }
    Ok(())
}

/// What a card's experts read and write for the rows of a small batch.
struct GroupedRows<'a> {
    act: [&'a Buf; 2],
    pos: &'a Buf,
    src: &'a Buf,
    xg: &'a [Buf; 2],
    qp: &'a [Buf; 2],
    y2: &'a Buf,
}

/// The experts on one card for a batch of 2..=`NMAX` rows: the picks grouped by expert (up to `rmax` rows a
/// job), their rows gathered, then both matrices (`w1 -> clamped_relu2 -> w2`).
#[allow(clippy::too_many_arguments)]
unsafe fn launch_grouped_experts(
    c: &Ctx,
    hfx: &HFuncs,
    fx: &Fx,
    cfg: &Cfg,
    n: usize,
    kd: (Option<usize>, Option<usize>),
    pidx: u64,
    tabs: (u64, u64),
    lat_f: u64,
    b: &GroupedRows,
) -> Res<()> {
    let nk = n * cfg.top_k;
    let (lat_dim, exp_dim) = (cfg.latent_dim, cfg.exp_hidden_dim);
    let (nk_i, lat_i, exp_i) = (nk as i32, lat_dim as i32, exp_dim as i32);
    let group = |rmax: usize, qsc: u64, bpj1: usize, bpj2: usize| unsafe {
        c.launch(
            fx.moe_group_relu2,
            (1, 1),
            nk.next_multiple_of(32).min(1024) as u32,
            0,
            kargs!(
                pidx,
                nk_i,
                cfg.top_k as i32,
                cfg.num_experts as i32,
                rmax as i32,
                nk_i,
                tabs.0,
                tabs.1,
                b.act[0].ptr,
                b.act[1].ptr,
                b.pos.ptr,
                b.src.ptr,
                b.qp[0].ptr,
                b.qp[1].ptr,
                b.y2.ptr,
                qsc,
                lat_i,
                exp_i,
                bpj1 as i32,
                bpj2 as i32,
                cfg.clamp_scale
            ),
        )
    };
    let volta = wmma_on() && c.is_volta() && kd == (Some(0), Some(0));
    if volta && exp_dim % 32 == 0 {
        debug_assert!(n <= 16); // four source token ids packed in each W1 job
        // For Volta the group kernel stores a local job count in src[0].
        // Up to 4 W1 and 8 W2 jobs at a time (896 and 768 blocks for 7168 x
        // 1536); a skewed routing takes more passes without a host round trip.
        let (xsc, qsc) = (b.xg[1].ptr + (nk * lat_dim * 2) as u64, b.qp[1].ptr + (nk * exp_dim * 2) as u64);
        let (bpj1, bpj2) = (exp_dim / 32, lat_dim.div_ceil(16));
        let rmax = 4i32;
        unsafe {
            group(4, qsc, bpj1, bpj2)?;
            c.launch(
                fx.moe_gather_h2,
                ((n * lat_dim / 32).div_ceil(8) as u32, 1),
                256,
                0,
                kargs!(lat_f, b.xg[0].ptr, b.xg[1].ptr, xsc, n as i32, lat_i),
            )?;
            c.launch(
                fx.q4_wmma[0],
                (bpj1 as u32, nk.min(4) as u32),
                128,
                0,
                kargs!(b.act[0].ptr, b.src.ptr, b.xg[0].ptr, b.xg[1].ptr, xsc, lat_i, rmax, lat_i),
            )?;
            return c.launch(
                fx.q4_wmma[1],
                (bpj2 as u32, nk.min(8) as u32),
                128,
                0,
                kargs!(b.act[1].ptr, b.src.ptr, b.qp[0].ptr, b.qp[1].ptr, qsc, exp_i, rmax, exp_i),
            );
        }
    }
    let rmax = if n <= 4 { 4 } else if n <= 8 { 8 } else { 16 };
    let nt = nt_of(n);
    let (bpj1, bpj2) = (exp_dim.div_ceil(16), lat_dim.div_ceil(16));
    let pick = |kd: Option<usize>, rows: usize| {
        let k16 = moe_k16(rows);
        (kd.map_or(hfx.mmp[nt][0][k16], |kd| hfx.mmpk[nt][0][k16][kd]), 32 * if k16 == 1 { 16 } else { 8 })
    };
    let ((f1, t1), (f2, t2)) = (pick(kd.0, exp_dim), pick(kd.1, lat_dim));
    let rmax_i = rmax as i32;
    unsafe {
        group(rmax, 0, bpj1, bpj2)?;
        c.launch(
            fx.moe_gather_planes,
            ((nk * lat_dim).div_ceil(256) as u32, 1),
            256,
            0,
            kargs!(lat_f, b.src.ptr, b.xg[0].ptr, b.xg[1].ptr, nk_i, lat_i),
        )?;
        c.launch(
            f1,
            ((nk * bpj1) as u32, 1),
            t1 as u32,
            0,
            kargs!(b.act[0].ptr, nk_i, b.xg[0].ptr, b.xg[1].ptr, b.xg[1].ptr, lat_i, rmax_i, lat_i),
        )?;
        c.launch(
            f2,
            ((nk * bpj2) as u32, 1),
            t2 as u32,
            0,
            kargs!(b.act[1].ptr, nk_i, b.qp[0].ptr, b.qp[1].ptr, b.qp[1].ptr, exp_i, rmax_i, exp_i),
        )
    }
}

/// Dispatch decode MoE experts across peer GPUs asynchronously; restores primary context via RAII.
#[allow(clippy::too_many_arguments)]
unsafe fn launch_peer_moe_decode(
    c: &Ctx,
    d: &Dev,
    ln: &Lane,
    li: usize,
    cfg: &Cfg,
    n: usize,
    bpj_w1: i32,
    bpj_w2: i32,
) -> Res<()> {
    let top_k = cfg.top_k;
    let e_cnt = cfg.num_experts;
    let lat_dim = cfg.latent_dim;
    let exp_dim = cfg.exp_hidden_dim;
    let nk = n * top_k;
    let (n_i, k_i, e_i, lat_i, exp_i) = (
        n as i32,
        top_k as i32,
        e_cnt as i32,
        lat_dim as i32,
        exp_dim as i32,
    );
    let k16_1 = moe_k16(exp_dim);
    let ks1 = if k16_1 == 1 { 16 } else { 8 };
    let k16_2 = moe_k16(lat_dim);
    let ks2 = if k16_2 == 1 { 16 } else { 8 };
    let one_i = 1i32;
    let zc = p2p_zerocopy();
    let _restore = RestorePrimary(c);
    for rm in &d.remotes {
        let Some(rl) = &rm.layers[li] else { continue };
        rm.c.current()?;
        rm.c.wait_event(d.ev_route)?;
        if n == 1 {
            let (pidx_ptr, lp0, lp1) = if zc {
                (ln.pidx, ln.lat_p[0], ln.lat_p[1])
            } else {
                rm.c.copy_from(rm.lat_p[0].ptr, c, ln.lat_p[0], n * lat_dim * 2)?;
                rm.c.copy_from(rm.lat_p[1].ptr, c, ln.lat_p[1], n * lat_dim * 2)?;
                rm.c.copy_from(rm.pidx.ptr, c, ln.pidx, nk * 4)?;
                (rm.pidx.ptr, rm.lat_p[0].ptr, rm.lat_p[1].ptr)
            };
            unsafe {
                rm.c.launch(
                    rm.fx.remote_decode_jobs,
                    (n as u32, 1),
                    32,
                    0,
                    kargs!(
                        pidx_ptr,
                        rl.w1_tab.ptr,
                        rl.w2_tab.ptr,
                        rm.w1_act.ptr,
                        rm.w2_act.ptr,
                        rm.qp[0].ptr,
                        rm.qp[1].ptr,
                        ln.y2.ptr,
                        n_i,
                        k_i,
                        lat_i,
                        exp_i,
                        bpj_w1,
                        bpj_w2,
                        cfg.clamp_scale
                    ),
                )?;
                let f1_r = match rl.kd.0 {
                    Some(kd) if kd < 2 && exp_pf() => rm.hfx.mmpkp[k16_1][kd],
                    Some(kd) => rm.hfx.mmpk[0][0][k16_1][kd],
                    None => rm.hfx.mmp[0][0][k16_1],
                };
                rm.c.launch(
                    f1_r,
                    ((nk * bpj_w1 as usize) as u32, 1),
                    (32 * ks1) as u32,
                    0,
                    kargs!(
                        rm.w1_act.ptr,
                        nk as i32,
                        lp0,
                        lp1,
                        lp1,
                        lat_i,
                        one_i,
                        lat_i
                    ),
                )?;
                let f2_r = match rl.kd.1 {
                    Some(kd) if kd < 2 && exp_pf() => rm.hfx.mmpkp[k16_2][kd],
                    Some(kd) => rm.hfx.mmpk[0][0][k16_2][kd],
                    None => rm.hfx.mmp[0][0][k16_2],
                };
                rm.c.launch(
                    f2_r,
                    ((nk * bpj_w2 as usize) as u32, 1),
                    (32 * ks2) as u32,
                    0,
                    kargs!(
                        rm.w2_act.ptr,
                        nk as i32,
                        rm.qp[0].ptr,
                        rm.qp[1].ptr,
                        rm.qp[1].ptr,
                        exp_i,
                        one_i,
                        exp_i
                    ),
                )?;
                rm.c.record_event(rm.ev_lane[ln.id][0])?;
            }
        } else {
            let (pidx_ptr, lat_f_ptr) = if zc {
                (ln.pidx, ln.lat_f)
            } else {
                rm.c.copy_from(rm.pidx.ptr, c, ln.pidx, nk * 4)?;
                rm.c.copy_from(rm.dec_lat_f.ptr, c, ln.lat_f, n * lat_dim * 4)?;
                (rm.pidx.ptr, rm.dec_lat_f.ptr)
            };
            unsafe {
                launch_grouped_experts(
                    rm.c,
                    &rm.hfx,
                    &rm.fx,
                    cfg,
                    n,
                    rl.kd,
                    pidx_ptr,
                    (rl.w1_tab.ptr, rl.w2_tab.ptr),
                    lat_f_ptr,
                    &GroupedRows {
                        act: [&rm.w1_act, &rm.w2_act],
                        pos: &rm.dec_pos,
                        src: &rm.dec_src,
                        xg: &rm.dec_xg,
                        qp: &rm.qp,
                        y2: ln.y2,
                    },
                )?;
                rm.c.record_event(rm.ev_lane[ln.id][0])?;
            }
        }
    }
    Ok(())
}

/// Launch primary GPU routed MoE decode (`w1 -> clamped_relu2 -> w2`), grouped for `n > 1`.
unsafe fn launch_primary_moe_decode(
    c: &Ctx,
    d: &Dev,
    ln: &Lane,
    m: &MoeD,
    cfg: &Cfg,
    n: usize,
    ov: &OvMoeState,
) -> Res<()> {
    let hfx = &d.hfx;
    let nk = n * cfg.top_k;
    let lat_dim = cfg.latent_dim;
    let exp_dim = cfg.exp_hidden_dim;
    let (lat_i, exp_i, one_i) = (lat_dim as i32, exp_dim as i32, 1i32);
    let k16_1 = moe_k16(exp_dim);
    let ks1 = if k16_1 == 1 { 16 } else { 8 };
    let k16_2 = moe_k16(lat_dim);
    let ks2 = if k16_2 == 1 { 16 } else { 8 };
    if n == 1 {
        let f1 = match ov.kd_use.0 {
            Some(kd) if kd < 2 && exp_pf() => hfx.mmpkp[k16_1][kd],
            Some(kd) => hfx.mmpk[0][0][k16_1][kd],
            None => hfx.mmp[0][0][k16_1],
        };
        let f2 = match ov.kd_use.1 {
            Some(kd) if kd < 2 && exp_pf() => hfx.mmpkp[k16_2][kd],
            Some(kd) => hfx.mmpk[0][0][k16_2][kd],
            None => hfx.mmp[0][0][k16_2],
        };
        unsafe {
            c.launch(
                f1,
                ((nk * ov.bpj_w1 as usize) as u32, 1),
                (32 * ks1) as u32,
                0,
                kargs!(
                    d.w1_act.ptr,
                    nk as i32,
                    ln.lat_p[0],
                    ln.lat_p[1],
                    ln.lat_p[1],
                    lat_i,
                    one_i,
                    lat_i
                ),
            )?;
            c.launch(
                f2,
                ((nk * ov.bpj_w2 as usize) as u32, 1),
                (32 * ks2) as u32,
                0,
                kargs!(
                    d.w2_act.ptr,
                    nk as i32,
                    d.qp[0].ptr,
                    d.qp[1].ptr,
                    d.qp[1].ptr,
                    exp_i,
                    one_i,
                    exp_i
                ),
            )?;
        }
        return Ok(());
    }
    let (w1_tab_ptr, w2_tab_ptr) = if ov.gpu_runs_host || !m.has_host_arena {
        (m.w1_tab.ptr, m.w2_tab.ptr)
    } else {
        (m.w1_tab_dev.ptr, m.w2_tab_dev.ptr)
    };
    unsafe {
        launch_grouped_experts(
            c,
            &d.hfx,
            &d.fx,
            cfg,
            n,
            ov.kd_use,
            ln.pidx,
            (w1_tab_ptr, w2_tab_ptr),
            ln.lat_f,
            &GroupedRows {
                act: [&d.w1_act, &d.w2_act],
                pos: ln.dec_pos,
                src: &d.dec_src,
                xg: &d.dec_xg,
                qp: &d.qp,
                y2: ln.y2,
            },
        )?;
    }
    Ok(())
}

/// The rows a shared expert on the other cards reads are complete at this point of the first card's stream.
fn mark_shared_input(c: &Ctx, d: &Dev, ln: &Lane, li: usize, m: &MoeD) -> Res<()> {
    match ln.shared(li, m) {
        SharedD::Whole { .. } => Ok(()),
        SharedD::Split(_) => c.record_event(d.ev_tp),
    }
}

/// The first card needs the lane's `sh_out` from here on.
fn wait_shared(c: &Ctx, d: &Dev, ln: &Lane, li: usize, m: &MoeD) -> Res<()> {
    if let SharedD::Split(s) = ln.shared(li, m) {
        for sh in &s[1].shards {
            c.wait_event(d.remotes[sh.card - 1].ev_lane[ln.id][2])?;
        }
    }
    Ok(())
}

/// Launch shared MoE decode path (`shared0 [fused 0x8000 relu2] -> shared1`) into the lane's `sh_out`: on the first card,
/// or after `mark_shared_input` on the others, for `wait_shared` to collect.
unsafe fn launch_shared_decode(
    c: &Ctx,
    d: &Dev,
    ln: &Lane,
    li: usize,
    m: &MoeD,
    cfg: &Cfg,
    x_planes: &Planes,
    n: usize,
) -> Res<()> {
    let (dim, exp_dim) = (cfg.dim, cfg.exp_hidden_dim);
    let sh_pl = Planes { p0: ln.sh_p[0], p1: ln.sh_p[1], p2: ln.sh_p[1], stride: exp_dim };
    match ln.shared(li, m) {
        SharedD::Whole { s0, s1, .. } => unsafe {
            run_mmaset_nc(c, &d.hfx, &d.fx, s0, x_planes, dim, n)?;
            run_mmaset_nc(c, &d.hfx, &d.fx, s1, &sh_pl, exp_dim, n)?;
        },
        SharedD::Split(s) => {
            let _restore = RestorePrimary(c);
            for (stage, (planes, cols)) in [(x_planes, dim), (&sh_pl, exp_dim)].into_iter().enumerate() {
                for sh in &s[stage].shards {
                    let rm = &d.remotes[sh.card - 1];
                    rm.c.current()?;
                    if stage == 0 {
                        rm.c.wait_event(d.ev_tp)?;
                    } else {
                        // every row of the second matrix reads the whole of the first one's output
                        for o in s[0].shards.iter().filter(|o| o.card != sh.card) {
                            rm.c.wait_event(d.remotes[o.card - 1].ev_lane[ln.id][1])?;
                        }
                    }
                    unsafe { run_mmaset_nc(rm.c, &rm.hfx, &rm.fx, &sh.set, planes, cols, n)? };
                    rm.c.record_event(rm.ev_lane[ln.id][1 + stage])?;
                }
            }
        }
    }
    Ok(())
}

/// The shared expert of a long prompt's rows, into `d.sh_out`.
unsafe fn run_shared_big(c: &Ctx, d: &Dev, m: &MoeD, cfg: &Cfg, b: &Big, n: usize) -> Res<()> {
    let (dim, exp_dim, nul) = (cfg.dim, cfg.exp_hidden_dim, 0u64);
    unsafe {
        match &m.shared {
            SharedD::Whole { mats, .. } => wmul(c, &d.hfx, b, &mats[0], b.x16.ptr, d.sh_h.ptr, n)?,
            SharedD::Split(s) => s[0].run_big(c, &d.hfx, b, &d.remotes, d.ev_tp, b.x16.ptr, dim, n)?,
        }
        let tot = (n * exp_dim) as u64;
        c.launch(
            d.fx.clamped_relu2,
            (tot.div_ceil(256) as u32, 1),
            256,
            0,
            kargs!(d.sh_h.ptr, cfg.clamp_scale, nul, nul, nul, b.m16.ptr, tot),
        )?;
        match &m.shared {
            SharedD::Whole { mats, .. } => wmul(c, &d.hfx, b, &mats[1], b.m16.ptr, d.sh_out.ptr, n),
            SharedD::Split(s) => s[1].run_big(c, &d.hfx, b, &d.remotes, d.ev_tp, b.m16.ptr, exp_dim, n),
        }
    }
}

/// What the rows of a lane chose in a layer.
struct Picked {
    /// Some of it is with the host.
    host: bool,
    len: usize,
    picks: [i32; 10 * NMAX],
}

impl Default for Picked {
    fn default() -> Self {
        Self { host: false, len: 0, picks: [0; 10 * NMAX] }
    }
}

/// Waits for the choice of a layer's experts ([`launch_moe_route_decode`]) and for the rows the host needs with it.
#[allow(clippy::too_many_arguments)]
fn take_picks(
    c: &Ctx,
    ln: &Lane,
    li: usize,
    m: &MoeD,
    cfg: &Cfg,
    n: usize,
    cpu_staged: bool,
    gpu_runs_host: bool,
) -> Res<Picked> {
    let top_k = cfg.top_k;
    let mut out = Picked::default();
    let mut scr = ln.scr.lock().unwrap();
    let snap = std::mem::take(&mut scr.homes_snap);
    let homes: &[ExpHome] = if m.cache.is_some() { &snap } else { &m.homes };
    let t_wait = std::time::Instant::now();
    if n == 1 {
        let mut one = [0i32; 32];
        let need_picks = (prof() || m.cache.is_some()) && top_k <= one.len();
        (out.host, out.len) = finish_cpu_overflow_decode(c, ln, cfg, cpu_staged, homes, gpu_runs_host, &mut scr, &mut one, need_picks)?;
        out.picks[..out.len].copy_from_slice(&one[..out.len]);
    } else {
        finish_cpu_overflow_inputs(c, ln, cfg, n, cpu_staged, &mut scr)?;
        if m.cache.is_some() {
            out.len = (n * top_k).min(out.picks.len());
            out.picks[..out.len].copy_from_slice(&scr.pidx[..out.len]);
        }
        let is_cpu = |h: ExpHome| h == ExpHome::CpuPool || !gpu_runs_host && h == ExpHome::HostArena;
        out.host = scr.pidx[..n * top_k].iter().any(|&p| homes.get(p as usize).is_some_and(|&h| is_cpu(h)));
    }
    stat_ns(0, t_wait);
    if stat_on() {
        let off = |p: i32| (p as usize) < homes.len() && matches!(homes[p as usize], ExpHome::HostArena | ExpHome::CpuPool);
        let picks = &scr.pidx[..n * top_k];
        let mut cold: Vec<i32> = picks.iter().copied().filter(|&p| off(p)).collect();
        stat_n(2, picks.len());
        stat_n(3, cold.len());
        stat_n(5, usize::from(!cold.is_empty()));
        cold.sort_unstable();
        cold.dedup();
        stat_n(4, cold.len());
        // the card with the most of the layer's experts
        let mut by_card = [0usize; 9];
        for (_, &p) in picks.iter().enumerate().filter(|(i, p)| !picks[..*i].contains(p)) {
            match homes.get(p as usize) {
                Some(ExpHome::PrimaryVram) => by_card[0] += 1,
                Some(ExpHome::Peer(k)) => by_card[(k + 1).min(8)] += 1,
                _ => {}
            }
        }
        stat_n(7, by_card.into_iter().max().unwrap_or(0));
    }
    if n == 1 && prof() && out.len > 0 {
        record_router_skew(li, &out.picks[..out.len], homes);
    }
    scr.homes_snap = snap;
    Ok(out)
}

/// The host's experts of [`Picked`], their sums into the lane's scratch. `false`: there were none.
fn host_sums(d: &Dev, scr: &Mutex<CpuOverflowScratch>, m: &MoeD, m_cpu: &crate::nemochonk::MoeLayer, cfg: &Cfg, n: usize, gpu_runs_host: bool) -> bool {
    let t_host = std::time::Instant::now();
    let mut scr = scr.lock().unwrap();
    let snap = std::mem::take(&mut scr.homes_snap);
    let homes: &[ExpHome] = if m.cache.is_some() { &snap } else { &m.homes };
    movers::free(true);
    let worked = eval_cpu_overflow_moe(&d.model, d.file.as_ref(), m_cpu, homes, gpu_runs_host, cfg, n, &mut scr);
    movers::free(false);
    scr.homes_snap = snap;
    stat_ns(2, t_host);
    worked
}

/// What the rows of a lane chose in a layer, and whether the host's experts among it have left sums: from the host's thread,
/// or worked out here.
#[allow(clippy::too_many_arguments)]
fn host_part(
    c: &Ctx,
    d: &Dev,
    ln: &Lane,
    li: usize,
    m: &MoeD,
    m_cpu: &crate::nemochonk::MoeLayer,
    layers_cpu: &[Layer],
    cfg: &Cfg,
    n: usize,
    ov: &OvMoeState,
) -> Res<(Picked, bool)> {
    if let Some(host) = d.host.as_ref().filter(|_| ov.asked) {
        return host.said(ln.id);
    }
    if !ov.run_cpu_dec {
        return Ok((Picked::default(), false));
    }
    let p = take_picks(c, ln, li, m, cfg, n, ov.cpu_staged, ov.gpu_runs_host)?;
    if let Some(target_li) = ov.pf_target
        && let (Some(ld_next), Some(lc_next)) = (d.layers.get(target_li), layers_cpu.get(target_li))
        && let (FfnD::Moe(m_next), FfnBlock::Moe(m_cpu_next)) = (&ld_next.ffn, &lc_next.ffn)
    {
        enqueue_lookahead_prefetch(c, d, target_li, m_next, m_cpu_next, cfg, n)?;
    }
    let summed = p.host && host_sums(d, ln.scr, m, m_cpu, cfg, n, ov.gpu_runs_host);
    Ok((p, summed))
}

/// The experts' sums of a layer, the cards' and (`summed`) the host's, through the norm and the way up into `d.ffn_out`.
#[allow(clippy::too_many_arguments)]
unsafe fn combine(c: &Ctx, d: &Dev, ln: &Lane, li: usize, m: &MoeD, cfg: &Cfg, n: usize, ov: &OvMoeState, summed: bool) -> Res<()> {
    let lat_dim = cfg.latent_dim;
    let (n_i, k_i, lat_i) = (n as i32, cfg.top_k as i32, lat_dim as i32);
    let eps = cfg.eps as f32;
    let nul = 0u64;
    let mut extra_ptr = nul;
    if summed {
        let t_push = std::time::Instant::now();
        extra_ptr = push_extra_acc(c, ln, cfg, n, &ln.scr.lock().unwrap().extra)?;
        stat_ns(3, t_push);
    }
    if ov.has_peers {
        for rm in &d.remotes {
            if rm.layers[li].is_some() {
                c.wait_event(rm.ev_lane[ln.id][0])?;
            }
        }
    }
    let pos_ptr = if n > 1 { ln.dec_pos.ptr } else { nul };
    unsafe {
        c.launch(
            d.fx.moe_combine_norm,
            (n as u32, 1),
            256,
            0,
            kargs!(
                ln.y2.ptr,
                pos_ptr,
                ln.pwt,
                extra_ptr,
                m.norm.ptr,
                eps,
                d.acc_norm.ptr,
                d.acc_p[0].ptr,
                d.acc_p[1].ptr,
                nul,
                n_i,
                k_i,
                lat_i
            ),
        )?;
        let acc_pl = Planes { p0: d.acc_p[0].ptr, p1: d.acc_p[1].ptr, p2: d.acc_p[1].ptr, stride: lat_dim };
        run_mmaset_nc(c, &d.hfx, &d.fx, &m.up, &acc_pl, lat_dim, n)
    }
}

/// Counts what a step has picked in a layer, and moves experts by it.
#[allow(clippy::too_many_arguments)]
fn count_picks(
    c: &Ctx,
    d: &Dev,
    li: usize,
    m: &MoeD,
    m_cpu: &crate::nemochonk::MoeLayer,
    layers_cpu: &[Layer],
    cfg: &Cfg,
    picks: &[i32],
    n: usize,
) -> Res<()> {
    let t_cache = std::time::Instant::now();
    if let Some(cache_mtx) = &m.cache
        && !picks.is_empty()
    {
        // an expert without a background upload is copied to its card within the step
        let beside = |p: &i32| m_cpu.experts.get(*p as usize).is_none_or(in_background);
        let kept = match &d.keeper {
            Some(k) if picks.iter().all(beside) => k.send(c, d, li, m_cpu, layers_cpu, cfg, picks, n),
            _ => false,
        };
        if !kept {
            update_cache_decode(c, d, li, m, m_cpu, layers_cpu, cfg, picks, n, cache_mtx)?;
        }
    }
    stat_ns(4, t_cache);
    Ok(())
}

/// The rest of a layer's routed experts after their launches: the host's, the sums, the count.
#[allow(clippy::too_many_arguments)]
unsafe fn finish_moe_cpu_and_combine_decode(
    c: &Ctx,
    d: &Dev,
    ln: &Lane,
    li: usize,
    m: &MoeD,
    m_cpu: &crate::nemochonk::MoeLayer,
    layers_cpu: &[Layer],
    cfg: &Cfg,
    n: usize,
    ov: &OvMoeState,
) -> Res<()> {
    let (p, summed) = host_part(c, d, ln, li, m, m_cpu, layers_cpu, cfg, n, ov)?;
    unsafe { combine(c, d, ln, li, m, cfg, n, ov, summed)? };
    count_picks(c, d, li, m, m_cpu, layers_cpu, cfg, &p.picks[..p.len], n)
}

/// The choice of a layer's experts ahead of its mixer's projection, so that
/// the host's share of them has the projection's time too. `CMF_NC_ROUTE_FIRST=0`: after it.
fn route_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_ROUTE_FIRST").as_deref() != Ok("0"))
}

/// Choose the experts of a shortcut-MoE layer and send the choice to the
/// host: the layer's mixer takes no part in it. The host's thread begins
/// with its share as soon as the choice is there.
#[allow(clippy::too_many_arguments)]
fn start_route(
    c: &Ctx,
    d: &Dev,
    ln: &Lane,
    li: usize,
    ffn: &FfnD,
    ffn_cpu: &FfnBlock,
    cfg: &Cfg,
    sc_planes: &Planes,
    n: usize,
    is_big: bool,
    tp: &mut std::time::Instant,
) -> Res<Option<OvMoeState>> {
    if !is_big
        && moe_overlap_on()
        && let FfnD::Moe(m) = ffn
    {
        if d.promoter.is_some() && (prefetch_on() || cache_policy_heat()) {
            drain_ready_promos(c, d)?;
        }
        // SAFETY: the buffers of `d` outlive the stream's work; the route
        // writes none that a mixer reads or writes.
        let mut ov = unsafe { launch_moe_route_decode(c, d, ln, li, m, cfg, sc_planes, n)? };
        if let (Some(host), FfnBlock::Moe(m_cpu), true, true, None) = (&d.host, ffn_cpu, ov.run_cpu_dec, ov.cpu_staged, ov.pf_target) {
            host.ask(lanes::Job { lane: ln.id, c, d, ln: (&raw const *ln).cast(), li, m: &**m, m_cpu, cfg, n, gpu_runs_host: ov.gpu_runs_host })?;
            ov.asked = true;
        }
        st(c, 5, is_big, tp)?;
        return Ok(Some(ov));
    }
    Ok(None)
}

/// The other cards' share of the chosen experts: after their parts of the
/// mixer's projection, which the first card waits for.
#[allow(clippy::too_many_arguments)]
fn start_peer_experts(
    c: &Ctx,
    d: &Dev,
    ln: &Lane,
    li: usize,
    cfg: &Cfg,
    n: usize,
    ov: Option<&OvMoeState>,
    is_big: bool,
    tp: &mut std::time::Instant,
) -> Res<()> {
    if let Some(ov) = ov.filter(|ov| ov.has_peers) {
        // SAFETY: as `start_route`; the cards wait for the route's event.
        unsafe { launch_peer_moe_decode(c, d, ln, li, cfg, n, ov.bpj_w1, ov.bpj_w2)? };
        st(c, 5, is_big, tp)?;
    }
    Ok(())
}

/// The rows of a pass.
fn rows_of(segs: &[Seg]) -> usize {
    segs.last().map_or(0, |s| s.row + s.n)
}

/// `[pos, n]` of every segment, as the kernels read them.
fn put_segs(c: &Ctx, d: &Dev, segs: &[Seg]) -> Res<()> {
    let cr: Vec<i32> = segs.iter().flat_map(|s| [s.pos as i32, s.n as i32]).collect();
    if cr.len() * 4 > d.cr.bytes {
        return Err(format!("{} conversations in one pass", segs.len()));
    }
    // SAFETY: the driver has taken a copy of so few numbers when the call returns.
    unsafe { cu::memcpy_htod_async(d.cr.ptr, &cr, c.stream).map_err(derr) }
}

/// `what` (and `extra`) of a layer's block into the residual streams of a lane.
#[allow(clippy::too_many_arguments)]
unsafe fn write_back(c: &Ctx, d: &Dev, ln: &Lane, cfg: &Cfg, n: usize, what: u64, extra: u64, wr: &WideD) -> Res<()> {
    let (dim, nr) = (cfg.dim, cfg.num_residuals);
    let wt = (n * nr * if dim & 3 == 0 { dim >> 2 } else { dim }) as u64;
    let (n_i, dim_i, nr_i) = (n as i32, dim as i32, nr as i32);
    unsafe {
        c.launch(
            d.fx.wide_write,
            (wt.div_ceil(256) as u32, 1),
            256,
            0,
            kargs!(ln.streams, what, extra, wr.write.ptr, wr.ret.ptr, cfg.max_forget, n_i, dim_i, nr_i),
        )
    }
}

/// The rows of `segs` through the model: the matrices, the experts and the head for all of them together, what depends on a
/// conversation for each by itself. `grid`: attention for so many positions, whatever the position is (a recorded step).
/// Begins at layer `from`. A lane of [`lanes::take_turns`] stops where its rows wait for the host, `Some` with the layer.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_lines)]
unsafe fn go(
    c: &Ctx,
    d: &Dev,
    ln: &Lane,
    layers_cpu: &[Layer],
    cfg: &Cfg,
    segs: &[Seg],
    grid: Option<usize>,
    record_tape: bool,
    from: usize,
    tp: &mut std::time::Instant,
) -> Res<Option<(usize, OvMoeState)>> {
    let f = &d.fx;
    let hfx = &d.hfx;
    let n = rows_of(segs);
    let big = d.big.as_ref().filter(|_| n > NMAX);
    let is_big = big.is_some();

    let dim = cfg.dim;
    let nr = cfg.num_residuals;
    let eps = cfg.eps as f32;
    let ix_eps = cfg.ix_eps as f32;
    let (n_i, dim_i, nr_i) = (n as i32, dim as i32, nr as i32);
    let cap_i = d.score_stride(n);
    let nul = 0u64;

    if from == 0 {
        let init_tot = (n * nr * dim) as u64;
        let emb = d.emb.ptr + (ln.row * dim * 4) as u64;
        unsafe { c.launch(f.wide_init, (init_tot.div_ceil(256) as u32, 1), 256, 0, kargs!(emb, ln.streams, n_i, dim_i, nr_i))? };
        st(c, 0, is_big, tp)?;
    }

    for (li, (l, l_cpu)) in d.layers.iter().zip(layers_cpu).enumerate().skip(from) {
        let (xp0, xp1, xf16) = if is_big {
            (0u64, 0u64, big.unwrap().x16.ptr)
        } else {
            (ln.xp[0], ln.xp[1], 0u64)
        };
        let x_planes = Planes { p0: ln.xp[0], p1: ln.xp[1], p2: ln.xp[1], stride: dim };
        let sc_planes = Planes { p0: d.sc_xp[0].ptr, p1: d.sc_xp[1].ptr, p2: d.sc_xp[1].ptr, stride: dim };

        unsafe {
            match &l.ffn {
                FfnD::Moe(m) => {
                    // MoE shortcut reads pre-mixer streams in one fused launch with attn_in
                    let (sp0, sp1) = (d.sc_xp[0].ptr, d.sc_xp[1].ptr);
                    c.launch(
                        f.wide_read_norm2,
                        (n as u32, 2),
                        1024,
                        0,
                        kargs!(
                            ln.streams,
                            l.attn_wr.read.ptr,
                            l.input_norm.ptr,
                            d.x.ptr,
                            xp0,
                            xp1,
                            xf16,
                            m.shortcut_read.ptr,
                            m.shortcut_norm.ptr,
                            d.sc_x.ptr,
                            sp0,
                            sp1,
                            nul,
                            eps,
                            n_i,
                            dim_i,
                            nr_i
                        ),
                    )?;
                }
                _ => {
                    c.launch(
                        f.wide_read_norm,
                        (n as u32, 1),
                        1024,
                        0,
                        kargs!(
                            ln.streams,
                            l.attn_wr.read.ptr,
                            l.input_norm.ptr,
                            eps,
                            d.x.ptr,
                            xp0,
                            xp1,
                            xf16,
                            n_i,
                            dim_i,
                            nr_i
                        ),
                    )?;
                }
            }
        }
        st(c, 0, is_big, tp)?;

        // Mixer
        let mut ov_state: Option<OvMoeState> = None;
        // the other cards' part of the projection goes beside the choice of experts, which is sent off first: the host waits for it
        let proj = match &l.mixer {
            MixerD::Gdp(g) => &g.proj,
            MixerD::Dsa(ds) => &ds.qkv,
        };
        if big.is_none() {
            proj.mark(c, d.ev_tp)?;
        }
        if route_first() {
            ov_state = start_route(c, d, ln, li, &l.ffn, &l_cpu.ffn, cfg, &sc_planes, n, is_big, tp)?;
        }
        if big.is_none() {
            unsafe { proj.send(c, &d.remotes, d.ev_tp, &x_planes, dim, n)? };
        }
        match &l.mixer {
            MixerD::Gdp(g) => {
                let q_dim = cfg.gdp_qk_heads * cfg.gdp_qk_hd;
                let k_dim = cfg.gdp_qk_heads * cfg.gdp_nh * cfg.gdp_qk_hd;
                let v_dim = cfg.gdp_v_heads * cfg.gdp_nh * cfg.gdp_v_hd;
                let o_dim = cfg.gdp_v_heads * cfg.gdp_v_hd;
                // A check writes its replay tape as it goes. The projection covers this whole
                // lane; the convolution below records each conversation at its own row in it.
                let tape = g.spec.as_ref().filter(|_| record_tape);
                let lane = |b: &Buf, width: usize| b.ptr + (ln.row * width * 4) as u64;
                let (decay, beta) = tape.map_or((d.decay_raw.ptr, d.beta_raw.ptr), |sp| {
                    (lane(&sp.tape_decay, cfg.gdp_v_heads), lane(&sp.tape_beta, cfg.gdp_v_heads * cfg.gdp_nh))
                });
                unsafe {
                    let (vh_i, bnh_i) = (
                        cfg.gdp_v_heads as i32,
                        (cfg.gdp_v_heads * cfg.gdp_nh) as i32,
                    );
                    let launch_fmv2 = || {
                        c.launch(
                            f.fmv2,
                            ((cfg.gdp_v_heads + cfg.gdp_v_heads * cfg.gdp_nh).div_ceil(8) as u32, n as u32),
                            256,
                            0,
                            kargs!(
                                g.w_decay.ptr,
                                vh_i,
                                g.w_beta.ptr,
                                bnh_i,
                                dim_i,
                                d.x.ptr,
                                decay,
                                beta,
                                n_i
                            ),
                        )
                    };
                    if let Some(b) = big {
                        g.proj.run_big(c, hfx, b, &d.remotes, d.ev_tp, b.x16.ptr, dim, n)?;
                        launch_fmv2()?;
                    } else {
                        g.proj.take(c, hfx, f, &d.remotes, &x_planes, dim, n, launch_fmv2)?;
                    }
                }
                st(c, 1, is_big, tp)?;
                if !route_first() {
                    ov_state = start_route(c, d, ln, li, &l.ffn, &l_cpu.ffn, cfg, &sc_planes, n, is_big, tp)?;
                }
                start_peer_experts(c, d, ln, li, cfg, n, ov_state.as_ref(), is_big, tp)?;

                unsafe {
                    let ck_i = cfg.gdp_conv_k as i32;
                    let (qd_i, kd_i, vd_i) = (q_dim as i32, k_dim as i32, v_dim as i32);
                    let qkv_tot = (q_dim + k_dim + v_dim) as u64;
                    let (hist, s_len) = (cfg.gdp_conv_k.saturating_sub(1), cfg.gdp_v_heads * cfg.gdp_v_hd * cfg.gdp_qk_hd);
                    for sg in segs {
                    // where the rows of this conversation begin, and its own state
                    let row = |ptr: u64, width: usize| ptr + (sg.row * width * 4) as u64;
                    let at = |b: &Buf, width: usize| row(b.ptr, width);
                    let own = |b: &Buf, len: usize| b.ptr + (sg.seat * len * 4) as u64;
                    let (tq, tk, tv) = tape.map_or((nul, nul, nul), |sp| {
                        let save = |b: &Buf, width: usize| row(lane(b, width), width);
                        (save(&sp.tape_q, q_dim), save(&sp.tape_k, k_dim), save(&sp.tape_v, v_dim))
                    });
                    let n_i = sg.n as i32;
                    c.launch(
                        f.gdp_conv_silu_qkv,
                        (qkv_tot.div_ceil(256) as u32, 1),
                        256,
                        0,
                        kargs!(
                            at(&d.q_f, q_dim),
                            g.q_conv.ptr,
                            own(&g.conv_q, q_dim * hist),
                            at(&d.qc_f, q_dim),
                            qd_i,
                            at(&d.k_f, k_dim),
                            g.k_conv.ptr,
                            own(&g.conv_k, k_dim * hist),
                            at(&d.kc_f, k_dim),
                            kd_i,
                            at(&d.v_f, v_dim),
                            g.v_conv.ptr,
                            own(&g.conv_v, v_dim * hist),
                            at(&d.vc_f, v_dim),
                            vd_i,
                            n_i,
                            ck_i,
                            tq,
                            tk,
                            tv
                        ),
                    )?;

                    let o_at = (sg.row * o_dim * 2) as u64;
                    let (op0, op1, of16) = if is_big {
                        (0u64, 0u64, big.unwrap().m16.ptr + o_at)
                    } else {
                        (d.gdp_op[0].ptr + o_at, d.gdp_op[1].ptr + o_at, 0u64)
                    };
                    let (has_lb, lb) = match cfg.decay_lower_bound {
                        Some(v) => (1i32, v),
                        None => (0i32, 0.0f32),
                    };
                    let (qkh_i, vh_i, nh_i) = (
                        cfg.gdp_qk_heads as i32,
                        cfg.gdp_v_heads as i32,
                        cfg.gdp_nh as i32,
                    );
                    c.launch(
                        f.gdp_scan,
                        (cfg.gdp_v_heads as u32, 1),
                        512,
                        0,
                        kargs!(
                            at(&d.qc_f, q_dim),
                            at(&d.kc_f, k_dim),
                            at(&d.vc_f, v_dim),
                            at(&d.gate_f, o_dim),
                            row(decay, cfg.gdp_v_heads),
                            row(beta, cfg.gdp_v_heads * cfg.gdp_nh),
                            g.a_log.ptr,
                            g.dt_bias.ptr,
                            g.o_norm.ptr,
                            own(&g.s, s_len),
                            at(&d.gdp_o, o_dim),
                            op0,
                            op1,
                            of16,
                            n_i,
                            qkh_i,
                            vh_i,
                            nh_i,
                            eps,
                            has_lb,
                            lb
                        ),
                    )?;
                    }
                    if let Some(b) = big {
                        g.wo.run_big(c, hfx, b, &d.remotes, d.ev_tp, b.m16.ptr, o_dim, n)?;
                    } else {
                        let o_pl = Planes {
                            p0: d.gdp_op[0].ptr,
                            p1: d.gdp_op[1].ptr,
                            p2: d.gdp_op[1].ptr,
                            stride: o_dim,
                        };
                        g.wo.run(c, hfx, f, &d.remotes, d.ev_tp, &o_pl, o_dim, n)?;
                    }
                }
                st(c, 2, is_big, tp)?;
            }
            MixerD::Dsa(ds) => {
                let mqa_q_dim = cfg.mqa_heads * cfg.mqa_hd;
                let mqa_kv_dim = cfg.mqa_kv_heads * cfg.mqa_hd;
                unsafe {
                    if let Some(b) = big {
                        ds.qkv.run_big(c, hfx, b, &d.remotes, d.ev_tp, b.x16.ptr, dim, n)?;
                    } else {
                        ds.qkv.take(c, hfx, f, &d.remotes, &x_planes, dim, n, || Ok(()))?;
                    }
                }
                st(c, 3, is_big, tp)?;
                if !route_first() {
                    ov_state = start_route(c, d, ln, li, &l.ffn, &l_cpu.ffn, cfg, &sc_planes, n, is_big, tp)?;
                }
                start_peer_experts(c, d, ln, li, cfg, n, ov_state.as_ref(), is_big, tp)?;

                unsafe {
                    // a conversation is read by its index once it is longer than what the index picks
                    let sparse = |sg: &Seg| ds.use_sparse && ds.indexer.is_some() && grid.unwrap_or(sg.pos + sg.n) > cfg.ix_topk;
                    let run_sparse = segs.iter().any(sparse);
                    let (ix_hd_i, has_ix_i, ik_ptr, ik_cache_ptr) = match &ds.indexer {
                        Some(ix) => {
                            if run_sparse {
                                let (qp0, qp1, qf16) = if is_big {
                                    (0u64, 0u64, big.unwrap().m16.ptr)
                                } else {
                                    (d.q_in_p[0].ptr, d.q_in_p[1].ptr, 0u64)
                                };
                                c.launch(
                                    f.layernorm,
                                    (n as u32, 1),
                                    256,
                                    0,
                                    kargs!(
                                        d.x.ptr,
                                        ix.q_in_norm_w.ptr,
                                        ix.q_in_norm_b.ptr,
                                        ix_eps,
                                        d.q_in_f.ptr,
                                        qp0,
                                        qp1,
                                        qf16,
                                        n_i,
                                        dim_i
                                    ),
                                )?;
                                if let Some(b) = big {
                                    wmul(c, hfx, b, &ix.wq_b_mat, b.m16.ptr, d.iq_f.ptr, n)?;
                                } else {
                                    let q_pl = Planes {
                                        p0: d.q_in_p[0].ptr,
                                        p1: d.q_in_p[1].ptr,
                                        p2: d.q_in_p[1].ptr,
                                        stride: dim,
                                    };
                                    run_mmaset_nc(c, hfx, f, &ix.wq_b, &q_pl, dim, n)?;
                                }
                            }
                            let (id_i, one_f) = (cfg.ix_hd as i32, 1.0f32);
                            c.launch(
                                f.fmv,
                                (cfg.ix_hd.div_ceil(8) as u32, n as u32),
                                256,
                                0,
                                kargs!(ix.wk.ptr, id_i, dim_i, d.x.ptr, d.ik_f.ptr, one_f, n_i),
                            )?;
                            c.launch(
                                f.layernorm,
                                (n as u32, 1),
                                256,
                                0,
                                kargs!(
                                    d.ik_f.ptr,
                                    ix.k_norm_w.ptr,
                                    ix.k_norm_b.ptr,
                                    ix_eps,
                                    d.ik_n_f.ptr,
                                    nul,
                                    nul,
                                    nul,
                                    n_i,
                                    id_i
                                ),
                            )?;
                            (cfg.ix_hd as i32, 1i32, d.ik_n_f.ptr, ix.ik_cache.ptr)
                        }
                        None => (0i32, 0i32, nul, nul),
                    };

                    let kvs_i = mqa_kv_dim as i32;
                    for (i, sg) in segs.iter().enumerate() {
                        let run_sparse = sparse(sg);
                        // where the rows of this conversation begin, its keys and values, and its `[pos, n]`
                        let at = |b: &Buf, width: usize| b.ptr + (sg.row * width * 4) as u64;
                        let own = |b: &Buf, width: usize| b.ptr + (sg.base * width * 2) as u64;
                        let cr = ln.cr + (i * 8) as u64;
                        let (n, n_i) = (sg.n, sg.n as i32);
                        let ik_ptr = if ik_ptr == 0 { 0 } else { at(&d.ik_n_f, cfg.ix_hd) };
                        let ik_cache_ptr = if ik_cache_ptr == 0 { 0 } else { ik_cache_ptr + (sg.base * cfg.ix_hd * 2) as u64 };
                        let dsa_key_grid = grid.unwrap_or(sg.pos + sg.n);
                        let kv_tot = ((n * mqa_kv_dim).max(n * cfg.ix_hd)) as u64;
                        c.launch(
                            f.dsa_kv_put,
                            (kv_tot.div_ceil(256) as u32, 1),
                            256,
                            0,
                            kargs!(
                                at(&d.mk_f, mqa_kv_dim),
                                at(&d.mv_f, mqa_kv_dim),
                                ik_ptr,
                                own(&ds.k_cache, mqa_kv_dim),
                                own(&ds.v_cache, mqa_kv_dim),
                                ik_cache_ptr,
                                cr,
                                n_i,
                                kvs_i,
                                ix_hd_i,
                                has_ix_i
                            ),
                        )?;

                        if let Some(ix) = &ds.indexer {
                            if run_sparse {
                                let w_scale = ((cfg.ix_nh * cfg.ix_hd) as f32).sqrt().recip();
                                let ih_i = cfg.ix_nh as i32;
                                c.launch(
                                    f.fmv,
                                    (cfg.ix_nh.div_ceil(8) as u32, n as u32),
                                    256,
                                    0,
                                    kargs!(ix.weights_proj.ptr, ih_i, dim_i, at(&d.x, dim), at(&d.iw_f, cfg.ix_nh), w_scale, n_i),
                                )?;
                                c.launch(
                                    f.dsa_indexer_score,
                                    (dsa_key_grid.div_ceil(8) as u32, n as u32),
                                    256,
                                    0,
                                    kargs!(
                                        at(&d.iq_f, cfg.ix_nh * cfg.ix_hd),
                                        at(&d.iw_f, cfg.ix_nh),
                                        ik_cache_ptr,
                                        at(&d.ix_scores, cap_i as usize),
                                        cr,
                                        n_i,
                                        cap_i,
                                        ih_i,
                                        ix_hd_i
                                    ),
                                )?;
                                let topk_i = cfg.ix_topk as i32;
                                c.launch(
                                    f.dsa_indexer_select,
                                    (n as u32, 1),
                                    256,
                                    0,
                                    kargs!(
                                        at(&d.ix_scores, cap_i as usize),
                                        at(&d.sel_pos, cfg.ix_topk),
                                        at(&d.sel_cnt, 1),
                                        cr,
                                        n_i,
                                        cap_i,
                                        topk_i
                                    ),
                                )?;
                            }
                        }

                        let o_at = (sg.row * mqa_q_dim * 2) as u64;
                        let (dp0, dp1, df16) = if is_big {
                            (0u64, 0u64, big.unwrap().m16.ptr + o_at)
                        } else {
                            (d.dsa_op[0].ptr + o_at, d.dsa_op[1].ptr + o_at, 0u64)
                        };
                        let (nh_i, kvh_i, topk_i, sparse_i) = (
                            cfg.mqa_heads as i32,
                            cfg.mqa_kv_heads as i32,
                            cfg.ix_topk as i32,
                            run_sparse as i32,
                        );
                        c.launch(
                            f.dsa_attn,
                            (cfg.mqa_heads as u32, n as u32),
                            256,
                            0,
                            kargs!(
                                at(&d.mq_f, mqa_q_dim),
                                own(&ds.k_cache, mqa_kv_dim),
                                own(&ds.v_cache, mqa_kv_dim),
                                at(&d.sel_pos, cfg.ix_topk),
                                at(&d.sel_cnt, 1),
                                at(&d.dsa_o, mqa_q_dim),
                                dp0,
                                dp1,
                                df16,
                                cr,
                                n_i,
                                nh_i,
                                kvh_i,
                                topk_i,
                                sparse_i
                            ),
                        )?;
                    }

                    if let Some(b) = big {
                        ds.wo.run_big(c, hfx, b, &d.remotes, d.ev_tp, b.m16.ptr, mqa_q_dim, n)?;
                    } else {
                        let o_pl = Planes {
                            p0: d.dsa_op[0].ptr,
                            p1: d.dsa_op[1].ptr,
                            p2: d.dsa_op[1].ptr,
                            stride: mqa_q_dim,
                        };
                        ds.wo.run(c, hfx, f, &d.remotes, d.ev_tp, &o_pl, mqa_q_dim, n)?;
                    }
                }
                st(c, 4, is_big, tp)?;
            }
        }

        // FFN block (fuses post-mixer wide write with post-attention wide read+norm when present)
        if let (Some(ffn_wr), Some(post_norm)) = (&l.ffn_wr, &l.post_norm) {
            unsafe {
                c.launch(
                    f.wide_write_read_norm,
                    (n as u32, 1),
                    1024,
                    0,
                    kargs!(
                        ln.streams,
                        d.mix_out.ptr,
                        l.attn_wr.write.ptr,
                        l.attn_wr.ret.ptr,
                        cfg.max_forget,
                        ffn_wr.read.ptr,
                        post_norm.ptr,
                        eps,
                        d.x.ptr,
                        xp0,
                        xp1,
                        xf16,
                        n_i,
                        dim_i,
                        nr_i
                    ),
                )?;
            }
            st(c, 0, is_big, tp)?;

            match (&l.ffn, &l_cpu.ffn) {
                (FfnD::None, _) => {}
                (FfnD::Dense { w1, w2 }, _) => {
                    let inter = cfg.hidden_dim;
                    unsafe {
                        if let Some(b) = big {
                            w1.run_big(c, hfx, b, &d.remotes, d.ev_tp, b.x16.ptr, dim, n)?;
                            let tot = (n * inter) as u64;
                            c.launch(
                                f.clamped_relu2,
                                (tot.div_ceil(256) as u32, 1),
                                256,
                                0,
                                kargs!(d.dh.ptr, cfg.clamp_scale, nul, nul, nul, b.m16.ptr, tot),
                            )?;
                            w2.run_big(c, hfx, b, &d.remotes, d.ev_tp, b.m16.ptr, inter, n)?;
                        } else {
                            w1.run(c, hfx, f, &d.remotes, d.ev_tp, &x_planes, dim, n)?;
                            let h_pl = Planes { p0: d.dh_p[0].ptr, p1: d.dh_p[1].ptr, p2: d.dh_p[1].ptr, stride: inter };
                            w2.run(c, hfx, f, &d.remotes, d.ev_tp, &h_pl, inter, n)?;
                        }
                    }
                    st(c, 8, is_big, tp)?;
                }
                (FfnD::Moe(m), FfnBlock::Moe(m_cpu)) if ov_state.is_some() => {
                    let ov = ov_state.as_ref().unwrap();
                    unsafe {
                        mark_shared_input(c, d, ln, li, m)?;
                        launch_primary_moe_decode(c, d, ln, m, cfg, n, ov)?;
                        if ln.two || ov.run_cpu_dec || ov.has_peers {
                            launch_shared_decode(c, d, ln, li, m, cfg, &x_planes, n)?;
                        }
                        if ln.two {
                            // the card has the other lane's rows next: see `lanes::take_turns`
                            return Ok(ov_state.map(|ov| (li, ov)));
                        }
                        finish_moe_cpu_and_combine_decode(c, d, ln, li, m, m_cpu, layers_cpu, cfg, n, ov)?;
                        st(c, 6, is_big, tp)?;
                        if !(ov.run_cpu_dec || ov.has_peers) {
                            launch_shared_decode(c, d, ln, li, m, cfg, &x_planes, n)?;
                        }
                        wait_shared(c, d, ln, li, m)?;
                    }
                    st(c, 7, is_big, tp)?;
                }
                (FfnD::Moe(m), FfnBlock::Moe(m_cpu)) => {
                    let e_cnt = cfg.num_experts;
                    let top_k = cfg.top_k;
                    let lat_dim = cfg.latent_dim;
                    let exp_dim = cfg.exp_hidden_dim;
                    let bias_in_score = cfg.router_bias_in_score_space as i32;
                    let bpj_w1 = exp_dim.div_ceil(16) as i32;
                    let bpj_w2 = lat_dim.div_ceil(16) as i32;

                    let mut shared_done = false;
                    let has_peers = d.remotes.iter().any(|r| r.layers[li].is_some());
                    if let Some(b) = big {
                        unsafe {
                            // Router logits over pre-mixer `sc_x`
                            let (e_i, one_f) = (e_cnt as i32, 1.0f32);
                            c.launch(
                                f.fmv,
                                (e_cnt.div_ceil(8) as u32, n as u32),
                                256,
                                0,
                                kargs!(m.gate.ptr, e_i, dim_i, d.sc_x.ptr, d.lg.ptr, one_f, n_i),
                            )?;
                            // Latent down projection of `sc_x`
                            let tot = (n * dim) as u64;
                            c.launch(
                                f.to_planes,
                                (tot.div_ceil(256) as u32, 1),
                                256,
                                0,
                                kargs!(d.sc_x.ptr, nul, nul, b.m16.ptr, tot),
                            )?;
                            wmul(c, hfx, b, &m.mats[0], b.m16.ptr, d.lat_f.ptr, n)?;
                        }
                        st(c, 5, is_big, tp)?;
                        // Grouped prefill MoE using `hy_mmp_16_1_8` (rmax = 64)
                        let nk = n * top_k;
                        let rmax = 64usize;
                        let jmax = b.jmax.min(e_cnt + nk.div_ceil(rmax) + 1);
                        let (nk_i, e_i, k_i, rmax_i, jmax_i, lat_i, exp_i) = (
                            nk as i32,
                            e_cnt as i32,
                            top_k as i32,
                            rmax as i32,
                            jmax as i32,
                            lat_dim as i32,
                            exp_dim as i32,
                        );
                        let cpu_overflow = m.has_cpu_big;
                        unsafe {
                            c.launch(
                                f.router_topk_jobs,
                                (n as u32, 1),
                                256,
                                0,
                                kargs!(
                                    d.lg.ptr,
                                    m.bias.ptr,
                                    m.w1_tab.ptr,
                                    m.w2_tab.ptr,
                                    d.pidx.ptr,
                                    d.pwt.ptr,
                                    nul,
                                    nul,
                                    nul,
                                    nul,
                                    nul,
                                    n_i,
                                    e_i,
                                    k_i,
                                    cfg.routed_scale,
                                    bias_in_score,
                                    lat_i,
                                    exp_i,
                                    bpj_w1,
                                    bpj_w2,
                                    cfg.clamp_scale
                                ),
                            )?;
                            if cpu_overflow {
                                cu::memset_d8_async(d.y2.ptr, 0, nk * lat_dim * 4, c.stream).map_err(derr)?;
                            }
                            if has_peers {
                                c.record_event(d.ev_route)?;
                            }
                            let cpu_staged = if cpu_overflow {
                                enqueue_cpu_overflow_inputs(c, ln, cfg, n)?
                            } else {
                                false
                            };
                            if has_peers {
                                let gtot = (nk * lat_dim) as u64;
                                let rtot = (nk * exp_dim) as u64;
                                let zc = p2p_zerocopy();
                                {
                                    let _restore = RestorePrimary(c);
                                    for rm in &d.remotes {
                                        let Some(rl) = &rm.layers[li] else { continue };
                                        if !rm.big_on {
                                            continue;
                                        }
                                        rm.c.current()?;
                                        rm.c.wait_event(d.ev_route)?;
                                    let r_pos = rm.pos.as_ref().unwrap().ptr;
                                    let r_src = rm.src.as_ref().unwrap().ptr;
                                    let r_xg = rm.xg.as_ref().unwrap();
                                    let (pidx_ptr, r_lat) = if zc {
                                        (d.pidx.ptr, d.lat_f.ptr)
                                    } else {
                                        let r_lat = rm.lat_f.as_ref().unwrap().ptr;
                                        rm.c.copy_from(rm.pidx.ptr, c, d.pidx.ptr, nk * 4)?;
                                        rm.c.copy_from(r_lat, c, d.lat_f.ptr, n * lat_dim * 4)?;
                                        (rm.pidx.ptr, r_lat)
                                    };
                                    rm.c.launch(
                                        rm.fx.moe_group,
                                        (1, 1),
                                        1024,
                                        0,
                                        kargs!(
                                            pidx_ptr,
                                            nk_i,
                                            k_i,
                                            e_i,
                                            rmax_i,
                                            jmax_i,
                                            rl.w1_tab.ptr,
                                            rl.w2_tab.ptr,
                                            rm.w1_act.ptr,
                                            rm.w2_act.ptr,
                                            r_pos,
                                            r_src,
                                            rm.y1.ptr,
                                            d.y2.ptr,
                                            lat_i,
                                            exp_i,
                                            bpj_w1,
                                            bpj_w2
                                        ),
                                    )?;
                                    rm.c.launch(
                                        rm.fx.moe_gather_planes,
                                        (gtot.div_ceil(256) as u32, 1),
                                        256,
                                        0,
                                        kargs!(r_lat, r_src, r_xg[0].ptr, r_xg[1].ptr, nk_i, lat_i),
                                    )?;
                                    let fg_r = rm.hfx.mmp_g[1];
                                    rm.c.launch(
                                        fg_r,
                                        (jmax as u32 * bpj_w1 as u32, 1),
                                        32 * 8,
                                        0,
                                        kargs!(
                                            rm.w1_act.ptr,
                                            jmax_i,
                                            r_xg[0].ptr,
                                            r_xg[1].ptr,
                                            r_xg[1].ptr,
                                            lat_i,
                                            rmax_i,
                                            lat_i
                                        ),
                                    )?;
                                    rm.c.launch(
                                        rm.fx.clamped_relu2,
                                        (rtot.div_ceil(256) as u32, 1),
                                        256,
                                        0,
                                        kargs!(
                                            rm.y1.ptr,
                                            cfg.clamp_scale,
                                            nul,
                                            rm.qp[0].ptr,
                                            rm.qp[1].ptr,
                                            nul,
                                            rtot
                                        ),
                                    )?;
                                    rm.c.launch(
                                        fg_r,
                                        (jmax as u32 * bpj_w2 as u32, 1),
                                        32 * 8,
                                        0,
                                        kargs!(
                                            rm.w2_act.ptr,
                                            jmax_i,
                                            rm.qp[0].ptr,
                                            rm.qp[1].ptr,
                                            rm.qp[1].ptr,
                                            exp_i,
                                            rmax_i,
                                            exp_i
                                        ),
                                    )?;
                                    rm.c.record_event(rm.ev)?;
                                    }
                                }
                            }
                            c.launch(
                                f.moe_group,
                                (1, 1),
                                1024,
                                0,
                                kargs!(
                                    d.pidx.ptr,
                                    nk_i,
                                    k_i,
                                    e_i,
                                    rmax_i,
                                    jmax_i,
                                    m.w1_tab.ptr,
                                    m.w2_tab.ptr,
                                    b.w1_act.ptr,
                                    b.w2_act.ptr,
                                    b.pos.ptr,
                                    b.src.ptr,
                                    d.y1.ptr,
                                    d.y2.ptr,
                                    lat_i,
                                    exp_i,
                                    bpj_w1,
                                    bpj_w2
                                ),
                            )?;
                            let gtot = (nk * lat_dim) as u64;
                            c.launch(
                                f.moe_gather_planes,
                                (gtot.div_ceil(256) as u32, 1),
                                256,
                                0,
                                kargs!(d.lat_f.ptr, b.src.ptr, b.xg[0].ptr, b.xg[1].ptr, nk_i, lat_i),
                            )?;
                            let fg = hfx.mmp_g[1];
                            c.launch(
                                fg,
                                (jmax as u32 * bpj_w1 as u32, 1),
                                32 * 8,
                                0,
                                kargs!(
                                    b.w1_act.ptr,
                                    jmax_i,
                                    b.xg[0].ptr,
                                    b.xg[1].ptr,
                                    b.xg[1].ptr,
                                    lat_i,
                                    rmax_i,
                                    lat_i
                                ),
                            )?;
                            let rtot = (nk * exp_dim) as u64;
                            c.launch(
                                f.clamped_relu2,
                                (rtot.div_ceil(256) as u32, 1),
                                256,
                                0,
                                kargs!(
                                    d.y1.ptr,
                                    cfg.clamp_scale,
                                    nul,
                                    d.qp[0].ptr,
                                    d.qp[1].ptr,
                                    nul,
                                    rtot
                                ),
                            )?;
                            c.launch(
                                fg,
                                (jmax as u32 * bpj_w2 as u32, 1),
                                32 * 8,
                                0,
                                kargs!(
                                    b.w2_act.ptr,
                                    jmax_i,
                                    d.qp[0].ptr,
                                    d.qp[1].ptr,
                                    d.qp[1].ptr,
                                    exp_i,
                                    rmax_i,
                                    exp_i
                                ),
                            )?;
                            if cpu_overflow || has_peers {
                                // Overlap shared expert on GPU 0 while peers / CPU evaluate routed experts.
                                run_shared_big(c, d, m, cfg, b, n)?;
                                shared_done = true;
                            }
                            let mut prefill_freq: Option<Vec<(usize, usize)>> = None;
                            let mut prefill_picks: Vec<i32> = Vec::new();
                            let mut extra_ptr = 0u64;
                            if cpu_overflow {
                                let mut scr = d.cpu_scr.lock().unwrap();
                                let snap = if let Some(mtx) = &m.cache {
                                    let mut s = std::mem::take(&mut scr.homes_snap);
                                    let cache = mtx.lock().unwrap();
                                    s.resize(cache.homes.len(), ExpHome::CpuPool);
                                    s.copy_from_slice(&cache.homes);
                                    Some(s)
                                } else {
                                    None
                                };
                                let homes_ref: &[ExpHome] = snap.as_deref().unwrap_or(&m.homes);
                                finish_cpu_overflow_inputs(c, ln, cfg, n, cpu_staged, &mut scr)?;
                                let had_cpu_work = eval_cpu_overflow_moe(
                                    &d.model,
                                    d.file.as_ref(),
                                    m_cpu,
                                    homes_ref,
                                    true,
                                    cfg,
                                    n,
                                    &mut scr,
                                );
                                if m.cache.is_some() {
                                    let mut fq = Vec::new();
                                    for (e, list) in scr.by_exp[..e_cnt].iter().enumerate() {
                                        if !list.is_empty() {
                                            fq.push((e, list.len()));
                                        }
                                    }
                                    prefill_freq = Some(fq);
                                    prefill_picks.extend_from_slice(&scr.pidx[..nk.min(scr.pidx.len())]);
                                }
                                if had_cpu_work {
                                    extra_ptr = push_extra_acc(c, ln, cfg, n, &scr.extra)?;
                                }
                                if let Some(s) = snap {
                                    scr.homes_snap = s;
                                }
                            }
                            if has_peers {
                                for rm in &d.remotes {
                                    if rm.layers[li].is_some() && rm.big_on {
                                        c.wait_event(rm.ev)?;
                                    }
                                }
                            }
                            c.launch(
                                f.moe_combine_norm,
                                (n as u32, 1),
                                256,
                                0,
                                kargs!(
                                    d.y2.ptr,
                                    b.pos.ptr,
                                    d.pwt.ptr,
                                    extra_ptr,
                                    m.norm.ptr,
                                    eps,
                                    d.acc_norm.ptr,
                                    nul,
                                    nul,
                                    b.m16.ptr,
                                    n_i,
                                    k_i,
                                    lat_i
                                ),
                            )?;
                            wmul(c, hfx, b, &m.mats[1], b.m16.ptr, d.ffn_out.ptr, n)?;
                            if let (Some(cache_mtx), Some(fq)) = (&m.cache, prefill_freq) {
                                update_cache_prefill(c, d, li, m, m_cpu, cfg, fq, &prefill_picks, cache_mtx)?;
                            }
                        }
                    } else {
                        // Non-overlapped small / decode MoE path (n <= NMAX).
                        if d.promoter.is_some() && (prefetch_on() || cache_policy_heat()) {
                            drain_ready_promos(c, d)?;
                        }
                        let ov = unsafe {
                            launch_moe_route_decode(c, d, ln, li, m, cfg, &sc_planes, n)?
                        };
                        if ov.has_peers {
                            unsafe {
                                launch_peer_moe_decode(c, d, ln, li, cfg, n, ov.bpj_w1, ov.bpj_w2)?
                            };
                        }
                        st(c, 5, is_big, tp)?;
                        unsafe {
                            mark_shared_input(c, d, ln, li, m)?;
                            launch_primary_moe_decode(c, d, ln, m, cfg, n, &ov)?;
                            if ov.run_cpu_dec || ov.has_peers {
                                launch_shared_decode(c, d, ln, li, m, cfg, &x_planes, n)?;
                                shared_done = true;
                            }
                            finish_moe_cpu_and_combine_decode(c, d, ln, li, m, m_cpu, layers_cpu, cfg, n, &ov)?;
                        }
                    }
                    st(c, 6, is_big, tp)?;

                    // Shared expert + add to `ffn_out`
                    unsafe {
                        if !shared_done {
                            if let Some(b) = big {
                                run_shared_big(c, d, m, cfg, b, n)?;
                            } else {
                                launch_shared_decode(c, d, ln, li, m, cfg, &x_planes, n)?;
                            }
                        }
                        if big.is_none() {
                            wait_shared(c, d, ln, li, m)?;
                        }
                    }
                    st(c, 7, is_big, tp)?;
                }
                _ => unreachable!(),
            }

            let ffn_extra = match &l.ffn {
                FfnD::Moe(_) => ln.sh_out,
                _ => nul,
            };
            unsafe { write_back(c, d, ln, cfg, n, d.ffn_out.ptr, ffn_extra, ffn_wr)? };
            st(c, 0, is_big, tp)?;
        } else {
            unsafe { write_back(c, d, ln, cfg, n, d.mix_out.ptr, nul, &l.attn_wr)? };
            st(c, 0, is_big, tp)?;
        }
    }

    Ok(None)
}

/// The rows of `segs` through the layers ([`go`], in two lanes where that is faster) and, with `want_logits`, the head: the
/// last row's logits, or all of them.
#[allow(clippy::too_many_arguments)]
unsafe fn run_step(
    c: &Ctx,
    d: &Dev,
    layers_cpu: &[Layer],
    cfg: &Cfg,
    segs: &[Seg],
    grid: Option<usize>,
    want_logits: bool,
    all_logits: bool,
    record_tape: bool,
) -> Res<()> {
    if let Some(e) = d.keeper.as_ref().and_then(|k| k.failed.lock().unwrap().take()) {
        return Err(e);
    }
    let n = rows_of(segs);
    let result = (|| {
        let _kept = KeeperIdle(d.keeper.as_ref());
        let is_big = d.big.is_some() && n > NMAX;
        let mut tp = std::time::Instant::now();
        if let Some(cut) = lanes::cut(d, segs).filter(|_| grid.is_none() && want_logits && all_logits) {
            return unsafe { lanes::take_turns(c, d, layers_cpu, cfg, segs, cut, record_tape) };
        }
        let ln = &if n <= NMAX { d.check_lane(cfg) } else { d.lane() };
        let _idle = d.host.as_ref().map(lanes::Idle);
        unsafe { go(c, d, ln, layers_cpu, cfg, segs, grid, record_tape, 0, &mut tp)? };
        if want_logits {
            let (out_n, row0) = if all_logits { (n, 0) } else { (1, n - 1) };
            unsafe { read_out(c, d, cfg, d.streams.ptr, row0, out_n)? };
            st(c, 9, is_big, &mut tp)?;
        }
        Ok(())
    })();
    // KeeperIdle has drained both lanes, including out-of-order updates.
    // Big prompt blocks report their own frequencies and collect no picks.
    if let Some(t) = &d.topics {
        t.finish(n, !want_logits, result.is_ok());
    }
    result
}

/// Rows `row0..row0 + out_n` of `streams` through the final norm, into the rows of `d.fin` from `to` on.
unsafe fn last_norm(c: &Ctx, d: &Dev, cfg: &Cfg, streams: u64, row0: usize, out_n: usize, to: usize) -> Res<()> {
    let (dim, eps, nul) = (cfg.dim, cfg.eps as f32, 0u64);
    let (dim_i, nr_i, row0) = (dim as i32, cfg.num_residuals as i32, row0 as i32);
    let (wide, half) = ((to * dim * 4) as u64, (to * dim * 2) as u64);
    let out_raw = d.mtp.as_ref().filter(|_| !mtp_h_post()).map_or(nul, |m| m.fin_raw.ptr + wide);
    unsafe {
        c.launch(
            d.fx.wide_readout_norm,
            (out_n as u32, 1),
            1024,
            0,
            kargs!(
                streams,
                d.wide_readout.ptr,
                d.norm.ptr,
                eps,
                d.fin.ptr + wide,
                out_raw,
                d.fin_p[0].ptr + half,
                d.fin_p[1].ptr + half,
                nul,
                row0,
                dim_i,
                nr_i
            ),
        )?;
        if mtp_h_post()
            && let Some(m) = &d.mtp
        {
            cu::memcpy_dtod_async(m.fin_raw.ptr + wide, d.fin.ptr + wide, out_n * dim * 4, c.stream).map_err(derr)?;
        }
    }
    Ok(())
}

/// Large vocabularies would otherwise leave just one SM busy per row.
fn argmax_parts(vocab: usize) -> usize {
    if vocab >= 65536 { vocab.div_ceil(2048) } else { 0 }
}

/// Greedy picks for the same logits in both the draft and verification paths.
unsafe fn argmax(c: &Ctx, d: &Dev, n: usize) -> Res<()> {
    let count = argmax_parts(d.vocab);
    let ids = d.argmax_ids.ptr;
    let rows = n as u32;
    unsafe {
        if count == 0 {
            return c.launch(d.fx.argmax_rows, (rows, 1), 1024, 0, kargs!(d.logits.ptr, ids, n as i32, d.vocab as i32));
        }
        let parts = ids + (NMAX * 8) as u64;
        c.launch(d.fx.argmax_parts, (count as u32, rows), 256, 0, kargs!(d.logits.ptr, parts, d.vocab as i32))?;
        c.launch(d.fx.argmax_finish, (rows, 1), 128, 0, kargs!(parts, ids, count as i32))
    }
}

/// `n` rows of [`last_norm`] through the head, into `d.logits`.
unsafe fn head(c: &Ctx, d: &Dev, cfg: &Cfg, n: usize) -> Res<()> {
    let f_pl = Planes { p0: d.fin_p[0].ptr, p1: d.fin_p[1].ptr, p2: d.fin_p[1].ptr, stride: cfg.dim };
    unsafe { d.head.run(c, &d.hfx, &d.fx, &d.remotes, d.ev_tp, &f_pl, cfg.dim, n) }
}

/// Rows `row0..row0 + out_n` of `streams` through the final norm and the head: into `d.fin` and `d.logits`.
unsafe fn read_out(c: &Ctx, d: &Dev, cfg: &Cfg, streams: u64, row0: usize, out_n: usize) -> Res<()> {
    unsafe {
        last_norm(c, d, cfg, streams, row0, out_n, 0)?;
        head(c, d, cfg, out_n)
    }
}

/// `CMF_NC_MTP_CACHE_ONLY=0`: the draft layer computes attention and experts for the rows it drafts nothing from, too.
fn mtp_cache_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_NC_MTP_CACHE_ONLY").as_deref() != Ok("0"))
}

/// Run one native NemoChonk MTP step for the rows of `segs` (`NMAX` at most) at their positions with
/// inputs `h_in_ptr[n, dim]` and `emb_ptr[n, dim]`. Updates `mtp.h_cur[0..n]` in place.
/// All MTP experts reside permanently in VRAM across 1..N cards (zero CPU overflow).
#[allow(clippy::too_many_arguments)]
unsafe fn run_mtp_step(
    c: &Ctx,
    d: &Dev,
    mtp: &MtpD,
    cfg: &Cfg,
    segs: &[Seg],
    h_in_ptr: u64,
    emb_ptr: u64,
    want_logits: bool,
) -> Res<()> {
    let n = rows_of(segs);
    debug_assert!((1..=NMAX).contains(&n));
    let f = &d.fx;
    let hfx = &d.hfx;
    let dim = cfg.dim;
    let eps = cfg.eps as f32;
    let ix_eps = cfg.ix_eps as f32;
    let mqa_q_dim = cfg.mqa_heads * cfg.mqa_hd;
    let mqa_kv_dim = cfg.mqa_kv_heads * cfg.mqa_hd;
    let e_cnt = cfg.num_experts;
    let top_k = cfg.top_k;
    let lat_dim = cfg.latent_dim;
    let exp_dim = cfg.exp_hidden_dim;
    let nk = n * top_k;
    let (n_i, dim_i, cap_i) = (n as i32, dim as i32, d.score_stride(n));
    let (e_i, k_i, lat_i, exp_i) = (e_cnt as i32, top_k as i32, lat_dim as i32, exp_dim as i32);
    let bpj_w1 = exp_dim.div_ceil(16) as i32;
    let bpj_w2 = lat_dim.div_ceil(16) as i32;
    let bias_in_score = cfg.router_bias_in_score_space as i32;
    let h_first_i = mtp_h_first() as i32;
    let (one_f, one_i, nul) = (1.0f32, 1i32, 0u64);
    put_segs(c, d, segs)?;
    unsafe {
        // 1. Concat + dual RMSNorm -> mtp.linear -> mtp.h_cur
        c.launch(
            f.mtp_cat_norm,
            (n as u32, 2),
            1024,
            0,
            kargs!(
                emb_ptr,
                h_in_ptr,
                mtp.norm_e.ptr,
                mtp.norm_h.ptr,
                eps,
                mtp.cat_p[0].ptr,
                mtp.cat_p[1].ptr,
                nul,
                n_i,
                dim_i,
                h_first_i
            ),
        )?;
        let cat_pl = Planes {
            p0: mtp.cat_p[0].ptr,
            p1: mtp.cat_p[1].ptr,
            p2: mtp.cat_p[1].ptr,
            stride: 2 * dim,
        };
        run_mmaset_nc(c, hfx, f, &mtp.linear, &cat_pl, 2 * dim, n)?;

        // 2. Attention RMSNorm -> DSA MQA
        c.launch(
            f.rmsnorm_planes,
            (n as u32, 1),
            1024,
            0,
            kargs!(
                mtp.h_cur.ptr,
                mtp.attn_norm.ptr,
                eps,
                d.x.ptr,
                d.xp[0].ptr,
                d.xp[1].ptr,
                nul,
                n_i,
                dim_i
            ),
        )?;
        let x_pl = Planes { p0: d.xp[0].ptr, p1: d.xp[1].ptr, p2: d.xp[1].ptr, stride: dim };
        let ds = &mtp.dsa;
        ds.qkv.run(c, hfx, f, &[], d.ev_tp, &x_pl, dim, n)?;

        // without a draft to give, the step only leaves its row in the attention's cache: nothing reads what the layer adds
        let cache_only = !want_logits && mtp_cache_only();
        let sparse = |sg: &Seg| ds.use_sparse && ds.indexer.is_some() && sg.pos + sg.n > cfg.ix_topk && !cache_only;
        let run_sparse = segs.iter().any(sparse);
        let (ix_hd_i, has_ix_i, ik_ptr, ik_cache_ptr) = match &ds.indexer {
            Some(ix) => {
                if run_sparse {
                    c.launch(
                        f.layernorm,
                        (n as u32, 1),
                        256,
                        0,
                        kargs!(
                            d.x.ptr,
                            ix.q_in_norm_w.ptr,
                            ix.q_in_norm_b.ptr,
                            ix_eps,
                            d.q_in_f.ptr,
                            d.q_in_p[0].ptr,
                            d.q_in_p[1].ptr,
                            nul,
                            n_i,
                            dim_i
                        ),
                    )?;
                    let q_pl = Planes { p0: d.q_in_p[0].ptr, p1: d.q_in_p[1].ptr, p2: d.q_in_p[1].ptr, stride: dim };
                    run_mmaset_nc(c, hfx, f, &ix.wq_b, &q_pl, dim, n)?;
                }
                let id_i = cfg.ix_hd as i32;
                c.launch(
                    f.fmv,
                    (cfg.ix_hd.div_ceil(8) as u32, n as u32),
                    256,
                    0,
                    kargs!(ix.wk.ptr, id_i, dim_i, d.x.ptr, d.ik_f.ptr, one_f, n_i),
                )?;
                c.launch(
                    f.layernorm,
                    (n as u32, 1),
                    256,
                    0,
                    kargs!(
                        d.ik_f.ptr,
                        ix.k_norm_w.ptr,
                        ix.k_norm_b.ptr,
                        ix_eps,
                        d.ik_n_f.ptr,
                        nul,
                        nul,
                        nul,
                        n_i,
                        id_i
                    ),
                )?;
                (id_i, 1i32, d.ik_n_f.ptr, ix.ik_cache.ptr)
            }
            None => (0i32, 0i32, nul, nul),
        };
        let kvs_i = mqa_kv_dim as i32;
        for (i, sg) in segs.iter().enumerate() {
            let run_sparse = sparse(sg);
            let at = |b: &Buf, width: usize| b.ptr + (sg.row * width * 4) as u64;
            let own = |b: &Buf, width: usize| b.ptr + (sg.base * width * 2) as u64;
            let cr = d.cr.ptr + (i * 8) as u64;
            let (n, n_i, dsa_grid) = (sg.n, sg.n as i32, sg.pos + sg.n);
            let ik_ptr = if ik_ptr == 0 { 0 } else { at(&d.ik_n_f, cfg.ix_hd) };
            let ik_cache_ptr = if ik_cache_ptr == 0 { 0 } else { ik_cache_ptr + (sg.base * cfg.ix_hd * 2) as u64 };
            let kv_tot = ((n * mqa_kv_dim).max(n * cfg.ix_hd)) as u64;
            c.launch(
                f.dsa_kv_put,
                (kv_tot.div_ceil(256) as u32, 1),
                256,
                0,
                kargs!(
                    at(&d.mk_f, mqa_kv_dim),
                    at(&d.mv_f, mqa_kv_dim),
                    ik_ptr,
                    own(&ds.k_cache, mqa_kv_dim),
                    own(&ds.v_cache, mqa_kv_dim),
                    ik_cache_ptr,
                    cr,
                    n_i,
                    kvs_i,
                    ix_hd_i,
                    has_ix_i
                ),
            )?;
            if cache_only {
                continue;
            }
            if let Some(ix) = &ds.indexer
                && run_sparse
            {
                let w_scale = ((cfg.ix_nh * cfg.ix_hd) as f32).sqrt().recip();
                let ih_i = cfg.ix_nh as i32;
                c.launch(
                    f.fmv,
                    (cfg.ix_nh.div_ceil(8) as u32, n as u32),
                    256,
                    0,
                    kargs!(ix.weights_proj.ptr, ih_i, dim_i, at(&d.x, dim), at(&d.iw_f, cfg.ix_nh), w_scale, n_i),
                )?;
                c.launch(
                    f.dsa_indexer_score,
                    (dsa_grid.div_ceil(8) as u32, n as u32),
                    256,
                    0,
                    kargs!(
                        at(&d.iq_f, cfg.ix_nh * cfg.ix_hd),
                        at(&d.iw_f, cfg.ix_nh),
                        ik_cache_ptr,
                        at(&d.ix_scores, cap_i as usize),
                        cr,
                        n_i,
                        cap_i,
                        ih_i,
                        ix_hd_i
                    ),
                )?;
                let topk_i = cfg.ix_topk as i32;
                c.launch(
                    f.dsa_indexer_select,
                    (n as u32, 1),
                    256,
                    0,
                    kargs!(
                        at(&d.ix_scores, cap_i as usize),
                        at(&d.sel_pos, cfg.ix_topk),
                        at(&d.sel_cnt, 1),
                        cr,
                        n_i,
                        cap_i,
                        topk_i
                    ),
                )?;
            }
            let (nh_i, kvh_i, topk_i, sparse_i) = (
                cfg.mqa_heads as i32,
                cfg.mqa_kv_heads as i32,
                cfg.ix_topk as i32,
                run_sparse as i32,
            );
            c.launch(
                f.dsa_attn,
                (cfg.mqa_heads as u32, n as u32),
                256,
                0,
                kargs!(
                    at(&d.mq_f, mqa_q_dim),
                    own(&ds.k_cache, mqa_kv_dim),
                    own(&ds.v_cache, mqa_kv_dim),
                    at(&d.sel_pos, cfg.ix_topk),
                    at(&d.sel_cnt, 1),
                    at(&d.dsa_o, mqa_q_dim),
                    d.dsa_op[0].ptr + (sg.row * mqa_q_dim * 2) as u64,
                    d.dsa_op[1].ptr + (sg.row * mqa_q_dim * 2) as u64,
                    nul,
                    cr,
                    n_i,
                    nh_i,
                    kvh_i,
                    topk_i,
                    sparse_i
                ),
            )?;
        }
        if cache_only {
            return Ok(());
        }
        let o_pl = Planes { p0: d.dsa_op[0].ptr, p1: d.dsa_op[1].ptr, p2: d.dsa_op[1].ptr, stride: mqa_q_dim };
        ds.wo.run(c, hfx, f, &[], d.ev_tp, &o_pl, mqa_q_dim, n)?;

        // 3. Residual add + FFN RMSNorm -> MoE (4-GPU parallel, 0 CPU overflow)
        c.launch(
            f.add_rmsnorm_planes,
            (n as u32, 1),
            1024,
            0,
            kargs!(
                mtp.h_cur.ptr,
                d.mix_out.ptr,
                nul,
                mtp.ffn_norm.ptr,
                eps,
                d.sc_x.ptr,
                d.sc_xp[0].ptr,
                d.sc_xp[1].ptr,
                nul,
                n_i,
                dim_i
            ),
        )?;
        let sc_pl = Planes { p0: d.sc_xp[0].ptr, p1: d.sc_xp[1].ptr, p2: d.sc_xp[1].ptr, stride: dim };
        let m = &mtp.moe;
        c.launch(
            f.fmv,
            (e_cnt.div_ceil(8) as u32, n as u32),
            256,
            0,
            kargs!(m.gate.ptr, e_i, dim_i, d.sc_x.ptr, d.lg.ptr, one_f, n_i),
        )?;
        run_mmaset_nc(c, hfx, f, &m.down, &sc_pl, dim, n)?;
        // Grouped experts on every card consume lat_f directly.
        let (w1_act_ptr, w2_act_ptr, qp0_ptr, qp1_ptr, y2_ptr) = if n == 1 {
            let ltot = (n * lat_dim) as u64;
            c.launch(
                f.to_planes,
                (ltot.div_ceil(256) as u32, 1),
                256,
                0,
                kargs!(d.lat_f.ptr, d.lat_p[0].ptr, d.lat_p[1].ptr, nul, ltot),
            )?;
            (d.w1_act.ptr, d.w2_act.ptr, d.qp[0].ptr, d.qp[1].ptr, d.y2.ptr)
        } else {
            (nul, nul, nul, nul, nul)
        };
        c.launch(
            f.router_topk_jobs,
            (n as u32, 1),
            256,
            0,
            kargs!(
                d.lg.ptr,
                m.bias.ptr,
                m.w1_tab.ptr,
                m.w2_tab.ptr,
                d.pidx.ptr,
                d.pwt.ptr,
                w1_act_ptr,
                w2_act_ptr,
                qp0_ptr,
                qp1_ptr,
                y2_ptr,
                n_i,
                e_i,
                k_i,
                cfg.routed_scale,
                bias_in_score,
                lat_i,
                exp_i,
                bpj_w1,
                bpj_w2,
                cfg.clamp_scale
            ),
        )?;
        let has_peers = d.remotes.iter().any(|r| r.mtp.is_some());
        if has_peers {
            c.record_event(d.ev_route)?;
            let k16_1 = moe_k16(exp_dim);
            let ks1 = if k16_1 == 1 { 16 } else { 8 };
            let k16_2 = moe_k16(lat_dim);
            let ks2 = if k16_2 == 1 { 16 } else { 8 };
            let zc = p2p_zerocopy();
            let _restore = RestorePrimary(c);
            for rm in &d.remotes {
                let Some(rl) = &rm.mtp else { continue };
                rm.c.current()?;
                rm.c.wait_event(d.ev_route)?;
                if n == 1 {
                    let (pidx_ptr, lp0, lp1) = if zc {
                        (d.pidx.ptr, d.lat_p[0].ptr, d.lat_p[1].ptr)
                    } else {
                        rm.c.copy_from(rm.lat_p[0].ptr, c, d.lat_p[0].ptr, lat_dim * 2)?;
                        rm.c.copy_from(rm.lat_p[1].ptr, c, d.lat_p[1].ptr, lat_dim * 2)?;
                        rm.c.copy_from(rm.pidx.ptr, c, d.pidx.ptr, nk * 4)?;
                        (rm.pidx.ptr, rm.lat_p[0].ptr, rm.lat_p[1].ptr)
                    };
                    rm.c.launch(
                        rm.fx.remote_decode_jobs,
                        (1, 1),
                        32,
                        0,
                        kargs!(
                            pidx_ptr,
                            rl.w1_tab.ptr,
                            rl.w2_tab.ptr,
                            rm.w1_act.ptr,
                            rm.w2_act.ptr,
                            rm.qp[0].ptr,
                            rm.qp[1].ptr,
                            d.y2.ptr,
                            n_i,
                            k_i,
                            lat_i,
                            exp_i,
                            bpj_w1,
                            bpj_w2,
                            cfg.clamp_scale
                        ),
                    )?;
                    let f1_r = match rl.kd.0 {
                        Some(kd) if kd < 2 && exp_pf() => rm.hfx.mmpkp[k16_1][kd],
                        Some(kd) => rm.hfx.mmpk[0][0][k16_1][kd],
                        None => rm.hfx.mmp[0][0][k16_1],
                    };
                    rm.c.launch(
                        f1_r,
                        ((nk * bpj_w1 as usize) as u32, 1),
                        (32 * ks1) as u32,
                        0,
                        kargs!(rm.w1_act.ptr, nk as i32, lp0, lp1, lp1, lat_i, one_i, lat_i),
                    )?;
                    let f2_r = match rl.kd.1 {
                        Some(kd) if kd < 2 && exp_pf() => rm.hfx.mmpkp[k16_2][kd],
                        Some(kd) => rm.hfx.mmpk[0][0][k16_2][kd],
                        None => rm.hfx.mmp[0][0][k16_2],
                    };
                    rm.c.launch(
                        f2_r,
                        ((nk * bpj_w2 as usize) as u32, 1),
                        (32 * ks2) as u32,
                        0,
                        kargs!(rm.w2_act.ptr, nk as i32, rm.qp[0].ptr, rm.qp[1].ptr, rm.qp[1].ptr, exp_i, one_i, exp_i),
                    )?;
                } else {
                    let (pidx_ptr, lat_f_ptr) = if zc {
                        (d.pidx.ptr, d.lat_f.ptr)
                    } else {
                        rm.c.copy_from(rm.pidx.ptr, c, d.pidx.ptr, nk * 4)?;
                        rm.c.copy_from(rm.dec_lat_f.ptr, c, d.lat_f.ptr, n * lat_dim * 4)?;
                        (rm.pidx.ptr, rm.dec_lat_f.ptr)
                    };
                    launch_grouped_experts(
                        rm.c,
                        &rm.hfx,
                        &rm.fx,
                        cfg,
                        n,
                        rl.kd,
                        pidx_ptr,
                        (rl.w1_tab.ptr, rl.w2_tab.ptr),
                        lat_f_ptr,
                        &GroupedRows {
                            act: [&rm.w1_act, &rm.w2_act],
                            pos: &rm.dec_pos,
                            src: &rm.dec_src,
                            xg: &rm.dec_xg,
                            qp: &rm.qp,
                            y2: &d.y2,
                        },
                    )?;
                }
                rm.c.record_event(rm.ev)?;
            }
        }
        let ov_mtp = OvMoeState {
            cpu_staged: false,
            run_cpu_dec: false,
            gpu_runs_host: true,
            has_peers,
            bpj_w1,
            bpj_w2,
            kd_use: m.kd,
            pf_target: None,
            asked: false,
        };
        let ln = &d.lane();
        launch_primary_moe_decode(c, d, ln, m, cfg, n, &ov_mtp)?;
        launch_shared_decode(c, d, ln, 0, m, cfg, &sc_pl, n)?;
        if has_peers {
            for rm in &d.remotes {
                if rm.mtp.is_some() {
                    c.wait_event(rm.ev)?;
                }
            }
        }
        let pos_ptr = if n > 1 { d.dec_pos.ptr } else { nul };
        c.launch(
            f.moe_combine_norm,
            (n as u32, 1),
            256,
            0,
            kargs!(
                d.y2.ptr,
                pos_ptr,
                d.pwt.ptr,
                nul,
                m.norm.ptr,
                eps,
                d.acc_norm.ptr,
                d.acc_p[0].ptr,
                d.acc_p[1].ptr,
                nul,
                n_i,
                k_i,
                lat_i
            ),
        )?;
        let acc_pl = Planes { p0: d.acc_p[0].ptr, p1: d.acc_p[1].ptr, p2: d.acc_p[1].ptr, stride: lat_dim };
        run_mmaset_nc(c, hfx, f, &m.up, &acc_pl, lat_dim, n)?;

        // 4. Residual add (routed + shared) + optional mtp_norm -> lm_head
        if want_logits {
            c.launch(
                f.add_rmsnorm_planes,
                (n as u32, 1),
                1024,
                0,
                kargs!(
                    mtp.h_cur.ptr,
                    d.ffn_out.ptr,
                    d.sh_out.ptr,
                    mtp.norm.ptr,
                    eps,
                    d.fin.ptr,
                    d.fin_p[0].ptr,
                    d.fin_p[1].ptr,
                    nul,
                    n_i,
                    dim_i
                ),
            )?;
            let f_pl = Planes { p0: d.fin_p[0].ptr, p1: d.fin_p[1].ptr, p2: d.fin_p[1].ptr, stride: dim };
            d.head.run(c, hfx, f, &d.remotes, d.ev_tp, &f_pl, dim, n)?;
        } else {
            c.launch(
                f.add_rmsnorm_planes,
                (n as u32, 1),
                1024,
                0,
                kargs!(
                    mtp.h_cur.ptr,
                    d.ffn_out.ptr,
                    d.sh_out.ptr,
                    mtp.norm.ptr,
                    eps,
                    nul,
                    nul,
                    nul,
                    nul,
                    n_i,
                    dim_i
                ),
            )?;
        }
    }
    Ok(())
}

/// Rows of a conversation the draft layer has yet to see that may wait for its next draft.
fn lazy_cap() -> usize {
    if talks::talks() == 1 { MTP_LAZY_CAP } else { 32 }
}

/// The rows of `seat` that wait in `mtp.lazy_h` and `mtp.lazy_e` go through the draft layer.
unsafe fn flush_lazy_mtp(c: &Ctx, d: &mut Dev, cfg: &Cfg, seat: usize, base: usize) -> Res<()> {
    let Some(mtp) = &mut d.mtp else { return Ok(()) };
    let (pos0, len) = std::mem::take(&mut mtp.lazy[seat]);
    let Some(mtp) = &d.mtp else { return Ok(()) };
    for done in (0..len).step_by(4) {
        let at = ((seat * lazy_cap() + done) * cfg.dim * 4) as u64;
        let seg = [Seg { seat, base, row: 0, n: (len - done).min(4), pos: pos0 + done }];
        unsafe { run_mtp_step(c, d, mtp, cfg, &seg, mtp.lazy_h.ptr + at, mtp.lazy_e.ptr + at, false)? };
    }
    Ok(())
}

/// The draft layer sees the rows `sg` the model has read: their streams at `streams`, their embeddings at `emb`. The last
/// one's hidden row waits in `mtp.h_last` for the token after it.
unsafe fn warm_mtp_after_trunk(
    c: &Ctx,
    d: &mut Dev,
    cfg: &Cfg,
    sg: &Seg,
    streams: u64,
    emb: u64,
) -> Res<()> {
    let (cur_pos, n) = (sg.pos, sg.n);
    unsafe { flush_lazy_mtp(c, d, cfg, sg.seat, sg.base)? };
    let Some(mtp) = d.mtp.as_ref() else { return Ok(()) };
    let dim = cfg.dim;
    let nr = cfg.num_residuals;
    let eps = cfg.eps as f32;
    let nul = 0u64;
    let h_last = mtp.h_last.ptr + (sg.seat * dim * 4) as u64;
    let seg = |pos: usize, n: usize| [Seg { row: 0, n, pos, ..*sg }];
    unsafe {
        if mtp_h_post() {
            {
                c.launch(
                    d.fx.wide_readout_norm,
                    (n as u32, 1),
                    1024,
                    0,
                    kargs!(
                        streams,
                        d.wide_readout.ptr,
                        d.norm.ptr,
                        eps,
                        mtp.fin_raw.ptr,
                        nul,
                        nul,
                        nul,
                        nul,
                        0i32,
                        dim as i32,
                        nr as i32
                    ),
                )?;
            }
        } else {
            let tot = (n * dim) as u64;
            c.launch(
                d.fx.wide_read_all,
                (tot.div_ceil(256) as u32, 1),
                256,
                0,
                kargs!(streams, d.wide_readout.ptr, mtp.fin_raw.ptr, n as i32, dim as i32, nr as i32),
            )?;
        }

        // First pair across chunk boundary: `(mtp.h_last, d.emb[0])` at `cur_pos - 1`.
        if cur_pos > 0 {
            run_mtp_step(c, d, mtp, cfg, &seg(cur_pos - 1, 1), h_last, emb, false)?;
        }
        // Remaining pairs inside the chunk: `(fin_raw[i], d.emb[i + 1])` at `cur_pos + i`.
        let mut done = 0usize;
        let total_pairs = n.saturating_sub(1);
        while done < total_pairs {
            let chunk = (total_pairs - done).min(4);
            let h_ptr = mtp.fin_raw.ptr + (done * dim * 4) as u64;
            let e_ptr = emb + ((done + 1) * dim * 4) as u64;
            run_mtp_step(c, d, mtp, cfg, &seg(cur_pos + done, chunk), h_ptr, e_ptr, false)?;
            done += chunk;
        }
        // Save last trunk hidden for the next step.
        cu::memcpy_dtod_async(
            h_last,
            mtp.fin_raw.ptr + ((n - 1) * dim * 4) as u64,
            dim * 4,
            c.stream,
        )
        .map_err(derr)?;
    }
    Ok(())
}

/// The recurrent state's buffers with their copies, and the bytes one conversation has in each.
fn gdp_state<'a>(g: &'a GdpD, sp: &'a GdpSpecBufs, cfg: &Cfg) -> [(&'a Buf, &'a Buf, usize); 4] {
    let (hist, qk) = (cfg.gdp_conv_k.saturating_sub(1) * 4, cfg.gdp_qk_heads * cfg.gdp_qk_hd);
    [
        (&g.s, &sp.s_snap, cfg.gdp_v_heads * cfg.gdp_v_hd * cfg.gdp_qk_hd * 4),
        (&g.conv_q, &sp.conv_q_snap, qk * hist),
        (&g.conv_k, &sp.conv_k_snap, qk * cfg.gdp_nh * hist),
        (&g.conv_v, &sp.conv_v_snap, cfg.gdp_v_heads * cfg.gdp_nh * cfg.gdp_v_hd * hist),
    ]
}

/// A copy of the state of every conversation that has drafts in the pass: without any there is nothing to take back.
unsafe fn snapshot_gdp_state(c: &Ctx, d: &Dev, cfg: &Cfg, segs: &[Seg]) -> Res<()> {
    for l in &d.layers {
        let MixerD::Gdp(g) = &l.mixer else { continue };
        let Some(sp) = &g.spec else { continue };
        for (at, sg) in segs.iter().enumerate().filter(|(_, sg)| sg.n > 1) {
            for (own, snap, len) in gdp_state(g, sp, cfg) {
                unsafe { cu::memcpy_dtod_async(snap.ptr + (at * len) as u64, own.ptr + (sg.seat * len) as u64, len, c.stream).map_err(derr)? };
            }
        }
    }
    Ok(())
}

/// Of the rows of `sg`, conversation `at` of the last pass, the first `keep` stay in its state.
unsafe fn restore_gdp_prefix(c: &Ctx, d: &Dev, cfg: &Cfg, sg: &Seg, at: usize, keep: usize) -> Res<()> {
    let f = &d.fx;
    let q_dim = cfg.gdp_qk_heads * cfg.gdp_qk_hd;
    let k_dim = cfg.gdp_qk_heads * cfg.gdp_nh * cfg.gdp_qk_hd;
    let v_dim = cfg.gdp_v_heads * cfg.gdp_nh * cfg.gdp_v_hd;
    let (qd_i, kd_i, vd_i) = (q_dim as i32, k_dim as i32, v_dim as i32);
    let qkv_tot = (q_dim + k_dim + v_dim) as u64;
    let (qkh_i, vh_i, nh_i) = (
        cfg.gdp_qk_heads as i32,
        cfg.gdp_v_heads as i32,
        cfg.gdp_nh as i32,
    );
    let (ck_i, keep_i) = (cfg.gdp_conv_k as i32, keep as i32);
    let eps = cfg.eps as f32;
    let (has_lb, lb) = match cfg.decay_lower_bound {
        Some(v) => (1i32, v),
        None => (0i32, 0.0f32),
    };
    let nul = 0u64;
    for l in &d.layers {
        if let MixerD::Gdp(g) = &l.mixer {
            let sp = g.spec.as_ref().ok_or("GDP spec buffers missing")?;
            unsafe {
                let state = gdp_state(g, sp, cfg);
                for (own, snap, len) in state {
                    cu::memcpy_dtod_async(own.ptr + (sg.seat * len) as u64, snap.ptr + (at * len) as u64, len, c.stream).map_err(derr)?;
                }
                let [s_own, q_own, k_own, v_own] = state.map(|(own, _, len)| own.ptr + (sg.seat * len) as u64);
                let tape = |b: &Buf, width: usize| b.ptr + (sg.row * width * 4) as u64;
                if keep > 0 {
                    c.launch(
                        f.gdp_conv_silu_qkv,
                        (qkv_tot.div_ceil(256) as u32, 1),
                        256,
                        0,
                        kargs!(
                            tape(&sp.tape_q, q_dim),
                            g.q_conv.ptr,
                            q_own,
                            d.qc_f.ptr,
                            qd_i,
                            tape(&sp.tape_k, k_dim),
                            g.k_conv.ptr,
                            k_own,
                            d.kc_f.ptr,
                            kd_i,
                            tape(&sp.tape_v, v_dim),
                            g.v_conv.ptr,
                            v_own,
                            d.vc_f.ptr,
                            vd_i,
                            keep_i,
                            ck_i,
                            nul,
                            nul,
                            nul
                        ),
                    )?;
                    c.launch(
                        f.gdp_scan,
                        (cfg.gdp_v_heads as u32, 1),
                        512,
                        0,
                        kargs!(
                            nul,
                            d.kc_f.ptr,
                            d.vc_f.ptr,
                            nul,
                            tape(&sp.tape_decay, cfg.gdp_v_heads),
                            tape(&sp.tape_beta, cfg.gdp_v_heads * cfg.gdp_nh),
                            g.a_log.ptr,
                            g.dt_bias.ptr,
                            g.o_norm.ptr,
                            s_own,
                            nul,
                            nul,
                            nul,
                            nul,
                            keep_i,
                            qkh_i,
                            vh_i,
                            nh_i,
                            eps,
                            has_lb,
                            lb
                        ),
                    )?;
                }
            }
        }
    }
    Ok(())
}

/// The rows' embeddings: the tokens', or the pictures' where `pic` has one.
fn embed<'a>(m: &Model, ids: &[u32], pic: impl Fn(usize) -> Option<&'a [f32]>) -> Vec<f32> {
    let dim = m.cfg.dim;
    let mut emb = vec![0f32; ids.len() * dim];
    for (i, (&id, row)) in ids.iter().zip(emb.chunks_exact_mut(dim)).enumerate() {
        match pic(i) {
            Some(p) => row.copy_from_slice(p),
            None => m.embed(id, row),
        }
    }
    emb
}

fn card() -> Res<&'static Ctx> {
    let c = super::super::ctx().ok_or("no card")?;
    c.current()?;
    Ok(c)
}

/// The recurrent state of a seat as it was behind the first `pos` tokens, in the host's memory.
struct Mark {
    pos: usize,
    host: HostArena,
}

impl Dev {
    /// What a seat has beside its keys and values: where it lies, and its bytes.
    fn own_state(&self, cfg: &Cfg, seat: usize) -> Vec<(u64, usize)> {
        let (hist, qk) = (cfg.gdp_conv_k.saturating_sub(1) * 4, cfg.gdp_qk_heads * cfg.gdp_qk_hd);
        let mut all = Vec::new();
        for l in &self.layers {
            let MixerD::Gdp(g) = &l.mixer else { continue };
            for (b, len) in [
                (&g.s, cfg.gdp_v_heads * cfg.gdp_v_hd * cfg.gdp_qk_hd * 4),
                (&g.conv_q, qk * hist),
                (&g.conv_k, qk * cfg.gdp_nh * hist),
                (&g.conv_v, cfg.gdp_v_heads * cfg.gdp_nh * cfg.gdp_v_hd * hist),
            ] {
                all.push((b.ptr + (seat * len) as u64, len));
            }
        }
        if let Some(m) = &self.mtp {
            all.push((m.h_last.ptr + (seat * cfg.dim * 4) as u64, cfg.dim * 4));
        }
        all.retain(|a| a.1 > 0);
        all
    }

    /// The conversation in `seat` can come back to where it stands now.
    fn mark(&mut self, c: &Ctx, cfg: &Cfg, seat: usize) -> Res<()> {
        let state = self.own_state(cfg, seat);
        let pos = self.stood[seat];
        if self.marks[seat].is_none() {
            let host = HostArena::new(state.iter().map(|s| s.1).sum())?;
            self.marks[seat] = Some(Mark { pos, host });
        }
        let Some(mark) = &mut self.marks[seat] else { return Ok(()) };
        mark.pos = pos;
        let mut at = 0;
        for (from, len) in state {
            // SAFETY: nobody reads it before the stream is through.
            unsafe { get_async(mark.host.host_mut(at, len).ok_or("no room for a mark")?, from, c.stream)? };
            at += len;
        }
        Ok(())
    }

    /// The keys and values of a conversation go to where its seat is now.
    fn move_talk(&self, c: &Ctx, cfg: &Cfg, mv: &crate::glm_loop_talks::Move) -> Res<()> {
        let kv = cfg.mqa_kv_heads * cfg.mqa_hd * 2;
        let of = |ds: &DsaD| {
            let ix = ds.indexer.as_ref().map(|ix| (ix.ik_cache.ptr, cfg.ix_hd * 2));
            [Some((ds.k_cache.ptr, kv)), Some((ds.v_cache.ptr, kv)), ix].into_iter().flatten().collect::<Vec<_>>()
        };
        let trunk = self.layers.iter().filter_map(|l| if let MixerD::Dsa(ds) = &l.mixer { Some(&**ds) } else { None });
        for (ptr, per) in trunk.chain(self.mtp.iter().map(|m| &m.dsa)).flat_map(of) {
            // it goes down, maybe into its own place: a piece no longer than the way never lies over itself
            let piece = if mv.to < mv.from { (mv.from - mv.to).min(mv.len) } else { mv.len };
            for at in (0..mv.len).step_by(piece.max(1)) {
                let (n, by) = (piece.min(mv.len - at), |p: usize| ptr + ((p + at) * per) as u64);
                unsafe { cu::memcpy_dtod_async(by(mv.to), by(mv.from), n * per, c.stream).map_err(derr)? };
            }
        }
        Ok(())
    }

    /// Between two layers of a long prompt the cards have to be through with the first one.
    fn aside(&mut self, c: &Ctx) -> Res<()> {
        if self.spanning && !self.mixed {
            span::still(c, self)?;
            self.mixed = true;
        }
        Ok(())
    }

    /// Rows `rows` of a prompt, no more than go in one block: each segment by itself, all in the same launches.
    #[allow(clippy::too_many_arguments)]
    fn block(&mut self, c: &Ctx, m: &Model, segs: &[Seg], emb: &[f32], wants: &[bool], out: &mut [Vec<f32>]) -> Res<()> {
        let (dim, wide) = (m.cfg.dim, m.cfg.num_residuals * m.cfg.dim * 4);
        if self.promoter.is_some() {
            drain_ready_promos(c, self)?;
        }
        unsafe {
            cu::memcpy_htod_async(self.emb.ptr, emb, c.stream).map_err(derr)?;
            put_segs(c, self, segs)?;
            run_step(c, self, m.layers, m.cfg, segs, None, false, false, false)?;
            for sg in segs {
                let (streams, emb) = (self.streams.ptr + (sg.row * wide) as u64, self.emb.ptr + (sg.row * dim * 4) as u64);
                warm_mtp_after_trunk(c, self, m.cfg, sg, streams, emb)?;
            }
            for (sg, (_, out)) in segs.iter().zip(wants.iter().zip(out)).filter(|(_, (w, _))| **w) {
                read_out(c, self, m.cfg, self.streams.ptr, sg.row + sg.n - 1, 1)?;
                out.resize(self.vocab, 0.0);
                cu::memcpy_dtoh_async(out, self.logits.ptr, c.stream).map_err(derr)?;
            }
        }
        // the next rows take the place of these
        c.sync()?;
        if prof() && rows_of(segs) > NMAX {
            prof_report_big(rows_of(segs));
        }
        Ok(())
    }

    fn read_parts(&mut self, c: &Ctx, m: &Model, parts: &[(usize, usize, &Part)], between: &mut dyn FnMut(&mut Self) -> Res<()>) -> Res<Vec<Vec<f32>>> {
        let (cfg, dim) = (m.cfg, m.cfg.dim);
        let (mut segs, mut emb) = (Vec::new(), Vec::new());
        for &(seat, base, p) in parts {
            segs.push(Seg { seat, base, row: emb.len() / dim, n: p.ids.len(), pos: p.pos });
            emb.extend(embed(m, &p.ids, |i| p.pics.iter().find(|r| r.0 == i).map(|r| &r.1[..])));
        }
        let n = rows_of(&segs);
        let mut out = vec![Vec::new(); parts.len()];
        if n > NMAX && self.span.is_some() && !self.spanning {
            if self.promoter.is_some() {
                drain_ready_promos(c, self)?;
            }
            pool::prompt(c, self, m.layers, cfg, n)?;
            (self.spanning, self.mixed) = (true, false);
            let ran = unsafe { span::run(c, self, m.layers, cfg, &emb, &segs, between) };
            self.spanning = false;
            ran?;
            for (sg, (part, out)) in segs.iter().zip(parts.iter().zip(&mut out)) {
                let follow = if self.mtp.is_some() { sg.n } else { 0 };
                for r0 in (0..follow).step_by(self.rows) {
                    let k = self.rows.min(sg.n - r0);
                    let at = Seg { row: 0, n: k, pos: sg.pos + r0, ..*sg };
                    unsafe {
                        cu::memcpy_htod_async(self.emb.ptr, &emb[(sg.row + r0) * dim..(sg.row + r0 + k) * dim], c.stream).map_err(derr)?;
                        let (streams, emb) = (span::streams_at(self, cfg, sg.row + r0), self.emb.ptr);
                        warm_mtp_after_trunk(c, self, cfg, &at, streams, emb)?;
                    }
                }
                if part.2.want {
                    out.resize(self.vocab, 0.0);
                    unsafe {
                        read_out(c, self, cfg, span::streams_at(self, cfg, 0), sg.row + sg.n - 1, 1)?;
                        cu::memcpy_dtoh_async(out, self.logits.ptr, c.stream).map_err(derr)?;
                    }
                }
            }
            c.sync()?;
        } else {
            let most = if self.big.is_some() { span::score_rows(self.rows) } else { NMAX };
            let mut r0 = 0;
            while r0 < n {
                if r0 > 0 && !self.spanning {
                    between(self)?;
                }
                // the last rows of a long one go as a small step, whose launches are other ones
                let k = if n - r0 > NMAX { most.min(n - r0) } else { n - r0 };
                let (mut at, mut wants, mut whose) = (Vec::new(), Vec::new(), Vec::new());
                for (i, s) in segs.iter().enumerate() {
                    let (a, z) = (s.row.max(r0), (s.row + s.n).min(r0 + k));
                    if a < z {
                        at.push(Seg { row: a - r0, n: z - a, pos: s.pos + a - s.row, ..*s });
                        wants.push(parts[i].2.want && z == s.row + s.n);
                        whose.push(i);
                    }
                }
                let mut said = vec![Vec::new(); at.len()];
                self.block(c, m, &at, &emb[r0 * dim..(r0 + k) * dim], &wants, &mut said)?;
                for ((i, l), _) in whose.into_iter().zip(said).zip(wants).filter(|w| w.1) {
                    out[i] = l;
                }
                r0 += k;
            }
        }
        Ok(out)
    }
}

impl Stack for Dev {
    const NAME: &'static str = "mistral_large5 on CUDA";
    type M<'a> = Model<'a>;

    fn build(m: &Model<'_>) -> Res<Self> {
        let c = card()?;
        let mut d = build(c, &mut c.st.lock().unwrap(), m.g, m.layers, m.cfg)?;
        d.host = lanes::host(&d);
        d.second = lanes::second(c, &d, m.cfg);
        Ok(d)
    }

    fn seats(&mut self) -> &mut Seats {
        &mut self.seats
    }

    fn spans(&self) -> [usize; 2] {
        match (&self.span, &self.big) {
            (Some(s), _) => [s.rows, self.rows],
            (None, Some(_)) => [span::score_rows(self.rows); 2],
            (None, None) => [NMAX, 1],
        }
    }

    fn drafts(&self) -> bool {
        self.mtp.is_some() && spec_on()
    }

    fn sit(&mut self, m: &Model<'_>, seq: u64, fresh: bool, end: usize, keep: &[u64]) -> Res<Option<usize>> {
        let Some((seat, mv)) = self.seats.take(seq, fresh, end, keep) else { return Ok(None) };
        let c = card()?;
        self.aside(c)?;
        pool::talk(c, self, m.layers, m.cfg, self.seats.high(), fresh)?;
        if let Some(mv) = mv {
            self.move_talk(c, m.cfg, &mv)?;
        }
        if fresh {
            for (at, len) in self.own_state(m.cfg, seat) {
                unsafe { cu::memset_d8_async(at, 0, len, c.stream).map_err(derr)? };
            }
            self.stood[seat] = 0;
            if let Some(mark) = &mut self.marks[seat] {
                mark.pos = 0;
            }
            if let Some(mtp) = &mut self.mtp {
                mtp.lazy[seat] = (0, 0);
            }
        }
        Ok(Some(seat))
    }

    fn stands(&self, seat: usize) -> usize {
        self.stood[seat]
    }

    fn back(&mut self, m: &Model<'_>, seat: usize, pos: usize) -> Res<bool> {
        let state = self.own_state(m.cfg, seat);
        let Some(mark) = self.marks[seat].as_ref().filter(|k| k.pos == pos && pos > 0) else { return Ok(false) };
        let c = card()?;
        let mut at = 0;
        for (to, len) in state {
            let from = mark.host.host_read(at, len).ok_or("a mark without its rows")?;
            unsafe { cu::memcpy_htod_async(to, from, c.stream).map_err(derr)? };
            at += len;
        }
        // the copy is written again as soon as the prompt is read
        c.sync()?;
        self.stood[seat] = pos;
        if let Some(mtp) = &mut self.mtp {
            mtp.lazy[seat] = (0, 0);
        }
        Ok(true)
    }

    fn draft(&mut self, m: &Model<'_>, rows: &[Draft]) -> Res<Vec<(u32, f32)>> {
        let (c, n, dim) = (card()?, rows.len(), m.cfg.dim);
        self.aside(c)?;
        for r in rows.iter().filter(|r| r.after.is_none()) {
            unsafe { flush_lazy_mtp(c, self, m.cfg, r.seat, r.base)? };
        }
        let d = &*self;
        let mtp = d.mtp.as_ref().ok_or("no draft layer")?;
        let ids: Vec<u32> = rows.iter().map(|r| r.token).collect();
        let emb = embed(m, &ids, |_| None);
        let segs: Vec<Seg> = rows.iter().enumerate().map(|(row, r)| Seg { seat: r.seat, base: r.base, row, n: 1, pos: r.pos }).collect();
        let from = |r: &Draft| match r.after {
            Some(j) => mtp.h_cur.ptr + (j * dim * 4) as u64,
            None => mtp.h_last.ptr + (r.seat * dim * 4) as u64,
        };
        let mut said = vec![0u32; 2 * n];
        unsafe {
            cu::memcpy_htod_async(mtp.emb_mtp.ptr, &emb, c.stream).map_err(derr)?;
            let h_in = if let [r] = rows {
                from(r)
            } else {
                for (i, r) in rows.iter().enumerate() {
                    cu::memcpy_dtod_async(mtp.h_batch.ptr + (i * dim * 4) as u64, from(r), dim * 4, c.stream).map_err(derr)?;
                }
                mtp.h_batch.ptr
            };
            run_mtp_step(c, d, mtp, m.cfg, &segs, h_in, mtp.emb_mtp.ptr, true)?;
            let vocab = d.vocab as i32;
            argmax(c, d, n)?;
            let probs = d.argmax_ids.ptr + (n * 4) as u64;
            c.launch(d.fx.pick_chance, (n as u32, 1), 1024, 0, kargs!(d.logits.ptr, d.argmax_ids.ptr, probs, vocab))?;
            cu::memcpy_dtoh_async(&mut said, d.argmax_ids.ptr, c.stream).map_err(derr)?;
        }
        c.sync()?;
        Ok((0..n).map(|i| (said[i], f32::from_bits(said[n + i]))).collect())
    }

    fn check(&mut self, m: &Model<'_>, segs: &[Seg], ids: &[u32], greedy: bool) -> Res<(Vec<u32>, LogitRows)> {
        let (c, d, cfg, n) = (card()?, self, m.cfg, ids.len());
        d.aside(c)?;
        // a prompt nobody reads on gives its memory back
        if !d.spanning && d.read_at.is_some_and(|t| t.elapsed() > std::time::Duration::from_secs(2)) {
            pool::prompt_read(d)?;
            d.read_at = None;
        }
        let t_step = std::time::Instant::now();
        if d.promoter.is_some() {
            drain_ready_promos(c, d)?;
        }
        let drafts = segs.iter().any(|s| s.n > 1);
        if drafts && d.layers.iter().any(|l| matches!(&l.mixer, MixerD::Gdp(g) if g.spec.is_none())) {
            return Err("drafts without a way back".into());
        }
        let emb = embed(m, ids, |_| None);
        let has_cpu_dec_path = d.layers.iter().any(|l| matches!(&l.ffn, FfnD::Moe(m) if m.has_cpu_dec));
        let can_graph = n == 1 && talks::talks() == 1 && !has_cpu_dec_path && d.remotes.is_empty() && nc_graphs_on();
        let mut picks = Vec::new();
        let mut logits = LogitRows::None;
        unsafe {
            cu::memcpy_htod_async(d.emb.ptr, &emb, c.stream).map_err(derr)?;
            put_segs(c, d, segs)?;
            if drafts {
                snapshot_gdp_state(c, d, cfg, segs)?;
            }
            let timed = kt_step();
            if timed {
                super::super::kt_start();
            }
            if can_graph {
                let grid = (segs[0].pos + 1).next_power_of_two().clamp(8, d.cap);
                let key = (n, 1, grid);
                if !d.graphs.contains_key(&key) {
                    let dd: &Dev = d;
                    let exec = capture(c, || run_step(c, dd, m.layers, cfg, segs, Some(grid), true, false, false))?;
                    d.graphs.insert(key, GraphRec { exec, sig: vec![n as u64, 1, grid as u64] });
                }
                curesult(cs::cuGraphLaunch(d.graphs[&key].exec, c.stream), "graph launch")?;
            } else {
                run_step(c, d, m.layers, cfg, segs, None, true, n > 1, drafts)?;
            }
            if greedy {
                picks.resize(n, 0);
                argmax(c, d, n)?;
                cu::memcpy_dtoh_async(&mut picks, d.argmax_ids.ptr, c.stream).map_err(derr)?;
            } else {
                let t_copy = stat_each().then(|| c.sync().map(|()| std::time::Instant::now())).transpose()?;
                logits = logits_to_host(c, d, n)?;
                if let Some(t) = t_copy {
                    c.sync()?;
                    stat_ns(7, t);
                }
            }
            let t_tail = std::time::Instant::now();
            c.sync()?;
            if timed {
                super::super::kt_stop_as("nemochonk");
            }
            stat_ns(5, t_tail);
        }
        if let Some(p) = d.promoter.as_ref().filter(|_| stat_each()) {
            eprint!("line={:?} ", p.inflight);
        }
        stat_step(n, t_step);
        if prof() && n == 1 && (DEC_CALLS.fetch_add(1, Ordering::Relaxed) + 1) % 64 == 0 {
            prof_report_dec();
        }
        for s in segs {
            d.stood[s.seat] = s.pos + s.n;
        }
        maybe_save_profile(d, n);
        Ok((picks, logits))
    }

    fn keep(&mut self, m: &Model<'_>, sg: &Seg, at: usize, keep: usize, own: bool) -> Res<()> {
        let (c, d, cfg, dim) = (card()?, self, m.cfg, m.cfg.dim);
        // it may lie elsewhere than when the pass ran
        let sg = &Seg { base: d.seats.base(sg.seat), ..*sg };
        if keep == 0 || keep > sg.n {
            return Err(format!("{keep} of {} rows hold", sg.n));
        }
        if keep < sg.n {
            unsafe { restore_gdp_prefix(c, d, cfg, sg, at, keep)? };
        }
        d.stood[sg.seat] = sg.pos + keep;
        if d.mtp.is_none() {
            return Ok(());
        }
        let row = |b: &Buf, r: usize| b.ptr + (r * dim * 4) as u64;
        let copy = |to: u64, from: u64, n: usize| unsafe { cu::memcpy_dtod_async(to, from, n * dim * 4, c.stream).map_err(derr) };
        // the hidden rows of the check, and the embeddings it took
        if own {
            let Some(mtp) = &d.mtp else { return Ok(()) };
            // the first draft was made from the row before
            if keep > 1 {
                let seg = [Seg { row: 0, n: keep - 1, ..*sg }];
                unsafe { run_mtp_step(c, d, mtp, cfg, &seg, row(&mtp.fin_raw, sg.row), row(&d.emb, sg.row + 1), false)? };
            }
        } else {
            let (pos0, len) = d.mtp.as_ref().map_or((0, 0), |k| k.lazy[sg.seat]);
            if len > 0 && (pos0 + len + 1 != sg.pos || len + keep > lazy_cap()) {
                unsafe { flush_lazy_mtp(c, d, cfg, sg.seat, sg.base)? };
            }
            let Some(mtp) = &mut d.mtp else { return Ok(()) };
            let (pos0, len) = mtp.lazy[sg.seat];
            let to = sg.seat * lazy_cap() + len;
            copy(row(&mtp.lazy_h, to), row(&mtp.h_last, sg.seat), 1)?;
            if keep > 1 {
                copy(row(&mtp.lazy_h, to + 1), row(&mtp.fin_raw, sg.row), keep - 1)?;
            }
            copy(row(&mtp.lazy_e, to), row(&d.emb, sg.row), keep)?;
            mtp.lazy[sg.seat] = (if len == 0 { sg.pos - 1 } else { pos0 }, len + keep);
        }
        let Some(mtp) = &d.mtp else { return Ok(()) };
        copy(row(&mtp.h_last, sg.seat), row(&mtp.fin_raw, sg.row + keep - 1), 1)
    }

    fn read(&mut self, m: &Model<'_>, parts: &[(usize, usize, &Part)], between: &mut dyn FnMut(&mut Self) -> Res<()>) -> Res<Vec<Vec<f32>>> {
        let c = card()?;
        self.aside(c)?;
        if let Some(t) = &mut self.topics {
            t.begin_prompt();
            self.places.lock().unwrap().forget_predictions();
            // Growing a prompt can evict experts before the first layer
            // reports its new picks. Keep heat and residency, not forecasts.
            for layer in &self.layers {
                if let FfnD::Moe(m) = &layer.ffn
                    && let Some(cache) = &m.cache
                {
                    let mut cache = cache.lock().unwrap();
                    cache.ahead.clear();
                    cache.told = 0;
                }
            }
        }
        let said = self.read_parts(c, m, parts, between)?;
        for (seat, _, p) in parts {
            self.stood[*seat] = p.pos + p.ids.len();
            if p.want {
                self.mark(c, m.cfg, *seat)?;
            }
        }
        c.sync()?;
        if !self.spanning {
            self.read_at = Some(std::time::Instant::now());
            if parts.iter().all(|(_, _, p)| p.pos + p.ids.len() >= p.end) {
                pool::prompt_read(self)?;
                self.read_at = None;
            }
        }
        maybe_save_profile(self, parts.iter().map(|p| p.2.ids.len()).sum());
        Ok(said)
    }

    fn rest(&mut self) {
        self.spanning = false;
        if let Ok(c) = card() {
            let _ = span::still(c, self);
        }
    }
}

static CARD: Card<Dev> = Card::new();

/// Room on a card for the pictures' tower ([`pool::pictures`]); before the model is on the cards there is enough.
pub(in crate::gpu_cuda) fn picture_room(g: &Globals, layers: &[Layer], cfg: &Cfg, bytes: usize, at: Option<i32>) {
    CARD.with(g.model.uid(), |d| {
        if let Err(e) = card().and_then(|c| pool::pictures(c, d, layers, cfg, bytes, at)) {
            tracing::warn!("mistral_large5 on CUDA: no room for a picture ({e})");
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub(in crate::gpu_cuda) fn forward(
    g: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    seq: u64,
    ids: &[u32],
    pos: usize,
    want: bool,
    logits: &mut Vec<f32>,
    media: Option<&crate::nemochonk_vision::Media>,
) -> Result<(), No> {
    if !super::super::enabled() {
        return Err(No::Card);
    }
    CARD.forward(&Model { g, layers, cfg }, seq, ids, pos, want, logits, media)
}

pub(in crate::gpu_cuda) fn round(g: &Globals, layers: &[Layer], cfg: &Cfg, r: Round) -> Result<Check, No> {
    if r.pos == 0 || !super::super::enabled() || !spec_on() {
        return Err(No::Card);
    }
    CARD.round(&Model { g, layers, cfg }, r)
}

pub(in crate::gpu_cuda) fn drew(g: &Globals, layers: &[Layer], cfg: &Cfg, seq: u64, keep: usize) {
    CARD.drew(&Model { g, layers, cfg }, seq, keep);
}

pub(in crate::gpu_cuda) fn holds(seq: u64) -> bool {
    crate::glm_loop_talks::holds(seq)
}

impl crate::nemochonk::HostRows for HostArena {
    fn floats(&self, n: usize) -> &[f32] {
        let bytes = self.host_read(0, n * 4).expect("rows the check has written");
        // SAFETY: plain numbers in a block of the driver's, which begins on a page.
        unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), n) }
    }
}

/// The logits of `n` rows on their way to memory the card writes by itself: there once the stream is through.
fn logits_to_host(c: &Ctx, d: &mut Dev, n: usize) -> Res<LogitRows> {
    let len = n * d.vocab;
    // a block nobody draws from any more, or one more
    let free = d.logits_host.iter().position(|a| Arc::strong_count(a) == 1).or_else(|| {
        d.logits_host.push(Arc::new(HostArena::new(talks::rows() * d.vocab * 4).ok()?));
        Some(d.logits_host.len() - 1)
    });
    let Some(host) = free.map(|i| &d.logits_host[i]) else {
        let mut v = vec![0f32; len];
        // SAFETY: the numbers stay where they are until the caller has waited for the stream.
        unsafe { cu::memcpy_dtoh_async(&mut v, d.logits.ptr, c.stream) }.map_err(derr)?;
        return Ok(LogitRows::Own(v));
    };
    // SAFETY: nobody else holds the block, which has room for the most rows a check takes.
    unsafe { get_async(host.host_mut(0, len * 4).ok_or("no room for the logits")?, d.logits.ptr, c.stream)? };
    Ok(LogitRows::Held(host.clone(), 0, len))
}

struct ProfileWriter {
    tx: Option<std::sync::mpsc::SyncSender<Profile>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl ProfileWriter {
    fn new(path: std::path::PathBuf) -> Option<Self> {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let handle = std::thread::Builder::new().name("nc-profile".into()).spawn(move || {
            while let Ok(profile) = rx.recv() {
                if let Err(e) = save_nc_profile(&path, &profile) {
                    tracing::warn!("cannot save routing profile {}: {e}", path.display());
                }
            }
        }).ok()?;
        Some(Self { tx: Some(tx), thread: Some(handle) })
    }
}

impl Drop for ProfileWriter {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

fn maybe_save_profile(d: &mut Dev, n_toks: usize) {
    let prev = d.prof_step;
    d.prof_step = d.prof_step.saturating_add(n_toks as u64);
    if prev != 0 && d.prof_step / 32 == prev / 32 {
        return;
    }
    if let Some(tx) = d.profile_writer.as_ref().and_then(|w| w.tx.as_ref()) {
        // Counts are cumulative: skip a checkpoint if the disk is behind.
        if !matches!(tx.try_send(snapshot(&d.layers)), Err(std::sync::mpsc::TrySendError::Disconnected(_))) {
            return;
        }
        d.profile_writer = None;
    }
    // No writer thread, or it failed.
    if let Some(path) = nc_profile_save_path() {
        let _ = save_nc_profile(&path, &snapshot(&d.layers));
    }
}

#[cfg(test)]
#[test]
fn profile_writer_drains_before_the_final_save() {
    let dir = std::env::temp_dir().join(format!("cmf-nc-profile-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let p = dir.join("counts.nc_profile");
    let writer = ProfileWriter::new(p.clone()).unwrap();
    for i in 1..=3 {
        writer.tx.as_ref().unwrap().send(vec![(1, vec![0, i, 9])]).unwrap();
    }
    drop(writer);
    assert_eq!(load_nc_profile(&p, 2, 3).unwrap(), [[0, 0, 0], [0, 3, 9]]);
    std::fs::remove_file(p).unwrap();
    std::fs::remove_dir(dir).unwrap();
}

pub(in crate::gpu_cuda) fn cache_stats() -> (u64, u64, u64, u64) {
    let all = CARD.look(|d| {
        let (mut hits, mut misses, mut promos) = (0u64, 0u64, 0u64);
        for ld in &d.layers {
            if let FfnD::Moe(m) = &ld.ffn
                && let Some(cmtx) = &m.cache
            {
                let cache = cmtx.lock().unwrap();
                hits += cache.hits;
                misses += cache.misses;
                promos += cache.promotions;
            }
        }
        (hits, misses, promos)
    });
    let (hits, misses, promos) = all.unwrap_or_default();
    (hits, misses, promos, PREFETCH_SENT.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::{prefill_active_mask, size_slots, slots_by_size, slots_by_use};

    #[test]
    fn compact_slots_fit_more_experts_without_increasing_the_budget() {
        let page = 4096;
        let mut need = vec![vec![33 * page, 33 * page], vec![64 * page]];
        let room = [64 * page, 66 * page];
        let used = [vec![3, 2], vec![4]];
        size_slots(&mut need, 64 * page, true);
        let plan = slots_by_size(&need, Some(&used), &room, usize::MAX);
        assert_eq!(plan.iter().flatten().flatten().count(), 3);
        for (card, limit) in plan.iter().zip(room) {
            assert!(card.iter().flatten().sum::<usize>() <= limit);
        }
        size_slots(&mut need, 64 * page, false);
        assert_eq!(need, [vec![36 * page, 36 * page], vec![64 * page]]);
        let coarse = slots_by_size(&need, Some(&used), &room, usize::MAX);
        assert_eq!(coarse.iter().flatten().flatten().count(), 2);
        let mut varied = vec![(1..=64).map(|i| i * page).collect()];
        size_slots(&mut varied, 64 * page, true);
        assert!(varied[0].iter().enumerate().all(|(i, &b)| b == (i + 1).next_multiple_of(4) * page));
    }

    #[test]
    fn slots_go_where_the_experts_are_used() {
        // the five most used of all: four of the first layer, one of the second
        let (a, b) = ([9u64, 8, 7, 6, 1, 0], [5u64, 0, 1, 0, 0, 0]);
        assert_eq!(slots_by_use(&[&a, &b], 5), [4.0, 1.0]);
        // more slots than experts ever used: the rest is shared evenly
        assert_eq!(slots_by_use(&[&a, &b], 11), [7.0, 4.0]);
        assert_eq!(slots_by_use(&[&[0; 4], &[0; 4]], 6), [3.0, 3.0]);
    }

    #[test]
    fn prefill_active_mask_ignores_oob_and_marks_picked() {
        let mask = prefill_active_mask(&[0, 3, -1, 9, 3, 5], 6);
        assert_eq!(mask, vec![true, false, false, true, false, true]);
    }
}
