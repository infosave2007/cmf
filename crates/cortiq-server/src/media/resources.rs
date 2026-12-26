//! Live hardware resource snapshot, best-GPU selection for auxiliary media
//! jobs, and per-model memory forecasting.

use super::makers::Kind;
use serde::Serialize;
use std::sync::atomic::{AtomicBool, Ordering};

/// Memory snapshot of one visible GPU; a figure nobody could tell is `None`,
/// never 0.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CardMem {
    pub index: usize,
    pub name: String,
    pub total_mb: Option<u64>,
    pub used_mb: Option<u64>,
    pub free_mb: Option<u64>,
}

/// Live GPU + host RAM snapshot returned alongside media endpoints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Hardware {
    pub gpu_api: Option<String>,
    pub unified_memory: bool,
    pub cards: Vec<CardMem>,
    /// The card with the most free memory among those jobs may use.
    pub best_card: Option<usize>,
    pub best_free_vram_mb: Option<u64>,
    pub ram_total_mb: Option<u64>,
    pub ram_available_mb: Option<u64>,
}

/// Static memory model for a generator file; the UI adds resolution/duration
/// overhead according to `scale_kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct MemorySpec {
    pub base_mb: u64,
    pub workspace_mb: u64,
    pub scale_kind: &'static str,
}

/// Pick the card with the most free VRAM. On ties, prefer higher index so
/// auxiliary jobs stay off card 0 where primary chat weights and KV cache live.
/// Cards whose free memory is not known do not take part.
pub fn pick_best_from_cards(cards: &[CardMem]) -> Option<&CardMem> {
    cards.iter().filter(|c| c.free_mb.is_some()).max_by_key(|c| (c.free_mb, c.index))
}

/// The cards the server was given (`CMF_CUDA_DEVICES`, else
/// `CMF_CUDA_DEVICE`); `None`: all of them.
fn allowed(list: Option<&str>, one: Option<&str>) -> Option<Vec<usize>> {
    let list = list.map(str::trim).unwrap_or_default();
    if list.eq_ignore_ascii_case("all") {
        return None;
    }
    let named: Vec<usize> = list.split(',').filter_map(|x| x.trim().parse().ok()).collect();
    if !named.is_empty() {
        return Some(named);
    }
    one.and_then(|v| v.trim().parse().ok()).map(|i| vec![i])
}

/// The card a job is sent to: the emptiest of several. `None`: the job goes
/// where the server's own settings send it (one card, or a card whose free
/// memory is not known).
fn choose(cards: &[CardMem]) -> Option<&CardMem> {
    (cards.len() > 1 && cards.iter().all(|c| c.free_mb.is_some())).then(|| pick_best_from_cards(cards)).flatten()
}

/// Set for a server whose process computes nothing (`alone`): the memory is
/// asked of the driver, and no device is brought up for the question.
static IDLE: AtomicBool = AtomicBool::new(false);

pub fn loads_nothing() {
    IDLE.store(true, Ordering::Relaxed);
}

/// The API and the cards jobs may use.
fn cards() -> (Option<String>, Vec<CardMem>) {
    let (gpu_api, inv) = if IDLE.load(Ordering::Relaxed) {
        let inv = cortiq_engine::gpu::cards_idle();
        (inv.cards.first().map(|c| c.api.clone()), inv)
    } else {
        let api = cortiq_engine::gpu::active_device_label().and_then(|label| label.rsplit_once(" / ").map(|(_, api)| api.to_string()));
        (api, cortiq_engine::gpu::cards_info(0, &[]))
    };
    let var = |k: &str| std::env::var(k).ok();
    let given = (gpu_api.as_deref() == Some("CUDA")).then(|| allowed(var("CMF_CUDA_DEVICES").as_deref(), var("CMF_CUDA_DEVICE").as_deref())).flatten();
    let cards = inv
        .cards
        .into_iter()
        .filter(|c| given.as_ref().is_none_or(|g| g.contains(&c.index)))
        .map(|c| {
            let total_mb = c.memory_total_mb.or(c.memory_limit_mb).filter(|&mb| mb > 0);
            let used_mb = c.memory_used_mb;
            let free_mb = total_mb.zip(used_mb).map(|(t, u)| t.saturating_sub(u));
            CardMem { index: c.index, name: c.name, total_mb, used_mb, free_mb }
        })
        .collect();
    (gpu_api, cards)
}

/// Query current GPU memory per card and host RAM availability.
pub fn snapshot() -> Hardware {
    let (gpu_api, cards) = cards();
    let best = pick_best_from_cards(&cards);
    let best_card = best.map(|c| c.index);
    let best_free_vram_mb = best.and_then(|c| c.free_mb);
    // (a Mac's jobs run on Metal unless told otherwise, also when this
    // process has no device of its own)
    let idle_mac = gpu_api.is_none() && IDLE.load(Ordering::Relaxed) && !std::env::var("CMF_GPU").is_ok_and(|v| v == "0");
    let unified_memory = cfg!(target_os = "macos") && (gpu_api.as_deref() == Some("Metal") || idle_mac);
    let ram_total_mb = cortiq_engine::fcd::physical_total_bytes().map(|b| b >> 20);
    let ram_available_mb = cortiq_engine::fcd::available_ram_bytes().map(|b| b >> 20);
    Hardware { gpu_api, unified_memory, cards, best_card, best_free_vram_mb, ram_total_mb, ram_available_mb }
}

/// Choose the device for an auxiliary job: optional CUDA card ordinal override
/// plus a human-readable device label for progress reporting (none when this
/// process does not know it).
pub fn pick_device_for_job() -> (Option<usize>, Option<String>) {
    if let Some(idx) = std::env::var("CMF_MEDIA_CUDA_DEVICE").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
        return (Some(idx), Some(format!("GPU {idx}")));
    }
    let (api, cards) = cards();
    if api.as_deref() == Some("CUDA")
        && let Some(best) = choose(&cards)
    {
        return (Some(best.index), Some(format!("GPU {} · {}", best.index, best.name)));
    }
    match (api, cards.first()) {
        (Some(api), Some(card)) => (None, Some(format!("{} · {api}", card.name))),
        (Some(api), None) => (None, Some(api)),
        (None, _) if IDLE.load(Ordering::Relaxed) => (None, None),
        (None, _) => (None, Some("CPU".to_string())),
    }
}

/// Estimate base weights + baseline workspace memory for a generator file.
pub fn estimate_spec(kind: Kind, file_bytes: u64) -> MemorySpec {
    let file_mb = file_bytes.div_ceil(1 << 20);
    match kind {
        Kind::Transcript => MemorySpec { base_mb: (file_mb * 125 / 100).max(128), workspace_mb: 256, scale_kind: "fixed" },
        Kind::Speech => MemorySpec { base_mb: (file_mb * 120 / 100).max(256), workspace_mb: 512, scale_kind: "fixed" },
        Kind::Model3d => MemorySpec { base_mb: (file_mb * 120 / 100).max(512), workspace_mb: 1280, scale_kind: "fixed" },
        Kind::Upscale => MemorySpec { base_mb: (file_mb * 115 / 100).max(512), workspace_mb: 640, scale_kind: "upscale" },
        Kind::Picture => MemorySpec { base_mb: (file_mb * 115 / 100).max(512), workspace_mb: 768, scale_kind: "picture" },
        Kind::Music => MemorySpec { base_mb: (file_mb * 115 / 100).max(512), workspace_mb: 896, scale_kind: "music" },
        Kind::Video => MemorySpec { base_mb: (file_mb * 115 / 100).max(1024), workspace_mb: 1536, scale_kind: "video" },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(index: usize, total_mb: u64, used_mb: u64) -> CardMem {
        let free_mb = Some(total_mb.saturating_sub(used_mb));
        CardMem { index, name: format!("GPU-{index}"), total_mb: Some(total_mb), used_mb: Some(used_mb), free_mb }
    }

    /// Metal and shared-memory adapters tell no size; `nvidia-smi` may be
    /// missing.
    fn untold(index: usize, total_mb: Option<u64>) -> CardMem {
        CardMem { index, name: format!("GPU-{index}"), total_mb, used_mb: None, free_mb: None }
    }

    #[test]
    fn a_card_of_unknown_memory_gives_no_figure_and_no_choice() {
        assert_eq!(pick_best_from_cards(&[untold(0, None)]), None);
        assert_eq!(choose(&[untold(0, Some(32494)), untold(1, Some(32494))]), None);
        assert_eq!(choose(&[card(0, 32494, 28292), untold(1, Some(32494))]), None);
        assert_eq!(choose(&[card(0, 32494, 28292)]), None);
        assert_eq!(choose(&[card(0, 32494, 28292), card(2, 32494, 100)]).map(|c| c.index), Some(2));
    }

    #[test]
    fn jobs_keep_to_the_servers_cards() {
        assert_eq!(allowed(None, None), None);
        assert_eq!(allowed(Some("all"), Some("2")), None);
        assert_eq!(allowed(Some(" 0, 1 "), Some("2")), Some(vec![0, 1]));
        assert_eq!(allowed(Some(""), Some("2")), Some(vec![2]));
        assert_eq!(allowed(Some("0"), None), Some(vec![0]));
    }

    #[test]
    fn picks_card_with_most_free_vram_and_breaks_ties_away_from_zero() {
        let cards = [card(0, 32494, 28292), card(1, 32494, 21646), card(2, 32494, 21646), card(3, 32494, 21646)];
        assert_eq!(pick_best_from_cards(&cards).map(|c| c.index), Some(3));

        let unequal = [card(0, 32494, 10000), card(1, 32494, 2000), card(2, 32494, 15000)];
        assert_eq!(pick_best_from_cards(&unequal).map(|c| c.index), Some(1));

        assert_eq!(pick_best_from_cards(&[]), None);
    }

    #[test]
    fn estimates_memory_per_kind() {
        let asr = estimate_spec(Kind::Transcript, 260_249_088);
        assert!(asr.base_mb >= 300 && asr.workspace_mb == 256 && asr.scale_kind == "fixed");

        let tiny = estimate_spec(Kind::Transcript, 1024);
        assert_eq!(tiny.base_mb, 128);

        let vid = estimate_spec(Kind::Video, 12_995_518_035);
        assert!(vid.base_mb > 14_000 && vid.workspace_mb == 1536 && vid.scale_kind == "video");

        let pic = estimate_spec(Kind::Picture, 3_268_006_509);
        assert_eq!(pic.scale_kind, "picture");

        let mus = estimate_spec(Kind::Music, 5_964_483_710);
        assert_eq!(mus.scale_kind, "music");

        let up = estimate_spec(Kind::Upscale, 2_337_284_096);
        assert_eq!(up.scale_kind, "upscale");
    }
}
