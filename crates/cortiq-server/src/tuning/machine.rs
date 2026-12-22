//! What the auto-tune knows of the computer and the model before it starts.

use crate::AppState;
use crate::settings::{CardChoice, Choices, Control, VramModel, estimate_vram_model};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// The computer, the model and what the engine chose for itself in the start
/// the search began from.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Facts {
    pub system: String,
    pub cpu: String,
    /// Cores and threads of the processor.
    pub cores: usize,
    pub threads: usize,
    pub ram_mb: Option<u64>,
    pub cards: Vec<CardChoice>,
    /// The cards that hold the model, by index.
    pub active: Vec<usize>,
    /// Memory the engine may use on the cards, where it is counted.
    pub card_limit_mb: Option<u64>,
    /// The backend as the page names it (CUDA, Vulkan, Metal), empty on the processor.
    pub api: String,
    pub card: String,
    pub model: String,
    pub params: u64,
    pub layers: usize,
    pub weights: String,
    pub size: VramModel,
    pub model_context: usize,
    pub context: usize,
    pub slots: usize,
    pub workers: usize,
    pub choices: Choices,
    /// From the program's start to the open port.
    pub load_ms: u64,
}

impl Facts {
    /// The value of `device` that gives the backend in use.
    pub fn device(&self) -> &'static str {
        match self.api.as_str() {
            "" => "0",
            "CUDA" => "cuda",
            _ => "wgpu",
        }
    }
}

fn read_line(path: &str, key: &str) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    let line = text.lines().find(|l| l.starts_with(key))?;
    Some(line.split_once(':')?.1.trim().to_string())
}

fn sysctl(name: &str) -> Option<String> {
    let out = std::process::Command::new("sysctl").args(["-n", name]).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!text.is_empty()).then_some(text)
}

/// The processor's name and its cores.
fn processor() -> &'static (String, usize) {
    static SEEN: OnceLock<(String, usize)> = OnceLock::new();
    SEEN.get_or_init(|| {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        if cfg!(target_os = "macos") {
            let cores = sysctl("hw.physicalcpu").and_then(|n| n.parse().ok()).unwrap_or(threads);
            return (sysctl("machdep.cpu.brand_string").unwrap_or_default(), cores);
        }
        if cfg!(windows) {
            return (std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_default(), threads);
        }
        let name = read_line("/proc/cpuinfo", "model name").or_else(|| read_line("/proc/cpuinfo", "Hardware"));
        // Threads that share a core name the same list.
        let mut cores = std::collections::BTreeSet::new();
        for n in 0..4096 {
            match std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{n}/topology/thread_siblings_list")) {
                Ok(list) => cores.insert(list),
                Err(_) => break,
            };
        }
        (name.unwrap_or_default(), if cores.is_empty() { threads } else { cores.len().min(threads) })
    })
}

/// The facts of this start.
pub async fn facts(st: &AppState, c: &Control) -> Facts {
    let status = st.runtime.status().await;
    let model = st.runtime.model();
    let device = crate::device(st, &status);
    let text = |k: &str| device[k].as_str().unwrap_or("").to_string();
    let (cpu, cores) = processor().clone();
    let shown = device["cards"].as_array().cloned().unwrap_or_default();
    let index = |v: &serde_json::Value| v["index"].as_u64().unwrap_or(0) as usize;
    let cards = if c.choices.cards.is_empty() {
        let card = |v: &serde_json::Value| CardChoice {
            index: index(v),
            name: v["name"].as_str().unwrap_or("").to_string(),
            memory_total_mb: v["memory_total_mb"].as_u64().unwrap_or(0),
        };
        shown.iter().map(card).collect()
    } else {
        c.choices.cards.clone()
    };
    Facts {
        system: format!("{} {}", std::env::consts::OS, std::env::consts::ARCH),
        cpu,
        cores,
        threads: c.choices.threads.max(1),
        ram_mb: cortiq_engine::fcd::physical_total_bytes().map(|b| b >> 20),
        cards,
        active: shown.iter().filter(|v| v["active"] == true).map(index).collect(),
        card_limit_mb: megabytes(&device["memory_limit_mb"]),
        api: text("api"),
        card: text("name"),
        model: st.model_id(),
        params: model.total_param_count() as u64,
        layers: model.arch().num_layers,
        weights: crate::dashboard::weights(model)
            .as_array()
            .into_iter()
            .flatten()
            .map(|w| format!("{} {:.0} %", w["format"].as_str().unwrap_or(""), w["share"].as_f64().unwrap_or(0.0) * 100.0))
            .collect::<Vec<_>>()
            .join(", "),
        size: estimate_vram_model(model),
        model_context: st.info.model_context,
        context: st.info.context_window,
        slots: st.slots.n_slots(),
        workers: cortiq_engine::pool::Pool::effective_threads(),
        choices: c.choices.clone(),
        load_ms: c.load_ms,
    }
}

/// The card's memory in use, where it is counted.
pub async fn card_memory_mb(st: &AppState) -> Option<u64> {
    let status = st.runtime.status().await;
    megabytes(&crate::device(st, &status)["memory_used_mb"])
}

fn megabytes(v: &serde_json::Value) -> Option<u64> {
    v.as_f64().map(|n| n as u64).filter(|n| *n > 0)
}
