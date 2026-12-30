//! Facade for GPU backends: a single call entry point for qtensor/pipeline/
//! linear_core. Job types and the threshold are canonical HERE; behind the
//! facade dispatch goes to a platform backend:
//!   - `gpu_metal` (Apple Silicon, unified memory + no-copy buffers);
//!   - `gpu_wgpu` (C1: Vulkan/DX12/Metal — NVIDIA/Radeon/Intel/Apple,
//!     weights resident in VRAM), available under `--features gpu`.
//!
//! Runtime selection via `CMF_GPU`: `1` — native Metal (macOS) or wgpu
//! (other OSes); `wgpu` — force wgpu (including for the local
//! Metal-via-wgpu parity test). Any backend refusal — `false` and the honest
//! CPU path, no partial results.

use cortiq_core::CmfModel;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// Packed, f32-only Embryo model consumed by the resident Vulkan graph.
///
/// This is deliberately a separate representation from `CmfModel`: the
/// Embryo graph owns one contiguous device copy and never dereferences the
/// mmap or asks the ordinary per-op residency path for a tensor.  `meta`
/// contains byte-free element offsets into `weights`; `UINT_MAX` marks an
/// absent optional matrix.  The builder lives in `pipeline.rs`, where the
/// architecture-specific weight types are visible.
pub struct EmbryoGraphModel {
    pub id: u64,
    /// The card the packing thread was pinned to: its copy lives there.
    pub device: Option<usize>,
    pub hidden: usize,
    pub intermediate: usize,
    pub vocab: usize,
    pub layers: usize,
    pub phase_heads: usize,
    pub nphase: usize,
    pub phase_dv: usize,
    pub anchor_q_heads: usize,
    pub anchor_kv_heads: usize,
    pub anchor_head_dim: usize,
    pub rotary_dim: usize,
    /// The frequencies of the rotary pairs: the wide path rotates by the absolute
    /// position and the host writes those angles per token.
    pub rope_freq: Vec<f32>,
    pub max_seq: usize,
    pub cluster_count: usize,
    pub cluster_size: usize,
    pub phase_state_len: usize,
    pub state_stride: usize,
    pub kv_stride: usize,
    pub norm_gemma: bool,
    pub phase_mass: f32,
    pub weights: Vec<f32>,
    pub meta: Vec<u32>,
    pub lm_head: Vec<f32>,
    /// The wide token path: matrices and head in the file's f16 or q8_2f, read
    /// by `gpu_wgpu/embryo_wide.wgsl`. `weights` then holds only the small tensors.
    pub wide: bool,
    pub wide_q8: bool,
    pub mats: Packed,
    pub lm_head_packed: Packed,
    pub clusters: Vec<f32>,
    pub final_norm: Vec<f32>,
    pub inv_freq: Vec<f32>,
    /// Natively bounded anchors (`swa_sink_v1`): every anchor layer owns a
    /// ring of `anchor_window` raw keys/values instead of a `max_seq` KV
    /// plane, so `kv_stride` is the ring size, `kv_layers` counts the
    /// anchors, and no position cap applies (the operator has none).
    pub bounded: bool,
    /// Layers that own a KV/ring slot of `kv_stride` f32 (all layers for
    /// the legacy full anchor — offsets are `layer·kv_stride` — or the
    /// bounded anchors only).
    pub kv_layers: usize,
    /// Recurrent (phase or GDN) layers — the state buffer holds one
    /// `state_stride` per such layer; anchors own none.
    pub state_layers: usize,
    pub anchor_window: usize,
    pub anchor_sink: usize,
    /// vmf_phase mixer layers (kind 0/1) in the stack.
    pub phase_layers: usize,
    /// GatedDeltaNet mixer layers (kind 4) in the stack; their geometry
    /// is `gdn_heads` (nv), `gdn_k_heads` (nk), `gdn_dk`, `gdn_dv`,
    /// `gdn_kk` (conv taps) — header words 24..29 of `meta`.
    pub gdn_layers: usize,
    pub gdn_heads: usize,
    pub gdn_k_heads: usize,
    pub gdn_dk: usize,
    pub gdn_dv: usize,
    pub gdn_kk: usize,
    /// How the anchor rings are stored on the device (`CMF_EMBRYO_RING`).
    /// The Metal graph honours it; CUDA and wgpu keep f32 rings.
    pub ring: crate::bounded::RingMode,
}

/// The bytes of one device buffer, gathered at the upload: a mapped file's
/// matrices are read from the mapping then and never copied on the host.
#[derive(Default)]
pub struct Packed {
    len: usize,
    parts: Vec<(usize, Piece)>,
}

enum Piece {
    Own(Vec<u8>),
    /// The first bytes of a tensor of the file.
    Mapped(Arc<CmfModel>, usize, usize),
}

impl Piece {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Own(b) => b,
            Self::Mapped(m, idx, n) => &m.entry_bytes(&m.tensors[*idx])[..*n],
        }
    }
}

impl Packed {
    /// Put a piece at the next multiple of 16 bytes; its offset comes back.
    fn add(&mut self, piece: Piece) -> usize {
        let off = self.len.next_multiple_of(16);
        self.len = off + piece.bytes().len();
        self.parts.push((off, piece));
        off
    }

    pub fn own(&mut self, bytes: Vec<u8>) -> usize {
        self.add(Piece::Own(bytes))
    }

    /// The first `n` bytes of a mapped tensor (`None`: it owns its values).
    pub fn tensor(&mut self, t: &crate::qtensor::QTensor, n: usize) -> Option<usize> {
        let (model, idx) = t.mapped()?;
        Some(self.add(Piece::Mapped(model.clone(), idx, n)))
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The pieces and their offsets; the bytes between them mean nothing.
    pub fn parts(&self) -> impl Iterator<Item = (usize, &[u8])> {
        self.parts.iter().map(|(off, p)| (*off, p.bytes()))
    }

    fn same_as(&self, o: &Self) -> bool {
        self.len == o.len
            && self.parts.len() == o.parts.len()
            && self.parts().zip(o.parts()).all(|((i, a), (j, b))| i == j && a.len() == b.len() && (a.as_ptr() == b.as_ptr() || a == b))
    }
}

static EMBRYO_MODELS: std::sync::Mutex<Vec<std::sync::Weak<EmbryoGraphModel>>> = std::sync::Mutex::new(Vec::new());

/// The device copy goes with its last pipeline.
impl Drop for EmbryoGraphModel {
    fn drop(&mut self) {
        let pin = CUR_DEV.with(|c| c.replace(self.device));
        #[cfg(feature = "cuda")]
        crate::gpu_cuda::embryo_graph_model_drop(self.id);
        #[cfg(target_os = "macos")]
        crate::gpu_metal::embryo::embryo_graph_model_drop(self.id);
        #[cfg(feature = "gpu")]
        crate::gpu_wgpu::embryo_graph_model_drop(self.id);
        CUR_DEV.with(|c| c.set(pin));
    }
}

impl EmbryoGraphModel {
    /// This model, or the same one a live pipeline already holds: the slots of
    /// a server, its router probe and the memory's probe then read one copy of
    /// the weights on the card.
    pub fn shared(self) -> Arc<Self> {
        let mut live = EMBRYO_MODELS.lock().unwrap_or_else(|e| e.into_inner());
        live.retain(|w| w.strong_count() > 0);
        if let Some(m) = live.iter().filter_map(|w| w.upgrade()).find(|m| m.same_as(&self)) {
            return m;
        }
        let m = Arc::new(self);
        live.push(Arc::downgrade(&m));
        m
    }

    /// Every field but the id, floats by their bits.
    fn same_as(&self, o: &Self) -> bool {
        fn bits(a: &[f32], b: &[f32]) -> bool {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
        }
        // Named in full: a new field has to be placed here to compile.
        let Self {
            id: _, device, hidden, intermediate, vocab, layers, phase_heads, nphase, phase_dv, anchor_q_heads, anchor_kv_heads,
            anchor_head_dim, rotary_dim, rope_freq, max_seq, cluster_count, cluster_size, phase_state_len, state_stride,
            kv_stride, norm_gemma, phase_mass, weights, meta, lm_head, wide, wide_q8, mats, lm_head_packed, clusters,
            final_norm, inv_freq, bounded, kv_layers, state_layers, anchor_window, anchor_sink, phase_layers, gdn_layers,
            gdn_heads, gdn_k_heads, gdn_dk, gdn_dv, gdn_kk, ring,
        } = self;
        let sizes = [
            (hidden, &o.hidden), (intermediate, &o.intermediate), (vocab, &o.vocab), (layers, &o.layers),
            (phase_heads, &o.phase_heads), (nphase, &o.nphase), (phase_dv, &o.phase_dv),
            (anchor_q_heads, &o.anchor_q_heads), (anchor_kv_heads, &o.anchor_kv_heads),
            (anchor_head_dim, &o.anchor_head_dim), (rotary_dim, &o.rotary_dim), (max_seq, &o.max_seq),
            (cluster_count, &o.cluster_count), (cluster_size, &o.cluster_size), (phase_state_len, &o.phase_state_len),
            (state_stride, &o.state_stride), (kv_stride, &o.kv_stride), (kv_layers, &o.kv_layers),
            (state_layers, &o.state_layers), (anchor_window, &o.anchor_window), (anchor_sink, &o.anchor_sink),
            (phase_layers, &o.phase_layers), (gdn_layers, &o.gdn_layers), (gdn_heads, &o.gdn_heads),
            (gdn_k_heads, &o.gdn_k_heads), (gdn_dk, &o.gdn_dk), (gdn_dv, &o.gdn_dv), (gdn_kk, &o.gdn_kk),
        ];
        let flags = [(norm_gemma, &o.norm_gemma), (wide, &o.wide), (wide_q8, &o.wide_q8), (bounded, &o.bounded)];
        let floats = [
            (rope_freq, &o.rope_freq), (final_norm, &o.final_norm), (inv_freq, &o.inv_freq), (clusters, &o.clusters),
            (weights, &o.weights), (lm_head, &o.lm_head),
        ];
        *device == o.device
            && *ring == o.ring
            && sizes.iter().all(|(a, b)| a == b)
            && flags.iter().all(|(a, b)| a == b)
            && phase_mass.to_bits() == o.phase_mass.to_bits()
            && *meta == o.meta
            && floats.iter().all(|(a, b)| bits(a, b))
            && mats.same_as(&o.mats)
            && lm_head_packed.same_as(&o.lm_head_packed)
    }

    /// Fused q/k/v projection width of the GDN mixer (`2·nk·dk + nv·dv`).
    pub fn gdn_c_dim(&self) -> usize {
        2 * self.gdn_k_heads * self.gdn_dk + self.gdn_heads * self.gdn_dv
    }
}

/// Words in the resident graph's `meta` header before the per-layer
/// records (64 words each). Shared by the host packer and the encoder.
pub const EMBRYO_META_HEADER: usize = 32;

/// Positions one chunked-prefill submit of the resident Embryo graph
/// covers (the shader's `CMAX`; the chunk window of the scratch buffer is
/// sized by it).
pub const EMBRYO_CHUNK_MAX: usize = 64;

/// `n` contiguous prompt positions (`rows` = n × hidden embeddings from
/// `position`) through the resident Embryo graph in one submit; logits of
/// the last position. False = refused before any device work (the caller
/// keeps the per-position path), or the sequence went cold.
pub fn forward_embryo_graph_chunk(
    model: &Arc<EmbryoGraphModel>,
    kv_id: u64,
    rows: &[f32],
    position: usize,
    n: usize,
    logits: &mut Vec<f32>,
) -> bool {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::forward_embryo_graph_chunk(model, kv_id, rows, position, n, logits);
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::embryo::forward_embryo_graph_chunk(model, kv_id, rows, position, n, logits);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::forward_embryo_graph_chunk(model, kv_id, rows, position, n, logits);
    }
    let _ = (model, kv_id, rows, position, n, logits);
    false
}

/// The router's φ probe on the resident Embryo graph: `n` embedded rows
/// from `position` through layers `0..=upto`; `out` gets every row's
/// hidden after `upto` (`n × hidden`). False = this backend has no probe
/// path or refused it before any device work (the caller walks positions).
/// The sequence's device state is left partial: reset it afterwards.
pub fn probe_embryo_graph_rows(
    model: &Arc<EmbryoGraphModel>,
    kv_id: u64,
    rows: &[f32],
    position: usize,
    n: usize,
    upto: usize,
    out: &mut Vec<f32>,
) -> bool {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::probe_embryo_graph_rows(model, kv_id, rows, position, n, upto, out);
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::embryo::probe_embryo_graph_rows(model, kv_id, rows, position, n, upto, out);
    }
    let _ = (model, kv_id, rows, position, n, upto, out);
    false
}

/// Park the resident Embryo sequence `kv_id` (the router probe's) for the
/// lane that serves the probed request ([`adopt_embryo_graph_rows`]): its
/// device buffers change hands, nothing is copied. Returns the ticket and
/// the sequence's next position; the previously parked sequence is freed.
/// None = nothing parked (another backend, or no sequence there).
pub fn park_embryo_graph_seq(model: &Arc<EmbryoGraphModel>, kv_id: u64) -> Option<(u64, usize)> {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::park_embryo_graph_seq(model, kv_id);
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::embryo::park_embryo_graph_seq(model, kv_id);
    }
    let _ = (model, kv_id);
    None
}

/// Make the parked probe sequence `ticket` (layers `0..from` over
/// positions `0..n`, every later layer cold) the resident sequence
/// `kv_id` and run `rows` — the hiddens after layer `from - 1` — through
/// layers `from..`: the sequence then stands at `n`. False = refused (the
/// caller starts fresh).
pub fn adopt_embryo_graph_rows(
    model: &Arc<EmbryoGraphModel>,
    kv_id: u64,
    ticket: u64,
    rows: &[f32],
    n: usize,
    from: usize,
) -> bool {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::adopt_embryo_graph_rows(model, kv_id, ticket, rows, n, from);
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::embryo::adopt_embryo_graph_rows(model, kv_id, ticket, rows, n, from);
    }
    let _ = (model, kv_id, ticket, rows, n, from);
    false
}

/// Keep a device copy of the resident Embryo sequence `kv_id` as it stands
/// in its head `slot` — the router probe at the end of the framed system
/// turn (slot 0), a chat lane at the turns its next request starts with —
/// for [`restore_embryo_graph_head`]. False = nothing kept.
pub fn keep_embryo_graph_head(model: &Arc<EmbryoGraphModel>, kv_id: u64, slot: u8) -> bool {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::keep_embryo_graph_head(model, kv_id, slot);
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::embryo::keep_embryo_graph_head(model, kv_id, slot);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::keep_embryo_graph_head(model, kv_id, slot);
    }
    let _ = (model, kv_id, slot);
    false
}

/// Start the resident Embryo sequence `kv_id` from its head `slot`; its end
/// position comes back. None = it has none.
pub fn restore_embryo_graph_head(model: &Arc<EmbryoGraphModel>, kv_id: u64, slot: u8) -> Option<usize> {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::restore_embryo_graph_head(model, kv_id, slot);
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::embryo::restore_embryo_graph_head(model, kv_id, slot);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::restore_embryo_graph_head(model, kv_id, slot);
    }
    let _ = (model, kv_id, slot);
    None
}

/// Free the device copies of sequence `kv_id`: its pipeline is gone.
pub fn drop_embryo_graph_heads(kv_id: u64) {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::drop_embryo_graph_heads(kv_id);
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::embryo::drop_embryo_graph_heads(kv_id);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::drop_embryo_graph_heads(kv_id);
    }
    let _ = kv_id;
}

/// Bytes the resident Embryo graph holds on the device for a sequence:
/// `(recurrent state, anchor KV/ring)`. None when the sequence has no
/// device image (host path, or not started yet). This is the measured
/// long-context claim of the resident path — a bounded genome reports
/// the same two numbers at every context depth.
pub fn embryo_device_state_bytes(kv_id: u64) -> Option<(u64, u64)> {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::embryo_device_state_bytes(kv_id);
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::embryo::embryo_device_state_bytes(kv_id);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::embryo_device_state_bytes(kv_id);
    }
    let _ = kv_id;
    None
}

/// Does this directory entry count as WEIGHT in the device placement
/// heuristics (layer prefix, live-weight budget, `serve` replicas vs
/// split)? On a genome file only the trunk does: skill tensors replace
/// trunk tensors of the same shape inside their own lane, so counting
/// them would give the backbone of F1 another GPU prefix than F0's
/// (NF-7). Other files keep the historical whole-directory count.
pub fn counts_as_placement_weight(model: &CmfModel, name: &str) -> bool {
    model.header.genome.is_none() || cortiq_core::knowledge::is_trunk_tensor(name)
}

/// Weight bytes the placement heuristics budget for `model`: the trunk's
/// payload on a genome file ([`counts_as_placement_weight`]), the whole
/// mapped file otherwise (the historical measure) but for the tables no card takes.
pub fn placement_weight_bytes(model: &CmfModel) -> u64 {
    if model.header.genome.is_none() {
        // the n-gram tables of a Qwen4 stack stay in the host's memory: a card holds the rest
        let host: u64 = model.tensors.iter().filter(|t| t.name.contains(".ngram_embedding.shard_")).map(|t| t.nbytes).sum();
        return (model.primary_bytes().len() as u64).saturating_sub(host);
    }
    model
        .tensors
        .iter()
        .filter(|t| counts_as_placement_weight(model, &t.name))
        .map(|t| t.nbytes)
        .sum()
}

/// Next position of the resident Embryo sequence `kv_id` (`Some(n)` = the
/// device holds positions `0..n` of it), `None` when the device holds no
/// initialized image of that sequence — the host owns it (or none began).
pub fn embryo_device_next_position(kv_id: u64) -> Option<usize> {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::embryo_device_next_position(kv_id);
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::embryo::embryo_device_next_position(kv_id);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::embryo_device_next_position(kv_id);
    }
    let _ = kv_id;
    None
}

thread_local! {
    /// Index of the current forward layer (−1 = outside a numbered layer:
    /// lm_head/embed — always allowed). The pipeline sets it before
    /// each layer so that the GPU/CPU layer-split works.
    static CUR_LAYER: Cell<i64> = const { Cell::new(-1) };
    /// Inside `cpu_scope` every GPU gate reports disabled: the timed CPU
    /// arm of a probe (and a class that lost its probe) must run PURE
    /// CPU, or inner per-op hooks would re-enter the GPU and poison the
    /// comparison.
    static CPU_ONLY: Cell<bool> = const { Cell::new(false) };
    /// "This op paid a one-off cost" (weight upload / first pipeline
    /// build): backends set it, `probe_record` discards the sample so
    /// only steady-state timings compete.
    static PROBE_COLD: Cell<bool> = const { Cell::new(false) };
}

/// RAII form of `cpu_scope`, used when a device-prefix graph hands a whole
/// remainder of the forward pass to the host. Without a guard around that
/// tail, its ordinary per-op hooks re-entered the GPU and streamed the rest of
/// an over-size model through the residency arena, defeating the prefix's VRAM
/// bound at the driver-allocation level.
pub struct CpuScopeGuard(bool);

impl Drop for CpuScopeGuard {
    fn drop(&mut self) {
        CPU_ONLY.with(|c| c.set(self.0));
    }
}

pub fn enter_cpu_scope() -> CpuScopeGuard {
    let previous = CPU_ONLY.with(|c| c.replace(true));
    CpuScopeGuard(previous)
}

/// Temporarily turn the CPU-only gate back ON inside a held
/// [`enter_cpu_scope`] (the host tail holds one for its per-op layers).
/// The pooled tail's own device frames are explicitly device-owned — the
/// same escape hatch the MiniCPM prepared frame documents — and must not be
/// declined by the surrounding scope. Restores the previous flag on drop.
pub fn gpu_scope<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            CPU_ONLY.with(|c| c.set(self.0));
        }
    }
    let prev = CPU_ONLY.with(|c| c.replace(false));
    let restore = Restore(prev);
    let out = f();
    drop(restore);
    out
}

/// Run `f` with the GPU gates off on this thread (pure-CPU arm).
pub fn cpu_scope<R>(f: impl FnOnce() -> R) -> R {
    let _restore = enter_cpu_scope();
    f()
}

/// Capture CPU-only placement before dispatching whole operators to workers.
/// `cpu_scope` is thread-local, while a MoE panel worker calls QTensor again;
/// without inheritance, which expert happened to land on the caller changed
/// its precision/backend from run to run.
pub(crate) fn inherit_cpu_scope() -> impl Fn() -> Option<CpuScopeGuard> + Copy {
    let on = CPU_ONLY.get();
    move || on.then(enter_cpu_scope)
}

/// Backends: name the device once at init. The probe cache is keyed by
/// it, because a verdict is a property of THIS silicon and nothing else.
/// First writer wins: a process runs one backend, and on the rare host
/// where two initialize, the one that came up first is the one in use.
pub fn probe_set_device(label: &str) {
    let _ = DEVICE_LABEL.set(label.to_string());
}

fn device_label() -> &'static str {
    DEVICE_LABEL.get().map(String::as_str).unwrap_or("unknown")
}

static DEVICE_LABEL: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Somewhere this process may write small caches.
///
/// `std::env::temp_dir()` is NOT that place on Android: with no `TMPDIR`
/// it answers `/tmp`, which does not exist in an app sandbox, and every
/// write fails silently — measured, after the pipeline cache appeared to
/// work in a shell (where `TMPDIR=/data/local/tmp`) and did nothing at
/// all in the app. The loader points this at the model's own directory,
/// which is somewhere the caller already writes.
static CACHE_DIR: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

/// Loader: name a directory this process can write to. First call wins.
pub fn set_cache_dir(dir: std::path::PathBuf) {
    let _ = CACHE_DIR.set(dir);
}

/// Same directory, for the backends.
pub fn cache_dir_pub() -> std::path::PathBuf {
    cache_dir()
}

fn cache_dir() -> std::path::PathBuf {
    if let Some(d) = CACHE_DIR.get() {
        return d.clone();
    }
    match std::env::var_os("TMPDIR") {
        Some(t) => std::path::PathBuf::from(t),
        None => std::env::temp_dir(),
    }
}

/// Where decided verdicts are remembered between runs. `CMF_PROBE_CACHE`
/// overrides the path; `0` disables the cache entirely.
fn probe_cache_path() -> Option<std::path::PathBuf> {
    match std::env::var("CMF_PROBE_CACHE") {
        Ok(v) if v == "0" => None,
        Ok(v) => Some(std::path::PathBuf::from(v)),
        Err(_) => Some(cache_dir().join("cortiq-gpu-probe.tsv")),
    }
}

/// One line per decided class: `version \t device \t class \t winner`.
/// A different engine build or a different device simply does not match,
/// so a stale file is inert rather than wrong.
fn probe_cache_key_named(class: &str) -> String {
    format!(
        "{}\t{}\t{}",
        env!("CARGO_PKG_VERSION"),
        device_label(),
        class
    )
}

const CLASS_NAMES: [&str; 8] = [
    "ffn",
    "matvec",
    "matmat",
    "qkv-batch",
    "matmat-wide",
    "lm-head",
    "gemm-nt",
    // MoE has a different residency policy from a dense FFN. In
    // particular, an out-of-core Metal MoE block can become viable after a
    // dense `ffn` probe has (correctly) decided that ordinary per-op FFNs
    // lose. Never let that remembered verdict suppress the separate path.
    "moe",
];

/// Adopt every verdict this device already reached in an earlier run.
///
/// Probing is not cheap and it is not free of consequences: on a
/// Snapdragon 778G the three deciding classes took **three minutes of
/// wall clock** before the first token, every process, and in the phone
/// app that was the whole first answer — 209.6 s for 25 tokens against
/// 10.5 s on the CPU path. The verdict itself was the same every time.
/// Paying to rediscover it is the defect; the answer is to write it down.
fn probe_cache_load() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some(path) = probe_cache_path() else {
            return;
        };
        // Unit tests share this process and its default cache path; a
        // verdict left by an earlier run would decide a class before the
        // arbitration tests get to watch it alternate. Tests that mean to
        // exercise the cache point `CMF_PROBE_CACHE` at their own file.
        if cfg!(test) && std::env::var("CMF_PROBE_CACHE").is_err() {
            return;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            return;
        };
        probe_cache_adopt(&text);
    });
}

/// Apply verdicts from a cache file's text. Split out from the file
/// reading so the adoption rule — including which lines must be IGNORED
/// — is testable without a filesystem.
fn probe_cache_adopt(text: &str) {
    for line in text.lines() {
        let Some((key, verdict)) = line.rsplit_once('\t') else {
            continue;
        };
        let winner = match verdict.trim() {
            "gpu" => 1u8,
            "cpu" => 2u8,
            _ => continue,
        };
        for (i, name) in CLASS_NAMES.iter().enumerate() {
            if probe_cache_key_named(name) == key {
                let _ = PROBES[i].state.compare_exchange(
                    0,
                    winner,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
                tracing::debug!("gpu probe [{name}]: remembered → {verdict}");
            }
        }
    }
}

/// Remember a verdict for the next run. Best-effort: a read-only cache
/// directory costs a re-probe, never a failure.
fn probe_cache_store(c: OpClass, winner: u8) {
    let Some(path) = probe_cache_path() else {
        return;
    };
    let line = format!(
        "{}\t{}\n",
        probe_cache_key_named(CLASS_NAMES[c as usize]),
        if winner == 1 { "gpu" } else { "cpu" }
    );
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        let _ = f.write_all(line.as_bytes());
    }
}

/// Backends: note a one-off cost (weight upload, buffer-cache fill) so
/// the probe discards this sample.
/// Every buffer creation anywhere bumps this; the graph's bind-group
/// cache treats any cold event as total invalidation — a stale bind
/// group is silent corruption, a cleared cache is one re-encoded token.
pub fn cold_epoch() -> u64 {
    COLD_EPOCH.load(std::sync::atomic::Ordering::Relaxed)
}
static COLD_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn probe_note_cold() {
    COLD_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    PROBE_COLD.with(|c| c.set(true));
}

/// Peek the cold flag without consuming it (`probe_record` consumes).
/// Contention heuristics use this: a slow COLD op is a one-off build
/// cost, not evidence the device is busy.
pub(crate) fn probe_was_cold() -> bool {
    PROBE_COLD.with(|c| c.get())
}

/// Pipeline: mark the current layer (or −1 outside layers) for layer-split.
pub fn set_layer(l: i64) {
    CUR_LAYER.with(|c| c.set(l));
}

/// The layer `set_layer` last marked on this thread (−1 outside layers).
pub fn cur_layer() -> i64 {
    CUR_LAYER.with(|c| c.get())
}

/// Capacity-derived layer prefix for per-op walks. The explicit
/// `CMF_GPU_LAYERS` override is handled by the backend and takes precedence.
pub fn automatic_layer_prefix(
    model: &Arc<CmfModel>,
    num_layers: usize,
    physical_layers: usize,
) -> Option<usize> {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => {
            crate::gpu_wgpu::automatic_layer_prefix(model, num_layers, physical_layers)
        }
        _ => None,
    }
}

/// Parse `CMF_GPU_LAYERS` («0-19», «0,2,4», «0-9,30-39») once.
/// None = no restriction (all layers on GPU). Garbage → also no restriction.
fn layer_ranges() -> &'static Option<Vec<(i64, i64)>> {
    static R: OnceLock<Option<Vec<(i64, i64)>>> = OnceLock::new();
    R.get_or_init(|| {
        let s = std::env::var("CMF_GPU_LAYERS").ok()?;
        let mut v = Vec::new();
        for part in s.split(',') {
            let part = part.trim();
            match part.split_once('-') {
                Some((a, b)) => v.push((a.trim().parse().ok()?, b.trim().parse().ok()?)),
                None => {
                    let x: i64 = part.parse().ok()?;
                    v.push((x, x));
                }
            }
        }
        Some(v)
    })
}

fn layer_allowed() -> bool {
    match layer_ranges() {
        None => true,
        Some(ranges) => {
            let cur = CUR_LAYER.with(|c| c.get());
            cur < 0 || ranges.iter().any(|(a, b)| cur >= *a && cur <= *b)
        }
    }
}

/// GPU allowed FOR THE CURRENT LAYER: backend is initialized AND the layer
/// falls within `CMF_GPU_LAYERS` (GPU/CPU layer-split) AND we are not
/// inside a `cpu_scope`. Op gates call this.
pub fn enabled_here() -> bool {
    !CPU_ONLY.with(|c| c.get()) && enabled() && layer_allowed()
}

/// Descriptor-aware q2tp Vulkan kernels are kept behind an explicit opt-in
/// until the Prism full-graph/resident-weight path has a coherent generation
/// gate.  `CMF_GPU=1` alone must not silently turn synchronous per-op
/// readbacks into the default model path; callers and validation tests can
/// request the measured kernels with `CMF_Q2TP_GPU=1`.
pub fn q2tp_gpu_opt_in() -> bool {
    std::env::var("CMF_Q2TP_GPU").as_deref() == Ok("1")
}

// ── Runtime GPU-vs-CPU probe ────────────────────────────────────────────
// CMF_GPU=1 does not TRUST that the device wins — it MEASURES. For each
// op class the first calls alternate arms: GPU timed vs pure-CPU timed
// (under cpu_scope). Cold GPU calls (weight upload / cache fill) are
// discarded; after PROBE_SAMPLES clean samples per arm the faster arm is
// chosen for the rest of the process. Rationale: submit+poll latency
// differs by an order of magnitude across driver stacks (Metal/PCIe
// ~3-4 ms, Vulkan/4090 ~0.3 ms) — a static threshold cannot know whether
// per-op offload pays off HERE. CMF_GPU_PROBE=0 → always trust the GPU.

/// GPU-eligible op classes, each with an independent probe.
#[derive(Clone, Copy)]
pub enum OpClass {
    /// Whole FFN chain in one submission (dense / MoE block).
    Ffn = 0,
    /// Large hybrid CPU∥GPU matvec (lm_head class).
    Matvec = 1,
    /// Prefill GEMM (matmat).
    Matmat = 2,
    /// Batched matvecs of one input (QKV).
    Batch = 3,
    /// Prefill GEMM at image-diffusion widths (b ≥ 128). Probed apart
    /// from `Matmat`: one imagegen process runs BOTH populations
    /// (prompt encode b≈40 where the GPU wins big, DiT b≥256 where
    /// the CPU AMX arm is competitive) — a single shared verdict locks
    /// the wrong arm for whichever population samples second.
    MatmatWide = 4,
    /// The lm_head itself, apart from the merely-large matvecs. Same
    /// reasoning as `MatmatWide`, and DeepSeek-V4 is where it bit: its
    /// attention projections are 37M weights and its head is 529M, so
    /// the projections' verdict — CPU, honestly measured at 0.19 ms —
    /// decided for a matvec fourteen times their size that took 11 ms
    /// a token on the host.
    MatvecHead = 5,
    /// The blocked f32 GEMM (`fcd_ops::gemm_nt`): attention's QKᵀ and
    /// AV, and the VAE decoders' projections. It used to take every job
    /// over 4 M MACs on sight, with no CPU arm to lose to — which on
    /// the MiniMax-H3 video decoder was three times SLOWER than the
    /// host it displaced. Its population is per-head slices, nothing
    /// like the weight GEMMs above, so it probes on its own.
    GemmNt = 6,
    /// A host-routed MoE block. Kept separate from [`Self::Ffn`] because
    /// its selected-weight pager has different memory and latency costs.
    Moe = 7,
}

/// Which probe a large matvec belongs to. The head is an order of
/// magnitude bigger than anything else that reaches this gate, and the
/// two populations do not have the same answer.
pub fn matvec_class(rows: usize, cols: usize) -> OpClass {
    if rows * cols >= 67_108_864 {
        OpClass::MatvecHead
    } else {
        OpClass::Matvec
    }
}

/// Probe verdict for one call.
pub enum ProbeArm {
    /// Run the GPU path (during probing: timed, recorded).
    Gpu,
    /// Probing: run the CPU path under `cpu_scope`, timed, recorded.
    CpuTimed,
    /// Decided: CPU won — run the CPU path (under `cpu_scope`).
    Cpu,
}

/// Clean samples per arm before a class decides.
const PROBE_SAMPLES: u32 = 6;

/// Declines before a class gives the work to the host for good. High
/// enough that a transient refusal — an unsealed state during prefill, a
/// shape the kernel skips this once — cannot settle the question.
const PROBE_DECLINE_LIMIT: u32 = 16;

/// Device samples discarded before any count — see `Probe::gpu_burn`.
const PROBE_WARMUP: u32 = 1;

struct Probe {
    /// 0 = probing, 1 = GPU won, 2 = CPU won.
    state: AtomicU8,
    flip: AtomicU32,
    gpu_ns: AtomicU64,
    gpu_n: AtomicU32,
    /// Times the device arm was chosen and the device DECLINED.
    ///
    /// A decline carries no timing, so nothing is recorded — and a class
    /// whose device path always refuses therefore never reaches a
    /// verdict, alternates arms forever, and pays a failed device
    /// attempt on half of every token's calls. Measured on an M4 with
    /// LFM2.5-2.6B: `ffn` was still undecided after 9000 calls, and a
    /// token cost 83.55 ms against 41.85 with the device off — twice the
    /// price for work the host did anyway.
    declines: AtomicU32,
    /// GPU samples still to discard as warm-up.
    ///
    /// The cold flag catches buffer and weight uploads, but a compute
    /// pipeline is compiled on first use and not every creation site
    /// raises it — the wgpu path has 21 pipeline creations against 12
    /// cold notes. One uncaught shader compile is enough to lose a
    /// class for the whole process: `gemm-nt` on an A100 was recorded at
    /// 117.01 ms against the host's 3.19 and sent to the CPU, which
    /// parked a 27B bake on 2.6 cores with the card idle. The decision
    /// already uses each arm's BEST sample, so discarding the first
    /// GPU sample costs one extra round trip and removes the whole
    /// class of first-call artefacts.
    gpu_burn: AtomicU32,
    cpu_ns: AtomicU64,
    cpu_n: AtomicU32,
    /// Best (minimum) sample per arm. The DECISION compares these:
    /// means are poisoned by one-off cold costs the cold-flag cannot
    /// see — e.g. the CPU arm's first mmap-cold expert matvec page
    /// faults its weights in and reads 3× its steady state, which
    /// locked the GPU arm on a 35B MoE at a 4× real-world loss. The
    /// minimum is each arm's honest steady-state pace.
    gpu_min: AtomicU64,
    cpu_min: AtomicU64,
}

impl Probe {
    const fn new() -> Self {
        Self {
            state: AtomicU8::new(0),
            flip: AtomicU32::new(0),
            gpu_ns: AtomicU64::new(0),
            gpu_n: AtomicU32::new(0),
            declines: AtomicU32::new(0),
            gpu_burn: AtomicU32::new(PROBE_WARMUP),
            cpu_ns: AtomicU64::new(0),
            cpu_n: AtomicU32::new(0),
            gpu_min: AtomicU64::new(u64::MAX),
            cpu_min: AtomicU64::new(u64::MAX),
        }
    }
}

static PROBES: [Probe; 8] = [
    Probe::new(),
    Probe::new(),
    Probe::new(),
    Probe::new(),
    Probe::new(),
    Probe::new(),
    Probe::new(),
    Probe::new(),
];

/// A caller that knows its loop is long, uniform and warm can say so: the
/// probe times ops in isolation and alternates arms to do it, which reads a
/// sustained diffusion step as slower on the device than it is. Measured on
/// an M4 at 672 video tokens: the probe picked the CPU at 1.25 ms against
/// 0.88 ms per op, and the loop it picked for ran 23.9 s a step against the
/// device's 19.7 s.
static TRUST_GPU: AtomicBool = AtomicBool::new(false);

/// Take the probe out of the loop until the guard drops.
pub fn trust_gpu() -> GpuTrust {
    let was = TRUST_GPU.swap(true, Ordering::Relaxed);
    GpuTrust(was)
}

pub struct GpuTrust(bool);

impl Drop for GpuTrust {
    fn drop(&mut self) {
        TRUST_GPU.store(self.0, Ordering::Relaxed);
    }
}

fn probe_on_for(c: OpClass) -> bool {
    // The trust is only for the *wide* class. A sustained diffusion step is
    // where the probe reads a warm device as cold; the narrow batches inside
    // the same loop — an audio stream of fifty-one tokens against the same
    // weights — are small enough that submit latency can genuinely beat the
    // arithmetic, and there the probe is right and should keep deciding.
    if TRUST_GPU.load(Ordering::Relaxed) && matches!(c, OpClass::MatmatWide | OpClass::Ffn) {
        return false;
    }
    probe_on()
}

/// Is the per-op GPU/CPU probe enabled (`CMF_GPU_PROBE`, default on)?
/// The native Metal decode route never consults it — `q1_force` routes
/// the token graph to the device outright — so it is reported, not used.
pub fn probe_enabled() -> bool {
    probe_on()
}

fn probe_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("CMF_GPU_PROBE")
            .map(|v| v != "0" && v != "off")
            .unwrap_or(true)
    })
}

/// q1 ops on the native Metal backend skip the probe entirely: the CPU
/// q1 kernel is load-port-bound, the GPU one wins warm — and probe
/// alternation itself cools the device between samples (measured: block
/// times 5.8 ms warm vs 8.8 ms mixed). Other backends keep probing.
pub fn q1_force() -> bool {
    #[cfg(target_os = "macos")]
    {
        backend() == Backend::Metal
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

/// Should a FUSED whole-block path trust the device instead of asking
/// the per-op probe? True on native Metal and on discrete wgpu adapters.
///
/// The probe answers "is one wide matmat faster on the GPU", and for the
/// DiT on Metal that is a coin flip — measured 2.62 ms GPU vs 2.56 ms
/// CPU, a 2% spread that lands on either arm run to run. But the fused
/// block's advantage is not per-op speed, it is that the hidden state,
/// the packs and the attention panels never leave the device: end to end
/// the whole-block path renders a 512² Lumina step in ~5.4 s against
/// ~8.4 s when the probe happens to pick the CPU. Gating a fusion win on
/// a per-op tie made every second render half-speed at random.
///
/// On a discrete card the verdict is never in doubt — an RTX 3090 against
/// a 256-core EPYC measured 11.5 ms vs 31 ms per wide op, four runs out
/// of four — so the probe's sampling phase is pure cost: it alone was 10%
/// of a 512² render (74.3 s against 66.9 s with the probe off). Integrated
/// and mobile adapters keep probing; there the submit latency is real and
/// can genuinely lose.
pub fn fused_block_trusted() -> bool {
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return true;
    }
    wgpu_graph_default()
}

/// Which arm should this GPU-eligible call take? Consult AFTER the
/// eligibility gates (`enabled_here` / `min_rows`) so only real
/// candidates alternate.
/// While a class is still probing, a call whose weights are NOT yet on
/// the card should take the GPU arm anyway: the upload is work the next
/// step needs regardless, and the sample it produces is discarded as
/// cold — so handing that call to the CPU arm buys nothing and costs a
/// host GEMM. Measured on a diffusion stack, where every layer is
/// touched once per step and therefore EVERY first-step GPU sample is
/// cold: one projection drew the CPU arm for the whole first step, 9.8 s
/// against the 2.8 s it costs once the weights are warm.
pub fn weight_is_resident(model: &Arc<CmfModel>, idx: usize) -> bool {
    #[cfg(all(feature = "gpu", not(target_os = "macos")))]
    {
        return crate::gpu_wgpu::weight_is_resident(model, idx);
    }
    #[cfg(not(all(feature = "gpu", not(target_os = "macos"))))]
    {
        let _ = (model, idx);
        true
    }
}

pub fn probe_arm_cold_prefers_gpu(c: OpClass, weights_resident: bool) -> ProbeArm {
    if !weights_resident && probe_deciding(c) {
        return ProbeArm::Gpu;
    }
    probe_arm(c)
}

pub fn probe_arm(c: OpClass) -> ProbeArm {
    // Every arbitrated call starts with a clean cold flag: both the
    // sample discard in `probe_record` and the contention kill-switch
    // read it AFTER the op, so a stale note from a previous call on
    // this thread must not leak in.
    PROBE_COLD.with(|f| f.set(false));
    if !probe_on_for(c) {
        return ProbeArm::Gpu;
    }
    probe_cache_load();
    let p = &PROBES[c as usize];
    match p.state.load(Ordering::Relaxed) {
        1 => ProbeArm::Gpu,
        2 => ProbeArm::Cpu,
        _ => {
            if p.flip.fetch_add(1, Ordering::Relaxed) % 2 == 0 {
                ProbeArm::Gpu
            } else {
                ProbeArm::CpuTimed
            }
        }
    }
}

/// The device arm was chosen and the device refused the work, so there
/// is no time to record. Callers that fall through to the host MUST say
/// so here, or the class can never decide.
pub fn probe_note_decline(c: OpClass) {
    let p = &PROBES[c as usize];
    if p.state.load(Ordering::Relaxed) != 0 {
        return;
    }
    let n = p.declines.fetch_add(1, Ordering::Relaxed) + 1;
    if n >= PROBE_DECLINE_LIMIT
        && p.state
            .compare_exchange(0, 2, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        tracing::info!(
            "gpu probe [{}]: device declined {n} times → cpu",
            CLASS_NAMES[c as usize]
        );
    }
}

/// Record a timed arm sample; on the `PROBE_SAMPLES`-th clean sample of
/// BOTH arms the class decides for the rest of the process.
pub fn probe_record(c: OpClass, gpu: bool, dur: std::time::Duration) {
    probe_record_into(
        &PROBES[c as usize],
        CLASS_NAMES[c as usize],
        Some(c),
        gpu,
        dur,
    )
}

/// The body of `probe_record` over ONE probe, so the decision can be
/// driven in a test without touching the process-wide array.
fn probe_record_into(
    p: &Probe,
    class_name: &str,
    cache: Option<OpClass>,
    gpu: bool,
    dur: std::time::Duration,
) {
    if p.state.load(Ordering::Relaxed) != 0 {
        return;
    }
    if gpu && PROBE_COLD.with(|f| f.replace(false)) {
        return; // one-off cost in this call — not a steady-state sample
    }
    if gpu {
        // Load-then-store rather than fetch_sub: a blind decrement at
        // zero wraps a u32 to its maximum and mutes the arm forever.
        // A benign race here burns one extra sample, which is free.
        let left = p.gpu_burn.load(Ordering::Relaxed);
        if left > 0 {
            p.gpu_burn.store(left - 1, Ordering::Relaxed);
            return; // warm-up: the first device sample builds its pipeline
        }
    }
    let ns = dur.as_nanos().min(u64::MAX as u128) as u64;
    if gpu {
        p.gpu_ns.fetch_add(ns, Ordering::Relaxed);
        p.gpu_n.fetch_add(1, Ordering::Relaxed);
        p.gpu_min.fetch_min(ns, Ordering::Relaxed);
    } else {
        p.cpu_ns.fetch_add(ns, Ordering::Relaxed);
        p.cpu_n.fetch_add(1, Ordering::Relaxed);
        p.cpu_min.fetch_min(ns, Ordering::Relaxed);
    }
    let (gn, cn) = (
        p.gpu_n.load(Ordering::Relaxed),
        p.cpu_n.load(Ordering::Relaxed),
    );
    if gn >= 2 && cn >= 2 {
        // Decide on each arm's BEST sample — the steady-state pace.
        // Means carry one-off cold costs (mmap page-in on the CPU arm)
        // that the cold-flag machinery cannot see.
        let g = p.gpu_min.load(Ordering::Relaxed) as f64;
        let cp = p.cpu_min.load(Ordering::Relaxed) as f64;
        // Early verdict on a ≥2× gap — no reason to keep feeding the
        // losing arm; close races take the full sample count. It was 3×,
        // and the cost of that half-octave was measured: a DiT whose
        // wide GEMMs run 11.4 ms on the device against 32.2 on the host
        // (2.8×) kept ALTERNATING through the whole diffusion stack, and
        // because the alternation counter is shared per class in call
        // order, one projection drew the CPU arm every single time — 9.9
        // seconds a step on a kernel that needs 0.4. Both arms are
        // compared on their BEST sample, so a 2× gap is not noise.
        if (gn < PROBE_SAMPLES || cn < PROBE_SAMPLES) && g < cp * 2.0 && cp < g * 2.0 {
            return;
        }
        let winner = if g <= cp { 1 } else { 2 };
        if p.state
            .compare_exchange(0, winner, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            tracing::info!(
                "gpu probe [{}]: gpu {:.2} ms vs cpu {:.2} ms per op → {}",
                class_name,
                g / 1e6,
                cp / 1e6,
                if winner == 1 { "gpu" } else { "cpu" },
            );
            if let Some(c) = cache {
                probe_cache_store(c, winner);
            }
        }
    }
}

/// Is the class still collecting samples? (Call sites use this to route
/// cold-weight calls away from the GPU arm during probing.)
pub fn probe_deciding(c: OpClass) -> bool {
    probe_on_for(c) && PROBES[c as usize].state.load(Ordering::Relaxed) == 0
}

/// Probing helper: true — tensor `idx`'s quant weights are ALREADY
/// device-resident (a clean GPU sample is possible now); false — they
/// were not (the upload starts within the VRAM budget, so a later call
/// finds them warm) or the tensor cannot go to the GPU at all. Keeps the
/// probe from billing a full cold dispatch+readback to a sample it will
/// discard anyway. The verdict needs only a couple of warm tensors, so
/// probe-driven uploads are capped — the losing-GPU machine should not
/// pay for uploading the whole layer stack it will never use; if the GPU
/// wins, the rest uploads lazily on demand, in the same first-touch order.
#[allow(unused_variables)]
pub fn q8_resident_or_upload(model: &Arc<CmfModel>, idx: usize) -> bool {
    static PROBE_UPLOADS: AtomicU32 = AtomicU32::new(0);
    let may_upload = PROBE_UPLOADS.load(Ordering::Relaxed) < 4;
    let resident = match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::q8_resident_or_upload(model, idx, may_upload),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::q8_resident_or_upload(model, idx, may_upload),
        Backend::None => false,
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::h3_plane_ready(model, idx, may_upload),
    };
    if !resident && may_upload {
        PROBE_UPLOADS.fetch_add(1, Ordering::Relaxed);
    }
    resident
}

/// Test hook: reset all probes to the undecided state.
#[cfg(test)]
pub(crate) fn probe_reset() {
    for p in &PROBES {
        p.state.store(0, Ordering::Relaxed);
        p.flip.store(0, Ordering::Relaxed);
        p.gpu_ns.store(0, Ordering::Relaxed);
        p.gpu_n.store(0, Ordering::Relaxed);
        p.cpu_ns.store(0, Ordering::Relaxed);
        p.cpu_n.store(0, Ordering::Relaxed);
    }
}

/// The probe table is process-global by design, while these unit tests reset
/// and seed selected entries to exercise arbitration. Keep only those tests
/// out of each other's way; production callers still probe concurrently.
#[cfg(test)]
static PROBE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
fn probe_test_guard() -> std::sync::MutexGuard<'static, ()> {
    PROBE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
mod probe_tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn cpu_only_whole_operator_dispatch_inherits_and_restores_scope() {
        let pool = crate::pool::Pool::with_spin(3, 0);
        cpu_scope(|| {
            let inherit = inherit_cpu_scope();
            pool.run_rows(64, &|_, _| {
                let _guard = inherit();
                assert!(CPU_ONLY.get());
            });
        });
        pool.run_rows(64, &|_, _| assert!(!CPU_ONLY.get()));
    }

    // One test fn: PROBES is process-global and probe_reset touches all
    // classes — parallel test threads would race.
    #[test]
    fn probe_alternates_discards_cold_and_decides() {
        let _probe_guard = probe_test_guard();
        probe_reset();
        // Probing: arms alternate.
        assert!(matches!(probe_arm(OpClass::Ffn), ProbeArm::Gpu));
        assert!(matches!(probe_arm(OpClass::Ffn), ProbeArm::CpuTimed));

        // A cold GPU sample (upload noted) must be discarded: feed a
        // catastrophic cold sample, then clean fast-GPU samples — GPU
        // wins only if the cold one did not count.
        probe_note_cold();
        probe_record(OpClass::Ffn, true, Duration::from_secs(1000));
        for _ in 0..PROBE_SAMPLES {
            probe_record(OpClass::Ffn, true, Duration::from_millis(1));
            probe_record(OpClass::Ffn, false, Duration::from_millis(4));
        }
        assert!(matches!(probe_arm(OpClass::Ffn), ProbeArm::Gpu));

        // The reverse: a class where the CPU arm is faster decides CPU.
        for _ in 0..PROBE_SAMPLES {
            probe_record(OpClass::Matmat, true, Duration::from_millis(4));
            probe_record(OpClass::Matmat, false, Duration::from_millis(1));
        }
        assert!(matches!(probe_arm(OpClass::Matmat), ProbeArm::Cpu));

        // cpu_scope: gates off inside, restored after.
        cpu_scope(|| CPU_ONLY.with(|c| assert!(c.get())));
        CPU_ONLY.with(|c| assert!(!c.get()));
        cpu_scope(|| {
            cpu_scope(|| CPU_ONLY.with(|c| assert!(c.get())));
            CPU_ONLY.with(|c| assert!(c.get()));
        });
        let _ = std::panic::catch_unwind(|| cpu_scope(|| panic!("scope test")));
        CPU_ONLY.with(|c| assert!(!c.get()));
        probe_reset();
    }

    #[test]
    fn a_remembered_verdict_is_adopted_and_a_stranger_is_not() {
        let _probe_guard = probe_test_guard();
        // Probing is not free: on a Snapdragon 778G the deciding classes
        // cost minutes of wall clock before the first token, every
        // process, and reached the same verdict every time. The cache
        // exists so that price is paid once.
        //
        // The key is built from THIS process's device, never a name this
        // test sets: `probe_set_device` is first-writer-wins and on a Mac
        // the Metal backend may already have named the silicon before the
        // tests run — which is exactly how this test failed on CI while
        // passing locally. GemmNt on purpose: the arbitration test never
        // touches it, and both run in one process.
        let mine = probe_cache_key_named("gemm-nt");
        let state = || {
            PROBES[OpClass::GemmNt as usize]
                .state
                .load(Ordering::Relaxed)
        };

        // Another device's verdict is not mine, whatever it claims.
        probe_cache_adopt("SomeOtherGPU/Vulkan\tgemm-nt\tgpu\n");
        assert_eq!(state(), 0);
        // Neither is one from another build of this engine.
        let older = mine.replacen(env!("CARGO_PKG_VERSION"), "0.0.0-old", 1);
        assert_ne!(older, mine);
        probe_cache_adopt(&format!("{older}\tgpu\n"));
        assert_eq!(state(), 0);
        // Mine is.
        probe_cache_adopt(&format!("{mine}\tcpu\n"));
        assert_eq!(state(), 2);

        PROBES[OpClass::GemmNt as usize]
            .state
            .store(0, Ordering::Relaxed);
    }
}

/// Default row threshold: the GPU takes only larger matrices (lm_head
/// class). Below it, the dispatch/readback cost does not pay off on unified memory.
pub const GPU_MIN_ROWS: usize = 65_536;

/// Effective threshold: `CMF_GPU_MIN_ROWS` overrides. Defaults differ
/// by device class: on a DISCRETE card VRAM bandwidth pays off even for
/// FFN/QKV-class matrices (4096), on unified memory only lm_head-class
/// is worth the dispatch/readback (65536). Field case behind this: a
/// 35B model on an RTX 4090 saw ~0 offload because every layer matrix
/// sat below the old universal 65536.
pub fn min_rows() -> usize {
    if let Some(v) = std::env::var("CMF_GPU_MIN_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        return v;
    }
    if discrete() { 4096 } else { GPU_MIN_ROWS }
}

/// Is the active backend a discrete card (PCIe VRAM)?
pub fn discrete() -> bool {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::is_discrete(),
        #[cfg(target_os = "macos")]
        Backend::Metal => false, // UMA by the init() guard
        Backend::None => false,
        #[cfg(feature = "cuda")]
        Backend::Cuda => true,
    }
}

/// A single MoE-FFN job (an expert with its own weight), executed in one
/// submission: (rows, cols, idx, row_scale) for gate/up/down + prescaled
/// inputs + the down column scale + the blending weight.
pub struct MoeJob<'a> {
    pub gate: (usize, usize, usize, &'a [f32]),
    pub up: (usize, usize, usize, &'a [f32]),
    pub down: (usize, usize, usize, &'a [f32]),
    pub xs_gate: Vec<f32>,
    pub xs_up: Vec<f32>,
    pub down_col: &'a [f32],
    pub w: f32,
    /// q1 trio: scales live inside the 6-byte tiles (row_scale slices
    /// empty, xs raw f32). Backends without a q1 kernel refuse the job.
    pub q1: bool,
    /// q4_tiled trio: scales inside the 18-byte tiles (row_scale
    /// slices empty, xs raw f32) — the MoE-hybrid coder class.
    pub q4t: bool,
    /// q4tp trio: same raw-xs contract, 16-byte nibble stride and the scale
    /// on a per-row ladder. Without this the experts of a q4tp MoE model fall
    /// to the CPU while every other dtype rides the device.
    pub q4tp: bool,
    /// Mixed 2-bit profile: gate/up are q2tp (8-byte chunks, zero rung),
    /// down stays q4tp. Set together with `q4tp`; a backend without the
    /// 2-bit kernel must refuse the whole job.
    pub gu_q2: bool,
    /// The reference's `swiglu_limit`; 0 disables the clamp. A backend that
    /// cannot apply it must REFUSE the job rather than drop it silently —
    /// the difference only shows on saturating activations, which is the
    /// hardest kind of divergence to notice.
    pub swiglu_limit: f32,
    /// `GraphAct::code` of act(gate)·up: 0 SiLU, 1 exact GELU, 2 tanh-GELU
    /// (a Gemma dense FFN riding the single-job block), or 3 MiniMax M3's
    /// frozen SwiGLU-OAI contract. Code 3 is valid only with its exact 7.0
    /// `swiglu_limit`; a backend without the complete activation must refuse
    /// the job rather than reinterpret it as SiLU.
    pub act: u32,
}

/// A single independent batch matvec (GDN projections of one input).
pub struct BatchJob<'a> {
    pub idx: usize,
    pub rows: usize,
    pub cols: usize,
    pub row_scale: &'a [f32],
    pub xs: Vec<f32>,
    /// Weight layout. Was a bare `q1: bool`, which could only ever spell two
    /// of the four and silently sent everything else back to the CPU — the
    /// GDN projections of a q4t/q4tp model never reached the device at all.
    pub layout: BatchLayout,
}

/// Which kernel a batched matvec needs. q8 carries row scales in a side
/// buffer; the rest embed them in the payload and differ in stride.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BatchLayout {
    Q8,
    Q1,
    /// q1g: sign + scale planes, one scale per 128 (q1's raw-xs contract).
    Q1g,
    Q4t,
    Q4tp,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Backend {
    None,
    #[cfg(target_os = "macos")]
    Metal,
    #[cfg(feature = "gpu")]
    Wgpu,
    /// The native CUDA backend (`gpu_cuda`, `CMF_GPU=cuda`).
    #[cfg(feature = "cuda")]
    Cuda,
}

/// Whether the selected backend builds its graphs from host f32 views of
/// the unquantized weights (wgpu). Metal and CUDA read the file's own f16
/// bytes ([`GRAPH_KIND_F16`] on CUDA), and the CPU kernels read f16
/// straight from the map.
pub fn graph_reads_f32_views() -> bool {
    match backend() {
        Backend::None => false,
        #[cfg(target_os = "macos")]
        Backend::Metal => false,
        #[cfg(feature = "gpu")]
        Backend::Wgpu => true,
        #[cfg(feature = "cuda")]
        Backend::Cuda => false,
    }
}

/// The selected backend's name for reports: "metal", "wgpu" or "cpu".
pub fn backend_name() -> String {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => "metal".into(),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => "wgpu".into(),
        Backend::None => "cpu".into(),
        #[cfg(feature = "cuda")]
        Backend::Cuda => "cuda".into(),
    }
}

fn backend() -> Backend {
    // `CMF_GPU=cuda`: the native CUDA backend, or the CPU when it did not
    // come up — never wgpu behind the user's back.
    #[cfg(feature = "cuda")]
    if crate::gpu_cuda::selected() {
        return if crate::gpu_cuda::enabled() {
            Backend::Cuda
        } else {
            Backend::None
        };
    }
    // Asked for by name in a build that does not carry it: say so once (the
    // run continues on whatever `CMF_GPU=<anything>` selects here).
    #[cfg(not(feature = "cuda"))]
    {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            if std::env::var("CMF_GPU").as_deref() == Ok("cuda") {
                tracing::warn!(
                    "CMF_GPU=cuda: this build has no CUDA backend (build with `--features cuda`)"
                );
            }
        });
    }
    #[cfg(feature = "gpu")]
    if crate::gpu_wgpu::selected() {
        return if crate::gpu_wgpu::enabled() {
            Backend::Wgpu
        } else {
            Backend::None
        };
    }
    #[cfg(target_os = "macos")]
    if crate::gpu_metal::enabled() {
        return Backend::Metal;
    }
    Backend::None
}

/// GPU enabled and initialized on the selected backend?
/// Whether THIS build can bring a GPU up on THIS device: a compiled-in
/// backend plus a live adapter. The mobile FFI exposes it so an app can
/// tell "GPU off" from "GPU impossible" (a CPU-only .so ships no
/// backend at all). Cached after the first call.
pub fn backend_available() -> bool {
    #[cfg(target_os = "macos")]
    {
        // The Metal path is always compiled on macOS.
        true
    }
    #[cfg(all(feature = "gpu", not(target_os = "macos")))]
    {
        static AVAIL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *AVAIL.get_or_init(crate::gpu_wgpu::adapter_probe)
    }
    #[cfg(all(not(feature = "gpu"), not(target_os = "macos")))]
    {
        false
    }
}

/// A process-wide, phase-scoped GPU gate. `cpu_scope` is thread-local and
/// the pool's workers do not inherit it, so a caller that wants a whole
/// *phase* off the device — a prompt encoder whose weights live in a part of
/// the file the hot loop never touches, on a machine that cannot keep both
/// wired — has to say so globally.
static GPU_PAUSED: PauseGate = PauseGate::new();

/// The pause as a count of live guards, not a flag: with a flag, the first
/// guard to drop lifted every other holder's pause too — two overlapping
/// phases, or two tests of one binary (a bit-exact CPU reference whose
/// neighbour's guard drops mid-forward), put the device back early.
struct PauseGate(std::sync::atomic::AtomicUsize);

impl PauseGate {
    const fn new() -> Self {
        Self(std::sync::atomic::AtomicUsize::new(0))
    }

    fn enter(&self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }

    fn leave(&self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }

    fn paused(&self) -> bool {
        self.0.load(Ordering::Relaxed) != 0
    }
}

/// Park the device for every thread until the returned guard drops (and
/// every other live guard with it).
pub fn pause_gpu() -> GpuPause {
    GPU_PAUSED.enter();
    GpuPause(())
}

pub struct GpuPause(());

impl Drop for GpuPause {
    fn drop(&mut self) {
        GPU_PAUSED.leave();
    }
}

/// The engine's lib tests share one process, and the backend is re-read from
/// `CMF_GPU` on every op: on macOS `CMF_GPU=1` selects Metal and `CMF_GPU=wgpu`
/// selects wgpu. A test that wrote the variable while another test ran on the
/// other backend switched that test's device under it (the MiMo bank tests
/// lost wgpu between their readiness check and the bank, three master runs in
/// a row on macOS). Every test that writes `CMF_GPU` holds a [`TestGpuEnv`]
/// for its whole body, and so does every test that needs the value to stay
/// put: one holder at a time, the previous value restored at the end.
/// Re-entrant on the holding thread, so a test's helpers may take it again.
#[cfg(test)]
static TEST_GPU_ENV: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
thread_local! {
    static TEST_GPU_ENV_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// See [`TEST_GPU_ENV`]: holds the lock and restores `CMF_GPU` on drop.
#[cfg(test)]
pub(crate) struct TestGpuEnv {
    previous: Option<std::ffi::OsString>,
    _lock: Option<std::sync::MutexGuard<'static, ()>>,
}

#[cfg(test)]
fn test_gpu_env_enter(value: Option<&str>) -> TestGpuEnv {
    let lock = (TEST_GPU_ENV_DEPTH.get() == 0)
        .then(|| TEST_GPU_ENV.lock().unwrap_or_else(|e| e.into_inner()));
    TEST_GPU_ENV_DEPTH.set(TEST_GPU_ENV_DEPTH.get() + 1);
    let previous = std::env::var_os("CMF_GPU");
    if let Some(value) = value {
        unsafe { std::env::set_var("CMF_GPU", value) };
    }
    TestGpuEnv { previous, _lock: lock }
}

/// Set `CMF_GPU` for the rest of the calling test (see [`TEST_GPU_ENV`]).
#[cfg(test)]
pub(crate) fn test_gpu_env(value: &str) -> TestGpuEnv {
    test_gpu_env_enter(Some(value))
}

/// Keep `CMF_GPU` as it is for the rest of the calling test: no other test
/// writes it meanwhile (see [`TEST_GPU_ENV`]).
#[cfg(all(test, feature = "gpu"))]
pub(crate) fn test_gpu_env_hold() -> TestGpuEnv {
    test_gpu_env_enter(None)
}

#[cfg(test)]
impl Drop for TestGpuEnv {
    fn drop(&mut self) {
        unsafe {
            match self.previous.take() {
                Some(value) => std::env::set_var("CMF_GPU", value),
                None => std::env::remove_var("CMF_GPU"),
            }
        }
        TEST_GPU_ENV_DEPTH.set(TEST_GPU_ENV_DEPTH.get() - 1);
    }
}

pub fn enabled() -> bool {
    !GPU_LOST.load(std::sync::atomic::Ordering::Relaxed) && !GPU_PAUSED.paused() && backend() != Backend::None
}

/// Set once a frame found the device gone: every later op of the process runs
/// on the host instead of building buffers on a dead device (Edge0 on an A40:
/// after the device was lost the host fallback's first upload panicked inside
/// wgpu, the other threads on its poisoned lock, and the process hung).
static GPU_LOST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether `mark_lost` turned the GPU path off for this process.
pub fn device_lost() -> bool {
    GPU_LOST.load(std::sync::atomic::Ordering::Relaxed)
}

/// The device is lost (`why`: what found it): the GPU path is off for good.
pub fn mark_lost(why: &str) {
    if !GPU_LOST.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::error!("GPU device lost ({why}): the rest of this run stays on the CPU");
    }
}

#[cfg(test)]
mod pause_gate_tests {
    use super::PauseGate;

    /// Overlapping holders: the pause lasts until the last one leaves (a
    /// local gate, so the process-wide one other tests see is untouched).
    #[test]
    fn pause_holds_until_the_last_guard() {
        let g = PauseGate::new();
        assert!(!g.paused());
        g.enter();
        g.enter();
        g.leave();
        assert!(g.paused(), "one holder left, the other's pause was lifted");
        g.leave();
        assert!(!g.paused());
    }
}

/// Bytes of routed experts in system memory the card reads (Vulkan, DX12), since the start; for the tests.
#[doc(hidden)]
pub fn experts_in_system_memory() -> u64 {
    #[cfg(feature = "gpu")]
    return crate::gpu_wgpu::sys_expert_bytes();
    #[cfg(not(feature = "gpu"))]
    0
}

/// Default-on condition for the wgpu whole-token graph: the wgpu
/// backend on a DISCRETE adapter. NOT plain `enabled()` (macOS/Metal
/// must not pay a per-token layer scan for a graph its backend
/// refuses), and NOT integrated adapters: the graph's ~300 barriered
/// dispatches per token are cheap on desktop immediate-mode GPUs but
/// tiled mobile GPUs (Adreno/Mali) drain the pipeline at every barrier
/// — field report: 0.2 tok/s on-graph vs 15 tok/s on the CPU. On
/// integrated adapters the per-op probe path arbitrates each op class
/// against the CPU instead; CMF_GPU_WGPU_GRAPH=1 still forces the
/// graph anywhere.
/// Is the wgpu backend active at all (any adapter)? Eligibility gate
/// for the whole-token graph — whether it actually RUNS is decided by
/// `wgpu_graph_default` (trusted on discrete) or the generation race.
pub fn wgpu_active() -> bool {
    #[cfg(feature = "gpu")]
    {
        matches!(backend(), Backend::Wgpu)
    }
    #[cfg(not(feature = "gpu"))]
    {
        false
    }
}

/// Which GPU this thread's engine calls address. Multi-card hosts hold
/// one wgpu context PER card (weights, KV mirrors and scratch live
/// inside a context, so per-device contexts give per-device caches for
/// free); this thread-local says which one is current. Default: the
/// process pin (CMF_GPU_ADAPTER) or 0 — so single-card runs behave
/// exactly as they always have.
pub fn default_device() -> usize {
    static D: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *D.get_or_init(|| {
        std::env::var("CMF_GPU_ADAPTER")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0)
    })
}

thread_local! {
    static CUR_DEV: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// The device this thread is pinned to.
pub fn current_device() -> usize {
    CUR_DEV.with(|c| c.get()).unwrap_or_else(default_device)
}

/// The device this thread was pinned to (`set_current_device`, `with_device`), `None` while it runs on
/// the default one: a backend that spreads a model over its cards on its own does so only then.
pub fn pinned_device() -> Option<usize> {
    CUR_DEV.with(|c| c.get())
}

/// Pin this thread to a device. Server slots call it once per request;
/// the worker pool propagates it into its threads, so a dispatch begun
/// on card 1 does not finish on card 0.
pub fn set_current_device(i: usize) {
    CUR_DEV.with(|c| c.set(Some(i)));
}

/// Every card holds a whole copy of the model (`serve --gpus N`).
static COPIES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Say so, before the first pipeline runs: from then on a thread's stack lies on the card the thread is pinned to and on no
/// other (a server pins its threads without copies too, all of them to the default card, whatever cards the stack lies on).
pub fn set_copies(on: bool) {
    COPIES.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The card this thread's copy of the model lies on; None where the cards hold no copies.
pub fn copy_device() -> Option<usize> {
    pinned_device().filter(|_| COPIES.load(std::sync::atomic::Ordering::Relaxed))
}

/// Run `f` with this thread pinned to `dev`, restoring the previous pin.
pub fn with_device<R>(dev: usize, f: impl FnOnce() -> R) -> R {
    let prev = CUR_DEV.with(|c| c.replace(Some(dev)));
    let r = f();
    CUR_DEV.with(|c| c.set(prev));
    r
}

/// A stack cut over several cards by the pipeline (`--gpus N` on wgpu): `(card, first layer, last layer)`
/// by the sequence's mirror id. A wgpu context holds its own K/V mirrors and recurrent states, keyed by
/// (id, layer); with the cut written here every call that names a layer goes to the card holding it, and
/// the prompt's batched graph is cut at the same boundaries as the token graph, so a layer's rows are
/// written and read on one card. (The CUDA backend cuts a stack itself: `gpu_cuda::Spread`.)
type CardPlan = Arc<Vec<(usize, usize, usize)>>;
static CARD_PLANS: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<u64, CardPlan>>> =
    std::sync::OnceLock::new();

/// Write (`Some`) or forget the cut of one sequence.
pub fn card_plan_set(kv_id: u64, plan: Option<CardPlan>) {
    let mut g = CARD_PLANS.get_or_init(Default::default).lock().unwrap();
    match plan {
        Some(p) if p.len() > 1 => {
            g.insert(kv_id, p);
        }
        _ => {
            g.remove(&kv_id);
        }
    }
}

fn card_plan(kv_id: u64) -> Option<CardPlan> {
    // `CMF_CARD_CUT=0` (a diagnostic): the facade ignores the cut, as before it knew of one. The prompt's
    // graph then runs whole on the thread's card and a span's token graph on another card misses its rows.
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OFF.get_or_init(|| std::env::var("CMF_CARD_CUT").as_deref() == Ok("0")) {
        return None;
    }
    CARD_PLANS.get()?.lock().unwrap().get(&kv_id).cloned()
}

/// Whether the sequence's stack is cut over several cards here.
pub fn card_plan_active(kv_id: u64) -> bool {
    card_plan(kv_id).is_some()
}

/// `f` on the card that holds `layer` of the sequence (this thread's card when the stack is not cut).
#[allow(dead_code)]
fn on_layer_card<R>(kv_id: u64, layer: usize, f: impl FnOnce() -> R) -> R {
    match card_plan(kv_id).and_then(|p| p.iter().find(|&&(_, a, b)| (a..=b).contains(&layer)).map(|s| s.0)) {
        Some(dev) => with_device(dev, f),
        None => f(),
    }
}

/// `f` once on every card of the sequence (once on this thread's card when the stack is not cut).
#[allow(dead_code)]
fn on_each_card(kv_id: u64, mut f: impl FnMut()) {
    match card_plan(kv_id) {
        Some(p) => {
            for &(dev, _, _) in p.iter() {
                with_device(dev, &mut f);
            }
        }
        None => f(),
    }
}

/// The parts of layers `[base, base + n)` by card: `(card, first, end)`. None when the stack is not cut.
#[allow(dead_code)]
fn card_spans(kv_id: u64, base: usize, n: usize) -> Option<Vec<(usize, usize, usize)>> {
    let p = card_plan(kv_id)?;
    Some(
        p.iter()
            .filter_map(|&(dev, a, b)| {
                let (lo, hi) = (a.max(base), (b + 1).min(base + n));
                (lo < hi).then_some((dev, lo, hi))
            })
            .collect(),
    )
}

#[cfg(test)]
mod card_plan_tests {
    use super::*;

    #[test]
    fn a_span_is_cut_at_the_cards_boundaries() {
        let id = 0xC0FFEE_0001u64;
        assert_eq!(card_spans(id, 0, 42), None);
        card_plan_set(id, Some(Arc::new(vec![(0, 0, 20), (1, 21, 41)])));
        assert!(card_plan_active(id));
        // the whole stack, a span inside one card, a span over the boundary, one layer
        assert_eq!(card_spans(id, 0, 42), Some(vec![(0, 0, 21), (1, 21, 42)]));
        assert_eq!(card_spans(id, 21, 21), Some(vec![(1, 21, 42)]));
        assert_eq!(card_spans(id, 18, 6), Some(vec![(0, 18, 21), (1, 21, 24)]));
        assert_eq!(card_spans(id, 20, 1), Some(vec![(0, 20, 21)]));
        // a layer's calls go to its card and come back
        let before = pinned_device();
        assert_eq!(on_layer_card(id, 30, current_device), 1);
        assert_eq!(on_layer_card(id, 3, current_device), 0);
        assert_eq!(pinned_device(), before);
        let mut seen = Vec::new();
        on_each_card(id, || seen.push(current_device()));
        assert_eq!(seen, vec![0, 1]);
        // one card is no cut
        card_plan_set(id, Some(Arc::new(vec![(0, 0, 41)])));
        assert!(!card_plan_active(id));
        card_plan_set(id, None);
        assert_eq!(card_spans(id, 0, 42), None);
    }
}

/// How many GPUs this process can address (wgpu adapter count; 1 on
/// Metal, 0 without a backend).
pub fn device_count() -> usize {
    #[cfg(feature = "cuda")]
    if crate::gpu_cuda::selected() {
        return crate::gpu_cuda::device_count();
    }
    #[cfg(all(feature = "gpu", not(target_os = "macos")))]
    {
        return crate::gpu_wgpu::adapter_count();
    }
    #[cfg(not(all(feature = "gpu", not(target_os = "macos"))))]
    {
        // macOS on the wgpu backend (`CMF_GPU=wgpu`): its adapters, and the test aid's virtual cards
        #[cfg(feature = "gpu")]
        if backend() == Backend::Wgpu {
            return crate::gpu_wgpu::adapter_count().max(1);
        }
        usize::from(backend_available())
    }
}

/// Weight budget of the current GPU in bytes; 0 when there is none and
/// u64::MAX on unified memory (where the OS pages shared RAM and the
/// question "does the model fit the card" has no separate answer).
pub fn vram_budget() -> u64 {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::vram_budget();
    }
    #[cfg(all(feature = "gpu", not(target_os = "macos")))]
    {
        return crate::gpu_wgpu::device_vram_budget();
    }
    // Apple silicon: wgpu's own budget while it runs (its share of the
    // shared memory, `uma_budget`); the native Metal path keeps none
    #[cfg(all(feature = "gpu", target_os = "macos"))]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::device_vram_budget();
    }
    #[cfg(not(all(feature = "gpu", not(target_os = "macos"))))]
    {
        if backend_available() { u64::MAX } else { 0 }
    }
}

/// The card the selected GPU backend runs on, for status reports: "<name> /
/// CUDA" or "<name> / Vulkan" (DX12, …); None on the CPU and on Apple's Metal
/// path. Brings the backend up when it is selected and not up yet, as the
/// first request would.
pub fn active_device() -> Option<String> {
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::device_name().map(|n| format!("{n} / CUDA")),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::device_label(),
        _ => None,
    }
}

/// [`active_device`] with Apple's Metal path included ("Apple M4 / Metal"):
/// what the engine computes on, as a person would name it. None on the CPU.
pub fn active_device_label() -> Option<String> {
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::device_name().map(|n| format!("{n} / Metal"));
    }
    active_device()
}

/// Memory in use on the active card for status reports: the allocator's
/// blocks on wgpu, the driver's count on CUDA; None on the CPU and Metal.
pub fn device_bytes_in_use() -> Option<u64> {
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::device_bytes_in_use(),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::device_bytes_in_use(),
        _ => None,
    }
}

/// Bytes currently accounted as resident weight buffers on the active wgpu
/// adapter.  This is the logical device-local weight set; physical driver
/// allocations are reported separately by the platform tools.
pub fn resident_bytes() -> u64 {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::resident_bytes();
    }
    #[cfg(feature = "gpu")]
    {
        if backend() == Backend::Wgpu {
            return crate::gpu_wgpu::resident_bytes();
        }
    }
    0
}

/// Negotiated PCIe link, reported capabilities, and sampled device-wide traffic.
/// Directions are relative to the GPU. Missing counters are not zero traffic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct PcieInfo {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub r#gen: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_gen: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rx_kb_s: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tx_kb_s: Option<u32>,
}

/// Per-card inventory and telemetry entry for server health/dashboard reporting.
#[derive(Debug, Clone, serde::Serialize)]
pub struct GpuCardInfo {
    pub index: usize,
    pub name: String,
    pub api: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arch: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_used_mb: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_total_mb: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_limit_mb: Option<u64>,
    pub resident_mb: u64,
    pub active: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layers: Option<[usize; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peer_link: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub utilization_pct: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature_c: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub power_w: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pcie: Option<PcieInfo>,
    /// True on Apple silicon: the GPU shares system memory, not a PCIe link.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub unified_memory: bool,
}

#[test]
fn pcie_serializes_partial_readings_and_zero_traffic() {
    let sample = PcieInfo { r#gen: Some(4), width: Some(8), rx_kb_s: Some(0), ..Default::default() };
    assert_eq!(serde_json::to_value(sample).unwrap(), serde_json::json!({"gen": 4, "width": 8, "rx_kb_s": 0}));
}

/// Multi-GPU cluster inventory for the active execution backend.
#[derive(Debug, Clone, serde::Serialize)]
pub struct GpuInventory {
    pub cards: Vec<GpuCardInfo>,
    pub mode: String,
    pub peer_p2p: bool,
}

/// Enumerate all visible GPUs along with role, layer split, memory, and live utilization.
pub fn cards_info(num_layers: usize, replica_devices: &[usize]) -> GpuInventory {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::cards_info(num_layers, replica_devices);
    }
    if let Some(label) = active_device_label() {
        let (name, api) = label.rsplit_once(" / ").unwrap_or((&label, ""));
        let budget = vram_budget();
        let limit = (budget != u64::MAX && budget > 0).then_some(budget / (1024 * 1024));
        let used = device_bytes_in_use().map(|b| b / (1024 * 1024));
        return GpuInventory {
            cards: vec![GpuCardInfo {
                index: 0,
                name: name.to_string(),
                api: api.to_string(),
                arch: None,
                memory_used_mb: used,
                memory_total_mb: limit,
                memory_limit_mb: limit,
                resident_mb: resident_bytes() / (1024 * 1024),
                active: true,
                layers: (num_layers > 0).then_some([0, num_layers]),
                role: Some("single".into()),
                tags: Vec::new(),
                peer_link: None,
                utilization_pct: None,
                temperature_c: None,
                power_w: None,
                #[cfg(all(feature = "gpu", any(target_os = "linux", target_os = "windows")))]
                pcie: crate::gpu_wgpu::pcie_info(),
                #[cfg(not(all(feature = "gpu", any(target_os = "linux", target_os = "windows"))))]
                pcie: None,
                unified_memory: cfg!(all(target_vendor = "apple", target_arch = "aarch64")) && api == "Metal",
            }],
            mode: "single".into(),
            peer_p2p: false,
        };
    }
    let _ = (num_layers, replica_devices);
    GpuInventory { cards: Vec::new(), mode: "cpu".into(), peer_p2p: false }
}

/// [`cards_info`] for a process that computes nothing itself: what the driver says, with no backend brought up for it. Cards of
/// the CUDA backend only (when it is the one chosen); empty for the others, whose memory is not known without a device.
pub fn cards_idle() -> GpuInventory {
    #[cfg(feature = "cuda")]
    if crate::gpu_cuda::selected() && crate::gpu_cuda::device_count() > 0 {
        return crate::gpu_cuda::cards_info(0, &[]);
    }
    GpuInventory { cards: Vec::new(), mode: "idle".into(), peer_p2p: false }
}

/// Context-free list of visible CUDA cards `(ordinal, name, total_mb)` for Settings choices.
pub fn cuda_card_choices() -> Vec<(usize, String, u64)> {
    #[cfg(feature = "cuda")]
    {
        return crate::gpu_cuda::cuda_card_choices();
    }
    #[cfg(not(feature = "cuda"))]
    Vec::new()
}

/// If the CUDA context entered an unrecoverable sticky error state, return the reason.
pub fn cuda_poisoned() -> Option<String> {
    #[cfg(feature = "cuda")]
    {
        return crate::gpu_cuda::cuda_poisoned();
    }
    #[cfg(not(feature = "cuda"))]
    None
}

/// Sealed O(1) device mirror count and logical bytes for one pipeline id.
/// Zero is returned when wgpu is unavailable or the sequence has not reached
/// an O(1) seal yet.
pub fn o1_device_stats(kv_id: u64) -> (usize, u64) {
    #[cfg(feature = "gpu")]
    {
        if backend() == Backend::Wgpu {
            return crate::gpu_wgpu::o1_device_stats(kv_id);
        }
        #[cfg(feature = "cuda")]
        if backend() == Backend::Cuda {
            return crate::gpu_cuda::o1_device_stats(kv_id);
        }
    }
    let _ = kv_id;
    (0, 0)
}

/// Device weight bytes uploaded so far (wgpu; 0 on other backends).
/// Steady-state windows must show a ZERO delta — growth mid-benchmark
/// means eviction/re-upload and disqualifies the number.
pub fn upload_bytes() -> u64 {
    #[cfg(feature = "gpu")]
    {
        return crate::gpu_wgpu::UPLOAD_BYTES.load(std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(feature = "gpu"))]
    0
}

/// Measure a transient host-to-device upload when the wgpu backend is
/// compiled in. CPU-only builds keep the benchmark command available and
/// report no device measurement instead of referring to the gated module.
pub fn upload_bandwidth_probe(block: usize, rounds: usize) -> Option<f64> {
    #[cfg(feature = "gpu")]
    {
        return crate::gpu_wgpu::upload_bandwidth_probe(block, rounds);
    }
    let _ = (block, rounds);
    None
}

/// Which half of the run is asking.
///
/// The phase exists because the graph is plausibly two decisions, not
/// one — but on the hardware measured so far it is only ever a decode
/// decision. On an Adreno 642L with bonsai-1.7b, from identical clean
/// starts and two repeats each: decode 11.6 tok/s without it and 0.72
/// with, while prefill is 4.2 either way. A first reading of 3.4 -> 18.0
/// for prefill did not survive a controlled re-run — it was a dirty
/// probe cache between configurations, not the graph, and the prefill
/// route through the graph is GDN-only in the first place, which this
/// dense model never takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GraphPhase {
    Prefill,
    Decode,
}

/// The one place that decides whether the whole-token graph runs.
///
/// `CMF_GPU_WGPU_GRAPH`: `0` off everywhere, `prefill` only for the
/// prompt, anything else on everywhere. Unset: desktop-class GPUs take
/// it for both phases; phone-class UMA takes it for PREFILL only, which
/// is the measurement above rather than a guess — the per-op path keeps
/// decode, where it is seventeen times better.
pub fn wgpu_graph_on(phase: GraphPhase) -> bool {
    match std::env::var("CMF_GPU_WGPU_GRAPH").ok().as_deref() {
        Some("0") => false,
        Some("prefill") => phase == GraphPhase::Prefill,
        Some(_) => true,
        None => {
            if wgpu_graph_default() {
                return true;
            }
            // Integrated/mobile keeps the per-op path for BOTH phases —
            // unchanged, because the measurement that would have bought
            // prefill a graph did not reproduce. `=prefill` is there for
            // the device where it does; the default does not guess.
            let _ = phase;
            false
        }
    }
}

/// The batched prefill's whole-run attend is tiled on this device (see
/// `gpu_wgpu::batched_attend_tiled`); false without the wgpu feature.
pub fn batched_attend_tiled() -> bool {
    // The CUDA batch graph attends a whole chunk with two GEMMs a head.
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return true;
    }
    #[cfg(feature = "gpu")]
    {
        crate::gpu_wgpu::batched_attend_tiled()
    }
    #[cfg(not(feature = "gpu"))]
    {
        false
    }
}

/// A prompt chunk of this head shape attends in one dispatch on the matrix
/// units of a wgpu card (`pf_narrow`).
pub fn batched_attend_narrow(nh: usize, nkv: usize, hd: usize) -> bool {
    #[cfg(feature = "gpu")]
    {
        backend() == Backend::Wgpu && crate::gpu_wgpu::batched_attend_narrow(nh, nkv, hd)
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (nh, nkv, hd);
        false
    }
}

/// Prompt rows per batched-graph chunk when the CUDA backend runs the
/// graphs (`CMF_CUDA_BATCH`), None on every other backend.
pub fn cuda_batch_rows() -> Option<usize> {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return Some(crate::gpu_cuda::batch_rows());
    }
    None
}

/// The CUDA backend is the one in use.
/// CUDA: whether a narrow product of tensor `idx` may take the dense plane
/// without evicting another (see `gpu_cuda::h3_plane_fits`).
#[allow(unused_variables)]
pub fn cuda_plane_fits(model: &Arc<CmfModel>, idx: usize) -> bool {
    #[cfg(feature = "cuda")]
    {
        crate::gpu_cuda::h3_plane_fits(model, idx)
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

/// CUDA: a pipeline that has the card to itself lets the per-op plane cache
/// grow into free memory (see `gpu_cuda::h3_planes_grow`). A no-op elsewhere.
#[allow(unused_variables)]
pub fn planes_may_grow(on: bool) {
    #[cfg(feature = "cuda")]
    crate::gpu_cuda::h3_planes_grow(on);
}

/// Hy4-flash SFq calibration capture on the CUDA hybrid (see
/// `gpu_cuda::hy4_capture_begin`); false without a CUDA backend.
pub fn hy4_capture_begin(layers: usize, dim: usize, ne: usize) -> bool {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::hy4_capture_begin(layers, dim, ne);
    }
    let _ = (layers, dim, ne);
    false
}

/// The rows the capture took (and the capture disarmed).
pub fn hy4_capture_take() -> Option<Vec<(Vec<f32>, Vec<f32>)>> {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::hy4_capture_take();
    }
    None
}

/// The Metal backend is the selected one.
pub fn metal_active() -> bool {
    #[cfg(target_os = "macos")]
    {
        backend() == Backend::Metal
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

pub fn cuda_active() -> bool {
    #[cfg(feature = "cuda")]
    {
        backend() == Backend::Cuda
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

pub fn wgpu_graph_default() -> bool {
    // The CUDA backend serves the same two graph contracts (token, batch).
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return true;
    }
    #[cfg(feature = "gpu")]
    {
        // Discrete cards always; Apple-silicon UMA on macOS too — desktop
        // -class GPUs where the graph measured ~2x the CPU on the Qwen3.6
        // family (M4: 13.3 tok/s against 7.3). Phone-class UMA (Android/
        // iOS builds) keeps the per-op probe path: tiled mobile GPUs have
        // turned the ~300-dispatch graph into seconds per token.
        matches!(backend(), Backend::Wgpu)
            && (crate::gpu_wgpu::discrete_active()
                || (cfg!(target_os = "macos") && crate::gpu_wgpu::adapter_up()))
    }
    #[cfg(not(feature = "gpu"))]
    {
        false
    }
}

/// q8_row/q8_2f matvec, rows [row0, row0+rows). `xs` — prescaled by the column scale.
#[allow(clippy::too_many_arguments, unused_variables)]
pub fn q8_matvec_range(
    model: &Arc<CmfModel>,
    idx: usize,
    row0: usize,
    row_scale: &[f32],
    xs: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => {
            crate::gpu_metal::q8_matvec_range(model, idx, row0, row_scale, xs, rows, cols, out)
        }
        #[cfg(feature = "gpu")]
        Backend::Wgpu => {
            crate::gpu_wgpu::q8_matvec_range(model, idx, row0, row_scale, xs, rows, cols, out)
        }
        Backend::None => false,
        #[cfg(feature = "cuda")]
        Backend::Cuda => false,
    }
}

/// Decode-exact short q8_2f panel for the banked MiMo head.
pub(crate) fn q82_short_rows(
    model: &Arc<CmfModel>,
    idx: usize,
    xs: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> bool {
    #[cfg(feature = "gpu")]
    if enabled_here() && backend() == Backend::Wgpu {
        return crate::gpu_wgpu::q82_short_rows(model, idx, xs, b, rows, cols, out);
    }
    let _ = (model, idx, xs, b, rows, cols, out);
    false
}

/// GEMM of a prefill batch: `pre` — prescaled inputs row-major [b, cols],
/// out — row-major [b, rows].
#[allow(clippy::too_many_arguments, unused_variables)]
/// The two-field int8 GEMM with the column field left for the device.
/// wgpu only — Metal's int8 kernel takes a pre-scaled activation, so the
/// caller keeps that path when this returns `false`.
#[allow(clippy::too_many_arguments)]
pub fn q8_matmat_2f(
    model: &Arc<CmfModel>,
    idx: usize,
    row_scale: &[f32],
    col_field: &[f32],
    xs: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> bool {
    #[allow(unreachable_patterns)]
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => {
            crate::gpu_wgpu::q8_matmat_2f(model, idx, row_scale, col_field, xs, b, rows, cols, out)
        }
        // the codec's dense plane on the card (cached while it fits), TF32
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::h3_matmat(model, idx, xs, b, rows, cols, out),
        _ => false,
    }
}

pub fn q8_matmat(
    model: &Arc<CmfModel>,
    idx: usize,
    row_scale: &[f32],
    pre: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => {
            crate::gpu_metal::q8_matmat(model, idx, row_scale, pre, b, rows, cols, out)
        }
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::q8_matmat(model, idx, row_scale, pre, b, rows, cols, out),
        Backend::None => false,
        #[cfg(feature = "cuda")]
        Backend::Cuda => false,
    }
}

/// q1 matvec: raw f32 activations, tile-embedded scales. Metal only
/// for now (wgpu q1 WGSL is queued); false = CPU fallback.
#[allow(unused_variables)]
pub fn q1_matvec(
    model: &Arc<CmfModel>,
    idx: usize,
    xs: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::q1_matvec(model, idx, xs, rows, cols, out),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::q1_matvec(model, idx, xs, rows, cols, out),
        Backend::None => false,
        #[cfg(feature = "cuda")]
        Backend::Cuda => false,
    }
}

/// q1g matvec (sign + scale planes, raw f32 activations); the q1 kernel's
/// walk and sums, so a uniform-scale repack matches `q1_matvec` bit for
/// bit. false = CPU fallback.
#[allow(unused_variables)]
pub fn q1g_matvec(
    model: &Arc<CmfModel>,
    idx: usize,
    xs: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::q1g_matvec(model, idx, xs, rows, cols, out),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::q1g_matvec(model, idx, xs, rows, cols, out),
        Backend::None => false,
        #[cfg(feature = "cuda")]
        Backend::Cuda => false,
    }
}

/// Whole attention sub-block on the wgpu token graph (drop-in for
/// `qwen_attention`): normed hidden in, O-projection out, resident device
/// K/V mirror. false = refusal / not the wgpu backend → CPU path.
#[allow(clippy::too_many_arguments)]
pub fn attn_dropin(
    model: &Arc<CmfModel>,
    kv_id: u64,
    layer: usize,
    normed: &[f32],
    wq_idx: usize,
    wk_idx: usize,
    wv_idx: usize,
    wo_idx: usize,
    q_norm: Option<&[f32]>,
    k_norm: Option<&[f32]>,
    late_qk_norm: bool,
    invf: &[f32],
    nh: usize,
    nkv: usize,
    hd: usize,
    rd: usize,
    hidden: usize,
    pos: usize,
    cap: usize,
    gemma: bool,
    eps: f32,
    cpu_k: &[Vec<f32>],
    cpu_v: &[Vec<f32>],
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::attn_dropin_gpu(
            model, kv_id, layer, normed, wq_idx, wk_idx, wv_idx, wo_idx, q_norm, k_norm,
            late_qk_norm, invf, nh, nkv, hd, rd, hidden, pos, cap, gemma, eps, cpu_k, cpu_v, out,
        ),
        #[allow(unused_variables)]
        _ => false,
    }
}

/// Descriptor operation attached to a graph weight.  `None` is the default
/// for ordinary CMF files; Prism weights are admitted only when the token
/// graph carries this explicit transform contract.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GraphPrismOp {
    None,
    Forward,
    InverseEmbedding,
}

/// Graph kind of a binary low-rank (`blr`, dtype 19) weight: two stage
/// dispatches (V, U) over the resident payload instead of one matvec. Only
/// the wgpu token graph builder asks for it (`QTensor::graph_weight_or_blr`).
pub const GRAPH_KIND_BLR: u8 = 11;

/// Graph kind of an f16 weight of a text model's f16 file, read from the
/// map as it lies (row-major halves). Only the CUDA backend has kernels for
/// it (`gpu_cuda`'s dense arm: an f16 row per warp in decode, the plane
/// itself as the prompt GEMM's f16 operand), so `QTensor::graph_weight`
/// hands it out only while CUDA is the backend.
pub const GRAPH_KIND_F16: u8 = 16;

/// One weight in the whole-token graph: tensor idx + a codec tag (0=q8_row,
/// 1=q1, 2=q4_tiled, 3=q1t, 4=f32, … 11=blr, 16=f16) + per-row scales (q8_row only) + the raw f32
/// data (kind 4 only — small unquantized projections like GDN in_proj_a/b).
pub struct GraphW<'a> {
    pub idx: usize,
    pub kind: u8,
    pub row_scale: &'a [f32],
    pub data: &'a [f32],
    pub prism: GraphPrismOp,
    pub affine: bool,
}

/// A layer's token-mixing op: standard attention or a GDN (linear-attention)
/// block. The surrounding norms + SwiGLU FFN are common to both.
pub enum GraphAttn<'a> {
    Full {
        wq: GraphW<'a>,
        wk: GraphW<'a>,
        wv: GraphW<'a>,
        wo: GraphW<'a>,
        q_norm: Option<&'a [f32]>,
        k_norm: Option<&'a [f32]>,
        /// HunYuan dense: q/k norm after RoPE (rope-kernel flag bit 32).
        late_qk_norm: bool,
        /// (bq, bk, bv) attention biases (Qwen2). None ⇒ no bias.
        bias: Option<(&'a [f32], &'a [f32], &'a [f32])>,
        /// Qwen3.5 gated attention: wq emits 2·nh·hd (q||gate per head), the
        /// attention output is scaled by sigmoid(gate) before the O projection.
        output_gate: bool,
        cpu_k: &'a [Vec<f32>],
        cpu_v: &'a [Vec<f32>],
        /// Absolute position of `cpu_k`/`cpu_v` row 0
        /// (`LayerKvCache::base`): a sliding layer that keeps only its
        /// tail stores rows from there on. 0 for every untrimmed layer.
        cpu_base: usize,
        /// This layer's own attention geometry, when the model's layers do
        /// not share one (MiMo-V2: 4/8 KV heads, 128-wide V under 192-wide
        /// heads, sliding windows with learned sinks, two RoPE tables).
        /// None = the call-wide (nkv, hd, rd, invf), V as wide as K, full
        /// context and a plain softmax — the historical contract, whose
        /// kernels and dispatch are untouched.
        geom: Option<GraphAttnGeom<'a>>,
        /// Spark-X2.5 head-wise output gate: `self_attn.g_proj`
        /// `[num_heads, hidden]` against the attention's normed input; head
        /// h's output is scaled by sigmoid(g[h]) before the O projection.
        /// None = no such gate (every other model).
        head_gate: Option<GraphW<'a>>,
    },
    Gdn {
        qkv: GraphW<'a>,
        z: GraphW<'a>,
        a: GraphW<'a>,
        b: GraphW<'a>,
        out: GraphW<'a>,
        conv1d: &'a [f32],
        a_log: &'a [f32],
        dt_bias: &'a [f32],
        norm: &'a [f32],
        nv: usize,
        nk: usize,
        dk: usize,
        dv: usize,
        kk: usize,
        /// CPU recurrent state `[ring (kk-1)·cdim | S nv·dk·dv]` — seeds the
        /// device mirror when prefill ran on the host (o1 collection, CPU
        /// fallback): a zero-initialized device state at decode is exactly
        /// the "coherent but contextless" garble.
        cpu_state: &'a [f32],
        /// Block-diffusion preview weights (Clover); `None` on every
        /// causal model. Read only under `enter_block_preview`.
        preview: Option<GdnPreviewW<'a>>,
    },
    /// LFM2 gated short convolution: a fused (B, C, x) projection, a
    /// depthwise causal conv over a (kernel−1)-deep per-channel ring,
    /// C-gating, and an output projection. This mixer is what most of an
    /// LFM2 stack is (22 of the 2.6B's 30 layers), and before it had a
    /// graph arm the whole model fell to the per-op path — ~100 submits
    /// a token, 22 tok/s on an A100 for a 1.4 GB file.
    ShortConv {
        /// [3·hidden, hidden] fused input projection.
        inp: GraphW<'a>,
        /// [hidden, hidden] output projection.
        out: GraphW<'a>,
        /// [hidden · kernel] depthwise taps, `[channel][tap]`, tap
        /// kernel−1 multiplying the current position.
        taps: &'a [f32],
        kernel: usize,
        /// CPU conv ring `[channel][kernel−1]`, slot 0 newest — seeds
        /// the device mirror when prefill ran on the host, which for
        /// this mixer is always (the batch graph declines it).
        cpu_state: &'a [f32],
    },
    /// Kimi Delta Attention (Kimi-Linear): the delta rule with a decay per
    /// key channel, separate q / k / v short convolutions over one ring, a
    /// low-rank decay projection and a sigmoid-gated output norm
    /// (`linear_core::kda_step` has the semantics).
    Kda {
        q: GraphW<'a>,
        k: GraphW<'a>,
        v: GraphW<'a>,
        /// Depthwise taps `[channel][kk]` of the q, k and v convs (one ring
        /// of their channels on the device).
        conv_q: &'a [f32],
        conv_k: &'a [f32],
        conv_v: &'a [f32],
        /// Low-rank decay `f = f_b · (f_a · x)`: `[rank, hidden]`, `[nh·dk, rank]`.
        f_a: GraphW<'a>,
        f_b: GraphW<'a>,
        dt_bias: &'a [f32],
        /// `[nh]`, `[dk]` or `[nh·dk]` (broadcast by length).
        a_log: &'a [f32],
        /// `[nh, hidden]`: β = σ(b · x).
        b: GraphW<'a>,
        /// The output gate `g_b · (g_a · x)` (`g_b` None: `g_a` is full rank).
        g_a: GraphW<'a>,
        g_b: Option<GraphW<'a>>,
        /// `[dv]`, the per-head gated RMS norm.
        o_norm: &'a [f32],
        out: GraphW<'a>,
        nh: usize,
        dk: usize,
        dv: usize,
        kk: usize,
        /// Some(lb): log-decay = lb·σ(exp(A)·(f + bias)); None: −exp(A)·softplus(f + bias).
        lower_bound: Option<f32>,
        /// CPU state `[q ring | k ring | v ring | S]` (`KdaCfg::state_len`).
        cpu_state: &'a [f32],
    },
    /// DeepSeek-V2 Multi-head Latent Attention as multi-head attention
    /// (`pipeline::mla_attention`): q (through its low-rank stage), the
    /// latent and its norm, the per-head `[k_rope | k_nope]` keys and the
    /// values; the attention itself is `Full`'s with heads `rope + nope`
    /// wide and V `v_dim` wide.
    Mla {
        q_a: Option<GraphW<'a>>,
        q_a_norm: Option<&'a [f32]>,
        q: GraphW<'a>,
        /// `[lora + rope, hidden]`, the latent first.
        kv_a: GraphW<'a>,
        kv_a_norm: &'a [f32],
        /// `[nh·(nope + v), lora]`, per head `[k_nope | v]`.
        kv_b: GraphW<'a>,
        o: GraphW<'a>,
        nh: usize,
        rope: usize,
        nope: usize,
        v_dim: usize,
        lora: usize,
        scale: f32,
        /// Kimi-Linear: no rotation at all.
        no_rope: bool,
        cpu_k: &'a [Vec<f32>],
        cpu_v: &'a [Vec<f32>],
        cpu_base: usize,
        /// GLM-5.3's DSA: past `topk` positions the layer attends only to
        /// the positions its indexer selects (None: every position).
        dsa: Option<GraphDsa<'a>>,
        /// Hy4-flash's gated MLA: the layer's own rotary table, window,
        /// sinks, element-wise output gate and compressed indexer. None =
        /// the GLM / Kimi / DeepSeek form; a backend without the arm must
        /// decline a layer that carries it.
        hy: Option<GraphMlaHy<'a>>,
    },
}

/// Hy4-flash's additions to MLA (`hy4::Attn`): heads `[rope | nope]` with
/// the rotary pairs half-split, rotated by `invf` (`rope / 2` frequencies);
/// a sliding window (positions a query sees, its own included) or, on the
/// sparse layers, the compressed indexer past `group_topk · ratio`
/// positions; one learned sink logit a head; the attention output scaled by
/// `sigmoid(gate · x)` element-wise before the O projection.
pub struct GraphMlaHy<'a> {
    /// `[nh·v, hidden]` over the layer's normed input.
    pub gate: GraphW<'a>,
    pub sinks: &'a [f32],
    pub window: Option<usize>,
    pub invf: &'a [f32],
    pub indexer: Option<GraphHyIndexer<'a>>,
}

/// Hy4-flash's compressed indexer (`hy4::select_groups` / `pool_group`): the
/// index query over q_a's normed rows, the head weights and the token key
/// over the layer input, the token key's norm, the pooling's value and gate
/// projections over the token keys, the pooled key's norm, the groups'
/// position embedding; rotary on the last `rope` channels of each `id`-wide
/// head (index query at its position, a group's key at its first).
pub struct GraphHyIndexer<'a> {
    /// `[ih·id, q_rank]`.
    pub q: GraphW<'a>,
    /// `[ih, hidden]`, `[id, hidden]` f32.
    pub hw: &'a [f32],
    pub tk: &'a [f32],
    pub tk_norm: &'a [f32],
    /// `[id, id]` f32.
    pub kv: &'a [f32],
    pub kg: &'a [f32],
    pub k_norm: &'a [f32],
    /// `[ratio, id]`.
    pub ape: &'a [f32],
    pub ih: usize,
    pub id: usize,
    pub ratio: usize,
    pub group_topk: usize,
    /// kv_b `[nh·(nope + v), lora]` in f32, for the absorbed attention.
    pub kv_b: &'a [f32],
}

/// A DSA layer's indexer (GLM-5.3, `glm5_next::dsa_forward`): the index
/// query over the normed low-rank query, the index key, pool gate and head
/// weights over the layer input, the key's LayerNorm, the pools' position
/// embedding, kv_b in f32 for the absorbed attention, and the geometry. The
/// incomplete tail is always selected.
pub struct GraphDsa<'a> {
    /// `[ih·id, q_rank]`.
    pub index_q: GraphW<'a>,
    /// `[id, hidden]`.
    pub index_k: GraphW<'a>,
    /// `[id, hidden]`.
    pub pool_gate: GraphW<'a>,
    /// `[ih, hidden]`.
    pub index_weights: GraphW<'a>,
    pub k_norm: &'a [f32],
    pub k_bias: &'a [f32],
    /// `[kpool, id]`.
    pub ape: &'a [f32],
    /// kv_b `[nh·(nope + v), lora]` in f32.
    pub kv_b: &'a [f32],
    pub ih: usize,
    pub id: usize,
    pub topk: usize,
    pub kpool: usize,
}

/// Per-layer attention geometry for the wgpu graphs (see
/// `GraphAttn::Full::geom`). The layer's CPU cache keeps K rows `hd` wide
/// and V rows zero-padded to `hd`; the device mirror stores V `dv` wide,
/// and a windowed layer keeps a ring of the last positions only.
#[derive(Clone, Copy)]
pub struct GraphAttnGeom<'a> {
    /// KV heads of this layer (divides the Q heads).
    pub nkv: usize,
    /// Q/K head width of this layer. The call-wide `hd` for every model
    /// but Gemma-4, whose global layers are 512 wide over 256-wide sliding
    /// ones (`<= 512`, a multiple of 4).
    pub hd: usize,
    /// V head width, `4 <= dv <= hd`, a multiple of 4.
    pub dv: usize,
    /// Rotary width of this layer (NeoX half-split over `[0, rd)`).
    pub rd: usize,
    /// This layer's RoPE inverse frequencies (`rd / 2` of them).
    pub invf: &'a [f32],
    /// YaRN attention-amplitude factor applied after the rotary pair
    /// transform. `1.0` is ordinary RoPE; Mellum's global layers use
    /// `1.277258872…`. This is deliberately per-layer: local and global
    /// layers may have different RoPE tables and factors.
    pub rope_scale: f32,
    /// Positions a query sees, its own included (MiMo-V2 SWA: 128);
    /// None = the whole context.
    pub window: Option<usize>,
    /// Learned per-Q-head sink logits (gpt-oss / MiMo-V2): they join the
    /// softmax max and denominator and carry no value row.
    pub sink: Option<&'a [f32]>,
    /// Gemma-4's scale-less V norm: every V head is RMS-normalized (no
    /// weight) before it is cached, as `attention::vnorm_head` does.
    pub v_norm: bool,
    /// Unlimited-OCR's block-sparse attend. `invf` then holds this position's
    /// rotary angles and the rotation runs at position 1.
    pub dash: Option<GraphDash<'a>>,
    /// Ripple's value residual: this layer's blend and the embedding rows of
    /// the call (one row for a token, a chunk's rows for a batch). V projects
    /// `lerp(embedding, normed, blend)`; Q and K project the normed row.
    pub vres: Option<(f32, &'a [f32])>,
    /// Maxwell's block-sparse support. A backend without the arm must
    /// decline a call that reaches past the dense range (`dense_range`).
    pub route: Option<GraphBlockRoute<'a>>,
}

/// One layer's block router (Maxwell-V1-Flash, `maxwell::route_blocks`): a
/// query attends to the first `prefix` blocks of `block` positions, to its
/// own block and the `local - 1` before it, and to at most `remote` blocks
/// in between, chosen for each KV group by the block's largest token score
/// `q_g · k_t` (ties to the lower block). `q` `[nkv·hd, hidden]` and `k`
/// `[hd, hidden]` project the layer's normed input; both are normed a head
/// (`q_norm`, `k_norm`, the layer's epsilon) and rotated as the layer's
/// queries and keys are. While the blocks in between do not outnumber
/// `remote` every position is attended and the router does not run.
#[derive(Clone, Copy)]
pub struct GraphBlockRoute<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
    pub block: usize,
    pub prefix: usize,
    pub local: usize,
    pub remote: usize,
}

impl GraphBlockRoute<'_> {
    /// Positions below which a query attends to its whole past.
    pub fn dense_range(&self) -> usize {
        (self.prefix + self.local + self.remote) * self.block
    }
}

static WGPU_EXTRA_RESERVE: AtomicU64 = AtomicU64::new(0);

/// A model's own room on a discrete card besides the wgpu backend's default
/// reserve (the largest ask wins): bytes its sequences keep on the card that
/// the default does not foresee. Read when the device is first set up, so a
/// loader asks before the first GPU call; `CMF_GPU_VRAM_MB` overrides it.
pub fn wgpu_reserve_at_least(bytes: u64) {
    WGPU_EXTRA_RESERVE.fetch_max(bytes, Ordering::Relaxed);
}

pub(crate) fn wgpu_extra_reserve() -> u64 {
    WGPU_EXTRA_RESERVE.load(Ordering::Relaxed)
}

static WGPU_WEIGHTS_FLOOR: AtomicU64 = AtomicU64::new(0);

/// The weights a model's graphs need on the card whole (a stack with its own
/// runtime takes no device prefix: short of them every token runs on the
/// host). The extra reserve of [`wgpu_reserve_at_least`] does not take the
/// weight budget below them while the default budget holds them: on a 24 GB
/// card Maxwell's reserve left 17.3 GB for 19.3 GB of weights and the card
/// sat idle. The largest ask wins; `CMF_GPU_VRAM_MB` overrides it.
pub fn wgpu_keep_at_least(bytes: u64) {
    WGPU_WEIGHTS_FLOOR.fetch_max(bytes, Ordering::Relaxed);
}

pub(crate) fn wgpu_weights_floor() -> u64 {
    WGPU_WEIGHTS_FLOOR.load(Ordering::Relaxed)
}

static WGPU_CARD_TOTAL: AtomicU64 = AtomicU64::new(0);

pub(crate) fn wgpu_note_card_total(bytes: u64) {
    WGPU_CARD_TOTAL.store(bytes, Ordering::Relaxed);
}

/// A discrete card's device-local memory as the wgpu backend read it at
/// setup; 0 on unified memory, on a backend that does not say, and before
/// the device is up.
pub fn wgpu_card_total() -> u64 {
    WGPU_CARD_TOTAL.load(Ordering::Relaxed)
}

/// wgpu: card bytes a position takes on the block route (`gpu_wgpu::broute`) over `layers` layers.
pub fn wgpu_route_position_bytes(layers: usize, nkv: usize, hd: usize) -> u64 {
    #[cfg(feature = "gpu")]
    {
        crate::gpu_wgpu::broute::position_bytes(layers, nkv, hd)
    }
    #[cfg(not(feature = "gpu"))]
    {
        (layers * (2 * nkv + 1) * hd * 2) as u64
    }
}

/// wgpu: grow every K/V mirror in steps of `rows` instead of to the next power of two (a model
/// whose positions cost much card memory; 0 restores the power of two).
pub fn wgpu_kv_step(rows: usize) {
    #[cfg(feature = "gpu")]
    crate::gpu_wgpu::set_kv_step(rows);
    #[cfg(not(feature = "gpu"))]
    let _ = rows;
}

static PLAN_EXTRA: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());

/// Card room a model keeps beside its stack for weights that go on the card
/// later (Maxwell's MTP layer, a plan of its own built at the first draft):
/// the CUDA plan of the model's block-routed stack counts it in its reserve,
/// so the rows it fits beside the weights leave that room, and the model's
/// later plans take their weights from it. `model`: `CmfModel::uid`.
pub fn plan_extra_reserve(model: u64, bytes: u64) {
    let mut g = PLAN_EXTRA.lock().unwrap();
    match g.iter_mut().find(|e| e.0 == model) {
        Some(e) => e.1 = e.1.max(bytes),
        None => g.push((model, bytes)),
    }
}

static DRAFT_ROOM: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());

/// Card room a plain stack's CUDA plan leaves for its block drafter (`dflash::Drafter::reserve_beside`), whose weights
/// go on the card after the stack's; 0 once they are there.
pub fn draft_room_set(model: u64, bytes: u64) {
    let mut g = DRAFT_ROOM.lock().unwrap();
    g.retain(|e| e.0 != model);
    if bytes > 0 {
        g.push((model, bytes));
    }
}

pub fn draft_room(model: u64) -> u64 {
    DRAFT_ROOM.lock().unwrap().iter().find(|e| e.0 == model).map_or(0, |e| e.1)
}

static TIGHT_CARD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A model and its drafter fill the card but for the rows (12 GB under Muse Glimmer's q2tp): a prompt chunk whose buffers
/// do not fit beside them goes in pieces of `TIGHT_CHUNK` rows, and a weight expands in narrow bands.
pub fn note_tight_card() {
    TIGHT_CARD.store(true, std::sync::atomic::Ordering::Relaxed);
}

pub fn tight_card() -> bool {
    TIGHT_CARD.load(std::sync::atomic::Ordering::Relaxed)
}

static COLD_BANKS: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());

/// A model whose expert banks are read into the page cache a layer at a time before they go on a card
/// (`expert_store::read_cold`).
pub fn read_cold_banks(model: u64) {
    let mut g = COLD_BANKS.lock().unwrap();
    if !g.contains(&model) {
        g.push(model);
    }
}

pub(crate) fn cold_banks(model: u64) -> bool {
    COLD_BANKS.lock().unwrap().contains(&model)
}

static PACKED_CODES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The model's experts compete for the card's memory: CUDA's tiles pack their rung codes, unless this process has laid out
/// others already.
pub(crate) fn note_packed_codes() {
    PACKED_CODES.store(true, std::sync::atomic::Ordering::Relaxed);
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn packed_codes() -> bool {
    PACKED_CODES.load(std::sync::atomic::Ordering::Relaxed)
}

pub const TIGHT_CHUNK: usize = 128;

/// A prompt of so many rows is worth placing the weights again on such a card (2 to 3 s): read beside the head and the
/// drafter it goes at 230 rows a second, in their place at 370 (RTX 3060, Muse Glimmer's q2tp).
pub const TIGHT_REPLACE_ROWS: usize = 2048;

pub(crate) fn plan_extra(model: u64) -> u64 {
    PLAN_EXTRA.lock().unwrap().iter().find(|e| e.0 == model).map_or(0, |e| e.1)
}

static PLAN_STREAMED: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());

pub(crate) fn note_plan_streamed(model: u64) {
    let mut g = PLAN_STREAMED.lock().unwrap();
    if !g.contains(&model) {
        g.push(model);
    }
}

/// Whether a CUDA plan of this model streams its routed experts through card
/// slots (they did not fit beside the context's rows): every call then waits
/// for the host between its layers.
pub fn plan_streamed(model: u64) -> bool {
    PLAN_STREAMED.lock().unwrap().contains(&model)
}

/// CUDA hybrid arm: the hyper-connection streams the next small-path call of
/// this thread starts from, `[row][stream][hidden]` — a stack whose first
/// layer does not open its range (Maxwell's MTP layer takes the main stack's
/// streams). Dropped by the call that reads them, or by the next one.
pub fn graph_streams_in(streams: Vec<f32>) {
    #[cfg(feature = "cuda")]
    crate::gpu_cuda::streams_in(streams);
    #[cfg(not(feature = "cuda"))]
    let _ = streams;
}

/// CUDA hybrid arm: ask the next small-path call of this thread for its rows'
/// closing streams (before the fold), then take them, `[row][stream][hidden]`;
/// empty when the call kept none.
pub fn graph_streams_want() {
    #[cfg(feature = "cuda")]
    crate::gpu_cuda::streams_want();
}

/// See [`graph_streams_want`].
pub fn graph_streams_take() -> Vec<f32> {
    #[cfg(feature = "cuda")]
    {
        crate::gpu_cuda::streams_take()
    }
    #[cfg(not(feature = "cuda"))]
    {
        Vec::new()
    }
}

/// CUDA hybrid arm, a GPTQ calibration of routed experts: from now on the
/// prompt path keeps, for the routed FFNs of layers `[lo, hi)`, each chunk's
/// normed input rows with the rows' expert ids and route weights
/// ([`moe_tap_end`] takes them: `(layer, rows [b][hidden], ids [b][k],
/// weights [b][k])` in call order). This thread's calls only.
pub fn moe_tap_begin(lo: usize, hi: usize) {
    #[cfg(feature = "cuda")]
    crate::gpu_cuda::moe_tap_begin(lo, hi);
    #[cfg(not(feature = "cuda"))]
    let _ = (lo, hi);
}

/// See [`moe_tap_begin`].
pub fn moe_tap_end() -> Vec<(usize, Vec<f32>, Vec<i32>, Vec<f32>)> {
    #[cfg(feature = "cuda")]
    {
        crate::gpu_cuda::moe_tap_end()
    }
    #[cfg(not(feature = "cuda"))]
    {
        Vec::new()
    }
}

static ROUTE_ROWS: AtomicU64 = AtomicU64::new(0);

/// The positions the CUDA plan of a block-routed stack keeps room for (the
/// context cap, or with no `CMF_MAX_SEQ` the rows that fit beside weights
/// that stay on the card whole).
pub(crate) fn note_route_rows(rows: usize) {
    ROUTE_ROWS.store(rows as u64, Ordering::Relaxed);
}

/// See [`note_route_rows`]; 0 before a plan is built.
pub fn route_rows() -> usize {
    ROUTE_ROWS.load(Ordering::Relaxed) as usize
}

/// Positions a sequence may reach: `CMF_MAX_SEQ`, else 32 768, within the
/// model's own limit (the loader's cap, for the code that sizes device
/// memory by it).
pub fn context_cap(model: &CmfModel) -> usize {
    let cap = std::env::var("CMF_MAX_SEQ").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(32_768);
    model.header.arch.max_position_embeddings.min(cap).max(1)
}

/// Whether the active backend's graphs carry the block router
/// (`GraphBlockRoute`) past the dense range: the CUDA hybrid does
/// (`CMF_BLOCK_ROUTE=0`: the host takes such a sequence over).
pub fn block_route_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // the CUDA hybrid's `hy_route_*` kernels, the wgpu graphs' `broute`
    *ON.get_or_init(|| std::env::var("CMF_BLOCK_ROUTE").as_deref() != Ok("0")) && (cuda_active() || wgpu_active())
}

/// Rows of an Unlimited-OCR prompt chunk on the batch graph: every remote block
/// of its rows must be closed before it starts, so it spans fewer blocks than
/// the local window (4 of 32).
pub const DASH_CHUNK_MAX: usize = 64;

/// One layer's DASH router for the token graph (`gpu_wgpu::uocr`).
#[derive(Clone, Copy)]
pub struct GraphDash<'a> {
    /// `[2·index_dim, hidden]`, the q rows then the k rows.
    pub qk_proj: &'a [f32],
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
    pub head_cls: &'a [f32],
    pub idx_scale: f32,
    pub floor: f32,
    pub sigma: f32,
    pub k: usize,
    pub block: usize,
    pub local_blocks: usize,
    pub nblk: usize,
    /// Candidate blocks of the rows, `coff[row]..coff[row + 1]` per row.
    pub cands: &'a [u32],
    pub coff: &'a [u32],
    /// The rows' rotation angles, `[rows][head_dim / 2]`.
    pub angles: &'a [f32],
}

/// The wgpu graphs carry Ripple's value residual (`CMF_VRES_GRAPH=0`: the host walk).
pub fn vres_graph_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_VRES_GRAPH").as_deref() != Ok("0"))
}

/// Activation of a graph layer's dense FFN, `act(gate)·up`. The code is
/// the word the kernels read (`silu_mul_pre`'s `_c`, the fused gate+up
/// kernels' `_p1`): 0 keeps the historical SiLU expression untouched.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GraphAct {
    Silu,
    /// Exact erf GELU (HF `gelu`), erf by Abramowitz–Stegun 7.1.26 — the
    /// formula `inference::erf_f32` uses on the host.
    GeluErf,
    /// tanh-approximated GELU (HF `gelu_pytorch_tanh`, the Gemma family):
    /// `inference::gelu_tanh` term for term.
    GeluTanh,
    /// MiniMax M3's checked SwiGLU-OAI contract. A backend may admit this
    /// only through an exact matching kernel; generic SiLU must never be used
    /// as a substitute.
    SwiGluOaiM3,
}

impl GraphAct {
    pub fn code(self) -> u32 {
        match self {
            Self::Silu => 0,
            Self::GeluErf => 1,
            Self::GeluTanh => 2,
            Self::SwiGluOaiM3 => 3,
        }
    }
}

/// Per-layer weights for the whole-token wgpu graph.
/// SenseNova-Loop mHC of one graph layer (two streams, `sensenova::Mhc`):
/// the attention and FFN routers (`[8, 2·hidden]` f32 and their biases),
/// whether this layer opens the range (copies the hidden into both
/// streams) or closes it (hands the streams' mean on), the Sinkhorn
/// iterations and the branch scale.
#[derive(Clone, Copy)]
pub struct GraphMhc<'a> {
    pub attn_w: &'a [f32],
    pub attn_b: &'a [f32],
    pub ffn_w: &'a [f32],
    pub ffn_b: &'a [f32],
    pub enter: bool,
    pub leave: bool,
    pub iters: usize,
    pub pre_scale: f32,
    /// DeepSeek-V4's form (GLM-5.3): Some = the logits scaled per group
    /// (pre, post, mix) before their base is added, `pre = σ + eps`, the mix
    /// a row softmax plus eps then eps-floored column / row normalizations,
    /// and the router's RMS taken with `rms_eps`. None = SenseNova-Loop's
    /// log-domain Sinkhorn.
    pub dsv4: Option<GraphMhcDsv4>,
    /// The range's closing fold (`leave`): Some = Hy4-flash's head,
    /// `σ(l·scale + base) + eps` over `[ns, ns·hidden]` router weights;
    /// None = the streams' mean. A backend without the arm must decline it.
    pub head: Option<GraphMhcHead<'a>>,
}

/// Whether a stack carries any Hy4-flash arm (identity hyper-connections,
/// its gated MLA, latent experts, Engram): a backend that has no kernels for
/// them declines the whole call rather than run the layers without them.
pub fn hy_layers(layers: &[GraphLayer]) -> bool {
    layers.iter().any(|l| {
        l.engram.is_some()
            // (a learned closing fold over the DeepSeek-V4 form is Maxwell's, not Hy4-flash's)
            || l.mhc.as_ref().is_some_and(|m| m.dsv4.is_some_and(|d| d.ihc.is_some()))
            || matches!(&l.attn, GraphAttn::Mla { hy: Some(_), .. })
            || matches!(&l.ffn, GraphFfn::Moe { latent: Some(_), .. } | GraphFfn::Moe { shared_limit: Some(_), .. })
    })
}

/// Hy4-flash's closing hyper-connection fold (`hc_head`).
#[derive(Clone, Copy)]
pub struct GraphMhcHead<'a> {
    pub w: &'a [f32],
    pub base: &'a [f32],
    pub scale: f32,
}

/// DeepSeek-V4 / GLM-5.3 mHC constants of a layer (see `GraphMhc::dsv4`):
/// the attention and FFN routers' three group scales, the Sinkhorn epsilon
/// and the router input's RMS epsilon.
#[derive(Clone, Copy)]
pub struct GraphMhcDsv4 {
    pub attn_scale: [f32; 3],
    pub ffn_scale: [f32; 3],
    pub eps: f32,
    pub rms_eps: f32,
    /// Hy4-flash's identity hyper-connections: Some(magnitude) = the router
    /// has `2·ns` logits (pre, post) and no mix, the streams are never
    /// mixed, `post = magnitude·σ + eps`. A backend without the arm must
    /// decline it.
    pub ihc: Option<f32>,
}

pub struct GraphLayer<'a> {
    /// SenseNova-Loop mHC streams around both sub-layers (None: plain
    /// residual).
    pub mhc: Option<GraphMhc<'a>>,
    pub input_norm: &'a [f32],
    pub attn: GraphAttn<'a>,
    pub post_norm: &'a [f32],
    pub ffn: GraphFfn<'a>,
    /// Gemma sandwich norms: the token mixer's output and the FFN's output
    /// are RMS-normed with these weights before their residual adds.
    pub attn_out_norm: Option<&'a [f32]>,
    pub ffn_out_norm: Option<&'a [f32]>,
    /// Gemma-4 `layer_scalar`: the residual stream is multiplied by it at
    /// the end of the layer.
    pub layer_scale: Option<f32>,
    /// Hy4-flash's Engram: a residual added to the mHC streams before the
    /// attention's fold. A backend without the arm must decline it.
    pub engram: Option<GraphEngram<'a>>,
}

/// One Engram layer of a graph call (`hy4::Engram::apply`): the host's
/// looked-up memory rows of the call, the value and per-stream key
/// projections over them (with biases), the norms (`eps`, torch's bf16
/// default) and the per-stream scales.
pub struct GraphEngram<'a> {
    /// `[rows][mem]`: a row a call position; `on[r]` false = the position
    /// adds nothing (an image or pad token).
    pub mem: &'a [f32],
    pub on: &'a [bool],
    pub mem_dim: usize,
    /// `[hidden, mem]`, its bias.
    pub value: GraphW<'a>,
    pub value_b: &'a [f32],
    /// One `[hidden, mem]` key projection, bias and two norms a stream.
    pub keys: Vec<GraphW<'a>>,
    pub key_b: Vec<&'a [f32]>,
    pub norm_key: Vec<&'a [f32]>,
    pub norm_query: Vec<&'a [f32]>,
    pub gamma: &'a [f32],
    /// `[ns, hidden]`.
    pub hc_scales: &'a [f32],
    pub eps: f32,
}

/// Hy4-flash's latent MoE: the routed experts read `down · x` and their
/// mixture goes back through `up`; the router and the shared expert read x.
pub struct GraphMoeLatent<'a> {
    /// `[dim, hidden]`, `[hidden, dim]`.
    pub down: GraphW<'a>,
    pub up: GraphW<'a>,
    pub dim: usize,
}

/// A SwiGLU shared MoE expert whose intermediate width or packed layout does
/// not match the routed expert bank.  Most MoE checkpoints put the shared
/// expert in the same packed bank as the routed experts, but Flint keeps its
/// 1024-wide shared expert beside 512-wide routed experts.  Keeping this
/// descriptor separate lets the graph run the existing routed-bank kernels
/// and add the shared expert through the ordinary dense q4tp path, rather
/// than silently falling all the way back to per-op execution.
pub struct GraphMoeDetachedShared<'a> {
    pub gate: GraphW<'a>,
    pub up: GraphW<'a>,
    pub down: GraphW<'a>,
    pub width: usize,
}

/// The FFN of one graph layer: a dense SwiGLU trio, or a routed MoE —
/// router + top-k selection + all selected experts run ON DEVICE (the
/// routing decision depends on the resident hidden state, so a CPU
/// round-trip per layer would forfeit the one-submit design).
pub enum GraphFfn<'a> {
    /// A singleton attention-only batch graph. Returns the post-attention
    /// residual, allowing a dynamic expert bank to own the FFN separately.
    AttentionOnly,
    Dense {
        gate: GraphW<'a>,
        up: GraphW<'a>,
        down: GraphW<'a>,
        /// act(gate)·up. The builders refuse an activation with no arm here
        /// (before this field the graph computed SiLU for any dense FFN).
        act: GraphAct,
        /// Ripple's clamped SwiGLU: the gate cut from above and the up branch
        /// on both sides at this value before `silu(gate)·up`; 0 = none.
        limit: f32,
        /// A second triple of the same layer, added to the first one's
        /// output: the layer's hot neurons in their own codec (`cortiq
        /// hot-bake`, stored as the layer's one tube). Same activation and
        /// clamp as the first.
        hot: Option<GraphMoeDetachedShared<'a>>,
    },
    Moe {
        /// Router logits weight (f32, kind 4) `[n_exp, hidden]`.
        router: GraphW<'a>,
        /// Shared-expert sigmoid gate (f32) `[1, hidden]`.
        shared_gate: GraphW<'a>,
        /// Per-expert q4_tiled directory indices `(gate, up, down)`;
        /// the SHARED expert rides as the LAST entry — the select
        /// kernel pins it with the sigmoid weight.
        experts: Vec<(usize, usize, usize)>,
        /// Routed experts (shared excluded).
        n_exp: usize,
        top_k: usize,
        inter: usize,
        /// Exact gate/up activation used by every uniformly packed routed
        /// expert (and its in-bank shared expert, if any). The graph builder
        /// verifies uniformity before encoding one kernel contract for the
        /// layer.
        act: GraphAct,
        norm_topk: bool,
        /// Expert weight layout, uniform across the layer: `false` =
        /// q4_tiled (18 B tiles, inline f16 scale), `true` = q4tp
        /// (16 B nibbles + a per-row ladder plane). The two differ only
        /// in where the scale comes from, so they share every kernel
        /// but the weight-staging block.
        q4tp: bool,
        /// `true` = the gate/up experts are `q2tp` (2-bit plane) while
        /// `down` stays q4tp — the mixed profile a 2-bit-class checkpoint
        /// converts into. Only meaningful with `q4tp: true`.
        gu_q2: bool,
        /// `true` = every expert's gate, up AND down is q8_2f (int8 body,
        /// f16 row scales, f16 column field; Mellum2.1's quality file).
        /// `q4tp` and `gu_q2` are false then. Its own kernels: each
        /// expert's input is multiplied by THAT expert's column field.
        q82: bool,
        /// LFM2-MoE / DeepSeek-V3 `noaux_tc` routing: per-expert sigmoid
        /// scores instead of a softmax. `sigmoid_denom_eps` carries the
        /// source architecture's selected-score renormalization floor.
        sigmoid: bool,
        sigmoid_denom_eps: f32,
        /// Per-expert SELECTION bias: added to the score for the top-k
        /// choice only — the mixing weights stay unbiased (noaux_tc).
        bias: Option<&'a [f32]>,
        /// Whether a shared expert rides as the last `experts` entry.
        /// LFM2-MoE has none; the select kernel then leaves slot `top_k`
        /// unwritten and the expert loop runs `top_k` slots, not +1.
        has_shared: bool,
        /// A separately evaluated, ungated shared SwiGLU expert.  It is
        /// deliberately outside `experts`: those tensors cannot share the
        /// routed bank's stride when their intermediate width differs.
        detached_shared: Option<GraphMoeDetachedShared<'a>>,
        /// The shared expert carries a sigmoid gate (Qwen2/3-MoE). `false`
        /// with `has_shared`: the shared expert enters with weight 1
        /// (DeepSeek-V3 / HunYuan hy_v3) and `shared_gate` is a stand-in
        /// the select kernels ignore.
        shared_gated: bool,
        /// Multiplier on the routed mixing weights after the optional
        /// renormalization (`routed_scaling_factor`); 1.0 = none.
        route_scale: f32,
        /// SwiGLU clamp of every routed and shared expert (GLM-5.3: the gate
        /// from above, up on both sides), 0 = none. The CUDA hybrid's pair
        /// epilogue takes it; the wgpu graphs decline a clamped bank.
        limit: f32,
        /// The shared expert's own clamp when it differs (Hy4-flash: none
        /// beside clamped routed experts); None = `limit`.
        shared_limit: Option<f32>,
        /// Latent experts (Hy4-flash); None = experts at full width. A
        /// backend without the arm must decline it.
        latent: Option<GraphMoeLatent<'a>>,
    },
}

/// Outcome of one whole-token graph attempt. A failed attempt after sealed
/// O(1) state was admitted must not fall through to the stale CPU state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TokenGraphOutcome {
    /// No command was committed; the caller may use its ordinary path.
    Declined,
    /// The graph completed and its hidden/logits output is valid.
    Completed,
    /// Sealed O(1) state was admitted and a later graph operation failed.
    Failed,
}

/// Whole-token decode graph on wgpu: the entire layer stack in ONE submit,
/// hidden resident, one readback. Updates `h` in place.
/// `loop_norm_at`: virtual layer indices after which `final_norm` is applied
/// (Looped Transformer mid-stack norm). Empty for standard models.
#[allow(clippy::too_many_arguments)]
pub fn forward_token_graph(
    model: &Arc<CmfModel>,
    kv_id: u64,
    layers: &[GraphLayer],
    // Per-layer sealed o1 (Nystrom) state; Some = replace this layer's
    // exact attention with the O(1) kernels. wgpu only.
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
    inter: usize,
    position: usize,
    cap: usize,
    gemma: bool,
    eps: f32,
    lm_head: Option<(&GraphW, usize)>,
    final_norm: &[f32],
    logits: &mut Vec<f32>,
    loop_norm_at: &[usize],
    steps: usize,
    embed: Option<(&GraphW, usize, f32)>,
    ids_out: Option<&mut Vec<u32>>,
    // How many leading layers the graph ran (see the wgpu twin) — smaller
    // than layers.len() when the expert budget ended the device prefix.
    layers_run: Option<&mut usize>,
    // Absolute index of layers[0] in the model — the KV/state mirrors key
    // on it, so a layer SPAN (network split segment) shares mirrors with
    // a full-stack run instead of colliding at slot 0.
    layer_base: usize,
    // Read the final hidden back alongside the fused head's logits.
    hidden_too: bool,
) -> TokenGraphOutcome {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => {
            // A stack cut over several cards: one submit runs on one card, so a span that crosses a boundary
            // is not this graph's (the pipeline asks a card's own span at a time); a span inside one card
            // runs there whichever card the thread was on.
            let spans = card_spans(kv_id, layer_base, layers.len()).unwrap_or_default();
            if spans.len() > 1 {
                return TokenGraphOutcome::Declined;
            }
            let run = || {
                crate::gpu_wgpu::forward_token_graph(
                    model,
                    kv_id,
                    layers,
                    o1,
                    o1_epoch,
                    invf,
                    h,
                    nh,
                    nkv,
                    hd,
                    attn_scale,
                    rd,
                    hidden,
                    inter,
                    position,
                    cap,
                    gemma,
                    eps,
                    lm_head,
                    final_norm,
                    logits,
                    loop_norm_at,
                    steps,
                    embed,
                    ids_out,
                    layers_run,
                    layer_base,
                    hidden_too,
                )
            };
            match spans.first() {
                Some(&(dev, _, _)) => with_device(dev, run),
                None => run(),
            }
        }
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::forward_token_graph(
            model,
            kv_id,
            layers,
            o1,
            o1_epoch,
            invf,
            h,
            nh,
            nkv,
            hd,
            attn_scale,
            rd,
            hidden,
            position,
            cap,
            gemma,
            eps,
            lm_head,
            final_norm,
            logits,
            loop_norm_at,
            steps,
            layers_run,
            layer_base,
            hidden_too,
        ),
        #[allow(unused_variables)]
        _ => {
            let _ = (
                attn_scale,
                lm_head,
                final_norm,
                logits,
                loop_norm_at,
                layers_run,
                layer_base,
                hidden_too,
            );
            TokenGraphOutcome::Declined
        }
    }
}

/// Dory's forward on the selected device. `false` leaves the host to run it.
#[allow(clippy::too_many_arguments)]
pub fn dory_forward(
    id: u64,
    model: Option<&std::sync::Arc<cortiq_core::CmfModel>>,
    m: &crate::dory::Dory,
    ids: &[u32],
    pos: usize,
    loops: usize,
    want: crate::dory::Want,
    logits: &mut Vec<f32>,
) -> bool {
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return model.is_some_and(|md| crate::gpu_metal::dory::forward(id, md, m, ids, pos, loops, want, logits));
    }
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::dory_forward(id, m, ids, pos, loops, want, logits);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::dory::forward(id, m, ids, pos, loops, want, logits);
    }
    let _ = (id, model, m, ids, pos, loops, want, logits);
    false
}

/// Dory 2.0's forward on the selected device. `false` leaves the host to run it.
/// `mark`: a position in it to keep the recurrent states of. `drafts`: the rows after the first are guesses; every
/// row's logits are wanted, and the next call's position says how many held.
#[allow(clippy::too_many_arguments)]
pub fn dory2_forward(id: u64, m: &crate::dory2::Dory2, ids: &[u32], pos: usize, loops: usize, want: crate::dory::Want, mark: Option<usize>, drafts: bool, logits: &mut Vec<f32>) -> bool {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::dory2_forward(id, m, ids, pos, loops, want, mark, drafts, logits);
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::dory2::board().is_some_and(|b| crate::dory2_dev::forward(b, id, m, ids, pos, loops, want, mark, drafts, logits));
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::dory2::board().is_some_and(|b| crate::dory2_dev::forward(b, id, m, ids, pos, loops, want, mark, drafts, logits));
    }
    let _ = (id, m, ids, pos, loops, want, mark, drafts, logits);
    false
}

/// A new Dory 2.0 sequence on the device.
pub fn dory2_reset(id: u64) {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        crate::gpu_cuda::dory2_reset(id);
        return;
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        crate::dory2_dev::reset::<crate::gpu_metal::dory2::Metal>(id);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        crate::dory2_dev::reset::<crate::gpu_wgpu::dory2::Wgpu>(id);
    }
    let _ = id;
}

/// The position a Dory 2.0 sequence on the device can go back to.
pub fn dory2_mark(id: u64) -> Option<usize> {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::dory2_mark(id);
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::dory2_dev::mark::<crate::gpu_metal::dory2::Metal>(id);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::dory2_dev::mark::<crate::gpu_wgpu::dory2::Wgpu>(id);
    }
    let _ = id;
    None
}

/// Take a Dory 2.0 sequence on the device back to its mark at `n`.
pub fn dory2_rewind(id: u64, m: &crate::dory2::Dory2, n: usize) -> bool {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::dory2_rewind(id, m, n);
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::dory2::board().is_some_and(|b| crate::dory2_dev::rewind(b, id, m, n));
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::dory2::board().is_some_and(|b| crate::dory2_dev::rewind(b, id, m, n));
    }
    let _ = (id, m, n);
    false
}

/// A Dory 2.0 sequence is over: its rows and states leave the device.
pub fn dory2_drop(id: u64) {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        crate::gpu_cuda::dory2_drop(id);
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        crate::dory2_dev::drop_talk::<crate::gpu_metal::dory2::Metal>(id);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        crate::dory2_dev::drop_talk::<crate::gpu_wgpu::dory2::Wgpu>(id);
    }
    let _ = id;
}

/// How many other Dory 2.0 conversations are being answered on the device now.
pub fn dory2_others(id: u64) -> usize {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::dory2_others(id);
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::dory2_dev::others::<crate::gpu_metal::dory2::Metal>(id);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::dory2_dev::others::<crate::gpu_wgpu::dory2::Wgpu>(id);
    }
    let _ = id;
    0
}

/// The device reads guessed rows of this sequence along with a step.
pub fn dory2_drafts(id: u64) -> bool {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::dory2_drafts(id);
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::dory2::board().is_some_and(|b| crate::dory2_dev::drafts(b, id));
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::dory2::board().is_some_and(|b| crate::dory2_dev::drafts(b, id));
    }
    let _ = id;
    false
}

/// The bytes a Dory 2.0 sequence holds on the device: recurrent states, K and V.
pub fn dory2_kv_bytes(id: u64) -> Option<(u64, u64)> {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::dory2_kv_bytes(id);
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::dory2_dev::kv_bytes::<crate::gpu_metal::dory2::Metal>(id);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::dory2_dev::kv_bytes::<crate::gpu_wgpu::dory2::Wgpu>(id);
    }
    let _ = id;
    None
}

/// Inkling-2-Mini's call on the selected device (`ids` from `pos`; the last
/// row's logits when `want`, every row's when `all`). `false` leaves the host
/// to run it.
#[allow(clippy::too_many_arguments)]
pub fn inkling_forward(
    id: u64,
    g: &crate::inkling::Globals,
    layers: &[crate::inkling::Layer],
    cfg: &crate::inkling::Cfg,
    ids: &[u32],
    pos: usize,
    want: bool,
    all: bool,
    logits: &mut Vec<f32>,
) -> bool {
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::inkling::forward(id, g, layers, cfg, ids, pos, want, all, logits);
    }
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::inkling_forward(id, g, layers, cfg, ids, pos, want, all, logits);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::inkling::forward(id, g, layers, cfg, ids, pos, want, all, logits);
    }
    let _ = (id, g, layers, cfg, ids, pos, want, all, logits);
    false
}

/// The most rows whose logits one call gives (a token and its drafts).
pub const GLM_LOOP_STEP: usize = 8;

/// GLM-5.4 (`glm_loop`): `ids` at `pos` on the card, the logits of the last `want` rows; `false` leaves the host to run it.
#[allow(clippy::too_many_arguments)]
pub fn glm_loop_forward(g: &crate::glm_loop::Globals, layers: &[crate::glm_loop::Layer], cfg: &crate::glm_loop::Cfg, id: u64, ids: &[u32], pos: usize, want: usize, logits: &mut Vec<f32>, pics: Option<&crate::glm_loop::Media>) -> Result<(), crate::glm_loop::No> {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::glm_loop_forward(g, layers, cfg, id, ids, pos, want, logits, pics);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::nemochonk::glm_loop::forward(g, layers, cfg, id, ids, pos, want, logits, pics);
    }
    let _ = (g, layers, cfg, id, ids, pos, want, logits, pics);
    Err(crate::glm_loop::No::Card)
}

/// Up to `k` tokens the draft layer expects after `token`, which stands at `pos` and is not read yet, with their chances.
#[allow(clippy::too_many_arguments)]
pub fn glm_loop_draft(g: &crate::glm_loop::Globals, layers: &[crate::glm_loop::Layer], cfg: &crate::glm_loop::Cfg, id: u64, token: u32, pos: usize, k: usize, pics: Option<&crate::glm_loop::Media>, go_on: impl FnMut(&[(u32, f32)]) -> bool) -> Vec<(u32, f32)> {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::glm_loop_draft(g, layers, cfg, id, token, pos, k, pics, go_on);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::nemochonk::glm_loop::draft(g, layers, cfg, id, token, pos, k, pics, go_on);
    }
    let _ = (g, layers, cfg, id, token, pos, k, pics, go_on);
    Vec::new()
}

/// The positions a GLM-5.4 conversation may take on this card.
pub fn glm_loop_window(g: &crate::glm_loop::Globals, layers: &[crate::glm_loop::Layer], cfg: &crate::glm_loop::Cfg) -> usize {
    #[cfg(feature = "gpu")]
    if enabled() && backend() == Backend::Wgpu {
        return crate::gpu_wgpu::nemochonk::glm_loop::window(g, layers, cfg);
    }
    let _ = (g, layers, cfg);
    crate::glm_loop::context()
}

/// Uses of experts, those the host computed, experts brought since the start; places on the card and experts of the file.
pub fn glm_loop_stats() -> Option<([u64; 3], usize, usize)> {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::glm_loop_stats();
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::nemochonk::glm_loop::stats();
    }
    None
}

/// Does the card still hold this GLM-5.4 conversation's caches?
pub fn glm_loop_holds(id: u64) -> bool {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::glm_loop_holds(id);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::nemochonk::glm_loop::holds(id);
    }
    let _ = id;
    false
}

/// Mistral 5 / NemoChonk (`mistral_large5`) call on CUDA or wgpu/Vulkan: `ids` at `pos` of conversation `id`, and the logits
/// after the last one when `want`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn nemochonk_run(
    g: &crate::nemochonk::Globals,
    layers: &[crate::nemochonk::Layer],
    cfg: &crate::nemochonk::Cfg,
    id: u64,
    ids: &[u32],
    pos: usize,
    want: bool,
    logits: &mut Vec<f32>,
    media: Option<&crate::nemochonk_vision::Media>,
) -> Result<(), crate::glm_loop::No> {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::nemochonk_forward(g, layers, cfg, id, ids, pos, want, logits, media);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::nemochonk::forward(g, layers, cfg, id, ids, pos, want, logits, media);
    }
    let _ = (g, layers, cfg, id, ids, pos, want, logits, media);
    Err(crate::glm_loop::No::Card)
}

/// [`nemochonk_run`] for the tests: whether the card has run it.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_forward(
    g: &crate::nemochonk::Globals,
    layers: &[crate::nemochonk::Layer],
    cfg: &crate::nemochonk::Cfg,
    id: u64,
    ids: &[u32],
    pos: usize,
    want: bool,
    logits: &mut Vec<f32>,
    media: Option<&crate::nemochonk_vision::Media>,
) -> bool {
    nemochonk_run(g, layers, cfg, id, ids, pos, want, logits, media).is_ok()
}

/// Does the card still hold this NemoChonk conversation's caches?
pub fn nemochonk_holds(id: u64) -> bool {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::nemochonk_holds(id);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::nemochonk::holds(id);
    }
    let _ = id;
    false
}

/// The token at hand and its drafts in one pass, with the rounds of other conversations. [`nemochonk_drew`] has to follow.
#[doc(hidden)]
pub fn nemochonk_round(
    g: &crate::nemochonk::Globals,
    layers: &[crate::nemochonk::Layer],
    cfg: &crate::nemochonk::Cfg,
    round: crate::nemochonk::Round,
) -> Result<crate::nemochonk::Check, crate::glm_loop::No> {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::nemochonk_round(g, layers, cfg, round);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::nemochonk::round(g, layers, cfg, round);
    }
    let _ = (g, layers, cfg, round);
    Err(crate::glm_loop::No::Card)
}

/// The first `keep` rows of the last round of conversation `id` hold, the others never were.
#[doc(hidden)]
pub fn nemochonk_drew(g: &crate::nemochonk::Globals, layers: &[crate::nemochonk::Layer], cfg: &crate::nemochonk::Cfg, id: u64, keep: usize) {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::nemochonk_drew(g, layers, cfg, id, keep);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::nemochonk::drew(g, layers, cfg, id, keep);
    }
    let _ = (g, layers, cfg, id, keep);
}

#[doc(hidden)]
pub fn nemochonk_cache_stats() -> (u64, u64, u64, u64) {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::nemochonk_cache_stats();
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        let (hits, host, loads) = crate::gpu_wgpu::nemochonk::cache_stats();
        return (hits, host, loads, crate::nemochonk_host::held_tensors());
    }
    (0, 0, 0, 0)
}

/// Whether the model's own draft layer (`.mtp.cmf`) is on the card.
pub fn nemochonk_has_mtp(g: &crate::nemochonk::Globals) -> bool {
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::nemochonk::has_mtp();
    }
    g.mtp.is_some() && cuda_active()
}

/// A new Inkling sequence on the device.
pub fn inkling_reset(id: u64) {
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        crate::gpu_metal::inkling::reset(id);
        return;
    }
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        crate::gpu_cuda::inkling_reset(id);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        crate::gpu_wgpu::inkling::reset(id);
    }
    let _ = id;
}

/// Does the device still hold this Inkling sequence?
pub fn inkling_holds(id: u64) -> bool {
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::inkling::holds(id);
    }
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::inkling_holds(id);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::inkling::holds(id);
    }
    let _ = id;
    false
}

/// What an Inkling sequence at `pos` needs besides the rows its full slots keep
/// by position, as bytes: the local slots' windows, the convolution rings (the
/// drafter's own windows with them); `full`: those rows, `from..pos`, instead.
pub fn inkling_save(id: u64, cfg: &crate::inkling::Cfg, from: usize, pos: usize, full: bool) -> Option<Vec<u8>> {
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::inkling::save(id, cfg, from, pos, full);
    }
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::inkling_save(id, cfg, from, pos, full);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::inkling::save(id, cfg, from, pos, full);
    }
    let _ = (id, cfg, from, pos, full);
    None
}

/// [`inkling_save`]'s bytes put back.
pub fn inkling_load(id: u64, cfg: &crate::inkling::Cfg, from: usize, pos: usize, full: bool, bytes: &[u8]) -> bool {
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::inkling::load(id, cfg, from, pos, full, bytes);
    }
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::inkling_load(id, cfg, from, pos, full, bytes);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::inkling::load(id, cfg, from, pos, full, bytes);
    }
    let _ = (id, cfg, from, pos, full, bytes);
    false
}

/// Inkling's DSpark drafter on the card: up to `k` drafts from `anchor`, the
/// token sampled for `pos`, and (Metal) each draft's probability under the
/// drafter (CUDA: none) — `None` elsewhere: plain decoding.
pub fn inkling_draft(id: u64, g: &crate::inkling::Globals, cfg: &crate::inkling::Cfg, anchor: u32, pos: usize, k: usize) -> Option<(Vec<u32>, Vec<f32>)> {
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::inkling::draft(id, g, cfg, anchor, pos, k);
    }
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::inkling_draft(id, g, cfg, anchor, pos, k).map(|v| (v, Vec::new()));
    }
    let _ = (id, g, cfg, anchor, pos, k);
    None
}

/// The sequence's convolution rings saved before a draft verify.
pub fn inkling_ring_snap(id: u64) -> bool {
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::inkling::ring_snap(id);
    }
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::inkling_ring_snap(id);
    }
    let _ = id;
    false
}

/// The rings put back as they stand after the verify's first `r` rows.
pub fn inkling_ring_back(id: u64, r: usize) -> bool {
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::inkling::ring_back(id, r);
    }
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::inkling_ring_back(id, r);
    }
    let _ = (id, r);
    false
}

/// A draft verify on the card: each row's greedy pick (the logits stay there
/// for `inkling_row_logits`).
#[allow(clippy::too_many_arguments)]
pub fn inkling_verify(id: u64, g: &crate::inkling::Globals, layers: &[crate::inkling::Layer], cfg: &crate::inkling::Cfg, ids: &[u32], pos: usize, picks: &mut Vec<u32>) -> bool {
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::inkling::verify(id, g, layers, cfg, ids, pos, picks);
    }
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::inkling_verify(id, g, layers, cfg, ids, pos, picks);
    }
    let _ = (id, g, layers, cfg, ids, pos, picks);
    false
}

/// Row `r`'s logits of the last `inkling_verify`.
pub fn inkling_row_logits(id: u64, r: usize, vocab: usize, out: &mut Vec<f32>) -> bool {
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::inkling::row_logits(id, r, vocab, out);
    }
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::inkling_row_logits(id, r, vocab, out);
    }
    let _ = (id, r, vocab, out);
    false
}

/// A new Dory sequence on the device.
pub fn dory_reset(id: u64) {
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        crate::gpu_metal::dory::reset(id);
        return;
    }
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        crate::gpu_cuda::dory_reset(id);
        return;
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        crate::gpu_wgpu::dory::reset(id);
    }
    let _ = id;
}

/// Has this Dory sequence gone over to the far field on the device?
pub fn dory_sealed(id: u64) -> bool {
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::dory::sealed(id);
    }
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::dory_sealed(id);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::dory::sealed(id);
    }
    let _ = id;
    false
}

/// The KV bytes a Dory sequence holds on the device.
pub fn dory_kv_bytes(id: u64) -> Option<u64> {
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::dory::kv_bytes(id);
    }
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::dory_kv_bytes(id);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::dory::kv_bytes(id);
    }
    let _ = id;
    None
}

/// The widest FFN intermediate the resident Embryo graph of this backend holds:
/// 2048 on CUDA (its FFN planes lie past the wgpu image), 1024 on wgpu.
pub fn embryo_inter_max() -> usize {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::EMBRYO_INTER_MAX;
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::embryo::INTER_MAX;
    }
    2048
}

/// Are both phases required by the resident Embryo graph active on the
/// selected GPU backend? (`CMF_GPU_WGPU_GRAPH=0` still disables it.)
pub fn embryo_graph_phases_on() -> bool {
    if wgpu_graph_on(GraphPhase::Decode) && wgpu_graph_on(GraphPhase::Prefill) {
        return true;
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return std::env::var("CMF_GPU_WGPU_GRAPH").ok().as_deref() != Some("0");
    }
    false
}

/// Is the f16 token path of the resident graph there on this device?
pub fn embryo_wide_ready(q8: bool) -> bool {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::embryo_wide_ready(q8);
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::embryo::embryo_wide_ready(q8);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::embryo_wide_ready(q8);
    }
    let _ = q8;
    false
}

/// Whole-token resident graph for the Embryo working model.  Unlike the
/// generic graph this path accepts a packed f32 model and keeps both phase
/// recurrent state and the anchor KV cache on the device.  `false` is an
/// honest capability refusal; callers must retain the CPU executor.
pub fn forward_embryo_graph(
    model: &Arc<EmbryoGraphModel>,
    kv_id: u64,
    hidden: &[f32],
    position: usize,
    logits: &mut Vec<f32>,
) -> bool {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::forward_embryo_graph(model, kv_id, hidden, position, logits);
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::embryo::forward_embryo_graph(model, kv_id, hidden, position, logits);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::forward_embryo_graph(model, kv_id, hidden, position, logits);
    }
    let _ = (model, kv_id, hidden, position, logits);
    false
}

/// Speculative-verify tail for the batched graph: fold final-norm + lm_head
/// over every batch position and read all k logit rows back; the batch also
/// snapshots the GDN state per position for `gdn_spec_restore`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BatchGraphOutcome {
    /// The graph declined before mutating persistent device state. Callers may
    /// safely use the existing per-position path.
    Declined,
    /// The complete batch committed and its readback succeeded.
    Completed,
    /// A batch that had admitted sealed O(1) state failed after admission.
    /// Falling back to CPU would mix two state machines, so the caller must
    /// abort and clear the sequence instead.
    Failed,
}

pub struct SpecTail<'a> {
    pub lm: GraphW<'a>,
    pub lm_rows: usize,
    pub final_norm: &'a [f32],
    pub logits_out: &'a mut Vec<f32>,
    /// Block preview, greedy: penalize and pick on the device — each row's
    /// argmax and its softmax probability land in the Vec (row order), and
    /// `logits_out` stays empty.
    pub pick: Option<(PreviewPick<'a>, &'a mut Vec<(u32, f32)>)>,
}

/// The response penalties of a block-diffusion pass, as the host applies
/// them (`pipeline::clover::Penalties::apply`): per committed-token counts
/// the frequency, presence and repetition terms, the stop-id and
/// `</think>` ramps at row position `len0 + r + 1`, and `forbid` (mask,
/// suppressed ids) at −∞.
pub struct PreviewPick<'a> {
    pub vocab: usize,
    pub counts: &'a [u32],
    pub stop: &'a [u32],
    pub forbid: &'a [u32],
    pub think_end: Option<u32>,
    pub close_open: bool,
    pub len0: usize,
    pub frequency: f32,
    pub presence: f32,
    pub repetition: f32,
    /// (strength, start, window) of the stop-id and `</think>` ramps.
    pub length_ramp: (f32, f32, f32),
    pub think_ramp: (f32, f32, f32),
}

/// Batched prefill: k contiguous positions through the whole graph in one submit
/// (projections/FFN as GEMMs, attention/GDN looped over scratch). `h` is
/// [k·hidden] in/out; `positions` len k. wgpu only.
#[allow(clippy::too_many_arguments)]
pub fn forward_batch_graph(
    model: &Arc<CmfModel>,
    kv_id: u64,
    layers: &[GraphLayer],
    invf: &[f32],
    h: &mut [f32],
    nh: usize,
    nkv: usize,
    hd: usize,
    rd: usize,
    hidden: usize,
    inter: usize,
    positions: &[usize],
    cap: usize,
    gemma: bool,
    eps: f32,
    attn_scale: f32,
    k: usize,
    // Per-layer sealed O(1) device views. An empty slice means the ordinary
    // exact-KV path; otherwise it must have one entry per graph layer.
    o1: &[Option<Vec<crate::nystrom::O1DeviceView<'_>>>],
    o1_epoch: u64,
    spec: Option<SpecTail<'_>>,
    // Device-prefix mode (plain prefill only): Some = when the whole stack
    // does not fit the weight budget, run the leading layers that do — the
    // same prefix rule as the token graph — leave the boundary hidden in
    // `h` and report the count here; the caller runs the rest on the host.
    // None = all layers or a decline, as before.
    layers_run: Option<&mut usize>,
) -> BatchGraphOutcome {
    forward_batch_graph_at(model, kv_id, 0, layers, invf, h, nh, nkv, hd, rd, hidden, inter, positions, cap, gemma, eps, attn_scale, k, o1, o1_epoch, spec, layers_run)
}

thread_local! {
    static MIMO_ATTN_SCRATCH: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

pub(crate) fn mimo_attention_scratch_enabled() -> bool {
    MIMO_ATTN_SCRATCH.with(std::cell::Cell::get)
}

/// Scoped diagnostic A/B switch; unlike process environment mutations it
/// cannot race a model's background workers. Restores on panic as well.
#[doc(hidden)]
pub fn mimo_attention_scratch_scope<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            MIMO_ATTN_SCRATCH.with(|v| v.set(self.0));
        }
    }
    let _restore = Restore(MIMO_ATTN_SCRATCH.with(|v| v.replace(enabled)));
    f()
}

/// Gemma-4's prompt on the batched wgpu graph (`CMF_G4_BATCH=0` keeps the
/// chunked host prefill it used before).
pub fn g4_batch_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_G4_BATCH").as_deref() != Ok("0"))
}

/// q8_2f MoE experts on the wgpu token and batch graphs (`CMF_MOE_Q82=0`
/// keeps them off the graphs: every op on its own, the 0.8.15 route).
pub(crate) fn moe_q82_graph_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CMF_MOE_Q82").as_deref() != Ok("0"))
}

thread_local! {
    static MIMO_Q8_SHORT: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

pub(crate) fn mimo_q8_short_enabled() -> bool {
    MIMO_Q8_SHORT.with(std::cell::Cell::get)
}

/// Diagnostic A/B switch for row-exact short q8 graph kernels.
#[doc(hidden)]
pub fn mimo_q8_short_scope<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            MIMO_Q8_SHORT.with(|v| v.set(self.0));
        }
    }
    let _restore = Restore(MIMO_Q8_SHORT.with(|v| v.replace(enabled)));
    f()
}

/// Batched graph over a span whose first absolute layer is `layer_base`.
#[allow(clippy::too_many_arguments)]
pub fn forward_batch_graph_at(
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
    inter: usize,
    positions: &[usize],
    cap: usize,
    gemma: bool,
    eps: f32,
    attn_scale: f32,
    k: usize,
    // Per-layer sealed O(1) device views. An empty slice means the ordinary
    // exact-KV path; otherwise it must have one entry per graph layer.
    o1: &[Option<Vec<crate::nystrom::O1DeviceView<'_>>>],
    o1_epoch: u64,
    spec: Option<SpecTail<'_>>,
    // Device-prefix mode (plain prefill only): Some = when the whole stack
    // does not fit the weight budget, run the leading layers that do — the
    // same prefix rule as the token graph — leave the boundary hidden in
    // `h` and report the count here; the caller runs the rest on the host.
    // None = all layers or a decline, as before.
    layers_run: Option<&mut usize>,
) -> BatchGraphOutcome {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => {
            let spans = card_spans(kv_id, layer_base, layers.len()).unwrap_or_default();
            if spans.len() <= 1 {
                let run = || {
                    crate::gpu_wgpu::forward_batch_graph_at(
                        model, kv_id, layer_base, layers, invf, h, nh, nkv, hd, rd, hidden, inter, positions,
                        cap, gemma, eps, attn_scale, k, o1, o1_epoch, spec, layers_run,
                    )
                };
                return match spans.first() {
                    Some(&(dev, _, _)) => with_device(dev, run),
                    None => run(),
                };
            }
            // A stack cut over several cards: each card runs its layers over the same rows, the boundary rows
            // come back to the host between them (one read a card a chunk), the head's tail rides the last.
            // What one call's arms cannot follow across cards declines: kept layer outputs, a looped stack's
            // inner norms, sealed O(1) layers. A device prefix (`layers_run`) may end on any card: the caller
            // runs the layers after it on the host, as on one card.
            if batch_loop_norm().is_some() || crate::gpu_wgpu::layer_taps_armed() || o1.iter().any(Option::is_some) {
                return BatchGraphOutcome::Declined;
            }
            let _hold = crate::gpu_wgpu::batch_defer_hold();
            let prefix = layers_run.is_some() && spec.is_none();
            let mut spec = spec;
            let last = spans.len() - 1;
            let mut done = layers.len();
            for (i, &(dev, lo, hi)) in spans.iter().enumerate() {
                let part = &layers[lo - layer_base..hi - layer_base];
                let tail = if i == last { spec.take() } else { None };
                let mut ran = part.len();
                let out = with_device(dev, || {
                    crate::gpu_wgpu::forward_batch_graph_at(
                        model, kv_id, lo, part, invf, h, nh, nkv, hd, rd, hidden, inter, positions, cap,
                        gemma, eps, attn_scale, k, &[], o1_epoch, tail, prefix.then_some(&mut ran),
                    )
                });
                match out {
                    BatchGraphOutcome::Completed => {}
                    // nothing was written yet: the caller's own path reads the chunk
                    BatchGraphOutcome::Declined if i == 0 => return BatchGraphOutcome::Declined,
                    // the cards before this one already hold the chunk's rows; with a prefix asked for, the
                    // caller's host path takes the layers from here, otherwise the sequence starts over
                    BatchGraphOutcome::Declined if prefix => {
                        done = lo - layer_base;
                        break;
                    }
                    _ => return BatchGraphOutcome::Failed,
                }
                if ran < part.len() {
                    done = lo - layer_base + ran;
                    break;
                }
            }
            if let Some(n) = layers_run {
                *n = done;
            }
            BatchGraphOutcome::Completed
        }
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::forward_batch_graph_at(
            model, kv_id, layer_base, layers, invf, h, nh, nkv, hd, rd, hidden, positions, cap,
            gemma, eps, attn_scale, k, o1, o1_epoch, spec, layers_run,
        ),
        #[allow(unreachable_patterns)]
        _ => {
            let _ = (o1, o1_epoch, spec, layers_run);
            BatchGraphOutcome::Declined
        }
    }
}

/// y [n][rows] = W x [n][cols] for a graph weight on the selected device;
/// false leaves the caller to run it (CUDA's hybrid arm only).
pub fn rows_matvec(
    model: &Arc<CmfModel>,
    gw: &GraphW,
    rows: usize,
    cols: usize,
    x: &[f32],
    n: usize,
    y: &mut [f32],
) -> bool {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::rows_matvec(model, gw, rows, cols, x, n, y);
    }
    let _ = (model, gw, rows, cols, x, n, y);
    false
}

/// After a partial speculative acceptance: restore every GDN layer's device
/// state to the snapshot after batch position `slot`. `base_pos` is the
/// absolute position of the first verify row and `expected_layers` makes the
/// restore all-or-nothing across the model's recurrent layers. wgpu only.
pub fn gdn_spec_restore(kv_id: u64, slot: usize, base_pos: usize, expected_layers: usize) -> bool {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::gdn_spec_restore(kv_id, slot, base_pos, expected_layers);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::gdn_spec_restore(kv_id, slot, base_pos, expected_layers);
    }
    #[allow(unreachable_code)]
    {
        let _ = (kv_id, slot, base_pos, expected_layers);
        false
    }
}

/// CUDA hybrid arm: copy every GDN state of the sequence, all at prompt
/// position `pos`, to a snapshot on the card (a chat's next turn goes back
/// there). False on any other backend or when a layer is elsewhere.
pub fn gdn_snapshot(kv_id: u64, pos: usize) -> bool {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::gdn_snapshot(kv_id, pos);
    }
    let _ = (kv_id, pos);
    false
}

/// CUDA hybrid arm: every GDN state of the sequence back to its snapshot at
/// `pos`, all or nothing. False leaves the states untouched.
pub fn gdn_snapshot_restore(kv_id: u64, pos: usize) -> bool {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::gdn_snapshot_restore(kv_id, pos);
    }
    let _ = (kv_id, pos);
    false
}

/// Re-point one exact-attention device mirror after a speculative round has
/// discarded unaccepted rows. The rows beyond `stored` remain allocated and
/// are overwritten by the next append; only the logical cursor moves. This
/// is the wgpu twin of Metal's existing mirror cursor helper and keeps the
/// MTP graph's speculative/device cache coherent with its real anchor.
pub fn graph_kv_set_stored(kv_id: u64, layer: usize, stored: usize) -> bool {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::kv_set_stored(kv_id, layer, stored);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return on_layer_card(kv_id, layer, || crate::gpu_wgpu::kv_mirror_set_stored(kv_id, layer, stored));
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        crate::gpu_metal::kv_mirror_set_stored(kv_id, layer, stored);
        return true;
    }
    false
}

/// CUDA: the most rows, `n` at most, the mirrors that own a sequence's rows can go back to (`gpu_cuda::kv_rewindable`).
/// 0 on any other backend.
pub fn graph_kv_rewindable(kv_id: u64, layers: usize, n: usize) -> usize {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::kv_rewindable(kv_id, layers, n);
    }
    let _ = (kv_id, layers, n);
    0
}

/// They go back (`gpu_cuda::kv_rewind`).
pub fn graph_kv_rewind(kv_id: u64, layers: usize, n: usize) -> bool {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::kv_rewind(kv_id, layers, n);
    }
    let _ = (kv_id, layers, n);
    false
}

/// `graph_kv_rewindable` where the `far` layers are sealed (`gpu_cuda::far_rewindable`).
pub fn graph_far_rewindable(kv_id: u64, layers: usize, far: &[usize], n: usize) -> usize {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::far_rewindable(kv_id, layers, far, n);
    }
    let _ = (kv_id, layers, far, n);
    0
}

/// They go back (`gpu_cuda::far_rewind`).
pub fn graph_far_rewind(kv_id: u64, layers: usize, far: &[usize], n: usize) -> bool {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::far_rewind(kv_id, layers, far, n);
    }
    let _ = (kv_id, layers, far, n);
    false
}

/// Where the sequence's prompt ended, for the turn after it (`gpu_cuda::kv_mark`; 0: a prompt is about to be read).
pub fn graph_kv_mark(kv_id: u64, layers: usize, pos: usize) {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        crate::gpu_cuda::kv_mark(kv_id, layers, pos);
    }
    let _ = (kv_id, layers, pos);
}

/// Rows the wgpu token graph's exact-attention mirror holds for one layer
/// (None: no wgpu mirror). Metal keeps its owner cache current per token
/// and reports None here.
pub fn graph_kv_stored(_kv_id: u64, _layer: usize) -> Option<usize> {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::kv_stored(_kv_id, _layer);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return on_layer_card(_kv_id, _layer, || crate::gpu_wgpu::kv_mirror_stored(_kv_id, _layer));
    }
    None
}

/// Does the wgpu token graph hold a device-resident recurrent state for
/// this layer (one the host `linear_state` has not seen)?
pub fn graph_state_resident(_kv_id: u64, _layer: usize) -> bool {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::state_resident(_kv_id, _layer);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return on_layer_card(_kv_id, _layer, || crate::gpu_wgpu::graph_state_resident(_kv_id, _layer));
    }
    false
}

/// Capture the rotated queries of `layers` in this thread's batch-graph
/// calls (the O(1) seal's trace for a prefix run on the device). False when
/// there is no wgpu batch graph to capture from.
pub fn o1_qcap_begin(_layers: &[usize]) -> bool {
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        crate::gpu_wgpu::o1_qcap_begin(_layers);
        return true;
    }
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::o1_qcap_begin(_layers);
    }
    false
}

/// The last wgpu batch graph call on this thread was refused for the weight budget,
/// with no device prefix to fall back on: a verify can never run on this card.
pub fn batch_graph_over_budget() -> bool {
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::batch_over_budget();
    }
    false
}

/// The two-stream mHC streams a wgpu device prefix left on the card for its first `rows`
/// rows (`[rows][2][d]`), for a host tail that continues inside the range. None elsewhere.
pub fn mhc_streams_read(_d: usize, _rows: usize) -> Option<Vec<f32>> {
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::mhc_streams_read(_d, _rows);
    }
    None
}

/// Ask the armed capture for one row in `stride` by position, the rows a
/// seal's trace keeps. True: the drains hand back those rows alone; false:
/// every row, as before.
pub fn o1_qcap_stride(_stride: usize) -> bool {
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::o1_qcap_stride(_stride);
    }
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::o1_qcap_stride(_stride);
    }
    false
}

/// What the capture holds so far, off the card; it stays armed.
pub fn o1_qcap_drain() -> Option<Vec<(usize, Vec<f32>)>> {
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::o1_qcap_drain();
    }
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::o1_qcap_drain();
    }
    None
}

/// The accepted rows of a verify: the sealed layers' state moves over them.
pub fn o1_spec_commit(_kv_id: u64, _pos0: usize, _rows: usize) -> bool {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::o1_spec_commit(_kv_id, _pos0, _rows);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::o1_spec_commit(_kv_id, _pos0, _rows);
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return crate::gpu_metal::o1c::spec_commit(_kv_id, _rows);
    }
    false
}

/// A seal's far sums go to the card (`o1_far_sums`): CUDA, unless
/// `CMF_O1_FAR_GPU=0`.
/// A finished command leaves here when the process holds both an NVIDIA
/// Vulkan device and a CUDA context (GPTQ: the calibration forward on the
/// wgpu graph, the folds and sweeps on CUDA). The driver's own exit handlers
/// then free something twice: glibc aborted with "corrupted size vs.
/// prev_size in fastbins" after `quantize-gptq` had written its file, rc 134
/// for a run that had succeeded (the backtrace: `free` under
/// libnvidia-glcore, from libGLX_nvidia's teardown). Flushes the standard
/// streams and exits past the handlers; a process with one of the two, or
/// neither, returns and exits the usual way. `CMF_EXIT_HANDLERS=1` returns always.
pub fn exit_past_driver_teardown(code: i32) {
    #[cfg(all(feature = "cuda", unix))]
    {
        if std::env::var("CMF_EXIT_HANDLERS").as_deref() != Ok("1") && crate::gpu_cuda::ctx_built() && crate::gpu_wgpu::any_ctx_built() {
            use std::io::Write;
            let _ = std::io::stdout().flush();
            let _ = std::io::stderr().flush();
            // SAFETY: `_exit` ends the process at once; every file this
            // process wrote was closed (or synced) by the command itself.
            unsafe { libc::_exit(code) }
        }
    }
    let _ = code;
}

pub fn o1_far_sums_on() -> bool {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return std::env::var("CMF_O1_FAR_GPU").as_deref() != Ok("0") && crate::gpu_cuda::ctx_ready();
    }
    false
}

/// What a prompt's last rows look at (`gpu_cuda::o1_look_begin`; CUDA).
pub fn o1_look_begin(kv_id: u64, from: usize) {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        crate::gpu_cuda::o1_look_begin(kv_id, from);
    }
    let _ = (kv_id, from);
}

pub fn o1_look_take() -> Option<Vec<f32>> {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::o1_look_take();
    }
    None
}

/// A layer's prompt rows off the card (`o1_pull_end`): K and V a KV head `[row][hd]`, the kept queries `[row][head][hd]`.
#[derive(Default)]
pub struct PulledRows {
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub q: Vec<f32>,
}

/// The rows of `layers` leave the card while the prompt is still read (CUDA; see `gpu_cuda::o1_pull_begin`). False: not here.
pub fn o1_pull_begin(kv_id: u64, layers: &[usize], n: usize, nkv: usize, hd: usize, q_all: usize, held: &mut Vec<PulledRows>) -> bool {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::o1_pull_begin(kv_id, layers, n, nkv, hd, q_all, held);
    }
    let _ = (kv_id, layers, n, nkv, hd, q_all, held);
    false
}

/// Rows `[from, to)` may go.
pub fn o1_pull_push(from: usize, to: usize) -> bool {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::o1_pull_push(from, to);
    }
    let _ = (from, to);
    false
}

/// All of them, a layer each.
pub fn o1_pull_end() -> Option<Vec<PulledRows>> {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::o1_pull_end();
    }
    None
}

/// One sealed layer's far sums on the card: `nkv` groups of `hpk` heads, `m`
/// landmarks each (`qt` [head][m][hd]), over the far rows `idx` (in the
/// replay's order) of each group's keys and values (`ks[g]`, `vs[g]`
/// [row][hd]). Per head, the replay's largest logits then masses
/// (`[head][2m]`) and numerators (`[head][m][hd]`); None when the card does
/// not take it.
#[allow(clippy::too_many_arguments)]
pub fn o1_far_sums(nkv: usize, hpk: usize, hd: usize, m: usize, scale: f32, qt: &[f32], idx: &[u32], ks: &[&[f32]], vs: &[&[f32]], mir: Option<(u64, usize)>) -> Option<(Vec<f32>, Vec<f32>)> {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::o1_far_sums(nkv, hpk, hd, m, scale, qt, idx, ks, vs, mir);
    }
    let _ = (nkv, hpk, hd, m, scale, qt, idx, ks, vs, mir);
    None
}

/// Copy sealed prompt chunks' rows to host memory until `o1_acap_end`. A
/// backend may keep one query row in `stride` by position (CUDA, wgpu), the
/// rows the archive's trace keeps; the others hand back every row.
pub fn o1_acap_begin(_stride: usize) {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        crate::gpu_cuda::o1_acap_begin(_stride);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        crate::gpu_wgpu::o1_acap_begin(_stride);
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        crate::gpu_metal::o1c::acap_begin();
    }
}

pub fn o1_acap_end() {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        crate::gpu_cuda::o1_acap_end();
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        crate::gpu_wgpu::o1_acap_end();
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        crate::gpu_metal::o1c::cap_end();
    }
}

/// Entries the archive capture holds, not yet taken; 0 where a backend has no
/// such queue (`o1_acap_take_first`).
pub fn o1_acap_pending() -> usize {
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::o1_acap_pending();
    }
    0
}

/// The oldest `n` entries of the archive capture, a chunk's rows while the chunk
/// after it runs (wgpu); elsewhere every row, as `o1_acap_take`.
pub fn o1_acap_take_first(_n: usize) -> Option<Vec<(usize, Vec<f32>, Vec<f32>, Vec<f32>)>> {
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::o1_acap_take_first(_n);
    }
    o1_acap_take()
}

/// The rows captured since the last call: (layer, queries, keys, values).
pub fn o1_acap_take() -> Option<Vec<(usize, Vec<f32>, Vec<f32>, Vec<f32>)>> {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::o1_acap_take();
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::o1_acap_take();
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        return Some(crate::gpu_metal::o1c::cap_take());
    }
    None
}

/// End the capture and read what is left: per layer, rows of the calls since
/// `o1_qcap_begin`, position-major `[rows × nh × hd]`.
pub fn o1_qcap_take() -> Option<Vec<(usize, Vec<f32>)>> {
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::o1_qcap_take();
    }
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::o1_qcap_take();
    }
    None
}

/// One GDN layer's recurrent state as the wgpu graph holds it, in the host
/// `linear_state` layout ([conv ring | S]).
pub fn graph_gdn_state_read(_kv_id: u64, _layer: usize) -> Option<Vec<f32>> {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::gdn_state_read(_kv_id, _layer);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return on_layer_card(_kv_id, _layer, || crate::gpu_wgpu::graph_gdn_state_read(_kv_id, _layer));
    }
    None
}

/// Copy rows back from the wgpu token graph's K/V mirrors in one submit:
/// for each `(layer, from, to)` the K and V rows `[from..to)`, position-major
/// (`[(to − from) × nkv × hd]` each).
pub fn graph_kv_read_rows(
    _kv_id: u64,
    _reqs: &[(usize, usize, usize)],
    _nkv: usize,
    _hd: usize,
) -> Option<Vec<(Vec<f32>, Vec<f32>)>> {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::kv_read_rows(_kv_id, _reqs, _nkv, _hd);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        if card_plan_active(_kv_id) {
            // a cut stack: each layer's rows from its own card
            return _reqs
                .iter()
                .map(|r| {
                    on_layer_card(_kv_id, r.0, || crate::gpu_wgpu::kv_mirror_read_rows(_kv_id, std::slice::from_ref(r), _nkv, _hd))
                        .and_then(|mut v| v.pop())
                })
                .collect();
        }
        return crate::gpu_wgpu::kv_mirror_read_rows(_kv_id, _reqs, _nkv, _hd);
    }
    None
}

/// Rows `[from, to)` of one wgpu exact-attention mirror in the host
/// cache's layout (V zero-padded to `hd`), whatever the mirror's geometry
/// (narrow V, a sliding layer's ring). The third value is the first
/// position actually read: a ring returns zeros below it. None: no wgpu
/// mirror holding those rows at (nkv, hd).
pub fn graph_kv_pull_host(
    _kv_id: u64,
    _layer: usize,
    _from: usize,
    _to: usize,
    _nkv: usize,
    _hd: usize,
) -> Option<(Vec<f32>, Vec<f32>, usize)> {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        return crate::gpu_cuda::kv_pull_host(_kv_id, _layer, _from, _to, _nkv, _hd);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return on_layer_card(_kv_id, _layer, || crate::gpu_wgpu::kv_mirror_pull_host(_kv_id, _layer, _from, _to, _nkv, _hd));
    }
    None
}

/// The next batch graph call on this thread submits without reading its
/// rows back (`gpu_wgpu::set_batch_defer`): a prompt chunk nobody reads.
pub fn set_batch_defer(_on: bool) {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        crate::gpu_cuda::set_batch_defer(_on);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        crate::gpu_wgpu::set_batch_defer(_on);
    }
}

/// The prompt length the batch graph sizes its K/V mirrors for
/// (`gpu_wgpu::set_batch_kv_hint`); 0 clears it.
pub fn set_batch_kv_hint(_rows: usize) {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        crate::gpu_cuda::set_batch_kv_hint(_rows);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        crate::gpu_wgpu::set_batch_kv_hint(_rows);
    }
}

thread_local! {
    /// A Looped Transformer's batch-graph call (`set_batch_loop_norm`).
    static BATCH_LOOP: std::cell::RefCell<Option<(Vec<usize>, std::sync::Arc<Vec<f32>>)>> = const { std::cell::RefCell::new(None) };
}

/// A Looped Transformer's next batch-graph calls on this thread: the
/// span-relative layers after which the final norm goes on the stream
/// (`loop_norm_at` of the token graph), and that norm; `None` clears it. A
/// backend that cannot apply them declines the call.
pub fn set_batch_loop_norm(v: Option<(Vec<usize>, Vec<f32>)>) {
    BATCH_LOOP.with(|b| *b.borrow_mut() = v.map(|(at, w)| (at, std::sync::Arc::new(w))));
}

/// The loop norms `set_batch_loop_norm` armed (`None`: a plain stack).
pub(crate) fn batch_loop_norm() -> Option<(Vec<usize>, std::sync::Arc<Vec<f32>>)> {
    BATCH_LOOP.with(|b| b.borrow().clone()).filter(|(at, _)| !at.is_empty())
}

/// Whether a sequence's wgpu K/V mirrors may be f16 (`gpu_wgpu::kv16`):
/// the first note after a reset decides.
pub fn graph_kv16_note(_kv_id: u64, _allowed: bool) {
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        crate::gpu_wgpu::kv16::note(_kv_id, _allowed);
    }
}

/// Drop the wgpu token graph's device K/V mirror for a pipeline.
pub fn graph_kv_reset(_kv_id: u64) {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda {
        crate::gpu_cuda::kv_reset(_kv_id);
        crate::gpu_cuda::embryo_graph_reset(_kv_id);
    }
    #[cfg(target_os = "macos")]
    if backend() == Backend::Metal {
        crate::gpu_metal::embryo::embryo_graph_reset(_kv_id);
    }
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        on_each_card(_kv_id, || crate::gpu_wgpu::kv_mirror_reset(_kv_id));
        crate::gpu_wgpu::embryo_graph_reset(_kv_id);
    }
}

/// Ternary (q1t) BASE matvec on the GPU — fills `out` with the base dot; the
/// caller adds the sparse overlay on the CPU. Metal only for now (wgpu q1t not
/// yet written → CPU fallback).
pub fn q1t_matvec(
    model: &Arc<CmfModel>,
    idx: usize,
    xs: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => {
            if metal_q1t_enabled() {
                crate::gpu_metal::q1t_matvec(model, idx, xs, rows, cols, out)
            } else {
                false
            }
        }
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::q1t_matvec(model, idx, xs, rows, cols, out),
        Backend::None => false,
        #[cfg(feature = "cuda")]
        Backend::Cuda => false,
    }
}

/// q4_block matvec on the GPU — wgpu only (Metal drives q4_block through the
/// whole-token graph, not a standalone matvec).
#[allow(unused_variables)]
pub fn q4b_matvec(
    model: &Arc<CmfModel>,
    idx: usize,
    xs: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => false,
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::q4b_matvec(model, idx, xs, rows, cols, out),
        Backend::None => false,
        #[cfg(feature = "cuda")]
        Backend::Cuda => false,
    }
}

/// q1t batched GEMM (prefill) — base + overlay on-device (Metal simdgroup or
/// wgpu register-blocked).
pub fn q1t_matmat(
    model: &Arc<CmfModel>,
    idx: usize,
    xs: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        // Batched prefill and single-token decode are both enabled. On the
        // real 14.8B Q1T model prefill PPL was within 0.3% of CPU (7.942 vs
        // 7.966), and the alignment-safe decode kernel reached 3.52e-6 max_rel.
        Backend::Metal => crate::gpu_metal::q1t_matmat(model, idx, xs, b, rows, cols, out),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::q1t_matmat(model, idx, xs, b, rows, cols, out),
        Backend::None => false,
        #[cfg(feature = "cuda")]
        Backend::Cuda => false,
    }
}

/// Native Metal Q1T switch. Enabled by default after the byte-packed Q1T
/// fields were changed to alignment-safe loads; keep an explicit emergency
/// fallback for device/driver diagnostics.
#[cfg(target_os = "macos")]
pub(crate) fn metal_q1t_enabled() -> bool {
    std::env::var("CMF_METAL_Q1T")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("off"))
        .unwrap_or(true)
}

/// Batched q1 GEMM (prefill). wgpu only — Metal has its own block path.
pub fn q1_matmat(
    model: &Arc<CmfModel>,
    idx: usize,
    xs: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::q1_matmat(model, idx, xs, b, rows, cols, out),
        #[allow(unused_variables)]
        _ => false,
    }
}

/// Batched q1g GEMM (prefill). wgpu only, like `q1_matmat`.
pub fn q1g_matmat(
    model: &Arc<CmfModel>,
    idx: usize,
    xs: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::q1g_matmat(model, idx, xs, b, rows, cols, out),
        #[allow(unused_variables)]
        _ => false,
    }
}

/// Contention kill for the wide imagegen GEMM/FFN paths: one grossly
/// slow op under a work-proportional budget (fair-device ops are
/// ≤~100 ms even at 1024px) means another process owns the device —
/// verdicts are per-process, so CPU for the rest of this one.
static MM_KILL: AtomicBool = AtomicBool::new(false);
pub(crate) fn mm_killed() -> bool {
    MM_KILL.load(Ordering::Relaxed)
}
pub(crate) fn mm_kill() {
    MM_KILL.store(true, Ordering::Relaxed);
}

/// Consecutive over-budget ops. ONE slow op is not contention: on a
/// 24 GB Mac running the 25.7 GB fl2va file the first ops after the
/// prompt encode page their weights in from the SSD and take seconds —
/// a field report (hololabs, HF discussion #2) had to neuter the kill
/// to keep the denoise on the GPU, and then measured 48 s/step where the
/// CPU fallback took >60. Contention is persistent; a page-in is not.
static MM_STRIKES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
const MM_STRIKES_TO_KILL: u32 = 3;
/// Whether the kill is armed at all. A one-shot phase whose slowness is
/// expected and not contention — the video prompt encoder streaming
/// 12 GB off the SSD on a 24 GB Mac (HF discussion #4: users had to
/// gut `mm_kill` to keep the denoise loop on the GPU) — disarms it and
/// re-arms it when the phase is over; strikes taken meanwhile are
/// forgotten.
static MM_ARMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Disarm / re-arm the contention kill around a phase whose GEMMs are
/// slow for reasons that are not another process (see `MM_ARMED`).
pub fn mm_kill_arm(on: bool) {
    MM_ARMED.store(on, Ordering::Relaxed);
    if on {
        MM_STRIKES.store(0, Ordering::Relaxed);
    }
}

/// The contention verdict for one wide op: `el` against its
/// work-proportional `budget`. `exempt` marks ops whose time is not
/// evidence — the cold probe, or a weight that was not resident before
/// the call and rode in with it. Kills after `MM_STRIKES_TO_KILL`
/// consecutive strikes; a within-budget op clears the count.
/// `CMF_MM_KILL=0` disables the kill entirely (the device is trusted).
pub(crate) fn mm_budget_check(
    what: &str,
    el: std::time::Duration,
    budget: std::time::Duration,
    exempt: bool,
) {
    if el <= budget {
        MM_STRIKES.store(0, Ordering::Relaxed);
        return;
    }
    if exempt || !MM_ARMED.load(Ordering::Relaxed) {
        return;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("CMF_MM_KILL").as_deref() != Ok("0"));
    let n = MM_STRIKES.fetch_add(1, Ordering::Relaxed) + 1;
    if !on {
        tracing::info!(
            "gpu {what} took {el:?} (budget {budget:?}) — over budget, CMF_MM_KILL=0 keeps the device"
        );
        return;
    }
    if n >= MM_STRIKES_TO_KILL {
        tracing::warn!(
            "gpu {what} took {el:?} (budget {budget:?}), {n} in a row — \
             device contended, CPU for the rest of the process (CMF_MM_KILL=0 to override)"
        );
        mm_kill();
    } else {
        tracing::info!(
            "gpu {what} took {el:?} (budget {budget:?}) — strike {n} of {MM_STRIKES_TO_KILL}"
        );
    }
}

/// Fused DiT SwiGLU FFN on the device: g=X·W1ᵀ, u=X·W3ᵀ, silu(g)·u,
/// Causal chunk attention on the device: `b` queries against `s0 + b`
/// cached keys. wgpu only — Metal's chunk graph keeps attention inside
/// the resident block and never calls out.
#[allow(unused_variables, clippy::too_many_arguments)]
pub fn chunk_attend(
    q: &[f32],
    k: &[&[f32]],
    v: &[&[f32]],
    b: usize,
    s0: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    scale: f32,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::chunk_attend(q, k, v, b, s0, nh, nkv, hd, scale, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// `chunk_attend` under a sliding window (`window` keys, the query's own
/// included). wgpu only; see `chunk_attend_windowed`.
#[allow(unused_variables, clippy::too_many_arguments)]
pub fn chunk_attend_win(
    q: &[f32],
    k: &[&[f32]],
    v: &[&[f32]],
    b: usize,
    s0: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    scale: f32,
    window: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => {
            crate::gpu_wgpu::chunk_attend_win(q, k, v, b, s0, nh, nkv, hd, scale, window, out)
        }
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Several projections of one host activation, read back in one trip:
/// `out` = [P0 | P1 | …], each `idxs` entry (tensor, rows). wgpu only.
#[allow(unused_variables)]
pub fn gemm_many_keep(
    model: &Arc<CmfModel>,
    idxs: &[(usize, usize)],
    xs: &[f32],
    b: usize,
    cols: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::gemm_many_keep(model, idxs, xs, b, cols, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

thread_local! {
    /// Set by the pipeline around a layer of Spark-X2.5's batched prefill:
    /// its int8 matrix-unit GEMMs may take the `zi_mm` tile, and the
    /// projections that read one activation share its upload (wgpu).
    static PREFILL_FAST_GEMM: Cell<bool> = const { Cell::new(false) };
}

/// Restores the previous flag on drop.
pub struct PrefillFastGemmGuard(bool);

impl Drop for PrefillFastGemmGuard {
    fn drop(&mut self) {
        PREFILL_FAST_GEMM.with(|c| c.set(self.0));
    }
}

/// Let this thread's int8 matrix-unit GEMMs take the `zi_mm` tile for the
/// guard's lifetime (bit-identical to the 64x64 kernel; see
/// `gpu_wgpu::zi_gemm_route`).
pub fn enter_prefill_fast_gemm() -> PrefillFastGemmGuard {
    PrefillFastGemmGuard(PREFILL_FAST_GEMM.with(|c| c.replace(true)))
}

/// Whether `enter_prefill_fast_gemm` is in force on this thread.
pub fn prefill_fast_gemm() -> bool {
    PREFILL_FAST_GEMM.with(|c| c.get())
}

thread_local! {
    static BATCH_TUNED: Cell<bool> = const { Cell::new(false) };
}

/// Restores the previous flag on drop.
pub struct BatchTunedGuard(bool);

impl Drop for BatchTunedGuard {
    fn drop(&mut self) {
        BATCH_TUNED.with(|c| c.set(self.0));
    }
}

/// Let this thread's batch graphs run, for the guard's lifetime, the launches
/// measured on Muse Glimmer: two-bit prompt GEMMs on the matrix units
/// (`gpu_wgpu::q2_batch`), a verify's rows through the plain token's attention
/// (`gpu_wgpu::few_rows`).
pub fn enter_batch_tuned() -> BatchTunedGuard {
    BatchTunedGuard(BATCH_TUNED.with(|c| c.replace(true)))
}

/// Whether `enter_batch_tuned` is in force on this thread.
pub fn batch_tuned() -> bool {
    BATCH_TUNED.with(|c| c.get())
}

/// The largest finite f16. An operand the matrix-unit attention casts to
/// f16 must stay within it, or the cast overflows to inf.
pub const F16_MAX: f32 = 65504.0;

/// max |x| over `xs`, or +inf when an entry is inf or NaN: the value the
/// f16 operand guards compare with `F16_MAX`. Sixteen independent lanes
/// and a flag, so it vectorizes (a single `fold` chain does not).
pub fn abs_max_or_inf(xs: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let mut bad = [false; 16];
    let mut it = xs.chunks_exact(16);
    for c in &mut it {
        for ((a, f), &v) in acc.iter_mut().zip(bad.iter_mut()).zip(c) {
            let v = v.abs();
            // NaN compares false both ways: flagged, never taken.
            *f |= !(v < f32::INFINITY);
            *a = if v > *a { v } else { *a };
        }
    }
    let mut m = 0f32;
    for &v in it.remainder() {
        let v = v.abs();
        if !(v < f32::INFINITY) {
            return f32::INFINITY;
        }
        m = m.max(v);
    }
    if bad.iter().any(|&f| f) {
        return f32::INFINITY;
    }
    acc.iter().fold(m, |m, &a| m.max(a))
}

/// One GDN layer's block-preview weights (`linear_core::GdnPreviewWeights`).
#[derive(Clone, Copy)]
pub struct GdnPreviewW<'a> {
    /// [cdim · (kk−1)], flattened [c][distance−1].
    pub conv_right: &'a [f32],
    pub logit_scale: &'a [f32],
    pub history_bias: &'a [f32],
    pub history_c: &'a [f32],
}

/// A block-diffusion preview through the batched graph (Clover): every
/// row attends the whole block, GDN layers run the preview operator, the
/// MoE routes inside the block's expert coreset, and nothing the graph
/// reads is advanced — the KV rows it writes past the synced count are
/// overwritten by the next commit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockPreview {
    /// `Some(top_p)`: restrict routing to the block coreset.
    pub coreset_top_p: Option<f32>,
}

thread_local! {
    static BLOCK_PREVIEW: Cell<Option<BlockPreview>> = const { Cell::new(None) };
}

/// Restores the previous mode on drop.
pub struct BlockPreviewGuard(Option<BlockPreview>);

impl Drop for BlockPreviewGuard {
    fn drop(&mut self) {
        BLOCK_PREVIEW.with(|c| c.set(self.0));
    }
}

/// Run the batched graph calls of this thread as block previews.
pub fn enter_block_preview(p: BlockPreview) -> BlockPreviewGuard {
    BlockPreviewGuard(BLOCK_PREVIEW.with(|c| c.replace(Some(p))))
}

/// The preview mode `enter_block_preview` set on this thread, if any.
pub fn block_preview() -> Option<BlockPreview> {
    BLOCK_PREVIEW.with(|c| c.get())
}

/// The decode graph's device K/V mirror a prefill chunk of one layer also
/// writes to (wgpu): `kv_id` is the pipeline's graph id, `layer` the
/// virtual layer index, `limit` the cache's `max_seq_len` — the same key
/// and capacity ceiling the token graph uses, so the mirror the prefill
/// fills is the one the first decode token reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillMirror {
    pub kv_id: u64,
    pub layer: usize,
    pub limit: usize,
}

thread_local! {
    /// Set by the pipeline around one layer's batched attention (see
    /// `enter_prefill_mirror`); every other caller of the batched
    /// attention (MTP heads, tests) sees None and keeps the host upload.
    static PREFILL_MIRROR: Cell<Option<PrefillMirror>> = const { Cell::new(None) };
}

/// Restores the previous target on drop.
pub struct PrefillMirrorGuard(Option<PrefillMirror>);

impl Drop for PrefillMirrorGuard {
    fn drop(&mut self) {
        PREFILL_MIRROR.with(|c| c.set(self.0));
    }
}

/// Name the device mirror the current layer's prefill chunk appends to
/// and attends against, for the guard's lifetime.
pub fn enter_prefill_mirror(t: PrefillMirror) -> PrefillMirrorGuard {
    PrefillMirrorGuard(PREFILL_MIRROR.with(|c| c.replace(Some(t))))
}

/// The mirror `enter_prefill_mirror` named on this thread, if any.
pub fn prefill_mirror() -> Option<PrefillMirror> {
    PREFILL_MIRROR.with(|c| c.get())
}

/// `chunk_attend_win` against the decode graph's device mirror instead of
/// an upload of the whole prefix: the host rows the mirror lacks (the
/// chunk's own `b`, or more after a host-only chunk) are appended first,
/// then the attention binds the mirror rows in place. `s0` is the chunk's
/// first position and `base` the position of host row 0
/// (`LayerKvCache::base`: past 0 on a trimmed sliding tail). `ring` is the
/// layer's window as the mirror geometry (Some on every sliding layer),
/// `window` the window the softmax masks with (0 while it masks nothing).
/// `operand_max` = max |x| over `q` and every K/V row the attend reads
/// (`abs_max_or_inf`; +inf when unknown): past `F16_MAX` the f32 kernels
/// run instead of the matrix units. wgpu only; false = nothing attended
/// (the caller uploads as before).
#[allow(unused_variables, clippy::too_many_arguments)]
pub fn chunk_attend_mirror(
    t: PrefillMirror,
    cpu_k: &[Vec<f32>],
    cpu_v: &[Vec<f32>],
    base: usize,
    q: &[f32],
    b: usize,
    s0: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    scale: f32,
    ring: Option<usize>,
    window: usize,
    operand_max: f32,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(feature = "gpu")]
        // QKᵀ and P·V on the matrix units where the device has them (f16
        // operands, f32 accumulators — not bit-identical to the f32
        // kernels: Spark-X2.5 4B q8_2f wiki ppl 10.677 -> 10.672);
        // `CMF_PREFILL_ATTN_COOP=0` keeps the f32 ones (A/B).
        Backend::Wgpu => crate::gpu_wgpu::chunk_attend_mirror(
            t.kv_id,
            t.layer,
            t.limit,
            cpu_k,
            cpu_v,
            base,
            q,
            b,
            s0,
            nh,
            nkv,
            hd,
            scale,
            ring,
            window,
            std::env::var("CMF_PREFILL_ATTN_COOP").as_deref() != Ok("0"),
            operand_max,
            out,
        ),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// `chunk_attend_mirror`, then the head gate (`gains`, b × nh, computed on
/// the host) and the O projection `wo` on the card: the attention output
/// never comes home. `out` = [b][hidden]. The card scans the O operand
/// itself, which is the host path's product bit for bit only while max
/// |gated output| <= 1000: the caller vouches for that (Spark-X2.5's
/// prefill, max |v| <= 990). wgpu only; false = nothing written to `out`
/// (the caller attends and projects as before).
#[allow(unused_variables, clippy::too_many_arguments)]
pub fn chunk_attend_mirror_wo(
    t: PrefillMirror,
    cpu_k: &[Vec<f32>],
    cpu_v: &[Vec<f32>],
    base: usize,
    q: &[f32],
    b: usize,
    s0: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    scale: f32,
    ring: Option<usize>,
    window: usize,
    operand_max: f32,
    gains: Option<&[f32]>,
    wo: (&Arc<CmfModel>, usize),
    hidden: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::chunk_attend_mirror_wo(
            t.kv_id,
            t.layer,
            t.limit,
            cpu_k,
            cpu_v,
            base,
            q,
            b,
            s0,
            nh,
            nkv,
            hd,
            scale,
            ring,
            window,
            std::env::var("CMF_PREFILL_ATTN_COOP").as_deref() != Ok("0"),
            operand_max,
            gains,
            wo,
            hidden,
            out,
        ),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Whether the active backend's chunk attend can apply a sliding window.
pub fn chunk_attend_windowed() -> bool {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => true,
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Fused QKV projection: one upload of the normed chunk, three GEMMs,
/// one readback of Q|K|V back to back. Metal has no twin yet — its
/// chunk graph keeps the whole layer resident and never surfaces QKV.
#[allow(unused_variables, clippy::too_many_arguments)]
pub fn q4t_qkv(
    model: &Arc<CmfModel>,
    wq: usize,
    wk: usize,
    wv: usize,
    xs: &[f32],
    b: usize,
    cols: usize,
    rq: usize,
    rk: usize,
    rv: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::q4t_qkv(model, wq, wk, wv, xs, b, cols, rq, rk, rv, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// y=·W2ᵀ — one command buffer, only X and Y cross the CPU boundary.
#[allow(unused_variables, clippy::too_many_arguments)]
/// SwiGLU FFN with a row-packed [gate|up] fc1 (MiniMax-H3's DiT), run
/// end to end on the device. wgpu only: Metal keeps the host loop until
/// its own packed kernel exists.
#[allow(clippy::too_many_arguments, unused_variables)]
pub fn q4tp_ffn_packed(
    model: &Arc<CmfModel>,
    w1: usize,
    w2: usize,
    xs: &[f32],
    b: usize,
    hidden: usize,
    inter: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => {
            crate::gpu_wgpu::ffn_packed(model, w1, w2, xs, b, hidden, inter, bias, out)
        }
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

pub fn q4tp_ffn(
    model: &Arc<CmfModel>,
    w1: usize,
    w3: usize,
    w2: usize,
    xs: &[f32],
    b: usize,
    hidden: usize,
    inter: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::q4tp_ffn(model, w1, w3, w2, xs, b, hidden, inter, out),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::q4tp_ffn(model, w1, w3, w2, xs, b, hidden, inter, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// `q4tp_ffn` (`q4tp` = true) / `q4t_ffn` with the activation named:
/// SiLU takes the plain entry points (every backend), the exact GELU of
/// Spark-X2.5 has a wgpu arm only — other backends decline it.
#[allow(clippy::too_many_arguments, unused_variables)]
pub fn q4_ffn_act(
    model: &Arc<CmfModel>,
    w1: usize,
    w3: usize,
    w2: usize,
    xs: &[f32],
    b: usize,
    hidden: usize,
    inter: usize,
    q4tp: bool,
    act: GraphAct,
    out: &mut [f32],
) -> bool {
    match act {
        GraphAct::Silu if q4tp => q4tp_ffn(model, w1, w3, w2, xs, b, hidden, inter, out),
        GraphAct::Silu => q4t_ffn(model, w1, w3, w2, xs, b, hidden, inter, out),
        // The graph FFN's M3 OAI contract is WGPU-only.  Metal reaches its
        // separate direct-MoE kernel through `moe_block`; falling through to
        // q4tp_ffn here would silently turn it into ordinary SiLU.
        GraphAct::GeluErf | GraphAct::GeluTanh | GraphAct::SwiGluOaiM3 => match backend() {
            #[cfg(feature = "gpu")]
            Backend::Wgpu => crate::gpu_wgpu::q4_ffn_act(
                model,
                w1,
                w3,
                w2,
                xs,
                b,
                hidden,
                inter,
                q4tp,
                act.code(),
                out,
            ),
            #[allow(unreachable_patterns)]
            _ => false,
        },
    }
}

/// The LLM prefill's dense FFN for separate gate/up/down weights in any
/// codec with a device GEMM (int8, q4tp, or a mix of them): the panels
/// stay on the card between the projections. wgpu only; other backends
/// decline and the caller keeps its per-GEMM path.
#[allow(clippy::too_many_arguments, unused_variables)]
pub fn ffn_act_keep(
    model: &Arc<CmfModel>,
    w1: usize,
    w3: usize,
    w2: usize,
    xs: &[f32],
    b: usize,
    hidden: usize,
    inter: usize,
    act: GraphAct,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::ffn_act_keep(
            model,
            w1,
            w3,
            w2,
            xs,
            b,
            hidden,
            inter,
            act.code(),
            out,
        ),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Qwen Image's exact two-projection tanh-GELU FFN.  The WGPU arm keeps the
/// intermediate on the device; other backends decline so the caller retains
/// its bounded CPU path.  `bias_in` is applied before GELU and `bias_out`
/// after the second projection, matching the official transformer.
#[allow(clippy::too_many_arguments, unused_variables)]
pub fn q4tp_gelu_ffn(
    model: &Arc<CmfModel>,
    w_in: usize,
    w_out: usize,
    xs: &[f32],
    b: usize,
    hidden: usize,
    inter: usize,
    bias_in: &[f32],
    bias_out: &[f32],
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::q4tp_gelu_ffn(
            model, w_in, w_out, xs, b, hidden, inter, bias_in, bias_out, out,
        ),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

pub fn q4t_ffn(
    model: &Arc<CmfModel>,
    w1: usize,
    w3: usize,
    w2: usize,
    xs: &[f32],
    b: usize,
    hidden: usize,
    inter: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::q4t_ffn(model, w1, w3, w2, xs, b, hidden, inter, out),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::q4t_ffn(model, w1, w3, w2, xs, b, hidden, inter, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// One whole modulated DiT block for `dit_block`: geometry, norm
/// weights, AdaLN scale/gate vectors (gates pre-tanh'd), a per-token
/// f32 RoPE cos/sin table, and the directory indices of the seven
/// q4t projections. `x` is in-out `[n, hidden]`.
pub struct DitBlockArgs<'a> {
    pub n: usize,
    pub hidden: usize,
    pub inter: usize,
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    pub eps: f32,
    pub rope_cos: &'a [f32],
    pub rope_sin: &'a [f32],
    pub norm1: &'a [f32],
    pub norm2: &'a [f32],
    pub ffn_norm1: &'a [f32],
    pub ffn_norm2: &'a [f32],
    pub norm_q: &'a [f32],
    pub norm_k: &'a [f32],
    pub s_msa: &'a [f32],
    pub gate_msa: &'a [f32],
    pub s_mlp: &'a [f32],
    pub gate_mlp: &'a [f32],
    pub wq: usize,
    pub wk: usize,
    pub wv: usize,
    pub wo: usize,
    pub w1: usize,
    pub w3: usize,
    pub w2: usize,
    /// The projections' layout: q4tp (ladder scales) vs plain q4_tiled.
    /// The recommended Lumina file is q4tp, and a backend that only
    /// knows q4t must decline rather than decode with the wrong reader.
    pub q4tp: bool,
    /// The hidden state is already on the device from the previous block,
    /// so `x` need not be uploaded.
    pub resident_in: bool,
    /// Leave the result on the device instead of reading it back. The DiT
    /// loop does not touch `x` between blocks, so 27 of every 28 readbacks
    /// were moving 19 MB across PCIe and stalling on it for nothing.
    pub resident_out: bool,
}

/// Can the selected backend keep the DiT's hidden state on the device
/// between blocks? Only the wgpu whole-block path; the Metal entry takes
/// and returns host memory every call.
pub fn dit_chain_supported() -> bool {
    #[cfg(feature = "gpu")]
    {
        return matches!(backend(), Backend::Wgpu) && fused_dit_block_available();
    }
    #[allow(unreachable_code)]
    false
}

/// Pull the resident hidden state back to the host. For the caller that
/// chained blocks and then hit one the device declined.
pub fn dit_state_fetch(_x: &mut [f32]) -> bool {
    #[cfg(feature = "gpu")]
    {
        if matches!(backend(), Backend::Wgpu) {
            return crate::gpu_wgpu::dit_state_fetch(_x);
        }
    }
    false
}

/// One whole modulated DiT block on the device — norms, qkv, RoPE,
/// attention, residuals and the SwiGLU FFN in a single command
/// buffer; only `x` crosses the CPU boundary (in and out).
#[allow(unused_variables)]
/// The DiT's three projections in one submission (wgpu only; the
/// Metal path fuses the whole block instead). False = the caller keeps
/// its three separate calls.
#[allow(unused_variables, clippy::too_many_arguments)]
pub fn dit_qkv(
    model: &Arc<CmfModel>,
    wq: usize,
    wk: usize,
    wv: usize,
    xs: &[f32],
    b: usize,
    hidden: usize,
    qrows: usize,
    kvrows: usize,
    q_out: &mut [f32],
    k_out: &mut [f32],
    v_out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::q4tp_qkv(
            model, wq, wk, wv, xs, b, hidden, qrows, kvrows, q_out, k_out, v_out,
        ),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// The Qwen Image double-stream attention half.  The WGPU implementation
/// keeps the six Q/K/V projections, the stream join, qk-norm/RoPE, joint
/// attention, and both output projections on the device; the caller only
/// supplies the two normalized streams and receives the two projected
/// streams.  A backend or codec that cannot satisfy the full contract
/// returns `false` before changing either output, so the native host path
/// remains the portable fallback.
pub struct QwenImageAttentionArgs<'a> {
    pub image: &'a [f32],
    pub text: &'a [f32],
    pub image_tokens: usize,
    pub text_tokens: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub image_q: usize,
    pub image_k: usize,
    pub image_v: usize,
    pub text_q: usize,
    pub text_k: usize,
    pub text_v: usize,
    pub image_out: usize,
    pub text_out: usize,
    pub image_q_norm: &'a [f32],
    pub image_k_norm: &'a [f32],
    pub text_q_norm: &'a [f32],
    pub text_k_norm: &'a [f32],
    pub image_cos: &'a [f32],
    pub image_sin: &'a [f32],
    pub text_cos: &'a [f32],
    pub text_sin: &'a [f32],
    pub image_q_bias: &'a [f32],
    pub image_k_bias: &'a [f32],
    pub image_v_bias: &'a [f32],
    pub text_q_bias: &'a [f32],
    pub text_k_bias: &'a [f32],
    pub text_v_bias: &'a [f32],
    pub image_out_bias: &'a [f32],
    pub text_out_bias: &'a [f32],
    pub image_proj: &'a mut [f32],
    pub text_proj: &'a mut [f32],
}

/// The per-layer controls and Q4TP directory indices used by the native
/// Qwen block.  Keeping this descriptor separate from the stream buffers
/// lets a whole transformer forward reuse one explicit device state without
/// a global scratch slot or a hidden context label.
#[allow(clippy::too_many_fields)]
pub struct QwenImageChainBlock<'a> {
    pub image_mod: &'a [f32],
    pub text_mod: &'a [f32],
    pub image_q: usize,
    pub image_k: usize,
    pub image_v: usize,
    pub text_q: usize,
    pub text_k: usize,
    pub text_v: usize,
    pub image_out: usize,
    pub text_out: usize,
    pub image_q_norm: &'a [f32],
    pub image_k_norm: &'a [f32],
    pub text_q_norm: &'a [f32],
    pub text_k_norm: &'a [f32],
    pub image_q_bias: &'a [f32],
    pub image_k_bias: &'a [f32],
    pub image_v_bias: &'a [f32],
    pub text_q_bias: &'a [f32],
    pub text_k_bias: &'a [f32],
    pub text_v_bias: &'a [f32],
    pub image_out_bias: &'a [f32],
    pub text_out_bias: &'a [f32],
    pub image_attn_gate: &'a [f32],
    pub text_attn_gate: &'a [f32],
    pub image_mlp_in: usize,
    pub image_mlp_out: usize,
    pub text_mlp_in: usize,
    pub text_mlp_out: usize,
    pub image_mlp_in_bias: &'a [f32],
    pub image_mlp_out_bias: &'a [f32],
    pub text_mlp_in_bias: &'a [f32],
    pub text_mlp_out_bias: &'a [f32],
}

/// Complete Qwen Image transformer block contract. The first norm/mod
/// panels are supplied by the native caller; the WGPU arm keeps both streams
/// resident through QKV, QK/RoPE, joint attention, output projections, both
/// gated residuals, and the exact tanh-GELU MLPs. A backend that cannot
/// satisfy the whole graph returns `false` without changing either output.
#[allow(clippy::too_many_fields)]
pub struct QwenImageBlockArgs<'a> {
    /// Raw stream state is read for the first gated residual and overwritten
    /// with the block's final state after the one readback.
    pub image: &'a mut [f32],
    pub text: &'a mut [f32],
    pub image_norm: &'a [f32],
    pub text_norm: &'a [f32],
    pub image_tokens: usize,
    pub text_tokens: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub image_cos: &'a [f32],
    pub image_sin: &'a [f32],
    pub text_cos: &'a [f32],
    pub text_sin: &'a [f32],
    pub image_q: usize,
    pub image_k: usize,
    pub image_v: usize,
    pub text_q: usize,
    pub text_k: usize,
    pub text_v: usize,
    pub image_out: usize,
    pub text_out: usize,
    pub image_q_norm: &'a [f32],
    pub image_k_norm: &'a [f32],
    pub text_q_norm: &'a [f32],
    pub text_k_norm: &'a [f32],
    pub image_q_bias: &'a [f32],
    pub image_k_bias: &'a [f32],
    pub image_v_bias: &'a [f32],
    pub text_q_bias: &'a [f32],
    pub text_k_bias: &'a [f32],
    pub text_v_bias: &'a [f32],
    pub image_out_bias: &'a [f32],
    pub text_out_bias: &'a [f32],
    pub image_attn_gate: &'a [f32],
    pub text_attn_gate: &'a [f32],
    pub image_mlp_in: usize,
    pub image_mlp_out: usize,
    pub text_mlp_in: usize,
    pub text_mlp_out: usize,
    pub image_mlp_in_bias: &'a [f32],
    pub image_mlp_out_bias: &'a [f32],
    pub text_mlp_in_bias: &'a [f32],
    pub text_mlp_out_bias: &'a [f32],
    pub image_mlp_mod: &'a [f32],
    pub text_mlp_mod: &'a [f32],
    pub image_mlp_gate: &'a [f32],
    pub text_mlp_gate: &'a [f32],
}

/// Explicit whole-forward Qwen state contract.  The WGPU backend uploads the
/// two initial streams once, encodes a bounded number of complete blocks per
/// submission, and reads the final state once.  `blocks` is immutable for the
/// call, while the two stream slices receive only the final readback.
pub struct QwenImageChainArgs<'a> {
    pub image: &'a mut [f32],
    pub text: &'a mut [f32],
    pub image_tokens: usize,
    pub text_tokens: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub image_cos: &'a [f32],
    pub image_sin: &'a [f32],
    pub text_cos: &'a [f32],
    pub text_sin: &'a [f32],
    pub blocks: &'a [QwenImageChainBlock<'a>],
}

#[allow(unused_variables)]
pub fn qwen_image_attention(
    model: &Arc<CmfModel>,
    args: &mut QwenImageAttentionArgs<'_>,
) -> bool {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::qwen_image_attention(model, args),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

#[allow(unused_variables)]
pub fn qwen_image_block(model: &Arc<CmfModel>, args: &mut QwenImageBlockArgs<'_>) -> bool {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::qwen_image_block(model, args),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Keep all Qwen transformer blocks on the selected WGPU device, with only
/// bounded chunk submissions and one final readback.  Other backends decline
/// so the native caller can use its exact portable block loop.
#[allow(unused_variables)]
pub fn qwen_image_chain(model: &Arc<CmfModel>, args: &mut QwenImageChainArgs<'_>) -> bool {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => {
            // the H3 parts' chain first, the original one where it declines
            #[cfg(not(target_os = "macos"))]
            if crate::gpu_wgpu::h3::qwen_chain(model, args) {
                return true;
            }
            crate::gpu_wgpu::qwen_image_chain(model, args)
        }
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::qwen_image_chain(model, args),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// One MOSS-Image block for [`moss_chain`]: the norm weights and the six
/// projections' tensor indices.
pub struct MossChainBlock<'a> {
    pub norm1: &'a [f32],
    pub norm2: &'a [f32],
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
    pub q: usize,
    pub k: usize,
    pub v: usize,
    pub o: usize,
    /// `[hidden (inter) | gate (inter)]` rows of the fused feed-forward input.
    pub up_gate: usize,
    pub down: usize,
}

/// A MOSS-Image forward's blocks over the joint `[image | text]` rows `x`
/// (`[tokens][heads · head_dim]`): one modulation `[6][dim]` for every
/// block, the rotation's first halves `[tokens][head_dim / 2]`.
pub struct MossChainArgs<'a> {
    pub x: &'a mut [f32],
    pub tokens: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub modulation: &'a [f32],
    pub cos: &'a [f32],
    pub sin: &'a [f32],
    pub blocks: &'a [MossChainBlock<'a>],
}

/// Every block of a MOSS-Image forward on the card in one call; `false`:
/// nothing was written and the caller runs its per-operation blocks.
#[allow(unused_variables)]
pub fn moss_chain(model: &Arc<CmfModel>, args: &mut MossChainArgs<'_>) -> bool {
    match backend() {
        #[cfg(all(feature = "gpu", not(target_os = "macos")))]
        Backend::Wgpu => crate::gpu_wgpu::h3::moss_chain(model, args),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::moss_chain(model, args),
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::h3::moss_chain(model, args),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// The Qwen Image second sub-block on WGPU: affine-free LayerNorm,
/// shift/scale modulation, Q4TP input projection, exact tanh-GELU, output
/// projection, bias and gated residual.  `data` is updated in place after a
/// single final readback.  Backends/codecs that cannot keep this chain on the
/// device return `false` before changing `data`, leaving the caller's
/// portable per-op path intact.
#[allow(unused_variables, clippy::too_many_arguments)]
pub fn qwen_image_mlp_inplace(
    model: &Arc<CmfModel>,
    w_in: usize,
    w_out: usize,
    data: &mut [f32],
    batch: usize,
    hidden: usize,
    inter: usize,
    bias_in: &[f32],
    bias_out: &[f32],
    modulation: &[f32],
    gate: &[f32],
) -> bool {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::qwen_image_mlp_inplace(
            model,
            w_in,
            w_out,
            data,
            batch,
            hidden,
            inter,
            bias_in,
            bias_out,
            modulation,
            gate,
        ),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Is a FUSED whole-block device path on offer? The batched-CFG shape
/// (two sequences in one tall batch) and the fused block (one sequence,
/// one command buffer) are alternatives, and the caller picks.
pub fn fused_dit_block_available() -> bool {
    #[cfg(target_os = "macos")]
    {
        matches!(backend(), Backend::Metal) && fused_block_trusted()
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

/// A whole stack of blocks over one sequence with the rows kept on the
/// device in between (CUDA). `false`: nothing was written; the caller runs
/// the blocks one by one.
#[allow(unused_variables)]
pub fn dit_blocks(model: &Arc<CmfModel>, blocks: &[DitBlockArgs], x: &mut [f32]) -> bool {
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::lumina_blocks(model, blocks, x),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

pub fn dit_block(model: &Arc<CmfModel>, a: &DitBlockArgs, x: &mut [f32]) -> bool {
    dit_block_seg(model, a, &[a.n], x)
}

/// The same block over a CONCATENATION of independent sequences:
/// attention per segment, everything position-wise batched. wgpu only —
/// the Metal path takes the single-sequence entry above.
pub fn dit_block_seg(
    model: &Arc<CmfModel>,
    a: &DitBlockArgs,
    segs: &[usize],
    x: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal if segs.len() <= 1 => crate::gpu_metal::dit_block(model, a, x),
        // The wgpu whole-block path. What it buys is host round trips —
        // six a block become one — so it defaults ON where those cost
        // real time (a discrete card across PCIe) and OFF on unified
        // memory, where the per-op path shares the same pages and the
        // fusion measured slightly slower on an M4. `CMF_DIT_FUSED=1`
        // forces it anywhere, `=0` forbids it.
        #[cfg(feature = "gpu")]
        Backend::Wgpu
            if match std::env::var("CMF_DIT_FUSED").ok().as_deref() {
                Some("0") => false,
                Some(_) => true,
                None => crate::gpu_wgpu::discrete_active(),
            } =>
        {
            crate::gpu_wgpu::dit_block_seg(model, a, segs, x)
        }
        // The whole block on the card, one block a call (`CMF_LUMINA_CUDA=0`
        // keeps the per-operation path).
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::lumina_block(model, a, segs, x),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// One VAE resnet block for `vae_resnet`: norm/conv weights and the
/// channel/shape geometry. `shortcut` is the 1×1 projection (w, b, k)
/// when in/out channels differ.
pub struct VaeResnetArgs<'a> {
    pub groups: usize,
    pub ic: usize,
    pub oc: usize,
    pub h: usize,
    pub w: usize,
    pub n1w: &'a [f32],
    pub n1b: &'a [f32],
    pub c1w: &'a [f32],
    pub c1b: &'a [f32],
    pub c1k: usize,
    pub n2w: &'a [f32],
    pub n2b: &'a [f32],
    pub c2w: &'a [f32],
    pub c2b: &'a [f32],
    pub c2k: usize,
    pub shortcut: Option<(&'a [f32], &'a [f32], usize)>,
}

/// One whole VAE resnet block on the device (norm+silu → conv ×2 →
/// shortcut → add, one command buffer).
#[allow(unused_variables)]
pub fn vae_resnet(a: &VaeResnetArgs, x: &[f32], out: &mut [f32]) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::vae_resnet(a, x, out),
        _ => false,
    }
}

/// Nearest-2× upsample fused with the following conv — the small
/// pre-upsample image is what crosses the CPU boundary.
#[allow(unused_variables, clippy::too_many_arguments)]
pub fn vae_upsample_conv(
    w: &[f32],
    bias: &[f32],
    x: &[f32],
    ic: usize,
    oc: usize,
    h: usize,
    w_img: usize,
    k: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::vae_upsample_conv(w, bias, x, ic, oc, h, w_img, k, out),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::vae_upsample_conv(w, bias, x, ic, oc, h, w_img, k, out),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::h3_vae_conv2d(w, bias, x, ic, oc, h, w_img, k, true, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// VAE conv2d on the device (implicit GEMM — the CPU path pays for a
/// multi-GB im2col matrix at high resolutions).
#[allow(unused_variables, clippy::too_many_arguments)]
pub fn vae_conv2d(
    w: &[f32],
    bias: &[f32],
    x: &[f32],
    ic: usize,
    oc: usize,
    h: usize,
    w_img: usize,
    k: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::vae_conv2d(w, bias, x, ic, oc, h, w_img, k, out),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::vae_conv2d(w, bias, x, ic, oc, h, w_img, k, out),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::h3_vae_conv2d(w, bias, x, ic, oc, h, w_img, k, false, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// DiT full bidirectional attention on the device (all heads:
/// scores GEMM → row softmax → P·V → panel unstack, one command
/// buffer). Head-major inputs; out is [n, nh·hd].
#[allow(unused_variables, clippy::too_many_arguments)]
/// Attention from an interleaved qkv panel, splitting into head-major
/// planes ON the device. wgpu only; `false` elsewhere so the caller
/// keeps its host repack.
#[allow(unused_variables)]
#[allow(clippy::too_many_arguments)]
/// qkv projection + attention with the panel never leaving the card.
/// wgpu only; `false` elsewhere and the caller keeps its host chain.
#[allow(clippy::too_many_arguments, unused_variables)]
pub fn dit_qkv_attention(
    model: &Arc<CmfModel>,
    qkv_idx: usize,
    xn: &[f32],
    n: usize,
    hidden: usize,
    nh: usize,
    hd: usize,
    scale: f32,
    nr: (&[f32], &[f32], &[f32], f32),
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(all(feature = "gpu", not(target_os = "macos")))]
        Backend::Wgpu => crate::gpu_wgpu::dit_qkv_attention(
            model, qkv_idx, xn, n, hidden, nh, hd, scale, nr, out,
        ),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// One block of a MiniMax-H3 stack for the resident chain: the four
/// projections by directory index, its norms, and its modulation table.
pub struct H3ChainBlock<'a> {
    pub qkv: usize,
    pub out: usize,
    pub fc1: usize,
    pub fc2: usize,
    pub norm1: &'a [f32],
    pub norm2: &'a [f32],
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
    /// `[modulation rows][6 · hidden]` (shift, scale, gate for attention,
    /// then for the MLP); empty for an unmodulated block.
    pub mods: &'a [f32],
    /// The ViT decoder's extras, each empty where a stack has none: the
    /// projections' biases and the per-channel scale of each residual.
    pub qkv_bias: &'a [f32],
    pub out_bias: &'a [f32],
    pub fc1_bias: &'a [f32],
    pub fc2_bias: &'a [f32],
    pub scale1: &'a [f32],
    pub scale2: &'a [f32],
    /// VSA's compression-branch gate `[heads·hd, hidden]` by directory index
    /// (`usize::MAX`: none). Read only under [`H3Chain::vsa`].
    pub gate: usize,
}

/// A stack of MiniMax-H3 blocks over one packed sequence.
pub struct H3Chain<'a> {
    pub model: &'a Arc<CmfModel>,
    pub blocks: &'a [H3ChainBlock<'a>],
    pub n: usize,
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub eps: f32,
    pub qk_eps: f32,
    /// `[n][pairs]` rotation angles; empty: no rotation.
    pub angles: &'a [f32],
    /// `[n]` modulation row of every token (unread without modulation).
    pub rows: &'a [u32],
    /// Independent sequences in the batch, `n` rows each (`h` is
    /// `[groups · n][hidden]`): attention stays inside a group, and the
    /// angles are one group's, shared by all.
    pub groups: usize,
    /// The qkv panel's row layout: `[q | k | v]` planes (false) or
    /// per-head `[q k v]` triples (true).
    pub qkv_interleaved: bool,
    /// Video sparse attention over the tiles of this plan instead of the
    /// full attention (a VSA-trained student; one group only). A backend
    /// without it refuses the chain.
    pub vsa: Option<&'a crate::mmh3::VsaPlan>,
}

/// One layer of a language-model prompt encoder for the resident chain: its
/// seven projections by directory index and its norms.
pub struct TeChainLayer<'a> {
    pub q: usize,
    pub k: usize,
    pub v: usize,
    pub o: usize,
    pub gate: usize,
    pub up: usize,
    pub down: usize,
    pub input_norm: &'a [f32],
    pub post_norm: &'a [f32],
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
}

/// A dense 16-bit matrix as f16 bytes: f16 as stored, bf16 converted across
/// threads (exact from 6.1e-5 to 65504, within 3e-8 below). `None` for any
/// other codec.
#[allow(dead_code)]
pub(crate) fn half_plane(dtype: cortiq_core::TensorDtype, bytes: &[u8]) -> Option<std::borrow::Cow<'_, [u8]>> {
    use cortiq_core::TensorDtype as T;
    match dtype {
        T::F16 => Some(std::borrow::Cow::Borrowed(bytes)),
        T::Bf16 => {
            let threads = std::thread::available_parallelism().map_or(1, |t| t.get()).clamp(1, 16);
            let part = bytes.len().div_ceil(threads).next_multiple_of(4096);
            let mut out = vec![0u8; bytes.len()];
            std::thread::scope(|s| {
                for (d, b) in out.chunks_mut(part).zip(bytes.chunks(part)) {
                    s.spawn(move || {
                        for (o, v) in d.chunks_exact_mut(2).zip(b.chunks_exact(2)) {
                            let f = cortiq_core::quant::bf16_to_f32(u16::from_le_bytes([v[0], v[1]]));
                            o.copy_from_slice(&cortiq_core::quant::f32_to_f16(f).to_le_bytes());
                        }
                    });
                }
            });
            Some(std::borrow::Cow::Owned(out))
        }
        _ => None,
    }
}

/// A run of prompt-encoder layers over one causal sequence.
pub struct TeChain<'a> {
    pub model: &'a Arc<CmfModel>,
    pub layers: &'a [TeChainLayer<'a>],
    pub n: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub eps: f32,
    /// `[n][head_dim / 2][2]`: (cos, sin) of every row's rotation angles.
    pub cs: &'a [f32],
    /// Layers (indices into `layers`, ascending) whose output stream is
    /// kept as well: the hidden states an image DiT conditions on.
    pub taps: &'a [usize],
    /// The projections may be in any codec with a plane — q4tp, q8_row,
    /// q8_2f, f16, bf16 — in any mix, on every backend. Off: only what the
    /// backend's chain took before (wgpu and Metal: q4tp throughout).
    pub any_codec: bool,
}

/// The layers over `h` `[n][hidden]`, in place, on the card, and the streams
/// leaving `job.taps` into `taps` `[taps][n][hidden]`. `false`: `h` is
/// untouched and the caller runs its per-op path.
#[allow(unused_variables)]
pub fn te_chain(job: &TeChain<'_>, h: &mut [f32], taps: &mut [f32]) -> bool {
    if taps.len() != job.taps.len() * job.n * job.hidden
        || job.taps.windows(2).any(|w| w[0] >= w[1])
        || job.taps.last().is_some_and(|&t| t >= job.layers.len())
    {
        return false;
    }
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::h3_te_chain(job, h, taps),
        #[cfg(all(feature = "gpu", not(target_os = "macos")))]
        Backend::Wgpu => crate::gpu_wgpu::h3::te_chain(job, h, taps),
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::h3::te_chain(job, h, taps),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// One projection of the LTX-2.5 transformer for the resident chain: a
/// container matrix `[rows][cols]` (q4tp or q8_2f) by directory index, or a
/// dense f32 one, and its bias (`[rows]`, or empty).
#[derive(Clone, Copy)]
pub struct LtxLin<'a> {
    pub w: Option<usize>,
    pub dense: &'a [f32],
    pub rows: usize,
    pub cols: usize,
    pub bias: &'a [f32],
}

/// One attention of an LTX-2.5 block: the query reads the tokens, the keys
/// and values read the context (the tokens again for self-attention), q and
/// k take an RMS norm over the whole inner width, and every head's output
/// is scaled by `2 * sigmoid(gate(x))` where the block has gate logits.
#[derive(Clone, Copy)]
pub struct LtxAttn<'a> {
    pub q: LtxLin<'a>,
    pub k: LtxLin<'a>,
    pub v: LtxLin<'a>,
    pub o: LtxLin<'a>,
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
    pub gate: Option<LtxLin<'a>>,
    pub heads: usize,
    pub dh: usize,
}

/// One modality's half of an LTX-2.5 block.
pub struct LtxStream<'a> {
    pub attn1: LtxAttn<'a>,
    pub attn2: LtxAttn<'a>,
    pub ff_in: LtxLin<'a>,
    pub ff_out: LtxLin<'a>,
    /// `[distinct][9][dim]`: (shift, scale, gate) of self-attention, of the
    /// feed-forward and of the prompt attention, for each distinct timestep
    /// of the stream (the block's table plus the timestep's row).
    pub mods: &'a [f32],
    /// `[2][dim]`: shift and scale of the prompt before its keys and values.
    pub ctx_mod: &'a [f32],
}

/// One LTX-2.5 block: both streams and the two directions of their fusion.
pub struct LtxBlock<'a> {
    pub video: LtxStream<'a>,
    pub audio: LtxStream<'a>,
    pub a2v: LtxAttn<'a>,
    pub v2a: LtxAttn<'a>,
    /// `[distinct][4][dim]`: (scale, shift) of the audio-to-video attention
    /// and (scale, shift) of the video-to-audio one, for the video stream.
    pub xmods_v: &'a [f32],
    /// The same for the audio stream, `[distinct][4][a_dim]`.
    pub xmods_a: &'a [f32],
    /// `[dim]`: the gate of what audio adds to video.
    pub gate_a2v: &'a [f32],
    /// `[a_dim]`: the gate of what video adds to audio.
    pub gate_v2a: &'a [f32],
}

/// What a stream brings to one denoising step besides its tokens.
pub struct LtxSide<'a> {
    pub n: usize,
    pub dim: usize,
    /// `[n]`: each token's row of `LtxStream::mods`.
    pub rows: &'a [u32],
    /// `[n]`: each token's row of the fusion tables.
    pub xrows: &'a [u32],
    /// Self-attention rotation: cos and sin `[n][dim / 2]` and the half
    /// width of a rotation group (pairs are `(i, i + half)` inside a group).
    pub pe: (&'a [f32], &'a [f32], usize),
    /// The same for the fusion attentions, over their inner width.
    pub xpe: (&'a [f32], &'a [f32], usize),
    /// The prompt as this stream reads it, `[ctx_len][dim]`.
    pub ctx: &'a [f32],
    pub ctx_len: usize,
    /// Additive per-key bias of the prompt attention; empty: none.
    pub mask: &'a [f32],
}

/// The 48 blocks of one LTX-2.5 denoising step.
pub struct LtxChain<'a> {
    pub model: &'a Arc<CmfModel>,
    pub blocks: &'a [LtxBlock<'a>],
    pub video: LtxSide<'a>,
    pub audio: LtxSide<'a>,
}

/// Whether this backend runs an LTX-2.5 step as one resident chain.
pub fn ltx_chain_available() -> bool {
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => true,
        #[cfg(all(feature = "gpu", not(target_os = "macos")))]
        Backend::Wgpu => crate::gpu_wgpu::h3::ltx_available(),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// The blocks over both streams (`vx` `[n][dim]`, `ax` `[m][a_dim]`), in
/// place, with the streams on the card from the first block to the last.
/// `false`: nothing was written and the caller runs its per-op path.
#[allow(unused_variables)]
pub fn ltx_chain(job: &LtxChain<'_>, vx: &mut [f32], ax: &mut [f32]) -> bool {
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::ltx_chain(job, vx, ax),
        #[cfg(all(feature = "gpu", not(target_os = "macos")))]
        Backend::Wgpu => crate::gpu_wgpu::h3::ltx_chain(job, vx, ax),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// One stage of the LTX-2.5 video VAE's decode over a volume
/// `[c][f][h][w]`.
pub enum Vae3dStep<'a> {
    /// A 3x3x3 convolution with zero padding in space and replicated frames
    /// in time: `w` `[out_ch][in_ch * 27]`, `b` `[out_ch]`.
    Conv { w: &'a [f32], b: &'a [f32], in_ch: usize, out_ch: usize },
    /// The RMS over the channels at every position (`eps` under the root),
    /// then SiLU.
    NormSilu { eps: f32 },
    /// Keep the activation for a later `AddSaved`.
    Save,
    /// Add the kept activation.
    AddSaved,
    /// Depth to space over (frames, height, width), the channels laid out
    /// `(c p1 p2 p3)`; a frame stride of 2 leaves the first frame out.
    DepthToSpace { p: (usize, usize, usize) },
}

/// The stages over `x` `[c][f][h][w]` on the card: the result and its
/// `(c, f, h, w)`. `None`: the caller runs its host path.
#[allow(unused_variables)]
pub fn vae3d_chain(
    steps: &[Vae3dStep<'_>],
    x: &[f32],
    c: usize,
    f: usize,
    h: usize,
    w: usize,
) -> Option<(Vec<f32>, usize, usize, usize, usize)> {
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::ltx_vae_chain(steps, x, c, f, h, w),
        #[cfg(all(feature = "gpu", not(target_os = "macos")))]
        Backend::Wgpu => crate::gpu_wgpu::h3::ltx_vae_chain(steps, x, c, f, h, w),
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

/// One stage of a convolution chain over an activation `[c][h][w]`.
pub enum ConvStep<'a> {
    /// GroupNorm(32) with its affine weights, then SiLU, in place.
    GnSilu { w: &'a [f32], b: &'a [f32] },
    /// A `k`×`k` convolution `[out, in, k, k]` and its bias. `pad`: rows and
    /// columns of reflect padding on every side; `far`: one reflected row
    /// and column on the far side instead (a downsample's padding).
    Conv {
        w: &'a [f32],
        b: &'a [f32],
        out_ch: usize,
        in_ch: usize,
        k: usize,
        stride: usize,
        pad: usize,
        far: bool,
    },
    /// Keep the current activation as the residual branch's input.
    Save,
    /// Add the kept activation — through a 1×1 convolution (weight, bias)
    /// when the branch changes the channel count.
    AddSaved { via: Option<(&'a [f32], &'a [f32])> },
}

/// The stages over `x` `[c][h][w]` on the card; `([c'][h'][w'], c', h', w')`,
/// or None where the backend has no such chain (the caller runs its own).
#[allow(unused_variables)]
pub fn conv_chain(steps: &[ConvStep<'_>], x: &[f32], c: usize, h: usize, w: usize) -> Option<(Vec<f32>, usize, usize, usize)> {
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::h3_conv_chain(steps, x, c, h, w),
        #[cfg(all(feature = "gpu", not(target_os = "macos")))]
        Backend::Wgpu => crate::gpu_wgpu::h3_conv::conv_chain(steps, x, c, h, w),
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

/// A causal waveform coder's steps over each of `parts` (`[t][c]` rows,
/// windows of one signal) on the card, or None where the backend has no such
/// chain (the caller runs its own).
#[allow(unused_variables)]
pub fn dac_chain(ops: &[crate::qwen3_tts::DacOp<'_>], parts: &[&[f32]]) -> Option<Vec<Vec<f32>>> {
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::dac_chain(ops, parts),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::dac::dac_chain(ops, parts),
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

/// A SeedVR2 weight matrix `[rows][cols]` where it lies in the container. The
/// card keeps it as an f16 plane under `idx`; the bytes are read, and a
/// quantized tensor decoded, only when that plane is not there.
#[derive(Clone, Copy)]
pub struct SvMat<'a> {
    pub model: &'a std::sync::Arc<cortiq_core::CmfModel>,
    pub idx: usize,
    pub rows: usize,
    pub cols: usize,
}

impl<'a> SvMat<'a> {
    /// Whether both backends have a kernel that decodes the matrix.
    pub fn decodes_on_card(&self) -> bool {
        use cortiq_core::TensorDtype as T;
        matches!(self.model.tensors[self.idx].dtype, T::Q8Row | T::Q8_2f | T::Q4TiledP) && self.rows.is_multiple_of(16) && self.cols.is_multiple_of(32)
    }

    /// The plane row-major in f16: the container's own bytes, or the tensor
    /// decoded by the host.
    pub fn half(&self) -> Result<std::borrow::Cow<'a, [u8]>, String> {
        let e = &self.model.tensors[self.idx];
        let bytes = self.model.entry_bytes(e);
        let n = self.rows * self.cols;
        if e.dtype == cortiq_core::TensorDtype::F16 {
            return bytes.get(..n * 2).map(std::borrow::Cow::Borrowed).ok_or_else(|| format!("{}: a short tensor", e.name));
        }
        let threads = crate::pool::Pool::effective_threads().max(1);
        let w = crate::seedvr2::matrix_f32(self.model, self.idx, threads)?;
        if w.len() != n {
            return Err(format!("{}: {} values for {}x{}", e.name, w.len(), self.rows, self.cols));
        }
        let mut out = vec![0u8; n * 2];
        let per = n.div_ceil(threads).max(1 << 16);
        std::thread::scope(|s| {
            for (o, v) in out.chunks_mut(per * 2).zip(w.chunks(per)) {
                s.spawn(move || {
                    for (o, v) in o.chunks_exact_mut(2).zip(v) {
                        o.copy_from_slice(&cortiq_core::quant::f32_to_f16(*v).to_le_bytes());
                    }
                });
            }
        });
        Ok(std::borrow::Cow::Owned(out))
    }
}

/// One AdaSingle layer's modulation of a stream (`[dim]` each).
#[derive(Clone, Copy)]
pub struct SvMod<'a> {
    pub scale: &'a [f32],
    pub shift: &'a [f32],
    pub gate: &'a [f32],
}

/// One stream's (video, text or shared `all`) weights of a SeedVR2 block.
#[derive(Clone, Copy)]
pub struct SvStream<'a> {
    pub qkv: SvMat<'a>,
    pub qkv_b: Option<&'a [f32]>,
    pub out: SvMat<'a>,
    pub out_b: &'a [f32],
    /// Per-head q/k RMS norm weights (`[128]`).
    pub nq: &'a [f32],
    pub nk: &'a [f32],
    pub mlp_in: SvMat<'a>,
    pub mlp_in_b: Option<&'a [f32]>,
    pub mlp_gate: Option<SvMat<'a>>,
    pub mlp_out: SvMat<'a>,
    pub mlp_out_b: Option<&'a [f32]>,
    /// The modulation of `[attention, mlp]`.
    pub mods: [SvMod<'a>; 2],
}

/// One NaDiT block: the video stream and the text stream (`None`: shared).
#[derive(Clone, Copy)]
pub struct SvBlock<'a> {
    pub vid: SvStream<'a>,
    pub txt: Option<SvStream<'a>>,
    pub txt_skip_mlp: bool,
}

impl<'a> SvBlock<'a> {
    /// The block's weight matrices, of both streams.
    pub fn mats(&self) -> impl Iterator<Item = &SvMat<'a>> {
        std::iter::once(&self.vid)
            .chain(self.txt.as_ref())
            .flat_map(|s| [&s.qkv, &s.out, &s.mlp_in, &s.mlp_out].into_iter().chain(s.mlp_gate.as_ref()))
    }
}

/// The window plan of one layer kind, as the card reads it.
pub struct SvPlan<'a> {
    /// Video rows into the window-major attention buffer: `(dst, src)`.
    pub gv_dst: &'a [u32],
    pub gv_src: &'a [u32],
    /// Text rows into every window: `(dst, src)`.
    pub gt_dst: &'a [u32],
    pub gt_src: &'a [u32],
    /// Rotation tables in the original row order: cos/sin `[n_v][pairs]`.
    pub cos: &'a [f32],
    pub sin: &'a [f32],
    /// The text's rotation (`None`: the 7B, no text rotation).
    pub tcos: Option<&'a [f32]>,
    pub tsin: Option<&'a [f32]>,
    /// Per video row in the original order: its row in the attention output.
    pub av_src: &'a [u32],
    /// Window prefix sums over the attention rows (`n_win + 1` entries): the
    /// segment of window `w` is `cu[w]..cu[w + 1]`, its video rows first.
    pub cu: &'a [u32],
    /// Per window: its video token count.
    pub vid_len: &'a [u32],
    /// Rows of the attention buffer.
    pub cat_rows: usize,
}

/// The transformer stack over `x` `[n_v][dim]` and `t` `[n_t][dim]`, in place
/// on the card from the first block to the last. `false`: nothing was
/// written and the caller runs its host path.
pub struct SvDitJob<'a> {
    /// The container the weights came from (the card cache's validity).
    pub model: usize,
    pub dim: usize,
    pub heads: usize,
    pub pairs: usize,
    pub n_v: usize,
    pub n_t: usize,
    pub swiglu: bool,
    pub x: &'a mut [f32],
    pub t: &'a mut [f32],
    pub blocks: &'a [SvBlock<'a>],
    pub block_plan: &'a [usize],
    pub plans: &'a [SvPlan<'a>],
}

/// The SeedVR2 block stack on the card. `false`: not done, run the host path.
#[allow(unused_variables)]
pub fn sv_dit(job: &mut SvDitJob<'_>) -> bool {
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::seedvr2_dit(job),
        #[cfg(all(feature = "gpu", not(target_os = "macos")))]
        Backend::Wgpu => crate::gpu_wgpu::seedvr2::dit(job),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// One stage of a SeedVR2 VAE half over an activation `[c][h][w]`.
pub enum SvVaeOp<'a> {
    /// A 3x3 zero-padded convolution (stride 1) and its bias; `w` `[oc][ic][9]`.
    Conv { w: &'a [f32], b: &'a [f32], ic: usize, oc: usize },
    /// The downsampler: a 3x3 convolution at stride 2 with one zero row and
    /// column on the far side; `w` `[oc][ic][9]`.
    Down { w: &'a [f32], b: &'a [f32], ic: usize, oc: usize },
    /// A 1x1 convolution and its bias; `w` `[oc][ic]`.
    Point { w: &'a [f32], b: &'a [f32], ic: usize, oc: usize },
    /// GroupNorm(32, affine) then optional SiLU, in place.
    Gn { w: &'a [f32], b: &'a [f32], c: usize, silu: bool },
    /// Keep the activation for the resnet's add.
    Save,
    /// Add the kept activation, through a 1x1 convolution (and its bias) when
    /// the branch changes the channel count.
    Add { via: Option<(&'a [f32], &'a [f32])> },
    /// The mid-block attention: GN, q/k/v, one 512-wide head at 1/sqrt(512),
    /// the output projection and the residual, over `c` channels.
    Attn {
        gn_w: &'a [f32],
        gn_b: &'a [f32],
        q: (&'a [f32], &'a [f32]),
        k: (&'a [f32], &'a [f32]),
        v: (&'a [f32], &'a [f32]),
        o: (&'a [f32], &'a [f32]),
        c: usize,
    },
    /// The upsampler: 1x1 to `4c` channels with bias, then the 2x pixel shuffle.
    Upsample { w: &'a [f32], b: &'a [f32], c: usize },
}

/// A SeedVR2 VAE half over `x` `[c][h][w]` on the card: the result and its
/// `(c, h, w)`. `None`: the caller runs its host path.
#[allow(unused_variables)]
pub fn sv_vae(
    ops: &[SvVaeOp<'_>],
    model: usize,
    x: &[f32],
    c: usize,
    h: usize,
    w: usize,
) -> Option<(Vec<f32>, usize, usize, usize)> {
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::seedvr2_vae(ops, model, x, c, h, w),
        #[cfg(all(feature = "gpu", not(target_os = "macos")))]
        Backend::Wgpu => crate::gpu_wgpu::seedvr2::vae(ops, model, x, c, h, w),
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

/// Whether the backend has a SeedVR2 device path at all.
pub fn sv_available() -> bool {
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::seedvr2_available(),
        #[cfg(all(feature = "gpu", not(target_os = "macos")))]
        Backend::Wgpu => crate::gpu_wgpu::seedvr2::available(),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Drop the card-side SeedVR2 weight cache (a new model or run: its host
/// weights are keyed by addresses the old ones may have freed).
pub fn sv_release() {
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::seedvr2_release(),
        #[cfg(all(feature = "gpu", not(target_os = "macos")))]
        Backend::Wgpu => crate::gpu_wgpu::seedvr2::release(),
        #[allow(unreachable_patterns)]
        _ => {}
    }
}

/// Whether this backend runs a MiniMax-H3 stack as one resident chain.
pub fn h3_chain_available() -> bool {
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => true,
        #[cfg(all(feature = "gpu", not(target_os = "macos")))]
        Backend::Wgpu => crate::gpu_wgpu::h3::available(),
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::h3::available(),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// The stack over `h` `[n][hidden]`, in place, with the stream on the card
/// from the first block to the last. `false`: nothing was written and the
/// caller runs its per-op path.
#[allow(unused_variables)]
pub fn h3_chain(job: &H3Chain<'_>, h: &mut [f32]) -> bool {
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::h3_chain(job, h),
        // Metal's VSA kernels (an M4 within 0.55 % of the host reference)
        // are on; `CMF_H3_METAL_VSA=0` sends a sparse student's chain to the
        // per-op path (the host reference), never through the dense kernels.
        #[cfg(all(feature = "gpu", not(target_os = "macos")))]
        Backend::Wgpu => crate::gpu_wgpu::h3::chain(job, h),
        #[cfg(target_os = "macos")]
        Backend::Metal => (job.vsa.is_none() || std::env::var("CMF_H3_METAL_VSA").as_deref() != Ok("0")) && crate::gpu_metal::h3::chain(job, h),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// The whole attention half of a DiT block on the card: qkv GEMM,
/// attention, output projection. Only `proj` comes home.
#[allow(clippy::too_many_arguments)]
pub fn dit_qkv_attn_out(
    model: &Arc<CmfModel>,
    qkv_idx: usize,
    out_idx: usize,
    xn: &[f32],
    n: usize,
    hidden: usize,
    nh: usize,
    hd: usize,
    scale: f32,
    nr: (&[f32], &[f32], &[f32], f32),
    proj: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(all(feature = "gpu", not(target_os = "macos")))]
        Backend::Wgpu => crate::gpu_wgpu::dit_qkv_attn_out(
            model, qkv_idx, out_idx, xn, n, hidden, nh, hd, scale, nr, proj,
        ),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// The VAE decoder's attention half on the card. Only `proj` returns.
#[allow(clippy::too_many_arguments)]
pub fn vae_qkv_attn_out(
    model: &Arc<CmfModel>,
    qkv_idx: usize,
    out_idx: usize,
    xn: &[f32],
    n: usize,
    dim: usize,
    nh: usize,
    hd: usize,
    scale: f32,
    angles: &[f32],
    eps: f32,
    qkv_bias: &[f32],
    proj: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(all(feature = "gpu", not(target_os = "macos")))]
        Backend::Wgpu => crate::gpu_wgpu::vae_qkv_attn_out(
            model, qkv_idx, out_idx, xn, n, dim, nh, hd, scale, angles, eps, qkv_bias, proj,
        ),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn vae_attention_packed(
    qkv: &[f32],
    nh: usize,
    n: usize,
    hd: usize,
    scale: f32,
    angles: &[f32],
    eps: f32,
    out: &mut [f32],
) -> bool {
    vae_attention_packed_layout(qkv, nh, n, hd, scale, angles, eps, out, 1)
}

#[allow(clippy::too_many_arguments)]
pub fn vae_attention_packed_layout(
    qkv: &[f32],
    nh: usize,
    n: usize,
    hd: usize,
    scale: f32,
    angles: &[f32],
    eps: f32,
    out: &mut [f32],
    layout: u32,
) -> bool {
    match backend() {
        #[cfg(all(feature = "gpu", not(target_os = "macos")))]
        Backend::Wgpu => crate::gpu_wgpu::vae_attention_packed_layout(
            qkv, nh, n, hd, scale, angles, eps, out, layout,
        ),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn dit_split_only(
    qkv: &[f32],
    nh: usize,
    n: usize,
    hd: usize,
    layout: u32,
    norm: Option<(&[f32], f32)>,
    out_q: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(all(feature = "gpu", not(target_os = "macos")))]
        Backend::Wgpu => crate::gpu_wgpu::dit_split_only(qkv, nh, n, hd, layout, norm, out_q),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// The backend's f32 NT GEMM: `y[n×m] = x[n×k] · wᵀ[m×k]`. Tensor
/// cores where the card has them. Refuses under `CMF_BAKE_GPU=0` or
/// strict f32, and for jobs below n·k·m = 4M, where the round trip
/// costs more than the arithmetic saves.
/// `gemm_nt_f32` whose `w` is known to change every call (an
/// accumulation over fresh activations, not a weight): it skips the
/// resident ledger and its per-call fingerprint of the whole operand.
pub fn gemm_nt_f32_transient(
    x: &[f32],
    w: &[f32],
    y: &mut [f32],
    n: usize,
    k: usize,
    m: usize,
) -> bool {
    match backend() {
        #[cfg(all(feature = "gpu", not(target_os = "macos")))]
        Backend::Wgpu => crate::gpu_wgpu::gemm_nt_f32_transient(x, w, y, n, k, m),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// One pre-norm ViT block's f32 weights for [`vit_encode`]: LayerNorm 1,
/// fused qkv `[3d, d]`, proj `[d, d]`, LayerNorm 2, fc1 `[inter, d]`, fc2
/// `[d, inter]`, each with its bias.
pub struct VitLayer<'a> {
    pub ln1_w: &'a [f32],
    pub ln1_b: &'a [f32],
    pub qkv: &'a [f32],
    pub qkv_b: &'a [f32],
    pub proj: &'a [f32],
    pub proj_b: &'a [f32],
    pub ln2_w: &'a [f32],
    pub ln2_b: &'a [f32],
    pub fc1: &'a [f32],
    pub fc1_b: &'a [f32],
    pub fc2: &'a [f32],
    pub fc2_b: &'a [f32],
}

/// A vision tower's encoder stack for [`vit_encode`]. `cos`/`sin` are
/// `[n, head_dim]` per lane; `rope_halves` pairs lane j with j ± hd/2
/// (Qwen-VL), else with its neighbour (OneVision's interleaved form).
/// `key` identifies the tower for the device weight cache.
pub struct VitArgs<'a> {
    pub key: u64,
    pub layers: Vec<VitLayer<'a>>,
    pub n: usize,
    pub d: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub eps: f64,
    pub gelu_tanh: bool,
    /// CLIP's `x·σ(1.702·x)`; wins over `gelu_tanh`.
    pub quick_gelu: bool,
    pub rope_halves: bool,
    pub cos: &'a [f32],
    pub sin: &'a [f32],
    pub prof: bool,
}

/// One block's F32 weights for [`nemochonk_vit_forward`].
pub struct NcVitLayer<'a> {
    pub attn_norm: &'a [f32],
    pub ffn_norm: &'a [f32],
    pub wq: &'a [f32],
    pub wk: &'a [f32],
    pub wv: &'a [f32],
    pub wo: &'a [f32],
    pub w1: &'a [f32],
    pub w2: &'a [f32],
    pub w3: &'a [f32],
}

/// Pixtral ViT + patch merger + adapter arguments for [`nemochonk_vit_forward`].
pub struct NcVitArgs<'a> {
    pub key: u64,
    pub patch_conv: &'a [f32],
    pub ln_pre: &'a [f32],
    pub blocks: Vec<NcVitLayer<'a>>,
    pub pre_mm_norm: Option<&'a [f32]>,
    pub merging_layer: &'a [f32],
    pub adapter_in: &'a [f32],
    pub adapter_out: &'a [f32],
    pub patches: &'a [f32],
    pub cos: &'a [f32],
    pub sin: &'a [f32],
    pub h_p: usize,
    pub w_p: usize,
    pub hidden: usize,
    pub out_hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub merge: usize,
    pub eps: f64,
    pub gelu_tanh: bool,
}

/// Raw F16-mmap Pixtral ViT descriptor for zero-copy CUDA upload via [`nemochonk_vit_preload`].
pub struct NcVitRawLayer<'a> {
    pub attn_norm: &'a [f32],
    pub ffn_norm: &'a [f32],
    pub wq_f16: &'a [u8],
    pub wk_f16: &'a [u8],
    pub wv_f16: &'a [u8],
    pub wo_f16: &'a [u8],
    pub w1_f16: &'a [u8],
    pub w2_f16: &'a [u8],
    pub w3_f16: &'a [u8],
}

/// Raw F16-mmap Pixtral ViT weights for [`nemochonk_vit_preload`].
pub struct NcVitRawArgs<'a> {
    pub key: u64,
    pub patch_conv_f16: &'a [u8],
    pub ln_pre: &'a [f32],
    pub blocks: Vec<NcVitRawLayer<'a>>,
    pub pre_mm_norm: Option<&'a [f32]>,
    pub merging_layer_f16: &'a [u8],
    pub adapter_in_f16: &'a [u8],
    pub adapter_out_f16: &'a [u8],
    pub hidden: usize,
    pub out_hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub patch_in: usize,
    pub merge: usize,
    pub eps: f64,
    pub gelu_tanh: bool,
}

/// Preload raw F16 `.vision.cmf` mmap weights directly onto the CUDA card with highest free VRAM.
#[allow(unused_variables)]
pub fn nemochonk_vit_preload(a: &NcVitRawArgs<'_>) -> bool {
    if std::env::var("CMF_VIT_RESIDENT").as_deref() == Ok("0") {
        return false;
    }
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::nemochonk_vit_preload(a),
        _ => false,
    }
}

/// Room on a card for a picture, from the experts of a NemoChonk larger than its cards: `need` is the tower's key, its bytes
/// and the picture's patches, `None` once all pictures went through.
#[allow(unused_variables)]
pub(crate) fn nemochonk_picture_room(g: &crate::nemochonk::Globals, layers: &[crate::nemochonk::Layer], cfg: &crate::nemochonk::Cfg, need: Option<(u64, usize, usize)>) {
    #[cfg(feature = "cuda")]
    if backend() == Backend::Cuda && enabled_here() && std::env::var("CMF_VIT_RESIDENT").as_deref() != Ok("0") {
        crate::gpu_cuda::nemochonk_picture_room(g, layers, cfg, need);
    }
}

/// Run an already-preloaded resident CUDA Pixtral ViT pass by `key`. `None` = not resident / fallback.
#[allow(unused_variables)]
pub fn nemochonk_vit_run(
    key: u64,
    patches: &[f32],
    cos: &[f32],
    sin: &[f32],
    h_p: usize,
    w_p: usize,
) -> Option<Vec<f32>> {
    if std::env::var("CMF_VIT_RESIDENT").as_deref() == Ok("0") {
        return None;
    }
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::nemochonk_vit_run(key, patches, cos, sin, h_p, w_p),
        _ => None,
    }
}

/// Resident FP16 Tensor-Core Pixtral ViT forward pass on device. `None` = declined/fallback.
/// `CMF_VIT_RESIDENT=0` disables resident execution.
#[allow(unused_variables)]
pub fn nemochonk_vit_forward(a: &NcVitArgs<'_>) -> Option<Vec<f32>> {
    if std::env::var("CMF_VIT_RESIDENT").as_deref() == Ok("0") {
        return None;
    }
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::nemochonk_vit_forward(a),
        _ => None,
    }
}

/// A block of Muse Glimmer's tower as its sidecar stores it: f16 matrices (`[rows, cols]`, row by row), f32 norms and
/// biases. `full`: it attends over the whole picture, else inside its windows.
pub struct MuseVitLayer<'a> {
    pub ln1: [&'a [f32]; 2],
    pub qkv: &'a [u8],
    pub qkv_b: &'a [f32],
    pub proj: &'a [u8],
    pub proj_b: &'a [f32],
    pub ln2: [&'a [f32]; 2],
    pub fc1: &'a [u8],
    pub fc1_b: &'a [f32],
    pub fc2: &'a [u8],
    pub fc2_b: &'a [f32],
    pub full: bool,
}

/// Muse Glimmer's tower from its embedded patches to the text model's rows before their last norm ([`muse_vit`]).
pub struct MuseVitArgs<'a> {
    /// Whose weights these are: a tower kept on the card is found by it.
    pub key: u64,
    /// Leave the weights on the card after the picture.
    pub keep: bool,
    /// `[n, hidden]` in window order.
    pub x: &'a [f32],
    pub layers: Vec<MuseVitLayer<'a>>,
    /// Where each window starts, and `n`.
    pub bounds: &'a [usize],
    /// `[n, head_dim / 2]`, the rotary tables of the split halves.
    pub cos: &'a [f32],
    pub sin: &'a [f32],
    /// Each token's four patches.
    pub cells: &'a [u32],
    pub ln_post: [&'a [f32]; 2],
    /// The adapter's two matrices and the projection, f16: GELU after the first two, no biases.
    pub tail: [&'a [u8]; 3],
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub adapter: usize,
    pub text_hidden: usize,
    pub eps: f32,
    pub prof: bool,
}

/// The tower on the card: `[tokens, text_hidden]`; None = refused, the caller runs the host's path.
#[allow(unused_variables)]
pub fn muse_vit(a: &MuseVitArgs<'_>) -> Option<Vec<f32>> {
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::muse_vit::forward(a),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::muse_vit::forward(a),
        _ => None,
    }
}

/// One f32 product of that tower's host path, `y[n×m] = x[n×k] · wᵀ[m×k]`, on Apple's GPU; `false` elsewhere. Not through
/// [`vision_gemm_nt`]: CUDA keeps the matrices of that call by their address, and here one buffer holds block after block.
#[allow(unused_variables)]
pub fn muse_vit_gemm(x: &[f32], w: &[f32], y: &mut [f32], n: usize, k: usize, m: usize) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::egemma2::gemm_nt(x, w, y, n, k, m),
        _ => false,
    }
}

/// The encoder layers of a vision tower resident on the device, `x`
/// (`[n, d]`) in place. `false` = refused; the caller runs its per-op
/// path. `CMF_VIT_RESIDENT=0` declines.
#[allow(unused_variables)]
pub fn vit_encode(a: &VitArgs, x: &mut [f32]) -> bool {
    if std::env::var("CMF_VIT_RESIDENT").as_deref() == Ok("0") {
        return false;
    }
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::vit::encode(a, x),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::vit::encode(a, x),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::vit_encode(a, x),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// One dense linear projection (`w`: `[rows, cols]`, optional bias `[rows]`) for [`dsv41_vit_encode`].
pub struct Dsv41VitLinear<'a> {
    pub w: std::borrow::Cow<'a, [f32]>,
    pub b: Option<&'a [f32]>,
}

/// One pre-norm DeepSeek-V4.1 ViT block for [`dsv41_vit_encode`].
pub struct Dsv41VitBlock<'a> {
    pub norm1: &'a [f32],
    pub wqkv: Dsv41VitLinear<'a>,
    pub wo: Dsv41VitLinear<'a>,
    pub norm2: &'a [f32],
    pub w1: Dsv41VitLinear<'a>,
    pub w2: Dsv41VitLinear<'a>,
}

/// Complete DeepSeek-V4.1 vision tower + aligner weights for [`dsv41_vit_encode`].
pub struct Dsv41VitWeights<'a> {
    pub patch_embed: Dsv41VitLinear<'a>,
    pub blocks: Vec<Dsv41VitBlock<'a>>,
    pub norm: &'a [f32],
    pub aligner_w1: Dsv41VitLinear<'a>,
    pub aligner_w2: Dsv41VitLinear<'a>,
}

/// Complete DeepSeek-V4.1 vision tower + aligner inputs for [`dsv41_vit_encode`].
pub struct Dsv41VitArgs<'a> {
    pub key: u64,
    pub n_vit_h: usize,
    pub n_vit_w: usize,
    pub d: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub ratio: usize,
    pub text_dim: usize,
    pub eps: f32,
    pub patches: &'a [f32],
    pub cos: &'a [f32],
    pub sin: &'a [f32],
    pub weights: Option<Dsv41VitWeights<'a>>,
    pub prof: bool,
}

/// Whether the DeepSeek-V4.1 vision tower identified by `key` is already resident on the device.
#[allow(unused_variables)]
pub fn dsv41_vit_cached(key: u64) -> bool {
    if std::env::var("CMF_DSV41_VIT_CUDA").as_deref() == Ok("0") {
        return false;
    }
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::dsv41_vit_cached(key),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Encode a DeepSeek-V4.1 vision image on the device (`out`: `[out_h * out_w, text_dim]`).
/// Returns `false` when declined so the caller keeps the portable fallback.
#[allow(unused_variables)]
pub fn dsv41_vit_encode(a: &Dsv41VitArgs<'_>, out: &mut [f32]) -> bool {
    if std::env::var("CMF_DSV41_VIT_CUDA").as_deref() == Ok("0") {
        return false;
    }
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::dsv41_vit_encode(a, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// A weight of the GigaAM encoder as floats, for a device that keeps its
/// own copy: asked once a weight, when the device cache misses.
pub trait GaWeight: Sync {
    /// Fill `dst` (`[rows·cols]`, row-major) with the weight.
    fn fill(&self, dst: &mut [f32]);
}

/// One product of the GigaAM encoder for [`gigaam_encode`]:
/// `y[n, rows] = x[n, cols]·Wᵀ + bias`.
pub struct GaLin<'a> {
    pub rows: usize,
    pub cols: usize,
    pub weight: &'a dyn GaWeight,
    /// `[rows]`, or empty: no bias
    pub bias: &'a [f32],
}

/// A layer's convolution module: `inp` gives `[n, 2·dim]` (the stream, then
/// its gate); the stream goes through a depthwise convolution over time
/// (`taps` is `[kernel][dim]`, `(kernel − 1) / 2` zero frames on both sides,
/// `bias` `[dim]`) and gets the segment's mean times `mean_w` added; then
/// `out(silu((conv + mean)·σ(gate)))`.
pub struct GaConv<'a> {
    pub inp: GaLin<'a>,
    pub taps: &'a [f32],
    pub bias: &'a [f32],
    pub kernel: usize,
    pub mean_w: &'a [f32],
    pub out: GaLin<'a>,
}

/// One Zapformer layer over a stream `h` (`[n, dim]`), `r = h` kept aside:
/// `s = h + ff1_out(silu(ff1_in(h)))`;
/// `[q, k] = qk(rms(r, in_norm))`, `[v, gate_in, gate_out] = vg(s)`, each a
/// third or a half of the row, `heads` heads of `head_dim`; q and k rotated
/// by the frame's angles in neighbour pairs, `v ← v·σ(gate_in)`;
/// `s += attn_out(softmax(q·kᵀ/√head_dim)·v ⊙ σ(gate_out))` over the whole
/// segment; `s += conv(s)` and `s += ff2(s)` where present;
/// `h = rms(r + ¼·(s − r), norm)`, where
/// `rms(x, w) = x·rsqrt(mean(x²) + 1e-6)·w` a row.
pub struct GaLayer<'a> {
    pub ff1_in: GaLin<'a>,
    pub ff1_out: GaLin<'a>,
    pub in_norm: &'a [f32],
    pub qk: GaLin<'a>,
    pub vg: GaLin<'a>,
    pub attn_out: GaLin<'a>,
    pub conv: Option<GaConv<'a>>,
    pub ff2: Option<(GaLin<'a>, GaLin<'a>)>,
    pub norm: &'a [f32],
}

/// One stack: with `fold` 2 its rows are pairs of frames (`[⌈t/2⌉, 2·width]`,
/// an odd last frame paired with zeros), and the pairs are split back after
/// it. `h = proj(x)`, `bypass = residual_scales[0]·h`, `h ← input_scale·h`,
/// after layer i `bypass += residual_scales[i + 1]·h`, and the stack gives
/// `x + proj_t(bypass)`.
pub struct GaStack<'a> {
    pub fold: usize,
    pub dim: usize,
    pub heads: usize,
    pub proj: GaLin<'a>,
    pub proj_t: GaLin<'a>,
    pub residual_scales: &'a [f32],
    pub input_scale: f32,
    pub layers: Vec<GaLayer<'a>>,
}

/// The convolutional front end before the stacks, for
/// [`gigaam_encode_feats`]: three 3×3 convolutions over `[channel][frame][mel]`
/// (`conv[i]` = weight `[co][ci][3][3]`, bias, `co`) — the first with two
/// zero frames before the first and one zero bin on both sides, the other two
/// at stride 2 with one zero frame on both sides and no padding in
/// frequency — each followed by SiLU; a ConvNeXt block (`dw`: a depthwise
/// 3×3 padded like the first convolution, then `pw1`, SiLU, `pw2` over the
/// channels, added to its input); and `out` over each frame's
/// `[channel][bin]` values laid flat.
pub struct GaFront<'a> {
    pub n_mel: usize,
    pub conv: [(&'a [f32], &'a [f32], usize); 3],
    pub dw: (&'a [f32], &'a [f32]),
    pub pw1: GaLin<'a>,
    pub pw2: GaLin<'a>,
    pub out: GaLin<'a>,
}

/// The GigaAM encoder for [`gigaam_encode`]. `cos` / `sin` are
/// `[position][head_dim / 2]`; after the last stack every row is scaled by
/// `out_scale / √(mean(x²) + out_eps²)`. `key` names the model for the
/// device's weight cache.
pub struct GigaamArgs<'a> {
    pub key: u64,
    pub width: usize,
    pub head_dim: usize,
    pub stacks: Vec<GaStack<'a>>,
    pub cos: &'a [f32],
    pub sin: &'a [f32],
    pub out_scale: f32,
    pub out_eps: f32,
    pub prof: bool,
    /// the front end, for a device that runs it too ([`gigaam_encode_feats`])
    pub front: Option<GaFront<'a>>,
}

/// One layer of GigaAM's voice-activity Conformer for [`gigaam_vad`], over
/// rows `r` (`[n, dim]`); a norm is LayerNorm (weight, bias, eps 1e-5):
/// `r += ½·ff1(norm_ff1(r))` (linear, SiLU, linear);
/// `xn = norm_att(r)`, queries and keys from `q` / `k` of `xn` rotated by the
/// step's angles (lane j of a head with lane j + head_dim/2), values from `v`
/// of `xn` itself, attention inside a window, `r += o(context)`;
/// `u = pw1(norm_conv(r))` (`[n, 2·dim]`), `g = u[..dim]·σ(u[dim..])`, a
/// depthwise convolution over time inside the window (`taps` `[kernel][dim]`,
/// zeros outside), `r += pw2(silu(conv_norm(conv)))`;
/// `r += ½·ff2(norm_ff2(r))`; `r = norm_out(r)`.
pub struct GaVadLayer<'a> {
    pub norm_ff1: (&'a [f32], &'a [f32]),
    pub ff1: (GaLin<'a>, GaLin<'a>),
    pub norm_att: (&'a [f32], &'a [f32]),
    pub q: GaLin<'a>,
    pub k: GaLin<'a>,
    pub v: GaLin<'a>,
    pub o: GaLin<'a>,
    pub norm_conv: (&'a [f32], &'a [f32]),
    pub pw1: GaLin<'a>,
    pub taps: &'a [f32],
    pub dw_b: &'a [f32],
    pub conv_norm: (&'a [f32], &'a [f32]),
    pub pw2: GaLin<'a>,
    pub norm_ff2: (&'a [f32], &'a [f32]),
    pub ff2: (GaLin<'a>, GaLin<'a>),
    pub norm_out: (&'a [f32], &'a [f32]),
}

/// GigaAM's voice-activity model for [`gigaam_vad`]: two convolutions over
/// time (kernel 3, stride 2, one zero frame on both sides, ReLU; `pre[i]` =
/// weight `[out][3][in]`, bias, out, in), the layers, and `head` (one logit
/// a step). `cos` / `sin` are `[step][head_dim / 2]`.
pub struct GaVadArgs<'a> {
    pub key: u64,
    pub n_mel: usize,
    pub dim: usize,
    pub heads: usize,
    pub kernel: usize,
    pub pre: [(&'a [f32], &'a [f32], usize, usize); 2],
    pub layers: Vec<GaVadLayer<'a>>,
    pub head: GaLin<'a>,
    pub cos: &'a [f32],
    pub sin: &'a [f32],
}

/// The voice-activity logits of `windows` windows of `frames` mel frames
/// each, laid back to back in `feats` (`[windows·frames, n_mel]`); every
/// window is on its own. `out` receives `windows·steps` logits, `steps`
/// being `frames` halved twice (each time `(l − 1) / 2 + 1`). `false` =
/// declined: the caller runs the host model.
#[allow(unused_variables)]
pub fn gigaam_vad(a: &GaVadArgs, feats: &[f32], windows: usize, frames: usize, out: &mut [f32]) -> bool {
    if std::env::var("CMF_GIGAAM_RESIDENT").as_deref() == Ok("0") || std::env::var("CMF_GIGAAM_VAD_DEV").as_deref() == Ok("0") {
        return false;
    }
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::gigaam::vad(a, feats, windows, frames, out),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::gigaam_vad(a, feats, windows, frames, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// The front end and the encoder stacks of one segment on the device:
/// `feats` is `[frames, n_mel]` log-mel, `out` (`[⌈⌈frames/2⌉/2⌉, width]`)
/// receives the encoder output. `false` = declined (a backend without the
/// front end, or `a.front` unset): the caller runs the front end itself and
/// calls [`gigaam_encode`].
#[allow(unused_variables)]
pub fn gigaam_encode_feats(a: &GigaamArgs, feats: &[f32], frames: usize, out: &mut [f32]) -> bool {
    if a.front.is_none() || std::env::var("CMF_GIGAAM_RESIDENT").as_deref() == Ok("0") || std::env::var("CMF_GIGAAM_FRONT_DEV").as_deref() == Ok("0") {
        return false;
    }
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::gigaam::encode_feats(a, feats, frames, out),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::gigaam_encode_feats(a, feats, frames, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// The encoder of a TinyASR pack over the segments `mels` (log-mel,
/// `[frames, 80]` each) in the languages `langs`, everything on the device:
/// the output rows of the segments back to back. `None` = declined (no
/// device for it, or `CMF_TINYASR_DEV=0`): the caller runs its own path.
#[allow(unused_variables)]
pub(crate) fn tinyasr_encode(p: &crate::tinyasr::net::Program, mels: &[&[f32]], langs: &[usize]) -> Option<Vec<f32>> {
    if std::env::var("CMF_TINYASR_DEV").as_deref() == Ok("0") {
        return None;
    }
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::tinyasr::encode(p, mels, langs),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::tinyasr_encode(p, mels, langs),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::tinyasr::encode(p, mels, langs),
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

/// The GigaAM encoder stacks over one segment `x` (`[t, width]`) in place,
/// the activations on the device from the first stack to the output norm:
/// one upload, one readback. `false` = declined; the caller runs its own
/// path. `CMF_GIGAAM_RESIDENT=0` declines.
#[allow(unused_variables)]
pub fn gigaam_encode(a: &GigaamArgs, x: &mut [f32], t: usize) -> bool {
    if std::env::var("CMF_GIGAAM_RESIDENT").as_deref() == Ok("0") {
        return false;
    }
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::gigaam::encode(a, x, t),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::gigaam::encode(a, x, t),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::gigaam_encode(a, x, t),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// One SAM block for [`sam_encode`]. `rel` is `[2w−1, hd]` relative positions,
/// h then w (window blocks; the global ones take `SamArgs::rel_global`).
pub struct SamLayer<'a> {
    pub ln1_w: &'a [f32],
    pub ln1_b: &'a [f32],
    pub qkv: &'a [f32],
    pub qkv_b: &'a [f32],
    pub proj: &'a [f32],
    pub proj_b: &'a [f32],
    pub rel: &'a [f32],
    pub ln2_w: &'a [f32],
    pub ln2_b: &'a [f32],
    pub fc1: &'a [f32],
    pub fc1_b: &'a [f32],
    pub fc2: &'a [f32],
    pub fc2_b: &'a [f32],
    pub window: usize,
}

/// One conv of SAM's neck, weights `[co, k·k, ci]`.
pub struct SamConv<'a> {
    pub w: &'a [f32],
    pub ci: usize,
    pub co: usize,
    pub k: usize,
    pub stride: usize,
    pub pad: usize,
    /// A LayerNorm2d follows (its weight and bias in `SamArgs::norms`).
    pub norm: bool,
}

pub struct SamArgs<'a> {
    pub key: u64,
    pub layers: Vec<SamLayer<'a>>,
    pub convs: Vec<SamConv<'a>>,
    pub norms: Vec<&'a [f32]>,
    /// Per global block: `[2g−1, hd]` h then w, resized to this grid.
    pub rel_global: Vec<Vec<f32>>,
    pub g: usize,
    pub d: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub eps: f64,
}

/// SAM's blocks and neck on the device; `false` = refused.
#[allow(unused_variables)]
pub fn sam_encode(a: &SamArgs, x: &[f32], out: &mut Vec<f32>) -> bool {
    if std::env::var("CMF_VIT_RESIDENT").as_deref() == Ok("0") {
        return false;
    }
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::vit::sam_encode(a, x, out),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::vit::sam_encode(a, x, out),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::sam_encode(a, x, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// A Primal VAE encode or decode (`primal_vae::PvPlan`) resident on the
/// device: one upload, one command buffer, one readback. `false` =
/// refused; the caller runs the host steps.
pub fn primal_vae_run(
    key: u64,
    weights: &crate::primal_vae::PvWeights,
    plan: &crate::primal_vae::PvPlan,
    input: &[f32],
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::primal_vae::run(key, weights, plan, input, out),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::primal_vae::run(key, weights, plan, input, out),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::primal_vae_run(key, weights, plan, input, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// A vision tower's f32 NT GEMM, `y[n×m] = x[n×k] · wᵀ[m×k]`, on the
/// device: the encoders' f32 `eg_mm_nt` on Metal (Accelerate's sum order),
/// `gemm_nt_f32` on wgpu. `false` = refused (no device, a small job), the
/// caller runs the host GEMM.
pub fn vision_gemm_nt(x: &[f32], w: &[f32], y: &mut [f32], n: usize, k: usize, m: usize) -> bool {
    if n * k * m < (1 << 22) {
        return false;
    }
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::egemma2::gemm_nt(x, w, y, n, k, m),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::gemm_nt_f32(x, w, y, n, k, m),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::h3_gemm_nt(x, w, y, n, k, m),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// `y[n×m] = x[n×k] · wᵀ[m×k]`, all f32 from the host, on the device (the
/// audio decoder's convolutions as im2col panels). `false` = refused.
pub fn gemm_nt_f32(x: &[f32], w: &[f32], y: &mut [f32], n: usize, k: usize, m: usize) -> bool {
    match backend() {
        #[cfg(all(feature = "gpu", not(target_os = "macos")))]
        Backend::Wgpu => crate::gpu_wgpu::gemm_nt_f32(x, w, y, n, k, m),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::h3_gemm_nt(x, w, y, n, k, m),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Music-3's FFN chain resident on the device — two GEMMs and the GLU
/// between them with no host round trip. `false` = refused, host runs.
#[allow(clippy::too_many_arguments)]
pub fn music3_ffn(
    model: &std::sync::Arc<CmfModel>,
    idx_in: usize,
    idx_out: usize,
    h: &[f32],
    bias_in: &[f32],
    n: usize,
    hs: usize,
    inter: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(all(feature = "gpu", not(target_os = "macos")))]
        Backend::Wgpu => {
            crate::gpu_wgpu::music3_ffn(model, idx_in, idx_out, h, bias_in, n, hs, inter, out)
        }
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::h3_music3_ffn(model, idx_in, idx_out, h, bias_in, n, hs, inter, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// A routed FFN of one row on the card for a stack the host runs and routes
/// (GLM-5.3): the experts through card slots, the shared one resident (CUDA;
/// `false` elsewhere or refused, the caller runs the host's).
#[allow(clippy::too_many_arguments, unused_variables)]
pub fn moe_row(
    model: &Arc<CmfModel>,
    experts: &[(usize, usize, usize)],
    shared: Option<((usize, usize, usize), usize, f32)>,
    inter: usize,
    limit: f32,
    x: &[f32],
    picks: &[(usize, f32)],
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::moe_row(model, experts, shared, inter, limit, x, picks, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// GLM-5.3's native device state (four mHC streams, KDA rings, DSA caches):
/// this build runs the `glm5_next` stack on the host, so the device hooks
/// decline and the caller keeps the exact CPU path.
#[allow(clippy::too_many_arguments)]
pub fn glm_sequence_prepare(
    model_uid: u64,
    sequence_id: u64,
    layers: usize,
    hidden: usize,
    mhc_streams: usize,
    nh: usize,
    dk: usize,
    dv: usize,
    kk: usize,
    dsa_rank: usize,
    dsa_index: usize,
    dsa_topk: usize,
    dsa_kpool: usize,
) -> bool {
    let _ = (model_uid, sequence_id, layers, hidden, mhc_streams, nh, dk, dv, kk, dsa_rank, dsa_index, dsa_topk, dsa_kpool);
    false
}

/// Grow GLM's device DSA caches (`glm_sequence_prepare`): declines here.
pub fn glm_sequence_reserve(model_uid: u64, sequence_id: u64, positions: usize) -> bool {
    let _ = (model_uid, sequence_id, positions);
    false
}

/// Drop GLM's device state of a sequence (none in this build).
pub fn glm_sequence_abort(model_uid: u64, sequence_id: u64) {
    let _ = (model_uid, sequence_id);
}

/// A 1D convolution as a GEMM whose column matrix is expanded on the
/// device instead of being built, transposed and uploaded by the host.
/// `yt` comes back `[out_n x oc]`. `false` = refused, caller runs host.
#[allow(clippy::too_many_arguments)]
pub fn conv1d_gemm(
    x: &[f32],
    w: &[f32],
    ic: usize,
    oc: usize,
    n: usize,
    k: usize,
    pad: usize,
    dil: usize,
    out_n: usize,
    yt: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::conv1d_gemm(x, w, ic, oc, n, k, pad, dil, out_n, yt),
        #[cfg(all(feature = "gpu", not(target_os = "macos")))]
        Backend::Wgpu => crate::gpu_wgpu::conv1d_gemm(x, w, ic, oc, n, k, pad, dil, out_n, yt),
        #[cfg(feature = "cuda")]
        Backend::Cuda => {
            // Below a few million products the round trip loses to the host.
            out_n * ic * k * oc >= (1 << 22) && crate::gpu_cuda::h3_conv1d(x, w, ic, oc, n, k, pad, dil, out_n, yt)
        }
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// The convolution as a GEMM on the matrix units. `false` = refused.
#[allow(clippy::too_many_arguments)]
pub fn vae_conv2d_coop(
    w: &[f32],
    bias: Option<&[f32]>,
    x: &[f32],
    ic: usize,
    oc: usize,
    h: usize,
    wi: usize,
    k: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(all(feature = "gpu", not(target_os = "macos")))]
        Backend::Wgpu => crate::gpu_wgpu::vae_conv2d_coop(w, bias, x, ic, oc, h, wi, k, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

pub fn dit_attention_packed(
    qkv: &[f32],
    nh: usize,
    n: usize,
    hd: usize,
    scale: f32,
    // (rope angles, q norm weights, k norm weights, eps) when the device
    // should apply qk-norm and RoPE itself; None when the host already did.
    nr: Option<(&[f32], &[f32], &[f32], f32)>,
    out: &mut [f32],
) -> bool {
    match backend() {
        // wgpu carries the only implementation, and it is not
        // platform-specific: `CMF_GPU=wgpu` on macOS runs it over Metal
        // like anywhere else. It used to be compiled out here on macOS,
        // which made the call a silent `false` — and the caller's
        // `assert!` turned that refusal into a panic on every
        // `cortiq animate` this platform ever ran.
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::dit_attention_packed(qkv, nh, n, hd, scale, nr, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Whether `dit_attention_packed` has an implementation on the backend
/// that is actually selected.
///
/// The caller has to know BEFORE it skips the host qk-norm: deferring
/// the norm to a device that then refuses leaves q/k unnormalized with
/// no way back. Native Metal has no packed kernel, so on macOS this is
/// false unless `CMF_GPU=wgpu` picked the other backend.
pub fn dit_attention_packed_available() -> bool {
    #[allow(unreachable_patterns)]
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::dit_attention_packed_ready(),
        _ => false,
    }
}

pub fn dit_attention(
    qh: &[f32],
    kh: &[f32],
    vh: &[f32],
    nh: usize,
    nkv: usize,
    n: usize,
    hd: usize,
    scale: f32,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::dit_attention(qh, kh, vh, nh, nkv, n, hd, scale, out),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::dit_attention(qh, kh, vh, nh, nkv, n, hd, scale, out),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::h3_attention(qh, kh, vh, nh, nkv, n, hd, scale, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// GPTQ calibration: a zeroed `cols × cols` Hessian accumulator on the
/// device (wgpu only), or None — the caller keeps the host fold then.
pub fn gram_alloc(cols: usize) -> Option<u64> {
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::gram::alloc(cols);
    }
    let _ = cols;
    None
}

/// `H[id] += XᵀX` over `b` rows of `xs` (`[b·cols]`).
pub fn gram_add(id: u64, xs: &[f32], b: usize) -> bool {
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::gram::add(id, xs, b);
    }
    let _ = (id, xs, b);
    false
}

/// `H[id] += XᵀX` over `b` rows of a device-resident f32 buffer.
#[cfg(feature = "gpu")]
pub fn gram_add_dev(id: u64, x: &wgpu::Buffer, b: usize) -> bool {
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::gram::add_dev(id, x, b);
    }
    false
}

/// The accumulated Hessian as a full symmetric f64 matrix (frees it).
pub fn gram_take(id: u64) -> Option<Vec<f64>> {
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::gram::take(id);
    }
    let _ = id;
    None
}

/// GPTQ fold of the device Hessian `h_id` on the device: the upper Cholesky
/// factor of `(H + λ·mean(diag)·I)⁻¹` stays there under the returned id and
/// the Hessian is freed. None (no wgpu device, it does not fit, it does not
/// factor): the Hessian is left for `gram_take`.
pub fn gptq_fold_dev(h_id: u64, n: usize, lambda: f64) -> Option<u64> {
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::gptq_dev::fold(h_id, n, lambda);
    }
    let _ = (h_id, n, lambda);
    None
}

/// (dead channels, raw H diagonal, damping used) of a device fold.
pub fn gptq_fold_info(id: u64) -> Option<(Vec<bool>, Vec<f32>, f64)> {
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::gptq_dev::info(id);
    }
    let _ = id;
    None
}

/// A device fold's operator read back (n×n f32, upper).
pub fn gptq_fold_read(id: u64) -> Option<Vec<f32>> {
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::gptq_dev::read_u(id);
    }
    let _ = id;
    None
}

/// Free a device fold.
pub fn gptq_fold_free(id: u64) {
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        crate::gpu_wgpu::gptq_dev::free(id);
    }
    let _ = id;
}

/// The q4tp GPTQ sweep on the device (see `gpu_wgpu::gptq_dev::sweep_q4tp`).
#[allow(clippy::too_many_arguments)]
pub fn gptq_sweep_q4tp_dev(
    id: u64,
    w: &[f32],
    rows: usize,
    tab: &[f32],
    lost: &[f32],
    nib: &mut [u8],
    codes: &mut [u32],
) -> bool {
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::gptq_dev::sweep_q4tp(id, w, rows, tab, lost, nib, codes);
    }
    let _ = (id, w, rows, tab, lost, nib, codes);
    false
}

/// The q2tp GPTQ sweep ("placed" rule) on the device.
pub fn gptq_sweep_q2tp_dev(
    id: u64,
    w: &[f32],
    rows: usize,
    tab: &[f32],
    hw: &[f32],
    chunks: &mut [u8],
    codes: &mut [u32],
) -> bool {
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::gptq_dev::sweep_q2tp(id, w, rows, tab, hw, chunks, codes);
    }
    let _ = (id, w, rows, tab, hw, chunks, codes);
    false
}

/// A device Hessian read back as a full symmetric f64 matrix, left on the
/// device.
pub fn gram_read(id: u64) -> Option<Vec<f64>> {
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        return crate::gpu_wgpu::gram::read(id);
    }
    let _ = id;
    None
}

/// Free every device Hessian (an aborted calibration pass).
pub fn gram_clear() {
    #[cfg(feature = "gpu")]
    if backend() == Backend::Wgpu {
        crate::gpu_wgpu::gram::clear();
    }
}

/// Batched q4t GEMM on the device (imagegen DiT prefill shapes).
/// Metal: q4t_mul_mm decodes the mmap-resident tiles inside the
/// GEMM's K loop. wgpu (Vulkan/DX12 → NVIDIA/AMD/Intel/Adreno/Mali):
/// the register-blocked WGSL twin, weights cached in VRAM.
#[allow(unused_variables)]
pub fn q4tp_matmat(
    model: &Arc<CmfModel>,
    idx: usize,
    xs: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::q4tp_matmat(model, idx, xs, b, rows, cols, out),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::q4tp_matmat(model, idx, xs, b, rows, cols, out),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::h3_matmat(model, idx, xs, b, rows, cols, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// A stage of a staged pipeline over `model` is done (the prompt encoder
/// before the denoiser, the denoiser before the decoder): the device drops
/// what it cached of that model's weights, so the next stage starts from a
/// card that holds one component and not their sum.
#[allow(unused_variables)]
pub fn stage_done(model: &CmfModel) {
    match backend() {
        #[cfg(all(feature = "gpu", not(target_os = "macos")))]
        Backend::Wgpu => {
            crate::gpu_wgpu::h3::release();
            crate::gpu_wgpu::h3_conv::release();
            crate::gpu_wgpu::release_model_buffers(model)
        }
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::h3_release(),
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::h3::release(),
        #[allow(unreachable_patterns)]
        _ => {}
    }
}

/// A vision tower run beside a model that needs the card's memory back (Qwen4 on a card that cannot hold every
/// expert): the tower's resident weights and working buffers leave the card. Only CUDA keeps them apart.
pub fn vision_release() {
    #[cfg(feature = "cuda")]
    if matches!(backend(), Backend::Cuda) {
        crate::gpu_cuda::vision_release();
    }
}

/// The resident chain's stage times, when the backend keeps them.
pub fn h3_prof_report() -> Option<String> {
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::h3_prof_report(),
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

/// Ask the next whole-token or batch graph on this thread to keep the
/// residual stream after each of `layers` (absolute indices): a DFlash
/// drafter's context reads them. wgpu graphs only (the Metal graphs take
/// `tap` calls); an empty list disarms.
pub fn layer_taps_arm(layers: &[usize]) {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::layer_taps_arm(layers),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::layer_taps_arm(layers),
        #[allow(unreachable_patterns)]
        _ => {
            let _ = layers;
        }
    }
}

/// What the armed graph kept, `[slot][row][hidden]`; disarms. False when it
/// kept nothing (another backend, a span without every asked layer, a burst).
pub fn layer_taps_take(out: &mut Vec<f32>) -> bool {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::layer_taps_take(out),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::layer_taps_take(out),
        #[allow(unreachable_patterns)]
        _ => {
            let _ = out;
            false
        }
    }
}

/// Several four-bit GEMMs over the same rows (at most eight), `(directory
/// index, rows, cols, take)` each, in one submission on the narrow kernel:
/// `outs[i]` is `[b][take]`, the plane's first `take` rows (a head's shortlist
/// of the vocabulary; `take = rows` for all of it). Native Metal only: any
/// other backend declines and the caller runs them one by one.
pub fn q4tp_rows8_many(
    model: &Arc<CmfModel>,
    jobs: &[(usize, usize, usize, usize)],
    xs: &[f32],
    b: usize,
    outs: &mut [&mut [f32]],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => {
            let takes: Vec<usize> = jobs.iter().map(|j| j.3).collect();
            let jobs: Vec<crate::gpu_metal::MmJob> = jobs
                .iter()
                .map(|&(idx, rows, cols, _)| crate::gpu_metal::MmJob { idx, rows, cols })
                .collect();
            crate::gpu_metal::q4tp_n8_many(model, &jobs, Some(&takes), xs, b, outs)
        }
        #[allow(unreachable_patterns)]
        _ => {
            let _ = (model, jobs, xs, b, outs);
            false
        }
    }
}

/// `q4tp_ffn` over at most eight rows on the narrow kernel. Native Metal only.
#[allow(clippy::too_many_arguments)]
pub fn q4tp_rows8_ffn(
    model: &Arc<CmfModel>,
    w1: usize,
    w3: usize,
    w2: usize,
    xs: &[f32],
    b: usize,
    hidden: usize,
    inter: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::q4tp_n8_ffn(model, w1, w3, w2, xs, b, hidden, inter, out),
        #[allow(unreachable_patterns)]
        _ => {
            let _ = (model, w1, w3, w2, xs, b, hidden, inter, out);
            false
        }
    }
}

/// Several four-bit GEMMs over the same rows, `(directory index, rows, cols)`
/// each, in one submission (wgpu: narrow batches only). Where it declines the
/// caller runs them one by one.
pub fn q4tp_matmat_many(
    model: &Arc<CmfModel>,
    jobs: &[(usize, usize, usize)],
    xs: &[f32],
    b: usize,
    outs: &mut [&mut [f32]],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => {
            let jobs: Vec<crate::gpu_metal::MmJob> = jobs
                .iter()
                .map(|&(idx, rows, cols)| crate::gpu_metal::MmJob { idx, rows, cols })
                .collect();
            crate::gpu_metal::q4tp_matmat_many(model, &jobs, xs, b, outs)
        }
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::q4tp_matmat_many(model, jobs, xs, b, outs),
        #[allow(unreachable_patterns)]
        _ => {
            let _ = (model, jobs, xs, b, outs);
            false
        }
    }
}

/// The same over a two-bit weight plane. Native Metal uses the dedicated
/// q2tp tile; unsupported shapes return false and preserve the host fallback.
pub fn q2tp_matmat(
    model: &Arc<CmfModel>,
    idx: usize,
    xs: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::q2tp_matmat(model, idx, xs, b, rows, cols, out),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::q2tp_matmat(model, idx, xs, b, rows, cols, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Descriptor-aware q2tp GEMM. The affine center is selected only for a
/// validated q2tp_affine target; the raw dtype16 payload remains unchanged.
pub fn q2tp_affine_matmat(
    model: &Arc<CmfModel>,
    idx: usize,
    xs: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::q2tp_affine_matmat(model, idx, xs, b, rows, cols, out),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::q2tp_affine_matmat(model, idx, xs, b, rows, cols, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Binary low-rank (`blr`) product on the device: `out[b·rows] = xs[b·cols] ·
/// Wᵀ` through the two ±1 stages (V then U). `b = 1` is the decode GEMV.
/// False = not taken (no wgpu backend — Metal has no blr kernel yet — or a
/// shape outside the kernel's contract): the caller runs the CPU kernels.
pub fn blr_matmat(t: &crate::blr::BlrTensor, xs: &[f32], b: usize, out: &mut [f32]) -> bool {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::blr_matmat(t, xs, b, out),
        #[allow(unreachable_patterns)]
        _ => {
            let _ = (t, xs, b, out);
            false
        }
    }
}

/// `mxfp4` matvec on the device: the wgpu kernel (`gpu_wgpu::mxfp4`).
/// Native Metal has no mxfp4 kernel and answers false, as does any shape or
/// budget the device path refuses — the CPU kernels run then.
pub fn mxfp4_matvec(
    model: &Arc<CmfModel>,
    idx: usize,
    xs: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> bool {
    mxfp4_matmat(model, idx, xs, 1, rows, cols, out)
}

/// Batched `mxfp4` matvec on the device (`xs` `[b, cols]` → `out`
/// `[b, rows]`, up to eight tokens per workgroup). false = CPU fallback.
pub fn mxfp4_matmat(
    model: &Arc<CmfModel>,
    idx: usize,
    xs: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::mxfp4::matmat(model, idx, xs, b, rows, cols, out),
        #[allow(unreachable_patterns)]
        _ => {
            let _ = (model, idx, xs, b, rows, cols, out);
            false
        }
    }
}

/// Single-token q2tp matvec through the ordinary (center=1.5) WGSL kernel.
pub fn q2tp_matvec(
    model: &Arc<CmfModel>,
    idx: usize,
    xs: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::q2tp_matvec(model, idx, xs, rows, cols, out),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::q2tp_matvec(model, idx, xs, rows, cols, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Single-token q2tp matvec with the explicit affine center=1 descriptor
/// operator. This is kept separate from ordinary q2tp to make accidental
/// center changes impossible at a call site.
pub fn q2tp_affine_matvec(
    model: &Arc<CmfModel>,
    idx: usize,
    xs: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::q2tp_affine_matvec(model, idx, xs, rows, cols, out),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::q2tp_affine_matvec(model, idx, xs, rows, cols, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Single-token q4tp matvec on the device — the lm_head class. Through the
/// DEDICATED matvec kernel: the batched GEMM at b=1 measured 11.73 ms
/// against the host's 9.51 on the release head, so the route that was
/// supposed to save eleven milliseconds a token lost its own probe instead.
pub fn q4tp_matvec(
    model: &Arc<CmfModel>,
    idx: usize,
    xs: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::q4tp_matvec_for_test(model, idx, xs, rows, cols, out),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::q4tp_matvec(model, idx, xs, rows, cols, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Single-token q4_tiled matvec on the device — the lm_head class (a
/// q4t checkpoint's head is its biggest host matvec, exactly like the
/// q4tp twin above). wgpu holds q4t_mv pipelines only inside the graph
/// encoder — the standalone arm stays an honest refusal until a
/// discrete-GPU q4t model reaches the bench.
pub fn q4t_matvec(
    model: &Arc<CmfModel>,
    idx: usize,
    xs: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::q4t_matvec_for_test(model, idx, xs, rows, cols, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

pub fn q4t_matmat(
    model: &Arc<CmfModel>,
    idx: usize,
    xs: &[f32],
    b: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::q4t_matmat(model, idx, xs, b, rows, cols, out),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::q4t_matmat(model, idx, xs, b, rows, cols, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

// ── d1's one-pass `set` forward (`pipeline_masked`) ──────────────────────
// One LFM3 stack over a whole packed row on the device: the backends'
// `lfm_set` modules encode every layer in one submission.

/// A projection of the packed row: the tensor's directory index, rows and
/// columns (`[rows, cols]`, applied as x·Wᵀ).
pub type SetW = (usize, usize, usize);

pub enum SetMixer<'a> {
    Conv {
        in_proj: SetW,
        out_proj: SetW,
        /// `[hidden][kernel]`, tap `kernel-1` on the current position.
        taps: &'a [f32],
        kernel: usize,
    },
    Attn {
        wq: SetW,
        wk: SetW,
        wv: SetW,
        wo: SetW,
        q_norm: Option<&'a [f32]>,
        k_norm: Option<&'a [f32]>,
        /// The per-head sigmoid gate's f32 rows `[nh × hidden]`.
        head_gate: Option<&'a [f32]>,
        inv_freq: &'a [f32],
        rd: usize,
        nkv: usize,
        /// Sliding window (causal); None: d1's `set` mask.
        window: Option<usize>,
    },
}

pub struct SetLayer<'a> {
    pub input_norm: &'a [f32],
    pub post_norm: &'a [f32],
    pub mixer: SetMixer<'a>,
    pub attn_out_norm: Option<&'a [f32]>,
    pub ffn_out_norm: Option<&'a [f32]>,
    /// The SiLU FFN's gate, up and down.
    pub gate: SetW,
    pub up: SetW,
    pub down: SetW,
}

pub struct SetDims {
    pub hidden: usize,
    pub nh: usize,
    pub hd: usize,
    pub eps: f32,
    pub gemma: bool,
    pub scale: f32,
}

/// The vocabulary head over chosen rows of the set forward: the head's
/// projection and the row indices (d1's answer slots).
pub struct SetHead<'a> {
    pub w: SetW,
    pub rows: &'a [usize],
}

/// d1's `set` forward on the device: the final-normed hidden rows `[t,
/// hidden]` of the embedding rows `rows` and, with `head`, the logits
/// `[head.rows, vocab]` of its rows (empty without), or None when the
/// backend or a weight is outside the kernels (the host path answers).
#[allow(clippy::too_many_arguments, unused_variables)]
pub fn lfm_set_forward(
    model: &Arc<CmfModel>,
    layers: &[SetLayer],
    dims: &SetDims,
    final_norm: &[f32],
    rows: &[f32],
    t: usize,
    state: usize,
    group: &[i32],
    head: Option<&SetHead>,
) -> Option<(Vec<f32>, Vec<f32>)> {
    #[allow(unreachable_patterns)]
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::lfm_set::forward(
            model, layers, dims, final_norm, rows, t, state, group, head,
        ),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::lfm_set::forward(
            model, layers, dims, final_norm, rows, t, state, group, head,
        ),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::h3_lfm_set_forward(
            model, layers, dims, final_norm, rows, t, state, group, head,
        ),
        _ => None,
    }
}

// ── the LFM3-VL vision tower (`lfm3_vl`) ────────────────────────────────

/// The token mixer of a layer of [`Lfm3VisArgs`], every projection f16 in the
/// file.
pub enum Lfm3VisMixer<'a> {
    /// `[b, c, x] = in_proj(h)`; `out_proj(c ⊙ conv(b ⊙ x))`, the depthwise
    /// `kernel × kernel` convolution over the frame's patch grid with zero
    /// padding, `taps` `[channel][ky][kx]`.
    Conv { in_proj: SetW, taps: &'a [f32], out_proj: SetW },
    /// Bidirectional GQA over a frame's patches: q and k RMS-normed per head
    /// and rotated (lane j with j ± head_dim/2), scores scaled by
    /// `head_dim^-½`.
    Attn { q: SetW, k: SetW, v: SetW, o: SetW, q_norm: &'a [f32], k_norm: &'a [f32] },
}

/// A pre-norm layer: `h += mixer(rms(h))`, `h += w2(silu(w1(x)) ⊙ w3(x))`
/// with `x = rms(h)`.
pub struct Lfm3VisLayer<'a> {
    pub op_norm: &'a [f32],
    pub ffn_norm: &'a [f32],
    pub mixer: Lfm3VisMixer<'a>,
    pub w1: SetW,
    pub w3: SetW,
    pub w2: SetW,
}

/// The LFM3-VL tower with its patch embedding and projector for
/// [`lfm3_vis_encode`]. Rows are in merge-block order (`merge × merge`
/// patches of a block are consecutive).
pub struct Lfm3VisArgs<'a> {
    pub model: &'a Arc<CmfModel>,
    /// `rms(patchifier(patches))·emb_norm`
    pub patchifier: SetW,
    pub emb_norm: &'a [f32],
    pub layers: Vec<Lfm3VisLayer<'a>>,
    /// The projector: LayerNorm a row, `merge²` rows joined, `l1`, exact
    /// GELU, `l2`.
    pub ln_w: &'a [f32],
    pub ln_b: &'a [f32],
    pub l1: SetW,
    pub l1_b: &'a [f32],
    pub l2: SetW,
    pub l2_b: &'a [f32],
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub kernel: usize,
    pub merge: usize,
    pub norm_eps: f32,
    pub ln_eps: f32,
    /// Frames, and the patch grid's height and width.
    pub grid: (usize, usize, usize),
    /// One frame's angles, `[height·width][head_dim / 2]`.
    pub cos: &'a [f32],
    pub sin: &'a [f32],
    pub prof: bool,
}

impl Lfm3VisArgs<'_> {
    /// Whether the shapes are the ones the tower's equations need, so a
    /// backend only checks its own kernels' limits.
    pub fn consistent(&self, patches: &[f32], out: &[f32]) -> bool {
        let (t, h, w) = self.grid;
        let (l, n) = (h * w, t * h * w);
        let (d, hd) = (self.hidden, self.head_dim);
        let (qd, kvd) = (self.heads * hd, self.kv_heads * hd);
        let is = |m: SetW, rows: usize, cols: usize| m.1 == rows && m.2 == cols;
        let m2 = self.merge * self.merge;
        n > 0
            && self.merge > 0
            && h % self.merge == 0
            && w % self.merge == 0
            && self.kv_heads > 0
            && self.heads % self.kv_heads == 0
            && self.kernel % 2 == 1
            && patches.len() == n * self.patchifier.2
            && out.len() == n / m2 * self.l2.1
            && self.cos.len() == l * hd / 2
            && self.sin.len() == l * hd / 2
            && [self.emb_norm, self.ln_w, self.ln_b].iter().all(|v| v.len() == d)
            && is(self.patchifier, d, self.patchifier.2)
            && self.l1.2 == d * m2
            && self.l1_b.len() == self.l1.1
            && self.l2.2 == self.l1.1
            && self.l2_b.len() == self.l2.1
            && self.layers.iter().all(|y| {
                y.op_norm.len() == d
                    && y.ffn_norm.len() == d
                    && is(y.w1, self.inter, d)
                    && is(y.w3, self.inter, d)
                    && is(y.w2, d, self.inter)
                    && match &y.mixer {
                        Lfm3VisMixer::Conv { in_proj, taps, out_proj } => {
                            is(*in_proj, 3 * d, d) && is(*out_proj, d, d) && taps.len() == d * self.kernel * self.kernel
                        }
                        Lfm3VisMixer::Attn { q, k, v, o, q_norm, k_norm } => {
                            is(*q, qd, d)
                                && is(*k, kvd, d)
                                && is(*v, kvd, d)
                                && is(*o, d, qd)
                                && q_norm.len() == hd
                                && k_norm.len() == hd
                        }
                    }
            })
    }
}

/// The LFM3-VL tower over `patches` (`[patches, patch_dim]`) on the device,
/// one upload and one readback: `out` (`[patches / merge², text_hidden]`)
/// receives the projector's rows. The arithmetic is f32 (the file's f16
/// weights widen exactly). `false` = declined; the caller runs the host path.
#[allow(unused_variables)]
pub fn lfm3_vis_encode(a: &Lfm3VisArgs, patches: &[f32], out: &mut [f32]) -> bool {
    if !a.consistent(patches, out) {
        return false;
    }
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::lfm_vis::encode(a, patches, out),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::lfm_vis::encode(a, patches, out),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::lfm3_vis_encode(a, patches, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Whole-block token-graph types re-exported from the Metal backend.
#[cfg(target_os = "macos")]
pub use crate::gpu_metal::{
    AttnDeviceParams, AttnGpuLayer, GdnGpuCfg, GdnGpuLayer, GpuFlintMoe, GpuMoe, GraphDims,
    MetalFfn, O1AttnParams, SconvGpuLayer, TokenGraph, kv_mirror_drop, kv_mirror_read_last,
    kv_mirror_take_imp,
};

/// A BLOCK of consecutive q1 GDN layers in one submission (Metal only).
#[cfg(target_os = "macos")]
pub fn gdn_block(
    model: &Arc<CmfModel>,
    layers: &[GdnGpuLayer],
    states: &mut [&mut [f32]],
    cfg: &GdnGpuCfg,
    h: &mut [f32],
) -> bool {
    match backend() {
        Backend::Metal => crate::gpu_metal::gdn_block(model, layers, states, cfg, h),
        _ => false,
    }
}

/// A layer's MoE-FFN in one submission (amortizing the dispatch cost).
#[allow(unused_variables)]
pub fn moe_block(model: &Arc<CmfModel>, jobs: &[MoeJob], out: &mut [f32]) -> bool {
    match backend() {
        // Each backend validates its own complete activation contract.  In
        // particular Metal admits M3 code 3 only through its dedicated OAI
        // kernels and rejects every mixed/nearby variant; filtering here
        // would make that safe path unreachable.
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::moe_block(model, jobs, out),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::moe_block(model, jobs, out),
        Backend::None => false,
        #[cfg(feature = "cuda")]
        Backend::Cuda => false,
    }
}

/// Independent matvecs of one input in a single submission (GDN projections).
#[allow(unused_variables)]
pub fn matvec_batch(model: &Arc<CmfModel>, jobs: &[BatchJob], out: &mut [&mut [f32]]) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::matvec_batch(model, jobs, out),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::matvec_batch(model, jobs, out),
        Backend::None => false,
        #[cfg(feature = "cuda")]
        Backend::Cuda => false,
    }
}

// ── Whole-token wgpu graph race (generation granularity) ─────────────
// On integrated/mobile adapters the graph is neither trusted nor banned
// a priori — it RACES the normal path: generations alternate arms (the
// normal path first — known-good UX — then the graph), per-token wall
// times accumulate per arm, and once both arms have enough steady
// samples the faster one wins for the process. Arm switches happen ONLY
// at generation boundaries (`kv_cache.clear()` resets state), so the
// device KV mirror and the CPU cache never diverge mid-sequence. The
// single exception is the first-token bail: the very first decode token
// of a graph generation may be discarded and recomputed on the CPU
// path (the prompt KV is CPU-owned at that point, so this is safe) —
// a tiled mobile GPU that drains its pipeline at every barrier turns
// the ~300-dispatch graph into seconds per token (field report: 0.2
// tok/s vs 15 on the CPU), and one token is all it takes to see that.
static GRAPH_RACE_STATE: AtomicU8 = AtomicU8::new(0); // 0 racing, 1 graph won, 2 normal won
static GRAPH_RACE_FLIP: AtomicU32 = AtomicU32::new(0);
static GRAPH_RACE_ARM_GRAPH: AtomicU8 = AtomicU8::new(0); // this generation's arm
static GRAPH_RACE_TOK: AtomicU32 = AtomicU32::new(0); // token index within the generation
static GRAPH_NS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)]; // [normal, graph]
static GRAPH_N: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];

/// Steady per-token samples per arm before the race decides.
const GRAPH_RACE_SAMPLES: u32 = 4;

// A graph that cannot be built for THIS model will never build: the
// refusal is a property of the weights, not of the moment. Retrying it
// per token is not free — the builder walks every layer and asks each
// tensor for a graph view before giving up at layer 0 — and on an
// Adreno 642L that retry cost 3x: forcing the graph on a model it
// refuses measured 0.3 tok/s against 0.905 for the per-op path it falls
// back to. Remembered once, the fallback runs at its own speed.
//
// The verdict is kept PER PIPELINE (`Pipeline::graph_refused` /
// `mark_graph_refused`), not in a process-wide flag: several pipelines
// of one file share a process in `serve` (backbone slots + skill lanes
// loaded mid-traffic), and a refusal in one lane — or the reset a new
// lane used to issue — must not move another lane's running sequence
// between the device and the host (R4/NF-2). Callers must NOT report
// transient refusals (an unsealed o1 state during prefill, a softcap).

/// Called at every generation start (fresh KV). Applies a pending
/// verdict and picks this generation's arm while racing.
/// A generation has ended: keep whatever the driver compiled during it
/// (`pipeline_cache_flush_if_grown`). No-op off wgpu and when nothing is new.
pub fn generation_end() {
    #[cfg(feature = "gpu")]
    if matches!(backend(), Backend::Wgpu) {
        crate::gpu_wgpu::pipeline_cache_flush_if_grown();
    }
}

pub fn graph_race_begin_generation() {
    // One generation has now compiled whatever this model needs; keep it
    // for the next process. Once per run: the blob does not grow after
    // the pipelines exist, and the write is megabytes against the ~200 s
    // of compiling it saves on the device that needed this.
    #[cfg(feature = "gpu")]
    {
        // Save once, at the start of the SECOND generation: the first
        // has dispatched, so there is something to keep, and nothing is
        // saved before any work (the driver compiles at first use, not
        // at pipeline creation — the context comes up in 1.5 s while the
        // compiling costs minutes).
        //
        // Flushing again on 4, 8, 16 … was tried on the theory that a
        // chat turn compiles shapes the first one did not. It buys
        // nothing: a fresh app process still spent 49.0 s, then 58.7,
        // then 61.3 on its first answer with the backoff in place. One
        // flush it is.
        static FLUSHED: std::sync::Once = std::sync::Once::new();
        static FIRST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
        if FIRST.swap(false, Ordering::Relaxed) {
            // Nothing dispatched yet.
        } else {
            FLUSHED.call_once(crate::gpu_wgpu::pipeline_cache_flush);
        }
    }
    GRAPH_RACE_TOK.store(0, Ordering::Relaxed);
    if GRAPH_RACE_STATE.load(Ordering::Relaxed) != 0 {
        return;
    }
    let (gn, cn) = (
        GRAPH_N[1].load(Ordering::Relaxed),
        GRAPH_N[0].load(Ordering::Relaxed),
    );
    if gn >= GRAPH_RACE_SAMPLES && cn >= GRAPH_RACE_SAMPLES {
        let g_avg = GRAPH_NS[1].load(Ordering::Relaxed) / gn as u64;
        let c_avg = GRAPH_NS[0].load(Ordering::Relaxed) / cn as u64;
        let verdict = if g_avg < c_avg { 1 } else { 2 };
        GRAPH_RACE_STATE.store(verdict, Ordering::Relaxed);
        tracing::info!(
            "wgpu graph race: graph {:.2} ms/tok vs normal {:.2} ms/tok -> {}",
            g_avg as f64 / 1e6,
            c_avg as f64 / 1e6,
            if verdict == 1 { "graph" } else { "normal path" }
        );
        return;
    }
    let flip = GRAPH_RACE_FLIP.fetch_add(1, Ordering::Relaxed);
    GRAPH_RACE_ARM_GRAPH.store((flip % 2 == 1) as u8, Ordering::Relaxed);
}

/// Should this decode token try the graph? `trusted` (discrete adapter,
/// explicit env, or a GDN hybrid whose state lives on the device) skips
/// the race entirely.
pub fn graph_race_use_graph(trusted: bool) -> bool {
    if trusted {
        return true;
    }
    match GRAPH_RACE_STATE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => GRAPH_RACE_ARM_GRAPH.load(Ordering::Relaxed) == 1,
    }
}

/// First decode token of a racing graph generation: hopeless already?
/// (>4x the normal path's per-token average AND over a second.) Settles
/// the race immediately; the caller discards the graph result and
/// recomputes this token on the normal path.
pub fn graph_race_first_token_hopeless(dur: std::time::Duration) -> bool {
    if GRAPH_RACE_STATE.load(Ordering::Relaxed) != 0 {
        return false;
    }
    let first = GRAPH_RACE_TOK.load(Ordering::Relaxed) == 0;
    let cn = GRAPH_N[0].load(Ordering::Relaxed);
    if !first || cn == 0 {
        return false;
    }
    let c_avg = GRAPH_NS[0].load(Ordering::Relaxed) / cn as u64;
    let ns = dur.as_nanos() as u64;
    if ns > 1_000_000_000 && ns > 4 * c_avg {
        GRAPH_RACE_STATE.store(2, Ordering::Relaxed);
        tracing::info!(
            "wgpu graph race: first graph token {:.0} ms vs normal {:.2} ms/tok — hopeless, normal path wins",
            ns as f64 / 1e6,
            c_avg as f64 / 1e6
        );
        return true;
    }
    false
}

/// Record one decode-token wall time for the racing arm. The first
/// token of each generation is discarded (KV-mirror upload / cold
/// caches on the graph arm; cold mmap on the normal arm).
pub fn graph_race_record(used_graph: bool, dur: std::time::Duration) {
    if GRAPH_RACE_STATE.load(Ordering::Relaxed) != 0 {
        return;
    }
    let tok = GRAPH_RACE_TOK.fetch_add(1, Ordering::Relaxed);
    if tok == 0 {
        return;
    }
    let i = used_graph as usize;
    GRAPH_NS[i].fetch_add(dur.as_nanos() as u64, Ordering::Relaxed);
    GRAPH_N[i].fetch_add(1, Ordering::Relaxed);
}

/// Bounded-cost content fingerprint for the backends' pointer-keyed device
/// caches: FNV over the whole slice up to 4 KiB, over 64 spread 64-byte
/// windows (plus the length) above. An address-keyed hit must also prove
/// the bytes are still the ones it uploaded — the allocator reuses heap
/// and mmap addresses freely, so a reloaded model or a re-dequantized
/// layer lands where the old bytes were — and sampling keeps that proof at
/// ~a microsecond even for a 126 MB matrix. Real replacements (another
/// model's tensor, an Adam-updated master) differ densely, so a 4 KiB
/// spread cannot miss them.
pub(crate) fn fp_bytes(data: &[u8]) -> u64 {
    #[inline]
    fn fnv(mut h: u64, bytes: &[u8]) -> u64 {
        let (chunks, tail) = bytes.split_at(bytes.len() & !7);
        for c in chunks.chunks_exact(8) {
            h ^= u64::from_le_bytes(c.try_into().unwrap());
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        for &b in tail {
            h ^= b as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        h
    }
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (data.len() as u64);
    if data.len() <= 4096 {
        return fnv(h, data);
    }
    let step = (data.len() - 64) / 63;
    for i in 0..64 {
        h = fnv(h, &data[i * step..i * step + 64]);
    }
    h
}

/// `fp_bytes` over an f32 slice without a bytemuck dependency (the Metal
/// backend builds with no GPU feature flags).
pub(crate) fn fp_f32(data: &[f32]) -> u64 {
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    fp_bytes(bytes)
}

#[cfg(test)]
mod fp_tests {
    use super::fp_bytes;

    /// The pointer-keyed caches survive on `fp_bytes` telling two different
    /// tensors apart at a reused address. Its sampling must therefore see a
    /// change ANYWHERE — head, tail, and the stretches between windows are
    /// the places a cheaper hash would go blind.
    #[test]
    fn fp_bytes_sees_a_change_anywhere_in_a_sampled_slice() {
        let n = 1 << 20; // 1 MiB — far above the 4 KiB full-hash threshold
        let base: Vec<u8> = (0..n).map(|i| (i * 31 + 7) as u8).collect();
        let h0 = fp_bytes(&base);
        assert_eq!(h0, fp_bytes(&base), "fingerprint must be deterministic");
        // A DENSE change (every requantized/redequantized tensor is one)
        // must flip the fingerprint no matter how the windows fall.
        let mut dense = base.clone();
        for b in dense.iter_mut() {
            *b = b.wrapping_add(1);
        }
        assert_ne!(
            h0,
            fp_bytes(&dense),
            "a fully different tensor slipped through"
        );
        // Length participates: the same prefix at a shorter length is a
        // different key AND a different fingerprint.
        assert_ne!(h0, fp_bytes(&base[..n - 64]));
        // Below the threshold the hash is exact: a single flipped byte in
        // a norm-sized vector must be seen.
        let mut small = vec![3u8; 4096];
        let hs = fp_bytes(&small);
        small[2048] ^= 1;
        assert_ne!(hs, fp_bytes(&small), "full hash missed a one-byte change");
        // And the sampled windows land within bounds on awkward sizes.
        for n in [4097usize, 5000, 64 * 64, 1 << 16] {
            let v = vec![9u8; n];
            let _ = fp_bytes(&v); // must not panic on window math
        }
    }
}

/// Hand the card back after a bake: drop its resident weights, planes and
/// pools so the ordinary engine (the runtime gate, a serve that follows)
/// starts from a clean budget. No-op off the wgpu backend.
pub fn bake_release() {
    #[cfg(feature = "gpu")]
    crate::gpu_wgpu::bake_release();
}

/// Strict-f32 for the bake's GEMMs (phase A mask training): the mask
/// selects neurons by a gradient signal, and f16 operand rounding on
/// that signal closes the wrong ones. No-op off the wgpu backend.
pub fn bake_precision_strict(on: bool) {
    #[cfg(feature = "gpu")]
    crate::gpu_wgpu::bake_precision_strict(on);
    #[cfg(not(feature = "gpu"))]
    let _ = on;
}

/// CMF_GRAPH_HOSTPROF=1: how a graph token's wall splits between the
/// host encoding the command stream and the tail the GPU still owes
/// after encode. Fifteen GPU-side suspects measured null while the
/// bench counted 17.7k allocations a token — this is the instrument
/// that says whether the thief was on the host all along.
pub fn hostprof_encode_done(t0: std::time::Instant) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static ENC: AtomicU64 = AtomicU64::new(0);
    static N: AtomicU64 = AtomicU64::new(0);
    if std::env::var("CMF_GRAPH_HOSTPROF").as_deref() != Ok("1") {
        return;
    }
    ENC.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n % 100 == 0 {
        eprintln!(
            "hostprof: encode {:.2} ms/token over {n} tokens",
            ENC.load(Ordering::Relaxed) as f64 / n as f64 / 1e6
        );
    }
}

pub fn hostprof_total(t0: std::time::Instant) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static TOT: AtomicU64 = AtomicU64::new(0);
    static N: AtomicU64 = AtomicU64::new(0);
    if std::env::var("CMF_GRAPH_HOSTPROF").as_deref() != Ok("1") {
        return;
    }
    TOT.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n % 100 == 0 {
        eprintln!(
            "hostprof: total {:.2} ms/token over {n} tokens",
            TOT.load(Ordering::Relaxed) as f64 / n as f64 / 1e6
        );
    }
}

/// Per-stage host-encode accumulator for the Metal token loop
/// (CMF_GRAPH_HOSTPROF=1). Stage 0 = GDN-run encode; everything else
/// falls out by subtraction from hostprof's encode total.
pub fn stageprof(stage: u32, dt: std::time::Duration) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NS: [AtomicU64; 4] = [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ];
    static N: AtomicU64 = AtomicU64::new(0);
    if std::env::var("CMF_GRAPH_HOSTPROF").as_deref() != Ok("1") {
        return;
    }
    NS[stage as usize % 4].fetch_add(dt.as_nanos() as u64, Ordering::Relaxed);
    if stage == 1 {
        let n = N.fetch_add(1, Ordering::Relaxed) + 1;
        if n % 200 == 0 {
            eprintln!(
                "stageprof: planning {:.2} ms/tok | gdn-item {:.2} ms/tok | attn-item {:.2} ms/tok ({n} tok)",
                NS[1].load(Ordering::Relaxed) as f64 / n as f64 / 1e6,
                NS[2].load(Ordering::Relaxed) as f64 / n as f64 / 1e6,
                NS[3].load(Ordering::Relaxed) as f64 / n as f64 / 1e6
            );
        }
    }
}

/// Active weight bytes dispatched so far (Metal decode path); 0 where
/// the backend does not count. The honest floor's numerator.
pub fn weight_bytes_dispatched() -> u64 {
    let mut total = 0u64;
    #[cfg(target_os = "macos")]
    {
        total += crate::gpu_metal::WEIGHT_BYTES.load(std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(feature = "gpu")]
    {
        total += crate::gpu_wgpu::WEIGHT_BYTES.load(std::sync::atomic::Ordering::Relaxed);
    }
    total
}

/// The per-stage split of `weight_bytes_dispatched`:
/// [misc, dense-ffn, moe, attn, gdn, head].
pub fn weight_bytes_by() -> [u64; 6] {
    #[cfg(target_os = "macos")]
    {
        let mut o = [0u64; 6];
        for (i, a) in crate::gpu_metal::WEIGHT_BYTES_BY.iter().enumerate() {
            o[i] = a.load(std::sync::atomic::Ordering::Relaxed);
        }
        return o;
    }
    #[allow(unreachable_code)]
    [0; 6]
}

#[cfg(test)]
mod f16_guard_tests {
    use super::*;

    /// The f16 guard's maximum: the largest magnitude through the lanes and
    /// the remainder, +inf for an inf or a NaN anywhere.
    #[test]
    fn abs_max_or_inf_is_the_magnitude_maximum() {
        let mut xs: Vec<f32> = (0..37).map(|i| (i as f32 - 18.0) * 0.5).collect();
        assert_eq!(abs_max_or_inf(&xs), 9.0);
        xs[36] = -70000.0; // the remainder
        assert_eq!(abs_max_or_inf(&xs), 70000.0);
        xs[3] = f32::NAN; // a lane
        assert_eq!(abs_max_or_inf(&xs), f32::INFINITY);
        xs[3] = 0.0;
        xs[35] = f32::NEG_INFINITY;
        assert_eq!(abs_max_or_inf(&xs), f32::INFINITY);
        assert_eq!(abs_max_or_inf(&[]), 0.0);
        assert_eq!(abs_max_or_inf(&[-0.0, -1e-30]), 1e-30);
    }
}

#[cfg(test)]
mod probe_warmup_tests {
    use super::*;
    use std::time::Duration;

    fn ms(v: f64) -> Duration {
        Duration::from_nanos((v * 1e6) as u64)
    }

    /// The bug this pins, measured on an A100: the first device call for
    /// a class compiles its pipeline, was timed at 117.01 ms against the
    /// host's 3.19, and sent `gemm-nt` to the CPU for the whole process —
    /// which ran a 27B bake on 2.6 cores with the card idle.
    #[test]
    fn one_cold_first_sample_does_not_lose_the_class() {
        let p = Probe::new();
        // First device sample is the pipeline build. Then the truth.
        probe_record_into(&p, "gemm-nt", None, true, ms(117.01));
        probe_record_into(&p, "gemm-nt", None, true, ms(1.1));
        probe_record_into(&p, "gemm-nt", None, true, ms(1.0));
        probe_record_into(&p, "gemm-nt", None, false, ms(3.19));
        probe_record_into(&p, "gemm-nt", None, false, ms(3.20));
        assert_eq!(
            p.state.load(Ordering::Relaxed),
            1,
            "the device is 3x faster once warm and must win"
        );
    }

    /// The warm-up must not become a way to never decide, and must not
    /// underflow: a blind decrement at zero wraps a u32 to its maximum
    /// and mutes the arm for the life of the process.
    #[test]
    fn the_warmup_is_spent_once_and_never_underflows() {
        let p = Probe::new();
        for _ in 0..8 {
            probe_record_into(&p, "matmat", None, true, ms(10.0));
        }
        assert_eq!(p.gpu_burn.load(Ordering::Relaxed), 0, "spent, not wrapped");
        assert_eq!(
            p.gpu_n.load(Ordering::Relaxed),
            7,
            "one sample burned, the rest counted"
        );
    }

    /// A device path that always refuses records no timing, so without
    /// counting the refusals the class can never reach a verdict. On an
    /// M4 with LFM2.5-2.6B `ffn` was still undecided after 9000 calls,
    /// alternating arms and paying a failed device attempt on half of
    /// them.
    #[test]
    fn a_class_whose_device_always_declines_settles_on_the_host() {
        let _probe_guard = probe_test_guard();
        // A class no other test in this file touches: `probe_note_decline`
        // works on the process-wide probes by design, and the tests in
        // this binary share them.
        let c = OpClass::MatmatWide;
        let p = &PROBES[c as usize];
        p.state.store(0, Ordering::Relaxed);
        p.declines.store(0, Ordering::Relaxed);
        for _ in 0..(PROBE_DECLINE_LIMIT - 1) {
            probe_note_decline(c);
        }
        assert_eq!(
            p.state.load(Ordering::Relaxed),
            0,
            "one short of the limit is still a question, not an answer"
        );
        probe_note_decline(c);
        assert_eq!(p.state.load(Ordering::Relaxed), 2, "settled on the host");
        assert!(matches!(probe_arm(c), ProbeArm::Cpu));
        p.state.store(0, Ordering::Relaxed);
        p.declines.store(0, Ordering::Relaxed);
    }

    /// A genuinely slower device still loses — the warm-up removes an
    /// artefact, it does not put a thumb on the scale.
    #[test]
    fn a_slow_device_still_loses_after_the_warmup() {
        let p = Probe::new();
        for _ in 0..4 {
            probe_record_into(&p, "matvec", None, true, ms(40.0));
        }
        for _ in 0..4 {
            probe_record_into(&p, "matvec", None, false, ms(2.0));
        }
        assert_eq!(p.state.load(Ordering::Relaxed), 2, "host wins on merit");
    }
}

/// Scratch/weight lifetime for a synchronous image-pipeline stage. Declare
/// this before the stage model so the model drops before cache collection.
pub(crate) struct ImageStageGuard {
    #[cfg(target_os = "macos")]
    metal: Option<crate::gpu_metal::ImageStageGuard>,
    #[cfg(feature = "gpu")]
    wgpu: crate::gpu_wgpu::ImageStageGuard,
}

pub(crate) fn image_stage_scope() -> ImageStageGuard {
    ImageStageGuard {
        #[cfg(target_os = "macos")]
        metal: if matches!(backend(), Backend::Metal) {
            Some(crate::gpu_metal::image_stage_scope())
        } else {
            None
        },
        #[cfg(feature = "gpu")]
        wgpu: crate::gpu_wgpu::image_stage_scope(),
    }
}

impl ImageStageGuard {
    pub(crate) fn track_model(&mut self, uid: u64) {
        #[cfg(target_os = "macos")]
        if let Some(metal) = &mut self.metal {
            metal.track_model(uid);
        }
        #[cfg(feature = "gpu")]
        self.wgpu.track_model(uid);
        #[cfg(not(target_os = "macos"))]
        let _ = uid;
    }
}

// ════════════════════════════════════════════════════════════════════
// Z-Image-Turbo device contract (WP0 scaffold, plan §2.1). APPEND-ONLY.
//
// Owner of the contract: the WP1 lead. The backends implement it in their
// own child modules — `gpu_wgpu/zimage.rs` (WP2) and `gpu_metal/zimage.rs`
// (WP3) — and never edit the parent files. New fields are added only as
// `Option<…>` with agreed semantics; existing fields never change meaning.
//
// Convention (the same as every `gpu::*` entry): `false` = "not handled",
// nothing observable was changed, and the caller runs the CPU path
// (`zimage::ZImageDit::step_cpu` etc.), which is the bit-level reference.
//
// Sequence order everywhere is diffusers' [img rows…, cap rows…], with
// padded lengths n_img_p = ceil32(n_img) and n_cap_p = ceil32(L).
// ════════════════════════════════════════════════════════════════════

// ───────────────────── Qwen-Image-2.1 device contract ─────────────────────

/// Geometry of the Qwen-Image-2.1 denoiser.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qi21Geom {
    pub hidden: usize,
    pub nh: usize,
    pub hd: usize,
    pub inter: usize,
    pub in_ch: usize,
    pub eps: f32,
}

/// One block's weights: tensor indices of `to_q, to_k, to_v, to_out.0,
/// gate_layer, proj (up), out (down)` and the per-head q/k norm weights.
pub struct Qi21BlockRef<'a> {
    pub w: [usize; 7],
    pub norm_q: &'a [f32],
    pub norm_k: &'a [f32],
}

/// Everything the device needs to build a program and run its prefix.
pub struct Qi21PrefillArgs<'a> {
    pub model: &'a Arc<CmfModel>,
    pub geom: Qi21Geom,
    pub blocks: &'a [Qi21BlockRef<'a>],
    /// `img_in` [hidden, 64] and `proj_out` [64, hidden], f32.
    pub img_in: &'a [f32],
    pub proj_out: &'a [f32],
    pub key: u64,
    /// Prefix rows after `txt_in` / `img_in`, `[lp, hidden]`.
    pub x: &'a [f32],
    pub lp: usize,
    /// RoPE cos/sin of the prefix rows and of the target rows, `[rows, 64]`.
    pub rope_p: (&'a [f32], &'a [f32]),
    pub rope_t: (&'a [f32], &'a [f32]),
    /// Keys each prefix row sees (a leading run; non-decreasing).
    pub vis: &'a [u32],
    /// The t = 0 modulation `[s1|g1|s2|g2]`.
    pub mods0: &'a [f32],
    /// Target rows.
    pub n: usize,
}

/// Build the program `a.key` and run its prefix on the device.
#[allow(unused_variables)]
pub fn qi21_prefill(a: &Qi21PrefillArgs) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::qi21::prefill(a),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::qi21::prefill(a),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::qi21_prefill(a),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// One denoiser call of program `key`: `xtok [n, 64]` → `out [n, 64]`.
#[allow(unused_variables)]
pub fn qi21_step(key: u64, xtok: &[f32], mods: &[f32], fs: &[f32], out: &mut [f32]) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::qi21::step(key, xtok, mods, fs, out),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::qi21::step(key, xtok, mods, fs, out),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::qi21_step(key, xtok, mods, fs, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Drop program `key`. The wgpu module is released directly (module-local
/// state only), so a release never brings a device up.
#[allow(unused_variables)]
pub fn qi21_release_key(key: u64) {
    #[cfg(target_os = "macos")]
    if matches!(backend(), Backend::Metal) {
        crate::gpu_metal::qi21::release_key(key);
    }
    #[cfg(feature = "gpu")]
    crate::gpu_wgpu::qi21::release_key(key);
    #[cfg(feature = "cuda")]
    if matches!(backend(), Backend::Cuda) {
        crate::gpu_cuda::qi21_release_key(key);
    }
}

/// Drop the denoiser's device state (see `qi21_release_key`), and the
/// resident VAE decoder's weights.
pub fn qi21_release() {
    #[cfg(target_os = "macos")]
    if matches!(backend(), Backend::Metal) {
        crate::gpu_metal::qi21::release();
    }
    #[cfg(feature = "gpu")]
    {
        crate::gpu_wgpu::qi21::release();
        crate::gpu_wgpu::qi21_vae::release();
    }
    #[cfg(feature = "cuda")]
    if matches!(backend(), Backend::Cuda) {
        crate::gpu_cuda::qi21_release();
    }
}

/// One conv of the Qwen-Image-2.1 VAE decoder: host f32 weights
/// `[co][ci][k][k]` and bias `[co]` (k = 1 or 3, stride 1, same padding).
#[derive(Clone, Copy)]
pub struct Qi21VaeConvRef<'a> {
    pub w: &'a [f32],
    pub b: &'a [f32],
    pub ci: usize,
    pub co: usize,
    pub k: usize,
}

/// A residual block: `conv2(φ(conv1(φ(x)))) + x` (through the 1×1
/// shortcut when ci ≠ co), φ = RMS_norm over channels (x/‖x‖·√C·γ), SiLU.
pub struct Qi21VaeResRef<'a> {
    pub g1: &'a [f32],
    pub c1: Qi21VaeConvRef<'a>,
    pub g2: &'a [f32],
    pub c2: Qi21VaeConvRef<'a>,
    pub shortcut: Option<Qi21VaeConvRef<'a>>,
}

/// An up block: its resnets, then (all but the last block) nearest-2× +
/// the 3×3 conv, plus the DupUp shortcut of the block's input (`in_dim` →
/// `out_dim` channels, temporal factor `ft`).
pub struct Qi21VaeUpRef<'a> {
    pub resnets: Vec<Qi21VaeResRef<'a>>,
    pub up: Option<(Qi21VaeConvRef<'a>, usize)>,
    pub in_dim: usize,
    pub out_dim: usize,
}

/// The Qwen-Image-2.1 VAE decoder (`qwen_image21_vae.rs`) for a resident
/// device decode.
pub struct Qi21VaeDecodeArgs<'a> {
    /// Identity of the weights: a backend caches its planes by it.
    pub key: u64,
    pub post_quant: Qi21VaeConvRef<'a>,
    pub conv_in: Qi21VaeConvRef<'a>,
    pub mid_res: [Qi21VaeResRef<'a>; 2],
    /// The mid attention: RMS_norm γ, `to_qkv` (1×1, 3c outputs: q, k, v),
    /// `proj` (1×1); single head, residual.
    pub attn_gamma: &'a [f32],
    pub attn_qkv: Qi21VaeConvRef<'a>,
    pub attn_proj: Qi21VaeConvRef<'a>,
    pub ups: Vec<Qi21VaeUpRef<'a>>,
    pub norm_out: &'a [f32],
    pub conv_out: Qi21VaeConvRef<'a>,
}

/// Resident VAE decode: `z` = raw latent planes `[z_dim, h·w]` → `out`
/// `[out_channels, 16h·16w]` (before the clamp). `false` = not handled,
/// `out` untouched: the per-conv path runs.
#[allow(unused_variables)]
pub fn qi21_vae_decode(a: &Qi21VaeDecodeArgs, z: &[f32], h: usize, w: usize, out: &mut [f32]) -> bool {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::qi21_vae::decode(a, z, h, w, out),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::qi21_vae_decode(a, z, h, w, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// One Z-Image transformer block's device inputs (noise refiner, context
/// refiner or main layer — all share this shape). Weights are tensor
/// indices into `model.tensors` (diffusers names under `dit.`); the codec
/// is whatever the container holds (F16/Bf16/Q8Row/Q8_2f/Q4TiledP…), and a
/// backend that cannot expand a codec declines (returns `false`).
/// Norm vectors are f32 host slices that live as long as the caller's
/// `ZImageDit`; a backend may cache them by pointer (they do not change).
#[derive(Clone, Copy)]
pub struct ZBlockRef<'a> {
    /// `attention.to_q/to_k/to_v/to_out.0.weight`, each [hidden, hidden].
    pub wq: usize,
    pub wk: usize,
    pub wv: usize,
    pub wo: usize,
    /// `feed_forward.w1` (gate) / `w3` (up) [inter, hidden], `w2` (down)
    /// [hidden, inter]. FFN = w2(silu(w1·x) ⊙ w3·x).
    pub w1: usize,
    pub w3: usize,
    pub w2: usize,
    /// `attention_norm1` / `attention_norm2`, [hidden] (plain-w RMSNorm).
    pub norm1: &'a [f32],
    pub norm2: &'a [f32],
    /// `ffn_norm1` / `ffn_norm2`, [hidden].
    pub ffn_norm1: &'a [f32],
    pub ffn_norm2: &'a [f32],
    /// `attention.norm_q` / `norm_k`, [hd] (per-head RMSNorm before RoPE).
    pub norm_q: &'a [f32],
    pub norm_k: &'a [f32],
}

/// Z-Image geometry. Turbo: hidden 3840, nh 30 (MHA, no GQA), hd 128,
/// inter 10240, eps 1e-5 (all RMSNorms incl. qk-norm), final_eps 1e-6
/// (the affine-free final LayerNorm), patch_dim 64 (2×2×16).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZGeom {
    pub hidden: usize,
    pub nh: usize,
    pub hd: usize,
    pub inter: usize,
    pub eps: f32,
    pub final_eps: f32,
    pub patch_dim: usize,
}

/// Once per (prompt, resolution). The backend uploads/caches what it needs
/// keyed by `key`; weight planes are keyed by the MODEL (not by `key`) and
/// survive across prompts until `zimage_release`.
pub struct ZPrepareArgs<'a> {
    pub model: &'a Arc<CmfModel>,
    pub geom: ZGeom,
    /// Caller-chosen identity of this (prompt, resolution) state; every
    /// `ZStepArgs` of the same image carries the same key.
    pub key: u64,
    /// Image tokens (H/16 · W/16), padded count ceil32(n_img), caption
    /// padded count ceil32(L). S = n_img_p + n_cap_p.
    pub n_img: usize,
    pub n_img_p: usize,
    pub n_cap_p: usize,
    /// The patch grid (H/16, W/16); n_img = grid.0 · grid.1. Row-major
    /// token order `hp·grid.1 + wp`.
    pub grid: (usize, usize),
    /// [n_cap_p, hidden], ALREADY context-refined (host or device).
    pub cap: &'a [f32],
    /// Noise-refiner RoPE: [n_img_p · hd/2] cos, sin (complex-interleaved
    /// pairs, hd/2 angles per token).
    pub rope_img: (&'a [f32], &'a [f32]),
    /// Main-layer RoPE: [(n_img_p + n_cap_p) · hd/2], rows ordered [img, cap].
    pub rope_joint: (&'a [f32], &'a [f32]),
    /// `all_x_embedder.2-1.weight` [hidden, 64], `.bias` [hidden],
    /// `x_pad_token` [hidden] (replaces rows ≥ n_img after the embed).
    pub x_emb_w: &'a [f32],
    pub x_emb_b: &'a [f32],
    pub x_pad: &'a [f32],
    /// `all_final_layer.2-1.linear.weight` [64, hidden], `.bias` [64].
    pub final_w: &'a [f32],
    pub final_b: &'a [f32],
    /// 2 noise-refiner blocks (image rows only) and 30 main layers.
    pub noise_refiner: &'a [ZBlockRef<'a>],
    pub layers: &'a [ZBlockRef<'a>],
    /// OPTIONAL (backends may ignore): the modulation of EVERY step of this
    /// image, [steps][(2+30)·4·hidden] in the `ZStepArgs::mods` layout, and
    /// [steps][hidden] final scales, so a backend can upload them once per
    /// image and index them by `ZStepArgs::step`. `ZStepArgs::mods` is still
    /// always supplied and is authoritative.
    pub mods_all: Option<&'a [f32]>,
    pub final_scale_all: Option<&'a [f32]>,
    /// OPTIONAL (B2): the CFG negative item. When `Some`, the backend
    /// prepares ONE batch-2 program under `key` — item 0 is this prompt,
    /// item 1 the negative — and every `ZStepArgs` of that key must carry
    /// `out_neg`. A backend without batch 2 returns `false` (the caller
    /// then prepares the two items separately or runs the CPU path).
    pub neg: Option<ZNegArgs<'a>>,
}

/// The negative (unconditional) item of a CFG pair: its own refined
/// caption, padded caption length and joint RoPE table (the image ids sit
/// at axis-0 position L_p+1, so both tables depend on the item's L_p).
pub struct ZNegArgs<'a> {
    /// [n_cap_p, hidden], context-refined.
    pub cap: &'a [f32],
    pub n_cap_p: usize,
    /// [n_img_p · hd/2] cos, sin (noise refiner) of this item.
    pub rope_img: (&'a [f32], &'a [f32]),
    /// [(n_img_p + n_cap_p) · hd/2] cos, sin, rows [img, cap].
    pub rope_joint: (&'a [f32], &'a [f32]),
}

/// Once per denoising step.
pub struct ZStepArgs<'a> {
    /// The `ZPrepareArgs::key` this step belongs to. A key the backend has
    /// not prepared → `false`.
    pub key: u64,
    /// Step index into the schedule (0..steps); selects the row of
    /// `ZPrepareArgs::mods_all` when a backend uses it.
    pub step: usize,
    /// [n_img_p, 64] patchified latent, inner order (dy·2+dx)·16+c. Rows
    /// ≥ n_img are copies of the last row; the backend replaces them with
    /// `x_pad` after the embed.
    pub x_tok: &'a [f32],
    /// Per block (noise_refiner then layers) the RAW chunks
    /// [scale_msa, gate_msa, scale_mlp, gate_mlp] of Linear(temb) (no SiLU
    /// before it), [(2+30)·4·hidden]. The backend applies (1+s) and tanh(g).
    pub mods: &'a [f32],
    /// [hidden] = 1 + Linear(SiLU(temb)) — already includes the +1.
    pub final_scale: &'a [f32],
    /// [n_img, 64]: the model output v (before the pipeline's negation),
    /// image rows only, patchified order.
    pub out: &'a mut [f32],
    /// [n_img, 64]: the negative item's v — required (and only valid) for
    /// a key prepared with `ZPrepareArgs::neg`. Both items see `x_tok`.
    pub out_neg: Option<&'a mut [f32]>,
}

/// Prepare the per-(prompt, resolution) device state. Backends: wgpu →
/// `gpu_wgpu::zimage::prepare` (WP2), Metal → `gpu_metal::zimage::prepare`
/// (WP3).
#[allow(unused_variables)]
pub fn zimage_prepare(a: &ZPrepareArgs) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::zimage::prepare(a),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::zimage::prepare(a),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::zimage_prepare(a),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// One full DiT forward on the device: x_embed → pad rows → noise refiner
/// ×2 → concat [img, cap] → 30 layers → final LayerNorm·scale → Linear →
/// image rows into `a.out`.
#[allow(unused_variables)]
pub fn zimage_step(a: &mut ZStepArgs) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::zimage::step(a),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::zimage::step(a),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::zimage_step(a),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// OPTIONAL (B2): build the backend's weight planes for the per-step blocks
/// and the context refiner ahead of `zimage_prepare`, so the caller can
/// overlap the upload with the (CPU) text encoder. `false` = not done;
/// `zimage_prepare` builds whatever is missing either way.
#[allow(unused_variables)]
pub fn zimage_preload(
    model: &Arc<CmfModel>,
    geom: &ZGeom,
    noise_refiner: &[ZBlockRef],
    layers: &[ZBlockRef],
    context_refiner: &[ZBlockRef],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => {
            crate::gpu_metal::zimage::preload(model, geom, noise_refiner, layers, context_refiner)
        }
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::zimage::preload(model, geom, noise_refiner, layers, context_refiner),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Persist the driver's compiled pipelines after a Z-Image generation (the
/// chain's kernels are built at first use, after the context came up), so
/// the next process skips the compile. Best-effort, no-op off wgpu.
pub fn zimage_flush_pipelines() {
    #[cfg(feature = "gpu")]
    if matches!(backend(), Backend::Wgpu) {
        crate::gpu_wgpu::pipeline_cache_flush();
    }
}

/// OPTIONAL (B2): bring the device up and compile the Z-Image kernels, on
/// a helper thread at the start of a generation (the context and the
/// compiles cost ~1 s cold, beside the host-side loading). `false` = no
/// device path here.
pub fn zimage_warmup() -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::zimage::warmup(),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::zimage::warmup(),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// OPTIONAL (B2): upload the resident VAE's weights and compile its
/// kernels ahead of `vae_decode_chain` (the caller runs it on a helper
/// thread while the DiT steps keep the device busy). `false` = not done.
#[allow(unused_variables)]
pub fn vae_prewarm(a: &crate::vae::VaeChainArgs) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::zimage::vae_prewarm(a),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::zimage::vae_prewarm(a),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Drop the Z-Image DiT device state (planes, prepared programs) but keep
/// the VAE chain (B2: the generator frees the DiT before decoding).
pub fn zimage_release_dit() {
    #[cfg(target_os = "macos")]
    crate::gpu_metal::zimage::release_dit();
    #[cfg(feature = "gpu")]
    crate::gpu_wgpu::zimage::release_dit();
    #[cfg(feature = "cuda")]
    if matches!(backend(), Backend::Cuda) {
        crate::gpu_cuda::zimage_release();
    }
}

/// Drop every Z-Image device resource (planes, prepared states, VAE chain
/// buffers): stage change or process end. Calls each compiled backend's
/// release directly, without `backend()`, so it never brings a device up;
/// the child modules' `release` must touch module-local state only.
pub fn zimage_release() {
    #[cfg(target_os = "macos")]
    crate::gpu_metal::zimage::release();
    #[cfg(feature = "gpu")]
    crate::gpu_wgpu::zimage::release();
    #[cfg(feature = "cuda")]
    if matches!(backend(), Backend::Cuda) {
        crate::gpu_cuda::zimage_release();
    }
}

/// Optional device context refiner: the same block math with scale = 0 and
/// gate = 1 (unmodulated): x += norm2(attn(norm1(x))); x += ffn_norm2(ffn(
/// ffn_norm1(x))). `cap` is [n_cap_p, hidden] in/out (the cap_embedder
/// output with pad rows already = cap_pad_token); `rope_cap` is
/// [n_cap_p · hd/2] cos, sin. `false` = untouched, run the CPU refiner.
#[allow(unused_variables)]
pub fn zimage_refine_caption(
    model: &Arc<CmfModel>,
    geom: &ZGeom,
    blocks: &[ZBlockRef],
    rope_cap: (&[f32], &[f32]),
    cap: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => {
            crate::gpu_metal::zimage::refine_caption(model, geom, blocks, rope_cap, cap)
        }
        #[cfg(feature = "gpu")]
        Backend::Wgpu => {
            crate::gpu_wgpu::zimage::refine_caption(model, geom, blocks, rope_cap, cap)
        }
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Resident Flux-VAE decode (the whole decoder on the device, one latent
/// upload, one RGB readback). `a` comes from `VaeDecoder::chain_args()`.
/// `z` is [latent_channels, h, w] ALREADY de-normalised
/// (z/scaling_factor + shift_factor — the conv_in input); `out` is
/// [3, 8h, 8w], the raw decoder output (≈[-1, 1], before x/2+0.5).
#[allow(unused_variables)]
pub fn vae_decode_chain(
    a: &crate::vae::VaeChainArgs,
    z: &[f32],
    h: usize,
    w: usize,
    out: &mut [f32],
) -> bool {
    match backend() {
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::zimage::vae_decode_chain(a, z, h, w, out),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::zimage::vae_decode_chain(a, z, h, w, out),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::flux_vae_chain(a, z, h, w, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}


// ── Kandinsky S2V device contract ──────────────────────────────────────

/// A prepared device program for one render's geometry and conditions.
pub trait S2vStepper {
    /// One DiT forward: `x` `[T, H, W, 16]`, memory in `[1x, 2x, 4x]` order,
    /// returns `[T, H, W, 80]`. `step` indexes the render's timestep list and
    /// `chunk` the speech chunk.
    fn step(&mut self, step: usize, chunk: usize, x: &[f32], memory: &[Vec<f32>; 3]) -> Result<Vec<f32>, String>;
}

/// The device program, or `None` to run the host path.
#[allow(unused_variables)]
pub fn s2v_prepare(
    dit: &crate::s2v::S2vDit,
    g: &crate::s2v::S2vGeom,
    cond: &crate::s2vgen::S2vCond,
    ts: &[f32],
    sf: [f32; 3],
) -> Option<Box<dyn S2vStepper>> {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::s2v::prepare(dit, g, cond, ts, sf).map(|d| Box::new(d) as Box<dyn S2vStepper>),
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::s2v::prepare(dit, g, cond, ts, sf).map(|d| Box::new(d) as Box<dyn S2vStepper>),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::s2v_prepare(dit, g, cond, ts, sf).map(|d| Box::new(d) as Box<dyn S2vStepper>),
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

/// Frees what the VAE decode kept on the device.
pub fn s2v_release() {
    #[cfg(feature = "gpu")]
    crate::gpu_wgpu::s2v_vae::release();
    #[cfg(target_os = "macos")]
    crate::gpu_metal::s2v::release();
    #[cfg(feature = "cuda")]
    if matches!(backend(), Backend::Cuda) {
        crate::gpu_cuda::s2v_vae_release();
    }
}

/// The whole temporally tiled decoder on the device, or `None`.
#[allow(unused_variables)]
pub fn s2v_vae_decode(vae: &crate::s2v_vae::S2vVae, z: &crate::ltxvae::Vol) -> Option<crate::ltxvae::Vol> {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::s2v_vae::decode(vae, z),
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::s2v::decode(vae, z),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::s2v_vae_decode(vae, z),
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

/// SAM3's ViT trunk on the device: the patch rows `[5184][588]` in, the trunk
/// features `[5184][1024]` out, or `None` for the host trunk.
#[allow(unused_variables)]
pub fn sam3_trunk(m: &std::sync::Arc<cortiq_core::CmfModel>, pv: &[f32], pos_skip_cls: bool) -> Option<Vec<f32>> {
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::sam3_trunk(m, pv, pos_skip_cls),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::h3::sam3_trunk(m, pv, pos_skip_cls),
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

/// `out[b][rows] = xs[b][cols] · Wᵀ` for a q4tp / q8_2f container tensor on a
/// backend that keeps its dense plane on the card (CUDA), past the probe;
/// `false` elsewhere.
#[allow(unused_variables)]
pub fn plane_matmat(model: &Arc<CmfModel>, idx: usize, xs: &[f32], b: usize, rows: usize, cols: usize, out: &mut [f32]) -> bool {
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::h3_matmat(model, idx, xs, b, rows, cols, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// The tracker's attention core on the device: q `[n_q][dim]`, k and v
/// `[n_k][dim]`, softmax(q kᵀ · scale) v into `out` `[n_q][dim]`, or `false`.
#[allow(unused_variables, clippy::too_many_arguments)]
pub fn sam3_attn_sep(q: &[f32], k: &[f32], v: &[f32], n_q: usize, n_k: usize, dim: usize, heads: usize, scale: f32, out: &mut [f32]) -> bool {
    if !enabled_here() {
        return false;
    }
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::sam3_attn_sep(q, k, v, n_q, n_k, dim, heads, scale, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// `c[m][n] = a[m][k] · b[k][n]` in f32 on the device (SAM3's mask einsum), or `None`.
#[allow(unused_variables)]
pub fn sam3_mm(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Option<Vec<f32>> {
    if !enabled_here() {
        return None;
    }
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::sam3_mm(a, b, m, k, n),
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

/// SAM3's CLIP text tower on the device: `x` the embedded tokens `[32][1024]`
/// in, the final LayerNorm's rows out (in place); `cm` the causal + padding
/// mask `[32][32]`. `false`: `x` untouched.
#[allow(unused_variables)]
pub fn sam3_text(m: &Arc<CmfModel>, x: &mut [f32], cm: &[f32]) -> bool {
    if !enabled_here() {
        return false;
    }
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::sam3_text(m, x, cm),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// SAM3's convolutions on the device (zero padding, `sam3::conv2d`'s shapes), or `None`.
#[allow(unused_variables, clippy::too_many_arguments)]
pub fn sam3_conv2d(w: &[f32], b: &[f32], x: &[f32], ci: usize, h: usize, wid: usize, kh: usize, kw: usize, stride: usize, pad: usize) -> Option<Vec<f32>> {
    if !enabled_here() {
        return None;
    }
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::sam3_conv2d(w, b, x, ci, h, wid, kh, kw, stride, pad),
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

/// SAM3's 2 x 2 stride-2 transposed convolution on the device, or `None`.
#[allow(unused_variables)]
pub fn sam3_convt2x2(w: &[f32], b: &[f32], x: &[f32], ci: usize, h: usize, wid: usize) -> Option<Vec<f32>> {
    if !enabled_here() {
        return None;
    }
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::sam3_convt2x2(w, b, x, ci, h, wid),
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

/// SAM3's attention core over fused q|k|v rows on the device (`mode`: 0 no
/// mask, 1 key, 2 additive, 3 per head), or `false`.
#[allow(unused_variables, clippy::too_many_arguments)]
pub fn sam3_attn_core(q: &[f32], k: &[f32], v: &[f32], n_q: usize, n_k: usize, dim: usize, heads: usize, mode: i32, mask: &[f32], scale: f32, out: &mut [f32]) -> bool {
    if !enabled_here() {
        return false;
    }
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::sam3_attn_core(q, k, v, n_q, n_k, dim, heads, mode, mask, scale, out),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// The reference frame through the encoder on the device, or `None`.
#[allow(unused_variables)]
pub fn s2v_vae_encode(enc: &crate::s2v_vae::S2vVaeEncoder, img: &crate::ltxvae::Vol) -> Option<(crate::ltxvae::Vol, crate::ltxvae::Vol)> {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::s2v_vae::encode(enc, img),
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::s2v::encode(enc, img),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::s2v_vae_encode(enc, img),
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

// ── Kandinsky ImageSR device contract ──────────────────────────────────

/// One block's weights (tensor indices of q, k, v, the attention's output
/// and the two feed-forward layers), the q, k, v biases and the q and k norms.
pub struct KsrBlockRef<'a> {
    pub w: [usize; 6],
    pub b: [&'a [f32]; 3],
    pub qn: &'a [f32],
    pub kn: &'a [f32],
}

/// A tile's forward at one timestep: `n` tokens, `dim` wide.
pub struct KsrPrepareArgs<'a> {
    pub model: &'a Arc<CmfModel>,
    pub n: usize,
    pub dim: usize,
    /// heads · 128
    pub inner: usize,
    pub ff: usize,
    pub blocks: Vec<KsrBlockRef<'a>>,
    /// `[blocks][ksr::MODS·dim]` (`KsrMods::blocks`)
    pub mods: &'a [f32],
    /// `[2·dim]`: 1 + scale, shift of the output layer
    pub fin: &'a [f32],
    /// cos, sin `[n][64]`
    pub rope: (&'a [f32], &'a [f32]),
    /// weight `[dim][64]`, bias
    pub embed: (&'a [f32], &'a [f32]),
    /// weight `[64][dim]`, bias
    pub out: (&'a [f32], &'a [f32]),
}

/// A prepared device program: patch tokens `[n][64]` in, `[n][64]` out.
pub trait KsrStepper {
    fn step(&mut self, tok: &[f32]) -> Result<Vec<f32>, String>;
}

/// The device program, or `None` to run the host forward.
#[allow(unused_variables)]
pub fn ksr_prepare(a: &KsrPrepareArgs) -> Option<Box<dyn KsrStepper>> {
    match backend() {
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::ksr::prepare(a).map(|d| Box::new(d) as Box<dyn KsrStepper>),
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::ksr::prepare(a).map(|d| Box::new(d) as Box<dyn KsrStepper>),
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::ksr_prepare(a).map(|d| Box::new(d) as Box<dyn KsrStepper>),
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

/// FLiTo's stages as a device program on this backend, or `None` (the host
/// runs them).
pub fn flito_prepare(model: &Arc<CmfModel>) -> Option<Box<dyn crate::flito::FlitoDevice>> {
    if !enabled_here() {
        return None;
    }
    match backend() {
        #[cfg(feature = "cuda")]
        Backend::Cuda => crate::gpu_cuda::flito_prepare(model).map(|d| Box::new(d) as Box<dyn crate::flito::FlitoDevice>),
        #[cfg(feature = "gpu")]
        Backend::Wgpu => crate::gpu_wgpu::h3::flito_prepare(model),
        #[cfg(target_os = "macos")]
        Backend::Metal => crate::gpu_metal::flito::flito_prepare(model),
        #[allow(unreachable_patterns)]
        _ => {
            let _ = model;
            None
        }
    }
}

/// Frees what an upscale kept on the device (the autoencoder's chains).
pub fn ksr_release() {
    zimage_release();
}

/// One forward on the device for the parity gate.
#[allow(unused_variables)]
pub fn s2v_check_forward(dit: &crate::s2v::S2vDit, i: &crate::s2v::S2vInput<'_>) -> Option<Vec<f32>> {
    let cond = crate::s2vgen::S2vCond {
        text: i.text_feats.to_vec(),
        pooled: i.pooled.to_vec(),
        audio: vec![i.audio_feats.to_vec()],
        reference: i.reference.to_vec(),
        height: i.geom.lh * 8,
        width: i.geom.lw * 8,
    };
    let mut dev = s2v_prepare(dit, &i.geom, &cond, &[i.t], i.scale_factor)?;
    let memory = [i.mem1.to_vec(), i.mem2.to_vec(), i.mem4.to_vec()];
    dev.step(0, 0, i.x, &memory).ok()
}
