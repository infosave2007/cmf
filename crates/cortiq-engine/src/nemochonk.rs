//! Mistral 5 / NemoChonk (`mistral_large5`) runtime: Wide Residual (3 streams),
//! Gated Delta Product (`num_householder = 3`), DSA Sparse MQA (NoPE), and
//! Shortcut Latent MoE with clamped squared-ReLU (`16 * tanh(x / 16)`).
//!
//! Reference semantics match `mistral/Mistral5-NemoChonk-Preview`:
//! * Wide residual: `read = sum_s sigmoid(read_logit[s]) * stream[s]`,
//!   `write: stream[s] = stream[s] * (1 - max_forget * sigmoid(-ret_logit[s])) + update * (2 * sigmoid(write_logit[s]))`.
//! * GDP: depthwise causal conv1d (kernel 4) + SiLU, bounded softplus log-decay
//!   applied once before step `j = 0`, FP32 `beta = sigmoid`, L2-normalized `q`/`k`,
//!   `Nh` Householder delta-rule updates on `[Dv, Dk]` state, read `o = S @ q`,
//!   then `RMSNormGated(norm_before_gate=false, group_size=Dv, silu)` = `RMSNorm(o * silu(gate))`.
//! * DSA Sparse MQA: NoPE (`n_kv_heads = 1`, `head_dim = 256`), LayerNorm indexer
//!   (`q_input_norm`, `k_norm` with `dsa.norm_eps`), `relu(q · k)` scores, top-`topk`.
//! * Shortcut Latent MoE: `shortcut_in` read from wide residual BEFORE writing mixer
//!   update; `shared_experts` reads `ffn_in` AFTER writing mixer update.

use crate::inference::rms_norm;

fn softmax(xs: &mut [f32]) {
    let mx = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in xs.iter_mut() {
        *v = (*v - mx).exp();
        sum += *v;
    }
    let inv = 1.0 / sum.max(1e-20);
    for v in xs.iter_mut() {
        *v *= inv;
    }
}
use crate::glm_loop::No;
use crate::loader::{load_f32, load_matrix, Overlay};
use crate::nemochonk_talks as talks;
use crate::pool::Pool;
use crate::qtensor::QTensor;
use cortiq_core::{CmfError, CmfModel, ModelArch, NormStyle};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub const ARCH_NAME: &str = "mistral_large5";

static SEQ_ID_SEQ: AtomicU64 = AtomicU64::new(1);

fn err(s: impl Into<String>) -> CmfError {
    CmfError::Parse(format!("{ARCH_NAME}: {}", s.into()))
}

fn f32_load(model: &CmfModel, name: &str) -> Result<Vec<f32>, CmfError> {
    load_f32(model, name, &Overlay::None).map_err(err)
}

fn mat_load(model: &Arc<CmfModel>, name: &str) -> Result<QTensor, CmfError> {
    load_matrix(model, name, false, &Overlay::None)
}

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
pub(crate) fn softplus(x: f32) -> f32 {
    if x <= 20.0 {
        (1.0 + x.exp()).ln()
    } else {
        x
    }
}

#[inline]
pub(crate) fn clamped_relu2(x: f32, clamp_scale: f32) -> f32 {
    // tanh keeps the sign: nothing is left of an input at or below zero
    if x <= 0.0 {
        return 0.0;
    }
    let inv = 1.0 / clamp_scale;
    let c = clamp_scale * (x * inv).tanh();
    if c > 0.0 {
        c * c
    } else {
        0.0
    }
}

pub(crate) fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f64, dst: &mut [f32]) {
    let n = x.len().max(1) as f64;
    let mut sum = 0.0f64;
    for &v in x {
        sum += v as f64;
    }
    let mean = sum / n;
    let mut var = 0.0f64;
    for &v in x {
        let d = v as f64 - mean;
        var += d * d;
    }
    let inv = (var / n + eps).sqrt().recip();
    for i in 0..x.len() {
        let norm = ((x[i] as f64 - mean) * inv) as f32;
        dst[i] = norm * w[i] + b[i];
    }
}

#[derive(Clone, Debug)]
pub struct Cfg {
    pub dim: usize,
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub max_pos: usize,
    pub eps: f64,
    pub num_residuals: usize,
    pub max_forget: f32,
    pub clamp_scale: f32,
    // GDP
    pub gdp_qk_heads: usize,
    pub gdp_v_heads: usize,
    pub gdp_qk_hd: usize,
    pub gdp_v_hd: usize,
    pub gdp_conv_k: usize,
    pub gdp_nh: usize,
    pub decay_lower_bound: Option<f32>,
    // DSA Sparse MQA
    pub mqa_heads: usize,
    pub mqa_kv_heads: usize,
    pub mqa_hd: usize,
    pub ix_nh: usize,
    pub ix_hd: usize,
    pub ix_topk: usize,
    pub ix_eps: f64,
    // MoE
    pub num_experts: usize,
    pub top_k: usize,
    pub routed_scale: f32,
    pub latent_dim: usize,
    pub exp_hidden_dim: usize,
    pub router_bias_in_score_space: bool,
}

pub struct MtpHead {
    pub file: Arc<CmfModel>,
    pub depth: usize,
    pub norm_e: Vec<f32>,
    pub norm_h: Vec<f32>,
    pub linear: QTensor,
    pub norm: Vec<f32>,
    pub attn_norm: Vec<f32>,
    pub dsa: DsaLayer,
    pub ffn_norm: Vec<f32>,
    pub moe: MoeLayer,
}

/// The processor's threads that compute the experts no card holds, beside the calling one.
pub fn host_threads() -> usize {
    crate::nemochonk_host::host_pool().n_workers()
}

/// The start still reads experts into memory in the background: answers are slower than they will be.
pub fn settling() -> bool {
    crate::nemochonk_host::holding()
}

/// Locate a NemoChonk `.mtp.cmf` sidecar beside `model` as `<model>.mtp.cmf` or `<prefix>.mtp.cmf`
/// walking `-` suffixes, ignoring environment overrides.
pub fn mtp_sidecar_beside(model: &std::path::Path) -> Option<std::path::PathBuf> {
    let mut tries = vec![model.with_extension("mtp.cmf")];
    if let Some(stem) = model.file_stem().and_then(|s| s.to_str()) {
        let mut name = stem;
        while let Some((head, _)) = name.rsplit_once('-') {
            tries.push(model.with_file_name(format!("{head}.mtp.cmf")));
            name = head;
        }
    }
    tries.into_iter().find(|p| p.is_file())
}

/// Locate a NemoChonk `.mtp.cmf` sidecar: `CMF_NC_MTP` (`"0"`, `"off"`, or empty disables; else explicit path),
/// or `CMF_MTP=0` disables; otherwise beside `model` via [`mtp_sidecar_beside`].
pub fn mtp_sidecar_path(model: &std::path::Path) -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("CMF_NC_MTP") {
        let p = p.trim();
        if p.is_empty() || p == "0" || p.eq_ignore_ascii_case("off") {
            return None;
        }
        return Some(std::path::PathBuf::from(p));
    }
    if std::env::var("CMF_MTP").as_deref() == Ok("0") {
        return None;
    }
    mtp_sidecar_beside(model)
}

impl MtpHead {
    pub fn load(model_path: &std::path::Path, cfg: &Cfg) -> Option<Arc<Self>> {
        let path = mtp_sidecar_path(model_path)?;
        let file = match CmfModel::open(&path) {
            Ok(m) => Arc::new(m),
            Err(e) => {
                tracing::warn!("mistral_large5 MTP sidecar {}: open failed: {e}", path.display());
                return None;
            }
        };
        let load_inner = || -> Result<Self, CmfError> {
            let v = file
                .header
                .provenance
                .as_ref()
                .and_then(|p| p.get("nemochonk_mtp"))
                .cloned()
                .or_else(|| {
                    file.tensor_bytes("mtp.config_json")
                        .ok()
                        .and_then(|b| serde_json::from_slice::<serde_json::Value>(b).ok())
                })
                .ok_or_else(|| err(format!("{}: not a NemoChonk MTP sidecar", path.display())))?;
            let depth = v.get("depth").and_then(|x| x.as_u64()).unwrap_or(3).max(1) as usize;
            let sp = "mtp.0.self_attn.";
            let has_ix = file.tensor(&format!("{sp}indexer.wq_b.weight")).is_some();
            let indexer = if has_ix {
                let ip = format!("{sp}indexer.");
                Some(Indexer {
                    wq_b: mat_load(&file, &format!("{ip}wq_b.weight"))?,
                    wk: f32_load(&file, &format!("{ip}wk.weight"))?,
                    weights_proj: f32_load(&file, &format!("{ip}weights_proj.weight"))?,
                    q_in_norm_w: f32_load(&file, &format!("{ip}q_input_norm.weight"))?,
                    q_in_norm_b: f32_load(&file, &format!("{ip}q_input_norm.bias"))?,
                    k_norm_w: f32_load(&file, &format!("{ip}k_norm.weight"))?,
                    k_norm_b: f32_load(&file, &format!("{ip}k_norm.bias"))?,
                })
            } else {
                None
            };
            let dsa = DsaLayer {
                wq: mat_load(&file, &format!("{sp}wq.weight"))?,
                wk: mat_load(&file, &format!("{sp}wk.weight"))?,
                wv: mat_load(&file, &format!("{sp}wv.weight"))?,
                wo: mat_load(&file, &format!("{sp}wo.weight"))?,
                indexer,
                use_sparse: has_ix,
            };
            let mp = "mtp.0.mlp.";
            let mut experts = Vec::with_capacity(cfg.num_experts);
            for e in 0..cfg.num_experts {
                experts.push([
                    mat_load(&file, &format!("{mp}experts.{e}.w1.weight"))?,
                    mat_load(&file, &format!("{mp}experts.{e}.w2.weight"))?,
                ]);
            }
            let moe = MoeLayer {
                shortcut_read_logit: Vec::new(),
                shortcut_norm: Vec::new(),
                gate: f32_load(&file, &format!("{mp}gate.weight"))?,
                router_biases: f32_load(&file, &format!("{mp}router_biases"))?,
                down: mat_load(&file, &format!("{mp}routed_expert_down_proj.weight"))?,
                norm: f32_load(&file, &format!("{mp}routed_expert_norm.weight"))?,
                up: mat_load(&file, &format!("{mp}routed_expert_up_proj.weight"))?,
                shared: [
                    mat_load(&file, &format!("{mp}shared_experts.w1.weight"))?,
                    mat_load(&file, &format!("{mp}shared_experts.w2.weight"))?,
                ],
                experts,
            };
            Ok(Self {
                file: file.clone(),
                depth,
                norm_e: f32_load(&file, "mtp.norm_e.weight")?,
                norm_h: f32_load(&file, "mtp.norm_h.weight")?,
                linear: mat_load(&file, "mtp.linear.weight")?,
                norm: f32_load(&file, "mtp.norm.weight")?,
                attn_norm: f32_load(&file, "mtp.0.attention_norm.weight")?,
                dsa,
                ffn_norm: f32_load(&file, "mtp.0.ffn_norm.weight")?,
                moe,
            })
        };
        match load_inner() {
            Ok(h) => {
                tracing::info!(
                    "mistral_large5 MTP sidecar loaded: {} (depth={}, experts={})",
                    path.display(),
                    h.depth,
                    h.moe.experts.len()
                );
                Some(Arc::new(h))
            }
            Err(e) => {
                tracing::warn!("mistral_large5 MTP sidecar {} declined: {e}", path.display());
                None
            }
        }
    }
}

pub struct Globals {
    pub model: Arc<CmfModel>,
    pub embed: QTensor,
    pub lm_head: QTensor,
    pub norm: Vec<f32>,
    pub wide_readout_logit: Vec<f32>,
    pub mtp: Option<Arc<MtpHead>>,
}

pub struct WideConn {
    pub read_logit: Vec<f32>,
    pub write_logit: Vec<f32>,
    pub retention_logit: Vec<f32>,
}

impl WideConn {
    pub fn read_norm(&self, streams: &[f32], norm_w: &[f32], dim: usize, eps: f64, dst: &mut [f32]) {
        wide_read(streams, &self.read_logit, dim, dst);
        let normed = rms_norm(dst, norm_w, eps, NormStyle::Qwen);
        dst.copy_from_slice(&normed);
    }

    pub fn write(&self, streams: &mut [f32], update: &[f32], dim: usize, max_forget: f32) {
        let nr = self.write_logit.len();
        for s in 0..nr {
            let ww = 2.0 * sigmoid(self.write_logit[s]);
            let ret = 1.0 - max_forget * sigmoid(-self.retention_logit[s]);
            let slice = &mut streams[s * dim..(s + 1) * dim];
            for (dst, &u) in slice.iter_mut().zip(update) {
                *dst = *dst * ret + u * ww;
            }
        }
    }
}

pub fn wide_read(streams: &[f32], read_logit: &[f32], dim: usize, dst: &mut [f32]) {
    dst.fill(0.0);
    for (s, &logit) in read_logit.iter().enumerate() {
        let w = sigmoid(logit);
        let src = &streams[s * dim..(s + 1) * dim];
        for (d, &v) in dst.iter_mut().zip(src) {
            *d += w * v;
        }
    }
}

pub struct GdpLayer {
    pub wq: QTensor,
    pub wk: QTensor,
    pub wv: QTensor,
    pub wo: QTensor,
    pub wo_gate: QTensor,
    pub w_decay: Vec<f32>,
    pub w_beta: Vec<f32>,
    pub q_conv: Vec<f32>,
    pub k_conv: Vec<f32>,
    pub v_conv: Vec<f32>,
    pub o_norm: Vec<f32>,
    pub a_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
}

pub struct Indexer {
    pub wq_b: QTensor,
    pub wk: Vec<f32>,
    pub weights_proj: Vec<f32>,
    pub q_in_norm_w: Vec<f32>,
    pub q_in_norm_b: Vec<f32>,
    pub k_norm_w: Vec<f32>,
    pub k_norm_b: Vec<f32>,
}

pub struct DsaLayer {
    pub wq: QTensor,
    pub wk: QTensor,
    pub wv: QTensor,
    pub wo: QTensor,
    pub indexer: Option<Indexer>,
    pub use_sparse: bool,
}

pub enum Mixer {
    Gdp(GdpLayer),
    Dsa(DsaLayer),
}

pub struct MoeLayer {
    pub shortcut_read_logit: Vec<f32>,
    pub shortcut_norm: Vec<f32>,
    pub gate: Vec<f32>,
    pub router_biases: Vec<f32>,
    pub down: QTensor,
    pub norm: Vec<f32>,
    pub up: QTensor,
    pub shared: [QTensor; 2],
    pub experts: Vec<[QTensor; 2]>,
}

pub enum FfnBlock {
    None,
    Dense { w1: QTensor, w2: QTensor },
    Moe(MoeLayer),
}

pub struct Layer {
    pub attn_wr: WideConn,
    pub input_norm: Vec<f32>,
    pub mixer: Mixer,
    pub ffn_wr: Option<WideConn>,
    pub post_norm: Option<Vec<f32>>,
    pub ffn: FfnBlock,
}

#[derive(Default, Clone)]
pub struct GdpState {
    pub conv_q: Vec<f32>, // [q_dim * (conv_k - 1)]
    pub conv_k: Vec<f32>, // [k_dim * (conv_k - 1)]
    pub conv_v: Vec<f32>, // [v_dim * (conv_k - 1)]
    pub s: Vec<f32>,      // [n_v_heads * v_hd * qk_hd]
}

#[derive(Default, Clone)]
pub struct DsaState {
    pub k: Vec<f32>,  // [pos, mqa_kv_heads * mqa_hd]
    pub v: Vec<f32>,  // [pos, mqa_kv_heads * mqa_hd]
    pub ik: Vec<f32>, // [pos, ix_hd]
}

pub enum LayerState {
    Gdp(GdpState),
    Dsa(DsaState),
}

pub struct State {
    pub pos: usize,
    pub tokens: Vec<u32>,
    pub layers: Vec<LayerState>,
    pub sequence_id: u64,
    /// The host's caches hold `tokens`: this conversation runs on the processor until its next start.
    pub on_host: bool,
    /// The card has not run the last call and the processor may not: the request ends.
    pub failed: bool,
    /// The card can go back to behind so many of `tokens`: where the last prompt ended.
    pub mark: usize,
    pub graph: Option<bool>,
    pub spec_wide: bool,
    pub spec_gain: f32,
    pub spec_rest: u32,
}

impl State {
    pub fn new(layers: &[Layer], cfg: &Cfg) -> Self {
        let mut st = Self {
            pos: 0,
            tokens: Vec::new(),
            layers: Vec::new(),
            sequence_id: SEQ_ID_SEQ.fetch_add(1, Ordering::Relaxed),
            on_host: false,
            failed: false,
            mark: 0,
            graph: None,
            spec_wide: false,
            spec_gain: 1.5,
            spec_rest: 0,
        };
        st.reset(layers, cfg);
        st
    }

    pub fn kv_id(&self) -> u64 {
        self.sequence_id
    }

    pub fn clear(&mut self, layers: &[Layer], cfg: &Cfg) {
        self.reset(layers, cfg);
    }

    pub fn reset(&mut self, layers: &[Layer], cfg: &Cfg) {
        let id = self.sequence_id;
        // a conversation that is still on the card may go on there; a question or two are read again sooner than looked for
        if talks::talks() > 1 && self.tokens.len() >= 64 && !self.on_host && crate::gpu::nemochonk_holds(id) {
            crate::glm_loop_talks::park(id, self.tokens.drain(..).collect());
            MARKS.lock().unwrap().insert(id, self.mark);
        } else {
            crate::glm_loop_talks::over(id);
        }
        self.sequence_id = SEQ_ID_SEQ.fetch_add(1, Ordering::Relaxed);
        self.pos = 0;
        self.mark = 0;
        self.tokens.clear();
        self.on_host = false;
        self.graph = None;
        self.spec_wide = false;
        self.spec_gain = 1.5;
        self.spec_rest = 0;
        #[cfg(feature = "gpu")]
        crate::gpu::graph_kv_reset(id);
        let q_dim = cfg.gdp_qk_heads * cfg.gdp_qk_hd;
        let k_dim = cfg.gdp_qk_heads * cfg.gdp_nh * cfg.gdp_qk_hd;
        let v_dim = cfg.gdp_v_heads * cfg.gdp_nh * cfg.gdp_v_hd;
        let conv_hist = cfg.gdp_conv_k.saturating_sub(1);
        let s_len = cfg.gdp_v_heads * cfg.gdp_v_hd * cfg.gdp_qk_hd;
        self.layers = layers
            .iter()
            .map(|l| match &l.mixer {
                Mixer::Gdp(_) => LayerState::Gdp(GdpState {
                    conv_q: vec![0.0; q_dim * conv_hist],
                    conv_k: vec![0.0; k_dim * conv_hist],
                    conv_v: vec![0.0; v_dim * conv_hist],
                    s: vec![0.0; s_len],
                }),
                Mixer::Dsa(_) => LayerState::Dsa(DsaState::default()),
            })
            .collect();
    }
}

impl Drop for State {
    fn drop(&mut self) {
        crate::glm_loop_talks::over(self.sequence_id);
    }
}

/// Where the conversations that wait on the card (`glm_loop_talks::park`) can go back to.
pub(crate) static MARKS: std::sync::Mutex<std::collections::BTreeMap<u64, usize>> = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// How much of `ids`, all but the last token at most, a conversation with `tokens` has read already: the recurrent state stands
/// behind the last of them, and the card keeps it as it was behind the first `mark`, the last prompt. A chat that leaves its
/// reasoning out when it sends the conversation again goes on from there.
pub(crate) fn reach(tokens: &[u32], mark: usize, ids: &[u32]) -> usize {
    let ids = &ids[..ids.len().saturating_sub(1)];
    let same = tokens.iter().zip(ids).take_while(|(a, b)| a == b).count();
    if same == tokens.len() { same } else if mark <= same { mark } else { 0 }
}

/// Go on with what the card holds of `ids`, of this conversation or of one that waits there; how much of them that is.
pub fn cached_prefix(st: &mut State, ids: &[u32]) -> usize {
    if st.on_host || !crate::gpu::enabled() {
        return 0;
    }
    let mut own = if crate::gpu::nemochonk_holds(st.sequence_id) { reach(&st.tokens, st.mark, ids) } else { 0 };
    let mut marks = MARKS.lock().unwrap();
    if let Some((seq, tokens, n)) = crate::glm_loop_talks::unpark_by(own, |seq, t| reach(t, marks.get(&seq).copied().unwrap_or(0), ids)) {
        // the one that was here waits in its place
        if st.tokens.len() >= 64 && crate::gpu::nemochonk_holds(st.sequence_id) {
            marks.insert(st.sequence_id, st.mark);
            crate::glm_loop_talks::park(st.sequence_id, std::mem::take(&mut st.tokens));
        } else {
            crate::glm_loop_talks::over(st.sequence_id);
        }
        st.mark = marks.remove(&seq).unwrap_or(0);
        (st.sequence_id, st.tokens, own) = (seq, tokens, n);
    }
    marks.retain(|&s, _| crate::glm_loop_talks::holds(s));
    drop(marks);
    if own > 0 {
        st.tokens.truncate(own);
        st.pos = own;
    }
    own
}

pub fn load(
    model: &Arc<CmfModel>,
    arch: &ModelArch,
) -> Result<(Globals, Vec<Layer>, Cfg, State), CmfError> {
    let prov = model
        .header
        .provenance
        .as_ref()
        .and_then(|p| p.get("mistral_large5"))
        .ok_or_else(|| err("header provenance missing mistral_large5"))?;
    let params = prov
        .get("params")
        .ok_or_else(|| err("provenance.mistral_large5 missing params"))?;
    let blocks = prov
        .get("blocks")
        .and_then(|v| v.as_array())
        .ok_or_else(|| err("provenance.mistral_large5 missing blocks"))?;

    let u = |v: &serde_json::Value, k: &str, d: usize| -> usize {
        v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(d)
    };
    let gdp_j = params.get("gdp").ok_or_else(|| err("params missing gdp"))?;
    let dsa_j = params.get("dsa").ok_or_else(|| err("params missing dsa"))?;
    let moe_j = params.get("moe").ok_or_else(|| err("params missing moe"))?;
    let wr_j = params
        .get("residual")
        .and_then(|r| r.get("wide_residual"))
        .ok_or_else(|| err("params missing residual.wide_residual"))?;

    let cfg = Cfg {
        dim: u(params, "dim", arch.hidden_size),
        hidden_dim: u(params, "hidden_dim", arch.intermediate_size),
        vocab_size: u(params, "vocab_size", arch.vocab_size),
        max_pos: u(params, "max_position_embeddings", 1_048_576),
        eps: params.get("norm_eps").and_then(|x| x.as_f64()).unwrap_or(arch.rms_norm_eps),
        num_residuals: u(wr_j, "num_residuals", 3),
        max_forget: wr_j
            .get("retention")
            .and_then(|r| r.get("max_forget"))
            .and_then(|x| x.as_f64())
            .unwrap_or(0.1) as f32,
        clamp_scale: params
            .get("squared_relu_tanh_clamp_scale")
            .and_then(|x| x.as_f64())
            .unwrap_or(16.0) as f32,
        gdp_qk_heads: u(gdp_j, "n_qk_heads", 40),
        gdp_v_heads: u(gdp_j, "n_v_heads", 40),
        gdp_qk_hd: u(gdp_j, "qk_head_dim", 128),
        gdp_v_hd: u(gdp_j, "v_head_dim", 64),
        gdp_conv_k: u(gdp_j, "conv_kernel_size", 4),
        gdp_nh: u(gdp_j, "num_householder", 3),
        decay_lower_bound: gdp_j
            .get("decay")
            .and_then(|d| d.get("lower_bound"))
            .and_then(|x| x.as_f64())
            .map(|x| x as f32),
        mqa_heads: u(params, "n_heads", arch.num_attention_heads),
        mqa_kv_heads: u(params, "n_kv_heads", arch.num_kv_heads),
        mqa_hd: u(params, "head_dim", arch.head_dim),
        ix_nh: u(dsa_j, "n_heads", 8),
        ix_hd: u(dsa_j, "head_dim", 128),
        ix_topk: u(dsa_j, "topk", 2048),
        ix_eps: dsa_j.get("norm_eps").and_then(|x| x.as_f64()).unwrap_or(1e-6),
        num_experts: u(moe_j, "num_experts", 512),
        top_k: u(moe_j, "num_experts_per_tok", 10),
        routed_scale: moe_j
            .get("routed_scale")
            .and_then(|x| x.as_f64())
            .unwrap_or(1.0) as f32,
        latent_dim: u(moe_j, "expert_latent_dim", 1536),
        exp_hidden_dim: u(moe_j, "expert_hidden_dim", 7168),
        router_bias_in_score_space: moe_j
            .get("router_bias_space")
            .and_then(|x| x.as_str())
            .unwrap_or("logit")
            == "score",
    };

    let mtp = MtpHead::load(&model.path, &cfg);
    let globals = Globals {
        model: model.clone(),
        embed: mat_load(model, "model.embed_tokens.weight")?,
        lm_head: mat_load(model, "lm_head.weight")?,
        norm: f32_load(model, "model.norm.weight")?,
        wide_readout_logit: f32_load(model, "model.wide_residual_readout.read_logit")?,
        mtp,
    };

    let load_wr = |prefix: &str| -> Result<WideConn, CmfError> {
        Ok(WideConn {
            read_logit: f32_load(model, &format!("{prefix}.read_logit"))?,
            write_logit: f32_load(model, &format!("{prefix}.write_logit"))?,
            retention_logit: f32_load(model, &format!("{prefix}.retention_logit"))?,
        })
    };

    let mut layers = Vec::with_capacity(blocks.len());
    for (b, blk) in blocks.iter().enumerate() {
        let p = format!("model.layers.{b}.");
        let mixer_type = blk
            .get("mixer_type")
            .and_then(|x| x.as_str())
            .ok_or_else(|| err(format!("block {b} missing mixer_type")))?;
        let ffn_type = blk
            .get("ffn_type")
            .and_then(|x| x.as_str())
            .unwrap_or("none");
        let use_sparse = blk.get("use_sparse").and_then(|x| x.as_bool()).unwrap_or(false);
        let has_indexer = blk.get("has_indexer").and_then(|x| x.as_bool()).unwrap_or(false);

        let attn_wr = load_wr(&format!("{p}attn_wr"))?;
        let input_norm = f32_load(model, &format!("{p}input_layernorm.weight"))?;

        let mixer = if mixer_type == "gdp" {
            let gp = format!("{p}gdp.");
            Mixer::Gdp(GdpLayer {
                wq: mat_load(model, &format!("{gp}wq.weight"))?,
                wk: mat_load(model, &format!("{gp}wk.weight"))?,
                wv: mat_load(model, &format!("{gp}wv.weight"))?,
                wo: mat_load(model, &format!("{gp}wo.weight"))?,
                wo_gate: mat_load(model, &format!("{gp}wo_gate.weight"))?,
                w_decay: f32_load(model, &format!("{gp}w_decay.weight"))?,
                w_beta: f32_load(model, &format!("{gp}w_beta.weight"))?,
                q_conv: f32_load(model, &format!("{gp}q_conv1d.weight"))?,
                k_conv: f32_load(model, &format!("{gp}k_conv1d.weight"))?,
                v_conv: f32_load(model, &format!("{gp}v_conv1d.weight"))?,
                o_norm: f32_load(model, &format!("{gp}o_norm.weight"))?,
                a_log: f32_load(model, &format!("{gp}A_log"))?,
                dt_bias: f32_load(model, &format!("{gp}dt_bias"))?,
            })
        } else {
            let sp = format!("{p}self_attn.");
            let indexer = if has_indexer {
                let ip = format!("{sp}indexer.");
                Some(Indexer {
                    wq_b: mat_load(model, &format!("{ip}wq_b.weight"))?,
                    wk: f32_load(model, &format!("{ip}wk.weight"))?,
                    weights_proj: f32_load(model, &format!("{ip}weights_proj.weight"))?,
                    q_in_norm_w: f32_load(model, &format!("{ip}q_input_norm.weight"))?,
                    q_in_norm_b: f32_load(model, &format!("{ip}q_input_norm.bias"))?,
                    k_norm_w: f32_load(model, &format!("{ip}k_norm.weight"))?,
                    k_norm_b: f32_load(model, &format!("{ip}k_norm.bias"))?,
                })
            } else {
                None
            };
            Mixer::Dsa(DsaLayer {
                wq: mat_load(model, &format!("{sp}wq.weight"))?,
                wk: mat_load(model, &format!("{sp}wk.weight"))?,
                wv: mat_load(model, &format!("{sp}wv.weight"))?,
                wo: mat_load(model, &format!("{sp}wo.weight"))?,
                indexer,
                use_sparse,
            })
        };

        let (ffn_wr, post_norm, ffn) = match ffn_type {
            "none" => (None, None, FfnBlock::None),
            "dense" => (
                Some(load_wr(&format!("{p}ffn_wr"))?),
                Some(f32_load(model, &format!("{p}post_attention_layernorm.weight"))?),
                FfnBlock::Dense {
                    w1: mat_load(model, &format!("{p}mlp.w1.weight"))?,
                    w2: mat_load(model, &format!("{p}mlp.w2.weight"))?,
                },
            ),
            "moe" => {
                let mp = format!("{p}mlp.");
                let mut experts = Vec::with_capacity(cfg.num_experts);
                for e in 0..cfg.num_experts {
                    experts.push([
                        mat_load(model, &format!("{mp}experts.{e}.w1.weight"))?,
                        mat_load(model, &format!("{mp}experts.{e}.w2.weight"))?,
                    ]);
                }
                (
                    Some(load_wr(&format!("{p}ffn_wr"))?),
                    Some(f32_load(model, &format!("{p}post_attention_layernorm.weight"))?),
                    FfnBlock::Moe(MoeLayer {
                        shortcut_read_logit: f32_load(model, &format!("{mp}shortcut_read_logit"))?,
                        shortcut_norm: f32_load(model, &format!("{mp}shortcut_norm.weight"))?,
                        gate: f32_load(model, &format!("{mp}gate.weight"))?,
                        router_biases: f32_load(model, &format!("{mp}router_biases"))?,
                        down: mat_load(model, &format!("{mp}routed_expert_down_proj.weight"))?,
                        norm: f32_load(model, &format!("{mp}routed_expert_norm.weight"))?,
                        up: mat_load(model, &format!("{mp}routed_expert_up_proj.weight"))?,
                        shared: [
                            mat_load(model, &format!("{mp}shared_experts.w1.weight"))?,
                            mat_load(model, &format!("{mp}shared_experts.w2.weight"))?,
                        ],
                        experts,
                    }),
                )
            }
            other => return Err(err(format!("block {b}: unknown ffn_type {other}"))),
        };

        layers.push(Layer {
            attn_wr,
            input_norm,
            mixer,
            ffn_wr,
            post_norm,
            ffn,
        });
    }

    let state = State::new(&layers, &cfg);
    Ok((globals, layers, cfg, state))
}

fn causal_conv1d_silu_step(
    x: &mut [f32],
    w: &[f32],
    ring: &mut [f32],
    k_size: usize,
) {
    let ch = x.len();
    let hist = k_size - 1;
    for c in 0..ch {
        let wc = &w[c * k_size..(c + 1) * k_size];
        let rc = &mut ring[c * hist..(c + 1) * hist];
        let mut acc = x[c] * wc[hist];
        for j in 0..hist {
            acc += rc[j] * wc[j];
        }
        for j in 0..hist.saturating_sub(1) {
            rc[j] = rc[j + 1];
        }
        if hist > 0 {
            rc[hist - 1] = x[c];
        }
        x[c] = silu(acc);
    }
}

fn gdp_step(
    g: &GdpLayer,
    gs: &mut GdpState,
    x: &[f32],
    cfg: &Cfg,
    pool: Option<&Pool>,
) -> Vec<f32> {
    let dim = cfg.dim;
    let qkh = cfg.gdp_qk_heads;
    let vh = cfg.gdp_v_heads;
    let d_k = cfg.gdp_qk_hd;
    let d_v = cfg.gdp_v_hd;
    let nh = cfg.gdp_nh;

    let mut q = vec![0.0f32; qkh * d_k];
    let mut k = vec![0.0f32; qkh * nh * d_k];
    let mut v = vec![0.0f32; vh * nh * d_v];
    let mut gate = vec![0.0f32; vh * d_v];
    g.wq.matvec(x, &mut q, pool);
    g.wk.matvec(x, &mut k, pool);
    g.wv.matvec(x, &mut v, pool);
    g.wo_gate.matvec(x, &mut gate, pool);

    let decay_raw: Vec<f32> = (0..vh)
        .map(|h| g.w_decay[h * dim..(h + 1) * dim].iter().zip(x).map(|(a, b)| a * b).sum())
        .collect();
    let beta_raw: Vec<f32> = (0..vh * nh)
        .map(|i| g.w_beta[i * dim..(i + 1) * dim].iter().zip(x).map(|(a, b)| a * b).sum())
        .collect();

    causal_conv1d_silu_step(&mut q, &g.q_conv, &mut gs.conv_q, cfg.gdp_conv_k);
    causal_conv1d_silu_step(&mut k, &g.k_conv, &mut gs.conv_k, cfg.gdp_conv_k);
    causal_conv1d_silu_step(&mut v, &g.v_conv, &mut gs.conv_v, cfg.gdp_conv_k);

    let q_scale = (d_k as f32).sqrt().recip();
    let head_work = |h: usize, s_head: &mut [f32], o_head: &mut [f32]| {
        let kh = h % qkh;
        let qh = &q[kh * d_k..(kh + 1) * d_k];
        let q_inv = (qh.iter().map(|&z| z * z).sum::<f32>() + 1e-6).sqrt().recip() * q_scale;

        let sp = softplus(decay_raw[h] + g.dt_bias[h]);
        let mut log_d = -g.a_log[h].exp() * sp;
        if let Some(lb) = cfg.decay_lower_bound {
            log_d = log_d.max(lb);
        }
        let d_fac = log_d.exp();
        for s in s_head.iter_mut() {
            *s *= d_fac;
        }

        let mut k_normed = vec![0.0f32; d_k];
        for j in 0..nh {
            let k_src = &k[(kh * nh + j) * d_k..(kh * nh + j + 1) * d_k];
            let k_inv = (k_src.iter().map(|&z| z * z).sum::<f32>() + 1e-6).sqrt().recip();
            for i in 0..d_k {
                k_normed[i] = k_src[i] * k_inv;
            }
            let b = sigmoid(beta_raw[h * nh + j]);
            let v_src = &v[(h * nh + j) * d_v..(h * nh + j + 1) * d_v];
            for dv in 0..d_v {
                let row = &mut s_head[dv * d_k..(dv + 1) * d_k];
                let pred: f32 = row.iter().zip(&k_normed).map(|(a, &b)| a * b).sum();
                let delta = b * (v_src[dv] - pred);
                for dk in 0..d_k {
                    row[dk] += delta * k_normed[dk];
                }
            }
        }

        // Read S @ q_n, multiply by SiLU(gate), then RMSNorm per head
        let mut gated = vec![0.0f32; d_v];
        let gh = &gate[h * d_v..(h + 1) * d_v];
        for dv in 0..d_v {
            let row = &s_head[dv * d_k..(dv + 1) * d_k];
            let dot: f32 = row.iter().zip(qh).map(|(&s, &qv)| s * (qv * q_inv)).sum();
            gated[dv] = dot * silu(gh[dv]);
        }
        let norm_h = rms_norm(&gated, &g.o_norm[h * d_v..(h + 1) * d_v], cfg.eps, NormStyle::Qwen);
        o_head.copy_from_slice(&norm_h);
    };

    let mut o_all = vec![0.0f32; vh * d_v];
    let s_stride = d_v * d_k;
    match pool {
        Some(p) if vh >= 4 => {
            let s_ptr = gs.s.as_mut_ptr() as usize;
            let o_ptr = o_all.as_mut_ptr() as usize;
            p.run_rows(vh, &|a, b| {
                for h in a..b {
                    let s_head = unsafe {
                        std::slice::from_raw_parts_mut((s_ptr as *mut f32).add(h * s_stride), s_stride)
                    };
                    let o_head = unsafe {
                        std::slice::from_raw_parts_mut((o_ptr as *mut f32).add(h * d_v), d_v)
                    };
                    head_work(h, s_head, o_head);
                }
            });
        }
        _ => {
            for h in 0..vh {
                head_work(
                    h,
                    &mut gs.s[h * s_stride..(h + 1) * s_stride],
                    &mut o_all[h * d_v..(h + 1) * d_v],
                );
            }
        }
    }

    let mut out = vec![0.0f32; dim];
    g.wo.matvec(&o_all, &mut out, pool);
    out
}

fn dsa_step(
    d: &DsaLayer,
    ds: &mut DsaState,
    x: &[f32],
    pos: usize,
    cfg: &Cfg,
    pool: Option<&Pool>,
) -> Vec<f32> {
    let dim = cfg.dim;
    let nh = cfg.mqa_heads;
    let kvh = cfg.mqa_kv_heads;
    let hd = cfg.mqa_hd;

    let mut q = vec![0.0f32; nh * hd];
    let mut k = vec![0.0f32; kvh * hd];
    let mut v = vec![0.0f32; kvh * hd];
    d.wq.matvec(x, &mut q, pool);
    d.wk.matvec(x, &mut k, pool);
    d.wv.matvec(x, &mut v, pool);
    let k_stride = kvh * hd;
    if ds.k.len() < pos * k_stride {
        ds.k.resize(pos * k_stride, 0.0);
    }
    if ds.v.len() < pos * k_stride {
        ds.v.resize(pos * k_stride, 0.0);
    }
    ds.k.extend_from_slice(&k);
    ds.v.extend_from_slice(&v);

    let selected: Option<Vec<usize>> = if let Some(ix) = &d.indexer {
        let ih = cfg.ix_nh;
        let id = cfg.ix_hd;
        let mut q_in = vec![0.0f32; dim];
        layer_norm(x, &ix.q_in_norm_w, &ix.q_in_norm_b, cfg.ix_eps, &mut q_in);
        let mut iq = vec![0.0f32; ih * id];
        ix.wq_b.matvec(&q_in, &mut iq, pool);

        let mut wk_x = vec![0.0f32; id];
        for r in 0..id {
            wk_x[r] = ix.wk[r * dim..(r + 1) * dim].iter().zip(x).map(|(a, b)| a * b).sum();
        }
        let mut ik = vec![0.0f32; id];
        layer_norm(&wk_x, &ix.k_norm_w, &ix.k_norm_b, cfg.ix_eps, &mut ik);
        if ds.ik.len() < pos * id {
            ds.ik.resize(pos * id, 0.0);
        }
        ds.ik.extend_from_slice(&ik);

        if d.use_sparse && pos + 1 > cfg.ix_topk {
            let w_scale = ((ih * id) as f32).sqrt().recip();
            let iw: Vec<f32> = (0..ih)
                .map(|h| {
                    ix.weights_proj[h * dim..(h + 1) * dim]
                        .iter()
                        .zip(x)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        * w_scale
                })
                .collect();
            let mut scored: Vec<(usize, f32)> = (0..=pos)
                .map(|p| {
                    let kp = &ds.ik[p * id..(p + 1) * id];
                    let mut s = 0.0f32;
                    for h in 0..ih {
                        let dot: f32 = iq[h * id..(h + 1) * id]
                            .iter()
                            .zip(kp)
                            .map(|(a, b)| a * b)
                            .sum();
                        if dot > 0.0 {
                            s += iw[h] * dot;
                        }
                    }
                    (p, s)
                })
                .collect();
            scored.sort_unstable_by(|(pa, sa), (pb, sb)| {
                sb.partial_cmp(sa)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(pa.cmp(pb))
            });
            scored.truncate(cfg.ix_topk);
            Some(scored.into_iter().map(|(p, _)| p).collect())
        } else {
            None
        }
    } else {
        None
    };

    let scale = (hd as f32).sqrt().recip();
    let k_stride = kvh * hd;
    let g_size = nh / kvh.max(1);
    let mut ctx = vec![0.0f32; nh * hd];
    let n_pos = pos + 1;

    let head_attn = |h: usize, out_h: &mut [f32]| {
        let kv_h = h / g_size;
        let qh = &q[h * hd..(h + 1) * hd];
        match &selected {
            None => {
                let mut scores = Vec::with_capacity(n_pos);
                for p in 0..n_pos {
                    let kp = &ds.k[p * k_stride + kv_h * hd..p * k_stride + (kv_h + 1) * hd];
                    let dot: f32 = qh.iter().zip(kp).map(|(a, b)| a * b).sum();
                    scores.push(dot * scale);
                }
                softmax(&mut scores);
                out_h.fill(0.0);
                for (p, &w) in scores.iter().enumerate() {
                    let vp = &ds.v[p * k_stride + kv_h * hd..p * k_stride + (kv_h + 1) * hd];
                    for (o, &vv) in out_h.iter_mut().zip(vp) {
                        *o += w * vv;
                    }
                }
            }
            Some(pos_list) => {
                let mut scores = Vec::with_capacity(pos_list.len());
                for &p in pos_list {
                    let kp = &ds.k[p * k_stride + kv_h * hd..p * k_stride + (kv_h + 1) * hd];
                    let dot: f32 = qh.iter().zip(kp).map(|(a, b)| a * b).sum();
                    scores.push(dot * scale);
                }
                softmax(&mut scores);
                out_h.fill(0.0);
                for (&p, &w) in pos_list.iter().zip(&scores) {
                    let vp = &ds.v[p * k_stride + kv_h * hd..p * k_stride + (kv_h + 1) * hd];
                    for (o, &vv) in out_h.iter_mut().zip(vp) {
                        *o += w * vv;
                    }
                }
            }
        }
    };

    match pool {
        Some(p) if nh >= 4 => {
            let ptr = ctx.as_mut_ptr() as usize;
            p.run_rows(nh, &|a, b| {
                for h in a..b {
                    let out_h = unsafe {
                        std::slice::from_raw_parts_mut((ptr as *mut f32).add(h * hd), hd)
                    };
                    head_attn(h, out_h);
                }
            });
        }
        _ => {
            for h in 0..nh {
                head_attn(h, &mut ctx[h * hd..(h + 1) * hd]);
            }
        }
    }

    let mut out = vec![0.0f32; dim];
    d.wo.matvec(&ctx, &mut out, pool);
    out
}

fn ffn_2mat(w1: &QTensor, w2: &QTensor, x: &[f32], clamp_scale: f32, pool: Option<&Pool>) -> Vec<f32> {
    let mut h = vec![0.0f32; w1.rows()];
    w1.matvec(x, &mut h, pool);
    for v in h.iter_mut() {
        *v = clamped_relu2(*v, clamp_scale);
    }
    let mut out = vec![0.0f32; w2.rows()];
    w2.matvec(&h, &mut out, pool);
    out
}

pub(crate) fn route_moe(m: &MoeLayer, x: &[f32], cfg: &Cfg) -> Vec<(usize, f32)> {
    let dim = cfg.dim;
    let ne = cfg.num_experts;
    let logits: Vec<f32> = (0..ne)
        .map(|e| m.gate[e * dim..(e + 1) * dim].iter().zip(x).map(|(a, b)| a * b).sum())
        .collect();
    let keys: Vec<f32> = (0..ne)
        .map(|e| {
            let base = if cfg.router_bias_in_score_space {
                sigmoid(logits[e])
            } else {
                logits[e]
            };
            base + m.router_biases[e]
        })
        .collect();
    let mut order: Vec<usize> = (0..ne).collect();
    order.sort_unstable_by(|&a, &b| {
        keys[b]
            .partial_cmp(&keys[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    order.truncate(cfg.top_k);
    let mut weights: Vec<f32> = order.iter().map(|&e| sigmoid(logits[e])).collect();
    let sum = weights.iter().sum::<f32>() + 1e-20;
    for w in weights.iter_mut() {
        *w = *w / sum * cfg.routed_scale;
    }
    order.into_iter().zip(weights).collect()
}

fn moe_step_single(
    m: &MoeLayer,
    shortcut_in: &[f32],
    ffn_in: &[f32],
    cfg: &Cfg,
    pool: Option<&Pool>,
) -> Vec<f32> {
    let picks = route_moe(m, shortcut_in, cfg);
    let mut lat = vec![0.0f32; cfg.latent_dim];
    m.down.matvec(shortcut_in, &mut lat, pool);
    let mut acc = vec![0.0f32; cfg.latent_dim];
    for &(e, w) in &picks {
        let [w1, w2] = &m.experts[e];
        let y = ffn_2mat(w1, w2, &lat, cfg.clamp_scale, pool);
        for (a, &v) in acc.iter_mut().zip(&y) {
            *a += w * v;
        }
    }
    let acc_norm = rms_norm(&acc, &m.norm, cfg.eps, NormStyle::Qwen);
    let mut routed = vec![0.0f32; cfg.dim];
    m.up.matvec(&acc_norm, &mut routed, pool);
    let shared = ffn_2mat(&m.shared[0], &m.shared[1], ffn_in, cfg.clamp_scale, pool);
    for (r, &s) in routed.iter_mut().zip(&shared) {
        *r += s;
    }
    routed
}

fn host_token(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    token_id: u32,
    position: usize,
    pool: Option<&Pool>,
    logits: &mut Vec<f32>,
    want_logits: bool,
    media: Option<&crate::nemochonk_vision::Media>,
) {
    if position == 0 {
        state.reset(layers, cfg);
        state.on_host = true;
    }
    state.tokens.push(token_id);
    let dim = cfg.dim;
    let mut emb = vec![0.0f32; dim];
    if let Some(row) = media.and_then(|m| m.row(position)) {
        emb.copy_from_slice(row);
    } else if (token_id as usize) < globals.embed.rows() {
        globals.embed.row_f32(token_id as usize, &mut emb);
    }
    let mut streams = Vec::with_capacity(cfg.num_residuals * dim);
    for _ in 0..cfg.num_residuals {
        streams.extend_from_slice(&emb);
    }

    let mut x_buf = vec![0.0f32; dim];
    let mut sc_buf = vec![0.0f32; dim];
    for (li, l) in layers.iter().enumerate() {
        // Shortcut MoE reads pre-mixer residual streams
        let shortcut_in = match &l.ffn {
            FfnBlock::Moe(m) => {
                wide_read(&streams, &m.shortcut_read_logit, dim, &mut sc_buf);
                Some(rms_norm(&sc_buf, &m.shortcut_norm, cfg.eps, NormStyle::Qwen))
            }
            _ => None,
        };
        l.attn_wr.read_norm(&streams, &l.input_norm, dim, cfg.eps, &mut x_buf);
        let mixer_out = match (&l.mixer, &mut state.layers[li]) {
            (Mixer::Gdp(g), LayerState::Gdp(gs)) => gdp_step(g, gs, &x_buf, cfg, pool),
            (Mixer::Dsa(d), LayerState::Dsa(ds)) => dsa_step(d, ds, &x_buf, position, cfg, pool),
            _ => unreachable!("mixer/state mismatch"),
        };
        l.attn_wr.write(&mut streams, &mixer_out, dim, cfg.max_forget);

        if let (Some(ffn_wr), Some(post_norm)) = (&l.ffn_wr, &l.post_norm) {
            ffn_wr.read_norm(&streams, post_norm, dim, cfg.eps, &mut x_buf);
            let ffn_out = match &l.ffn {
                FfnBlock::Dense { w1, w2 } => ffn_2mat(w1, w2, &x_buf, cfg.clamp_scale, pool),
                FfnBlock::Moe(m) => {
                    let sc = shortcut_in.as_deref().expect("shortcut_in");
                    moe_step_single(m, sc, &x_buf, cfg, pool)
                }
                FfnBlock::None => unreachable!(),
            };
            ffn_wr.write(&mut streams, &ffn_out, dim, cfg.max_forget);
        }
    }

    state.pos = position + 1;
    if !want_logits {
        return;
    }
    wide_read(&streams, &globals.wide_readout_logit, dim, &mut x_buf);
    let final_h = rms_norm(&x_buf, &globals.norm, cfg.eps, NormStyle::Qwen);
    logits.resize(globals.lm_head.rows(), 0.0);
    globals.lm_head.matvec(&final_h, logits, pool);
}

/// Batched prompt execution on host CPU (shares batched expert weights across tokens).
fn host_prompt(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    ids: &[u32],
    start: usize,
    pool: Option<&Pool>,
    logits: &mut Vec<f32>,
    media: Option<&crate::nemochonk_vision::Media>,
) -> usize {
    if ids.is_empty() {
        return 0;
    }
    if start == 0 || state.pos != start {
        state.reset(layers, cfg);
        state.on_host = true;
    }
    let n_tok = ids.len();
    let dim = cfg.dim;
    let nr = cfg.num_residuals;
    state.tokens.extend_from_slice(ids);

    // [nr, n_tok, dim] or [n_tok, nr * dim]; keep [n_tok * nr * dim] with token-major strides
    let mut streams = vec![0.0f32; n_tok * nr * dim];
    for (t, &tok) in ids.iter().enumerate() {
        let mut emb = vec![0.0f32; dim];
        if let Some(row) = media.and_then(|m| m.row(start + t)) {
            emb.copy_from_slice(row);
        } else if (tok as usize) < globals.embed.rows() {
            globals.embed.row_f32(tok as usize, &mut emb);
        }
        for s in 0..nr {
            let off = (t * nr + s) * dim;
            streams[off..off + dim].copy_from_slice(&emb);
        }
    }

    let mut x_batch = vec![0.0f32; n_tok * dim];
    let mut sc_batch = vec![0.0f32; n_tok * dim];
    let mut tmp_row = vec![0.0f32; dim];

    for (li, l) in layers.iter().enumerate() {
        // Shortcut MoE reads pre-mixer residual streams for all tokens
        if let FfnBlock::Moe(m) = &l.ffn {
            for t in 0..n_tok {
                let st = &streams[t * nr * dim..(t + 1) * nr * dim];
                wide_read(st, &m.shortcut_read_logit, dim, &mut tmp_row);
                let normed = rms_norm(&tmp_row, &m.shortcut_norm, cfg.eps, NormStyle::Qwen);
                sc_batch[t * dim..(t + 1) * dim].copy_from_slice(&normed);
            }
        }
        for t in 0..n_tok {
            let st = &streams[t * nr * dim..(t + 1) * nr * dim];
            l.attn_wr.read_norm(
                st,
                &l.input_norm,
                dim,
                cfg.eps,
                &mut x_batch[t * dim..(t + 1) * dim],
            );
        }

        let mixer_batch = match (&l.mixer, &mut state.layers[li]) {
            (Mixer::Gdp(g), LayerState::Gdp(gs)) => {
                // Batched Q/K/V/gate projections, then sequential conv1d + Householder state across t
                let q_dim = cfg.gdp_qk_heads * cfg.gdp_qk_hd;
                let k_dim = cfg.gdp_qk_heads * cfg.gdp_nh * cfg.gdp_qk_hd;
                let v_dim = cfg.gdp_v_heads * cfg.gdp_nh * cfg.gdp_v_hd;
                let g_dim = cfg.gdp_v_heads * cfg.gdp_v_hd;
                let mut q_all = vec![0.0f32; n_tok * q_dim];
                let mut k_all = vec![0.0f32; n_tok * k_dim];
                let mut v_all = vec![0.0f32; n_tok * v_dim];
                let mut gate_all = vec![0.0f32; n_tok * g_dim];
                g.wq.matmat(&x_batch, n_tok, &mut q_all, pool);
                g.wk.matmat(&x_batch, n_tok, &mut k_all, pool);
                g.wv.matmat(&x_batch, n_tok, &mut v_all, pool);
                g.wo_gate.matmat(&x_batch, n_tok, &mut gate_all, pool);

                let vh = cfg.gdp_v_heads;
                let qkh = cfg.gdp_qk_heads;
                let d_k = cfg.gdp_qk_hd;
                let d_v = cfg.gdp_v_hd;
                let nh = cfg.gdp_nh;
                let mut o_all = vec![0.0f32; n_tok * g_dim];
                let mut decay_raw = vec![0.0f32; n_tok * vh];
                let mut beta_raw = vec![0.0f32; n_tok * vh * nh];
                for t in 0..n_tok {
                    let xt = &x_batch[t * dim..(t + 1) * dim];
                    for h in 0..vh {
                        decay_raw[t * vh + h] = g.w_decay[h * dim..(h + 1) * dim]
                            .iter()
                            .zip(xt)
                            .map(|(a, b)| a * b)
                            .sum();
                    }
                    for i in 0..vh * nh {
                        beta_raw[t * vh * nh + i] = g.w_beta[i * dim..(i + 1) * dim]
                            .iter()
                            .zip(xt)
                            .map(|(a, b)| a * b)
                            .sum();
                    }
                    causal_conv1d_silu_step(
                        &mut q_all[t * q_dim..(t + 1) * q_dim],
                        &g.q_conv,
                        &mut gs.conv_q,
                        cfg.gdp_conv_k,
                    );
                    causal_conv1d_silu_step(
                        &mut k_all[t * k_dim..(t + 1) * k_dim],
                        &g.k_conv,
                        &mut gs.conv_k,
                        cfg.gdp_conv_k,
                    );
                    causal_conv1d_silu_step(
                        &mut v_all[t * v_dim..(t + 1) * v_dim],
                        &g.v_conv,
                        &mut gs.conv_v,
                        cfg.gdp_conv_k,
                    );
                }
                let q_scale = (d_k as f32).sqrt().recip();
                let s_stride = d_v * d_k;
                let head_seq = |h: usize, s_head: &mut [f32], o_out: &mut [f32]| {
                    let kh = h % qkh;
                    let mut k_normed = vec![0.0f32; d_k];
                    let mut gated = vec![0.0f32; d_v];
                    for t in 0..n_tok {
                        let qh = &q_all[t * q_dim + kh * d_k..t * q_dim + (kh + 1) * d_k];
                        let q_inv = (qh.iter().map(|&z| z * z).sum::<f32>() + 1e-6)
                            .sqrt()
                            .recip()
                            * q_scale;
                        let sp = softplus(decay_raw[t * vh + h] + g.dt_bias[h]);
                        let mut log_d = -g.a_log[h].exp() * sp;
                        if let Some(lb) = cfg.decay_lower_bound {
                            log_d = log_d.max(lb);
                        }
                        let d_fac = log_d.exp();
                        for s in s_head.iter_mut() {
                            *s *= d_fac;
                        }
                        for j in 0..nh {
                            let kb = t * k_dim + (kh * nh + j) * d_k;
                            let k_src = &k_all[kb..kb + d_k];
                            let k_inv = (k_src.iter().map(|&z| z * z).sum::<f32>() + 1e-6)
                                .sqrt()
                                .recip();
                            for i in 0..d_k {
                                k_normed[i] = k_src[i] * k_inv;
                            }
                            let b = sigmoid(beta_raw[t * vh * nh + h * nh + j]);
                            let vb = t * v_dim + (h * nh + j) * d_v;
                            let v_src = &v_all[vb..vb + d_v];
                            for dv in 0..d_v {
                                let row = &mut s_head[dv * d_k..(dv + 1) * d_k];
                                let pred: f32 =
                                    row.iter().zip(&k_normed).map(|(a, &b)| a * b).sum();
                                let delta = b * (v_src[dv] - pred);
                                for dk in 0..d_k {
                                    row[dk] += delta * k_normed[dk];
                                }
                            }
                        }
                        let gh = &gate_all[t * g_dim + h * d_v..t * g_dim + (h + 1) * d_v];
                        for dv in 0..d_v {
                            let row = &s_head[dv * d_k..(dv + 1) * d_k];
                            let dot: f32 = row
                                .iter()
                                .zip(qh)
                                .map(|(&s, &qv)| s * (qv * q_inv))
                                .sum();
                            gated[dv] = dot * silu(gh[dv]);
                        }
                        let norm_h = rms_norm(
                            &gated,
                            &g.o_norm[h * d_v..(h + 1) * d_v],
                            cfg.eps,
                            NormStyle::Qwen,
                        );
                        o_out[t * g_dim + h * d_v..t * g_dim + (h + 1) * d_v]
                            .copy_from_slice(&norm_h);
                    }
                };
                match pool {
                    Some(p) if vh >= 4 => {
                        let s_ptr = gs.s.as_mut_ptr() as usize;
                        let o_ptr = o_all.as_mut_ptr() as usize;
                        p.run_rows(vh, &|a, b| {
                            for h in a..b {
                                let s_head = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (s_ptr as *mut f32).add(h * s_stride),
                                        s_stride,
                                    )
                                };
                                let o_slice = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        o_ptr as *mut f32,
                                        n_tok * g_dim,
                                    )
                                };
                                head_seq(h, s_head, o_slice);
                            }
                        });
                    }
                    _ => {
                        for h in 0..vh {
                            head_seq(
                                h,
                                &mut gs.s[h * s_stride..(h + 1) * s_stride],
                                &mut o_all,
                            );
                        }
                    }
                }
                let mut out = vec![0.0f32; n_tok * dim];
                g.wo.matmat(&o_all, n_tok, &mut out, pool);
                out
            }
            (Mixer::Dsa(d), LayerState::Dsa(ds)) => {
                let mut out = Vec::with_capacity(n_tok * dim);
                for t in 0..n_tok {
                    out.extend(dsa_step(
                        d,
                        ds,
                        &x_batch[t * dim..(t + 1) * dim],
                        start + t,
                        cfg,
                        pool,
                    ));
                }
                out
            }
            _ => unreachable!(),
        };

        for t in 0..n_tok {
            let st = &mut streams[t * nr * dim..(t + 1) * nr * dim];
            l.attn_wr.write(
                st,
                &mixer_batch[t * dim..(t + 1) * dim],
                dim,
                cfg.max_forget,
            );
        }

        if let (Some(ffn_wr), Some(post_norm)) = (&l.ffn_wr, &l.post_norm) {
            for t in 0..n_tok {
                let st = &streams[t * nr * dim..(t + 1) * nr * dim];
                ffn_wr.read_norm(
                    st,
                    post_norm,
                    dim,
                    cfg.eps,
                    &mut x_batch[t * dim..(t + 1) * dim],
                );
            }
            let ffn_batch = match &l.ffn {
                FfnBlock::Dense { w1, w2 } => {
                    let inter = w1.rows();
                    let mut h = vec![0.0f32; n_tok * inter];
                    w1.matmat(&x_batch, n_tok, &mut h, pool);
                    for v in h.iter_mut() {
                        *v = clamped_relu2(*v, cfg.clamp_scale);
                    }
                    let mut out = vec![0.0f32; n_tok * dim];
                    w2.matmat(&h, n_tok, &mut out, pool);
                    out
                }
                FfnBlock::Moe(m) => {
                    let lat_dim = cfg.latent_dim;
                    let mut lat_all = vec![0.0f32; n_tok * lat_dim];
                    m.down.matmat(&sc_batch, n_tok, &mut lat_all, pool);

                    let mut by_exp: Vec<Vec<(usize, f32)>> = vec![Vec::new(); cfg.num_experts];
                    for t in 0..n_tok {
                        let picks = route_moe(m, &sc_batch[t * dim..(t + 1) * dim], cfg);
                        for (e, w) in picks {
                            by_exp[e].push((t, w));
                        }
                    }

                    let mut acc_all = vec![0.0f32; n_tok * lat_dim];
                    for (e, list) in by_exp.iter().enumerate() {
                        if list.is_empty() {
                            continue;
                        }
                        let b = list.len();
                        let [w1, w2] = &m.experts[e];
                        let mut x_e = vec![0.0f32; b * lat_dim];
                        for (j, &(t, _)) in list.iter().enumerate() {
                            x_e[j * lat_dim..(j + 1) * lat_dim]
                                .copy_from_slice(&lat_all[t * lat_dim..(t + 1) * lat_dim]);
                        }
                        let inter = w1.rows();
                        let mut h_e = vec![0.0f32; b * inter];
                        w1.matmat(&x_e, b, &mut h_e, pool);
                        for v in h_e.iter_mut() {
                            *v = clamped_relu2(*v, cfg.clamp_scale);
                        }
                        let mut y_e = vec![0.0f32; b * lat_dim];
                        w2.matmat(&h_e, b, &mut y_e, pool);
                        for (j, &(t, w)) in list.iter().enumerate() {
                            let dst = &mut acc_all[t * lat_dim..(t + 1) * lat_dim];
                            let src = &y_e[j * lat_dim..(j + 1) * lat_dim];
                            for (a, &v) in dst.iter_mut().zip(src) {
                                *a += w * v;
                            }
                        }
                    }

                    let mut acc_norm = vec![0.0f32; n_tok * lat_dim];
                    for t in 0..n_tok {
                        let nrm = rms_norm(
                            &acc_all[t * lat_dim..(t + 1) * lat_dim],
                            &m.norm,
                            cfg.eps,
                            NormStyle::Qwen,
                        );
                        acc_norm[t * lat_dim..(t + 1) * lat_dim].copy_from_slice(&nrm);
                    }
                    let mut routed = vec![0.0f32; n_tok * dim];
                    m.up.matmat(&acc_norm, n_tok, &mut routed, pool);

                    let sh_inter = m.shared[0].rows();
                    let mut sh_h = vec![0.0f32; n_tok * sh_inter];
                    m.shared[0].matmat(&x_batch, n_tok, &mut sh_h, pool);
                    for v in sh_h.iter_mut() {
                        *v = clamped_relu2(*v, cfg.clamp_scale);
                    }
                    let mut sh_out = vec![0.0f32; n_tok * dim];
                    m.shared[1].matmat(&sh_h, n_tok, &mut sh_out, pool);
                    for (r, &s) in routed.iter_mut().zip(&sh_out) {
                        *r += s;
                    }
                    routed
                }
                FfnBlock::None => unreachable!(),
            };
            for t in 0..n_tok {
                let st = &mut streams[t * nr * dim..(t + 1) * nr * dim];
                ffn_wr.write(
                    st,
                    &ffn_batch[t * dim..(t + 1) * dim],
                    dim,
                    cfg.max_forget,
                );
            }
        }
    }

    state.pos = start + n_tok;
    let last_st = &streams[(n_tok - 1) * nr * dim..n_tok * nr * dim];
    wide_read(last_st, &globals.wide_readout_logit, dim, &mut tmp_row);
    let final_h = rms_norm(&tmp_row, &globals.norm, cfg.eps, NormStyle::Qwen);
    logits.resize(globals.lm_head.rows(), 0.0);
    globals.lm_head.matvec(&final_h, logits, pool);
    n_tok
}

#[allow(clippy::too_many_arguments)]
pub fn forward_token_cpu(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    token_id: u32,
    position: usize,
    pool: Option<&Pool>,
    logits: &mut Vec<f32>,
    want_logits: bool,
) {
    host_token(globals, layers, cfg, state, token_id, position, pool, logits, want_logits, None);
}

#[allow(clippy::too_many_arguments)]
pub fn forward_prompt_cpu(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    ids: &[u32],
    start: usize,
    pool: Option<&Pool>,
    logits: &mut Vec<f32>,
) -> usize {
    if ids.len() < 2 {
        return 0;
    }
    host_prompt(globals, layers, cfg, state, ids, start, pool, logits, None)
}

/// The positions one conversation may take: `CMF_NC_CTX`, else `CMF_MAX_SEQ`, 16 384 by default. The caches on the
/// card and the pipeline's window are both this long, so a server never promises more than the card keeps.
pub fn context() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        ["CMF_NC_CTX", "CMF_MAX_SEQ"]
            .iter()
            .find_map(|k| std::env::var(k).ok()?.trim().parse::<usize>().ok())
            .map_or(16_384, |n| n.clamp(256, 1 << 20))
    })
}

/// Run `ids` at `start` on the card. It keeps the caches of some conversations: when others have taken this one's place, or a
/// failed call has left it half-written, its tokens are read again first. [`No::Card`] alone leaves them to the host: the card
/// does not take this model at all. Once it has, a failure ends the request ([`State::failed`]), for the processor would read
/// the conversation again for hours, in memory the machine may not have.
#[allow(clippy::too_many_arguments)]
fn card_run(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    ids: &[u32],
    start: usize,
    want_logits: bool,
    logits: &mut Vec<f32>,
    media: Option<&crate::nemochonk_vision::Media>,
) -> Result<(), No> {
    if start == 0 {
        state.on_host = false;
        state.tokens.clear();
        state.mark = 0;
    }
    if crate::gpu::cuda_poisoned().is_some() {
        state.failed = true;
        return Err(No::Failed);
    }
    if state.on_host || state.tokens.len() < start || !crate::gpu::enabled() {
        return Err(No::Card);
    }
    let id = state.sequence_id;
    state.tokens.truncate(start);
    let (mut again, mut lost) = (true, 0);
    let ran = loop {
        let mut ran = Ok(());
        if start > 0 && !crate::gpu::nemochonk_holds(id) {
            tracing::debug!("mistral_large5: the card has lost this conversation, its {start} tokens are read again");
            ran = crate::gpu::nemochonk_run(globals, layers, cfg, id, &state.tokens, 0, false, logits, media);
        }
        match ran.and_then(|()| crate::gpu::nemochonk_run(globals, layers, cfg, id, ids, start, want_logits, logits, media)) {
            // another one has taken its place since
            Err(No::Seat) if lost < 8 => lost += 1,
            Err(No::Failed) if again && start + ids.len() <= context() && crate::gpu::cuda_poisoned().is_none() => again = false,
            r => break r,
        }
    };
    match ran {
        Ok(()) => {
            state.tokens.extend_from_slice(ids);
            state.pos = start + ids.len();
            if want_logits && ids.len() > 1 {
                state.mark = state.pos;
            }
        }
        // the host reads them again
        Err(No::Card) => {}
        Err(e) => {
            state.failed = matches!(e, No::Seat | No::Failed);
            state.tokens.clear();
            state.mark = 0;
        }
    }
    ran
}

/// Fill the host's caches up to `start`: they are empty when the card has run this conversation so far.
fn host_catch_up(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    start: usize,
    pool: Option<&Pool>,
    media: Option<&crate::nemochonk_vision::Media>,
) {
    if start == 0 || (state.on_host && state.pos == start) || state.tokens.len() < start {
        return;
    }
    tracing::warn!("mistral_large5: the card stops at position {start}; the processor reads the conversation again and goes on");
    let past = state.tokens[..start].to_vec();
    host_prompt(globals, layers, cfg, state, &past, 0, pool, &mut Vec::new(), media);
}

#[allow(clippy::too_many_arguments)]
pub fn forward_token(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    token_id: u32,
    position: usize,
    pool: Option<&Pool>,
    logits: &mut Vec<f32>,
    want_logits: bool,
    media: Option<&crate::nemochonk_vision::Media>,
) {
    if card_run(globals, layers, cfg, state, &[token_id], position, want_logits, logits, media) != Err(No::Card) {
        return;
    }
    host_catch_up(globals, layers, cfg, state, position, pool, media);
    host_token(globals, layers, cfg, state, token_id, position, pool, logits, want_logits, media);
}

#[allow(clippy::too_many_arguments)]
pub fn forward_prompt(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    ids: &[u32],
    start: usize,
    pool: Option<&Pool>,
    logits: &mut Vec<f32>,
    media: Option<&crate::nemochonk_vision::Media>,
) -> usize {
    if ids.len() < 2 {
        return 0;
    }
    match card_run(globals, layers, cfg, state, ids, start, true, logits, media) {
        Ok(()) => return ids.len(),
        Err(No::Card) => {}
        Err(_) => return 0,
    }
    host_catch_up(globals, layers, cfg, state, start, pool, media);
    host_prompt(globals, layers, cfg, state, ids, start, pool, logits, media)
}

/// What a draft check costs on this machine, from the rounds so far (each counts for 2 % less with every later one): a line
/// through its time over its rows, the time of a draft, the tokens gained.
#[derive(Clone, Copy, Default)]
pub(crate) struct DraftCost {
    rounds: f32,
    rows: f32,
    rows2: f32,
    ms: f32,
    rows_ms: f32,
    drafts: f32,
    draft_ms: f32,
    tokens: f32,
    /// All the checks' time; the sums above are over those of one window ([`WINDOW`]).
    all_ms: f32,
    /// Checks of more rows, and what they took beyond the others' line.
    wide: f32,
    wide_ms: f32,
    /// Checks of several conversations: their rows never fit in one window, and the line runs through all of them.
    many: bool,
}

/// Rows the cards' products take in one window: a fifth row costs a second one everywhere.
pub(crate) const WINDOW: usize = 4;

/// The logits of a draft check's rows, where the device left them.
#[derive(Default)]
pub enum LogitRows {
    #[default]
    None,
    Own(Vec<f32>),
    /// So many numbers, from the first of these on, of memory the device writes by itself; the next check takes other memory
    /// while this is held.
    Held(std::sync::Arc<dyn HostRows>, usize, usize),
}

impl LogitRows {
    /// The `n` numbers from `from` on.
    pub(crate) fn part(&self, from: usize, n: usize) -> Self {
        match self {
            Self::None => Self::None,
            Self::Own(v) => Self::Own(v[from..from + n].to_vec()),
            Self::Held(m, at, _) => Self::Held(m.clone(), at + from, n),
        }
    }
}

/// Memory of the host a device writes to.
pub trait HostRows: Send + Sync {
    fn floats(&self, n: usize) -> &[f32];
}

impl std::ops::Deref for LogitRows {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        match self {
            Self::None => &[],
            Self::Own(v) => v,
            Self::Held(m, from, n) => &m.floats(from + n)[*from..],
        }
    }
}

/// What a conversation goes on with: the token at hand at `pos`, and drafts its text has given.
pub struct Round {
    pub seq: u64,
    pub pos: usize,
    pub ids: Vec<u32>,
    /// Up to so many drafts of the model's own draft layer, when the text has given none.
    pub own: usize,
    /// So many whatever they cost.
    pub fixed: bool,
    /// The tokens the card picks, and no logits.
    pub greedy: bool,
}

/// A round's rows as the model sees them.
pub struct Check {
    /// The token at hand, and the drafts after it.
    pub ids: Vec<u32>,
    /// The pick after each, or the logits.
    pub picks: Vec<u32>,
    pub logits: LogitRows,
    /// The draft layer's chances of its drafts.
    pub chances: Vec<f32>,
}


impl DraftCost {
    pub(crate) const NONE: Self = Self {
        rounds: 0.0,
        rows: 0.0,
        rows2: 0.0,
        ms: 0.0,
        rows_ms: 0.0,
        drafts: 0.0,
        draft_ms: 0.0,
        tokens: 0.0,
        all_ms: 0.0,
        wide: 0.0,
        wide_ms: 0.0,
        many: false,
    };
    pub(crate) const MANY: Self = Self { many: true, ..Self::NONE };

    pub(crate) fn add(&mut self, rows: usize, ms: f32, drafts: usize, draft_ms: f32, tokens: usize) {
        let mean = self.ms / self.rounds.max(1.0);
        if ms * 4.0 < mean {
            // the rounds so far waited for the disk
            *self = Self { many: self.many, ..Self::NONE };
        } else if self.rounds > 4.0 && ms > 4.0 * mean {
            return;
        }
        for v in [
            &mut self.rounds,
            &mut self.rows,
            &mut self.rows2,
            &mut self.ms,
            &mut self.rows_ms,
            &mut self.drafts,
            &mut self.draft_ms,
            &mut self.tokens,
            &mut self.all_ms,
        ] {
            *v *= 0.98;
        }
        let n = rows as f32;
        if rows > WINDOW && !self.many {
            let k = self.rounds.max(1.0);
            let line = self.ms / k + self.row_ms() * (n - self.rows / k);
            (self.wide, self.wide_ms) = (0.9 * self.wide + 1.0, 0.9 * self.wide_ms + ms - line);
        } else {
            self.rounds += 1.0;
            self.rows += n;
            self.rows2 += n * n;
            self.ms += ms;
            self.rows_ms += n * ms;
        }
        self.all_ms += ms;
        self.drafts += drafts as f32;
        self.draft_ms += draft_ms;
        self.tokens += tokens as f32;
    }

    /// What one more row of a check takes.
    fn row_ms(&self) -> f32 {
        let mean = self.ms / self.rounds.max(1.0);
        let spread = self.rows2 - self.rows * self.rows / self.rounds.max(1.0);
        // rounds all of one size say nothing about a row
        let row = match spread > 0.05 * self.rounds {
            true => (self.rows_ms - self.rows * self.ms / self.rounds.max(1.0)) / spread,
            false => 0.1 * mean,
        };
        row.clamp(0.02 * mean, 0.5 * mean)
    }

    /// What the first row past [`WINDOW`] takes beside that.
    fn step_ms(&self) -> f32 {
        (self.wide_ms / (self.wide + 1.0)).max(0.0)
    }

    /// What one more row of a check, one more draft and the first row past [`WINDOW`] cost, in tokens that the same time
    /// gives without them.
    pub(crate) fn shares(&self) -> (f32, f32, f32) {
        if self.rounds < 8.0 {
            return (0.15, 0.15, 0.0);
        }
        let speed = self.tokens / (self.all_ms + self.draft_ms);
        let share = |ms: f32| (ms * speed).clamp(0.03, 0.9);
        (share(self.row_ms()), share(self.draft_ms / self.drafts.max(1.0)), self.step_ms() * speed)
    }

    /// In ms: a check of one draft, every draft more, the first row past [`WINDOW`], and the making of a draft. None: too few
    /// checks so far.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn times(&self) -> Option<[f32; 4]> {
        if self.rounds < 8.0 {
            return None;
        }
        let row = self.row_ms();
        let two = (self.ms + row * (2.0 * self.rounds - self.rows)) / self.rounds;
        Some([two, row, self.step_ms(), self.draft_ms / self.drafts.max(1.0)])
    }

    /// The share of a row as [`Self::shares`] has it, when a check carries a row for each of `others` conversations as well:
    /// the rest of its time is theirs too, and a draft has to be the likelier to hold.
    pub(crate) fn row_beside(&self, others: usize) -> f32 {
        let k = others as f32;
        if self.rounds < 8.0 {
            return (0.15 + 0.15 * k).min(0.75);
        }
        let row = self.row_ms();
        let (ms, tokens) = ((self.all_ms + self.draft_ms) / self.rounds, self.tokens / self.rounds);
        (row * (tokens + k) / (ms + k * row)).clamp(0.03, 0.95)
    }

    /// How many of the drafts a check should take: each is worth its chance and costs a row, and past [`WINDOW`] the rows
    /// have to earn the second window together.
    pub(crate) fn worth(chances: &[f32], row: f32, step: f32) -> usize {
        let (mut sum, mut best) = (0.0f32, (0.0f32, 0usize));
        for (i, p) in chances.iter().enumerate() {
            sum += p - row - if i + 2 == WINDOW + 1 { step } else { 0.0 };
            if sum > best.0 {
                best = (sum, i + 1);
            }
        }
        best.1.max(1)
    }
}

pub struct SpecRound {
    pub drafted: usize,
    pub accepted: Vec<u32>,
    pub logits: Vec<f32>,
    pub bonus: Option<u32>,
}

pub type SpecPick<'a> = &'a mut dyn FnMut(&[f32], &[u32]) -> u32;

pub(crate) fn nc_lookup_continuation(seq: &[u32], min_len: usize, want: usize) -> Vec<u32> {
    const CAP: usize = 32;
    let n = seq.len();
    if want == 0 || min_len == 0 || n <= min_len {
        return Vec::new();
    }
    let last = seq[n - 1];
    let mut best = (0usize, 0usize);
    for p in (0..n - 1).rev() {
        if seq[p] != last {
            continue;
        }
        let mut l = 1;
        while l < CAP && l <= p && seq[p - l] == seq[n - 1 - l] {
            l += 1;
        }
        if l > best.0 {
            best = (l, p);
            if l == CAP {
                break;
            }
        }
    }
    if best.0 < min_len {
        return Vec::new();
    }
    let from = best.1 + 1;
    seq[from..(from + want).min(n)].to_vec()
}

/// CPU reference for a single NemoChonk MTP step (used by parity tests).
/// Returns `(new_h, logits)`.
#[allow(clippy::too_many_arguments)]
pub fn mtp_step_cpu(
    g: &Globals,
    mtp: &MtpHead,
    cfg: &Cfg,
    dsa_state: &mut DsaState,
    h_in: &[f32],
    emb: &[f32],
    pos: usize,
    pool: Option<&Pool>,
    want_logits: bool,
) -> (Vec<f32>, Vec<f32>) {
    let dim = cfg.dim;
    let h_first = std::env::var("CMF_NC_MTP_ORDER").as_deref() == Ok("he");
    let ne = rms_norm(emb, &mtp.norm_e, cfg.eps, NormStyle::Qwen);
    let nh = rms_norm(h_in, &mtp.norm_h, cfg.eps, NormStyle::Qwen);
    let mut cat = Vec::with_capacity(2 * dim);
    if h_first {
        cat.extend_from_slice(&nh);
        cat.extend_from_slice(&ne);
    } else {
        cat.extend_from_slice(&ne);
        cat.extend_from_slice(&nh);
    }
    let mut x = vec![0.0f32; dim];
    mtp.linear.matvec(&cat, &mut x, pool);

    let ax = rms_norm(&x, &mtp.attn_norm, cfg.eps, NormStyle::Qwen);
    let ao = dsa_step(&mtp.dsa, dsa_state, &ax, pos, cfg, pool);
    for (xv, &av) in x.iter_mut().zip(&ao) {
        *xv += av;
    }

    let fx = rms_norm(&x, &mtp.ffn_norm, cfg.eps, NormStyle::Qwen);
    let fo = moe_step_single(&mtp.moe, &fx, &fx, cfg, pool);
    for (xv, &fv) in x.iter_mut().zip(&fo) {
        *xv += fv;
    }

    let mut logits = Vec::new();
    if want_logits {
        let on = rms_norm(&x, &mtp.norm, cfg.eps, NormStyle::Qwen);
        logits.resize(g.lm_head.rows(), 0.0);
        g.lm_head.matvec(&on, &mut logits, pool);
    }
    (x, logits)
}

#[allow(clippy::too_many_arguments)]
pub fn spec_round(
    globals: &Globals,
    layers: &[Layer],
    cfg: &Cfg,
    state: &mut State,
    next_pos: usize,
    all_ids: &[u32],
    budget: usize,
    is_stop: &dyn Fn(u32) -> bool,
    mut pick: Option<SpecPick<'_>>,
) -> Option<SpecRound> {
    if !(crate::gpu::cuda_active() || crate::gpu::wgpu_active())
        || crate::gpu::cuda_poisoned().is_some()
        || std::env::var("CMF_NC_SPEC").as_deref() == Ok("0")
        || std::env::var("CMF_MTP").as_deref() == Ok("0")
        || next_pos == 0
        || all_ids.len() != next_pos + 1
        || budget == 0
    {
        return None;
    }
    let has_mtp = crate::gpu::nemochonk_has_mtp(globals);
    let several = talks::talks() > 1;
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
    let min_len = env("CMF_NC_SPEC_MIN").map_or(if has_mtp || state.spec_rest > 0 { 3 } else { 2 }, |m| m.max(1));
    // beside other conversations a round has room for a few drafts of each
    let wide = if state.spec_wide && !several { 7 } else { 3 };
    let want_lookup = env("CMF_NC_SPEC_K").map_or(wide, |k| k.clamp(1, 7)).min(budget).min(7);
    let t_round0 = std::time::Instant::now();
    let mut ids = vec![all_ids[next_pos]];
    ids.extend(nc_lookup_continuation(all_ids, min_len, want_lookup));
    let fixed_mtp_k = env("CMF_NC_MTP_K").map(|k| k.clamp(1, 7));
    // the depth goes by the layer's own chances and by what a row costs here; `CMF_NC_MTP_ADAPT=0`: always the file's depth
    let by_chance = fixed_mtp_k.is_none() && std::env::var("CMF_NC_MTP_ADAPT").as_deref() != Ok("0");
    if has_mtp && ids.len() == 2 && !state.spec_wide && fixed_mtp_k != Some(1) {
        ids.truncate(1);
    }
    let own = match &globals.mtp {
        Some(mtp) if has_mtp => {
            let most = env("CMF_NC_MTP_MAX_K").map_or(5, |k| k.clamp(1, 7));
            fixed_mtp_k.unwrap_or(if by_chance { most } else { mtp.depth }).min(budget).min(7)
        }
        _ => 0,
    };
    if ids.len() == 1 && own == 0 {
        return None;
    }
    let greedy = pick.is_none();
    let round = Round { seq: state.sequence_id, pos: next_pos, ids, own, fixed: !by_chance, greedy };
    // whoever fails here is read again by the plain step that follows
    let check = crate::gpu::nemochonk_round(globals, layers, cfg, round).ok()?;
    let t_step_ms = t_round0.elapsed().as_secs_f64() * 1e3;
    let vocab = globals.lm_head.rows();
    let (drafts, k) = (&check.ids[1..], check.ids.len() - 1);
    let mut accepted = Vec::with_capacity(k);
    let mut bonus = 0u32;
    for i in 0..=k {
        let tok = match pick.as_mut() {
            Some(draw) => draw(&check.logits[i * vocab..(i + 1) * vocab], &accepted),
            None => check.picks[i],
        };
        if i < k && tok == drafts[i] && !is_stop(tok) {
            accepted.push(tok);
        } else {
            bonus = tok;
            break;
        }
    }
    let t_drawn_ms = t_round0.elapsed().as_secs_f64() * 1e3;
    let (a, told) = (accepted.len(), check.chances);
    // the next check takes the memory of these again
    drop(check.logits);
    crate::gpu::nemochonk_drew(globals, layers, cfg, state.sequence_id, a + 1);
    state.pos = next_pos + a + 1;
    state.tokens.push(all_ids[next_pos]);
    state.tokens.extend_from_slice(&accepted);

    if told.is_empty() && k > 0 {
        state.spec_wide = a == k && k >= 3;
        state.spec_gain = 0.8 * state.spec_gain + 0.2 * (a as f32);
        if a == 0 && state.spec_gain < 0.35 {
            state.spec_rest = 8;
        } else if a >= 2 {
            state.spec_rest = 0;
        } else {
            state.spec_rest = state.spec_rest.saturating_sub(1);
        }
    }

    if std::env::var("CMF_NC_SPEC_PROF").as_deref() == Ok("1") {
        let tot_ms = t_round0.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "[nc-spec] src={} pos={next_pos} k={k} accepted={a} chances={told:.3?} (tot={tot_ms:.1} ms, eff={:.1} tok/s; round={t_step_ms:.2}, draw={:.2}, keep={:.2} ms, since the last round {:.2} ms)",
            if told.is_empty() { "lookup" } else { "mtp" },
            1e3 * (a + 1) as f64 / tot_ms.max(1e-3),
            t_drawn_ms - t_step_ms,
            tot_ms - t_drawn_ms,
            {
                static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
                let last = LAST.lock().unwrap().replace(std::time::Instant::now());
                last.map_or(0.0, |l| (l.elapsed().as_secs_f64() * 1e3 - tot_ms).max(0.0))
            }
        );
    }

    Some(SpecRound {
        drafted: k,
        accepted,
        logits: Vec::new(),
        bonus: Some(bonus),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_draft_row_costs_what_the_checks_say() {
        let mut cost = DraftCost::default();
        // the first answers after a start wait for the disk
        for ms in [30_000.0, 900.0] {
            cost.add(3, ms, 2, 5.0, 2);
        }
        for i in 0..200 {
            let rows = 2 + i % 3;
            cost.add(rows, 20.0 + 5.0 * rows as f32, rows - 1, 2.0 * (rows - 1) as f32, 2);
            if i % 50 == 20 {
                cost.add(2, 700.0, 1, 2.0, 1);
            }
        }
        // 35 ms a check, 4 ms of drafts, two tokens
        let (row, draft, step) = cost.shares();
        assert!((row - 5.0 * 2.0 / 39.0).abs() < 0.01, "{row}");
        assert!((draft - 2.0 * 2.0 / 39.0).abs() < 0.01, "{draft}");
        assert_eq!(step, 0.0);
        let [two, more, wide, made] = cost.times().unwrap();
        assert!((two - 30.0).abs() < 0.3 && (more - 5.0).abs() < 0.2 && wide == 0.0 && (made - 2.0).abs() < 0.05, "{two} {more} {made}");
    }

    #[test]
    fn a_second_window_has_to_be_earned() {
        let mut cost = DraftCost::default();
        for i in 0..400 {
            let rows = 2 + i % 5;
            let ms = 20.0 + 5.0 * rows as f32 + if rows > WINDOW { 10.0 } else { 0.0 };
            cost.add(rows, ms, rows - 1, 1.0 * (rows - 1) as f32, 2);
        }
        assert!((cost.row_ms() - 5.0).abs() < 1.0 && (cost.step_ms() - 10.0).abs() < 2.5, "{} {}", cost.row_ms(), cost.step_ms());
        assert_eq!(DraftCost::worth(&[0.9, 0.8, 0.7, 0.6, 0.2], 0.25, 0.5), 3);
        assert_eq!(DraftCost::worth(&[0.99, 0.97, 0.95, 0.9, 0.85], 0.25, 0.5), 5);
        assert_eq!(DraftCost::worth(&[0.9, 0.2, 0.1], 0.25, 0.0), 1);
        assert_eq!(DraftCost::worth(&[0.1], 0.25, 0.0), 1);
    }
}
