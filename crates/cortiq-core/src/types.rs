//! Core types for CMF format.

use serde::{Deserialize, Serialize};

/// Per-tensor storage dtype. IDs are shared with the `.vmfc` directory
/// encoding and must never be reused for a different meaning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum TensorDtype {
    F32 = 0,
    F16 = 1,
    Bf16 = 2,
    Q8Row = 3,
    Q4Block = 4,
    Mix84 = 5,
    U8 = 6,
    Q4Col = 7,
    Vbit = 8,
    Q8_2f = 9,
    /// Vbit with an explicit row-offset table (roadmap §4.2): same bit
    /// packing and grouped f16 scales as `Vbit`, plus
    /// `row_offsets[rows+1]` (u32, relative to the packed area) between
    /// the scales and the packed rows — O(1) row access straight from
    /// the file, no load-time prefix scan. New id on purpose: the byte
    /// semantics of `Vbit = 8` must never change.
    VbitRo = 10,
    /// q4 with interleaved per-group tiles (roadmap §4.3):
    /// `repeat per 32-group { f16 scale; 16B packed nibbles }` — one
    /// sequential memory stream instead of two distant ones (nibbles…,
    /// scales…). Measured kernel-level: ×1.66 on Apple Silicon, ×1.13
    /// on AVX2. 2-D tensors with cols % 32 == 0 only. New id — the
    /// byte semantics of `Q4Block = 4` never change.
    Q4Tiled = 11,
    /// 1-bit binary weights (roadmap: 1-bit-TRAINED models — Bonsai /
    /// BitNet class; as post-training quantization of a normal model
    /// this destroys quality, so converters expose it only as an
    /// explicit opt-in). Tiled like `q4_tiled`: `repeat per 32-group
    /// { f16 scale; 4B bits }` — 6 bytes per 32 weights (1.5 bits/w),
    /// one sequential stream. Bit k of byte j (LSB-first) is weight
    /// j·8+k of the group; value = scale · (2·bit − 1) ∈ {−s, +s}.
    /// 2-D tensors with cols % 32 == 0 only.
    Q1 = 12,
    /// 1-bit PTQ with a sparse high-precision outlier overlay (error-feedback
    /// transfer / SpQR-style): a `Q1` base (per 32-group `[f16 scale][4B
    /// bits]`, outliers excluded from the scale) followed by
    /// `[u32 count]` then `count × [u32 flat-index][f16 value]` — the
    /// salient weights the two-field mask kept at full precision, restored
    /// verbatim at dequant. Variable length (the count self-describes), so
    /// `expected_nbytes` returns None and the reader trusts the stored
    /// span. Lets a NORMAL checkpoint survive 1-bit where plain `q1` cannot.
    Q1S = 13,
    /// Ternary (BitNet b1.58-style) `{−s, 0, +s}` with a sparse outlier
    /// overlay. Per 32-group `[f16 scale][7B : base-3 codes, 5 ternary
    /// values/byte since 3^5 = 243 ≤ 256]` (code 0 → 0, 1 → +s, 2 → −s;
    /// ~2.25 bpw) then a per-row overlay `[u32 row_ptr[rows+1]][(u16 col,
    /// f16 value)]` grouped by row (row `r`'s outliers are
    /// `[row_ptr[r], row_ptr[r+1])`; `col` is a within-row index, so `cols`
    /// must fit `u16`) — 4 B/outlier, no binary search. Capturing the many
    /// near-zero weights exactly is the decisive PTQ win over binary. Variable
    /// length.
    Q1T = 14,
    /// q4 tiled with PREDICTED scales: the same nibbles as `Q4Tiled`, but
    /// a tile's scale is a 5-bit code into a per-row geometric ladder
    /// instead of a standalone f16 — 4.17 bits/weight against 4.50, i.e.
    /// 7.3% off every q4t tensor.
    ///
    /// `[nibbles: rows·gpr·16][row params: rows × (f16 lo, f16 step)]
    ///  [codes: rows × ceil(gpr·5/8), 5-bit LSB-first, row-aligned]`
    ///
    /// Scale of tile `g` in row `r` is `2^(lo[r] + code·step[r])`, so a
    /// kernel expands one row's 32-entry ladder once (a single exp2 and
    /// 31 multiplies) and then reads scales by table lookup. `lo`/`step`
    /// come from the row's exact min/max log-scale, so no code is ever out
    /// of range and the format needs no escape hatch.
    ///
    /// Quantizing the SAME fp32 weights both ways, q4tp's error against the
    /// source is 9.71% where q4t's is 9.71% — a 0.1% relative increase at
    /// the median within-row scale spread measured on KAT-Coder-V2.5 (1.27
    /// in log2), 0.3% at its 90th percentile, 0.8% past the tail. A coarser
    /// scale barely matters because the nibbles simply re-round against it;
    /// the 4-bit grid dominates the error either way. (Comparing q4tp to
    /// q4t's OUTPUT instead reads ~1.1% RMS, but that measures the distance
    /// between two representations, not a loss of accuracy.)
    ///
    /// A per-tensor Lloyd codebook was measured and rejected (0.0576% vs
    /// 0.0591% NMSE at 4 bits): within a row the log-scales are close to
    /// uniform, so the ladder gains nothing from being non-uniform.
    /// Nibbles are 16 B and therefore BETTER aligned than q4t's 18 B
    /// stride. 2-D tensors with cols % 32 == 0 only.
    Q4TiledP = 15,
    /// 2-bit tiles with the `q4tp` predicted per-row scale ladder: the
    /// params/codes side planes are byte-identical to `Q4TiledP`; only the
    /// weight plane shrinks to 8 B per 32-weight group (4 weights/byte,
    /// LSB-first). Code c ∈ 0..4 → (c − 1.5)·s. 2-D, cols % 32 == 0.
    /// Built for MoE experts in the Escha-W2 size class.
    Q2TiledP = 16,
    /// Raw little-endian `u32` words (spec §9.5.2: a lookup record's
    /// `keys.entry` table): `n × 4` bytes, no quantisation, never loaded
    /// as a matrix. Like `U8 = 6` (raw bytes, `n × 1`), a fixed-size
    /// payload that `expected_nbytes` checks and no kernel decodes.
    U32 = 17,
    /// Raw little-endian `u64` words (spec §9.5.2: a lookup record's
    /// `keys.hash` and `entries.off` tables): `n × 8` bytes, raw.
    U64 = 18,
    /// Binary low-rank weights (`blr`, docs/BLR_NVG.md §2): `P ∈ {1,2}`
    /// paths `diag(h)·S_U·diag(ℓ)·S_Vᵀ·diag(g)` with packed ±1 sign bits and
    /// f16 scales (the factorization layout of LittleBit, Lee et al. 2025).
    /// Self-describing variable-length payload (16-byte header with the
    /// rank); the directory keeps the logical `[d_out, d_in]` shape. Id and
    /// bytes match the research branch's `lb` files.
    #[serde(rename = "blr")]
    BinaryLowRank = 19,
    /// 1-bit binary weights with ONE f16 scale per 128-weight group — the
    /// native group of 1-bit-trained checkpoints (Bonsai class). A `q1`
    /// file of such a model stores every 128-group scale four times (once
    /// per 32-tile, 99.997 % byte-identical on Bonsai-1.7B); this dtype
    /// keeps exactly that information at 1.125 bits/weight instead of 1.5.
    ///
    /// `[sign bits: rows · cols/8][f16 scales: rows · cols/128]` — planes,
    /// not tiles, so each group's 16 sign bytes are 16-byte aligned for
    /// vector loads (tiles would be 18 B). Bit k of byte j (LSB-first) is
    /// weight j·8+k of the row; value = scale · (2·bit − 1) ∈ {−s, +s}:
    /// the bit plane of a row is byte-identical to the concatenated bit
    /// fields of the same row's `q1` tiles. 2-D tensors with
    /// cols % 128 == 0 only.
    #[serde(rename = "q1g")]
    Q1G = 20,
    /// OCP Microscaling MXFP4 (OCP MX v1.0): FP4 E2M1 elements (1 sign, 2
    /// exponent, 1 mantissa bit, bias 1 — magnitudes {0, 0.5, 1, 1.5, 2,
    /// 3, 4, 6}) with ONE E8M0 scale byte per 32 consecutive elements of a
    /// row (scale `2^(e−127)`, `e = 255` is NaN). 4.25 bits/weight.
    ///
    /// `[codes: rows · cols/2][scales: rows · cols/32]` — two planes, like
    /// `Q1G`. Byte `j` of a row's code plane holds elements `2j` (LOW
    /// nibble) and `2j+1` (high nibble): the OCP/DeepSeek-V4 packing, so a
    /// source checkpoint's FP4 `[rows, cols/2]` bytes and its E8M0
    /// `[rows, cols/32]` scales ARE the two planes — a lossless re-pack is
    /// a concatenation. A group's 16 code bytes are 16-byte aligned (the
    /// plane starts at the payload start). 2-D tensors with
    /// cols % 32 == 0 only.
    #[serde(rename = "mxfp4")]
    Mxfp4 = 21,
    /// NVIDIA NVFP4: FP4 E2M1 elements with ONE unsigned E4M3 scale byte per
    /// 16 consecutive elements of a row and one f32 scale per tensor
    /// (`crate::nvfp4`). 4.5 bits/weight.
    ///
    /// `[codes: rows · cols/2][scales: rows · cols/16][global: f32]` — the
    /// `mxfp4` code plane, a 16-element UE4M3 scale plane and the tensor
    /// factor last. Value = `E2M1(code) · UE4M3(scale) · global`. ggml's
    /// `block_nvfp4` re-packs into it without touching a value. 2-D tensors
    /// with cols % 16 == 0 only.
    #[serde(rename = "nvfp4")]
    Nvfp4 = 22,
}

impl TensorDtype {
    pub fn from_id(id: u8) -> Option<Self> {
        Some(match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Bf16,
            3 => Self::Q8Row,
            4 => Self::Q4Block,
            5 => Self::Mix84,
            6 => Self::U8,
            7 => Self::Q4Col,
            8 => Self::Vbit,
            9 => Self::Q8_2f,
            10 => Self::VbitRo,
            11 => Self::Q4Tiled,
            12 => Self::Q1,
            13 => Self::Q1S,
            14 => Self::Q1T,
            15 => Self::Q4TiledP,
            16 => Self::Q2TiledP,
            17 => Self::U32,
            18 => Self::U64,
            19 => Self::BinaryLowRank,
            20 => Self::Q1G,
            21 => Self::Mxfp4,
            22 => Self::Nvfp4,
            _ => return None,
        })
    }

    /// Raw integer / byte tensors (`u8`, `u32`, `u64`): fixed-size
    /// little-endian payloads that carry tables, not weights — no
    /// quantisation, never decoded into f32 (`is_supported` is false).
    pub fn is_raw(self) -> bool {
        matches!(self, Self::U8 | Self::U32 | Self::U64)
    }

    pub fn id(self) -> u8 {
        self as u8
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::Q8Row => "q8_row",
            Self::Q4Block => "q4_block",
            Self::Mix84 => "mix8_4",
            Self::U8 => "u8",
            Self::Q4Col => "q4_col",
            Self::Vbit => "vbit",
            Self::Q8_2f => "q8_2f",
            Self::VbitRo => "vbit_ro",
            Self::Q4Tiled => "q4_tiled",
            Self::Q1 => "q1",
            Self::Q1S => "q1s",
            Self::Q1T => "q1t",
            Self::Q4TiledP => "q4tp",
            Self::Q2TiledP => "q2tp",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::BinaryLowRank => "blr",
            Self::Q1G => "q1g",
            Self::Mxfp4 => "mxfp4",
            Self::Nvfp4 => "nvfp4",
        }
    }

    /// Dtypes the current runtime can decode into f32.
    /// (Vbit was missing here long after the fused kernels and
    /// `dequant_vbit` shipped — roadmap §4.9.)
    pub fn is_supported(self) -> bool {
        matches!(
            self,
            Self::F32
                | Self::F16
                | Self::Bf16
                | Self::Q8Row
                | Self::Q4Block
                | Self::Q8_2f
                | Self::Vbit
                | Self::VbitRo
                | Self::Q4Tiled
                | Self::Q1
                | Self::Q1S
                | Self::Q1T
                | Self::Q1G
                | Self::Q4TiledP
                | Self::Q2TiledP
                | Self::BinaryLowRank
                | Self::Mxfp4
                | Self::Nvfp4
        )
    }
}

/// File-level default quantization (informational; per-tensor truth
/// lives in the tensor directory).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantType {
    #[serde(rename = "Q8_ROW")]
    Q8Row,
    #[serde(rename = "Q4_BLOCK")]
    Q4Block,
    #[serde(rename = "Q8_2F")]
    Q8_2f,
    #[serde(rename = "VBIT")]
    Vbit,
    BF16,
    F16,
    F32,
}

/// RMS-norm weight semantics. Gemma applies `x̂·(1+w)`, Qwen/Llama `x̂·w`.
/// Getting this wrong corrupts every normalization in the forward pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum NormStyle {
    #[default]
    Qwen,
    Gemma,
}

/// Layer type in hybrid architecture (Qwen3.5-style).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayerType {
    /// Standard multi-head attention (Q/K/V/O projections)
    FullAttention,
    /// Standard GQA restricted to a causal sliding window. It remains a
    /// full-attention operator; the distinct tag preserves an explicit,
    /// potentially irregular per-layer schedule (Laguna).
    SlidingAttention,
    /// Linear attention (executed by the canonical linear core;
    /// original operator, e.g. GatedDeltaNet, is folded at convert time)
    LinearAttention,
    /// Gated short convolution mixer (LFM2 / LFM2-MoE): in_proj → (B,C,x)
    /// gates + a causal depthwise conv1d over recent tokens, no KV cache.
    /// `linear_conv_kernel_dim` carries the kernel width.
    ShortConv,
    /// Kimi Delta Attention (Kimi Linear / Kimi-K3): delta rule with a
    /// PER-CHANNEL log decay (diagonal, vs GDN's per-head scalar),
    /// separate q/k/v projections each behind its own causal short
    /// convolution, and a sigmoid-gated output RMSNorm. Geometry rides
    /// the `linear_*` fields; state = 3 conv rings + S[h·dk·dv].
    Kda,
    /// Natively BOUNDED softmax attention (Embryo-O1 anchor): a trained
    /// operator whose state is a fixed-size record derived from the
    /// header — `anchor_core.window` exact keys in a ring plus
    /// `anchor_core.sink` TRAINED sink key/value vectors (weights, not
    /// positions) — identical in prefill, decode and across turns. It is
    /// NOT a masked full-attention layer: a reader must never run it over
    /// a growing KV. The variant is deliberately new (rather than
    /// `SlidingAttention` + a flag) so a reader that predates it fails
    /// to parse the header instead of executing the wrong operator.
    /// `arch.anchor_core` is mandatory whenever this variant appears.
    BoundedAttention,
}

/// Multi-token-prediction head carried by the file (DeepSeek/Qwen-MTP
/// style). Tensors live under `model.mtp.*` (see spec §2.1); the head
/// shares the embedding and lm_head with the main model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MtpConfig {
    /// Number of MTP transformer blocks (`model.mtp.layers.{i}.*`).
    pub num_layers: usize,
    /// Tensor-derived dense FFN intermediate width for each MTP block.
    ///
    /// The draft is allowed to be narrower than the trunk after physical
    /// compaction, so this deliberately is not inferred from
    /// [`ModelArch::intermediate_size`]. `None` preserves legacy files whose
    /// header did not record the per-draft width; loaders then obtain it from
    /// the checked tensor triple.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ffn_intermediate_sizes: Option<Vec<usize>>,
    #[serde(default = "default_true")]
    pub share_lm_head: bool,
    #[serde(default = "default_true")]
    pub share_embed: bool,
}

fn default_true() -> bool {
    true
}

/// Mixture-of-Experts FFN descriptor (Qwen2-MoE / Qwen3-MoE family).
/// Which layers are MoE is decided by tensor presence: a layer is MoE
/// iff its router `model.layers.{i}.mlp.gate.weight` is in the
/// directory (dense fallback layers keep `mlp.{gate,up,down}_proj`).
/// Experts are ordinary directory entries
/// (`…mlp.experts.{e}.{gate,up,down}_proj.weight`) — each may carry its
/// own dtype, which is what per-expert bit allocation (P15 claim 12)
/// rides on.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoeConfig {
    pub num_experts: usize,
    /// Experts activated per token (`num_experts_per_tok`).
    pub top_k: usize,
    /// Intermediate size of each routed expert.
    pub moe_intermediate_size: usize,
    /// Renormalize the top-k probabilities to sum to 1 (Qwen3-MoE).
    #[serde(default)]
    pub norm_topk_prob: bool,
    /// Qwen2-MoE always-on shared expert (None = absent, Qwen3-MoE).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_expert_intermediate_size: Option<usize>,
    /// Router scores each expert with a sigmoid instead of a softmax over
    /// all experts (LFM2-MoE / DeepSeek-V3 `noaux_tc`). Selection may add a
    /// per-expert bias (`mlp.expert_bias`) for the top-k choice while the
    /// gathered weights come from the *unbiased* sigmoid scores. False =
    /// classic Qwen softmax routing (bit-identical to the historical path).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub router_sigmoid: bool,
    /// Top-k weights are multiplied by this after the optional renorm
    /// (LFM2-MoE `routed_scaling_factor`). None = 1.0 (no scaling).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routed_scaling_factor: Option<f32>,
    /// Cortiq Embryo: experts are chosen by RESONANCE with per-expert
    /// descriptors (`mlp.desc.mu` [E,H], optional `mlp.desc.u` [E,K,H],
    /// `mlp.desc.bias` [E]) — argmin of the reconstruction error minus the
    /// bias, weight 1 — instead of a learned gate (P1: router-is-coarse-MoE).
    /// `mlp.gate.weight` is a schema placeholder and never read.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub router_resonance: bool,
}

/// Optional YaRN parameters for the model's global RoPE profile.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct YarnConfig {
    pub factor: f32,
    pub original_max_position_embeddings: usize,
    #[serde(default = "default_yarn_beta_fast")]
    pub beta_fast: f32,
    #[serde(default = "default_yarn_beta_slow")]
    pub beta_slow: f32,
    #[serde(default = "default_one")]
    pub attention_factor: f32,
    /// DeepSeek-V2 YaRN: softmax-scale correction exponent base
    /// (`mscale_all_dim`); the loader folds
    /// (0.1·m·ln(factor)+1)² into the attention scale. 0 = off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mscale_all_dim: Option<f32>,
}

/// DeepSeek-V2 Multi-head Latent Attention geometry (spec: additive
/// header block; tensors ride under their HF names).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MlaConfig {
    pub kv_lora_rank: usize,
    pub qk_rope_head_dim: usize,
    pub qk_nope_head_dim: usize,
    pub v_head_dim: usize,
    /// Present on the big V2/V3 (compressed q); Lite projects q directly.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub q_lora_rank: Option<usize>,
    /// Kimi Linear NoPE: full-attention layers apply NO rotary at all
    /// (the KDA layers carry position). The [rope|nope] head layout is
    /// kept; only the rotation is skipped.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub nope: bool,
}

fn default_yarn_beta_fast() -> f32 {
    32.0
}

fn default_yarn_beta_slow() -> f32 {
    1.0
}

/// Gemma-3n (E-series) stack geometry: AltUp replicas, LAuReL rank,
/// per-layer embeddings, KV sharing and the activation-sparsity
/// schedule. Presence of this block switches the runtime to the
/// dedicated gemma-3n forward.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct G3nConfig {
    pub altup_num_inputs: usize,
    pub laurel_rank: usize,
    /// hidden_size_per_layer_input (PLE width per layer).
    pub ple_dim: usize,
    /// vocab_size_per_layer_input — ids past it contribute zero PLE.
    pub ple_vocab: usize,
    /// The LAST n layers reuse the KV of the last non-shared layer of
    /// their own attention type.
    pub num_kv_shared_layers: usize,
    /// Per-layer gaussian-top-k sparsity (0 = dense).
    pub activation_sparsity: Vec<f32>,
}

/// Qwen3.8-Flash-Next (`qwen4_exp`) text-stack geometry. The family uses
/// four hyper-connection streams, block-sparse QSA, GDN and a deterministic
/// n-gram/PLE side path. Keeping these values in the CMF header makes the
/// same q4tp file portable across CPU and every GPU backend.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4ExpConfig {
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    /// One-indexed layer ids, matching the upstream configuration.
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: usize,
    pub make_ngram_vocab_size_divisible_by: usize,
    pub split_ngram_parts: usize,
    pub seed: u64,
    /// Latent MoE (Edge0): the routed experts read and write a
    /// `latent_dim`-wide copy of the token, through `latent_groups` D/U
    /// pairs per layer (`mlp.latent_down` / `mlp.latent_up`, the expert's
    /// group in `mlp.latent_groups`). Absent: experts at full width.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latent_dim: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latent_groups: Option<usize>,
}

/// Block-diffusion text generation (Clover, `clover_moe`): the model does not
/// predict the next token; it fills a block of `block_size` mask tokens over a
/// causal clean prefix, a few positions per denoising step (LowConfidence:
/// every masked position whose top-1 probability exceeds `threshold`, or the
/// single most confident one), then replays the resolved block causally into
/// the prefix state. During a block preview the GDN layers run their
/// bidirectional block operator (right convolution + softmax local memory
/// over the read-only clean state), full attention is bidirectional inside the
/// block, and each MoE layer routes only among the experts covering
/// `coreset_top_p` of the block's aggregated top-k routing mass.
///
/// The generation defaults are the vendor's `generation_config.json`
/// controls; they are part of the model's intended behaviour, not tuning.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BlockDiffusionConfig {
    /// Decoding algorithm; "low_confidence" is the only one defined.
    pub algorithm: String,
    pub block_size: usize,
    pub mask_token_id: u32,
    /// LowConfidence transfer threshold on the top-1 probability.
    pub threshold: f32,
    /// Block-level expert subset (`moe_block_coreset_*`).
    pub coreset_enabled: bool,
    pub coreset_top_p: f32,
    /// Response-only penalties (committed response history, not the prompt).
    #[serde(default)]
    pub presence_penalty: f32,
    #[serde(default)]
    pub frequency_penalty: f32,
    #[serde(default = "one_f32")]
    pub repetition_penalty: f32,
    /// Gradual bias toward the stop tokens: 0 at `length_penalty_start`
    /// response tokens, `length_penalty` after `length_penalty_window` more.
    #[serde(default)]
    pub length_penalty: f32,
    #[serde(default)]
    pub length_penalty_start: usize,
    #[serde(default = "one_usize")]
    pub length_penalty_window: usize,
    /// The same ramp toward `think_end_token_id` until it is visible.
    #[serde(default)]
    pub think_end_bias: f32,
    #[serde(default)]
    pub think_end_start: usize,
    #[serde(default = "one_usize")]
    pub think_end_window: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub think_end_token_id: Option<u32>,
    /// Extra stop ids beside the EOS ids (`stop_token_ids`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop_token_ids: Vec<u32>,
}

impl Default for BlockDiffusionConfig {
    /// LowConfidence over 32-row blocks at 0.95, no coreset, neutral
    /// penalties; the mask id is the file's and has no meaningful default.
    fn default() -> Self {
        Self {
            algorithm: "low_confidence".into(),
            block_size: 32,
            mask_token_id: 0,
            threshold: 0.95,
            coreset_enabled: false,
            coreset_top_p: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            length_penalty: 0.0,
            length_penalty_start: 0,
            length_penalty_window: 1,
            think_end_bias: 0.0,
            think_end_start: 0,
            think_end_window: 1,
            think_end_token_id: None,
            stop_token_ids: Vec::new(),
        }
    }
}

fn one_f32() -> f32 {
    1.0
}

fn one_usize() -> usize {
    1
}

/// Geometry of a looped normalized GPT (`ModelArch::dory`). Each physical layer
/// is one sub-layer: attention or a SwiGLU MLP, by `sliding`/`mlp` below.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoryConfig {
    pub n_input_layers: usize,
    pub n_recurrent_layers: usize,
    pub n_output_layers: usize,
    /// Default loop count; a request may override it, no retraining involved.
    pub n_recurrent_loops: usize,
    /// `per_loop` keeps a KV cache per loop, `last_loop` one per recurrent
    /// attention layer, overwritten by each loop.
    pub recurrent_kv_cache_mode: String,
    /// One byte per physical layer: `S` sliding attention, `*` full attention, `-` MLP.
    pub layer_pattern: String,
    pub sliding_window: usize,
    pub rope_theta_full: f64,
    pub rope_theta_sliding: f64,
    /// The learned scales are stored divided by these.
    pub initializer_range: f64,
    pub ngpt_alpha_init: f64,
    pub gate_logit_scale_init: f64,
    /// A file made to run fast by default (`cortiq dory-turbo`): the last-loop cache,
    /// the patent-1 exit router in tensors `dory.router.*`, the far field. Explicit
    /// flags win.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turbo: Option<DoryTurbo>,
}

/// The defaults of a turbo Dory file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoryTurbo {
    /// A token whose state after one pass scores at least this leaves the loop (Dory 1.0; Dory 2.0 has no such exit).
    pub exit_bias: f32,
    /// Far field on the full layers: landmarks, exact window, sinks, seal position.
    pub o1: [usize; 4],
    /// Rows of a sealed prompt kept exact, chosen by `dory.exact.weights`.
    #[serde(default)]
    pub exact_rows: usize,
    /// Dory 2.0: a prompt's rows go through the recurrent block once, its last ones, so many, through every loop.
    /// 0: every row through every loop.
    #[serde(default)]
    pub full_tail: usize,
}

/// Geometry of a looped hybrid of gated DeltaProduct and attention (NVIDIA Nemotron
/// Labs Dory 2.0, `ModelArch::dory2`). Each physical layer is one sub-layer: linear
/// attention, full attention without positions, or a squared-ReLU MLP.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Dory2Config {
    pub n_input_layers: usize,
    pub n_recurrent_layers: usize,
    pub n_output_layers: usize,
    /// Default loop count; a request may override it up to `max_loops`.
    pub n_recurrent_loops: usize,
    /// The most loops the file has conditioning tables for.
    pub max_loops: usize,
    /// `per_loop` keeps an attention KV cache per loop, `last_loop` one per recurrent
    /// attention layer. The recurrent states are always kept per loop.
    pub recurrent_kv_cache_mode: String,
    /// One byte per physical layer: `M` gated DeltaProduct, `*` full attention, `-` MLP.
    pub layer_pattern: String,
    pub value_heads: usize,
    pub value_head_dim: usize,
    pub key_heads: usize,
    pub key_head_dim: usize,
    pub householder: usize,
    pub conv_kernel: usize,
    /// Rank of the conditioned layers' low-rank adapter.
    pub adapter_rank: usize,
    /// A file made to run fast by default (`cortiq dory-turbo`). Explicit flags win.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turbo: Option<DoryTurbo>,
}

/// GLM-5.3-Flash (`glm5_next`) text-stack geometry. The model combines
/// four-stream mHC residuals, KDA recurrent mixers and NoPE sparse MLA.
/// Keeping it in the CMF header makes one artifact portable across CPU,
/// Vulkan/DX12 and Metal without checkpoint-specific guesses.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Glm5NextConfig {
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub swiglu_limit: f32,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub index_kpool: usize,
    pub index_kpool_always_select_tail: bool,
}

/// Model architecture descriptor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelArch {
    /// Architecture name (e.g., "qwen3.5", "llama", "mistral")
    pub arch_name: String,
    /// Hidden dimension
    pub hidden_size: usize,
    /// FFN intermediate dimension
    pub intermediate_size: usize,
    /// Number of transformer layers
    pub num_layers: usize,
    /// Number of attention heads (for full_attention layers)
    pub num_attention_heads: usize,
    /// Number of KV heads (GQA)
    pub num_kv_heads: usize,
    /// Head dimension
    pub head_dim: usize,
    /// Vocabulary size
    pub vocab_size: usize,
    /// Per-layer type schedule
    pub layer_types: Vec<LayerType>,
    /// RMS norm epsilon
    pub rms_norm_eps: f64,
    /// RMS-norm weight semantics
    #[serde(default)]
    pub norm_style: NormStyle,
    /// RoPE base frequency
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    /// lm_head shares the embedding matrix
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Fraction of head_dim rotated by RoPE (Qwen3.5: 0.25)
    #[serde(default = "default_prf")]
    pub partial_rotary_factor: f32,
    /// Optional YaRN frequency interpolation for the global RoPE profile.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yarn: Option<YarnConfig>,
    /// Per-layer Q-head counts for architectures whose attention width varies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attention_heads_per_layer: Option<Vec<usize>>,
    /// Per-layer KV head counts for architectures whose GQA width varies by
    /// layer (MiMo-V2: 4 KV heads on full-attention layers, 8 on SWA
    /// layers). One entry per layer; None = every layer uses `num_kv_heads`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_heads_per_layer: Option<Vec<usize>>,
    /// Width of each V head when it differs from the Q/K head width
    /// (MiMo-V2: Q/K heads are 192 wide, V heads 128). Applies to every
    /// attention layer; None = V heads are `head_dim` wide.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v_head_dim: Option<usize>,
    /// FFN activation: "silu" (default) or "gelu_tanh" (Gemma's GeGLU).
    #[serde(default = "default_hidden_act", skip_serializing_if = "is_default_act")]
    pub hidden_act: String,
    /// Token embeddings are multiplied by this at input (Gemma: √hidden).
    #[serde(default = "default_one", skip_serializing_if = "is_one")]
    pub embed_multiplier: f32,
    /// Attention scale = 1/√this (None → 1/√head_dim). Gemma family.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_pre_attn_scalar: Option<f64>,
    /// Sliding-window attention (Gemma-3): window width…
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sliding_window: Option<usize>,
    /// …the every-Nth-layer-is-global pattern…
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sliding_window_pattern: Option<usize>,
    /// …and the local layers' own RoPE base (global layers use rope_theta).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_local_base_freq: Option<f64>,
    /// Local/SWA layers may rotate a different fraction of each head.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_partial_rotary_factor: Option<f32>,
    /// Gemma-4: global (full-attention) layers use their own head dim…
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub global_head_dim: Option<usize>,
    /// …their own KV head count (1 = MQA)…
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_global_kv_heads: Option<usize>,
    /// …and a proportional partial rotary: the first `factor·head_dim`
    /// dims rotate, the rest ride at angle 0 (identity). Without
    /// `global_head_dim` (LFM3) it applies to the full-attention layers at
    /// the model's own head width: the whole head rotates
    /// (`partial_rotary_factor` 1.0) with the full-head frequency
    /// progression, and the frequencies past `factor·head_dim/2` are zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub global_partial_rotary_factor: Option<f32>,
    /// Final-logit soft-capping: logits = C·tanh(logits/C) (Gemma-4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_logit_softcapping: Option<f64>,
    /// DeepSeek-V2 MLA block; None for every other family.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mla: Option<MlaConfig>,
    /// Per-layer flag: this layer runs WITHOUT RoPE (the full-attention layers
    /// of Recursive Flint). The runtime keeps the position encoding off for
    /// exactly these layers; every other layer rotates as usual.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_rope_layers: Option<Vec<bool>>,
    /// The attention carries a learned per-head logit offset
    /// (`self_attn.softmax_offset`, Recursive Flint's attention sinks). The
    /// values live in the weights; this flag says the layer has them.
    #[serde(default)]
    pub attention_sink: bool,
    /// Kimi-K3 situ activation betas (hidden_act == "situ").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activation_situ_beta: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activation_situ_linear_beta: Option<f64>,
    /// SwiGLU with clamped pre-activations (Ripple, `ffn_clamp_threshold`): the gate is cut from
    /// above and the up branch on both sides at this value, before `silu(gate)·up`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ffn_clamp: Option<f32>,
    /// Gemma-2: attention scores pass tanh(s/c)·c before the causal
    /// softmax (attn_logit_softcapping). None = off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attn_logit_softcapping: Option<f64>,
    /// Scale-less RMS normalization of V heads before caching (Gemma-4).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub attn_v_norm: bool,
    /// Per-head q/k RMSNorm applied AFTER RoPE (HunYuan dense: rotate, then
    /// `query_layernorm` / `key_layernorm`). False = the Qwen3 order (norm,
    /// then rotate). The two are not interchangeable: a rotation keeps the
    /// head's RMS but not its elementwise norm weights.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub qk_norm_after_rope: bool,
    /// Multi-token-prediction head (None = absent)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp: Option<MtpConfig>,
    /// Mixture-of-Experts FFN (None = all-dense model)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe: Option<MoeConfig>,
    /// Qwen3.8-Flash-Next exact text stack (None for all other families).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qwen4_exp: Option<Qwen4ExpConfig>,
    /// GLM-5.3-Flash exact text stack (None for all other families).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub glm5_next: Option<Glm5NextConfig>,
    /// Block-diffusion generation (Clover). Mandatory iff the
    /// `BLOCK_DIFFUSION` feature bit is set: a reader that ignored it would
    /// run the model as a next-token predictor, which it is not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_diffusion: Option<BlockDiffusionConfig>,
    /// A looped normalized GPT (NVIDIA Nemotron Labs Dory): input, recurrent
    /// and output blocks, a shared block run several times per token. The
    /// engine runs its own stack from this record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dory: Option<DoryConfig>,
    /// A looped hybrid of gated DeltaProduct and attention (Dory 2.0). The engine runs
    /// its own stack from this record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dory2: Option<Dory2Config>,
    /// DeepSeek-V4.1 source configuration, preserved verbatim for the
    /// multimodal/Engram runtime. The engine must read the nested
    /// `text_config`, `vision_config`, and `quantization_config` values from
    /// this copy instead of reconstructing them from flattened fields.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deepseek_v41: Option<serde_json::Value>,
    /// Canonical linear core carried by the file (None = no linear layers
    /// or not folded yet)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_core: Option<LinearCoreConfig>,
    /// Bounded-anchor operator record — mandatory iff some layer is
    /// `BoundedAttention` (see `AnchorCoreConfig`). The field itself is
    /// additive; the breaking semantics ride the enum variant and the
    /// `BOUNDED_STATE` feature bit, so an older reader refuses the file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_core: Option<AnchorCoreConfig>,
    /// Cortiq Embryo hierarchical head: the vocabulary is C clusters ×
    /// (vocab/C) tokens (token v → cluster v / (vocab/C)); log p(v) =
    /// log softmax_c(h·Cᵀ)[c(v)] + log softmax_{s∈c(v)}(h·E_c(v)ᵀ)[v] with the
    /// cluster matrix `lm_head.clusters.weight` [C, hidden] and the tied
    /// embedding. None = flat softmax head.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_clusters: Option<usize>,
    /// Max position embeddings
    pub max_position_embeddings: usize,
    // Linear attention specific
    /// Conv kernel dim for linear attention layers
    pub linear_conv_kernel_dim: Option<usize>,
    /// Number of key heads in linear attention
    pub linear_num_key_heads: Option<usize>,
    /// Number of value heads in linear attention
    pub linear_num_value_heads: Option<usize>,
    /// Key head dim in linear attention
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_key_head_dim: Option<usize>,
    /// Value head dim in linear attention
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_value_head_dim: Option<usize>,
    /// Per-frequency rope divisors (MiniCPM3 longrope short_factor):
    /// inv_freq[i] /= factors[i], served at the native window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_freq_factors: Option<Vec<f64>>,
    /// Logit scale folded at load (MiniCPM: dim_model_base/hidden —
    /// the lm_head is tied to the embedding, so the divisor cannot be
    /// baked into the shared tensor).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logit_multiplier: Option<f32>,
    /// Gemma-3n stack (AltUp/LAuReL/PLE/KV-sharing/sparsity).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub g3n: Option<G3nConfig>,
    /// KDA lower-bound decay gate (Kimi-K3): log-decay =
    /// `lb·σ(exp(A_log)·(f+dt_bias))` instead of the standard
    /// `−exp(A_log)·softplus(f+dt_bias)`. None = standard formula.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kda_gate_lower_bound: Option<f64>,
    /// Looped Transformer: number of times the layer stack is re-applied
    /// (Nanbeige 4.2: 22 physical layers × 2 loops = 44 virtual layers).
    /// Default 1 = standard non-looped architecture.
    #[serde(default = "default_one_usize", skip_serializing_if = "is_one_usize")]
    pub num_loops: usize,
    /// Apply final normalization after each loop iteration (Nanbeige 4.2).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub loop_final_norm: bool,
    /// Explicit Prism/Bonsai transform identity. Ordinary CMF models leave
    /// this absent and retain all pre-existing dtype/runtime semantics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prism_hadamard: Option<PrismHadamardConfig>,
}

/// Typed descriptor for Prism/Bonsai's folded signed Walsh-Hadamard basis.
/// A reader that cannot apply this exact transform must refuse the artifact
/// rather than run ternary planes in the stored basis.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PrismHadamardConfig {
    pub version: u32,
    pub block_size: usize,
    pub transform: String,
    pub axis: String,
    pub sign_mode: String,
    /// Concatenated explicit ±1 vectors in `widths` order.
    pub widths: Vec<usize>,
    pub signs: Vec<f32>,
    #[serde(default)]
    pub forward_weight_names: Vec<String>,
    #[serde(default)]
    pub inverse_weight_names: Vec<String>,
    /// GDN V channels are already grouped in the source MLX layout.
    #[serde(default)]
    pub gdn_v_grouped: bool,
    /// Source runtime casts transformed activations to f16 at the matmul
    /// boundary. The pure FWHT oracle remains f32.
    #[serde(default)]
    pub activation_f16: bool,
    /// Optional Q2TP affine correction.  Raw dtype16 decoding remains the
    /// ordinary mid-rise `(c - 1.5) * s` contract; when this descriptor is
    /// present the listed Prism matrices are evaluated as `(c - 1.0) * s`.
    /// Keeping this as an explicit, versioned operator prevents ordinary
    /// q2tp files from acquiring a hidden correction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub affine: Option<PrismAffineConfig>,
}

/// Descriptor for the production `q2tp_affine` Prism profile.  The correction
/// is derived from the same q2tp ladder scale (`+.5 * s`), so it introduces no
/// second weight plane or per-weight state.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PrismAffineConfig {
    pub version: u32,
    pub profile: String,
    pub group_size: usize,
    pub correction_scale: f32,
    /// Canonical CMF names, including the inverse embedding target.
    #[serde(default)]
    pub target_names: Vec<String>,
}

impl PrismAffineConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.version != 1 {
            return Err(format!("unsupported Prism affine version {}", self.version));
        }
        if self.profile != "q2tp_affine" {
            return Err(format!(
                "unsupported Prism affine profile {:?}",
                self.profile
            ));
        }
        if self.group_size != 32 {
            return Err(format!(
                "Prism affine group_size {} != required 32",
                self.group_size
            ));
        }
        if !self.correction_scale.is_finite() || self.correction_scale != 0.5 {
            return Err(format!(
                "Prism affine correction_scale {} != required 0.5",
                self.correction_scale
            ));
        }
        if self.target_names.is_empty() {
            return Err("Prism affine target_names must not be empty".into());
        }
        let mut seen = std::collections::HashSet::with_capacity(self.target_names.len());
        if self
            .target_names
            .iter()
            .any(|n| n.is_empty() || !seen.insert(n))
        {
            return Err("Prism affine target_names must be nonempty and unique".into());
        }
        Ok(())
    }

    pub fn applies_to(&self, name: &str) -> bool {
        self.target_names.iter().any(|n| n == name)
    }
}

impl PrismHadamardConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.version != 1 {
            return Err(format!(
                "unsupported Prism Hadamard version {}",
                self.version
            ));
        }
        if self.block_size == 0 || !self.block_size.is_power_of_two() {
            return Err(format!(
                "Prism Hadamard block_size {} is not a positive power of two",
                self.block_size
            ));
        }
        if self.transform != "normalized-sylvester-walsh-hadamard"
            || self.axis != "input-last-dimension"
            || self.sign_mode != "explicit"
        {
            return Err("unsupported Prism Hadamard transform/axis/sign mode".into());
        }
        if self.widths.is_empty()
            || self
                .widths
                .iter()
                .any(|&w| w == 0 || w % self.block_size != 0)
        {
            return Err("Prism Hadamard widths must be nonzero block multiples".into());
        }
        let total: usize = self.widths.iter().sum();
        if self.signs.len() != total {
            return Err(format!(
                "Prism Hadamard sign vector length {} != declared width total {total}",
                self.signs.len()
            ));
        }
        if self
            .signs
            .iter()
            .any(|&s| !s.is_finite() || (s != -1.0 && s != 1.0))
        {
            return Err("Prism Hadamard signs must be finite ±1".into());
        }
        if self
            .forward_weight_names
            .iter()
            .any(|n| self.inverse_weight_names.contains(n))
        {
            return Err("Prism Hadamard forward/inverse manifests overlap".into());
        }
        if let Some(affine) = self.affine.as_ref() {
            affine.validate()?;
            let mut canonical = std::collections::HashSet::new();
            for name in self
                .forward_weight_names
                .iter()
                .chain(self.inverse_weight_names.iter())
            {
                canonical.insert(name.strip_prefix("language_model.").unwrap_or(name));
            }
            if affine
                .target_names
                .iter()
                .any(|name| !canonical.contains(name.as_str()))
            {
                return Err("Prism affine target is not in the Hadamard manifest".into());
            }
        }
        Ok(())
    }

    /// Return the explicit sign vector for an activation width.
    pub fn signs_for_width(&self, width: usize) -> Option<&[f32]> {
        let mut off = 0usize;
        for &w in &self.widths {
            if w == width {
                return self.signs.get(off..off + w);
            }
            off += w;
        }
        None
    }
}

fn default_rope_theta() -> f64 {
    10_000.0
}

fn default_hidden_act() -> String {
    "silu".into()
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_default_act(s: &String) -> bool {
    s == "silu"
}

fn default_one() -> f32 {
    1.0
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_one(v: &f32) -> bool {
    *v == 1.0
}

fn default_prf() -> f32 {
    1.0
}

fn default_one_usize() -> usize {
    1
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_one_usize(v: &usize) -> bool {
    *v == 1
}

/// Linear-core selector: the runtime picks the linear-attention
/// operator by `kind` (descriptor-driven ops). "gated_delta_net" =
/// faithful vendor operator carried 1:1 (default for GDN models);
/// "vmf_phase" = the legacy additive phase core folded at convert time;
/// "vmf_phase_delta_v1" = the normalized in-place Phase-Delta recurrence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinearCoreConfig {
    /// "gated_delta_net" | "vmf_phase" | "vmf_phase_delta_v1"
    pub kind: String,
    pub num_heads: usize,
    /// Phases per head (vmf_phase only)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nphase: Option<usize>,
    pub value_head_dim: usize,
    /// Zero-based linear-layer indices that use the Phase-Delta v1 write law.
    /// Required and non-empty for `vmf_phase_delta_v1`; absent for legacy
    /// cores.  Keeping this in the operator record is important: an older
    /// reader must reject the new kind instead of ignoring a selector and
    /// silently executing additive VMF.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_delta_layers: Option<Vec<usize>>,
}

/// Bounded-anchor operator record (`arch.anchor_core`), mandatory for every
/// `LayerType::BoundedAttention` layer and forbidden without one. It is the
/// operator's identity, not a hint: the runtime executes exactly this
/// geometry, `CMF_O1_*` / `--o1` cannot override it, and the per-layer
/// state is `2·num_kv_heads·window·head_dim` f32 (ring K/V) — a constant
/// the file fixes, so "memory does not grow with context" is a property
/// the reader can check, not a promise.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnchorCoreConfig {
    /// "swa_sink_v1": exact window of the last `window` keys with
    /// relative RoPE inside the window + `sink` trained NoPE sink vectors
    /// (`self_attn.sink_k.weight` / `self_attn.sink_v.weight`,
    /// `[num_kv_heads, sink, head_dim]`), one joint softmax.
    pub kind: String,
    /// Exact-window width in keys (ring capacity). Serving window; the
    /// trainer may sample from `train_windows` per step.
    pub window: usize,
    /// Number of trained sink key/value vectors per KV head.
    pub sink: usize,
    /// "relative_in_window": the ring stores UNROTATED keys and the query
    /// is rotated by its distance Δ∈[0,window) at attend time — no absolute
    /// position anywhere in the operator.
    pub rope: String,
    /// "nope": sink scores use raw q·k̂ˢ (no rotation).
    pub sink_scores: String,
    /// Window widths the operator was trained with (SWAX-style stochastic
    /// window); informational for readers, normative for the trainer.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub train_windows: Vec<usize>,
    /// "swa_sink_v2" only: the exact window of every KV group (one entry
    /// per KV head, each in `1..=window`, the widest equal to `window`).
    /// The ring keeps `window` keys for every group; group `g` attends to
    /// the last `group_windows[g]` of them. A wide group is the operator's
    /// exact retrieval span, the narrow ones stay local. Empty for v1.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub group_windows: Vec<usize>,
    /// Optional far field (landmark skeleton). `None` = the operator is
    /// exactly sink ∪ window. Declared but not implemented by this reader
    /// yet: validation accepts only `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub far: Option<FarFieldConfig>,
}

/// Far-field (landmark) extension of `swa_sink_v1`. Reserved: the record
/// is validated so files can declare it, but no runtime executes it yet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FarFieldConfig {
    /// Landmark count per head (4..=32).
    pub m: usize,
    /// "aggregate" | "fm" (see engine `nystrom::O1Rect`).
    pub rect: String,
}

impl AnchorCoreConfig {
    /// Kinds this reader executes. "swa_sink_v2" = v1 with a window per
    /// KV group (`group_windows`); a v1 reader must refuse it, since
    /// running every group at `window` is another function.
    pub const KINDS: &'static [&'static str] = &["swa_sink_v1", "swa_sink_v2"];
    /// Hard ceiling on `sink + window`. The GPU attend walks the keys in
    /// tiles with an online softmax, so the ceiling only bounds the state a
    /// header may declare (ring `2·kvh·window·hd` f32 per anchor layer).
    pub const MAX_SINK_PLUS_WINDOW: usize = 65_536;

    /// f32 elements of ring state per layer for the given KV geometry
    /// (keys + values; sink vectors are weights, not state).
    pub fn ring_state_elems(&self, num_kv_heads: usize, head_dim: usize) -> usize {
        2 * num_kv_heads * self.window * head_dim
    }

    /// Exact window of KV group `g`: `group_windows[g]` for v2, `window`
    /// for v1.
    pub fn group_window(&self, g: usize) -> usize {
        self.group_windows.get(g).copied().unwrap_or(self.window)
    }
}

impl ModelArch {
    /// Every operator record the header carries, validated together. CMF
    /// open/write call this; consumers that copy or compare headers should
    /// too.
    pub fn validate_operator_metadata(&self) -> Result<(), String> {
        self.validate_linear_core_metadata()?;
        self.validate_anchor_core_metadata()
    }

    /// Validate the bounded-anchor contract (`arch.anchor_core` against
    /// `layer_types`) without touching tensor payloads.
    pub fn validate_anchor_core_metadata(&self) -> Result<(), String> {
        let bounded: Vec<usize> = self
            .layer_types
            .iter()
            .enumerate()
            .filter(|(_, t)| matches!(t, LayerType::BoundedAttention))
            .map(|(i, _)| i)
            .collect();
        let Some(ac) = self.anchor_core.as_ref() else {
            if let Some(&li) = bounded.first() {
                return Err(format!(
                    "layer {li} is BoundedAttention but the header carries no anchor_core record"
                ));
            }
            return Ok(());
        };
        if bounded.is_empty() {
            return Err(
                "anchor_core is present but no layer is BoundedAttention (the record is an operator, not a hint)"
                    .into(),
            );
        }
        if !AnchorCoreConfig::KINDS.contains(&ac.kind.as_str()) {
            return Err(format!(
                "unknown anchor core '{}' (this runtime executes: {})",
                ac.kind,
                AnchorCoreConfig::KINDS.join(", ")
            ));
        }
        if ac.window == 0 {
            return Err("anchor_core.window must be >= 1".into());
        }
        if ac.sink + ac.window > AnchorCoreConfig::MAX_SINK_PLUS_WINDOW {
            return Err(format!(
                "anchor_core sink + window = {} exceeds the kernel ceiling {}",
                ac.sink + ac.window,
                AnchorCoreConfig::MAX_SINK_PLUS_WINDOW
            ));
        }
        if ac.rope != "relative_in_window" {
            return Err(format!(
                "anchor_core.rope '{}' is not executable (expected relative_in_window)",
                ac.rope
            ));
        }
        if ac.sink_scores != "nope" {
            return Err(format!(
                "anchor_core.sink_scores '{}' is not executable (expected nope)",
                ac.sink_scores
            ));
        }
        if let Some(w) = ac.train_windows.iter().find(|&&w| w == 0 || w > ac.window) {
            return Err(format!(
                "anchor_core.train_windows entry {w} is outside 1..={}",
                ac.window
            ));
        }
        if ac.kind == "swa_sink_v2" {
            if ac.group_windows.len() != self.num_kv_heads {
                return Err(format!(
                    "anchor_core.group_windows has {} entries, expected one per KV head ({})",
                    ac.group_windows.len(),
                    self.num_kv_heads
                ));
            }
            if let Some(w) = ac.group_windows.iter().find(|&&w| w == 0 || w > ac.window) {
                return Err(format!(
                    "anchor_core.group_windows entry {w} is outside 1..={}",
                    ac.window
                ));
            }
            if ac.group_windows.iter().max() != Some(&ac.window) {
                return Err("anchor_core.window must equal the widest group window".into());
            }
        } else if !ac.group_windows.is_empty() {
            return Err(format!(
                "anchor_core.group_windows requires kind swa_sink_v2, not '{}'",
                ac.kind
            ));
        }
        if let Some(far) = ac.far.as_ref() {
            if !(4..=32).contains(&far.m) {
                return Err(format!("anchor_core.far.m = {} outside 4..=32", far.m));
            }
            if far.rect != "aggregate" && far.rect != "fm" {
                return Err(format!("anchor_core.far.rect '{}' unknown", far.rect));
            }
            return Err(
                "anchor_core.far is declared but no runtime executes a far field yet".into(),
            );
        }
        if self.layer_types.len() != self.num_layers {
            return Err(format!(
                "layer schedule has {} entries, expected {}",
                self.layer_types.len(),
                self.num_layers
            ));
        }
        Ok(())
    }

    /// Stable identity of the bounded-anchor operator (None when the
    /// header carries none).
    pub fn anchor_core_identity(&self) -> Option<serde_json::Value> {
        let ac = self.anchor_core.as_ref()?;
        let mut id = serde_json::json!({
            "kind": ac.kind,
            "window": ac.window,
            "sink": ac.sink,
            "rope": ac.rope,
            "sink_scores": ac.sink_scores,
            "far": ac.far.as_ref().map(|f| serde_json::json!({"m": f.m, "rect": f.rect})),
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
        });
        // v1 identities (and so v1 wire hashes) stay exactly as they were
        if !ac.group_windows.is_empty() {
            id["group_windows"] = serde_json::json!(ac.group_windows);
        }
        Some(id)
    }

    /// Validate the serialized linear-core contract without looking at any
    /// tensor payloads. This is shared by CMF open/write and consumers that
    /// copy or compare a model header.
    pub fn validate_linear_core_metadata(&self) -> Result<(), String> {
        let Some(lc) = self.linear_core.as_ref() else {
            return Ok(());
        };
        let has_linear = self
            .layer_types
            .iter()
            .any(|t| matches!(t, LayerType::LinearAttention));
        let selector = lc.phase_delta_layers.as_ref();
        match lc.kind.as_str() {
            "vmf_phase" => {
                if selector.is_some() {
                    return Err(
                        "legacy vmf_phase cannot carry phase_delta_layers; use vmf_phase_delta_v1"
                            .into(),
                    );
                }
                if has_linear
                    && (lc.num_heads == 0 || lc.nphase.unwrap_or(0) == 0 || lc.value_head_dim == 0)
                {
                    return Err(
                        "vmf_phase requires positive heads, nphase, and value_head_dim".into(),
                    );
                }
            }
            "vmf_phase_delta_v1" => {
                let Some(selected) = selector else {
                    return Err(
                        "vmf_phase_delta_v1 requires a non-empty phase_delta_layers selector"
                            .into(),
                    );
                };
                if selected.is_empty() {
                    return Err("vmf_phase_delta_v1 phase_delta_layers is empty".into());
                }
                if self.layer_types.len() != self.num_layers {
                    return Err(format!(
                        "phase_delta layer schedule has {} entries, expected {}",
                        self.layer_types.len(),
                        self.num_layers
                    ));
                }
                let mut canonical = selected.clone();
                canonical.sort_unstable();
                if let Some(pair) = canonical.windows(2).find(|pair| pair[0] == pair[1]) {
                    let duplicate = pair[0];
                    return Err(format!(
                        "phase_delta_layers contains duplicate layer {duplicate}"
                    ));
                }
                for &li in selected {
                    if li >= self.num_layers {
                        return Err(format!(
                            "phase_delta layer {li} out of range for {} layers",
                            self.num_layers
                        ));
                    }
                    if !matches!(self.layer_types[li], LayerType::LinearAttention) {
                        return Err(format!(
                            "phase_delta layer {li} is not a LinearAttention layer"
                        ));
                    }
                }
                if lc.num_heads == 0 || lc.nphase.unwrap_or(0) == 0 || lc.value_head_dim == 0 {
                    return Err(
                        "vmf_phase_delta_v1 requires positive heads, nphase, and value_head_dim"
                            .into(),
                    );
                }
            }
            "gated_delta_net" => {
                if selector.is_some() {
                    return Err("gated_delta_net cannot carry phase_delta_layers".into());
                }
            }
            other => {
                return Err(format!(
                    "unknown linear core '{other}' (this runtime executes: gated_delta_net, vmf_phase, vmf_phase_delta_v1)"
                ));
            }
        }
        if !has_linear && selector.is_some() {
            return Err(
                "phase_delta_layers is only valid with LinearAttention and vmf_phase_delta_v1"
                    .into(),
            );
        }
        Ok(())
    }

    /// Stable semantic identity for the executable linear operator. The
    /// selector is normalized for comparison; callers should validate first.
    pub fn linear_core_identity(&self) -> Option<serde_json::Value> {
        let Some(lc) = self.linear_core.as_ref() else {
            // No linear core: the identity is the bounded anchor alone (or
            // None for a plain full-attention file, as before).
            return self.anchor_core_identity().map(|anchor| {
                serde_json::json!({
                    "layer_types": self.layer_types,
                    "anchor_core": anchor,
                })
            });
        };
        let mut selected = lc.phase_delta_layers.clone();
        if let Some(indices) = selected.as_mut() {
            indices.sort_unstable();
        }
        Some(serde_json::json!({
            "kind": lc.kind,
            "num_heads": lc.num_heads,
            "nphase": lc.nphase,
            "value_head_dim": lc.value_head_dim,
            "phase_delta_layers": selected,
            "linear_num_key_heads": self.linear_num_key_heads,
            "linear_num_value_heads": self.linear_num_value_heads,
            "linear_key_head_dim": self.linear_key_head_dim,
            "linear_value_head_dim": self.linear_value_head_dim,
            "linear_conv_kernel_dim": self.linear_conv_kernel_dim,
            "layer_types": self.layer_types,
            // The bounded anchor is part of the executable operator set:
            // a skill baked against a full-KV anchor must not bind to a
            // file whose anchor is ring+sink (or vice versa).
            "anchor_core": self.anchor_core_identity(),
        }))
    }

    /// Bytes per FFN bitfield row (one layer).
    pub fn ffn_mask_bytes(&self) -> usize {
        self.intermediate_size.div_ceil(8)
    }

    /// Bytes per head bitfield row (one layer).
    pub fn head_mask_bytes(&self) -> usize {
        self.num_attention_heads.div_ceil(8)
    }

    /// Bytes for the layer-gates bitfield.
    pub fn gates_mask_bytes(&self) -> usize {
        self.num_layers.div_ceil(8)
    }

    /// Size of one mask blob in the binary masks section.
    pub fn mask_blob_len(&self) -> usize {
        self.num_layers * (self.ffn_mask_bytes() + self.head_mask_bytes()) + self.gates_mask_bytes()
    }

    /// Bytes per MoE-expert bitfield row (one layer); 0 for dense models.
    pub fn expert_mask_bytes(&self) -> usize {
        self.moe
            .as_ref()
            .map(|m| m.num_experts.div_ceil(8))
            .unwrap_or(0)
    }

    /// Blob size when the optional expert area (spec §5) is present.
    pub fn mask_blob_len_with_experts(&self) -> usize {
        self.mask_blob_len() + self.num_layers * self.expert_mask_bytes()
    }
}

/// Execution mode determined at runtime. Only implemented modes exist
/// (anti-principle №6: no declaration-only enum variants); GPU modes
/// return WITH the Metal path, not before it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ExecutionMode {
    /// All computation on CPU with SIMD
    CpuOnly { simd_type: SimdType, threads: usize },
    /// Apple Silicon unified memory (CPU compute today; label for metrics)
    AppleUnified { metal_layers: Vec<usize> },
    /// A GPU backend is up: `backend` is "cuda" or "wgpu", `device` the
    /// card and its API, `budget_mb` the weight budget on it.
    Gpu { backend: String, device: String, budget_mb: f64 },
}

/// SIMD instruction set available on CPU.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum SimdType {
    Avx2,
    Avx512,
    Neon,
    Amx,
    None,
}

/// Per-layer runtime statistics.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LayerStats {
    pub layer_idx: usize,
    pub active_neurons: usize,
    pub total_neurons: usize,
    pub active_heads: usize,
    pub total_heads: usize,
    pub is_alive: bool,
    pub placement: String, // "gpu" | "cpu"
    pub avg_forward_ms: f64,
}

/// Global runtime performance metrics.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PerformanceMetrics {
    pub tokens_generated: u64,
    pub avg_tokens_per_sec: f64,
    pub avg_time_to_first_token_ms: f64,
    pub last_switch_latency_ms: f64,
    pub total_switches: u64,
    pub uptime_seconds: u64,
    pub vram_used_mb: f64,
    pub ram_used_mb: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A header block written before `kv_heads_per_layer` / `v_head_dim`
    /// existed: neither key is present.
    fn legacy_arch_json() -> serde_json::Value {
        serde_json::json!({
            "arch_name": "legacy",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_layers": 3,
            "num_attention_heads": 4,
            "num_kv_heads": 2,
            "head_dim": 16,
            "vocab_size": 32,
            "layer_types": ["FullAttention", "SlidingAttention", "SlidingAttention"],
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 256,
            "linear_conv_kernel_dim": null,
            "linear_num_key_heads": null,
            "linear_num_value_heads": null
        })
    }

    #[test]
    fn header_without_kv_geometry_fields_deserializes_to_none() {
        let arch: ModelArch = serde_json::from_value(legacy_arch_json()).unwrap();
        assert_eq!(arch.kv_heads_per_layer, None);
        assert_eq!(arch.v_head_dim, None);
        assert_eq!(arch.num_kv_heads, 2);
        assert_eq!(arch.head_dim, 16);
    }

    #[test]
    fn absent_kv_geometry_fields_round_trip_and_are_not_written() {
        let arch: ModelArch = serde_json::from_value(legacy_arch_json()).unwrap();
        let value = serde_json::to_value(&arch).unwrap();
        let obj = value.as_object().unwrap();
        // skip_serializing_if keeps the headers of every existing family
        // identical to what older writers produced.
        assert!(!obj.contains_key("kv_heads_per_layer"));
        assert!(!obj.contains_key("v_head_dim"));
        let text = serde_json::to_string(&arch).unwrap();
        let back: ModelArch = serde_json::from_str(&text).unwrap();
        assert_eq!(back.kv_heads_per_layer, None);
        assert_eq!(back.v_head_dim, None);
        assert_eq!(serde_json::to_value(&back).unwrap(), value);
    }

    #[test]
    fn present_kv_geometry_fields_round_trip() {
        let mut arch: ModelArch = serde_json::from_value(legacy_arch_json()).unwrap();
        arch.kv_heads_per_layer = Some(vec![2, 4, 4]);
        arch.v_head_dim = Some(8);
        let value = serde_json::to_value(&arch).unwrap();
        assert_eq!(value["kv_heads_per_layer"], serde_json::json!([2, 4, 4]));
        assert_eq!(value["v_head_dim"], serde_json::json!(8));
        let text = serde_json::to_string(&arch).unwrap();
        let back: ModelArch = serde_json::from_str(&text).unwrap();
        assert_eq!(back.kv_heads_per_layer, Some(vec![2, 4, 4]));
        assert_eq!(back.v_head_dim, Some(8));
        assert_eq!(serde_json::to_value(&back).unwrap(), value);
    }

    #[test]
    fn mtp_ffn_widths_are_optional_and_round_trip_when_present() {
        let mut legacy = legacy_arch_json();
        legacy["mtp"] = serde_json::json!({
            "num_layers": 1,
            "share_lm_head": true,
            "share_embed": true
        });
        let mut arch: ModelArch = serde_json::from_value(legacy).unwrap();
        assert_eq!(
            arch.mtp
                .as_ref()
                .and_then(|mtp| mtp.ffn_intermediate_sizes.as_deref()),
            None
        );
        assert!(
            !serde_json::to_value(&arch).unwrap()["mtp"]
                .as_object()
                .unwrap()
                .contains_key("ffn_intermediate_sizes")
        );

        arch.mtp.as_mut().unwrap().ffn_intermediate_sizes = Some(vec![96]);
        let back: ModelArch = serde_json::from_value(serde_json::to_value(&arch).unwrap()).unwrap();
        assert_eq!(
            back.mtp
                .as_ref()
                .and_then(|mtp| mtp.ffn_intermediate_sizes.as_deref()),
            Some(&[96][..])
        );
    }
}
