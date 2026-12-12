//! Ideogram 4.6 dev DiT (`Ideogram46Transformer2DModel`, 9.3B, one
//! fully single-stream sequence of text, reference-latent and output-image
//! tokens) — the CPU-exact reference path, the schedule and the host glue
//! around the shared image-DiT device contract.
//!
//! Semantics (ideogram-oss/ideogram4.6 `modeling_ideogram4_6.py`, which the
//! diffusers class mirrors):
//! - 34 blocks, dim 4608, 18 heads × 256, SwiGLU 12288, sandwich RMSNorms
//!   (eps 1e-5), QK RMSNorm per head; adaLN `Linear(512 → 4·dim)` of
//!   `silu(adaln_proj(t_cond))` → [scale_msa, gate_msa, scale_mlp,
//!   gate_mlp], gates tanh, scales 1 + s.
//! - Qwen3-VL interleaved MRoPE over head_dim 256 (128 frequencies, θ 5e6,
//!   sections 24/20/20: frequency j takes H when j ≡ 1 (mod 3) and j < 60,
//!   W when j ≡ 2 (mod 3) and j < 60, T otherwise), rotate-half form. The
//!   packer stores to_q / to_k rows and norm_q / norm_k with every head's
//!   dims (j, j+128) moved to (2j, 2j+1), so this file (and every device
//!   chain) applies the adjacent-pair form: the same rotation, and q·k is
//!   unchanged by a permutation applied to both (`cortiq_qk_layout`).
//! - Input rows: text = `llm_cond_proj(RMSNorm₁ₑ₋₆(features))`, reference =
//!   `ref_latent_proj(latents)`, image = `input_proj(noise)`, each plus its
//!   bias and the two indicator embeddings (`embed_image_indicator[is
//!   image]`, `reference_latent_indicator[is reference]`); the indicator
//!   rows are folded into the three biases at load.
//! - t ∈ [0, 1] (0 = noise): sinusoid (sin first) of 1e4·t over dim 4608,
//!   `mlp_in` → SiLU → `mlp_out`; final layer = affine-free LayerNorm(1e-6)
//!   · (1 + Linear(silu(adaln))) → Linear(dim → 128).
//! - Sequence order [text, references, image] (the reference pipeline's,
//!   batch 1, no padding, one segment: full bidirectional attention).
//!
//! Precision: reductions accumulate in f64 on the host side, angles and the
//! sinusoid are built in f32 in the reference's order, the schedule in f64.

use crate::dit::Proj;
use crate::pool::Pool;
use crate::host_gemm;
use cortiq_core::types::TensorDtype;
use cortiq_core::CmfModel;
use std::sync::Arc;

/// `header.arch.arch_name` of a packed Ideogram 4.6 file.
pub const ARCH_NAME: &str = "ideogram46";
/// Row roles (the reference's indicator values).
pub const OUTPUT_IMAGE_INDICATOR: i32 = 2;
pub const LLM_TOKEN_INDICATOR: i32 = 3;
pub const INPUT_IMAGE_LATENT_INDICATOR: i32 = 5;
/// Image grid positions start here on all three axes.
pub const IMAGE_POSITION_OFFSET: i64 = 65536;
/// Qwen3-VL layers whose residual streams are concatenated (h·13 + tap).
pub const QWEN3_VL_TAPS: [usize; 13] = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35];

/// The reference's rotary table for θ 5e6, head_dim 256, bit for bit as
/// torch 2.x builds it on the CPU in f32 (`1 / 5e6 ** (arange(0, 256, 2) /
/// 256)`): its vectorized pow is not correctly rounded, so 20 of the 128
/// entries differ by an ulp from libm's f32 and 34 from f64 rounded once —
/// and at image positions past 65536 one ulp moves an angle by ~4e-3 rad.
/// The packer writes it into `dit.config_json` (`rope_inv_freq`).
pub const TORCH_INV_FREQ_5E6_256: [u32; 128] = [
    0x3f800000, 0x3f62efbc, 0x3f492c28, 0x3f32555e, 0x3f1e165d, 0x3f0c23c9, 0x3ef875a7, 0x3edc4089,
    0x3ec33f3a, 0x3ead14a8, 0x3e996e52, 0x3e880312, 0x3e712429, 0x3e55c3be, 0x3e3d7efc, 0x3e27fb8e,
    0x3e14e963, 0x3e04017c, 0x3dea09db, 0x3dcf77dd, 0x3db7ea1a, 0x3da308e6, 0x3d908687, 0x3d801e1b,
    0x3d63251b, 0x3d495b78, 0x3d327f50, 0x3d1e3b8c, 0x3d0c44bf, 0x3cf8b016, 0x3cdc7456, 0x3cc36d26,
    0x3cad3d5e, 0x3c999268, 0x3c88230f, 0x3c715ce0, 0x3c55f605, 0x3c3dab8d, 0x3c282311, 0x3c150c69,
    0x3c042088, 0x3bea40e6, 0x3bcfa8a9, 0x3bb8155c, 0x3ba32f3e, 0x3b90a885, 0x3b803c3d, 0x3b635a87,
    0x3b498ad3, 0x3b32a94b, 0x3b1e60c3, 0x3b0c65bc, 0x3af8ea93, 0x3adca830, 0x3ac39b1c, 0x3aad661c,
    0x3a99b686, 0x3a884314, 0x3a7195a5, 0x3a562856, 0x3a3dd829, 0x3a284a9c, 0x3a152f76, 0x3a043f9b,
    0x39ea77ff, 0x39cfd980, 0x39b840a8, 0x39a3559f, 0x3990ca8b, 0x39805a66, 0x39639000, 0x3949ba3a,
    0x3932d34f, 0x391e8603, 0x390c86c1, 0x38f9251f, 0x38dcdc14, 0x38c3c91e, 0x38ad8ee4, 0x3899daad,
    0x38886320, 0x3871ce76, 0x38565ab5, 0x383e04cf, 0x38287230, 0x3815528d, 0x38045eb6, 0x37eaaf23,
    0x37d00a62, 0x37b86bfc, 0x37a37c09, 0x3790ec99, 0x37807896, 0x3763c586, 0x3749e9ab, 0x3732fd5f,
    0x371eab4b, 0x370ca7cf, 0x36f95fb6, 0x36dd1006, 0x36c3f72a, 0x36adb7b6, 0x3699fedc, 0x36888334,
    0x36720755, 0x36568d1f, 0x363e3180, 0x362899ce, 0x361575ab, 0x36047dd8, 0x35eae655, 0x35d03b50,
    0x35b8975d, 0x35a3a27c, 0x35910eae, 0x358096cd, 0x3563fb18, 0x354a1929, 0x35332777, 0x351ed09d,
    0x350cc8e3, 0x34f99a5e, 0x34dd4405, 0x34c42540, 0x34ade091, 0x349a2314, 0x3488a34f, 0x34724042,
];

/// The latent statistics of `ideogram4/latent_norm.py` (Apache-2.0), per
/// packed channel (patch row, patch col, channel). Kept as the source's
/// decimal → f64 values; the reference rounds them to f32 once
/// (`torch.tensor(…, dtype=float32)`), as `IdRecipe::from_json` does.
pub const LATENT_SHIFT: [f64; 128] = [
    0.01984364, 0.10149707, 0.29689495, 0.27188619, -0.21445648, -0.15979549, 0.05021099, -0.15083604,
    -0.15360136, -0.20131799, 0.01922352, 0.0622626, 0.10140969, -0.06739428, 0.3758261, -0.233712,
    0.35164491, -0.02590912, -0.0271935, -0.10833897, -0.1476848, -0.01130957, -0.2298372, 0.23526423,
    -0.10893522, 0.11957631, 0.04047799, 0.3134589, -0.17225064, -0.18646109, -0.34691978, -0.03571246,
    0.02583857, 0.10190072, 0.28402294, 0.26952152, -0.21634675, -0.17938656, 0.04358909, -0.15007621,
    -0.1548502, -0.18971131, 0.02710861, 0.05609494, 0.10697846, -0.06854968, 0.38167698, -0.24269937,
    0.35705471, -0.03063305, -0.02946109, -0.11244286, -0.14336038, -0.01362137, -0.21863696, 0.23228983,
    -0.11739769, 0.11693044, 0.02563311, 0.31356594, -0.17420591, -0.19006285, -0.34905377, -0.04025005,
    0.01924137, 0.07652984, 0.2995608, 0.2628057, -0.22011674, -0.12715361, 0.04879879, -0.14075719,
    -0.15935895, -0.2123584, 0.01974813, 0.05523547, 0.10011992, -0.06428964, 0.37781868, -0.21491644,
    0.34254215, -0.03153528, -0.0310082, -0.10761415, -0.14730405, -0.02475182, -0.2285588, 0.2515081,
    -0.10445128, 0.12446, 0.07062869, 0.30880162, -0.18016875, -0.18869164, -0.34533499, -0.0129177,
    0.02578168, 0.07993659, 0.28642181, 0.26038408, -0.22459419, -0.14820155, 0.04059549, -0.14043529,
    -0.16111187, -0.2020305, 0.02602069, 0.04852717, 0.10432153, -0.06309942, 0.38402443, -0.22397003,
    0.34814481, -0.03774432, -0.03381438, -0.11245691, -0.14128767, -0.02853208, -0.21752016, 0.24872463,
    -0.11399775, 0.1222687, 0.05620835, 0.309178, -0.18065738, -0.19401479, -0.34495114, -0.01760592,
];
pub const LATENT_SCALE: [f64; 128] = [
    1.63933691, 1.70204478, 1.73642566, 1.90004803, 1.6675316, 1.69059584, 1.56853198, 1.62314944,
    1.89106626, 1.58086668, 1.60822129, 1.60962993, 1.63322129, 1.56074359, 1.73419528, 1.7919265,
    1.64040632, 1.66802808, 1.60390303, 1.75480492, 1.63187587, 1.64334594, 1.61722884, 1.60146046,
    1.63459219, 1.55291476, 1.68771497, 1.68415657, 1.78966054, 1.66631641, 1.65626686, 1.65976433,
    1.63487607, 1.69513249, 1.72933756, 1.91310663, 1.67035057, 1.72286863, 1.56719251, 1.61934825,
    1.88628859, 1.56911539, 1.59455129, 1.60829869, 1.62470611, 1.56052853, 1.73677003, 1.77563606,
    1.63732541, 1.66370527, 1.59508952, 1.75153949, 1.63029275, 1.64517667, 1.61659342, 1.59722044,
    1.64103121, 1.5408531, 1.68610394, 1.67772755, 1.78998563, 1.66621713, 1.65458955, 1.66041308,
    1.64710857, 1.68163503, 1.74000294, 1.92784786, 1.67411194, 1.67395548, 1.57406532, 1.62199356,
    1.87618195, 1.5584375, 1.57438785, 1.61711053, 1.63094305, 1.55644029, 1.73124302, 1.80666627,
    1.6463621, 1.65932006, 1.60816188, 1.75682671, 1.64695873, 1.63121722, 1.61380832, 1.60478651,
    1.63396035, 1.53505068, 1.65534289, 1.67132281, 1.80317197, 1.6767314, 1.65700938, 1.68426259,
    1.65339716, 1.67540638, 1.73298504, 1.94067348, 1.67893609, 1.70635117, 1.5730906, 1.61928553,
    1.87148809, 1.56244866, 1.56697152, 1.61584394, 1.62759496, 1.55480378, 1.73484107, 1.79055143,
    1.64688773, 1.66121492, 1.60135887, 1.75254572, 1.64798332, 1.62989921, 1.61381592, 1.60792883,
    1.63939668, 1.53075757, 1.65371318, 1.66801185, 1.80029087, 1.67591476, 1.65655173, 1.68533454,
];

/// `dit.config_json` (the diffusers transformer config).
#[derive(Clone, Debug)]
pub struct IdConfig {
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub adaln_dim: usize,
    /// 128 = 32 latent channels · 2×2
    pub in_channels: usize,
    /// 512 = 32 · 4×4
    pub ref_in_channels: usize,
    /// 53248 = 4096 · 13
    pub llm_dim: usize,
    pub rope_theta: f64,
    pub mrope_section: [usize; 3],
    pub norm_eps: f32,
    /// [head_dim/2] rotary inverse frequencies (`rope_inv_freq`, else
    /// computed in f64 and rounded once).
    pub inv_freq: Vec<f32>,
}

impl IdConfig {
    pub fn from_json(v: &serde_json::Value) -> Result<Self, String> {
        let u = |k: &str| -> Result<usize, String> {
            v[k].as_u64().map(|x| x as usize).ok_or_else(|| format!("dit config: missing {k}"))
        };
        let n_heads = u("num_attention_heads")?;
        let head_dim = u("attention_head_dim")?;
        let sec: Vec<usize> = v["mrope_section"]
            .as_array()
            .ok_or("dit config: mrope_section")?
            .iter()
            .map(|x| x.as_u64().unwrap_or(0) as usize)
            .collect();
        if sec.len() != 3 || 2 * sec.iter().sum::<usize>() > head_dim {
            return Err(format!("dit config: mrope_section {sec:?} does not fit head_dim {head_dim}"));
        }
        if v["cortiq_qk_layout"].as_str() != Some("pairs") {
            return Err("dit config: q/k rows are not in the packed pair layout (repack with this cortiq)".into());
        }
        let rope_theta = v["rope_theta"].as_f64().unwrap_or(5e6);
        let inv_freq: Vec<f32> = match v["rope_inv_freq"].as_array() {
            Some(a) => a.iter().map(|x| x.as_f64().unwrap_or(f64::NAN) as f32).collect(),
            None => (0..head_dim / 2)
                .map(|j| (1.0 / rope_theta.powf((2 * j) as f64 / head_dim as f64)) as f32)
                .collect(),
        };
        if inv_freq.len() != head_dim / 2 || inv_freq.iter().any(|f| !f.is_finite()) {
            return Err(format!("dit config: rope_inv_freq must hold {} finite values", head_dim / 2));
        }
        Ok(Self {
            dim: n_heads * head_dim,
            n_layers: u("num_layers")?,
            n_heads,
            head_dim,
            ffn_dim: u("intermediate_size")?,
            adaln_dim: u("adaln_dim")?,
            in_channels: u("in_channels")?,
            ref_in_channels: u("ref_in_channels")?,
            llm_dim: u("llm_features_dim")?,
            rope_theta,
            mrope_section: [sec[0], sec[1], sec[2]],
            norm_eps: v["norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            inv_freq,
        })
    }
}

/// `ideogram.config_json`: the pipeline recipe written by the packer.
#[derive(Clone, Debug)]
pub struct IdRecipe {
    /// Per packed channel (patch row, patch col, channel), 128 each.
    pub latent_shift: Vec<f32>,
    pub latent_scale: Vec<f32>,
    pub taps: Vec<usize>,
    pub steps: usize,
    pub mu: f64,
    pub std: f64,
    pub alpha: f64,
    pub logsnr_min: f64,
    pub logsnr_max: f64,
    pub patch: usize,
    pub ref_patch: usize,
    pub ae_scale: usize,
    pub ae_channels: usize,
    pub max_text_tokens: usize,
    pub max_reference_tokens: usize,
    pub max_reference_pixels: usize,
    pub min_side: usize,
    pub max_side: usize,
    pub max_pixels: usize,
    pub max_aspect: f64,
    pub height: usize,
    pub width: usize,
}

impl IdRecipe {
    pub fn from_json(v: &serde_json::Value) -> Result<Self, String> {
        let fv = |k: &str| -> Result<Vec<f32>, String> {
            v[k].as_array()
                .ok_or_else(|| format!("ideogram config: missing {k}"))?
                .iter()
                .map(|x| x.as_f64().map(|f| f as f32).ok_or_else(|| format!("ideogram config: {k}")))
                .collect()
        };
        let u = |k: &str, d: usize| v[k].as_u64().map(|x| x as usize).unwrap_or(d);
        let f = |k: &str, d: f64| v[k].as_f64().unwrap_or(d);
        let r = Self {
            latent_shift: fv("latent_shift")?,
            latent_scale: fv("latent_scale")?,
            taps: v["taps"]
                .as_array()
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|t| t as usize)).collect())
                .unwrap_or_else(|| QWEN3_VL_TAPS.to_vec()),
            steps: u("steps", 12),
            mu: f("mu", 1.25),
            std: f("std", 2.25),
            alpha: f("alpha", 0.25),
            logsnr_min: f("logsnr_min", -15.0),
            logsnr_max: f("logsnr_max", 18.0),
            patch: u("patch_size", 2),
            ref_patch: u("reference_patch_size", 4),
            ae_scale: u("ae_scale_factor", 8),
            ae_channels: u("ae_channels", 32),
            max_text_tokens: u("max_text_tokens", 2048),
            max_reference_tokens: u("max_reference_tokens", 20480),
            max_reference_pixels: u("max_reference_pixels", 4096 * 4096),
            min_side: u("min_image_side", 256),
            max_side: u("max_image_side", 8192),
            max_pixels: u("max_image_pixels", 4096 * 4096),
            max_aspect: f("max_aspect_ratio", 6.0),
            height: u("height", 1024),
            width: u("width", 1024),
        };
        let pd = r.patch * r.patch * r.ae_channels;
        if r.latent_shift.len() != pd || r.latent_scale.len() != pd {
            return Err(format!("ideogram config: latent norm must have {pd} entries"));
        }
        Ok(r)
    }

    /// The reference's `_check_image_size`.
    pub fn check_size(&self, what: &str, w: usize, h: usize) -> Result<(), String> {
        let (lo, hi) = (w.min(h), w.max(h));
        if lo < self.min_side
            || hi > self.max_side
            || w * h > self.max_pixels
            || hi as f64 > self.max_aspect * lo as f64
        {
            return Err(format!(
                "{what} is {w}x{h} (width x height), outside the sizes the model supports: each side from {} to {} pixels, at most {} pixels in total and an aspect ratio of at most {}:1",
                self.min_side, self.max_side, self.max_pixels, self.max_aspect
            ));
        }
        Ok(())
    }

    /// The reference's `_snap_reference_size`: (width, height) on the
    /// reference token grid (multiples of ae_scale·ref_patch = 32 px).
    pub fn snap_reference_size(&self, w: usize, h: usize) -> (usize, usize) {
        let pps = self.ae_scale * self.ref_patch;
        let scale = (self.max_reference_pixels as f64 / (w * h) as f64).sqrt().min(1.0);
        let nw = ((w as f64 * scale) as usize / pps * pps).max(pps);
        let nh = ((h as f64 * scale) as usize / pps * pps).max(pps);
        (nw, nh)
    }

    /// The resolution-aware logit-normal schedule: `steps + 1` values
    /// (`schedule(step_intervals[i])`, i = 0..=steps), t = 0 is noise.
    /// Step k (k = 0..steps) goes from `t[steps − k]` to `t[steps − k − 1]`.
    pub fn schedule(&self, height: usize, width: usize, steps: usize) -> Vec<f32> {
        let mean = self.mu + self.alpha * ((height * width) as f64 / (512.0 * 512.0)).ln();
        let t_min = 1.0 / (1.0 + (0.5 * self.logsnr_max).exp());
        let t_max = 1.0 / (1.0 + (0.5 * self.logsnr_min).exp());
        linspace_f32(0.0, 1.0, steps + 1)
            .into_iter()
            .map(|u| {
                let z = ndtri(u as f64);
                let y = mean + self.std * z;
                let t = 1.0 - expit(y);
                // torch.clamp(NaN) keeps NaN; ndtri(0|1) = ∓inf gives 1|0 here.
                t.clamp(t_min, t_max) as f32
            })
            .collect()
    }
}

/// torch.special.expit in f64.
fn expit(y: f64) -> f64 {
    1.0 / (1.0 + (-y).exp())
}

/// torch.linspace(start, end, n) in f32 (the CPU kernel's two-sided order).
pub fn linspace_f32(start: f32, end: f32, n: usize) -> Vec<f32> {
    if n == 1 {
        return vec![start];
    }
    let step = (end - start) / (n - 1) as f32;
    let half = n / 2;
    (0..n)
        .map(|i| if i < half { start + step * i as f32 } else { end - step * (n - 1 - i) as f32 })
        .collect()
}

/// Inverse of the standard normal CDF (Cephes `ndtri`, the routine torch's
/// `special.ndtri` ports). ndtri(0) = −∞, ndtri(1) = +∞.
pub fn ndtri(y0: f64) -> f64 {
    const S2PI: f64 = 2.506_628_274_631_000_5;
    const EXPM2: f64 = 0.135_335_283_236_612_69;
    const P0: [f64; 5] = [
        -5.996_335_010_141_079e1,
        9.800_107_541_859_997e1,
        -5.667_628_574_690_703e1,
        1.393_126_093_872_796_8e1,
        -1.239_165_838_673_812_6,
    ];
    const Q0: [f64; 8] = [
        1.954_488_583_381_417_6,
        4.676_279_128_988_815,
        8.636_024_213_908_906e1,
        -2.254_626_878_541_193_7e2,
        2.002_602_123_800_606_6e2,
        -8.203_722_561_683_334e1,
        1.590_562_251_262_117e1,
        -1.183_316_211_213_300_3,
    ];
    const P1: [f64; 9] = [
        4.055_448_923_059_624,
        3.152_510_945_998_938_6e1,
        5.716_281_922_464_213e1,
        4.408_050_738_932_008e1,
        1.468_495_619_288_580_2e1,
        2.186_633_068_507_902_7,
        -1.402_560_791_713_545e-1,
        -3.504_246_268_278_482e-2,
        -8.574_567_851_546_854e-4,
    ];
    const Q1: [f64; 8] = [
        1.577_998_832_564_667_4e1,
        4.539_076_351_288_792e1,
        4.131_720_382_546_720_4e1,
        1.504_253_856_929_075e1,
        2.504_649_462_083_094,
        -1.421_829_228_547_877_9e-1,
        -3.808_064_076_915_783e-2,
        -9.332_594_808_954_574e-4,
    ];
    const P2: [f64; 9] = [
        3.237_748_917_769_460_4,
        6.915_228_890_689_842,
        3.938_810_252_924_744_4,
        1.333_034_608_158_075_4,
        2.014_853_895_491_790_8e-1,
        1.237_166_348_178_200_2e-2,
        3.015_815_535_082_354e-4,
        2.658_069_746_867_375_5e-6,
        6.239_745_391_849_833e-9,
    ];
    const Q2: [f64; 8] = [
        6.024_270_393_647_42,
        3.679_835_638_561_609,
        1.377_020_994_890_813_3,
        2.162_369_935_944_966_4e-1,
        1.342_040_060_885_431_9e-2,
        3.280_144_646_821_277_4e-4,
        2.892_478_647_453_806_8e-6,
        6.790_194_080_099_813e-9,
    ];
    fn polevl(x: f64, c: &[f64]) -> f64 {
        c.iter().fold(0.0, |acc, &k| acc * x + k)
    }
    fn p1evl(x: f64, c: &[f64]) -> f64 {
        c.iter().fold(1.0, |acc, &k| acc * x + k)
    }
    if y0 <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if y0 >= 1.0 {
        return f64::INFINITY;
    }
    let mut code = true;
    let mut y = y0;
    if y > 1.0 - EXPM2 {
        y = 1.0 - y;
        code = false;
    }
    if y > EXPM2 {
        y -= 0.5;
        let y2 = y * y;
        let x = y + y * (y2 * polevl(y2, &P0) / p1evl(y2, &Q0));
        return x * S2PI;
    }
    let x = (-2.0 * y.ln()).sqrt();
    let x0 = x - x.ln() / x;
    let z = 1.0 / x;
    let x1 = if x < 8.0 {
        z * polevl(z, &P1) / p1evl(z, &Q1)
    } else {
        z * polevl(z, &P2) / p1evl(z, &Q2)
    };
    let x = x0 - x1;
    if code {
        -x
    } else {
        x
    }
}

// ───────────────────────────── small helpers (copied, not shared) ─────

struct SendRows(*mut f32);
unsafe impl Send for SendRows {}
unsafe impl Sync for SendRows {}
impl SendRows {
    /// SAFETY: caller guarantees disjoint `[off, off+len)` per worker.
    #[allow(clippy::mut_from_ref)]
    unsafe fn row(&self, off: usize, len: usize) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(off), len) }
    }
}

fn pool_rows(pool: Option<&Pool>, n: usize, f: &(dyn Fn(usize, usize) + Sync)) {
    match pool {
        Some(p) => p.run_rows(n, f),
        None => f(0, n),
    }
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// RMSNorm (plain weight), f64 accumulation, into `dst`.
fn rms_norm_into(x: &[f32], w: &[f32], eps: f64, dst: &mut [f32]) {
    let ss = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ss + eps).sqrt();
    for ((d, &v), &g) in dst.iter_mut().zip(x).zip(w) {
        *d = (v as f64 * inv) as f32 * g;
    }
}

fn rms_norm_inplace(v: &mut [f32], w: &[f32], eps: f64) {
    let ss = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / v.len() as f64;
    let inv = 1.0 / (ss + eps).sqrt();
    for (x, &g) in v.iter_mut().zip(w) {
        *x = (*x as f64 * inv) as f32 * g;
    }
}

/// Row softmax, in place (f32, max-subtracted; f64 denominator).
fn softmax_inplace(row: &mut [f32]) {
    let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut den = 0f64;
    for r in row.iter_mut() {
        *r = (*r - mx).exp();
        den += *r as f64;
    }
    let inv = (1.0 / den) as f32;
    for r in row.iter_mut() {
        *r *= inv;
    }
}

/// A 2-D weight kept as its mapped 16/32-bit bytes and widened one row at
/// a time (the adaLN matrices only feed per-image precomputes; widening
/// all 34 of them would hold 1.3 GB of f32).
pub(crate) struct Mat16 {
    model: Arc<CmfModel>,
    idx: usize,
    pub rows: usize,
    pub cols: usize,
}

impl Mat16 {
    fn load(model: &Arc<CmfModel>, name: &str) -> Result<Self, String> {
        let idx = model.tensor_index(name).ok_or_else(|| format!("missing tensor {name}"))?;
        let e = &model.tensors[idx];
        if e.shape.len() != 2 {
            return Err(format!("{name}: expected 2-D"));
        }
        if !matches!(e.dtype, TensorDtype::Bf16 | TensorDtype::F16 | TensorDtype::F32) {
            return Err(format!("{name}: expected bf16/f16/f32, found {:?}", e.dtype));
        }
        Ok(Self { model: model.clone(), idx, rows: e.shape[0], cols: e.shape[1] })
    }

    fn row(&self, r: usize, dst: &mut [f32]) {
        let e = &self.model.tensors[self.idx];
        let b = self.model.entry_bytes(e);
        let c = self.cols;
        match e.dtype {
            TensorDtype::Bf16 => {
                for (j, d) in dst.iter_mut().enumerate() {
                    let o = (r * c + j) * 2;
                    *d = f32::from_bits((u16::from_le_bytes([b[o], b[o + 1]]) as u32) << 16);
                }
            }
            TensorDtype::F16 => {
                for (j, d) in dst.iter_mut().enumerate() {
                    let o = (r * c + j) * 2;
                    *d = cortiq_core::quant::f16_to_f32(u16::from_le_bytes([b[o], b[o + 1]]));
                }
            }
            _ => {
                for (j, d) in dst.iter_mut().enumerate() {
                    let o = (r * c + j) * 4;
                    *d = f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
                }
            }
        }
    }

    /// y[s][o] = Σ_k W[o, k]·xs[s][k] + b[o] for every input, f64 sums,
    /// each row widened once.
    fn apply_multi(&self, xs: &[Vec<f32>], b: &[f32], pool: Option<&Pool>) -> Vec<Vec<f32>> {
        let (rows, cols) = (self.rows, self.cols);
        let n = xs.len();
        let mut out = vec![0f32; n * rows];
        let op = SendRows(out.as_mut_ptr());
        pool_rows(pool, rows, &|lo, hi| {
            let mut w = vec![0f32; cols];
            for o in lo..hi {
                self.row(o, &mut w);
                for (si, x) in xs.iter().enumerate() {
                    let s: f64 = w.iter().zip(x).map(|(&a, &c)| a as f64 * c as f64).sum();
                    // SAFETY: disjoint output indices per worker.
                    unsafe { op.row(si * rows + o, 1)[0] = (s + b[o] as f64) as f32 };
                }
            }
        });
        out.chunks(rows.max(1)).map(|c| c.to_vec()).collect()
    }
}

/// One transformer block.
pub(crate) struct IdBlock {
    adaln_w: Mat16,
    adaln_b: Vec<f32>,
    pub(crate) norm1: Vec<f32>,
    pub(crate) norm2: Vec<f32>,
    pub(crate) ffn_norm1: Vec<f32>,
    pub(crate) ffn_norm2: Vec<f32>,
    pub(crate) norm_q: Vec<f32>,
    pub(crate) norm_k: Vec<f32>,
    q: Proj,
    k: Proj,
    v: Proj,
    o: Proj,
    w1: Proj,
    w2: Proj,
    w3: Proj,
    /// Tensor indices [q, k, v, o, w1, w3, w2] in the container.
    pub(crate) idx: Option<[usize; 7]>,
}

/// Rows of one packed sequence (batch 1).
#[derive(Clone, Debug)]
pub struct IdLayout {
    pub n_text: usize,
    pub n_ref: usize,
    /// Output image token grid (H/16, W/16).
    pub grid: (usize, usize),
    /// (t, h, w) per row, in sequence order [text, refs, image].
    pub pos: Vec<[i64; 3]>,
}

impl IdLayout {
    pub fn n_img(&self) -> usize {
        self.grid.0 * self.grid.1
    }
    pub fn cond_len(&self) -> usize {
        self.n_text + self.n_ref
    }
    pub fn rows(&self) -> usize {
        self.cond_len() + self.n_img()
    }

    /// The reference's `_build_inputs` positions for one prompt: text
    /// (i, i, i); each reference grid as a Qwen-VL image block anchored
    /// past the text; the output grid at `IMAGE_POSITION_OFFSET`.
    pub fn new(n_text: usize, ref_grids: &[(usize, usize)], grid: (usize, usize)) -> Self {
        let mut pos: Vec<[i64; 3]> = (0..n_text as i64).map(|i| [i, i, i]).collect();
        let mut blocks: Vec<[i64; 3]> = Vec::new();
        let mut next_start = 0i64;
        for &(gh, gw) in ref_grids {
            let off = next_start + 1;
            for r in 0..gh as i64 {
                for c in 0..gw as i64 {
                    blocks.push([off, r + off, c + off]);
                }
            }
            next_start = off + gh.max(gw) as i64;
        }
        if let Some(mn) = blocks.iter().flat_map(|p| p.iter().copied()).min() {
            for p in &mut blocks {
                for v in p.iter_mut() {
                    *v = *v - mn + n_text as i64;
                }
            }
        }
        let n_ref = blocks.len();
        pos.extend(blocks);
        for r in 0..grid.0 as i64 {
            for c in 0..grid.1 as i64 {
                pos.push([IMAGE_POSITION_OFFSET, IMAGE_POSITION_OFFSET + r, IMAGE_POSITION_OFFSET + c]);
            }
        }
        Self { n_text, n_ref, grid, pos }
    }
}

/// RoPE (cos, sin) per row and frequency, [rows · hd/2] each, in the
/// packed pair layout; angles `inv[j] · pos` in f32 as the reference
/// multiplies them.
pub fn rope_tables(pos: &[[i64; 3]], inv: &[f32], sec: [usize; 3]) -> (Vec<f32>, Vec<f32>) {
    let half = inv.len();
    let axis: Vec<usize> = (0..half)
        .map(|j| {
            if j % 3 == 1 && j < 3 * sec[1] {
                1
            } else if j % 3 == 2 && j < 3 * sec[2] {
                2
            } else {
                0
            }
        })
        .collect();
    let mut cos = Vec::with_capacity(pos.len() * half);
    let mut sin = Vec::with_capacity(pos.len() * half);
    for p in pos {
        for j in 0..half {
            let ang = inv[j] * p[axis[j]] as f32;
            cos.push(ang.cos());
            sin.push(ang.sin());
        }
    }
    (cos, sin)
}

/// Per-(prompt, references, resolution) state.
pub struct IdPrepared {
    pub layout: IdLayout,
    /// [cond_len, dim]: the embedded text and reference rows.
    pub cond: Vec<f32>,
    pub rope: (Vec<f32>, Vec<f32>),
    /// Whether a device program was prepared for it.
    pub device: bool,
    pub key: u64,
}

/// The Ideogram 4.6 transformer, from a packed `.cmf` (`dit.*`).
pub struct IdeogramDit {
    pub cfg: IdConfig,
    pub model: Arc<CmfModel>,
    /// input_proj [dim, 128]; bias + embed_image_indicator[1] + reference_latent_indicator[0]
    in_w: Vec<f32>,
    in_b: Vec<f32>,
    /// ref_latent_proj [dim, 512]; bias + eii[0] + rli[1]
    ref_w: Vec<f32>,
    ref_b: Vec<f32>,
    /// llm_cond_norm [53248]; llm_cond_proj [dim, 53248]; bias + eii[0] + rli[0]
    llm_norm: Vec<f32>,
    llm_w: Proj,
    llm_b: Vec<f32>,
    t_in_w: Mat16,
    t_in_b: Vec<f32>,
    t_out_w: Mat16,
    t_out_b: Vec<f32>,
    adaln_proj_w: Mat16,
    adaln_proj_b: Vec<f32>,
    final_mod_w: Mat16,
    final_mod_b: Vec<f32>,
    /// final_layer.linear [128, dim]
    pub(crate) final_w: Vec<f32>,
    pub(crate) final_b: Vec<f32>,
    pub(crate) layers: Vec<IdBlock>,
    pool: Option<Arc<Pool>>,
    /// Set once the device declined a block: the run stays on the host.
    device_off: std::sync::atomic::AtomicBool,
}

fn cmf_f32(model: &CmfModel, name: &str) -> Result<Vec<f32>, String> {
    crate::dit::cmf_f32(model, name)
}

impl IdeogramDit {
    pub fn from_cmf(model: &Arc<CmfModel>) -> Result<Self, String> {
        let cfg: serde_json::Value = serde_json::from_slice(
            model.tensor_bytes("dit.config_json").map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("dit.config_json: {e}"))?;
        let cfg = IdConfig::from_json(&cfg)?;
        let f = |n: &str| cmf_f32(model, &format!("dit.{n}"));
        let proj = |n: &str| -> Result<(Proj, Option<usize>), String> {
            let full = format!("dit.{n}");
            // an f16 DiT stays mapped: its f32 copy would hold 35 GB the CUDA blocks never read
            Ok((Proj::from_model_f16_mapped(model, &full)?, model.tensor_index(&full)))
        };
        let block = |i: usize| -> Result<IdBlock, String> {
            let p = format!("layers.{i}");
            let (q, iq) = proj(&format!("{p}.attention.to_q.weight"))?;
            let (k, ik) = proj(&format!("{p}.attention.to_k.weight"))?;
            let (v, iv) = proj(&format!("{p}.attention.to_v.weight"))?;
            let (o, io) = proj(&format!("{p}.attention.to_out.0.weight"))?;
            let (w1, i1) = proj(&format!("{p}.feed_forward.w1.weight"))?;
            let (w2, i2) = proj(&format!("{p}.feed_forward.w2.weight"))?;
            let (w3, i3) = proj(&format!("{p}.feed_forward.w3.weight"))?;
            let idx = match (iq, ik, iv, io, i1, i3, i2) {
                (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f), Some(g)) => Some([a, b, c, d, e, f, g]),
                _ => None,
            };
            Ok(IdBlock {
                adaln_w: Mat16::load(model, &format!("dit.{p}.adaln_modulation.weight"))?,
                adaln_b: f(&format!("{p}.adaln_modulation.bias"))?,
                norm1: f(&format!("{p}.attention_norm1.weight"))?,
                norm2: f(&format!("{p}.attention_norm2.weight"))?,
                ffn_norm1: f(&format!("{p}.ffn_norm1.weight"))?,
                ffn_norm2: f(&format!("{p}.ffn_norm2.weight"))?,
                norm_q: f(&format!("{p}.attention.norm_q.weight"))?,
                norm_k: f(&format!("{p}.attention.norm_k.weight"))?,
                q,
                k,
                v,
                o,
                w1,
                w2,
                w3,
                idx,
            })
        };
        let layers: Result<Vec<IdBlock>, String> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..cfg.n_layers).map(|i| sc.spawn(move || block(i))).collect();
            hs.into_iter().map(|h| h.join().map_err(|_| "block loader panicked".to_string())?).collect()
        });
        let layers = layers?;
        let dim = cfg.dim;
        let eii = f("embed_image_indicator.weight")?;
        let rli = f("reference_latent_indicator.weight")?;
        if eii.len() != 2 * dim || rli.len() != 2 * dim {
            return Err("indicator embeddings must be [2, dim]".into());
        }
        let fold = |b: Vec<f32>, img: usize, rf: usize| -> Vec<f32> {
            b.iter()
                .enumerate()
                .map(|(j, &v)| v + eii[img * dim + j] + rli[rf * dim + j])
                .collect()
        };
        let (llm_w, _) = proj("llm_cond_proj.weight")?;
        Ok(Self {
            in_w: f("input_proj.weight")?,
            in_b: fold(f("input_proj.bias")?, 1, 0),
            ref_w: f("ref_latent_proj.weight")?,
            ref_b: fold(f("ref_latent_proj.bias")?, 0, 1),
            llm_norm: f("llm_cond_norm.weight")?,
            llm_w,
            llm_b: fold(f("llm_cond_proj.bias")?, 0, 0),
            t_in_w: Mat16::load(model, "dit.t_embedding.mlp_in.weight")?,
            t_in_b: f("t_embedding.mlp_in.bias")?,
            t_out_w: Mat16::load(model, "dit.t_embedding.mlp_out.weight")?,
            t_out_b: f("t_embedding.mlp_out.bias")?,
            adaln_proj_w: Mat16::load(model, "dit.adaln_proj.weight")?,
            adaln_proj_b: f("adaln_proj.bias")?,
            final_mod_w: Mat16::load(model, "dit.final_layer.adaln_modulation.weight")?,
            final_mod_b: f("final_layer.adaln_modulation.bias")?,
            final_w: f("final_layer.linear.weight")?,
            final_b: f("final_layer.linear.bias")?,
            layers,
            pool: Pool::from_env(),
            device_off: std::sync::atomic::AtomicBool::new(false),
            cfg,
            model: model.clone(),
        })
    }

    fn pool(&self) -> Option<&Pool> {
        self.pool.as_deref()
    }

    pub fn layers_len(&self) -> usize {
        self.layers.len()
    }

    /// adaLN inputs `silu(adaln_proj(t_embedding(t)))` [adaln_dim] per t.
    pub fn adaln_inputs(&self, ts: &[f32]) -> Vec<Vec<f32>> {
        let dim = self.cfg.dim;
        let half = dim / 2;
        // freq = exp(arange(half) · −(ln 1e4 / (half − 1))) in f32
        let c = -((1e4f64).ln() / (half - 1) as f64) as f32;
        let freq: Vec<f32> = (0..half).map(|i| (i as f32 * c).exp()).collect();
        let sinus: Vec<Vec<f32>> = ts
            .iter()
            .map(|&t| {
                let scaled = 1e4f32 * (t - 0.0) / (1.0 - 0.0);
                let mut e = vec![0f32; dim];
                for i in 0..half {
                    let a = scaled * freq[i];
                    e[i] = a.sin();
                    e[half + i] = a.cos();
                }
                e
            })
            .collect();
        let h: Vec<Vec<f32>> = self
            .t_in_w
            .apply_multi(&sinus, &self.t_in_b, self.pool())
            .into_iter()
            .map(|v| v.into_iter().map(silu).collect())
            .collect();
        let t_cond = self.t_out_w.apply_multi(&h, &self.t_out_b, self.pool());
        self.adaln_proj_w
            .apply_multi(&t_cond, &self.adaln_proj_b, self.pool())
            .into_iter()
            .map(|v| v.into_iter().map(silu).collect())
            .collect()
    }

    /// Raw `adaln_modulation(adaln)` for every step and layer:
    /// [steps][n_layers][4·dim] (no 1+, no tanh).
    pub fn mods_for_steps(&self, adaln: &[Vec<f32>]) -> Vec<f32> {
        let md = 4 * self.cfg.dim;
        let per = self.layers.len() * md;
        let mut out = vec![0f32; adaln.len() * per];
        for (li, b) in self.layers.iter().enumerate() {
            let ys = b.adaln_w.apply_multi(adaln, &b.adaln_b, self.pool());
            for (si, y) in ys.iter().enumerate() {
                out[si * per + li * md..si * per + (li + 1) * md].copy_from_slice(y);
            }
        }
        out
    }

    /// 1 + final adaLN(silu(adaln)) per step: [steps][dim].
    pub fn final_scale_for_steps(&self, adaln: &[Vec<f32>]) -> Vec<f32> {
        let xs: Vec<Vec<f32>> = adaln.iter().map(|a| a.iter().map(|&v| silu(v)).collect()).collect();
        self.final_mod_w
            .apply_multi(&xs, &self.final_mod_b, self.pool())
            .into_iter()
            .flat_map(|v| v.into_iter().map(|x| 1.0 + x))
            .collect()
    }

    /// Text rows: features [n, llm_dim] (h·13 + tap order) → [n, dim].
    pub fn embed_text(&self, feats: &[f32], n: usize) -> Vec<f32> {
        let (ld, dim) = (self.cfg.llm_dim, self.cfg.dim);
        let mut xn = vec![0f32; n * ld];
        for (o, src) in xn.chunks_exact_mut(ld).zip(feats.chunks_exact(ld)) {
            rms_norm_into(src, &self.llm_norm, 1e-6, o);
        }
        let mut out = vec![0f32; n * dim];
        crate::zimage::lin(&self.llm_w, &xn, n, &mut out, self.pool());
        for row in out.chunks_exact_mut(dim) {
            for (v, &b) in row.iter_mut().zip(&self.llm_b) {
                *v += b;
            }
        }
        out
    }

    /// Reference rows: normalized latent tokens [n, 512] → [n, dim].
    pub fn embed_refs(&self, refs: &[f32], n: usize) -> Vec<f32> {
        self.affine(refs, n, self.cfg.ref_in_channels, &self.ref_w, &self.ref_b)
    }

    /// Image rows: noisy latent tokens [n, 128] → [n, dim].
    pub fn embed_image(&self, x_tok: &[f32], n: usize) -> Vec<f32> {
        self.affine(x_tok, n, self.cfg.in_channels, &self.in_w, &self.in_b)
    }

    fn affine(&self, x: &[f32], n: usize, k: usize, w: &[f32], b: &[f32]) -> Vec<f32> {
        let dim = self.cfg.dim;
        let mut out = vec![0f32; n * dim];
        host_gemm::gemm_nt(&x[..n * k], w, &mut out, n, k, dim, self.pool());
        for row in out.chunks_exact_mut(dim) {
            for (v, &bb) in row.iter_mut().zip(b) {
                *v += bb;
            }
        }
        out
    }

    /// Once per (prompt, references, resolution): the conditioning rows and
    /// the rope tables. `feats` [n_text, llm_dim], `refs` [n_ref, 512].
    pub fn prepare(&self, feats: &[f32], refs: &[f32], layout: IdLayout, key: u64) -> Result<IdPrepared, String> {
        if feats.len() != layout.n_text * self.cfg.llm_dim || layout.n_text == 0 {
            return Err(format!(
                "text features: {} floats for {} tokens of {}",
                feats.len(),
                layout.n_text,
                self.cfg.llm_dim
            ));
        }
        if refs.len() != layout.n_ref * self.cfg.ref_in_channels {
            return Err(format!("reference latents: {} floats for {} tokens", refs.len(), layout.n_ref));
        }
        let mut cond = self.embed_text(feats, layout.n_text);
        if layout.n_ref > 0 {
            cond.extend(self.embed_refs(refs, layout.n_ref));
        }
        let rope = rope_tables(&layout.pos, &self.cfg.inv_freq, self.cfg.mrope_section);
        Ok(IdPrepared { layout, cond, rope, device: false, key })
    }

    /// Full bidirectional attention over [n, nh·hd] (q/k normed and rotated).
    fn attention(&self, q_all: &[f32], k_all: &[f32], v_all: &[f32], n: usize, attn: &mut [f32]) {
        let (nh, hd) = (self.cfg.n_heads, self.cfg.head_dim);
        let pool = self.pool();
        let scale = 1.0 / (hd as f32).sqrt();
        let mut qh = vec![0f32; n * hd];
        let mut kh = vec![0f32; n * hd];
        let mut vt = vec![0f32; hd * n];
        let mut scores = vec![0f32; n * n];
        let mut oh = vec![0f32; n * hd];
        for hh in 0..nh {
            {
                let (sq, sk) = (SendRows(qh.as_mut_ptr()), SendRows(kh.as_mut_ptr()));
                let sv = SendRows(vt.as_mut_ptr());
                pool_rows(pool, n, &|lo, hi| {
                    for p in lo..hi {
                        let src = (p * nh + hh) * hd;
                        // SAFETY: workers cover disjoint token ranges.
                        let qd = unsafe { sq.row(p * hd, hd) };
                        for (d, &v) in q_all[src..src + hd].iter().enumerate() {
                            qd[d] = v * scale;
                        }
                        unsafe { sk.row(p * hd, hd) }.copy_from_slice(&k_all[src..src + hd]);
                        for (d, &val) in v_all[src..src + hd].iter().enumerate() {
                            unsafe { sv.row(d * n + p, 1)[0] = val };
                        }
                    }
                });
            }
            host_gemm::gemm_nt(&qh, &kh, &mut scores, n, hd, n, pool);
            {
                let sp = SendRows(scores.as_mut_ptr());
                pool_rows(pool, n, &|lo, hi| {
                    for r in lo..hi {
                        // SAFETY: disjoint rows.
                        softmax_inplace(unsafe { sp.row(r * n, n) });
                    }
                });
            }
            host_gemm::gemm_nt(&scores, &vt, &mut oh, n, n, hd, pool);
            let sa = SendRows(attn.as_mut_ptr());
            pool_rows(pool, n, &|lo, hi| {
                for p in lo..hi {
                    // SAFETY: disjoint tokens.
                    unsafe { sa.row((p * nh + hh) * hd, hd) }.copy_from_slice(&oh[p * hd..(p + 1) * hd]);
                }
            });
        }
    }

    /// One block on the host, in place on `x` [n, dim]; `m` = its raw
    /// modulation [4·dim].
    pub fn block_cpu(&self, li: usize, x: &mut [f32], n: usize, rope: (&[f32], &[f32]), m: &[f32]) {
        let b = &self.layers[li];
        let (hs, nh, hd) = (self.cfg.dim, self.cfg.n_heads, self.cfg.head_dim);
        let eps = self.cfg.norm_eps as f64;
        let pool = self.pool();
        let s_msa = &m[..hs];
        let g_msa: Vec<f32> = m[hs..2 * hs].iter().map(|v| v.tanh()).collect();
        let s_mlp = &m[2 * hs..3 * hs];
        let g_mlp: Vec<f32> = m[3 * hs..4 * hs].iter().map(|v| v.tanh()).collect();
        let norm_scaled = |src: &[f32], w: &[f32], s: &[f32], dst: &mut [f32]| {
            let sr = SendRows(dst.as_mut_ptr());
            pool_rows(pool, n, &|lo, hi| {
                for p in lo..hi {
                    // SAFETY: disjoint rows.
                    let row = unsafe { sr.row(p * hs, hs) };
                    rms_norm_into(&src[p * hs..(p + 1) * hs], w, eps, row);
                    for (r, &sc) in row.iter_mut().zip(s) {
                        *r *= 1.0 + sc;
                    }
                }
            });
        };
        let residual = |src: &[f32], w: &[f32], gate: &[f32], x: &mut [f32]| {
            let sr = SendRows(x.as_mut_ptr());
            pool_rows(pool, n, &|lo, hi| {
                let mut tmp = vec![0f32; hs];
                for p in lo..hi {
                    rms_norm_into(&src[p * hs..(p + 1) * hs], w, eps, &mut tmp);
                    // SAFETY: disjoint rows.
                    let dst = unsafe { sr.row(p * hs, hs) };
                    for ((d, &v), &g) in dst.iter_mut().zip(&tmp).zip(gate) {
                        *d += g * v;
                    }
                }
            });
        };
        let mut xn = vec![0f32; n * hs];
        norm_scaled(x, &b.norm1, s_msa, &mut xn);
        let mut q_all = vec![0f32; n * hs];
        let mut k_all = vec![0f32; n * hs];
        let mut v_all = vec![0f32; n * hs];
        crate::zimage::lin(&b.q, &xn, n, &mut q_all, pool);
        crate::zimage::lin(&b.k, &xn, n, &mut k_all, pool);
        crate::zimage::lin(&b.v, &xn, n, &mut v_all, pool);
        let (cos, sin) = rope;
        let pairs = hd / 2;
        for (all, w) in [(&mut q_all, &b.norm_q), (&mut k_all, &b.norm_k)] {
            let sr = SendRows(all.as_mut_ptr());
            pool_rows(pool, n, &|lo, hi| {
                for p in lo..hi {
                    for h in 0..nh {
                        // SAFETY: disjoint tokens.
                        let v = unsafe { sr.row((p * nh + h) * hd, hd) };
                        rms_norm_inplace(v, w, 1e-5);
                        for j in 0..pairs {
                            let (c, s) = (cos[p * pairs + j], sin[p * pairs + j]);
                            let (a, bb) = (v[2 * j], v[2 * j + 1]);
                            v[2 * j] = a * c - bb * s;
                            v[2 * j + 1] = bb * c + a * s;
                        }
                    }
                }
            });
        }
        let mut attn = vec![0f32; n * hs];
        self.attention(&q_all, &k_all, &v_all, n, &mut attn);
        drop((q_all, k_all, v_all));
        let mut proj = vec![0f32; n * hs];
        crate::zimage::lin(&b.o, &attn, n, &mut proj, pool);
        drop(attn);
        residual(&proj, &b.norm2, &g_msa, x);
        norm_scaled(x, &b.ffn_norm1, s_mlp, &mut xn);
        let inter = b.w1.rows();
        let mut g_all = vec![0f32; n * inter];
        let mut u_all = vec![0f32; n * inter];
        crate::zimage::lin(&b.w1, &xn, n, &mut g_all, pool);
        crate::zimage::lin(&b.w3, &xn, n, &mut u_all, pool);
        {
            let sg = SendRows(g_all.as_mut_ptr());
            pool_rows(pool, n, &|lo, hi| {
                for p in lo..hi {
                    // SAFETY: disjoint tokens.
                    let g = unsafe { sg.row(p * inter, inter) };
                    for (gv, &uv) in g.iter_mut().zip(&u_all[p * inter..(p + 1) * inter]) {
                        *gv = silu(*gv) * uv;
                    }
                }
            });
        }
        drop(u_all);
        crate::zimage::lin(&b.w2, &g_all, n, &mut proj, pool);
        residual(&proj, &b.ffn_norm2, &g_mlp, x);
    }

    /// Final layer on `n` rows: LayerNorm(1e-6, no affine) · scale → Linear.
    pub fn final_layer(&self, u: &[f32], n: usize, final_scale: &[f32]) -> Vec<f32> {
        let (dim, pd) = (self.cfg.dim, self.cfg.in_channels);
        let mut y = vec![0f32; n * dim];
        {
            let sy = SendRows(y.as_mut_ptr());
            pool_rows(self.pool(), n, &|lo, hi| {
                for p in lo..hi {
                    let x = &u[p * dim..(p + 1) * dim];
                    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / dim as f64;
                    let var = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / dim as f64;
                    let inv = 1.0 / (var + 1e-6).sqrt();
                    // SAFETY: disjoint rows.
                    let d = unsafe { sy.row(p * dim, dim) };
                    for ((o, &v), &s) in d.iter_mut().zip(x).zip(final_scale) {
                        *o = ((v as f64 - mean) * inv) as f32 * s;
                    }
                }
            });
        }
        let mut out = vec![0f32; n * pd];
        host_gemm::gemm_nt(&y, &self.final_w, &mut out, n, dim, pd, self.pool());
        for row in out.chunks_exact_mut(pd) {
            for (v, &b) in row.iter_mut().zip(&self.final_b) {
                *v += b;
            }
        }
        out
    }

    /// One DiT forward: the device program when `p.device`, else the host.
    /// `x_tok` [n_img, 128], `mods` [n_layers · 4 · dim] of this step,
    /// `final_scale` [dim]. Returns v [n_img, 128].
    pub fn step(&self, p: &IdPrepared, step: usize, x_tok: &[f32], mods: &[f32], final_scale: &[f32]) -> Vec<f32> {
        let _ = step;
        if let Some(v) = self.step_device(p, x_tok, mods, final_scale) {
            return v;
        }
        self.step_cpu(p, x_tok, mods, final_scale, &mut |_, _| {})
    }

    /// The codecs of the block projections (one entry per codec, in order of
    /// first use); `None` if a block has no projections.
    fn block_dtypes(&self) -> Option<Vec<TensorDtype>> {
        let mut dts = Vec::new();
        for b in &self.layers {
            for &i in b.idx.as_ref()? {
                let d = self.model.tensors.get(i)?.dtype;
                if !dts.contains(&d) {
                    dts.push(d);
                }
            }
        }
        Some(dts)
    }

    /// The codec every block projection shares, if one does.
    fn block_dtype(&self) -> Option<TensorDtype> {
        match self.block_dtypes()?.as_slice() {
            [d] => Some(*d),
            _ => None,
        }
    }

    /// Can this backend run the blocks? The shared whole-block entry
    /// (`gpu::dit_block`) reads q8/q8_2f/q4tp/f16 planes on CUDA, one codec
    /// per weight, so a mixed stack runs too; wgpu reads one of q4tp/q4t for
    /// the whole stack or any mix of q8_2f/q8_row/f16; Metal reads any mix
    /// of the five.
    pub fn device_backend(&self) -> Option<String> {
        if !gpu_allowed() || self.device_off.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        let be = crate::gpu::backend_name();
        let ok = match be.as_str() {
            "cuda" => self.block_dtypes()?.iter().all(|d| {
                matches!(d, TensorDtype::Q4TiledP | TensorDtype::Q8_2f | TensorDtype::Q8Row | TensorDtype::F16)
            }),
            "metal" => self.block_dtypes()?.iter().all(|d| {
                matches!(
                    d,
                    TensorDtype::Q4TiledP | TensorDtype::Q4Tiled | TensorDtype::Q8_2f | TensorDtype::Q8Row | TensorDtype::F16
                )
            }),
            // wgpu: one q4 tile codec for the stack, or any mix of q8_2f / q8_row / f16 (`gpu_wgpu/dit_w.rs`)
            "wgpu" => {
                let dts = self.block_dtypes()?;
                matches!(dts.as_slice(), [TensorDtype::Q4TiledP] | [TensorDtype::Q4Tiled])
                    || dts.iter().all(|d| matches!(d, TensorDtype::Q8_2f | TensorDtype::Q8Row | TensorDtype::F16))
            }
            _ => false,
        };
        ok.then_some(be)
    }

    /// One step with the blocks on the device (embeddings, final layer on
    /// the host). `None` = the device declined before the first block; a
    /// decline later finishes the step on the host and turns the device
    /// off for the rest of the run.
    fn step_device(&self, p: &IdPrepared, x_tok: &[f32], mods: &[f32], final_scale: &[f32]) -> Option<Vec<f32>> {
        let be = self.device_backend()?;
        // wgpu: the rows stay on the card from the first block to the last (`CMF_IDEOGRAM_CHAIN=0`: in and out of
        // every block)
        let chain = be == "wgpu" && std::env::var("CMF_IDEOGRAM_CHAIN").as_deref() != Ok("0");
        let last = self.layers.len().saturating_sub(1);
        let l = &p.layout;
        let c = &self.cfg;
        let (hs, md) = (c.dim, 4 * c.dim);
        let q4tp = self.block_dtype() == Some(TensorDtype::Q4TiledP);
        let mut x = p.cond.clone();
        x.extend(self.embed_image(x_tok, l.n_img()));
        let n = l.rows();
        let gates: Vec<(Vec<f32>, Vec<f32>)> = (0..self.layers.len())
            .map(|i| {
                let m = &mods[i * md..(i + 1) * md];
                (m[hs..2 * hs].iter().map(|v| v.tanh()).collect(), m[3 * hs..].iter().map(|v| v.tanh()).collect())
            })
            .collect();
        let mut args = Vec::with_capacity(self.layers.len());
        for (i, b) in self.layers.iter().enumerate() {
            let m = &mods[i * md..(i + 1) * md];
            let idx = b.idx?;
            args.push(crate::gpu::DitBlockArgs {
                n,
                hidden: hs,
                inter: c.ffn_dim,
                nh: c.n_heads,
                nkv: c.n_heads,
                hd: c.head_dim,
                eps: c.norm_eps,
                rope_cos: &p.rope.0,
                rope_sin: &p.rope.1,
                norm1: &b.norm1,
                norm2: &b.norm2,
                ffn_norm1: &b.ffn_norm1,
                ffn_norm2: &b.ffn_norm2,
                norm_q: &b.norm_q,
                norm_k: &b.norm_k,
                s_msa: &m[..hs],
                gate_msa: &gates[i].0,
                s_mlp: &m[2 * hs..3 * hs],
                gate_mlp: &gates[i].1,
                wq: idx[0],
                wk: idx[1],
                wv: idx[2],
                wo: idx[3],
                w1: idx[4],
                w3: idx[5],
                w2: idx[6],
                q4tp,
                resident_in: chain && i > 0,
                resident_out: chain && i < last,
            });
        }
        // the whole stack with the rows kept on the card (CUDA), else a block a call
        let stack = std::env::var("CMF_IDEOGRAM_BLOCKWISE").as_deref() != Ok("1");
        if !(stack && crate::gpu::dit_blocks(&self.model, &args, &mut x)) {
            for (i, a) in args.iter().enumerate() {
                if !crate::gpu::dit_block(&self.model, a, &mut x) {
                    self.device_off.store(true, std::sync::atomic::Ordering::Relaxed);
                    if i == 0 {
                        eprintln!("ideogram: the device declined the DiT blocks; the run is on the CPU");
                        return None;
                    }
                    eprintln!("ideogram: the device declined block {i}; the rest of the run is on the CPU");
                    // a chained block leaves the rows on the card
                    if chain {
                        crate::gpu::dit_state_fetch(&mut x[..n * hs]);
                    }
                    for j in i..self.layers.len() {
                        self.block_cpu(j, &mut x, n, (&p.rope.0, &p.rope.1), &mods[j * md..(j + 1) * md]);
                    }
                    break;
                }
            }
        }
        Some(self.final_layer(&x[l.cond_len() * hs..], l.n_img(), final_scale))
    }

    /// The host reference forward with a tap callback (`x_in`, `l{i}_out`,
    /// `final_out`).
    pub fn step_cpu(
        &self,
        p: &IdPrepared,
        x_tok: &[f32],
        mods: &[f32],
        final_scale: &[f32],
        tap: &mut dyn FnMut(&str, &[f32]),
    ) -> Vec<f32> {
        let l = &p.layout;
        let (dim, md) = (self.cfg.dim, 4 * self.cfg.dim);
        let mut x = p.cond.clone();
        x.extend(self.embed_image(x_tok, l.n_img()));
        let n = l.rows();
        tap("x_in", &x);
        for i in 0..self.layers.len() {
            self.block_cpu(i, &mut x, n, (&p.rope.0, &p.rope.1), &mods[i * md..(i + 1) * md]);
            tap(&format!("l{i}_out"), &x);
        }
        let out = self.final_layer(&x[l.cond_len() * dim..], l.n_img(), final_scale);
        tap("final_out", &out);
        out
    }
}

/// Device paths are off under `CMF_GPU=0` or `CMF_IDEOGRAM_GPU=0`.
pub fn gpu_allowed() -> bool {
    !matches!(std::env::var("CMF_IDEOGRAM_GPU").as_deref(), Ok("0"))
        && !matches!(std::env::var("CMF_GPU").as_deref(), Ok("0"))
}

/// Text features from the 13 taps ([L, 4096] each) in the reference's
/// `stack(dim 0) → permute(1, 2, 3, 0) → reshape` order: h·n_taps + tap.
pub fn interleave_taps(taps: &[Vec<f32>], n: usize, hidden: usize) -> Vec<f32> {
    let nt = taps.len();
    let mut out = vec![0f32; n * hidden * nt];
    for (t, tap) in taps.iter().enumerate() {
        for r in 0..n {
            for h in 0..hidden {
                out[(r * hidden + h) * nt + t] = tap[r * hidden + h];
            }
        }
    }
    out
}

/// Latent tokens [n, 128] (patch row, patch col, channel) → the VAE
/// latent [32, 2·gh, 2·gw], after `z·scale + shift`.
pub fn tokens_to_latent(tok: &[f32], gh: usize, gw: usize, shift: &[f32], scale: &[f32]) -> Vec<f32> {
    let pd = shift.len();
    let c = pd / 4;
    let (h, w) = (2 * gh, 2 * gw);
    let mut out = vec![0f32; c * h * w];
    for r in 0..gh {
        for q in 0..gw {
            let t = r * gw + q;
            for dy in 0..2 {
                for dx in 0..2 {
                    for ch in 0..c {
                        let k = (dy * 2 + dx) * c + ch;
                        out[(ch * h + 2 * r + dy) * w + 2 * q + dx] = tok[t * pd + k] * scale[k] + shift[k];
                    }
                }
            }
        }
    }
    out
}

/// The reference's `_encode_reference_image` after the encoder: the mean
/// [32, lh, lw] → normalized with the 2×2-tiled latent statistics →
/// tokens [(lh/4)·(lw/4), 512] in (patch row, patch col, channel) order.
pub fn latent_to_ref_tokens(z: &[f32], c: usize, lh: usize, lw: usize, rp: usize, shift: &[f32], scale: &[f32]) -> Vec<f32> {
    let (gh, gw) = (lh / rp, lw / rp);
    let rd = c * rp * rp;
    let mut out = vec![0f32; gh * gw * rd];
    for r in 0..gh {
        for q in 0..gw {
            let t = r * gw + q;
            for py in 0..rp {
                for px in 0..rp {
                    let (y, x) = (r * rp + py, q * rp + px);
                    for ch in 0..c {
                        let k = ((y % 2) * 2 + x % 2) * c + ch;
                        let v = (z[(ch * lh + y) * lw + x] - shift[k]) / scale[k];
                        out[t * rd + (py * rp + px) * c + ch] = v;
                    }
                }
            }
        }
    }
    out
}

/// Standard normal noise [n] (SplitMix64 + Box-Muller), or the raw f32 file
/// in `CMF_INIT_LATENT` (token layout [n_img, 128], e.g. an oracle dump).
pub fn gauss_noise(n: usize, seed: u64) -> Result<Vec<f32>, String> {
    if let Ok(path) = std::env::var("CMF_INIT_LATENT") {
        let b = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
        if b.len() != n * 4 {
            return Err(format!("{path}: {} floats, the latent needs {n}", b.len() / 4));
        }
        return Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect());
    }
    let mut rng = crate::sampler::SplitMix64::new(seed);
    let mut u = || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let (u1, u2) = (u().max(1e-300), u());
        let r = (-2.0 * u1.ln()).sqrt();
        let a = 2.0 * std::f64::consts::PI * u2;
        out.push((r * a.cos()) as f32);
        if out.len() < n {
            out.push((r * a.sin()) as f32);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ndtri_matches_known_quantiles() {
        let cases = [
            (0.5, 0.0),
            (0.975, 1.959_963_984_540_054),
            (0.9, 1.281_551_565_544_600_4),
            (0.001, -3.090_232_306_167_813_5),
            (1e-10, -6.361_340_902_404_056),
            (0.2, -0.841_621_233_572_914_3),
        ];
        for (p, want) in cases {
            let got = ndtri(p);
            assert!((got - want).abs() < 1e-12 * want.abs().max(1.0), "ndtri({p}) = {got}, want {want}");
        }
        assert_eq!(ndtri(0.0), f64::NEG_INFINITY);
        assert_eq!(ndtri(1.0), f64::INFINITY);
    }

    fn recipe() -> IdRecipe {
        IdRecipe::from_json(&serde_json::json!({
            "latent_shift": vec![0.0; 128], "latent_scale": vec![1.0; 128]
        }))
        .unwrap()
    }

    #[test]
    fn schedule_runs_from_noise_to_clean() {
        let r = recipe();
        let t = r.schedule(1024, 1024, 12);
        assert_eq!(t.len(), 13);
        // u = 0 → t_max = 1/(1+e^-7.5); u = 1 → t_min = 1/(1+e^9).
        assert!((t[0] as f64 - 1.0 / (1.0 + (-7.5f64).exp())).abs() < 1e-7);
        assert!((t[12] as f64 - 1.0 / (1.0 + 9f64.exp())).abs() < 1e-9);
        assert!(t.windows(2).all(|w| w[0] > w[1]));
    }

    #[test]
    fn rope_pairs_equal_rotate_half_on_permuted_dims() {
        // rotate_half on the source layout == the pair form after moving
        // dims (j, j+half) to (2j, 2j+1).
        let hd = 16;
        let half = hd / 2;
        let pos = [[3i64, 70000, 65540]];
        let inv: Vec<f32> = (0..half).map(|j| (1.0 / 5e6f64.powf((2 * j) as f64 / hd as f64)) as f32).collect();
        let (cos, sin) = rope_tables(&pos, &inv, [3, 2, 2]);
        let src: Vec<f32> = (0..hd).map(|i| (i as f32 * 0.37).sin()).collect();
        // reference rotate_half with emb = cat(freqs, freqs)
        let mut want = vec![0f32; hd];
        for i in 0..hd {
            let j = i % half;
            let rot = if i < half { -src[i + half] } else { src[i - half] };
            want[i] = src[i] * cos[j] + rot * sin[j];
        }
        let mut v: Vec<f32> = (0..half).flat_map(|j| [src[j], src[j + half]]).collect();
        for j in 0..half {
            let (a, b) = (v[2 * j], v[2 * j + 1]);
            v[2 * j] = a * cos[j] - b * sin[j];
            v[2 * j + 1] = b * cos[j] + a * sin[j];
        }
        for j in 0..half {
            assert!((v[2 * j] - want[j]).abs() < 1e-6);
            assert!((v[2 * j + 1] - want[j + half]).abs() < 1e-6);
        }
    }

    #[test]
    fn mrope_axis_assignment() {
        // H on j ≡ 1, W on j ≡ 2 (mod 3) below 60; T elsewhere.
        let pos = [[1i64, 2, 3]];
        let table: Vec<f32> = TORCH_INV_FREQ_5E6_256.iter().map(|&b| f32::from_bits(b)).collect();
        let (cos, _) = rope_tables(&pos, &table, [24, 20, 20]);
        let inv = |j: usize| table[j];
        for (j, want_axis) in [(0usize, 0usize), (1, 1), (2, 2), (3, 0), (58, 1), (59, 2), (60, 0), (61, 0), (62, 0), (127, 0)] {
            let p = [1.0f32, 2.0, 3.0][want_axis];
            // the table stays within 2 ulp of the f64 value
            let exact = (1.0 / 5e6f64.powf((2 * j) as f64 / 256.0)) as f32;
            assert!((inv(j) - exact).abs() <= 2.0 * f32::EPSILON * exact, "inv_freq {j}");
            assert_eq!(cos[j], (inv(j) * p).cos(), "frequency {j}");
        }
    }

    #[test]
    fn reference_positions_follow_qwen_vl_blocks() {
        let l = IdLayout::new(5, &[(2, 3), (4, 1)], (2, 2));
        assert_eq!(l.n_ref, 10);
        // first reference: (5 + 0, 5 + r, 5 + c)
        assert_eq!(l.pos[5], [5, 5, 5]);
        assert_eq!(l.pos[5 + 5], [5, 6, 7]);
        // second: offset 1 + max(2, 3) + 1 → minus the first offset 1 → +4
        assert_eq!(l.pos[11], [9, 9, 9]);
        assert_eq!(l.pos[14], [9, 12, 9]);
        assert_eq!(l.pos[15], [65536, 65536, 65536]);
        assert_eq!(l.pos[18], [65536, 65537, 65537]);
    }

    #[test]
    fn token_layouts_round_trip() {
        let (gh, gw) = (2, 3);
        let tok: Vec<f32> = (0..gh * gw * 128).map(|i| i as f32).collect();
        let lat = tokens_to_latent(&tok, gh, gw, &[0.0; 128], &[1.0; 128]);
        // reference: view(gh, gw, 2, 2, 32).permute(c, gh, dy, gw, dx)
        let (h, w) = (4, 6);
        for r in 0..gh {
            for q in 0..gw {
                for dy in 0..2 {
                    for dx in 0..2 {
                        for c in 0..32 {
                            assert_eq!(lat[(c * h + 2 * r + dy) * w + 2 * q + dx], tok[(r * gw + q) * 128 + (dy * 2 + dx) * 32 + c]);
                        }
                    }
                }
            }
        }
        let interleaved = interleave_taps(&[vec![1.0, 2.0], vec![10.0, 20.0]], 1, 2);
        assert_eq!(interleaved, vec![1.0, 10.0, 2.0, 20.0]);
    }
}
