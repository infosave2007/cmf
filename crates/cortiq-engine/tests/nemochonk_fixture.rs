//! Synthetic Mistral 5 / NemoChonk parity suite:
//! * Independent f64 reference forward pass (Wide Residual, GDP `num_householder=3`,
//!   DSA Sparse MQA + LayerNorm indexer, Shortcut Latent MoE + clamped squared-ReLU).
//! * Verifies `F32` / `Q8_2f` / `Mxfp4` CPU logits against f64 reference across both
//!   `router_bias_space = "logit"` (Flash, `lower_bound = -20.0`) and `"score"` (Nano, `None`).
//! * Verifies exact `forward_prompt` == token-by-token `forward_token` parity (including
//!   DSA sparse `pos + 1 > topk` triggering!).

use base64::Engine;
use cortiq_core::format::{CmfHeader, CmfStreamWriter, TokenizerBundle};
use cortiq_core::mxfp4;
use cortiq_core::quant::encode_q8_2f;
use cortiq_core::types::{ModelArch, QuantType, TensorDtype};
use cortiq_core::CmfModel;
use cortiq_engine::nemochonk::{forward_prompt, forward_token, load, ARCH_NAME};
use cortiq_engine::Pipeline;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

/// The card holds one model's conversation at a time: the tests take turns.
static CARD: Mutex<()> = Mutex::new(());

fn card_turn() -> MutexGuard<'static, ()> {
    CARD.lock().unwrap_or_else(|e| e.into_inner())
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next_f32(scale)).collect()
    }
    fn ones_noisy(&mut self, n: usize, noise: f32) -> Vec<f32> {
        (0..n).map(|_| 1.0 + self.next_f32(noise)).collect()
    }
}

fn synthetic_tekken_bytes(vocab_size: usize) -> Vec<u8> {
    let b64 = |b: &[u8]| base64::engine::general_purpose::STANDARD.encode(b);
    let mut vocab = Vec::new();
    let num_special = 16usize;
    let bpe_n = vocab_size - num_special;
    for r in 0..bpe_n {
        let byte = (r & 0xFF) as u8;
        let bytes = if r < 256 { vec![byte] } else { vec![b'a', byte] };
        vocab.push(serde_json::json!({"rank": r, "token_bytes": b64(&bytes)}));
    }
    serde_json::to_vec(&serde_json::json!({
        "config": {
            "pattern": "\\S+|\\s+",
            "num_vocab_tokens": vocab_size,
            "default_num_special_tokens": num_special,
            "version": "v15"
        },
        "vocab": vocab,
        "special_tokens": [
            {"rank": 0, "token_str": "<unk>", "is_control": true},
            {"rank": 1, "token_str": "<s>", "is_control": true},
            {"rank": 2, "token_str": "</s>", "is_control": true},
            {"rank": 3, "token_str": "[INST]", "is_control": true},
            {"rank": 4, "token_str": "[/INST]", "is_control": true}
        ]
    }))
    .unwrap()
}

struct SynthGeom {
    dim: usize,
    hidden_dim: usize,
    vocab: usize,
    num_residuals: usize,
    max_forget: f32,
    clamp_scale: f32,
    gdp_qk_heads: usize,
    gdp_v_heads: usize,
    gdp_qk_hd: usize,
    gdp_v_hd: usize,
    gdp_conv_k: usize,
    gdp_nh: usize,
    decay_lb: Option<f32>,
    mqa_heads: usize,
    mqa_kv_heads: usize,
    mqa_hd: usize,
    ix_nh: usize,
    ix_hd: usize,
    ix_topk: usize,
    num_experts: usize,
    top_k: usize,
    routed_scale: f32,
    latent_dim: usize,
    exp_hidden_dim: usize,
    router_bias_space: &'static str,
    use_mxfp4_experts: bool,
    use_q4tp_experts: bool,
    use_q2tp_experts: bool,
    quantize_q8: bool,
    /// Experts of four widths, as a file without the dead neurons has them (`NARROW_EXPERTS`).
    narrow: bool,
}

impl SynthGeom {
    fn expert_width(&self, e: usize) -> usize {
        let part = if self.narrow { [16, 13, 7, 3][e % 4] } else { 16 };
        (self.exp_hidden_dim * part / 16).next_multiple_of(32)
    }
}

fn encode_q4tp_synth(vals: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    use cortiq_core::quant::{f32_to_f16, q4tp_ladder, q4tp_put_code, q4tp_sections, GROUP_SIZE, Q4TP_NIB};
    assert_eq!(cols % GROUP_SIZE, 0);
    let gpr = cols / GROUP_SIZE;
    let (params_off, codes_off, stride) = q4tp_sections(rows, cols);
    let mut out = vec![0u8; codes_off + rows * stride];
    for r in 0..rows {
        let mut g_scales = vec![0.0f32; gpr];
        let (mut lo_l, mut hi_l) = (f32::INFINITY, f32::NEG_INFINITY);
        for (g, gs) in g_scales.iter_mut().enumerate() {
            let base = r * cols + g * GROUP_SIZE;
            let amax = vals[base..base + GROUP_SIZE].iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let s = (amax / 7.0).max(1e-6);
            *gs = s;
            let lv = s.log2();
            lo_l = lo_l.min(lv);
            hi_l = hi_l.max(lv);
        }
        let step = ((hi_l - lo_l) / 31.0).max(1e-4);
        let lo_h = f32_to_f16(lo_l);
        let st_h = f32_to_f16(step);
        out[params_off + r * 4..params_off + r * 4 + 2].copy_from_slice(&lo_h.to_le_bytes());
        out[params_off + r * 4 + 2..params_off + r * 4 + 4].copy_from_slice(&st_h.to_le_bytes());
        let tab = q4tp_ladder(&out[params_off..params_off + rows * 4], r);
        for (g, &gs) in g_scales.iter().enumerate() {
            let mut best_c = 0usize;
            let mut best_d = f32::INFINITY;
            for (c, &ts) in tab.iter().enumerate() {
                let d = (ts - gs).abs();
                if d < best_d {
                    best_d = d;
                    best_c = c;
                }
            }
            let s = tab[best_c].max(1e-12);
            q4tp_put_code(&mut out[codes_off + r * stride..codes_off + (r + 1) * stride], g, best_c);
            let base = r * cols + g * GROUP_SIZE;
            let tile = &mut out[(r * gpr + g) * Q4TP_NIB..(r * gpr + g + 1) * Q4TP_NIB];
            for k in 0..16 {
                let q0 = ((vals[base + k * 2] / s).round() + 8.0).clamp(0.0, 15.0) as u8;
                let q1 = ((vals[base + k * 2 + 1] / s).round() + 8.0).clamp(0.0, 15.0) as u8;
                tile[k] = q0 | (q1 << 4);
            }
        }
    }
    out
}

/// q2tp: the row's ladder as for q4tp, rung 0 an exact zero, weights `(code - 1.5) * scale`.
fn encode_q2tp_synth(vals: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    use cortiq_core::quant::{f32_to_f16, q2tp_ladder, q2tp_sections, q4tp_put_code, GROUP_SIZE, Q2TP_CHUNK};
    assert_eq!(cols % GROUP_SIZE, 0);
    let gpr = cols / GROUP_SIZE;
    let (params_off, codes_off, stride) = q2tp_sections(rows, cols);
    let mut out = vec![0u8; codes_off + rows * stride];
    for (r, row) in vals.chunks_exact(cols).enumerate() {
        // the grid's outer level is 1.5 scales, the RMS of a group about one
        let scales: Vec<f32> =
            row.chunks_exact(GROUP_SIZE).map(|g| (g.iter().map(|v| v * v).sum::<f32>() / GROUP_SIZE as f32).sqrt().max(1e-6)).collect();
        let (lo, hi) = scales.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), s| (l.min(s.log2()), h.max(s.log2())));
        let at = params_off + r * 4;
        out[at..at + 2].copy_from_slice(&f32_to_f16(lo).to_le_bytes());
        out[at + 2..at + 4].copy_from_slice(&f32_to_f16(((hi - lo) / 30.0).max(1e-4)).to_le_bytes());
        let tab = q2tp_ladder(&out[params_off..params_off + rows * 4], r);
        for (g, (group, &want)) in row.chunks_exact(GROUP_SIZE).zip(&scales).enumerate() {
            let c = (1..32).min_by(|&a, &b| (tab[a] - want).abs().total_cmp(&(tab[b] - want).abs())).unwrap();
            q4tp_put_code(&mut out[codes_off + r * stride..codes_off + (r + 1) * stride], g, c);
            let chunk = &mut out[(r * gpr + g) * Q2TP_CHUNK..(r * gpr + g + 1) * Q2TP_CHUNK];
            for (byte, four) in chunk.iter_mut().zip(group.chunks_exact(4)) {
                *byte = four.iter().enumerate().fold(0, |b, (j, v)| b | ((v / tab[c] + 1.5).round().clamp(0.0, 3.0) as u8) << (2 * j));
            }
        }
    }
    out
}

fn build_synthetic_cmf(
    path: &std::path::Path,
    g: &SynthGeom,
) -> (Arc<CmfModel>, HashMap<String, (Vec<f32>, Vec<usize>)>) {
    let mut rng = Rng(0x5EED_CAFE_BEEF_1234);
    let mut raw: HashMap<String, (Vec<f32>, Vec<usize>)> = HashMap::new();
    let mut w = CmfStreamWriter::new(path, 65536).unwrap();

    let push_f32 = |w: &mut CmfStreamWriter,
                    raw: &mut HashMap<String, (Vec<f32>, Vec<usize>)>,
                    name: &str,
                    shape: &[usize],
                    vals: Vec<f32>| {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        w.push(name, TensorDtype::F32, shape, &bytes).unwrap();
        raw.insert(name.to_string(), (vals, shape.to_vec()));
    };
    let push_mat = |w: &mut CmfStreamWriter,
                    raw: &mut HashMap<String, (Vec<f32>, Vec<usize>)>,
                    name: &str,
                    rows: usize,
                    cols: usize,
                    vals: Vec<f32>,
                    is_expert: bool| {
        // both: q2tp first matrices, q4tp second ones, as a `q2tp-v2` file has them
        let q2 = g.use_q2tp_experts && (!g.use_q4tp_experts || name.ends_with(".w1.weight"));
        if is_expert && q2 && cols % 32 == 0 {
            let packed = encode_q2tp_synth(&vals, rows, cols);
            let mut deq = vec![0.0f32; rows * cols];
            cortiq_core::quant::dequant_q2tp(&packed, rows, cols, &mut deq);
            w.push(name, TensorDtype::Q2TiledP, &[rows, cols], &packed).unwrap();
            raw.insert(name.to_string(), (deq, vec![rows, cols]));
        } else if is_expert && g.use_q4tp_experts && cols % 32 == 0 {
            let packed = encode_q4tp_synth(&vals, rows, cols);
            let mut deq = vec![0.0f32; rows * cols];
            cortiq_core::quant::dequant_q4tp(&packed, rows, cols, &mut deq);
            w.push(name, TensorDtype::Q4TiledP, &[rows, cols], &packed).unwrap();
            raw.insert(name.to_string(), (deq, vec![rows, cols]));
        } else if is_expert && g.use_mxfp4_experts {
            let packed = mxfp4::quantize(&vals, rows, cols);
            let mut deq = vec![0.0f32; rows * cols];
            mxfp4::dequant(&packed, rows, cols, &mut deq);
            w.push(name, TensorDtype::Mxfp4, &[rows, cols], &packed).unwrap();
            raw.insert(name.to_string(), (deq, vec![rows, cols]));
        } else if g.quantize_q8 && cols % 32 == 0 {
            let q8 = encode_q8_2f(&vals, rows, cols);
            w.push(name, TensorDtype::Q8_2f, &[rows, cols], &q8).unwrap();
            let mut deq = vec![0.0f32; rows * cols];
            let entry = cortiq_core::TensorEntry {
                name: name.to_string(),
                dtype: TensorDtype::Q8_2f,
                shape: vec![rows, cols],
                off: 0,
                nbytes: q8.len() as u64,
                shard: 0,
                hash: 0,
            };
            cortiq_core::quant::dequant_tensor(&entry, &q8, &mut deq).unwrap();
            raw.insert(name.to_string(), (deq, vec![rows, cols]));
        } else {
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            w.push(name, TensorDtype::F32, &[rows, cols], &bytes).unwrap();
            raw.insert(name.to_string(), (vals, vec![rows, cols]));
        }
    };

    let s = 0.08f32;
    push_mat(&mut w, &mut raw, "model.embed_tokens.weight", g.vocab, g.dim, rng.vec(g.vocab * g.dim, 0.25), false);
    push_mat(&mut w, &mut raw, "lm_head.weight", g.vocab, g.dim, rng.vec(g.vocab * g.dim, s), false);
    push_f32(&mut w, &mut raw, "model.norm.weight", &[g.dim], rng.ones_noisy(g.dim, 0.1));
    push_f32(
        &mut w,
        &mut raw,
        "model.wide_residual_readout.read_logit",
        &[g.num_residuals],
        rng.vec(g.num_residuals, 0.5),
    );

    // Pattern: "M-*EMEM" -> 4 blocks:
    //  0: gdp + dense
    //  1: dsa + moe
    //  2: gdp + moe
    //  3: gdp + none
    let blocks_json = serde_json::json!([
        {"block_idx": 0, "raw_mixer_idx": 0, "raw_ffn_idx": 1, "mixer_type": "gdp", "ffn_type": "dense", "use_sparse": false, "has_indexer": false},
        {"block_idx": 1, "raw_mixer_idx": 2, "raw_ffn_idx": 2, "mixer_type": "dsa", "ffn_type": "moe", "use_sparse": true, "has_indexer": true},
        {"block_idx": 2, "raw_mixer_idx": 4, "raw_ffn_idx": 4, "mixer_type": "gdp", "ffn_type": "moe", "use_sparse": false, "has_indexer": false},
        {"block_idx": 3, "raw_mixer_idx": 6, "raw_ffn_idx": null, "mixer_type": "gdp", "ffn_type": "none", "use_sparse": false, "has_indexer": false},
    ]);

    for (b, blk) in blocks_json.as_array().unwrap().iter().enumerate() {
        let p = format!("model.layers.{b}.");
        let nr = g.num_residuals;
        push_f32(&mut w, &mut raw, &format!("{p}attn_wr.read_logit"), &[nr], rng.vec(nr, 0.5));
        push_f32(&mut w, &mut raw, &format!("{p}attn_wr.write_logit"), &[nr], rng.vec(nr, 0.5));
        push_f32(&mut w, &mut raw, &format!("{p}attn_wr.retention_logit"), &[nr], rng.vec(nr, 1.0));
        push_f32(&mut w, &mut raw, &format!("{p}input_layernorm.weight"), &[g.dim], rng.ones_noisy(g.dim, 0.1));

        let mt = blk["mixer_type"].as_str().unwrap();
        if mt == "gdp" {
            let gp = format!("{p}gdp.");
            let qd = g.gdp_qk_heads * g.gdp_qk_hd;
            let kd = g.gdp_qk_heads * g.gdp_nh * g.gdp_qk_hd;
            let vd = g.gdp_v_heads * g.gdp_nh * g.gdp_v_hd;
            let od = g.gdp_v_heads * g.gdp_v_hd;
            push_mat(&mut w, &mut raw, &format!("{gp}wq.weight"), qd, g.dim, rng.vec(qd * g.dim, s), false);
            push_mat(&mut w, &mut raw, &format!("{gp}wk.weight"), kd, g.dim, rng.vec(kd * g.dim, s), false);
            push_mat(&mut w, &mut raw, &format!("{gp}wv.weight"), vd, g.dim, rng.vec(vd * g.dim, s), false);
            push_mat(&mut w, &mut raw, &format!("{gp}wo.weight"), g.dim, od, rng.vec(g.dim * od, s), false);
            push_mat(&mut w, &mut raw, &format!("{gp}wo_gate.weight"), od, g.dim, rng.vec(od * g.dim, s), false);
            push_f32(&mut w, &mut raw, &format!("{gp}w_decay.weight"), &[g.gdp_v_heads, g.dim], rng.vec(g.gdp_v_heads * g.dim, s));
            push_f32(&mut w, &mut raw, &format!("{gp}w_beta.weight"), &[g.gdp_v_heads * g.gdp_nh, g.dim], rng.vec(g.gdp_v_heads * g.gdp_nh * g.dim, s));
            push_f32(&mut w, &mut raw, &format!("{gp}q_conv1d.weight"), &[qd, g.gdp_conv_k], rng.vec(qd * g.gdp_conv_k, 0.2));
            push_f32(&mut w, &mut raw, &format!("{gp}k_conv1d.weight"), &[kd, g.gdp_conv_k], rng.vec(kd * g.gdp_conv_k, 0.2));
            push_f32(&mut w, &mut raw, &format!("{gp}v_conv1d.weight"), &[vd, g.gdp_conv_k], rng.vec(vd * g.gdp_conv_k, 0.2));
            push_f32(&mut w, &mut raw, &format!("{gp}o_norm.weight"), &[od], rng.ones_noisy(od, 0.1));
            push_f32(&mut w, &mut raw, &format!("{gp}A_log"), &[g.gdp_v_heads], rng.vec(g.gdp_v_heads, 0.5));
            push_f32(&mut w, &mut raw, &format!("{gp}dt_bias"), &[g.gdp_v_heads], rng.vec(g.gdp_v_heads, 0.3));
        } else {
            let sp = format!("{p}self_attn.");
            let qd = g.mqa_heads * g.mqa_hd;
            let kvd = g.mqa_kv_heads * g.mqa_hd;
            push_mat(&mut w, &mut raw, &format!("{sp}wq.weight"), qd, g.dim, rng.vec(qd * g.dim, s), false);
            push_mat(&mut w, &mut raw, &format!("{sp}wk.weight"), kvd, g.dim, rng.vec(kvd * g.dim, s), false);
            push_mat(&mut w, &mut raw, &format!("{sp}wv.weight"), kvd, g.dim, rng.vec(kvd * g.dim, s), false);
            push_mat(&mut w, &mut raw, &format!("{sp}wo.weight"), g.dim, qd, rng.vec(g.dim * qd, s), false);
            let ip = format!("{sp}indexer.");
            let iqd = g.ix_nh * g.ix_hd;
            push_mat(&mut w, &mut raw, &format!("{ip}wq_b.weight"), iqd, g.dim, rng.vec(iqd * g.dim, s), false);
            push_f32(&mut w, &mut raw, &format!("{ip}wk.weight"), &[g.ix_hd, g.dim], rng.vec(g.ix_hd * g.dim, s));
            push_f32(&mut w, &mut raw, &format!("{ip}weights_proj.weight"), &[g.ix_nh, g.dim], rng.vec(g.ix_nh * g.dim, s));
            push_f32(&mut w, &mut raw, &format!("{ip}q_input_norm.weight"), &[g.dim], rng.ones_noisy(g.dim, 0.1));
            push_f32(&mut w, &mut raw, &format!("{ip}q_input_norm.bias"), &[g.dim], rng.vec(g.dim, 0.05));
            push_f32(&mut w, &mut raw, &format!("{ip}k_norm.weight"), &[g.ix_hd], rng.ones_noisy(g.ix_hd, 0.1));
            push_f32(&mut w, &mut raw, &format!("{ip}k_norm.bias"), &[g.ix_hd], rng.vec(g.ix_hd, 0.05));
        }

        let ft = blk["ffn_type"].as_str().unwrap();
        if ft == "none" {
            continue;
        }
        push_f32(&mut w, &mut raw, &format!("{p}ffn_wr.read_logit"), &[nr], rng.vec(nr, 0.5));
        push_f32(&mut w, &mut raw, &format!("{p}ffn_wr.write_logit"), &[nr], rng.vec(nr, 0.5));
        push_f32(&mut w, &mut raw, &format!("{p}ffn_wr.retention_logit"), &[nr], rng.vec(nr, 1.0));
        push_f32(&mut w, &mut raw, &format!("{p}post_attention_layernorm.weight"), &[g.dim], rng.ones_noisy(g.dim, 0.1));

        if ft == "dense" {
            push_mat(&mut w, &mut raw, &format!("{p}mlp.w1.weight"), g.hidden_dim, g.dim, rng.vec(g.hidden_dim * g.dim, s), false);
            push_mat(&mut w, &mut raw, &format!("{p}mlp.w2.weight"), g.dim, g.hidden_dim, rng.vec(g.dim * g.hidden_dim, s), false);
        } else {
            let mp = format!("{p}mlp.");
            push_f32(&mut w, &mut raw, &format!("{mp}shortcut_read_logit"), &[nr], rng.vec(nr, 0.5));
            push_f32(&mut w, &mut raw, &format!("{mp}shortcut_norm.weight"), &[g.dim], rng.ones_noisy(g.dim, 0.1));
            push_f32(&mut w, &mut raw, &format!("{mp}gate.weight"), &[g.num_experts, g.dim], rng.vec(g.num_experts * g.dim, 0.2));
            push_f32(&mut w, &mut raw, &format!("{mp}router_biases"), &[g.num_experts], rng.vec(g.num_experts, 0.1));
            push_f32(&mut w, &mut raw, &format!("{mp}routed_expert_norm.weight"), &[g.latent_dim], rng.ones_noisy(g.latent_dim, 0.1));
            push_mat(&mut w, &mut raw, &format!("{mp}routed_expert_down_proj.weight"), g.latent_dim, g.dim, rng.vec(g.latent_dim * g.dim, s), false);
            push_mat(&mut w, &mut raw, &format!("{mp}routed_expert_up_proj.weight"), g.dim, g.latent_dim, rng.vec(g.dim * g.latent_dim, s), false);
            push_mat(&mut w, &mut raw, &format!("{mp}shared_experts.w1.weight"), g.exp_hidden_dim, g.dim, rng.vec(g.exp_hidden_dim * g.dim, s), false);
            push_mat(&mut w, &mut raw, &format!("{mp}shared_experts.w2.weight"), g.dim, g.exp_hidden_dim, rng.vec(g.dim * g.exp_hidden_dim, s), false);
            for e in 0..g.num_experts {
                let width = g.expert_width(e);
                push_mat(&mut w, &mut raw, &format!("{mp}experts.{e}.w1.weight"), width, g.latent_dim, rng.vec(width * g.latent_dim, s), true);
                push_mat(&mut w, &mut raw, &format!("{mp}experts.{e}.w2.weight"), g.latent_dim, width, rng.vec(g.latent_dim * width, s), true);
            }
        }
    }

    let params_json = serde_json::json!({
        "dim": g.dim,
        "hidden_dim": g.hidden_dim,
        "n_heads": g.mqa_heads,
        "n_kv_heads": g.mqa_kv_heads,
        "head_dim": g.mqa_hd,
        "vocab_size": g.vocab,
        "norm_eps": 1e-5,
        "max_position_embeddings": 1024,
        "squared_relu_tanh_clamp_scale": g.clamp_scale,
        "gdp": {
            "n_qk_heads": g.gdp_qk_heads,
            "n_v_heads": g.gdp_v_heads,
            "qk_head_dim": g.gdp_qk_hd,
            "v_head_dim": g.gdp_v_hd,
            "conv_kernel_size": g.gdp_conv_k,
            "num_householder": g.gdp_nh,
            "decay": {"activation": "softplus", "lower_bound": g.decay_lb}
        },
        "dsa": {
            "topk": g.ix_topk,
            "n_heads": g.ix_nh,
            "head_dim": g.ix_hd,
            "norm_eps": 1e-6,
            "fp8_indexer": false,
            "fp8_kv_cache": false
        },
        "moe": {
            "num_experts": g.num_experts,
            "num_experts_per_tok": g.top_k,
            "routed_scale": g.routed_scale,
            "expert_hidden_dim": g.exp_hidden_dim,
            "num_shared_experts": 1,
            "expert_latent_dim": g.latent_dim,
            "router_bias_space": g.router_bias_space
        },
        "residual": {
            "wide_residual": {
                "num_residuals": g.num_residuals,
                "retention": {"max_forget": g.max_forget}
            }
        }
    });

    let arch: ModelArch = serde_json::from_value(serde_json::json!({
        "arch_name": ARCH_NAME,
        "hidden_size": g.dim,
        "intermediate_size": g.hidden_dim,
        "num_layers": 4,
        "num_attention_heads": g.mqa_heads,
        "num_kv_heads": g.mqa_kv_heads,
        "head_dim": g.mqa_hd,
        "vocab_size": g.vocab,
        "layer_types": ["FullAttention", "FullAttention", "FullAttention", "FullAttention"],
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": 1024,
        "moe": {
            "num_experts": g.num_experts,
            "top_k": g.top_k,
            "moe_intermediate_size": g.exp_hidden_dim,
            "shared_expert_intermediate_size": g.exp_hidden_dim,
            "router_sigmoid": true,
            "routed_scaling_factor": g.routed_scale,
            "latent_dim": g.latent_dim
        }
    }))
    .unwrap();

    let header = CmfHeader {
        format: "cmf".into(),
        version: cortiq_core::CMF_VERSION,
        arch,
        quant_type: if g.quantize_q8 { QuantType::Q8_2f } else { QuantType::F32 },
        provenance: Some(serde_json::json!({
            "mistral_large5": {
                "params": params_json,
                "blocks": blocks_json
            }
        })),
        tokenizer_config: Some(TokenizerBundle {
            chat_template: None,
            eos_token_ids: vec![2],
            bos_token_id: Some(1),
            pad_token_id: Some(11),
        }),
        section_hashes: None,
        skills: Vec::new(),
        shard: None,
        calibration: None,
        routing: None,
        genome: None,
        lineage: Vec::new(),
        router: None,
        segments: Vec::new(),
    };
    let tekken = synthetic_tekken_bytes(g.vocab);
    w.finish(&header, None, Some(&tekken)).unwrap();
    let model = Arc::new(CmfModel::open(path).unwrap());
    (model, raw)
}

/// Independent f64 naive reference forward over `tokens`: the final position's logits and its hidden row they come from.
fn reference_f64(g: &SynthGeom, raw: &HashMap<String, (Vec<f32>, Vec<usize>)>, tokens: &[u32]) -> (Vec<f32>, Vec<f32>) {
    let get = |name: &str| -> &[f32] { &raw[name].0 };
    let matvec = |name: &str, x: &[f64]| -> Vec<f64> {
        let (w, sh) = &raw[name];
        let (rows, cols) = (sh[0], sh[1]);
        (0..rows)
            .map(|r| (0..cols).map(|c| w[r * cols + c] as f64 * x[c]).sum())
            .collect()
    };
    let rms = |x: &[f64], w: &[f32], eps: f64| -> Vec<f64> {
        let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
        let inv = (ms + eps).sqrt().recip();
        x.iter().enumerate().map(|(i, &v)| v * inv * w[i] as f64).collect()
    };
    let ln = |x: &[f64], w: &[f32], b: &[f32], eps: f64| -> Vec<f64> {
        let m = x.iter().sum::<f64>() / x.len() as f64;
        let v = x.iter().map(|&z| (z - m) * (z - m)).sum::<f64>() / x.len() as f64;
        let inv = (v + eps).sqrt().recip();
        x.iter().enumerate().map(|(i, &z)| ((z - m) * inv) * w[i] as f64 + b[i] as f64).collect()
    };
    let sig = |x: f64| -> f64 { 1.0 / (1.0 + (-x).exp()) };
    let silu64 = |x: f64| -> f64 { x * sig(x) };
    let sp64 = |x: f64| -> f64 { if x <= 20.0 { (1.0 + x.exp()).ln() } else { x } };
    let cr2 = |x: f64, cs: f64| -> f64 {
        let c = cs * (x / cs).tanh();
        if c > 0.0 { c * c } else { 0.0 }
    };
    let w_read = |st: &[f64], logit: &[f32]| -> Vec<f64> {
        let mut o = vec![0.0f64; g.dim];
        for (s, &lg) in logit.iter().enumerate() {
            let w = sig(lg as f64);
            for d in 0..g.dim {
                o[d] += w * st[s * g.dim + d];
            }
        }
        o
    };
    let w_write = |st: &mut [f64], wr: &[f32], ret_l: &[f32], upd: &[f64]| {
        for s in 0..g.num_residuals {
            let ww = 2.0 * sig(wr[s] as f64);
            let ret = 1.0 - g.max_forget as f64 * sig(-(ret_l[s] as f64));
            for d in 0..g.dim {
                st[s * g.dim + d] = st[s * g.dim + d] * ret + upd[d] * ww;
            }
        }
    };

    let qd = g.gdp_qk_heads * g.gdp_qk_hd;
    let kd = g.gdp_qk_heads * g.gdp_nh * g.gdp_qk_hd;
    let vd = g.gdp_v_heads * g.gdp_nh * g.gdp_v_hd;
    let mut conv_q = vec![vec![0.0f64; qd * (g.gdp_conv_k - 1)]; 4];
    let mut conv_k = vec![vec![0.0f64; kd * (g.gdp_conv_k - 1)]; 4];
    let mut conv_v = vec![vec![0.0f64; vd * (g.gdp_conv_k - 1)]; 4];
    let mut gdp_s = vec![vec![0.0f64; g.gdp_v_heads * g.gdp_v_hd * g.gdp_qk_hd]; 4];
    let mut mqa_k: Vec<Vec<f64>> = Vec::new();
    let mut mqa_v: Vec<Vec<f64>> = Vec::new();
    let mut ix_k: Vec<Vec<f64>> = Vec::new();

    let conv_step = |x: &mut [f64], w: &[f32], ring: &mut [f64]| {
        let ks = g.gdp_conv_k;
        let hist = ks - 1;
        for c in 0..x.len() {
            let mut acc = x[c] * w[c * ks + hist] as f64;
            for j in 0..hist {
                acc += ring[c * hist + j] * w[c * ks + j] as f64;
            }
            for j in 0..hist - 1 {
                ring[c * hist + j] = ring[c * hist + j + 1];
            }
            ring[c * hist + hist - 1] = x[c];
            x[c] = silu64(acc);
        }
    };

    let emb_w = get("model.embed_tokens.weight");
    let block_types = [("gdp", "dense"), ("dsa", "moe"), ("gdp", "moe"), ("gdp", "none")];
    let mut final_logits = Vec::new();
    let mut hidden = Vec::new();

    for (pos, &tok) in tokens.iter().enumerate() {
        let mut streams = vec![0.0f64; g.num_residuals * g.dim];
        for s in 0..g.num_residuals {
            for d in 0..g.dim {
                streams[s * g.dim + d] = emb_w[tok as usize * g.dim + d] as f64;
            }
        }
        for (b, &(mt, ft)) in block_types.iter().enumerate() {
            let p = format!("model.layers.{b}.");
            let sc_in = if ft == "moe" {
                let sc_r = w_read(&streams, get(&format!("{p}mlp.shortcut_read_logit")));
                Some(rms(&sc_r, get(&format!("{p}mlp.shortcut_norm.weight")), 1e-5))
            } else {
                None
            };
            let x_in = rms(&w_read(&streams, get(&format!("{p}attn_wr.read_logit"))), get(&format!("{p}input_layernorm.weight")), 1e-5);
            let mixer_out = if mt == "gdp" {
                let gp = format!("{p}gdp.");
                let mut q = matvec(&format!("{gp}wq.weight"), &x_in);
                let mut k = matvec(&format!("{gp}wk.weight"), &x_in);
                let mut v = matvec(&format!("{gp}wv.weight"), &x_in);
                let gate = matvec(&format!("{gp}wo_gate.weight"), &x_in);
                let decay_r = matvec(&format!("{gp}w_decay.weight"), &x_in);
                let beta_r = matvec(&format!("{gp}w_beta.weight"), &x_in);
                conv_step(&mut q, get(&format!("{gp}q_conv1d.weight")), &mut conv_q[b]);
                conv_step(&mut k, get(&format!("{gp}k_conv1d.weight")), &mut conv_k[b]);
                conv_step(&mut v, get(&format!("{gp}v_conv1d.weight")), &mut conv_v[b]);
                let a_log = get(&format!("{gp}A_log"));
                let dt_b = get(&format!("{gp}dt_bias"));
                let onw = get(&format!("{gp}o_norm.weight"));
                let mut o_all = vec![0.0f64; g.gdp_v_heads * g.gdp_v_hd];
                let q_sc = (g.gdp_qk_hd as f64).sqrt().recip();
                for h in 0..g.gdp_v_heads {
                    let s_head = &mut gdp_s[b][h * g.gdp_v_hd * g.gdp_qk_hd..(h + 1) * g.gdp_v_hd * g.gdp_qk_hd];
                    let mut ld = -(a_log[h] as f64).exp() * sp64(decay_r[h] + dt_b[h] as f64);
                    if let Some(lb) = g.decay_lb {
                        ld = ld.max(lb as f64);
                    }
                    let df = ld.exp();
                    for sv in s_head.iter_mut() { *sv *= df; }
                    for j in 0..g.gdp_nh {
                        let ks = &k[(h * g.gdp_nh + j) * g.gdp_qk_hd..(h * g.gdp_nh + j + 1) * g.gdp_qk_hd];
                        let kn_inv = (ks.iter().map(|z| z * z).sum::<f64>() + 1e-6).sqrt().recip();
                        let kn: Vec<f64> = ks.iter().map(|z| z * kn_inv).collect();
                        let bv = sig(beta_r[h * g.gdp_nh + j]);
                        let vs = &v[(h * g.gdp_nh + j) * g.gdp_v_hd..(h * g.gdp_nh + j + 1) * g.gdp_v_hd];
                        for dv in 0..g.gdp_v_hd {
                            let row = &mut s_head[dv * g.gdp_qk_hd..(dv + 1) * g.gdp_qk_hd];
                            let pred: f64 = row.iter().zip(&kn).map(|(a, b)| a * b).sum();
                            let delta = bv * (vs[dv] - pred);
                            for dk in 0..g.gdp_qk_hd {
                                row[dk] += delta * kn[dk];
                            }
                        }
                    }
                    let qh = &q[h * g.gdp_qk_hd..(h + 1) * g.gdp_qk_hd];
                    let qn_inv = (qh.iter().map(|z| z * z).sum::<f64>() + 1e-6).sqrt().recip() * q_sc;
                    let mut gated = vec![0.0f64; g.gdp_v_hd];
                    for dv in 0..g.gdp_v_hd {
                        let row = &s_head[dv * g.gdp_qk_hd..(dv + 1) * g.gdp_qk_hd];
                        let dot: f64 = row.iter().zip(qh).map(|(a, b)| a * b * qn_inv).sum();
                        gated[dv] = dot * silu64(gate[h * g.gdp_v_hd + dv]);
                    }
                    let nh = rms(&gated, &onw[h * g.gdp_v_hd..(h + 1) * g.gdp_v_hd], 1e-5);
                    o_all[h * g.gdp_v_hd..(h + 1) * g.gdp_v_hd].copy_from_slice(&nh);
                }
                matvec(&format!("{gp}wo.weight"), &o_all)
            } else {
                let sp = format!("{p}self_attn.");
                let ip = format!("{sp}indexer.");
                let q = matvec(&format!("{sp}wq.weight"), &x_in);
                let k = matvec(&format!("{sp}wk.weight"), &x_in);
                let v = matvec(&format!("{sp}wv.weight"), &x_in);
                mqa_k.push(k);
                mqa_v.push(v);
                let q_ix_in = ln(&x_in, get(&format!("{ip}q_input_norm.weight")), get(&format!("{ip}q_input_norm.bias")), 1e-6);
                let iq = matvec(&format!("{ip}wq_b.weight"), &q_ix_in);
                let ik_raw = matvec(&format!("{ip}wk.weight"), &x_in);
                let ik = ln(&ik_raw, get(&format!("{ip}k_norm.weight")), get(&format!("{ip}k_norm.bias")), 1e-6);
                ix_k.push(ik);
                let iw_sc = ((g.ix_nh * g.ix_hd) as f64).sqrt().recip();
                let iw: Vec<f64> = matvec(&format!("{ip}weights_proj.weight"), &x_in).into_iter().map(|z| z * iw_sc).collect();
                let positions: Vec<usize> = if pos + 1 > g.ix_topk {
                    let mut sc: Vec<(usize, f64)> = (0..=pos).map(|t| {
                        let s: f64 = (0..g.ix_nh).map(|h| {
                            let dot: f64 = (0..g.ix_hd).map(|d| iq[h * g.ix_hd + d] * ix_k[t][d]).sum();
                            if dot > 0.0 { iw[h] * dot } else { 0.0 }
                        }).sum();
                        (t, s)
                    }).collect();
                    sc.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
                    sc.truncate(g.ix_topk);
                    sc.into_iter().map(|x| x.0).collect()
                } else {
                    (0..=pos).collect()
                };
                let sc = (g.mqa_hd as f64).sqrt().recip();
                let mut ctx = vec![0.0f64; g.mqa_heads * g.mqa_hd];
                for h in 0..g.mqa_heads {
                    let qh = &q[h * g.mqa_hd..(h + 1) * g.mqa_hd];
                    let logits: Vec<f64> = positions.iter().map(|&t| {
                        qh.iter().zip(&mqa_k[t]).map(|(a, b)| a * b).sum::<f64>() * sc
                    }).collect();
                    let mx = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = logits.iter().map(|&z| (z - mx).exp()).collect();
                    let den: f64 = exps.iter().sum();
                    for (idx, &t) in positions.iter().enumerate() {
                        let w = exps[idx] / den;
                        for d in 0..g.mqa_hd {
                            ctx[h * g.mqa_hd + d] += w * mqa_v[t][d];
                        }
                    }
                }
                matvec(&format!("{sp}wo.weight"), &ctx)
            };
            w_write(&mut streams, get(&format!("{p}attn_wr.write_logit")), get(&format!("{p}attn_wr.retention_logit")), &mixer_out);
            if ft == "none" { continue; }
            let ffn_in = rms(&w_read(&streams, get(&format!("{p}ffn_wr.read_logit"))), get(&format!("{p}post_attention_layernorm.weight")), 1e-5);
            let ffn_out = if ft == "dense" {
                let h1: Vec<f64> = matvec(&format!("{p}mlp.w1.weight"), &ffn_in).into_iter().map(|z| cr2(z, g.clamp_scale as f64)).collect();
                matvec(&format!("{p}mlp.w2.weight"), &h1)
            } else {
                let mp = format!("{p}mlp.");
                let sc = sc_in.unwrap();
                let rlog = matvec(&format!("{mp}gate.weight"), &sc);
                let bias = get(&format!("{mp}router_biases"));
                let mut ord: Vec<usize> = (0..g.num_experts).collect();
                let key = |e: usize| -> f64 {
                    (if g.router_bias_space == "score" { sig(rlog[e]) } else { rlog[e] }) + bias[e] as f64
                };
                ord.sort_by(|&a, &b| key(b).partial_cmp(&key(a)).unwrap().then(a.cmp(&b)));
                ord.truncate(g.top_k);
                let ws: Vec<f64> = ord.iter().map(|&e| sig(rlog[e])).collect();
                let wsum = ws.iter().sum::<f64>() + 1e-20;
                let lat = matvec(&format!("{mp}routed_expert_down_proj.weight"), &sc);
                let mut acc = vec![0.0f64; g.latent_dim];
                for (&e, &w) in ord.iter().zip(&ws) {
                    let wt = w / wsum * g.routed_scale as f64;
                    let h1: Vec<f64> = matvec(&format!("{mp}experts.{e}.w1.weight"), &lat).into_iter().map(|z| cr2(z, g.clamp_scale as f64)).collect();
                    let y = matvec(&format!("{mp}experts.{e}.w2.weight"), &h1);
                    for d in 0..g.latent_dim {
                        acc[d] += wt * y[d];
                    }
                }
                let an = rms(&acc, get(&format!("{mp}routed_expert_norm.weight")), 1e-5);
                let mut routed = matvec(&format!("{mp}routed_expert_up_proj.weight"), &an);
                let sh1: Vec<f64> = matvec(&format!("{mp}shared_experts.w1.weight"), &ffn_in).into_iter().map(|z| cr2(z, g.clamp_scale as f64)).collect();
                let shared = matvec(&format!("{mp}shared_experts.w2.weight"), &sh1);
                for d in 0..g.dim { routed[d] += shared[d]; }
                routed
            };
            w_write(&mut streams, get(&format!("{p}ffn_wr.write_logit")), get(&format!("{p}ffn_wr.retention_logit")), &ffn_out);
        }
        if pos + 1 == tokens.len() {
            let h = rms(&w_read(&streams, get("model.wide_residual_readout.read_logit")), get("model.norm.weight"), 1e-5);
            final_logits = matvec("lm_head.weight", &h).into_iter().map(|z| z as f32).collect();
            hidden = h.into_iter().map(|z| z as f32).collect();
        }
    }
    (final_logits, hidden)
}

fn verify_case(name: &str, geom: SynthGeom, tokens: &[u32], tol: f32) {
    let dir_path = std::env::temp_dir().join(format!(
        "cmf_nemochonk_fix_{}_{}",
        name,
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&dir_path);
    let cmf_path = dir_path.join("model.cmf");
    let (model, raw) = build_synthetic_cmf(&cmf_path, &geom);
    let (expected, _) = reference_f64(&geom, &raw, tokens);

    // 1. Direct engine token-by-token vs reference
    let (g, layers, cfg, mut st) = load(&model, model.arch()).unwrap();
    let mut tok_logits = Vec::new();
    for (p, &tid) in tokens.iter().enumerate() {
        forward_token(&g, &layers, &cfg, &mut st, tid, p, None, &mut tok_logits, p + 1 == tokens.len(), None);
    }
    let max_diff = tok_logits
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let dot: f64 = tok_logits.iter().zip(&expected).map(|(&a, &b)| a as f64 * b as f64).sum();
    let na: f64 = tok_logits.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
    let nb: f64 = expected.iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
    let cos = (dot / (na * nb).max(1e-12)) as f32;
    assert!(
        max_diff < tol && cos > 0.999,
        "{name}: token vs f64 ref max_diff={max_diff} (tol={tol}), cos={cos}"
    );

    // 2. Direct engine prompt vs token parity
    let mut st_p = cortiq_engine::nemochonk::State::new(&layers, &cfg);
    let mut prompt_logits = Vec::new();
    let taken = forward_prompt(&g, &layers, &cfg, &mut st_p, tokens, 0, None, &mut prompt_logits, None);
    assert_eq!(taken, tokens.len(), "{name}: forward_prompt taken");
    let pt_diff = prompt_logits
        .iter()
        .zip(&tok_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(pt_diff < 1e-4, "{name}: prompt vs token diff={pt_diff}");

    // 3. Full Pipeline::from_model round-trip
    let mut pipe = Pipeline::from_model(
        &model,
        cortiq_engine::sampler::SamplerConfig::default(),
    )
    .unwrap();
    assert!(pipe.nemochonk.is_some());
    // What a server promises is what the card keeps.
    assert_eq!(
        pipe.kv_cache.max_seq_len,
        cortiq_engine::nemochonk::context().min(model.arch().max_position_embeddings)
    );
    let pipe_logits = pipe.prefill_next_logits(tokens, None);
    let pipe_diff = pipe_logits
        .iter()
        .zip(&tok_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let _ = std::fs::remove_dir_all(&dir_path);
    assert!(pipe_diff < 1e-4, "{name}: Pipeline diff={pipe_diff}");
    eprintln!("[PASS] {name}: max_diff_ref={max_diff:.6}, prompt_vs_token={pt_diff:.6}, pipeline_diff={pipe_diff:.6}");
}

#[test]
fn nemochonk_f32_flash_and_nano_reference_parity() {
    let _turn = card_turn();
    let tokens = [3u32, 17, 42, 19, 88, 5, 12]; // 7 tokens (> topk=4 so sparse indexer triggers)
    verify_case(
        "f32_flash_logit_lb",
        SynthGeom {
            dim: 64,
            hidden_dim: 128,
            vocab: 280,
            num_residuals: 3,
            max_forget: 0.1,
            clamp_scale: 16.0,
            gdp_qk_heads: 4,
            gdp_v_heads: 4,
            gdp_qk_hd: 16,
            gdp_v_hd: 8,
            gdp_conv_k: 4,
            gdp_nh: 3,
            decay_lb: Some(-20.0),
            mqa_heads: 4,
            mqa_kv_heads: 1,
            mqa_hd: 16,
            ix_nh: 2,
            ix_hd: 16,
            ix_topk: 4,
            num_experts: 8,
            top_k: 2,
            routed_scale: 3.16,
            latent_dim: 32,
            exp_hidden_dim: 64,
            router_bias_space: "logit",
            use_mxfp4_experts: false,
            use_q4tp_experts: false,
            use_q2tp_experts: false,
            quantize_q8: false,
            narrow: false,
        },
        &tokens,
        2e-4,
    );
    verify_case(
        "mxfp4_q8_nano_score_nolb",
        SynthGeom {
            dim: 64,
            hidden_dim: 128,
            vocab: 280,
            num_residuals: 3,
            max_forget: 0.1,
            clamp_scale: 16.0,
            gdp_qk_heads: 4,
            gdp_v_heads: 4,
            gdp_qk_hd: 16,
            gdp_v_hd: 8,
            gdp_conv_k: 4,
            gdp_nh: 3,
            decay_lb: None,
            mqa_heads: 4,
            mqa_kv_heads: 1,
            mqa_hd: 16,
            ix_nh: 2,
            ix_hd: 16,
            ix_topk: 4,
            num_experts: 8,
            top_k: 2,
            routed_scale: 3.16,
            latent_dim: 32,
            exp_hidden_dim: 64,
            router_bias_space: "score",
            use_mxfp4_experts: true,
            use_q4tp_experts: false,
            use_q2tp_experts: false,
            quantize_q8: true,
            narrow: true,
        },
        &tokens,
        0.05,
    );
}

/// The card and its turn, or `None` without `CMF_GPU=cuda|wgpu`.
#[cfg(any(feature = "cuda", feature = "gpu"))]
fn card() -> Option<MutexGuard<'static, ()>> {
    let want = matches!(std::env::var("CMF_GPU").as_deref(), Ok("cuda" | "wgpu"));
    if !want || !cortiq_engine::gpu::enabled() {
        eprintln!("gpu: set CMF_GPU=cuda or CMF_GPU=wgpu to run the nemochonk card tests");
        return None;
    }
    Some(card_turn())
}

#[cfg(any(feature = "cuda", feature = "gpu"))]
fn card_geom(router_bias_space: &'static str, decay_lb: Option<f32>) -> SynthGeom {
    SynthGeom {
        dim: 64,
        hidden_dim: 128,
        vocab: 280,
        num_residuals: 3,
        max_forget: 0.1,
        clamp_scale: 16.0,
        gdp_qk_heads: 4,
        gdp_v_heads: 4,
        gdp_qk_hd: 32,
        gdp_v_hd: 16,
        gdp_conv_k: 4,
        gdp_nh: 3,
        decay_lb,
        mqa_heads: 4,
        mqa_kv_heads: 1,
        mqa_hd: 32,
        ix_nh: 2,
        ix_hd: 32,
        ix_topk: 4,
        num_experts: 8,
        top_k: 2,
        routed_scale: 3.16,
        latent_dim: 32,
        exp_hidden_dim: 64,
        router_bias_space,
        use_mxfp4_experts: false,
        use_q4tp_experts: false,
        use_q2tp_experts: false,
        quantize_q8: true,
        narrow: false,
    }
}

/// The processor with float activations, as the card computes: its int8 split alone is 0.02 off on ARM.
#[cfg(any(feature = "cuda", feature = "gpu"))]
#[allow(clippy::too_many_arguments)]
fn forward_token_cpu(
    g: &cortiq_engine::nemochonk::Globals,
    layers: &[cortiq_engine::nemochonk::Layer],
    cfg: &cortiq_engine::nemochonk::Cfg,
    state: &mut cortiq_engine::nemochonk::State,
    token: u32,
    position: usize,
    logits: &mut Vec<f32>,
    want: bool,
) {
    cortiq_engine::qtensor::with_float_activations(|| {
        cortiq_engine::nemochonk::forward_token_cpu(g, layers, cfg, state, token, position, None, logits, want)
    })
}

#[cfg(any(feature = "cuda", feature = "gpu"))]
/// `ids` at `pos` of a conversation on the card in one pass.
#[cfg(any(feature = "cuda", feature = "gpu"))]
fn check_rows(
    g: &cortiq_engine::nemochonk::Globals,
    layers: &[cortiq_engine::nemochonk::Layer],
    cfg: &cortiq_engine::nemochonk::Cfg,
    seq: u64,
    pos: usize,
    ids: &[u32],
    greedy: bool,
) -> cortiq_engine::nemochonk::Check {
    let round = cortiq_engine::nemochonk::Round { seq, pos, ids: ids.to_vec(), own: 0, fixed: false, greedy };
    let said = cortiq_engine::gpu::nemochonk_round(g, layers, cfg, round).expect("a pass");
    assert_eq!(said.ids, ids);
    said
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[cfg(any(feature = "cuda", feature = "gpu"))]
#[test]
fn gpu_matches_cpu_q8_2f() {
    use cortiq_engine::nemochonk::State;
    let Some(_turn) = card() else { return };
    let tokens: Vec<u32> = (0..22u32).map(|i| 16 + (i * 7) % 240).collect(); // > 16 triggers big prefill path too
    for (name, bias_space, decay_lb, narrow) in [
        ("cuda_q8_logit_lb", "logit", Some(-20.0), false),
        ("cuda_q8_score_nolb", "score", None, false),
        ("cuda_q8_narrow", "logit", Some(-20.0), true),
    ] {
        let dir_path = std::env::temp_dir().join(format!("cmf_nc_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir_path);
        std::fs::create_dir_all(&dir_path).unwrap();
        let cmf_path = dir_path.join("model.cmf");
        let mut geom = card_geom(bias_space, decay_lb);
        geom.narrow = narrow;
        if narrow {
            geom.exp_hidden_dim = 256;
        }
        let (model, _) = build_synthetic_cmf(&cmf_path, &geom);
        let (g, layers, cfg, _) = load(&model, model.arch()).unwrap();

        let dbg = std::env::var("CMF_NC_DEBUG").is_ok();
        let mut st_cpu = State::new(&layers, &cfg);
        let mut cpu_tok = Vec::new();
        for (p, &tid) in tokens.iter().enumerate() {
            forward_token_cpu(&g, &layers, &cfg, &mut st_cpu, tid, p, &mut cpu_tok, dbg || p + 1 == tokens.len());
        }

        let st_gpu_tok = State::new(&layers, &cfg);
        let mut gpu_tok = Vec::new();
        if dbg {
            let mut st_cpu_step = State::new(&layers, &cfg);
            let mut c_step = Vec::new();
            for (p, &tid) in tokens.iter().enumerate() {
                forward_token_cpu(&g, &layers, &cfg, &mut st_cpu_step, tid, p, &mut c_step, true);
                let ok = cortiq_engine::gpu::nemochonk_forward(
                    &g,
                    &layers,
                    &cfg,
                    st_gpu_tok.sequence_id,
                    &[tid],
                    p,
                    true,
                    &mut gpu_tok,
                    None,
                );
                assert!(ok, "{name}: GPU forward_token declined/failed at pos {p}");
                let sd = c_step.iter().zip(&gpu_tok).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                eprintln!("[{name}] step {p:02} (tid={tid}): max_diff={sd:.6}");
            }
        } else {
            for (p, &tid) in tokens.iter().enumerate() {
                let ok = cortiq_engine::gpu::nemochonk_forward(
                    &g,
                    &layers,
                    &cfg,
                    st_gpu_tok.sequence_id,
                    &[tid],
                    p,
                    p + 1 == tokens.len(),
                    &mut gpu_tok,
                    None,
                );
                assert!(ok, "{name}: GPU forward_token declined/failed at pos {p}");
            }
        }
        let tok_diff = cpu_tok.iter().zip(&gpu_tok).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(tok_diff < 2e-3, "{name}: GPU token vs CPU diff={tok_diff}");

        let mut st_cpu_p = State::new(&layers, &cfg);
        let mut cpu_prompt = Vec::new();
        cortiq_engine::qtensor::with_float_activations(|| {
            cortiq_engine::nemochonk::forward_prompt_cpu(&g, &layers, &cfg, &mut st_cpu_p, &tokens, 0, None, &mut cpu_prompt)
        });

        let st_gpu_p = State::new(&layers, &cfg);
        let mut gpu_prompt = Vec::new();
        let ok_p = cortiq_engine::gpu::nemochonk_forward(
            &g,
            &layers,
            &cfg,
            st_gpu_p.sequence_id,
            &tokens,
            0,
            true,
            &mut gpu_prompt,
            None,
        );
        assert!(ok_p, "{name}: GPU forward_prompt declined/failed");
        let prompt_diff = cpu_prompt.iter().zip(&gpu_prompt).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(prompt_diff < 2e-3, "{name}: GPU big-prompt vs CPU diff={prompt_diff}");

        if !cortiq_engine::gpu::cuda_active() {
            let _ = std::fs::remove_dir_all(&dir_path);
            eprintln!("[PASS] {name}: tok_diff={tok_diff:.6}, prompt_diff={prompt_diff:.6} (drafts are verified on CUDA only)");
            continue;
        }

        // Speculative multi-row verify + partial GDP rollback parity
        let prefix = &tokens[..10];
        let spec_batch = &tokens[10..14]; // 4 tokens
        let tail = &tokens[14..16]; // 2 tokens after keeping 2 of spec_batch
        let mut st_cpu_sp = State::new(&layers, &cfg);
        let mut cpu_rows: Vec<Vec<f32>> = Vec::new();
        let mut tmp_l = Vec::new();
        for (p, &tid) in prefix.iter().enumerate() {
            forward_token_cpu(&g, &layers, &cfg, &mut st_cpu_sp, tid, p, &mut tmp_l, false);
        }
        for (i, &tid) in spec_batch.iter().enumerate() {
            forward_token_cpu(&g, &layers, &cfg, &mut st_cpu_sp, tid, prefix.len() + i, &mut tmp_l, true);
            cpu_rows.push(tmp_l.clone());
        }
        let mut st_cpu_rb = State::new(&layers, &cfg);
        for (p, &tid) in tokens[..12].iter().enumerate() {
            forward_token_cpu(&g, &layers, &cfg, &mut st_cpu_rb, tid, p, &mut tmp_l, false);
        }
        let mut cpu_after_rb = Vec::new();
        for (i, &tid) in tail.iter().enumerate() {
            forward_token_cpu(&g, &layers, &cfg, &mut st_cpu_rb, tid, 12 + i, &mut cpu_after_rb, i + 1 == tail.len());
        }

        let mut spec_logits = Vec::new();
        let st_gpu_sp = [State::new(&layers, &cfg), State::new(&layers, &cfg)].map(|s| s.sequence_id);
        for id in st_gpu_sp {
            let ok = cortiq_engine::gpu::nemochonk_forward(&g, &layers, &cfg, id, prefix, 0, false, &mut tmp_l, None);
            assert!(ok, "{name}: GPU spec prefix failed");
            if id == st_gpu_sp[1] {
                continue;
            }
            let said = check_rows(&g, &layers, &cfg, id, prefix.len(), spec_batch, false);
            spec_logits = said.logits.to_vec();
            drop(said.logits);
            cortiq_engine::gpu::nemochonk_drew(&g, &layers, &cfg, id, spec_batch.len());
        }
        let vocab = g.lm_head.rows();
        let mut spec_max = 0.0f32;
        for (i, c_row) in cpu_rows.iter().enumerate() {
            spec_max = spec_max.max(max_diff(c_row, &spec_logits[i * vocab..(i + 1) * vocab]));
        }
        assert!(spec_max < 2e-2, "{name}: GPU draft check vs CPU diff={spec_max}");
        // the card's picks are the best of those logits; two of the rows hold
        let st_gpu_sp = st_gpu_sp[1];
        let said = check_rows(&g, &layers, &cfg, st_gpu_sp, prefix.len(), spec_batch, true);
        for (i, &pick) in said.picks.iter().enumerate() {
            let best = cortiq_engine::sampler::argmax(&spec_logits[i * vocab..(i + 1) * vocab]);
            assert_eq!(pick, best, "{name}: nc_argmax_rows mismatch at row {i}");
        }
        cortiq_engine::gpu::nemochonk_drew(&g, &layers, &cfg, st_gpu_sp, 2);
        let mut gpu_after_rb = Vec::new();
        for (i, &tid) in tail.iter().enumerate() {
            let ok_t = cortiq_engine::gpu::nemochonk_forward(
                &g,
                &layers,
                &cfg,
                st_gpu_sp,
                &[tid],
                12 + i,
                i + 1 == tail.len(),
                &mut gpu_after_rb,
                None,
            );
            assert!(ok_t, "{name}: GPU forward after rollback failed at {i}");
        }
        let rb_diff = cpu_after_rb.iter().zip(&gpu_after_rb).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(rb_diff < 2e-2, "{name}: GPU post-rollback vs CPU diff={rb_diff}");

        let _ = std::fs::remove_dir_all(&dir_path);
        eprintln!("[PASS] {name}: cuda_tok_diff={tok_diff:.6}, cuda_prompt_diff={prompt_diff:.6}, spec_diff={spec_max:.6}, rb_diff={rb_diff:.6}");
    }
}

/// Two conversations in turn, a token each: the one that comes back to the card finds the other's caches there.
#[cfg(any(feature = "cuda", feature = "gpu"))]
#[test]
fn two_conversations_share_the_card() {
    use cortiq_engine::nemochonk::State;
    let Some(_turn) = card() else { return };
    let dir = std::env::temp_dir().join(format!("cmf_nc_two_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (model, _) = build_synthetic_cmf(&dir.join("model.cmf"), &card_geom("logit", Some(-20.0)));
    let (g, layers, cfg, _) = load(&model, model.arch()).unwrap();
    let talks: [Vec<u32>; 2] = [
        (0..24u32).map(|i| 16 + (i * 7) % 240).collect(),
        (0..24u32).map(|i| 16 + (i * 11 + 5) % 240).collect(),
    ];
    let alone: Vec<Vec<f32>> = talks
        .iter()
        .map(|ids| {
            let (mut st, mut lg) = (State::new(&layers, &cfg), Vec::new());
            for (p, &t) in ids.iter().enumerate() {
                forward_token(&g, &layers, &cfg, &mut st, t, p, None, &mut lg, true, None);
            }
            lg
        })
        .collect();
    let mut states = [State::new(&layers, &cfg), State::new(&layers, &cfg)];
    let mut logits = [Vec::new(), Vec::new()];
    for p in 0..24 {
        for k in 0..2 {
            forward_token(&g, &layers, &cfg, &mut states[k], talks[k][p], p, None, &mut logits[k], true, None);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    for k in 0..2 {
        assert!(!states[k].on_host, "conversation {k} left the card");
        let d = max_diff(&logits[k], &alone[k]);
        assert!(d < 2e-3, "conversation {k} beside another one is {d} off");
    }
}

/// A conversation longer than the card's caches ends there: the processor would read all of it again, in memory of its own.
#[cfg(any(feature = "cuda", feature = "gpu"))]
#[test]
fn a_conversation_that_outgrows_the_card_ends() {
    use cortiq_engine::nemochonk::State;
    let Some(_turn) = card() else { return };
    let dir = std::env::temp_dir().join(format!("cmf_nc_long_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (model, _) = build_synthetic_cmf(&dir.join("model.cmf"), &card_geom("logit", Some(-20.0)));
    let (g, layers, mut cfg, _) = load(&model, model.arch()).unwrap();
    cfg.max_pos = 64;
    let (mut st, mut st_cpu) = (State::new(&layers, &cfg), State::new(&layers, &cfg));
    let (mut lg, mut lg_cpu) = (Vec::new(), Vec::new());
    for p in 0..64usize {
        let t = 16 + (p as u32 * 7) % 240;
        forward_token(&g, &layers, &cfg, &mut st, t, p, None, &mut lg, true, None);
        forward_token_cpu(&g, &layers, &cfg, &mut st_cpu, t, p, &mut lg_cpu, true);
        assert!(!st.failed && !st.on_host, "position {p}");
        let d = max_diff(&lg, &lg_cpu);
        assert!(d < 2e-3, "position {p}: {d} off");
    }
    forward_token(&g, &layers, &cfg, &mut st, 16, 64, None, &mut lg, true, None);
    assert!(st.failed && !st.on_host, "the processor has taken over");
    // the next conversation has the card as before
    let mut st = State::new(&layers, &cfg);
    forward_token(&g, &layers, &cfg, &mut st, 16, 0, None, &mut lg, true, None);
    assert!(!st.failed && !st.on_host);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Conversations that answer at the same time, with prompts of their own and drafts of which some hold, say what each says
/// alone. With `CMF_NC_TALKS=4` they share the passes, without it they take turns.
#[cfg(any(feature = "cuda", feature = "gpu"))]
#[test]
fn conversations_answer_together() {
    use cortiq_engine::nemochonk::State;
    let Some(_turn) = card() else { return };
    let dir = std::env::temp_dir().join(format!("cmf_nc_crowd_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut geom = card_geom("logit", Some(-20.0));
    (geom.use_q4tp_experts, geom.narrow) = (true, true);
    (geom.latent_dim, geom.exp_hidden_dim) = (256, 512);
    let path = dir.join("model.cmf");
    let (model, _) = build_synthetic_cmf(&path, &geom);
    write_draft_layer(&path.with_extension("mtp.cmf"), &model, &geom);
    let (g, layers, cfg, _) = load(&model, model.arch()).unwrap();
    let texts: Vec<Vec<u32>> = [9usize, 70, 30, 21].iter().zip(1u32..).map(|(n, k)| (0..*n as u32 + 40).map(|i| 16 + (i * (5 + 2 * k) + k) % 240).collect()).collect();
    // the prompt, then rounds of one to four rows, of which one or all but one hold; every row's logits
    let talk = |ids: &[u32]| -> Vec<f32> {
        let (mut st, mut lg, mut all) = (State::new(&layers, &cfg), Vec::new(), Vec::new());
        let mut pos = ids.len() - 40;
        assert_eq!(cortiq_engine::nemochonk::forward_prompt(&g, &layers, &cfg, &mut st, &ids[..pos], 0, None, &mut lg, None), pos);
        assert!(!st.failed && !st.on_host);
        all.extend_from_slice(&lg);
        for r in 0..12 {
            let n = 1 + r % 4;
            // another one may have taken the only seat
            while !cortiq_engine::gpu::nemochonk_holds(st.sequence_id) {
                cortiq_engine::gpu::nemochonk_forward(&g, &layers, &cfg, st.sequence_id, &ids[..pos], 0, false, &mut lg, None);
            }
            let round = cortiq_engine::nemochonk::Round { seq: st.sequence_id, pos, ids: ids[pos..pos + n].to_vec(), own: 0, fixed: false, greedy: false };
            let Ok(said) = cortiq_engine::gpu::nemochonk_round(&g, &layers, &cfg, round) else { continue };
            let keep = if r % 3 == 0 { 1 } else { n.max(2) - 1 };
            all.extend_from_slice(&said.logits[..keep * g.lm_head.rows()]);
            drop(said);
            cortiq_engine::gpu::nemochonk_drew(&g, &layers, &cfg, st.sequence_id, keep);
            pos += keep;
        }
        all
    };
    let alone: Vec<Vec<f32>> = texts.iter().map(|t| talk(t)).collect();
    if std::env::var("CMF_NC_TALKS").is_ok_and(|v| v != "1") {
        let together: Vec<Vec<f32>> = std::thread::scope(|s| {
            let all: Vec<_> = texts.iter().map(|t| s.spawn(|| talk(t))).collect();
            all.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (k, (a, b)) in alone.iter().zip(&together).enumerate() {
            assert_eq!(a.len(), b.len(), "conversation {k}");
            let vocab = g.lm_head.rows();
            let rows: Vec<f32> = a.chunks(vocab).zip(b.chunks(vocab)).map(|(a, b)| max_diff(a, b)).collect();
            // which experts the host computes, with 8-bit inputs, depends on who came before; where two experts are as good
            // as equal for a row, that decides which of them it gets
            let (near, ties) = if std::env::var_os("CMF_NC_CACHE_SLOTS").is_some() { (0.1, 1) } else { (5e-3, 0) };
            assert!(rows.iter().filter(|&&d| d >= near).count() <= ties, "conversation {k} beside the others is off by rows {rows:?}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// On a card the answer ends where the caches do, as at a token limit.
#[cfg(any(feature = "cuda", feature = "gpu"))]
#[test]
fn an_answer_ends_at_the_window() {
    let Some(_turn) = card() else { return };
    let dir = std::env::temp_dir().join(format!("cmf_nc_window_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (model, _) = build_synthetic_cmf(&dir.join("model.cmf"), &card_geom("logit", Some(-20.0)));
    let mut pipe = Pipeline::from_model(&model, cortiq_engine::sampler::SamplerConfig::default()).unwrap();
    pipe.ignore_eos = true;
    pipe.kv_cache.max_seq_len = 40;
    let ids: Vec<u32> = (0..30u32).map(|i| 16 + (i * 7) % 240).collect();
    let out = pipe.generate_from_ids(&ids, 50, None, None).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!((out.tokens_generated, out.finish_reason.as_str()), (10, "max_tokens"));
}

/// Exercises the production `Q4TiledP` expert cache path (`ExpCache` + `TinyLFU` +
/// `AsyncPromoter` + `Zero-Shot Lookahead Prefetch` + Volta `m8n8k4` WMMA + `spec_verify`)
/// against CPU reference logits. Run with `CMF_NC_CACHE_SLOTS=2 CMF_NC_WMMA=1 CMF_NC_PREFETCH=1`
/// (and separately with `CMF_NC_WMMA=0`) to verify both WMMA and scalar paths on Q4TP experts.
#[cfg(feature = "cuda")]
#[test]
fn cuda_q4tp_cache_wmma_prefetch_spec_parity() {
    cache_spec_parity("q4tp", (true, false), (32, 64), false);
}

/// The same with experts wide enough for the host's whole-block kernels (inputs of a multiple of 256).
#[cfg(feature = "cuda")]
#[test]
fn cuda_wide_q4tp_cache_spec_parity() {
    cache_spec_parity("wide q4tp", (true, false), (256, 512), false);
}

/// The same with two-bit experts, which the host computes by integer rows.
#[cfg(feature = "cuda")]
#[test]
fn cuda_q2tp_cache_spec_parity() {
    cache_spec_parity("q2tp", (false, true), (256, 512), false);
}

/// Experts of different widths: each job with its own rows and columns, slots of several sizes.
#[cfg(feature = "cuda")]
#[test]
fn cuda_narrow_experts_cache_spec_parity() {
    cache_spec_parity("narrow q4tp", (true, false), (256, 512), true);
    cache_spec_parity("narrow q2tp", (false, true), (256, 512), true);
    cache_spec_parity("narrow q2tp-v2", (true, true), (256, 512), true);
}

/// A `q2tp-v2` file's experts: the first matrix q2tp, the second q4tp.
#[cfg(feature = "cuda")]
#[test]
fn cuda_mixed_experts_cache_spec_parity() {
    cache_spec_parity("q2tp-v2", (true, true), (256, 512), false);
}

#[cfg(feature = "cuda")]
fn cache_spec_parity(name: &str, (q4, q2): (bool, bool), (latent_dim, exp_hidden_dim): (usize, usize), narrow: bool) {
    use cortiq_engine::nemochonk::State;
    let Some(_turn) = card() else { return };
    let dir = std::env::temp_dir().join(format!("cmf_nc_{}_{}", name.replace(' ', "_"), std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut geom = card_geom("logit", Some(-20.0));
    (geom.use_q4tp_experts, geom.use_q2tp_experts) = (q4, q2);
    (geom.latent_dim, geom.exp_hidden_dim) = (latent_dim, exp_hidden_dim);
    geom.use_mxfp4_experts = false;
    geom.narrow = narrow;
    geom.num_experts = 8;
    geom.top_k = 2;
    let (model, _) = build_synthetic_cmf(&dir.join("model.cmf"), &geom);
    let (g, layers, cfg, _) = load(&model, model.arch()).unwrap();

    let tokens: Vec<u32> = (0..18u32).map(|i| 16 + (i * 5) % 220).collect();
    let mut st_cpu = State::new(&layers, &cfg);
    let mut cpu_logits = Vec::new();
    for (p, &tid) in tokens.iter().enumerate() {
        forward_token_cpu(&g, &layers, &cfg, &mut st_cpu, tid, p, &mut cpu_logits, p + 1 == tokens.len());
    }

    let st_gpu = State::new(&layers, &cfg);
    let mut gpu_logits = Vec::new();
    for (p, &tid) in tokens.iter().enumerate() {
        let ok = cortiq_engine::gpu::nemochonk_forward(
            &g,
            &layers,
            &cfg,
            st_gpu.sequence_id,
            &[tid],
            p,
            p + 1 == tokens.len(),
            &mut gpu_logits,
            None,
        );
        assert!(ok, "{name} cache GPU forward failed at pos {p}");
    }
    let tok_diff = max_diff(&cpu_logits, &gpu_logits);
    assert!(tok_diff < 5e-2, "{name} cache tok_diff={tok_diff}");

    // Spec verify batches (4 rows, and 7: past what one tensor-core launch takes) + rollback parity against CPU
    // token-by-token.
    let prefix = &tokens[..10];
    let spec_batch = &tokens[10..17];
    let tail = &tokens[12..16];

    let mut st_cpu_sp = State::new(&layers, &cfg);
    let mut cpu_rows: Vec<Vec<f32>> = Vec::new();
    let mut tmp = Vec::new();
    for (p, &tid) in prefix.iter().enumerate() {
        forward_token_cpu(&g, &layers, &cfg, &mut st_cpu_sp, tid, p, &mut tmp, false);
    }
    for (i, &tid) in spec_batch.iter().enumerate() {
        forward_token_cpu(&g, &layers, &cfg, &mut st_cpu_sp, tid, prefix.len() + i, &mut tmp, true);
        cpu_rows.push(tmp.clone());
    }
    let mut st_cpu_rb = State::new(&layers, &cfg);
    for (p, &tid) in tokens[..12].iter().enumerate() {
        forward_token_cpu(&g, &layers, &cfg, &mut st_cpu_rb, tid, p, &mut tmp, false);
    }
    let mut cpu_after_rb = Vec::new();
    for (i, &tid) in tail.iter().enumerate() {
        forward_token_cpu(&g, &layers, &cfg, &mut st_cpu_rb, tid, 12 + i, &mut cpu_after_rb, i + 1 == tail.len());
    }

    let (mut spec_diff, mut back_diff) = (0.0f32, 0.0f32);
    for rows in [4, spec_batch.len()] {
        let st_gpu_sp = State::new(&layers, &cfg);
        assert!(cortiq_engine::gpu::nemochonk_forward(
            &g,
            &layers,
            &cfg,
            st_gpu_sp.sequence_id,
            prefix,
            0,
            false,
            &mut tmp,
            None,
        ));
        let said = check_rows(&g, &layers, &cfg, st_gpu_sp.sequence_id, prefix.len(), &spec_batch[..rows], false);
        let spec_logits = said.logits.to_vec();
        drop(said.logits);
        let vocab = g.lm_head.rows();
        let mut spec_max = 0.0f32;
        for (i, c_row) in cpu_rows[..rows].iter().enumerate() {
            let g_row = &spec_logits[i * vocab..(i + 1) * vocab];
            spec_max = spec_max.max(max_diff(c_row, g_row));
        }
        assert!(spec_max < 5e-2, "{name} cache, {rows} rows: spec_diff={spec_max}");

        cortiq_engine::gpu::nemochonk_drew(&g, &layers, &cfg, st_gpu_sp.sequence_id, 2);
        let mut gpu_after_rb = Vec::new();
        for (i, &tid) in tail.iter().enumerate() {
            assert!(cortiq_engine::gpu::nemochonk_forward(
                &g,
                &layers,
                &cfg,
                st_gpu_sp.sequence_id,
                &[tid],
                12 + i,
                i + 1 == tail.len(),
                &mut gpu_after_rb,
                None,
            ));
        }
        let rb_diff = max_diff(&cpu_after_rb, &gpu_after_rb);
        assert!(rb_diff < 5e-2, "{name} cache after {rows} rows: rb_diff={rb_diff}");
        spec_diff = spec_diff.max(spec_max);
        back_diff = back_diff.max(rb_diff);
    }

    // On wgpu: picks on the card, picks on the host, experts moved to the card, tensors held in memory. With a routing profile
    // the card starts out with the experts it wants and may have nothing to move.
    if std::env::var("CMF_GPU").as_deref() != Ok("cuda") {
        let (card, host, moved, held) = cortiq_engine::gpu::nemochonk_cache_stats();
        if std::env::var("CMF_NC_CACHE_SLOTS").is_ok() {
            let prof = std::env::var("CMF_NC_PROFILE").is_ok();
            assert!(card > 0 && host > 0 && (moved > 0 || prof), "{name}: on the card {card}, on the host {host}, moved {moved}");
            let hold = prof && cfg!(target_os = "linux") && std::env::var("CMF_NC_HOST_GB").is_ok();
            assert!(!hold || held > 0 || q4 && q2, "{name}: no expert held in memory");
        }
        let _ = std::fs::remove_dir_all(&dir);
        eprintln!(
            "[PASS] {name} on wgpu: tok_diff={tok_diff:.6} spec_diff={spec_diff:.6} rb_diff={back_diff:.6} (card {card}, host {host}, moved {moved}, held {held})"
        );
        return;
    }

    let (hits, misses, promos, pf_sent) = cortiq_engine::gpu::nemochonk_cache_stats();
    if std::env::var("CMF_NC_CACHE_SLOTS").is_ok() {
        assert!(
            hits + misses > 0 && promos > 0,
            "ExpCache was NOT exercised! hits={hits} misses={misses} promos={promos} pf_sent={pf_sent}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
    eprintln!(
        "[PASS] {name} cache_spec_parity: tok_diff={tok_diff:.6} spec_diff={spec_diff:.6} rb_diff={back_diff:.6} cache=(hits={hits},misses={misses},promos={promos},pf_sent={pf_sent})"
    );
}

/// A prompt longer than a step's rows, then single tokens after it, against the processor token by token; heads of the
/// published models' sizes, for these have kernels of their own. With `CMF_NC_SPAN=64 CMF_NC_ROWS=32` the prompt goes a layer
/// at a time (`gpu_cuda/hyb/nemochonk/span.rs`), with `CMF_NC_CACHE_SLOTS=2` experts come over the bus meanwhile, with
/// `CMF_NC_SPAN_WIDE=1` all of them are unpacked.
#[cfg(feature = "cuda")]
#[test]
fn cuda_a_long_prompt_matches_the_processor() {
    use cortiq_engine::nemochonk::State;
    let Some(_turn) = card() else { return };
    let dir = std::env::temp_dir().join(format!("cmf_nc_long_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, q4, q2, narrow) in [("q4tp", true, false, false), ("narrow q4tp", true, false, true), ("narrow q2tp-v2", true, true, true)] {
        let mut geom = card_geom("logit", Some(-20.0));
        (geom.use_q4tp_experts, geom.use_q2tp_experts, geom.narrow) = (q4, q2, narrow);
        (geom.gdp_qk_heads, geom.gdp_qk_hd, geom.gdp_v_hd) = (2, 128, 64);
        (geom.mqa_hd, geom.ix_topk) = (256, 8);
        (geom.latent_dim, geom.exp_hidden_dim) = (256, 512);
        let (model, _) = build_synthetic_cmf(&dir.join(format!("{}.cmf", name.replace(' ', "_"))), &geom);
        let (g, layers, cfg, _) = load(&model, model.arch()).unwrap();
        let tokens: Vec<u32> = (0..150u32).map(|i| 16 + (i * 7 + i / 9) % 250).collect();
        let prompt = tokens.len() - 5;

        let mut st = State::new(&layers, &cfg);
        let (mut cpu, mut row) = (Vec::new(), Vec::new());
        for (p, &tid) in tokens.iter().enumerate() {
            forward_token_cpu(&g, &layers, &cfg, &mut st, tid, p, &mut row, p + 1 >= prompt);
            if p + 1 >= prompt {
                cpu.push(row.clone());
            }
        }

        let st = State::new(&layers, &cfg);
        let mut diffs = Vec::new();
        let steps = std::iter::once(0..prompt).chain((prompt..tokens.len()).map(|p| p..p + 1));
        for (at, want) in steps.zip(&cpu) {
            let (from, ids) = (at.start, &tokens[at]);
            let ok = cortiq_engine::gpu::nemochonk_forward(&g, &layers, &cfg, st.sequence_id, ids, from, true, &mut row, None);
            assert!(ok, "{name}: the card declined {} tokens at {from}", ids.len());
            diffs.push(max_diff(want, &row));
        }
        eprintln!("[{name}] {prompt} tokens at once, then one by one: {diffs:.6?}");
        assert!(diffs.iter().all(|&d| d < 5e-2), "{name}: {diffs:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A draft layer for `model` beside it (`<model>.mtp.cmf`): the attention and the experts of its second layer, a matrix and
/// norms of its own.
#[cfg(any(feature = "cuda", feature = "gpu"))]
fn write_draft_layer(path: &std::path::Path, model: &CmfModel, g: &SynthGeom) {
    let mut w = CmfStreamWriter::new(path, 65536).unwrap();
    for t in &model.tensors {
        if let Some(name) = t.name.strip_prefix("model.layers.1.").filter(|n| n.starts_with("self_attn.") || n.starts_with("mlp.")) {
            w.push(&format!("mtp.0.{name}"), t.dtype, &t.shape, model.tensor_bytes(&t.name).unwrap()).unwrap();
        }
    }
    let mut rng = Rng(0xD4AF_7001);
    for name in ["norm_e", "norm_h", "norm", "0.attention_norm", "0.ffn_norm"] {
        let bytes: Vec<u8> = rng.ones_noisy(g.dim, 0.2).iter().flat_map(|v| v.to_le_bytes()).collect();
        w.push(&format!("mtp.{name}.weight"), TensorDtype::F32, &[g.dim], &bytes).unwrap();
    }
    let linear = encode_q8_2f(&rng.vec(2 * g.dim * g.dim, 0.15), g.dim, 2 * g.dim);
    w.push("mtp.linear.weight", TensorDtype::Q8_2f, &[g.dim, 2 * g.dim], &linear).unwrap();
    let mut header = model.header.clone();
    header.provenance = Some(serde_json::json!({"nemochonk_mtp": {"depth": 3}}));
    w.finish(&header, None, None).unwrap();
}

/// The card's draft layer proposes what the processor's does: after a prompt, after a check of its own drafts, after checks of
/// drafts from the text (their tokens wait for the next draft) and after plain tokens.
#[cfg(any(feature = "cuda", feature = "gpu"))]
#[test]
fn the_draft_layer_follows_the_conversation() {
    use cortiq_engine::gpu;
    use cortiq_engine::nemochonk::{mtp_step_cpu, DsaState, State};
    let Some(_turn) = card() else { return };
    let dir = std::env::temp_dir().join(format!("cmf_nc_mtp_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut geom = card_geom("logit", Some(-20.0));
    (geom.use_q4tp_experts, geom.narrow) = (true, true);
    (geom.latent_dim, geom.exp_hidden_dim) = (256, 512);
    let path = dir.join("model.cmf");
    let (model, raw) = build_synthetic_cmf(&path, &geom);
    write_draft_layer(&path.with_extension("mtp.cmf"), &model, &geom);
    let (g, layers, cfg, _) = load(&model, model.arch()).unwrap();
    let mtp = g.mtp.clone().expect("the file beside the model");
    let emb = |t: u32| {
        let mut row = vec![0.0f32; geom.dim];
        g.embed.row_f32(t as usize, &mut row);
        row
    };
    let id = State::new(&layers, &cfg).sequence_id;
    // CUDA's prompt blocks compute the experts that are on no card with 8-bit activations
    let near = if std::env::var_os("CMF_NC_CACHE_SLOTS").is_some() { 0.15 } else { 0.01 };
    // each draft after `text` is within a hair of the processor's best token there, and has its chance
    let right = |text: &[u32], drafts: &[u32], chances: &[f32], when: &str| {
        assert!(drafts.len() == 3 && chances.len() == 3, "{when}: {drafts:?} {chances:?}");
        let next = text.len() - 1;
        let hidden: Vec<Vec<f32>> = (1..text.len()).map(|n| reference_f64(&geom, &raw, &text[..n]).1).collect();
        let mut st = DsaState::default();
        let step = |st: &mut DsaState, h: &[f32], t: u32, pos: usize, want: bool| {
            cortiq_engine::qtensor::with_float_activations(|| mtp_step_cpu(&g, &mtp, &cfg, st, h, &emb(t), pos, None, want))
        };
        for p in 0..next - 1 {
            step(&mut st, &hidden[p], text[p + 1], p, false);
        }
        let (mut h, mut tok, mut chance) = (hidden[next - 1].clone(), text[next], 1.0f32);
        for (j, (&d, &p)) in drafts.iter().zip(chances).enumerate() {
            let (x, logits) = step(&mut st, &h, tok, next - 1 + j, true);
            let best = logits.iter().cloned().fold(f32::MIN, f32::max);
            assert!(best - logits[d as usize] < near, "{when}: draft {j} is {d}, {} under the best", best - logits[d as usize]);
            chance /= logits.iter().map(|v| (v - logits[d as usize]).exp()).sum::<f32>();
            assert!((p / chance - 1.0).abs() < near, "{when}: draft {j} with the chance {p}, not {chance}");
            (h, tok) = (x, d);
        }
    };
    let more = |n: usize| 16 + (n as u32 * 7) % 240;
    let mut text: Vec<u32> = (0..10).map(more).collect();
    let mut lg = Vec::new();
    assert!(gpu::nemochonk_forward(&g, &layers, &cfg, id, &text[..9], 0, true, &mut lg, None));
    assert!(gpu::nemochonk_has_mtp(&g), "the draft layer is not on the card");
    // drafts from the text (none: the layer's own), and how many rows hold with the token at hand
    let rounds: [(usize, usize, &str); 9] = [
        (0, 2, "after the prompt"),
        (0, 1, "one of its own drafts held"),
        (0, 4, "none of its own drafts held"),
        (2, 2, "drafts from the text"),
        (0, 1, "after drafts from the text"),
        (1, 2, "drafts from the text"),
        (3, 3, "drafts from the text"),
        (0, 0, "plain tokens"),
        (0, 1, "after plain tokens"),
    ];
    for (given, keep, when) in rounds {
        let pos = text.len() - 1;
        if keep == 0 {
            for _ in 0..2 {
                let p = text.len() - 1;
                assert!(gpu::nemochonk_forward(&g, &layers, &cfg, id, &text[p..], p, true, &mut lg, None));
                text.push(more(p + 1));
            }
            continue;
        }
        let mut ids = vec![text[pos]];
        ids.extend((0..given).map(|i| more(pos + 1 + i)));
        let own = if given == 0 { 3 } else { 0 };
        let round = cortiq_engine::nemochonk::Round { seq: id, pos, ids, own, fixed: true, greedy: true };
        let said = gpu::nemochonk_round(&g, &layers, &cfg, round).expect("a round");
        if own > 0 {
            right(&text, &said.ids[1..], &said.chances, when);
        }
        gpu::nemochonk_drew(&g, &layers, &cfg, id, keep);
        text.extend_from_slice(&said.ids[1..keep]);
        text.push(more(text.len()));
    }
    let _ = std::fs::remove_dir_all(&dir);
    eprintln!("[PASS] draft layer over {} tokens", text.len());
}
