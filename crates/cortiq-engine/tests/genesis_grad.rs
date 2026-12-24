//! Metric genesis: the analytic gradients of the row gains `a`, the step
//! tilts `b` and the norm gains `n` against central finite differences
//! through the whole model (KL to a top-K teacher + tail bucket).
//! Run with CMF_GPU=0 (host path, exact f32).

use cortiq_core::format::TensorSpec;
use cortiq_core::{CmfHeader, CmfModel, LayerType, ModelArch, NormStyle, QuantType, TensorDtype};
use cortiq_engine::genesis::{GenesisHyper, Student};
use std::sync::Arc;

const H: usize = 32;
const NH: usize = 2;
const NKV: usize = 1;
const HD: usize = 16;
const NL: usize = 2;
const INTER: usize = 64;
const VOCAB: usize = 48;
const SEQ: usize = 12;
const K: usize = 8;

fn synth(n: usize, salt: u64, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (i as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(salt.wrapping_mul(1442695040888963407) ^ 0x9E3779B97F4A7C15);
            let x = (x ^ (x >> 31)).wrapping_mul(0xBF58476D1CE4E5B9);
            (((x >> 11) as f64 / (1u64 << 53) as f64 - 0.5) as f32) * scale
        })
        .collect()
}

fn arch() -> ModelArch {
    ModelArch {
        arch_name: "llama".into(),
        hidden_size: H,
        intermediate_size: INTER,
        num_layers: NL,
        num_attention_heads: NH,
        num_kv_heads: NKV,
        head_dim: HD,
        vocab_size: VOCAB,
        layer_types: vec![LayerType::FullAttention; NL],
        rms_norm_eps: 1e-6,
        norm_style: NormStyle::Qwen,
        rope_theta: 10_000.0,
        tie_word_embeddings: true,
        partial_rotary_factor: 1.0,
        no_rope_layers: None,
        attention_sink: false,
        yarn: None,
        attention_heads_per_layer: None,
        local_partial_rotary_factor: None,
        mtp: None,
        moe: None,
        qwen4_exp: None,
        glm5_next: None,
        block_diffusion: None,
        dory: None,
        dory2: None,
        deepseek_v41: None,
        anchor_core: None,
        linear_core: None,
        head_clusters: None,
        max_position_embeddings: 4096,
        linear_conv_kernel_dim: None,
        linear_num_key_heads: None,
        linear_num_value_heads: None,
        linear_key_head_dim: None,
        linear_value_head_dim: None,
        hidden_act: "silu".into(),
        embed_multiplier: 1.0,
        query_pre_attn_scalar: None,
        sliding_window: None,
        sliding_window_pattern: None,
        rope_local_base_freq: None,
        global_head_dim: None,
        num_global_kv_heads: None,
        global_partial_rotary_factor: None,
        final_logit_softcapping: None,
        attn_logit_softcapping: None,
        mla: None,
        activation_situ_beta: None,
        activation_situ_linear_beta: None,
        ffn_clamp: None,
        attn_v_norm: false,
        qk_norm_after_rope: false,
        num_loops: 1,
        kda_gate_lower_bound: None,
        g3n: None,
        rope_freq_factors: None,
        logit_multiplier: None,
        loop_final_norm: false,
        prism_hadamard: None,
        kv_heads_per_layer: None,
        v_head_dim: None,
    }
}

fn write_model(dir: &std::path::Path) -> std::path::PathBuf {
    let mut specs = Vec::new();
    let mut push = |name: &str, shape: Vec<usize>, data: Vec<f32>| {
        let mut b = Vec::with_capacity(data.len() * 4);
        for x in &data {
            b.extend_from_slice(&x.to_le_bytes());
        }
        specs.push(TensorSpec {
            name: name.into(),
            dtype: TensorDtype::F32,
            shape,
            data: b,
        });
    };
    let norm = |n: usize, salt: u64| {
        synth(n, salt, 0.2)
            .iter()
            .map(|v| 1.0 + v)
            .collect::<Vec<f32>>()
    };
    push(
        "model.embed_tokens.weight",
        vec![VOCAB, H],
        synth(VOCAB * H, 1, 0.8),
    );
    push("model.norm.weight", vec![H], norm(H, 2));
    for li in 0..NL {
        let p = format!("model.layers.{li}.");
        let s = 10 * li as u64;
        push(
            &format!("{p}input_layernorm.weight"),
            vec![H],
            norm(H, 3 + s),
        );
        push(
            &format!("{p}post_attention_layernorm.weight"),
            vec![H],
            norm(H, 4 + s),
        );
        push(
            &format!("{p}self_attn.q_proj.weight"),
            vec![NH * HD, H],
            synth(NH * HD * H, 5 + s, 0.6),
        );
        push(
            &format!("{p}self_attn.k_proj.weight"),
            vec![NKV * HD, H],
            synth(NKV * HD * H, 6 + s, 0.6),
        );
        push(
            &format!("{p}self_attn.v_proj.weight"),
            vec![NKV * HD, H],
            synth(NKV * HD * H, 7 + s, 0.6),
        );
        push(
            &format!("{p}self_attn.o_proj.weight"),
            vec![H, NH * HD],
            synth(H * NH * HD, 8 + s, 0.6),
        );
        push(
            &format!("{p}mlp.gate_proj.weight"),
            vec![INTER, H],
            synth(INTER * H, 9 + s, 0.6),
        );
        push(
            &format!("{p}mlp.up_proj.weight"),
            vec![INTER, H],
            synth(INTER * H, 10 + s, 0.6),
        );
        push(
            &format!("{p}mlp.down_proj.weight"),
            vec![H, INTER],
            synth(H * INTER, 11 + s, 0.6),
        );
    }
    let header = CmfHeader {
        format: "cmf".into(),
        version: cortiq_core::format::CMF_VERSION,
        arch: arch(),
        quant_type: QuantType::F32,
        provenance: None,
        tokenizer_config: None,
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
    let path = dir.join("tiny_genesis.cmf");
    CmfModel::write(&path, &header, &specs, None, None).expect("write");
    path
}

/// A synthetic teacher: K distinct ids per scored position, probabilities
/// summing to 0.9 (a 0.1 tail).
fn teacher(b: usize) -> (Vec<f32>, Vec<u32>) {
    let (mut lp, mut ix) = (Vec::new(), Vec::new());
    let r = synth(b * (SEQ - 1) * K * 2, 77, 1.0);
    for pos in 0..b * (SEQ - 1) {
        let mut ids: Vec<u32> = Vec::new();
        let mut j = 0;
        while ids.len() < K {
            let v = (((r[(pos * 2 * K + j) % r.len()] + 0.5) * VOCAB as f32) as u32 + j as u32 * 7)
                % VOCAB as u32;
            if !ids.contains(&v) {
                ids.push(v);
            }
            j += 1;
        }
        let w: Vec<f64> = (0..K)
            .map(|k| 1.0 + (r[pos * 2 * K + k] as f64 + 0.5) * 3.0)
            .collect();
        let s: f64 = w.iter().sum();
        for k in 0..K {
            lp.push((0.9 * w[k] / s).ln() as f32);
            ix.push(ids[k]);
        }
    }
    (lp, ix)
}

#[test]
fn genesis_gradients_match_finite_differences() {
    let dir = std::env::temp_dir().join(format!("genesis_grad_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = write_model(&dir);
    // GENESIS_TINY_OUT=PATH keeps the tiny model for a CLI smoke run.
    if let Ok(out) = std::env::var("GENESIS_TINY_OUT") {
        std::fs::copy(&path, out).unwrap();
    }
    let model = Arc::new(CmfModel::open(&path).unwrap());
    let mut st = Student::new_virtual(&model, GenesisHyper::default()).unwrap();
    let b = 2;
    let ids: Vec<u32> = synth(b * SEQ, 99, 1.0)
        .iter()
        .map(|v| (((v + 0.5) * VOCAB as f32) as u32).min(VOCAB as u32 - 1))
        .collect();
    let (lp, ix) = teacher(b);
    let l0 = st.loss_and_grads(&ids, b, SEQ, &lp, &ix, K).unwrap();
    assert!(l0 > 0.0, "KL {l0}");
    // the gradients to check: every row of a few linears, every norm channel of two norms
    let mut cand: Vec<(u8, usize, usize, f64)> = Vec::new();
    for i in 0..st.n_lins() {
        for j in 0..st.lin_rows(i) {
            cand.push((0, i, j, st.grad(0, i, j)));
            cand.push((1, i, j, st.grad(1, i, j)));
        }
    }
    for i in 0..st.n_norms() {
        for j in 0..st.norm_len(i) {
            cand.push((2, i, j, st.grad(2, i, j)));
        }
    }
    // per kind: the 6 largest |g| plus every 37th entry
    let mut checks: Vec<(u8, usize, usize, f64)> = Vec::new();
    for kind in 0..3u8 {
        let mut v: Vec<_> = cand.iter().filter(|c| c.0 == kind).cloned().collect();
        v.sort_by(|a, b| b.3.abs().partial_cmp(&a.3.abs()).unwrap());
        checks.extend(v.iter().take(6).cloned());
        checks.extend(v.iter().step_by(37).cloned());
    }
    let eps = 2e-3f32;
    let mut worst = 0f64;
    for &(kind, i, j, g) in &checks {
        st.nudge(kind, i, j, eps).unwrap();
        let lp_ = st.loss_and_grads(&ids, b, SEQ, &lp, &ix, K).unwrap();
        st.nudge(kind, i, j, -2.0 * eps).unwrap();
        let lm = st.loss_and_grads(&ids, b, SEQ, &lp, &ix, K).unwrap();
        st.nudge(kind, i, j, eps).unwrap();
        let fd = (lp_ - lm) / (2.0 * eps as f64);
        let err = (fd - g).abs() / (g.abs().max(fd.abs()).max(1e-4));
        if err > worst {
            worst = err;
        }
        assert!(
            err < 3e-2 || (fd - g).abs() < 2e-5,
            "kind {kind} tensor {i} entry {j}: analytic {g:.6e} fd {fd:.6e} (rel {err:.3e})"
        );
    }
    eprintln!(
        "genesis gradcheck: {} entries, worst rel err {worst:.3e}",
        checks.len()
    );
    let _ = std::fs::remove_dir_all(&dir);
}
