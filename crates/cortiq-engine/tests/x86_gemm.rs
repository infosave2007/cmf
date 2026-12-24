//! Paired in-process A/B of the blocked 2×4 x86 prefill GEMM against
//! the per-row path — same tensor, same activations, alternating env
//! toggle, min-of timing (shared-vCPU hosts jitter ±60% across
//! processes; a paired micro inside one process still ranks the two).
#![cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]

use cortiq_core::quant::f32_to_f16;
use cortiq_core::*;

/// Every `matmat` below runs inside `gpu::cpu_scope`. Built with the
/// `gpu` feature — which the CLI turns on by default, so a workspace test
/// run gets it — the dispatcher probes device against host and hands some
/// calls to the GPU. Two calls meant to differ only in CPU blocking then
/// landed on different processors, and the comparison measured int8
/// activations against the device's f32: 0.0055, reported as a kernel
/// mismatch. Standalone (`-p cortiq-engine --test x86_gemm`) the feature
/// is off and the tests passed, which is why this hid.
/// The switch these tests flip is process-global, so they take turns.
/// Poisoning is ignored deliberately: one test failing its assertion must
/// not turn the other three into a second, misleading failure.
static GEMM_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn blocked_vs_per_row() {
    let _serial = GEMM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // On Apple silicon the AMX/Accelerate GEMM would intercept this
    // shape — force the portable SDOT batch path (the mobile prefill).
    unsafe { std::env::set_var("CMF_ACCEL", "0") };
    let (rows, cols, b) = (4864usize, 896usize, 256usize);
    let mut payload = vec![0u8; rows * cols + rows * 2];
    for (i, byte) in payload[..rows * cols].iter_mut().enumerate() {
        *byte = ((i * 37 + 11) % 251) as u8;
    }
    for r in 0..rows {
        let sc = f32_to_f16(0.01).to_le_bytes();
        payload[rows * cols + r * 2..rows * cols + r * 2 + 2].copy_from_slice(&sc);
    }
    let arch = ModelArch {
        arch_name: "tiny".into(),
        hidden_size: cols,
        intermediate_size: cols * 2,
        num_layers: 1,
        num_attention_heads: 2,
        num_kv_heads: 1,
        head_dim: 4,
        vocab_size: rows,
        layer_types: vec![LayerType::FullAttention],
        rms_norm_eps: 1e-6,
        norm_style: NormStyle::Qwen,
        rope_theta: 1e4,
        tie_word_embeddings: false,
        partial_rotary_factor: 1.0,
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
        max_position_embeddings: 8,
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
        no_rope_layers: None,
        attention_sink: false,
        num_loops: 1,
        kda_gate_lower_bound: None,
        g3n: None,
        rope_freq_factors: None,
        logit_multiplier: None,
        loop_final_norm: false,
        prism_hadamard: None,
        kv_heads_per_layer: None,
        v_head_dim: None,
    };
    let header = CmfHeader {
        format: "cmf".into(),
        version: CMF_VERSION,
        arch,
        quant_type: QuantType::Q8Row,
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
    let spec = TensorSpec {
        name: "w".into(),
        dtype: TensorDtype::Q8Row,
        shape: vec![rows, cols],
        data: payload,
    };
    let dir = std::env::temp_dir().join(format!("cmf-x86mm-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m.cmf");
    CmfModel::write(&path, &header, &[spec], None, None).unwrap();
    let model = std::sync::Arc::new(CmfModel::open(&path).unwrap());
    let idx = model.tensor_index("w").unwrap();
    let rs = vec![0.01f32; rows];
    let x: Vec<f32> = (0..b * cols)
        .map(|i| ((i * 13 + 7) % 97) as f32 / 97.0 - 0.5)
        .collect();
    let qt = cortiq_engine::qtensor::QTensor::Mapped {
        model: model.clone(),
        idx,
        dtype: TensorDtype::Q8Row,
        rows,
        cols,
        row_scale: rs,
        col_field: Vec::new(),
        vbit_offsets: Vec::new(),
        repack: Vec::new(),
    };
    let mut y_a = vec![0f32; b * rows];
    let mut y_b = vec![0f32; b * rows];

    // Parity first.
    cortiq_engine::qtensor::set_blocked_override(Some(true));
    cortiq_engine::gpu::cpu_scope(|| qt.matmat(&x, b, &mut y_a, None));
    cortiq_engine::qtensor::set_blocked_override(Some(false));
    cortiq_engine::gpu::cpu_scope(|| qt.matmat(&x, b, &mut y_b, None));
    let max_d = y_a
        .iter()
        .zip(&y_b)
        .map(|(p, q)| (p - q).abs())
        .fold(0.0f32, f32::max);
    assert!(max_d < 1e-3, "blocked ≠ per-row: max|Δ| = {max_d}");

    // Paired timing, min-of interleaved rounds.
    let (mut t_blk, mut t_row) = (f64::MAX, f64::MAX);
    for _ in 0..6 {
        cortiq_engine::qtensor::set_blocked_override(Some(true));
        let t0 = std::time::Instant::now();
        cortiq_engine::gpu::cpu_scope(|| qt.matmat(&x, b, &mut y_a, None));
        t_blk = t_blk.min(t0.elapsed().as_secs_f64() * 1000.0);
        cortiq_engine::qtensor::set_blocked_override(Some(false));
        let t1 = std::time::Instant::now();
        cortiq_engine::gpu::cpu_scope(|| qt.matmat(&x, b, &mut y_b, None));
        t_row = t_row.min(t1.elapsed().as_secs_f64() * 1000.0);
    }
    let gflop = 2.0 * (b * rows * cols) as f64 / 1e9;
    println!(
        "x86 q8 matmat {rows}x{cols} b={b}: blocked {t_blk:.1} ms ({:.0} GF/s) | per-row {t_row:.1} ms ({:.0} GF/s)",
        gflop / t_blk * 1e3,
        gflop / t_row * 1e3
    );
    std::fs::remove_dir_all(&dir).ok();
    cortiq_engine::qtensor::set_blocked_override(None);
}

/// Paired A/B for the q1 leg (1-bit-trained models on x86 finally get
/// SIMD: the sign bits expand to a byte mask once per group and serve
/// four activation streams; per-row scalar was bit-by-bit).
#[test]
#[cfg(target_arch = "x86_64")]
fn q1_blocked_vs_per_row() {
    let _serial = GEMM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (rows, cols, b) = (4864usize, 896usize, 256usize);
    let gpr = cols / 32;
    // 6B tiles: [f16 scale][4B sign bits].
    let mut payload = vec![0u8; rows * gpr * 6];
    for g in 0..rows * gpr {
        payload[g * 6..g * 6 + 2].copy_from_slice(&f32_to_f16(0.02).to_le_bytes());
        for k in 0..4 {
            payload[g * 6 + 2 + k] = ((g * 37 + k * 97 + 13) % 251) as u8;
        }
    }
    let arch = ModelArch {
        arch_name: "tiny".into(),
        hidden_size: cols,
        intermediate_size: cols * 2,
        num_layers: 1,
        num_attention_heads: 2,
        num_kv_heads: 1,
        head_dim: 4,
        vocab_size: rows,
        layer_types: vec![LayerType::FullAttention],
        rms_norm_eps: 1e-6,
        norm_style: NormStyle::Qwen,
        rope_theta: 1e4,
        tie_word_embeddings: false,
        partial_rotary_factor: 1.0,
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
        max_position_embeddings: 8,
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
        no_rope_layers: None,
        attention_sink: false,
        num_loops: 1,
        kda_gate_lower_bound: None,
        g3n: None,
        rope_freq_factors: None,
        logit_multiplier: None,
        loop_final_norm: false,
        prism_hadamard: None,
        kv_heads_per_layer: None,
        v_head_dim: None,
    };
    let header = CmfHeader {
        format: "cmf".into(),
        version: CMF_VERSION,
        arch,
        quant_type: QuantType::Q8Row,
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
    let spec = TensorSpec {
        name: "w".into(),
        dtype: TensorDtype::Q1,
        shape: vec![rows, cols],
        data: payload,
    };
    let dir = std::env::temp_dir().join(format!("cmf-x86q1-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m.cmf");
    CmfModel::write(&path, &header, &[spec], None, None).unwrap();
    let model = std::sync::Arc::new(CmfModel::open(&path).unwrap());
    let idx = model.tensor_index("w").unwrap();
    let x: Vec<f32> = (0..b * cols)
        .map(|i| ((i * 13 + 7) % 97) as f32 / 97.0 - 0.5)
        .collect();
    let qt = cortiq_engine::qtensor::QTensor::Mapped {
        model: model.clone(),
        idx,
        dtype: TensorDtype::Q1,
        rows,
        cols,
        row_scale: Vec::new(),
        col_field: Vec::new(),
        vbit_offsets: Vec::new(),
        repack: Vec::new(),
    };
    let mut y_a = vec![0f32; b * rows];
    let mut y_b = vec![0f32; b * rows];
    cortiq_engine::qtensor::set_blocked_override(Some(true));
    cortiq_engine::gpu::cpu_scope(|| qt.matmat(&x, b, &mut y_a, None));
    cortiq_engine::qtensor::set_blocked_override(Some(false));
    cortiq_engine::gpu::cpu_scope(|| qt.matmat(&x, b, &mut y_b, None));
    cortiq_engine::qtensor::set_blocked_override(None);
    let max_d = y_a
        .iter()
        .zip(&y_b)
        .map(|(p, q)| (p - q).abs())
        .fold(0.0f32, f32::max);
    assert!(max_d < 1e-3, "q1 blocked ≠ per-row: max|Δ| = {max_d}");
    let (mut t_blk, mut t_row) = (f64::MAX, f64::MAX);
    for _ in 0..6 {
        cortiq_engine::qtensor::set_blocked_override(Some(true));
        let t0 = std::time::Instant::now();
        cortiq_engine::gpu::cpu_scope(|| qt.matmat(&x, b, &mut y_a, None));
        t_blk = t_blk.min(t0.elapsed().as_secs_f64() * 1000.0);
        cortiq_engine::qtensor::set_blocked_override(Some(false));
        let t1 = std::time::Instant::now();
        cortiq_engine::gpu::cpu_scope(|| qt.matmat(&x, b, &mut y_b, None));
        t_row = t_row.min(t1.elapsed().as_secs_f64() * 1000.0);
    }
    cortiq_engine::qtensor::set_blocked_override(None);
    let gflop = 2.0 * (b * rows * cols) as f64 / 1e9;
    println!(
        "x86 q1 matmat {rows}x{cols} b={b}: blocked {t_blk:.1} ms ({:.0} GF/s) | per-row-avx2 {t_row:.1} ms ({:.0} GF/s)",
        gflop / t_blk * 1e3,
        gflop / t_row * 1e3
    );
    std::fs::remove_dir_all(&dir).ok();
    cortiq_engine::qtensor::set_blocked_override(None);
}

/// Paired A/B for the q4_block leg (the current q4 default): the row is
/// unpacked once already; blocking removes the per-activation reload
/// and reduce rounds.
#[test]
#[cfg(target_arch = "x86_64")]
fn q4b_blocked_vs_per_row() {
    let _serial = GEMM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (rows, cols, b) = (4864usize, 896usize, 256usize);
    let gpr = cols / 32;
    let groups = rows * gpr;
    // Split layout: packed nibbles first (16B per group), then f16 scales.
    let mut payload = vec![0u8; groups * 16 + groups * 2];
    for g in 0..groups {
        for k in 0..16 {
            payload[g * 16 + k] = ((g * 13 + k * 29 + 5) % 251) as u8;
        }
        payload[groups * 16 + g * 2..groups * 16 + g * 2 + 2]
            .copy_from_slice(&f32_to_f16(0.02).to_le_bytes());
    }
    let arch = ModelArch {
        arch_name: "tiny".into(),
        hidden_size: cols,
        intermediate_size: cols * 2,
        num_layers: 1,
        num_attention_heads: 2,
        num_kv_heads: 1,
        head_dim: 4,
        vocab_size: rows,
        layer_types: vec![LayerType::FullAttention],
        rms_norm_eps: 1e-6,
        norm_style: NormStyle::Qwen,
        rope_theta: 1e4,
        tie_word_embeddings: false,
        partial_rotary_factor: 1.0,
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
        max_position_embeddings: 8,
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
        no_rope_layers: None,
        attention_sink: false,
        num_loops: 1,
        kda_gate_lower_bound: None,
        g3n: None,
        rope_freq_factors: None,
        logit_multiplier: None,
        loop_final_norm: false,
        prism_hadamard: None,
        kv_heads_per_layer: None,
        v_head_dim: None,
    };
    let header = CmfHeader {
        format: "cmf".into(),
        version: CMF_VERSION,
        arch,
        quant_type: QuantType::Q4Block,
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
    let spec = TensorSpec {
        name: "w".into(),
        dtype: TensorDtype::Q4Block,
        shape: vec![rows, cols],
        data: payload,
    };
    let dir = std::env::temp_dir().join(format!("cmf-x86q4b-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m.cmf");
    CmfModel::write(&path, &header, &[spec], None, None).unwrap();
    let model = std::sync::Arc::new(CmfModel::open(&path).unwrap());
    let idx = model.tensor_index("w").unwrap();
    let x: Vec<f32> = (0..b * cols)
        .map(|i| ((i * 13 + 7) % 97) as f32 / 97.0 - 0.5)
        .collect();
    let qt = cortiq_engine::qtensor::QTensor::Mapped {
        model: model.clone(),
        idx,
        dtype: TensorDtype::Q4Block,
        rows,
        cols,
        row_scale: Vec::new(),
        col_field: Vec::new(),
        vbit_offsets: Vec::new(),
        repack: Vec::new(),
    };
    let mut y_a = vec![0f32; b * rows];
    let mut y_b = vec![0f32; b * rows];
    cortiq_engine::qtensor::set_blocked_override(Some(true));
    cortiq_engine::gpu::cpu_scope(|| qt.matmat(&x, b, &mut y_a, None));
    cortiq_engine::qtensor::set_blocked_override(Some(false));
    cortiq_engine::gpu::cpu_scope(|| qt.matmat(&x, b, &mut y_b, None));
    let max_d = y_a
        .iter()
        .zip(&y_b)
        .map(|(p, q)| (p - q).abs())
        .fold(0.0f32, f32::max);
    assert!(max_d < 1e-3, "q4b blocked ≠ per-row: max|Δ| = {max_d}");
    let (mut t_blk, mut t_row) = (f64::MAX, f64::MAX);
    for _ in 0..6 {
        cortiq_engine::qtensor::set_blocked_override(Some(true));
        let t0 = std::time::Instant::now();
        cortiq_engine::gpu::cpu_scope(|| qt.matmat(&x, b, &mut y_a, None));
        t_blk = t_blk.min(t0.elapsed().as_secs_f64() * 1000.0);
        cortiq_engine::qtensor::set_blocked_override(Some(false));
        let t1 = std::time::Instant::now();
        cortiq_engine::gpu::cpu_scope(|| qt.matmat(&x, b, &mut y_b, None));
        t_row = t_row.min(t1.elapsed().as_secs_f64() * 1000.0);
    }
    let gflop = 2.0 * (b * rows * cols) as f64 / 1e9;
    println!(
        "x86 q4b matmat {rows}x{cols} b={b}: blocked {t_blk:.1} ms ({:.0} GF/s) | per-row {t_row:.1} ms ({:.0} GF/s)",
        gflop / t_blk * 1e3,
        gflop / t_row * 1e3
    );
    std::fs::remove_dir_all(&dir).ok();
    cortiq_engine::qtensor::set_blocked_override(None);
}

/// Same paired A/B for the q4_tiled leg (unpack reuse across four
/// activation streams). Cross-arch since the ARM 1×4 SDOT twin: on
/// aarch64 the blocked leg goes through `dot_q4t_row_1x4_sdot`.
#[test]
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn q4t_blocked_vs_per_row() {
    let _serial = GEMM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // This compares two CPU implementations, and the blocked one hands a big
    // enough matmat to the device when a backend is selected. Then it is CPU
    // against GPU — a different contract, off by the 5e-3 that summation
    // order costs — and the test says "blocked != per-row", which is not what
    // went wrong. Refuse to answer a question the environment has changed.
    if std::env::var("CMF_GPU").is_ok_and(|v| v != "0" && v != "off") {
        eprintln!("CMF_GPU is set — a CPU↔CPU comparison is impossible, skipped");
        return;
    }
    let (rows, cols, b) = (4864usize, 896usize, 256usize);
    let gpr = cols / 32;
    // 18B tiles: [f16 scale][16B nibbles].
    let mut payload = vec![0u8; rows * gpr * 18];
    for r in 0..rows {
        for g in 0..gpr {
            let t = (r * gpr + g) * 18;
            payload[t..t + 2].copy_from_slice(&f32_to_f16(0.02).to_le_bytes());
            for k in 0..16 {
                payload[t + 2 + k] = ((r * 31 + g * 7 + k * 13) % 251) as u8;
            }
        }
    }
    let arch = ModelArch {
        arch_name: "tiny".into(),
        hidden_size: cols,
        intermediate_size: cols * 2,
        num_layers: 1,
        num_attention_heads: 2,
        num_kv_heads: 1,
        head_dim: 4,
        vocab_size: rows,
        layer_types: vec![LayerType::FullAttention],
        rms_norm_eps: 1e-6,
        norm_style: NormStyle::Qwen,
        rope_theta: 1e4,
        tie_word_embeddings: false,
        partial_rotary_factor: 1.0,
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
        max_position_embeddings: 8,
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
        no_rope_layers: None,
        attention_sink: false,
        num_loops: 1,
        kda_gate_lower_bound: None,
        g3n: None,
        rope_freq_factors: None,
        logit_multiplier: None,
        loop_final_norm: false,
        prism_hadamard: None,
        kv_heads_per_layer: None,
        v_head_dim: None,
    };
    let header = CmfHeader {
        format: "cmf".into(),
        version: CMF_VERSION,
        arch,
        quant_type: QuantType::Q4Block,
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
    let spec = TensorSpec {
        name: "w".into(),
        dtype: TensorDtype::Q4Tiled,
        shape: vec![rows, cols],
        data: payload,
    };
    let dir = std::env::temp_dir().join(format!("cmf-x86q4t-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m.cmf");
    CmfModel::write(&path, &header, &[spec], None, None).unwrap();
    let model = std::sync::Arc::new(CmfModel::open(&path).unwrap());
    let idx = model.tensor_index("w").unwrap();
    let x: Vec<f32> = (0..b * cols)
        .map(|i| ((i * 13 + 7) % 97) as f32 / 97.0 - 0.5)
        .collect();
    let qt = cortiq_engine::qtensor::QTensor::Mapped {
        model: model.clone(),
        idx,
        dtype: TensorDtype::Q4Tiled,
        rows,
        cols,
        row_scale: Vec::new(),
        col_field: Vec::new(),
        vbit_offsets: Vec::new(),
        repack: Vec::new(),
    };
    let mut y_a = vec![0f32; b * rows];
    let mut y_b = vec![0f32; b * rows];
    cortiq_engine::qtensor::set_blocked_override(Some(true));
    cortiq_engine::gpu::cpu_scope(|| qt.matmat(&x, b, &mut y_a, None));
    cortiq_engine::qtensor::set_blocked_override(Some(false));
    cortiq_engine::gpu::cpu_scope(|| qt.matmat(&x, b, &mut y_b, None));
    let max_d = y_a
        .iter()
        .zip(&y_b)
        .map(|(p, q)| (p - q).abs())
        .fold(0.0f32, f32::max);
    assert!(max_d < 1e-3, "q4t blocked ≠ per-row: max|Δ| = {max_d}");
    let (mut t_blk, mut t_row) = (f64::MAX, f64::MAX);
    for _ in 0..6 {
        cortiq_engine::qtensor::set_blocked_override(Some(true));
        let t0 = std::time::Instant::now();
        cortiq_engine::gpu::cpu_scope(|| qt.matmat(&x, b, &mut y_a, None));
        t_blk = t_blk.min(t0.elapsed().as_secs_f64() * 1000.0);
        cortiq_engine::qtensor::set_blocked_override(Some(false));
        let t1 = std::time::Instant::now();
        cortiq_engine::gpu::cpu_scope(|| qt.matmat(&x, b, &mut y_b, None));
        t_row = t_row.min(t1.elapsed().as_secs_f64() * 1000.0);
    }
    let gflop = 2.0 * (b * rows * cols) as f64 / 1e9;
    println!(
        "x86 q4t matmat {rows}x{cols} b={b}: blocked {t_blk:.1} ms ({:.0} GF/s) | per-row {t_row:.1} ms ({:.0} GF/s)",
        gflop / t_blk * 1e3,
        gflop / t_row * 1e3
    );
    std::fs::remove_dir_all(&dir).ok();
    cortiq_engine::qtensor::set_blocked_override(None);
}

/// Fused q4t FFN mid (`matvec_silu_mul`) == composed
/// silu(gate·x)·(up·x) through the same single-matvec kernels — plus a
/// paired speed A/B (one row pass + no intermediate buffers vs two
/// matvecs + a silu pass).
#[test]
fn q4t_silu_mul_fused_matches_composed() {
    let (inter, cols) = (4864usize, 896usize);
    let gpr = cols / 32;
    let mk_payload = |seed: usize| -> Vec<u8> {
        let mut p = vec![0u8; inter * gpr * 18];
        for r in 0..inter {
            for g in 0..gpr {
                let t = (r * gpr + g) * 18;
                p[t..t + 2].copy_from_slice(&f32_to_f16(0.02).to_le_bytes());
                for k in 0..16 {
                    p[t + 2 + k] = ((r * 31 + g * 7 + k * 13 + seed) % 251) as u8;
                }
            }
        }
        p
    };
    let arch = ModelArch {
        arch_name: "tiny".into(),
        hidden_size: cols,
        intermediate_size: inter,
        num_layers: 1,
        num_attention_heads: 2,
        num_kv_heads: 1,
        head_dim: 4,
        vocab_size: inter,
        layer_types: vec![LayerType::FullAttention],
        rms_norm_eps: 1e-6,
        norm_style: NormStyle::Qwen,
        rope_theta: 1e4,
        tie_word_embeddings: false,
        partial_rotary_factor: 1.0,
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
        max_position_embeddings: 8,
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
        no_rope_layers: None,
        attention_sink: false,
        num_loops: 1,
        kda_gate_lower_bound: None,
        g3n: None,
        rope_freq_factors: None,
        logit_multiplier: None,
        loop_final_norm: false,
        prism_hadamard: None,
        kv_heads_per_layer: None,
        v_head_dim: None,
    };
    let header = CmfHeader {
        format: "cmf".into(),
        version: CMF_VERSION,
        arch,
        quant_type: QuantType::Q4Block,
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
    let specs = [
        TensorSpec {
            name: "g".into(),
            dtype: TensorDtype::Q4Tiled,
            shape: vec![inter, cols],
            data: mk_payload(0),
        },
        TensorSpec {
            name: "u".into(),
            dtype: TensorDtype::Q4Tiled,
            shape: vec![inter, cols],
            data: mk_payload(97),
        },
    ];
    let dir = std::env::temp_dir().join(format!("cmf-q4tsilu-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m.cmf");
    CmfModel::write(&path, &header, &specs, None, None).unwrap();
    let model = std::sync::Arc::new(CmfModel::open(&path).unwrap());
    let wrap = |name: &str| cortiq_engine::qtensor::QTensor::Mapped {
        model: model.clone(),
        idx: model.tensor_index(name).unwrap(),
        dtype: TensorDtype::Q4Tiled,
        rows: inter,
        cols,
        row_scale: Vec::new(),
        col_field: Vec::new(),
        vbit_offsets: Vec::new(),
        repack: Vec::new(),
    };
    let (gate, up) = (wrap("g"), wrap("u"));
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i * 13 + 7) % 97) as f32 / 97.0 - 0.5)
        .collect();
    let mut fused = vec![0f32; inter];
    if !cortiq_engine::qtensor::QTensor::matvec_silu_mul(&gate, &up, &x, &mut fused, None) {
        eprintln!("q4t silu fusion skipped: no A8W8 SIMD on this arch");
        return;
    }
    let (mut gv, mut uv) = (vec![0f32; inter], vec![0f32; inter]);
    gate.matvec(&x, &mut gv, None);
    up.matvec(&x, &mut uv, None);
    let composed: Vec<f32> = gv
        .iter()
        .zip(&uv)
        .map(|(&g, &u)| cortiq_engine::inference::silu(g) * u)
        .collect();
    assert_eq!(fused, composed, "fused q4t silu·mul ≠ composed");
    let (mut t_f, mut t_c) = (f64::MAX, f64::MAX);
    for _ in 0..6 {
        let t0 = std::time::Instant::now();
        let _ = cortiq_engine::qtensor::QTensor::matvec_silu_mul(&gate, &up, &x, &mut fused, None);
        t_f = t_f.min(t0.elapsed().as_secs_f64() * 1000.0);
        let t1 = std::time::Instant::now();
        gate.matvec(&x, &mut gv, None);
        up.matvec(&x, &mut uv, None);
        for i in 0..inter {
            fused[i] = gv[i] / (1.0 + (-gv[i]).exp()) * uv[i];
        }
        t_c = t_c.min(t1.elapsed().as_secs_f64() * 1000.0);
    }
    println!("q4t silu fusion {inter}x{cols}: fused {t_f:.2} ms | composed {t_c:.2} ms");
    std::fs::remove_dir_all(&dir).ok();
}
