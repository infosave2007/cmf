//! Stage-1 tests: envelope roundtrip, strict validation, hash64
//! cross-vectors, canonical quant layouts, bitwise mask diff.

use cortiq_core::format::{
    CmfStreamWriter, build_sparse_index, decode_sparse_index, encode_sparse_index,
};
use cortiq_core::mask::zero_tail_bits;
use cortiq_core::quant::{GROUP_SIZE, dequant_q4_block, dequant_q8_row, f16_to_f32, f32_to_f16};
use cortiq_core::{
    CMF_VERSION, CmfError, CmfHeader, CmfModel, LayerType, LinearCoreConfig, MaskCatalog,
    MaskPriority, ModelArch, NormStyle, Quality, QuantType, TaskMask, TensorDtype, TensorSpec,
    hash64,
};

// ───────────────────────── helpers ─────────────────────────

fn tiny_arch() -> ModelArch {
    ModelArch {
        arch_name: "tiny-test".into(),
        hidden_size: 8,
        intermediate_size: 16,
        num_layers: 2,
        num_attention_heads: 2,
        num_kv_heads: 1,
        head_dim: 4,
        vocab_size: 10,
        layer_types: vec![LayerType::FullAttention; 2],
        rms_norm_eps: 1e-6,
        norm_style: NormStyle::Qwen,
        rope_theta: 10_000.0,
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
        max_position_embeddings: 64,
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
        no_rope_layers: None,
        attention_sink: false,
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

fn tiny_header() -> CmfHeader {
    CmfHeader {
        format: "cmf".into(),
        version: CMF_VERSION,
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
        arch: tiny_arch(),
        quant_type: QuantType::F32,
        provenance: None,
    }
}

#[test]
fn linear_core_metadata_is_validated_and_identity_is_canonical() {
    let mut arch = tiny_arch();
    arch.layer_types = vec![LayerType::LinearAttention; 2];
    arch.linear_core = Some(LinearCoreConfig {
        kind: "vmf_phase_delta_v1".into(),
        num_heads: 2,
        nphase: Some(2),
        value_head_dim: 4,
        phase_delta_layers: Some(vec![1, 0]),
    });
    arch.linear_num_key_heads = Some(2);
    arch.linear_num_value_heads = Some(2);
    arch.linear_key_head_dim = Some(2);
    arch.linear_value_head_dim = Some(4);
    arch.linear_conv_kernel_dim = Some(2);
    arch.validate_linear_core_metadata().unwrap();
    assert_eq!(
        arch.linear_core_identity().unwrap()["phase_delta_layers"],
        serde_json::json!([0, 1])
    );

    arch.linear_core.as_mut().unwrap().phase_delta_layers = Some(vec![0, 0]);
    assert!(arch.validate_linear_core_metadata().is_err());
    arch.linear_core.as_mut().unwrap().phase_delta_layers = Some(vec![0]);
    arch.layer_types[0] = LayerType::FullAttention;
    assert!(arch.validate_linear_core_metadata().is_err());

    arch.linear_core = Some(LinearCoreConfig {
        kind: "vmf_phase".into(),
        num_heads: 2,
        nphase: Some(2),
        value_head_dim: 4,
        phase_delta_layers: Some(vec![1]),
    });
    assert!(arch.validate_linear_core_metadata().is_err());
}

/// Block diffusion (Clover) changes how the file generates, so the record
/// travels with `BLOCK_DIFFUSION` (bit 15): a reader without it refuses the
/// file instead of decoding it causally, and record and bit must agree.
#[test]
fn block_diffusion_record_travels_with_its_feature_bit() {
    use cortiq_core::format::features;
    use cortiq_core::BlockDiffusionConfig;

    let bd = BlockDiffusionConfig {
        mask_token_id: 151_669,
        coreset_enabled: true,
        coreset_top_p: 0.9,
        presence_penalty: 0.9,
        repetition_penalty: 1.05,
        length_penalty: 10.0,
        length_penalty_start: 8192,
        length_penalty_window: 8192,
        think_end_bias: 10.0,
        think_end_start: 4096,
        think_end_window: 4096,
        think_end_token_id: Some(248_069),
        stop_token_ids: vec![248_044, 248_046],
        ..BlockDiffusionConfig::default()
    };
    let dir = tempdir();
    let path = dir.join("clover.cmf");
    let mut header = tiny_header();
    header.arch.block_diffusion = Some(bd.clone());
    let arch = header.arch.clone();
    let embed: Vec<f32> = (0..arch.vocab_size * arch.hidden_size)
        .map(|i| (i as f32 * 0.07).cos())
        .collect();
    let tensors = vec![TensorSpec {
        name: "model.embed_tokens.weight".into(),
        dtype: TensorDtype::F32,
        shape: vec![arch.vocab_size, arch.hidden_size],
        data: embed.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }];
    CmfModel::write(&path, &header, &tensors, None, None).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let required = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    assert_eq!(features::BLOCK_DIFFUSION, 1 << 15);
    assert_ne!(required & features::BLOCK_DIFFUSION, 0, "BLOCK_DIFFUSION bit not set");
    assert_eq!(CmfModel::open(&path).unwrap().arch().block_diffusion, Some(bd));
    // A reader that predates the bit refuses the file.
    let without = features::SUPPORTED & !features::BLOCK_DIFFUSION;
    match cortiq_core::format::check_required_features(required, without) {
        Err(CmfError::UnsupportedFeature(u)) => assert_eq!(u, features::BLOCK_DIFFUSION),
        other => panic!("a reader without BLOCK_DIFFUSION must refuse, got {other:?}"),
    }
    // Record without the bit → refuse.
    let mut cleared = bytes.clone();
    cleared[12..16].copy_from_slice(&(required & !features::BLOCK_DIFFUSION).to_le_bytes());
    let p2 = dir.join("clover-nobit.cmf");
    std::fs::write(&p2, &cleared).unwrap();
    assert!(matches!(CmfModel::open(&p2), Err(CmfError::Parse(_))));
    // Bit on a plain file → refuse.
    let p3 = dir.join("plain-diffusion-bit.cmf");
    write_tiny_file(&p3);
    let mut plain = std::fs::read(&p3).unwrap();
    let r = u32::from_le_bytes(plain[12..16].try_into().unwrap());
    plain[12..16].copy_from_slice(&(r | features::BLOCK_DIFFUSION).to_le_bytes());
    std::fs::write(&p3, &plain).unwrap();
    assert!(matches!(CmfModel::open(&p3), Err(CmfError::Parse(_))));
}

/// The bounded anchor is an operator record, not a hint: it must be
/// present exactly when a layer is `BoundedAttention`, every field must
/// be executable, its identity is part of the skill-binding identity, and
/// the file carries the `BOUNDED_STATE` bit so a reader that predates it
/// refuses instead of running a growing KV.
#[test]
fn bounded_anchor_contract_validates_and_travels_with_its_feature_bit() {
    use cortiq_core::format::features;
    use cortiq_core::{AnchorCoreConfig, FarFieldConfig};

    let good = || AnchorCoreConfig {
        kind: "swa_sink_v1".into(),
        window: 128,
        sink: 4,
        rope: "relative_in_window".into(),
        sink_scores: "nope".into(),
        train_windows: vec![64, 128],
        group_windows: Vec::new(),
        far: None,
    };

    // A BoundedAttention layer without the record, and the record
    // without a BoundedAttention layer, are both refused.
    let mut arch = tiny_arch();
    arch.layer_types = vec![LayerType::FullAttention, LayerType::BoundedAttention];
    assert!(arch.validate_operator_metadata().is_err());
    let mut lone = tiny_arch();
    lone.anchor_core = Some(good());
    assert!(lone.validate_operator_metadata().is_err());

    arch.anchor_core = Some(good());
    arch.validate_operator_metadata().unwrap();
    let id = arch.linear_core_identity().expect("anchor alone is an identity");
    assert_eq!(id["anchor_core"]["window"], serde_json::json!(128));
    assert!(tiny_arch().linear_core_identity().is_none(), "plain files keep None");

    // Every executable-contract field is checked.
    let cases: Vec<(&str, Box<dyn Fn(&mut AnchorCoreConfig)>)> = vec![
        ("kind", Box::new(|a| a.kind = "nystrom_v9".into())),
        ("window 0", Box::new(|a| a.window = 0)),
        ("sink+window over the ceiling", Box::new(|a| a.window = 65_533)),
        ("v1 with group windows", Box::new(|a| a.group_windows = vec![128, 128])),
        (
            "v2 without group windows",
            Box::new(|a| a.kind = "swa_sink_v2".into()),
        ),
        (
            "v2 group windows length",
            Box::new(|a| {
                a.kind = "swa_sink_v2".into();
                a.group_windows = vec![128, 128]; // the test arch has one KV head
            }),
        ),
        (
            "v2 group window > window",
            Box::new(|a| {
                a.kind = "swa_sink_v2".into();
                a.group_windows = vec![256];
            }),
        ),
        (
            "v2 widest group != window",
            Box::new(|a| {
                a.kind = "swa_sink_v2".into();
                a.group_windows = vec![64];
            }),
        ),
        ("rope", Box::new(|a| a.rope = "absolute".into())),
        ("sink_scores", Box::new(|a| a.sink_scores = "rope".into())),
        ("train_windows 0", Box::new(|a| a.train_windows = vec![0])),
        ("train_windows > window", Box::new(|a| a.train_windows = vec![256])),
        (
            "far m=64",
            Box::new(|a| {
                a.far = Some(FarFieldConfig {
                    m: 64,
                    rect: "aggregate".into(),
                })
            }),
        ),
        (
            "far not executed",
            Box::new(|a| {
                a.far = Some(FarFieldConfig {
                    m: 16,
                    rect: "aggregate".into(),
                })
            }),
        ),
    ];
    // swa_sink_v2: a window per KV group, the widest = the ring
    let mut v2 = arch.clone();
    v2.num_kv_heads = 2;
    {
        let ac = v2.anchor_core.as_mut().unwrap();
        ac.kind = "swa_sink_v2".into();
        ac.window = 2048;
        ac.group_windows = vec![128, 2048];
    }
    v2.validate_operator_metadata().expect("swa_sink_v2 validates");
    assert_eq!(v2.anchor_core.as_ref().unwrap().group_window(0), 128);
    assert_eq!(v2.anchor_core.as_ref().unwrap().group_window(1), 2048);
    let id2 = v2.linear_core_identity().unwrap();
    assert_eq!(id2["anchor_core"]["group_windows"], serde_json::json!([128, 2048]));
    assert!(id["anchor_core"].get("group_windows").is_none(), "v1 identity unchanged");
    for (name, mutate) in cases {
        let mut bad = arch.clone();
        mutate(bad.anchor_core.as_mut().unwrap());
        assert!(
            bad.validate_operator_metadata().is_err(),
            "negative case '{name}' was accepted"
        );
    }
    let mut short = arch.clone();
    short.layer_types.pop();
    assert!(short.validate_operator_metadata().is_err(), "schedule length");

    // An older reader cannot even parse the variant — the loud-refusal
    // mechanism the operator relies on (a renamed variant stands in for
    // "a variant this reader does not know").
    assert!(serde_json::from_str::<LayerType>("\"BoundedAttention\"").is_ok());
    assert!(serde_json::from_str::<LayerType>("\"BoundedAttentionV9\"").is_err());

    // Written file: BOUNDED_STATE (1 << 12) set, round-trips, and the
    // bit/record pair is enforced in both directions on open.
    let dir = tempdir();
    let path = dir.join("bounded.cmf");
    let mut header = tiny_header();
    header.arch = arch.clone();
    let embed: Vec<f32> = (0..arch.vocab_size * arch.hidden_size)
        .map(|i| (i as f32 * 0.11).sin())
        .collect();
    let tensors = vec![TensorSpec {
        name: "model.embed_tokens.weight".into(),
        dtype: TensorDtype::F32,
        shape: vec![arch.vocab_size, arch.hidden_size],
        data: embed.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }];
    CmfModel::write(&path, &header, &tensors, None, None).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let required = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    assert_eq!(features::BOUNDED_STATE, 1 << 12);
    assert_ne!(required & features::BOUNDED_STATE, 0, "BOUNDED_STATE bit not set");
    assert_eq!(
        required & (features::PRISM_HADAMARD | features::PRISM_AFFINE),
        0,
        "a bounded file is not a Prism file"
    );
    // The released 0.8.0 reader (bits 0–2, 5–8, 11: Prism + decision, no
    // Embryo bits) refuses the file on the unknown bit instead of reading
    // it as a Prism file.
    const V080_SUPPORTED: u32 = 0x09e7;
    match cortiq_core::format::check_required_features(required, V080_SUPPORTED) {
        Err(CmfError::UnsupportedFeature(u)) => assert_eq!(u, features::BOUNDED_STATE),
        other => panic!("a 0.8.0 reader must refuse BOUNDED_STATE, got {other:?}"),
    }
    let model = CmfModel::open(&path).unwrap();
    assert_eq!(model.arch().anchor_core, Some(good()));
    assert_eq!(model.arch().layer_types[1], LayerType::BoundedAttention);
    assert!(model.verify().is_empty());

    // Record present, bit cleared → refuse (would run as full-KV on a
    // reader that ignores unknown header fields).
    let mut cleared = bytes.clone();
    cleared[12..16].copy_from_slice(&(required & !features::BOUNDED_STATE).to_le_bytes());
    let p2 = dir.join("bounded-nobit.cmf");
    std::fs::write(&p2, &cleared).unwrap();
    assert!(matches!(CmfModel::open(&p2), Err(CmfError::Parse(_))));

    // Pre-0.8.1 numbering (BOUNDED_STATE on bit 7 = PRISM_HADAMARD today)
    // → refused as a Prism mismatch, with the renumbering named.
    let mut legacy = bytes.clone();
    let old_bits = (required & !features::BOUNDED_STATE) | (1 << 7);
    legacy[12..16].copy_from_slice(&old_bits.to_le_bytes());
    let p_legacy = dir.join("bounded-legacy-bit7.cmf");
    std::fs::write(&p_legacy, &legacy).unwrap();
    match CmfModel::open(&p_legacy) {
        Err(CmfError::Parse(msg)) => assert!(msg.contains("pre-0.8.1"), "{msg}"),
        other => panic!("legacy bit 7 file: expected a Parse refusal, got {other:?}"),
    }
    // …and the in-place migration moves bit 7 back to BOUNDED_STATE.
    assert_eq!(
        CmfModel::migrate_legacy_embryo_bits(&p_legacy, false).unwrap(),
        cortiq_core::format::LegacyBitsMigration::Migrated { from: old_bits, to: required }
    );
    assert_eq!(std::fs::read(&p_legacy).unwrap(), bytes);
    assert_eq!(CmfModel::open(&p_legacy).unwrap().arch().anchor_core, Some(good()));

    // Bit set on a plain file (no record) → refuse.
    let p3 = dir.join("plain-bit.cmf");
    write_tiny_file(&p3);
    let mut plain = std::fs::read(&p3).unwrap();
    let r = u32::from_le_bytes(plain[12..16].try_into().unwrap());
    plain[12..16].copy_from_slice(&(r | features::BOUNDED_STATE).to_le_bytes());
    std::fs::write(&p3, &plain).unwrap();
    assert!(matches!(CmfModel::open(&p3), Err(CmfError::Parse(_))));
}

#[test]
fn bounded_writer_keeps_raw_u8_auxiliary_bytes_and_shape() {
    let dir = std::env::temp_dir().join(format!("cmf-bounded-raw-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("raw.cmf");
    let bytes: Vec<u8> = (0..14).map(|i| (i * 17) as u8).collect();
    let gap = CmfStreamWriter::head_reserve_for(1, 48);
    let mut writer = CmfStreamWriter::new(&path, gap).unwrap();
    writer
        .push_bounded(
            "model.layers.1.engram.embed.scale",
            TensorDtype::U8,
            &[2, 7],
            &bytes,
            3,
        )
        .unwrap();
    writer.finish(&tiny_header(), None, None).unwrap();

    let model = CmfModel::open(&path).unwrap();
    let entry = model.tensor("model.layers.1.engram.embed.scale").unwrap();
    assert_eq!(entry.dtype, TensorDtype::U8);
    assert_eq!(entry.shape, vec![2, 7]);
    assert_eq!(model.tensor_bytes(&entry.name).unwrap(), bytes.as_slice());
    assert_eq!(entry.hash, hash64(&bytes));
    assert!(model.verify().is_empty());
    drop(model);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn kv_geometry_fields_survive_a_file_round_trip() {
    let dir = std::env::temp_dir().join(format!(
        "cmf-kv-geometry-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let bytes = [1u8, 2, 3, 4];
    for (name, kv, vdim) in [
        ("absent.cmf", None, None),
        ("present.cmf", Some(vec![1usize, 2]), Some(3usize)),
    ] {
        let path = dir.join(name);
        let mut header = tiny_header();
        header.arch.kv_heads_per_layer = kv.clone();
        header.arch.v_head_dim = vdim;
        let gap = CmfStreamWriter::head_reserve_for(1, 48);
        let mut writer = CmfStreamWriter::new(&path, gap).unwrap();
        writer
            .push_bounded("aux.bytes", TensorDtype::U8, &[4], &bytes, 3)
            .unwrap();
        writer.finish(&header, None, None).unwrap();

        let model = CmfModel::open(&path).unwrap();
        assert_eq!(model.arch().kv_heads_per_layer, kv, "{name}");
        assert_eq!(model.arch().v_head_dim, vdim, "{name}");
        assert!(model.verify().is_empty(), "{name}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn checkpoint_mark_orders_payload_and_manifest_before_resume() {
    use std::io::{Read, Seek, SeekFrom};

    let dir =
        std::env::temp_dir().join(format!("cmf-checkpoint-order-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("checkpoint.cmf");
    let manifest = dir.join("checkpoint.cmf.manifest");
    let bytes = [0x31u8, 0x42, 0x53, 0x64];
    let gap = CmfStreamWriter::head_reserve_for(1, 48);
    let mut writer = CmfStreamWriter::new(&path, gap)
        .unwrap()
        .with_manifest(&manifest)
        .unwrap();
    writer
        .push_bounded("checkpoint.weight", TensorDtype::U8, &[4], &bytes, 2)
        .unwrap();
    writer.mark("source-00001.safetensors").unwrap();
    drop(writer);

    let mark_text = std::fs::read_to_string(&manifest).unwrap();
    assert!(mark_text.contains("source-00001.safetensors"));
    let mut file = std::fs::File::open(&path).unwrap();
    file.seek(SeekFrom::Start(gap)).unwrap();
    let mut payload = [0u8; 4];
    file.read_exact(&mut payload).unwrap();
    assert_eq!(payload, bytes, "payload must precede the durable mark");
    drop(file);

    let (writer, state) = CmfStreamWriter::resume(&path, &manifest).unwrap();
    assert_eq!(state.marks, vec!["source-00001.safetensors"]);
    writer.finish(&tiny_header(), None, None).unwrap();
    let model = CmfModel::open(&path).unwrap();
    assert!(model.verify().is_empty(), "CMF verify: {:?}", model.verify());
    assert_eq!(model.tensor_bytes("checkpoint.weight").unwrap(), &bytes);
    drop(model);
    std::fs::remove_dir_all(dir).unwrap();
}

/// Reference q8_row encoder (canonical layout: quants then row scales).
fn encode_q8_row(vals: &[f32], out_dim: usize, in_dim: usize) -> Vec<u8> {
    assert_eq!(vals.len(), out_dim * in_dim);
    let mut q = Vec::with_capacity(out_dim * in_dim);
    let mut scales = Vec::with_capacity(out_dim * 2);
    for o in 0..out_dim {
        let row = &vals[o * in_dim..(o + 1) * in_dim];
        let absmax = row.iter().fold(0f32, |m, v| m.max(v.abs()));
        let scale = if absmax == 0.0 { 1e-10 } else { absmax / 127.0 };
        for &v in row {
            q.push((v / scale).round().clamp(-128.0, 127.0) as i8 as u8);
        }
        scales.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
    }
    q.extend_from_slice(&scales);
    q
}

/// Reference q4_block encoder.
fn encode_q4_block(vals: &[f32]) -> Vec<u8> {
    let n_groups = vals.len().div_ceil(GROUP_SIZE);
    let mut padded = vals.to_vec();
    padded.resize(n_groups * GROUP_SIZE, 0.0);
    let mut packed = Vec::with_capacity(n_groups * 16);
    let mut scales = Vec::with_capacity(n_groups * 2);
    for g in 0..n_groups {
        let group = &padded[g * GROUP_SIZE..(g + 1) * GROUP_SIZE];
        let absmax = group.iter().fold(0f32, |m, v| m.max(v.abs()));
        let scale = if absmax == 0.0 { 1e-10 } else { absmax / 7.0 };
        for k in 0..16 {
            let q0 = ((group[k * 2] / scale).round().clamp(-8.0, 7.0) as i8 + 8) as u8;
            let q1 = ((group[k * 2 + 1] / scale).round().clamp(-8.0, 7.0) as i8 + 8) as u8;
            packed.push((q0 & 0x0F) | (q1 << 4));
        }
        scales.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
    }
    packed.extend_from_slice(&scales);
    packed
}

fn mask_with_bits(
    task_id: u32,
    name: &str,
    arch: &ModelArch,
    quality: Option<Quality>,
) -> TaskMask {
    let ffn_b = arch.ffn_mask_bytes();
    let head_b = arch.head_mask_bytes();
    // Layer 0: every even neuron active; layer 1: first half active.
    let mut ffn0 = vec![0b0101_0101u8; ffn_b];
    zero_tail_bits(&mut ffn0, arch.intermediate_size);
    let mut ffn1 = vec![0u8; ffn_b];
    for i in 0..arch.intermediate_size / 2 {
        ffn1[i / 8] |= 1 << (i % 8);
    }
    let mut head = vec![0xFFu8; head_b];
    zero_tail_bits(&mut head, arch.num_attention_heads);
    TaskMask {
        task_id,
        name: name.into(),
        description: Some("test".into()),
        sparsity: 0.5,
        quality,
        ffn_masks: vec![ffn0, ffn1],
        head_masks: vec![head.clone(), head],
        layer_gates: vec![true, true],
        expert_masks: Vec::new(),
        parent: None,
        has_hot_pack: false,
        priority: if task_id == 0 {
            MaskPriority::Fallback
        } else {
            MaskPriority::Normal
        },
    }
}

fn write_tiny_file(path: &std::path::Path) -> (Vec<TensorSpec>, MaskCatalog, Vec<u8>) {
    let arch = tiny_arch();
    let embed: Vec<f32> = (0..arch.vocab_size * arch.hidden_size)
        .map(|i| (i as f32 * 0.13).sin())
        .collect();
    let gate: Vec<f32> = (0..arch.intermediate_size * arch.hidden_size)
        .map(|i| (i as f32 * 0.07).cos())
        .collect();
    let norm: Vec<f32> = (0..arch.hidden_size)
        .map(|i| 1.0 + i as f32 * 0.01)
        .collect();

    let tensors = vec![
        TensorSpec {
            name: "model.embed_tokens.weight".into(),
            dtype: TensorDtype::F32,
            shape: vec![arch.vocab_size, arch.hidden_size],
            data: embed.iter().flat_map(|v| v.to_le_bytes()).collect(),
        },
        TensorSpec {
            name: "model.layers.0.mlp.gate_proj.weight".into(),
            dtype: TensorDtype::Q8Row,
            shape: vec![arch.intermediate_size, arch.hidden_size],
            data: encode_q8_row(&gate, arch.intermediate_size, arch.hidden_size),
        },
        TensorSpec {
            name: "model.layers.1.mlp.gate_proj.weight".into(),
            dtype: TensorDtype::Q4Block,
            shape: vec![arch.intermediate_size, arch.hidden_size],
            data: encode_q4_block(&gate),
        },
        TensorSpec {
            name: "model.norm.weight".into(),
            dtype: TensorDtype::F16,
            shape: vec![arch.hidden_size],
            data: norm
                .iter()
                .flat_map(|v| f32_to_f16(*v).to_le_bytes())
                .collect(),
        },
    ];

    let quality = Quality {
        metric: "heldout_ppl_ratio".into(),
        value: 0.97,
        baseline_dense: Some(6.1),
        n_samples: Some(128),
        dataset_sha256: None,
    };
    let catalog = MaskCatalog {
        masks: vec![
            mask_with_bits(0, "general", &tiny_arch(), Some(quality)),
            mask_with_bits(1, "coding", &tiny_arch(), None),
        ],
        default_task: "general".into(),
    };
    let vocab = br#"{"model":{"type":"BPE","vocab":{},"merges":[]}}"#.to_vec();

    CmfModel::write(path, &tiny_header(), &tensors, Some(&catalog), Some(&vocab)).unwrap();
    (tensors, catalog, vocab)
}

// ───────────────────────── hash64 ─────────────────────────

/// Vectors generated by `vmfcore.hash64` (Python/numpy) — bit-for-bit
/// cross-format compatibility contract.
#[test]
fn hash64_matches_vmfcore_reference() {
    assert_eq!(hash64(b""), 0x0);
    assert_eq!(hash64(b"CMF"), 0xb59aa39a074033ec);
    assert_eq!(hash64(b"0123456789abcdef"), 0x30d401310062ea9f);
    let all: Vec<u8> = (0..=255u8).collect();
    assert_eq!(hash64(&all), 0x9955bb876c0706bf);
}

// ───────────────────────── f16 / quant ─────────────────────────

#[test]
fn f16_roundtrip() {
    for v in [0.0f32, 1.0, -1.0, 0.5, 65504.0, 1e-4, -std::f32::consts::PI] {
        let back = f16_to_f32(f32_to_f16(v));
        assert!((back - v).abs() <= v.abs() * 1e-3 + 1e-7, "{v} -> {back}");
    }
}

#[test]
fn q8_row_dequant_accuracy() {
    let vals: Vec<f32> = (0..64).map(|i| (i as f32 * 0.31).sin() * 3.0).collect();
    let bytes = encode_q8_row(&vals, 4, 16);
    let mut out = vec![0f32; 64];
    dequant_q8_row(&bytes, 4, 16, &mut out);
    for (a, b) in vals.iter().zip(&out) {
        assert!((a - b).abs() < 3.0 / 127.0 * 1.5, "{a} vs {b}");
    }
}

#[test]
fn q4_block_dequant_accuracy() {
    // 40 elements: one full group + one padded group.
    let vals: Vec<f32> = (0..40).map(|i| (i as f32 * 0.17).cos() * 2.0).collect();
    let bytes = encode_q4_block(&vals);
    let mut out = vec![0f32; 40];
    dequant_q4_block(&bytes, &mut out);
    for (a, b) in vals.iter().zip(&out) {
        assert!((a - b).abs() < 2.0 / 7.0 * 0.75, "{a} vs {b}");
    }
}

// ───────────────────────── file roundtrip ─────────────────────────

#[test]
fn evict_ranges_is_advisory_only() {
    let dir = tempdir();
    let path = dir.join("tiny.cmf");
    let (tensors, _, _) = write_tiny_file(&path);
    let model = CmfModel::open(&path).unwrap();
    let spec = &tensors[0];
    let e = model.tensor(&spec.name).unwrap();
    let abs = model.entry_abs_offset(e).unwrap();
    let nb = e.nbytes as usize;
    let before = model.tensor_bytes(&spec.name).unwrap().to_vec();
    // The real range, a zero-length one and one past the file: none may
    // panic, and the mapping must read back byte-identical afterwards —
    // DONTNEED drops clean pages only, the next touch re-faults them.
    model.evict_ranges(&[(abs, nb), (abs, 0), (usize::MAX / 2, 4096)]);
    assert_eq!(model.tensor_bytes(&spec.name).unwrap(), &before[..]);
}

#[test]
fn full_file_roundtrip() {
    let dir = tempdir();
    let path = dir.join("tiny.cmf");
    let (tensors, catalog, vocab) = write_tiny_file(&path);

    let model = CmfModel::open(&path).unwrap();

    // Header + arch
    assert_eq!(model.header.version, CMF_VERSION);
    assert_eq!(model.arch().arch_name, "tiny-test");
    assert_eq!(model.arch().norm_style, NormStyle::Qwen);

    // Tensors: names, dtypes, shapes, bytes identical.
    assert_eq!(model.tensors.len(), tensors.len());
    for spec in &tensors {
        let e = model.tensor(&spec.name).expect(&spec.name);
        assert_eq!(e.dtype, spec.dtype);
        assert_eq!(e.shape, spec.shape);
        assert_eq!(model.tensor_bytes(&spec.name).unwrap(), &spec.data[..]);
        assert_eq!(e.off % 64, 0, "tensor offset must be 64-aligned");
    }

    // Hash verification: intact file has zero problems.
    assert!(model.verify().is_empty());

    // Masks: bit-identical, quality contract round-trips.
    assert_eq!(model.masks.masks.len(), 2);
    assert_eq!(model.masks.default_task, "general");
    for (orig, got) in catalog.masks.iter().zip(&model.masks.masks) {
        assert_eq!(orig.name, got.name);
        assert_eq!(orig.ffn_masks, got.ffn_masks);
        assert_eq!(orig.head_masks, got.head_masks);
        assert_eq!(orig.layer_gates, got.layer_gates);
    }
    let q = model.masks.masks[0].quality.as_ref().unwrap();
    assert_eq!(q.metric, "heldout_ppl_ratio");
    assert!(
        model.masks.masks[1].quality.is_none(),
        "unmeasured stays None"
    );

    // Vocab embedded verbatim.
    assert_eq!(model.vocab.as_deref(), Some(&vocab[..]));

    // Sparse index was built and decodes.
    assert!(!model.sparse_index.is_empty());
    let e0 = &model.sparse_index[0];
    assert_eq!(e0.task_id, 0);
    // Layer 0 of "general": even neurons active in all 32-neuron... here
    // intermediate=16 → 1 group, active.
    assert_eq!(e0.active_ffn_groups, vec![0u16]);
    assert_eq!(e0.active_heads, vec![0u8, 1]);

    // total_param_count counts matrices only.
    let expect = (10 * 8 + 16 * 8 + 16 * 8) as u64;
    assert_eq!(model.total_param_count(), expect);
}

/// Large tensors get page-aligned so cold skill/MoE/mask weights don't share a
/// page with the backbone; small tensors stay 64-aligned (no padding bloat).
/// The file must still round-trip and verify, and — since 4096 % 64 == 0 —
/// remain readable by the existing (64-aligned-only) contract.
#[test]
fn large_tensors_are_page_aligned() {
    use cortiq_core::format::{LARGE_TENSOR_ALIGN, LARGE_TENSOR_MIN};
    let dir = tempdir();
    let path = dir.join("align.cmf");
    let (rows, cols) = (512usize, 64usize); // q8_row = 512*64 + 512*2 = 33 792 B > 16 KB
    let vals: Vec<f32> = (0..rows * cols).map(|i| (i as f32 * 0.01).sin()).collect();
    let norm: Vec<f32> = (0..8).map(|i| 1.0 + i as f32).collect();
    let tensors = vec![
        TensorSpec {
            name: "big.weight".into(),
            dtype: TensorDtype::Q8Row,
            shape: vec![rows, cols],
            data: encode_q8_row(&vals, rows, cols),
        },
        TensorSpec {
            name: "small.norm".into(),
            dtype: TensorDtype::F16,
            shape: vec![8],
            data: norm
                .iter()
                .flat_map(|v| f32_to_f16(*v).to_le_bytes())
                .collect(),
        },
    ];
    CmfModel::write(&path, &tiny_header(), &tensors, None, None).unwrap();

    let model = CmfModel::open(&path).unwrap();
    let big = model.tensor("big.weight").unwrap();
    assert!(big.nbytes >= LARGE_TENSOR_MIN);
    assert_eq!(
        big.off % LARGE_TENSOR_ALIGN,
        0,
        "large tensor must be page-aligned (off = {})",
        big.off
    );
    // Every tensor still satisfies the legacy 64-alignment contract.
    for e in &model.tensors {
        assert_eq!(e.off % 64, 0);
    }
    assert_eq!(
        model.tensor_bytes("big.weight").unwrap(),
        &tensors[0].data[..]
    );
    assert!(model.verify().is_empty());
}

// ───────────────────────── strict validation ─────────────────────────

#[test]
fn open_rejects_garbage_and_corruption() {
    let dir = tempdir();

    // Not a CMF file at all.
    let garbage = dir.join("garbage.bin");
    std::fs::write(&garbage, b"not a cmf, definitely not a 27B model").unwrap();
    assert!(matches!(
        CmfModel::open(&garbage),
        Err(CmfError::InvalidMagic) | Err(CmfError::Bounds(_))
    ));

    // Too small.
    let small = dir.join("small.bin");
    std::fs::write(&small, b"CMF\x01").unwrap();
    assert!(matches!(CmfModel::open(&small), Err(CmfError::Bounds(_))));

    // Metadata tamper: flip one header byte inside a JSON string value
    // (keeps JSON valid) — section hashes must catch it (spec §8.1).
    let path = dir.join("tamper.cmf");
    write_tiny_file(&path);
    let mut bytes = std::fs::read(&path).unwrap();
    let hpos = bytes
        .windows(5)
        .position(|w| w == b"\"cmf\"")
        .expect("format field in header JSON");
    bytes[hpos + 2] = b'x'; // "cmf" → "cxf"
    std::fs::write(&path, &bytes).unwrap();
    let tampered = CmfModel::open(&path).unwrap(); // opens (JSON valid)…
    let problems = tampered.verify();
    assert!(
        problems.iter().any(|p| p.contains("section 'header'")),
        "tampered header must fail verify, got: {problems:?}"
    );

    // Valid file, then corrupt version.
    let path = dir.join("v.cmf");
    write_tiny_file(&path);
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[4] = 1; // version = 1
    std::fs::write(&path, &bytes).unwrap();
    assert!(matches!(
        CmfModel::open(&path),
        Err(CmfError::UnsupportedVersion(1))
    ));

    // Unknown required feature bits are refused before any section is
    // read: 1 << 14 is the first unassigned bit (7–8 Prism, 9–10 skills /
    // router v2, 11 decision, 12–13 bounded state / genome), 1 << 31 the
    // far end of the word.
    for unknown_feature in [1u32 << 14, 1u32 << 31] {
        assert_eq!(cortiq_core::format::features::SUPPORTED & unknown_feature, 0);
        let path = dir.join("f.cmf");
        write_tiny_file(&path);
        let mut bytes = std::fs::read(&path).unwrap();
        let required = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        bytes[12..16].copy_from_slice(&(required | unknown_feature).to_le_bytes());
        std::fs::write(&path, &bytes).unwrap();
        assert!(matches!(
            CmfModel::open(&path),
            Err(CmfError::UnsupportedFeature(f)) if f == unknown_feature
        ));
    }

    // A hostile directory count must return an error, never overflow/panic.
    let path = dir.join("dir-overflow.cmf");
    write_tiny_file(&path);
    let mut bytes = std::fs::read(&path).unwrap();
    let dir_off = u64::from_le_bytes(bytes[0x20..0x28].try_into().unwrap()) as usize;
    bytes[dir_off..dir_off + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    std::fs::write(&path, &bytes).unwrap();
    assert!(matches!(CmfModel::open(&path), Err(CmfError::Parse(_))));

    // Truncated data section.
    let path = dir.join("t.cmf");
    write_tiny_file(&path);
    let bytes = std::fs::read(&path).unwrap();
    std::fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
    assert!(matches!(CmfModel::open(&path), Err(CmfError::Bounds(_))));

    // Flipped weight byte → verify() reports the tensor.
    let path = dir.join("h.cmf");
    write_tiny_file(&path);
    let model_ok = CmfModel::open(&path).unwrap();
    assert!(model_ok.verify().is_empty());
    let embed_off = model_ok.tensor("model.embed_tokens.weight").unwrap().off;
    drop(model_ok);
    let mut bytes = std::fs::read(&path).unwrap();
    // data_off is at envelope [0x30..0x38]
    let data_off = u64::from_le_bytes(bytes[0x30..0x38].try_into().unwrap());
    let idx = (data_off + embed_off) as usize;
    bytes[idx] ^= 0xFF;
    std::fs::write(&path, &bytes).unwrap();
    let model_bad = CmfModel::open(&path).unwrap();
    let problems = model_bad.verify();
    assert_eq!(problems.len(), 1);
    assert!(problems[0].contains("embed_tokens"));
}

// ───────────────────────── masks ─────────────────────────

#[test]
fn mask_diff_is_bitwise() {
    let arch = tiny_arch();
    let a = mask_with_bits(0, "a", &arch, None);
    let mut b = a.clone();
    // Same number of active neurons in layer 0, but different bits:
    // shift the even-pattern to odd.
    for byte in &mut b.ffn_masks[0] {
        *byte = 0b1010_1010;
    }
    zero_tail_bits(&mut b.ffn_masks[0], arch.intermediate_size);

    let diff = a.diff(&b);
    assert!(
        diff.changed_layers.contains(&0),
        "equal counts must still diff"
    );
    assert_eq!(diff.neurons_added, 8);
    assert_eq!(diff.neurons_removed, 8);
    assert!(diff.ffn_delta[0].iter().any(|&x| x != 0));

    // Identical masks → empty diff.
    let none = a.diff(&a.clone());
    assert!(none.changed_layers.is_empty());
    assert_eq!(none.neurons_added + none.neurons_removed, 0);
}

#[test]
fn tail_bits_are_zeroed() {
    let mut bits = vec![0xFFu8; 3]; // 24 bits for 18 real
    zero_tail_bits(&mut bits, 18);
    assert_eq!(bits, vec![0xFF, 0xFF, 0b0000_0011]);
}

#[test]
fn sparse_index_encode_decode() {
    let arch = tiny_arch();
    let catalog = MaskCatalog {
        masks: vec![mask_with_bits(0, "general", &arch, None)],
        default_task: "general".into(),
    };
    let idx = build_sparse_index(&catalog, &arch);
    let bytes = encode_sparse_index(&idx);
    let back = decode_sparse_index(&bytes).unwrap();
    assert_eq!(idx, back);
}

// ───────────────────────── defrag (spec §11) ─────────────────────────

/// A physically-defragged file (spec §11, Patent 2 claims 9/10): each
/// layer keeps its OWN reduced FFN neuron count and the masks section is
/// absent. The directory is the size authority, so open() must accept
/// per-layer-different FFN shapes that diverge from the nominal arch
/// scalar — that is exactly what makes pruned neurons "not stored".
#[test]
fn defrag_per_layer_ffn_shapes_roundtrip() {
    let dir = tempdir();
    let path = dir.join("defrag.cmf");
    let arch = tiny_arch(); // hidden=8, nominal intermediate=16
    let hidden = arch.hidden_size;

    // Full FFN triple per layer, q8_row (row-wise → any inter' is legal).
    // Layer 0 keeps 12 neurons, layer 1 keeps 8 — both below the nominal
    // 16 and different from each other.
    let mk_triple = |li: usize, inter: usize| -> Vec<TensorSpec> {
        let gate: Vec<f32> = (0..inter * hidden)
            .map(|i| ((i + li) as f32 * 0.07).cos())
            .collect();
        let up: Vec<f32> = (0..inter * hidden)
            .map(|i| ((i + li) as f32 * 0.05).sin())
            .collect();
        let down: Vec<f32> = (0..hidden * inter)
            .map(|i| ((i + li) as f32 * 0.03).cos())
            .collect();
        vec![
            TensorSpec {
                name: format!("model.layers.{li}.mlp.gate_proj.weight"),
                dtype: TensorDtype::Q8Row,
                shape: vec![inter, hidden],
                data: encode_q8_row(&gate, inter, hidden),
            },
            TensorSpec {
                name: format!("model.layers.{li}.mlp.up_proj.weight"),
                dtype: TensorDtype::Q8Row,
                shape: vec![inter, hidden],
                data: encode_q8_row(&up, inter, hidden),
            },
            TensorSpec {
                name: format!("model.layers.{li}.mlp.down_proj.weight"),
                dtype: TensorDtype::Q8Row,
                shape: vec![hidden, inter],
                data: encode_q8_row(&down, hidden, inter),
            },
        ]
    };
    let mut tensors = mk_triple(0, 12);
    tensors.extend(mk_triple(1, 8));

    // No masks (None) — identity after physical pruning.
    CmfModel::write(&path, &tiny_header(), &tensors, None, None).unwrap();

    let model = CmfModel::open(&path).unwrap();
    assert!(
        model.masks.masks.is_empty(),
        "defragged file carries no masks"
    );

    let g0 = model.tensor("model.layers.0.mlp.gate_proj.weight").unwrap();
    let u0 = model.tensor("model.layers.0.mlp.up_proj.weight").unwrap();
    let d0 = model.tensor("model.layers.0.mlp.down_proj.weight").unwrap();
    assert_eq!(g0.shape, vec![12, hidden]);
    assert_eq!(u0.shape, vec![12, hidden]);
    assert_eq!(d0.shape, vec![hidden, 12], "down cols == inter'");

    let g1 = model.tensor("model.layers.1.mlp.gate_proj.weight").unwrap();
    assert_eq!(
        g1.shape,
        vec![8, hidden],
        "layer 1 keeps its OWN smaller size"
    );

    // The nominal arch scalar is untouched (per-layer truth is in shapes).
    assert!(model.arch().intermediate_size >= 12);
    assert!(model.verify().is_empty(), "per-tensor hashes intact");
}

// ───────────────────────── util ─────────────────────────

fn tempdir() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "cmf-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn stream_writer_no_clobber_preserves_existing_file() {
    let dir = tempdir();
    let path = dir.join("already-there.cmf");
    std::fs::write(&path, b"do not truncate").unwrap();
    assert!(CmfStreamWriter::new_no_clobber(&path, 4096).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), b"do not truncate");
}

#[test]
fn stream_writer_prehashed_copy_requires_final_verification() {
    let dir = tempdir();
    let good = dir.join("prehashed-good.cmf");
    let bad = dir.join("prehashed-bad.cmf");
    let data = vec![0x5au8; 64];

    let mut writer = CmfStreamWriter::new(&good, CmfStreamWriter::head_reserve_for(1, 24)).unwrap();
    writer
        .push_bounded_prehashed(
            "copied.weight",
            TensorDtype::F32,
            &[16],
            &data,
            hash64(&data),
            7,
        )
        .unwrap();
    writer.finish(&tiny_header(), None, None).unwrap();
    assert!(CmfModel::open(&good).unwrap().verify().is_empty());

    // A prehashed streaming copy intentionally skips a second source scan;
    // this locks in the contract that final output verification is what
    // rejects a source modified during the write.
    let mut writer = CmfStreamWriter::new(&bad, CmfStreamWriter::head_reserve_for(1, 24)).unwrap();
    writer
        .push_bounded_prehashed(
            "copied.weight",
            TensorDtype::F32,
            &[16],
            &data,
            hash64(b"a different immutable source"),
            7,
        )
        .unwrap();
    writer.finish(&tiny_header(), None, None).unwrap();
    assert!(
        !CmfModel::open(&bad).unwrap().verify().is_empty(),
        "a stale copied hash must be rejected by the final integrity scan"
    );
}

// ─────────────── one-pass streaming writer ───────────────

/// The streaming writer exists so a 300B-class conversion never holds its
/// payloads twice. Its output has to be indistinguishable from `write`'s,
/// which is what this checks: same bytes per tensor, same alignment
/// contract, clean `verify()`, and a directory the reader agrees with.
#[test]
fn stream_writer_matches_the_ordinary_writer() {
    use cortiq_core::format::CmfStreamWriter;

    use cortiq_core::format::LARGE_TENSOR_ALIGN;
    let dir = tempdir();
    let (a, b) = (dir.join("stream.cmf"), dir.join("plain.cmf"));

    // A large tensor (page-aligned path) and two small ones (64-aligned).
    let rows = 64usize;
    let cols = 256usize;
    let vals: Vec<f32> = (0..rows * cols).map(|i| (i as f32 * 0.017).sin()).collect();
    let tensors = vec![
        TensorSpec {
            name: "big.weight".into(),
            dtype: TensorDtype::Q8Row,
            shape: vec![rows, cols],
            data: encode_q8_row(&vals, rows, cols),
        },
        TensorSpec {
            name: "small.norm".into(),
            dtype: TensorDtype::F16,
            shape: vec![8],
            data: (0..8)
                .flat_map(|i| f32_to_f16(i as f32 * 0.25).to_le_bytes())
                .collect(),
        },
        TensorSpec {
            name: "tiny.bias".into(),
            dtype: TensorDtype::F32,
            shape: vec![3],
            data: (0..3).flat_map(|i| (i as f32).to_le_bytes()).collect(),
        },
    ];
    let vocab = b"stream-vocab".to_vec();

    let mut w = CmfStreamWriter::new(&a, CmfStreamWriter::head_reserve_for(8, 32)).unwrap();
    for t in &tensors {
        w.push(&t.name, t.dtype, &t.shape, &t.data).unwrap();
    }
    assert_eq!(w.tensor_count(), 3);
    w.finish(&tiny_header(), None, Some(&vocab)).unwrap();

    CmfModel::write(&b, &tiny_header(), &tensors, None, Some(&vocab)).unwrap();

    let sm = CmfModel::open(&a).unwrap();
    let pm = CmfModel::open(&b).unwrap();
    assert!(sm.verify().is_empty(), "streamed file failed verify()");
    assert_eq!(sm.tensors.len(), pm.tensors.len());
    for t in &tensors {
        assert_eq!(
            sm.tensor_bytes(&t.name).unwrap(),
            &t.data[..],
            "tensor '{}' differs from what was pushed",
            t.name
        );
        let (se, pe) = (sm.tensor(&t.name).unwrap(), pm.tensor(&t.name).unwrap());
        assert_eq!(se.hash, pe.hash, "tensor '{}' hash differs", t.name);
        assert_eq!(se.nbytes, pe.nbytes);
        assert_eq!(se.shape, pe.shape);
        assert_eq!(se.off, pe.off, "tensor '{}' blob offset differs", t.name);
    }
    for e in &sm.tensors {
        assert_eq!(e.off % 64, 0);
    }
    assert!(
        sm.tensor("big.weight").unwrap().off % LARGE_TENSOR_ALIGN == 0,
        "large tensor lost its page alignment in the streamed writer"
    );
    assert_eq!(sm.vocab, Some(vocab.clone()));
    assert_eq!(sm.vocab, pm.vocab);
}

/// The gap is the writer's one failure mode: the directory is not sized until
/// the last tensor lands, and by then the payloads are at a fixed offset. It
/// must refuse rather than write a truncated head over live data.
#[test]
fn stream_writer_refuses_a_head_that_does_not_fit() {
    use cortiq_core::format::CmfStreamWriter;

    let dir = tempdir();
    let path = dir.join("cramped.cmf");
    let mut w = CmfStreamWriter::new(&path, 4096).unwrap();
    for i in 0..64 {
        let name = format!("layer.{i}.a.rather.long.tensor.name.that.eats.the.pool");
        w.push(&name, TensorDtype::F32, &[4], &[0u8; 16]).unwrap();
    }
    let err = w.finish(&tiny_header(), None, None).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("reserved"),
        "expected a loud refusal about the reserve, got: {msg}"
    );
}

/// The manifest exists for one scenario: the box dies mid-conversion. This
/// simulates exactly that — payloads on disk, no head written, writer gone —
/// and checks the file can be completed from the sidecar alone instead of
/// re-encoding for hours.
#[test]
fn stream_writer_resumes_from_its_manifest_after_a_crash() {
    use cortiq_core::format::CmfStreamWriter;

    let dir = tempdir();
    let (path, man) = (dir.join("crashed.cmf"), dir.join("crashed.cmf.manifest"));
    let payloads: Vec<(String, Vec<u8>)> = (0..12)
        .map(|i| {
            let rows = 8usize;
            let cols = 64usize;
            let vals: Vec<f32> = (0..rows * cols)
                .map(|k| ((k + i) as f32 * 0.03).cos())
                .collect();
            (
                format!("layer.{i}.weight"),
                encode_q8_row(&vals, rows, cols),
            )
        })
        .collect();

    {
        let mut w = CmfStreamWriter::new(&path, CmfStreamWriter::head_reserve_for(64, 32))
            .unwrap()
            .with_manifest(&man)
            .unwrap();
        for (name, data) in &payloads {
            w.push(name, TensorDtype::Q8Row, &[8, 64], data).unwrap();
        }
        // A milestone the producer noted; resume must hand it back so the
        // restart can skip the source work behind it.
        w.mark("shard-0").unwrap();
        // Tensors written AFTER the last mark belong to an interrupted
        // shard. They must not survive the resume: the redo writes them
        // again, and keeping both would duplicate them in the blob.
        w.push("after.the.mark", TensorDtype::F32, &[4], &[0u8; 16])
            .unwrap();
        // Writer dropped without finish() — the head was never written.
    }
    let unfinished = CmfModel::open(&path);
    assert!(
        unfinished.is_err(),
        "a file with no head must not open as a valid model"
    );

    let (w2, st) = CmfStreamWriter::resume(&path, &man).unwrap();
    assert_eq!(st.names.len(), payloads.len(), "manifest lost tensors");
    assert_eq!(
        st.marks,
        vec!["shard-0".to_string()],
        "the mark did not survive"
    );
    assert!(
        !st.names.contains(&"after.the.mark".to_string()),
        "a tensor written past the last mark was kept"
    );
    assert_eq!(w2.tensor_count(), payloads.len());
    w2.finish(&tiny_header(), None, None).unwrap();

    let m = CmfModel::open(&path).unwrap();
    assert!(m.verify().is_empty(), "rescued file failed verify()");
    assert!(
        m.tensor("after.the.mark").is_none(),
        "the rolled-back tensor came back"
    );
    for (name, data) in &payloads {
        assert_eq!(
            m.tensor_bytes(name).unwrap(),
            &data[..],
            "tensor '{name}' did not survive the rescue"
        );
    }
}

// ───────────────────── in-place recode surgery ─────────────────────

/// `recode_entries_in_place` must shrink a tensor inside its slot, leave
/// every other byte alone, keep the neighbours addressable, and keep
/// `verify()` clean (entry hash and directory hash both recomputed).
#[test]
fn recode_in_place_shrinks_within_slot_and_stays_verifiable() {
    let dir = tempdir();
    let path = dir.join("recode.cmf");

    let a: Vec<f32> = (0..32).map(|i| i as f32 * 0.25 - 4.0).collect();
    let b: Vec<f32> = (0..32).map(|i| (i as f32).sin()).collect();
    let c: Vec<f32> = (0..32).map(|i| 1.0 / (i as f32 + 1.0)).collect();
    let spec = |name: &str, v: &[f32]| TensorSpec {
        name: name.into(),
        dtype: TensorDtype::F32,
        shape: vec![4, 8],
        data: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    };
    let tensors = vec![
        spec("keep.before", &a),
        spec("model.mtp.0.x", &b),
        spec("keep.after", &c),
    ];
    CmfModel::write(&path, &tiny_header(), &tensors, None, None).unwrap();

    // Recode the middle tensor F32 → F16: half the bytes, same shape, a
    // dtype the loader's nbytes check knows how to validate.
    let halves: Vec<u8> = b
        .iter()
        .flat_map(|&x| f32_to_f16(x).to_le_bytes())
        .collect();
    let bi = {
        let m = CmfModel::open(&path).unwrap();
        m.tensors
            .iter()
            .position(|t| t.name == "model.mtp.0.x")
            .unwrap()
    };
    CmfModel::recode_entries_in_place(
        path.to_str().unwrap(),
        &[(bi, TensorDtype::F16, halves.clone())],
    )
    .unwrap();

    let m = CmfModel::open(&path).unwrap();
    assert!(
        m.verify().is_empty(),
        "recoded file failed verify(): {:?}",
        m.verify()
    );
    let e = &m.tensors[bi];
    assert_eq!(e.dtype, TensorDtype::F16);
    assert_eq!(e.nbytes, halves.len() as u64);
    assert_eq!(m.entry_bytes(e), &halves[..], "patched payload differs");
    assert_eq!(m.tensor_bytes("keep.before").unwrap(), &tensors[0].data[..]);
    assert_eq!(m.tensor_bytes("keep.after").unwrap(), &tensors[2].data[..]);
    // The dequantized values must round-trip through the f16 grid.
    for (i, &x) in b.iter().enumerate() {
        let got = f16_to_f32(u16::from_le_bytes([halves[2 * i], halves[2 * i + 1]]));
        assert!((got - x).abs() <= 1e-3, "value {i}: {got} vs {x}");
    }

    // An oversized payload must be refused before anything is written.
    let too_big = vec![0u8; 4 * 32 + 1];
    let err = CmfModel::recode_entries_in_place(
        path.to_str().unwrap(),
        &[(0, TensorDtype::F32, too_big)],
    );
    assert!(err.is_err(), "oversized recode was accepted");
    let m2 = CmfModel::open(&path).unwrap();
    assert!(
        m2.verify().is_empty(),
        "refused recode still dirtied the file"
    );
}

/// The MTP sidecar name the converter writes and the loader probes.
#[test]
fn mtp_sidecar_path_is_stem_dot_mtp_dot_cmf() {
    use std::path::Path;
    let p = |s: &str| cortiq_core::mtp_sidecar_path(Path::new(s));
    assert_eq!(p("/a/b/mimo-q4tp.cmf"), Path::new("/a/b/mimo-q4tp.mtp.cmf"));
    assert_eq!(p("x.mtp.cmf"), Path::new("x.mtp.cmf"), "a sidecar maps to itself");
    assert_eq!(p("noext"), Path::new("noext.mtp.cmf"));
}
