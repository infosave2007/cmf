//! The geometry a DFlash 2 `config.json` declares (`dflash_geometry`): the causal blocks of SpecForge's Qwen4 drafters,
//! which name no target depth, beside the configs that do.

use super::*;

/// The fields of RadixArk's Qwen4-35B-A3B drafter config this converter reads.
fn qwen4_drafter() -> serde_json::Value {
    serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "attention_bias": false,
        "block_size": 8,
        "dflash_config": {
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": 248077,
            "selector_rank": 256,
            "selector_top_k": 16,
            "target_layer_ids": [19, 23, 27, 31, 35]
        },
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "is_causal": true,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"],
        "num_attention_heads": 16,
        "num_hidden_layers": 5,
        "num_key_value_heads": 2,
        "num_target_layers": null,
        "rms_norm_eps": 1e-6,
        "rope_parameters": { "rope_theta": 10000000.0, "rope_type": "default" },
        "sliding_window": 2048,
        "use_sliding_window": true,
        "vocab_size": 248320
    })
}

#[test]
fn a_causal_qwen4_drafter_takes_its_depth_from_the_target() {
    let g = dflash_geometry(&qwen4_drafter(), 40).unwrap();
    assert!(g.causal);
    assert_eq!((g.target_layers, g.block, g.window, g.tap_width()), (40, 8, 2048, 5 * 2048));
    assert_eq!(g.taps, [19, 23, 27, 31, 35]);
    // the sidecar's header says it, and the engine reads it back
    let back: cortiq_engine::dflash::Geometry = serde_json::from_value(serde_json::to_value(&g).unwrap()).unwrap();
    assert!(back.causal);
    // 81 tensors, as the checkpoint holds
    assert_eq!(dflash_tensor_specs(&g).len(), 81);
    // a target too shallow for the taps is refused
    assert!(dflash_geometry(&qwen4_drafter(), 35).is_err());
}

#[test]
fn a_block_without_the_key_stays_two_way() {
    let mut c = qwen4_drafter();
    c.as_object_mut().unwrap().remove("is_causal");
    c["num_target_layers"] = serde_json::json!(48);
    let g = dflash_geometry(&c, 40).unwrap();
    assert!(!g.causal);
    assert_eq!(g.target_layers, 48);
    // sidecars written before the field read as they did
    let v = serde_json::to_value(&g).unwrap();
    assert!(v.get("causal").is_none());
    assert!(!serde_json::from_value::<cortiq_engine::dflash::Geometry>(v).unwrap().causal);
}

/// Piggy12/Qwen4-35B-A3B-dmtp, the fields read here: a block that starts from the MTP head's draft.
fn dmtp_drafter() -> serde_json::Value {
    let mut c = qwen4_drafter();
    let o = c.as_object_mut().unwrap();
    o.remove("rope_parameters");
    for (k, v) in serde_json::json!({
        "head_dim": 256, "intermediate_size": 512, "is_causal": false, "num_target_layers": 40, "sliding_window": 2049,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        "rope_theta": 10000000.0, "rope_scaling": { "rope_type": "default", "mrope_section": [11, 11, 10], "mrope_interleaved": true }
    }).as_object().unwrap() {
        o.insert(k.clone(), v.clone());
    }
    for (k, v) in serde_json::json!({
        "mask_token_id": 248280, "mask_mode": "consecutive", "target_layer_ids": [0, 10, 20, 30, 39], "feature_source": "post_next_hc_mix",
        "zero_centered_gamma": { "block_norms": true, "hidden_norm": true, "hc_norm": true }, "use_attn_output_gate": true, "rotary_percent": 0.25,
        "use_hc": true, "hc_count": 4, "hc_lowrank": 256, "hc_per_branch_norm": true, "hc_prev_mix": false, "use_final_hc_mixer": true,
        "has_final_layernorm": false, "use_post_mlp_layernorm": false, "use_pre_fc_norm": false, "clip_attn_output": null, "clip_mlp_output": 1000.0,
        "mtp_prefix": true, "mtp_t1_fusion": false, "mtp_t1_residual": true, "mtp_t1_residual_rank": 256, "mtp_t1_input_slot": 1,
        "mtp_t1_residual_norm_zero_centered_gamma": false, "mtp_drop_anchor": false
    }).as_object().unwrap() {
        c["dflash_config"][k] = v.clone();
    }
    c
}

#[test]
fn a_drafter_behind_the_mtp_head() {
    let g = dflash_geometry(&dmtp_drafter(), 40).unwrap();
    let b = g.behind.clone().unwrap();
    assert_eq!((b.streams, b.lowrank, b.rotary_dims, b.residual_rank, b.clip, b.mask_run), (4, 256, 64, 256, 1000.0, true));
    assert_eq!((g.window_of(0), g.window_of(4), g.causal, g.rope_theta), (2049, 0, false, 1e7));
    // the published checkpoint's tensors
    assert_eq!(dflash_tensor_specs(&g).len(), 121);
    // a shape this port does not run is refused by name
    for (k, v) in [("mtp_t1_fusion", serde_json::json!(true)), ("use_attn_output_gate", serde_json::json!(false)), ("clip_attn_output", serde_json::json!(10.0))] {
        let mut c = dmtp_drafter();
        c["dflash_config"][k] = v;
        assert!(dflash_geometry(&c, 40).unwrap_err().to_string().contains("only a drafter with"), "{k}");
    }
}
