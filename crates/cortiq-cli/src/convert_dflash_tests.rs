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
