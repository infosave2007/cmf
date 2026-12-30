//! Live MiniCPM-o decoder parity, without downloading the media or language weights.
use super::{Pipeline, PrefillIn, SamplerConfig};
use crate::{gpu, gpu_wgpu, inference, minicpmo, sampler::SplitMix64};
use cortiq_core::quant::{f32_to_f16, q4tp_sections};
use cortiq_core::{CMF_VERSION, CmfHeader, CmfModel, TensorDtype, TensorSpec};
use std::sync::Arc;

const H: usize = 256;
const HD: usize = 256;
const NH: usize = 8;

// GDN followed by gated GQA, preserving the real head widths and 64 rotary channels.
fn fixture() -> Arc<CmfModel> {
    let header: CmfHeader = serde_json::from_value(serde_json::json!({
        "version": CMF_VERSION, "quant_type": "Q4_BLOCK",
        "provenance": {"minicpmo": {"version": "5.5"}},
        "arch": {
            "arch_name": "qwen3_5", "hidden_size": H, "intermediate_size": 512,
            "num_layers": 2, "layer_types": ["LinearAttention", "FullAttention"],
            "num_attention_heads": NH, "num_kv_heads": 1, "head_dim": HD,
            "vocab_size": 256, "tie_word_embeddings": true, "rms_norm_eps": 1e-6,
            "partial_rotary_factor": 0.25, "max_position_embeddings": 64,
            "linear_core": {"kind": "gated_delta_net", "num_heads": 4, "value_head_dim": 128},
            "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4
        }
    }))
    .unwrap();
    let mut specs = Vec::new();
    let mut fill = |name: &str, shape: &[usize], value: f32| {
        specs.push(TensorSpec {
            name: name.into(),
            dtype: TensorDtype::F32,
            shape: shape.to_vec(),
            data: value.to_le_bytes().repeat(shape.iter().product()),
        });
    };
    // Only the two directory markers used by is_omni. No encoder is invoked.
    fill("vpm.embeddings.patch_embedding.weight", &[1], 0.);
    fill("apm.conv1.weight", &[1], 0.);
    fill("model.norm.weight", &[H], 1.);
    for layer in 0..2 {
        fill(
            &format!("model.layers.{layer}.input_layernorm.weight"),
            &[H],
            1.,
        );
        fill(
            &format!("model.layers.{layer}.post_attention_layernorm.weight"),
            &[H],
            1.,
        );
    }
    let g = "model.layers.0.linear_attn";
    let a = "model.layers.1.self_attn";
    fill(&format!("{g}.in_proj_a.weight"), &[4, H], 0.01);
    fill(&format!("{g}.in_proj_b.weight"), &[4, H], -0.01);
    fill(&format!("{g}.conv1d.weight"), &[1024, 4], 0.25);
    fill(&format!("{g}.A_log"), &[4], -0.5);
    fill(&format!("{g}.dt_bias"), &[4], 0.1);
    fill(&format!("{g}.norm.weight"), &[128], 1.);
    fill(&format!("{a}.q_norm.weight"), &[HD], 1.);
    fill(&format!("{a}.k_norm.weight"), &[HD], 1.);

    // The batch graph needs mapped projections, not F32 stand-ins. All nibbles
    // and scale codes are valid; supply a bounded fp16 ladder for each row.
    let mut rng = SplitMix64::new(55);
    let mut matrix = |name: &str, rows, cols| {
        let (params, codes, stride) = q4tp_sections(rows, cols);
        let mut data: Vec<u8> = (0..codes + rows * stride)
            .map(|_| rng.next_u64() as u8)
            .collect();
        for row in data[params..codes].chunks_exact_mut(4) {
            row[..2].copy_from_slice(&f32_to_f16(-7.5).to_le_bytes());
            row[2..].copy_from_slice(&f32_to_f16(0.02).to_le_bytes());
        }
        specs.push(TensorSpec {
            name: format!("{name}.weight"),
            dtype: TensorDtype::Q4TiledP,
            shape: vec![rows, cols],
            data,
        });
    };
    matrix("model.embed_tokens", 256, H);
    matrix(&format!("{g}.in_proj_qkv"), 1024, H);
    matrix(&format!("{g}.in_proj_z"), 512, H);
    matrix(&format!("{g}.out_proj"), H, 512);
    matrix(&format!("{a}.q_proj"), 2 * NH * HD, H);
    matrix(&format!("{a}.k_proj"), HD, H);
    matrix(&format!("{a}.v_proj"), HD, H);
    matrix(&format!("{a}.o_proj"), H, NH * HD);
    for layer in 0..2 {
        let m = format!("model.layers.{layer}.mlp");
        matrix(&format!("{m}.gate_proj"), 512, H);
        matrix(&format!("{m}.up_proj"), 512, H);
        matrix(&format!("{m}.down_proj"), H, 512);
    }
    let dir = std::env::temp_dir().join(format!("cortiq-metal-live-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("tiny.cmf");
    CmfModel::write(&path, &header, &specs, None, None).unwrap();
    let model = CmfModel::open(&path).unwrap();
    std::fs::remove_file(path).unwrap(); // The mmap stays alive.
    std::fs::remove_dir(dir).unwrap();
    Arc::new(model)
}

fn close(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}");
    let norm = want.iter().map(|x| x * x).sum::<f32>();
    let err = got
        .iter()
        .zip(want)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f32>();
    let rel = (err / norm).sqrt();
    // Allow fp16 mirrors and GEMM rounding, not a missing row or a wrong rotary axis.
    assert!(rel < 0.005, "{label}: relative L2 error {rel}");
}

#[test]
#[ignore = "requires a real Metal adapter via wgpu; run alone with --test-threads=1"]
fn minicpmo_metal_live_prefill_decode_parity() {
    let _gpu = gpu::test_gpu_env("wgpu");
    assert!(gpu::wgpu_active() && gpu_wgpu::wgpu_backend_is_metal());
    let model = fixture();
    let image = minicpmo::Canvas {
        start: 1,
        thumb: (2, 3),
        tiles: None,
    };
    let (canvas, _) = minicpmo::append_positions(0, 12, &[image]).unwrap();
    assert_eq!(canvas[7], [1, 2, 3]);
    assert_eq!(canvas[9], [5; 3]);
    let mut rng = SplitMix64::new(123);
    let rows: Vec<_> = (0..canvas.len() * H)
        .map(|_| rng.next_f32() - 0.5)
        .collect();
    let new = || {
        let mut p = Pipeline::from_model(&model, SamplerConfig::default()).unwrap();
        assert_eq!(p.mrope_sections, Some([11, 11, 10]));
        p.speech_states = Some(vec![]);
        p.prompt_mrope = Some(canvas.clone());
        p
    };
    // A one-row CPU walk cannot share the device graph's angle table or its state.
    let (cpu, reference) = {
        let _host = gpu::test_gpu_env("0");
        let _scope = gpu::enter_cpu_scope();
        let _float = crate::qtensor::enter_float_activations_scope();
        let mut p = new();
        let mut out = vec![];
        for (pos, row) in rows.chunks_exact(H).enumerate() {
            out.extend(p.forward_layers(row, pos, None));
        }
        (p, out)
    };
    // Cross the handoff both inside the image and on text whose logical
    // coordinate is behind the physical cursor, then resume batched input.
    let mut p = new();
    assert!(p.generation_batch_k() >= 2);
    let id = p.graph_kv_id;
    let mut pos = 0;
    for n in [7, 1, 1, 1, 2] {
        let span = pos * H..(pos + n) * H;
        let input = &rows[span.clone()];
        let output = if n == 1 {
            p.graph_want_logits = true;
            let h = p.forward_layers(input, pos, None);
            p.graph_want_logits = false;
            let x = inference::rms_norm(
                &reference[span.clone()],
                &cpu.weights.final_norm,
                cpu.rms_eps,
                cpu.norm_style,
            );
            let logits = gpu::cpu_scope(|| {
                crate::qtensor::float_activations_scope(|| cpu.lm_head_forward(&x))
            });
            close(
                "folded logits",
                &p.graph_logits.take().expect("device head"),
                &logits,
            );
            h
        } else {
            p.prefill_input_rows(PrefillIn::Hidden(input), pos, None)
                .unwrap()
        };
        close("hidden", &output, &reference[span]);
        pos += n;
        assert!(!p.graph_refused());
        assert!(gpu::graph_state_resident(id, 0));
        assert_eq!(gpu::graph_kv_stored(id, 1), Some(pos));
    }
    let (k, v) = gpu::graph_kv_read_rows(id, &[(1, 0, pos)], 1, HD)
        .unwrap()
        .pop()
        .unwrap();
    close("rotated K", &k, &cpu.kv_cache.layers[1].k_heads()[0]);
    close("V", &v, &cpu.kv_cache.layers[1].v_heads()[0]);
    let state = gpu::graph_gdn_state_read(id, 0).unwrap();
    let ring = 3 * 1024;
    let want = &cpu.kv_cache.layers[0].linear_state;
    close("conv ring", &state[..ring], &want[..ring]);
    close("GDN S", &state[ring..], &want[ring..]);
}
