//! The Metal graph's dense f16 kernels (`gpu_metal::dense_f16`) against the
//! f32 product of the same half weights: the token matvec and the prompt
//! GEMM, on ragged shapes (a row tail inside a simdgroup and inside a
//! 64-row tile, a position tail inside a 32-position tile).
//!
//! The text loader keeps an f16 file's matrices mapped on the CPU and on
//! Metal (`QTensor::from_model_text`); the plain `from_model` keeps the f32
//! copy the other stacks read.

use cortiq_core::format::{CMF_VERSION, CmfHeader, CmfModel, TensorSpec};
use cortiq_core::quant::{f16_to_f32, f32_to_f16};
use cortiq_core::types::{ModelArch, QuantType, TensorDtype};

fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
    static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

/// An f16 file with one `[rows × cols]` matrix `w`; returns its decoded
/// weights too.
fn f16_model(tag: &str, rows: usize, cols: usize) -> (std::sync::Arc<CmfModel>, usize, Vec<f32>) {
    let arch: ModelArch = serde_json::from_value(serde_json::json!({
        "arch_name": "llama",
        "hidden_size": cols,
        "intermediate_size": rows,
        "num_layers": 1,
        "num_attention_heads": 2,
        "num_kv_heads": 1,
        "head_dim": 4,
        "vocab_size": rows,
        "layer_types": ["FullAttention"],
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 8,
        "linear_conv_kernel_dim": 0,
        "linear_num_key_heads": 0,
        "linear_num_value_heads": 0,
    }))
    .unwrap();
    let header = CmfHeader {
        format: "cmf".into(),
        version: CMF_VERSION,
        arch,
        quant_type: QuantType::F16,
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
    let mut data = Vec::with_capacity(rows * cols * 2);
    let mut w = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let v = ((r * 131 + c * 29 + 7) % 199) as f32 / 199.0 - 0.5;
            let h = f32_to_f16(v * (1.0 + (r % 5) as f32));
            w.push(f16_to_f32(h));
            data.extend_from_slice(&h.to_le_bytes());
        }
    }
    let spec = TensorSpec {
        name: "w".into(),
        dtype: TensorDtype::F16,
        shape: vec![rows, cols],
        data,
    };
    // Slack behind the weight: the Metal path refuses a tensor whose payload
    // would run past the mapped span.
    let pad = TensorSpec {
        name: "pad".into(),
        dtype: TensorDtype::F32,
        shape: vec![8192, 2],
        data: vec![0u8; 8192 * 8],
    };
    let dir = std::env::temp_dir().join(format!("cmf-f16-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m.cmf");
    CmfModel::write(&path, &header, &[spec, pad], None, None).unwrap();
    let model = std::sync::Arc::new(CmfModel::open(&path).unwrap());
    let idx = model.tensor_index("w").unwrap();
    (model, idx, w)
}

fn xs(nb: usize, cols: usize) -> Vec<f32> {
    (0..nb * cols)
        .map(|i| ((i * 37 + 11) % 101) as f32 / 101.0 - 0.3)
        .collect()
}

#[cfg(target_os = "macos")]
#[test]
fn metal_f16_matvec_and_gemm_match_the_f32_product() {
    let _gpu = gpu_serial();
    unsafe { std::env::set_var("CMF_GPU", "1") };
    // Not a silent skip: on macOS the backend must come up.
    assert!(
        cortiq_engine::gpu_metal::enabled(),
        "Metal did not initialize — check the MSL compile log above"
    );
    for (rows, cols) in [(203usize, 960usize), (512, 2560), (37, 64)] {
        let (model, idx, w) = f16_model(&format!("mm-{rows}-{cols}"), rows, cols);
        for nb in [1usize, 5, 40, 70] {
            let x = xs(nb, cols);
            let mut got = vec![0f32; nb * rows];
            assert!(
                cortiq_engine::gpu_metal::f16_matmul_for_test(&model, idx, &x, nb, rows, cols, &mut got),
                "Metal refused a well-formed f16 tensor ({rows}x{cols}, nb {nb})"
            );
            for b in 0..nb {
                for r in 0..rows {
                    let xr = &x[b * cols..(b + 1) * cols];
                    let wr = &w[r * cols..(r + 1) * cols];
                    let want: f32 = wr.iter().zip(xr).map(|(a, b)| a * b).sum();
                    let mag: f32 = wr.iter().zip(xr).map(|(a, b)| (a * b).abs()).sum();
                    let g = got[b * rows + r];
                    assert!(
                        (g - want).abs() <= 1e-5 * mag,
                        "{rows}x{cols} nb {nb} pos {b} row {r}: Metal {g} vs {want}"
                    );
                }
            }
        }
    }
}

/// The text loader keeps an f16 file's matrix mapped on a CPU run; the
/// plain loader (speech, image and video stacks) keeps the f32 copy. Both
/// compute the same product.
#[test]
fn text_loader_maps_an_f16_file_on_the_cpu() {
    let _gpu = gpu_serial();
    unsafe { std::env::set_var("CMF_GPU", "0") };
    let (rows, cols) = (37usize, 64usize);
    let (model, _, w) = f16_model("loader", rows, cols);
    let text = cortiq_engine::qtensor::QTensor::from_model_text(&model, "w").unwrap();
    let plain = cortiq_engine::qtensor::QTensor::from_model(&model, "w").unwrap();
    assert_eq!(text.mapped_dtype(), Some(TensorDtype::F16));
    assert!(plain.as_f32().is_some());
    let x = xs(1, cols);
    let (mut a, mut b) = (vec![0f32; rows], vec![0f32; rows]);
    text.matvec(&x, &mut a, None);
    plain.matvec(&x, &mut b, None);
    for r in 0..rows {
        let wr = &w[r * cols..(r + 1) * cols];
        let mag: f32 = wr.iter().zip(&x).map(|(p, q)| (p * q).abs()).sum();
        assert!((a[r] - b[r]).abs() <= 1e-5 * mag, "row {r}: mapped {} vs f32 {}", a[r], b[r]);
    }
}
