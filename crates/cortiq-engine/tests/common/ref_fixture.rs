//! A small random model of a release's own code with its answers, as a file of ours.

use cortiq_core::CmfModel;
use cortiq_core::format::{CmfHeader, CmfStreamWriter};
use cortiq_core::types::{ModelArch, QuantType, TensorDtype};
use cortiq_engine::glm_loop::{self, Cfg, Globals, Layer, State};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::Arc;

pub struct Raw {
    dtype: String,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

impl Raw {
    pub fn f32(&self) -> Vec<f32> {
        match self.dtype.as_str() {
            "F32" => self.bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(),
            "BF16" => self.bytes.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect(),
            d => panic!("{d}"),
        }
    }

    pub fn i32(&self) -> Vec<i32> {
        assert_eq!(self.dtype, "I32");
        self.bytes.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect()
    }
}

fn fixture(dir: &str) -> (BTreeMap<String, Raw>, Value) {
    let b = std::fs::read(format!("{}/tests/fixtures/{dir}/tiny.safetensors", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let n = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
    let head: BTreeMap<String, Value> = serde_json::from_slice(&b[8..8 + n]).unwrap();
    let config = serde_json::from_str(head["__metadata__"]["config"].as_str().unwrap()).unwrap();
    let at = |v: &Value, i: usize| v["data_offsets"][i].as_u64().unwrap() as usize;
    let raw = head
        .iter()
        .filter(|(k, _)| *k != "__metadata__")
        .map(|(k, v)| {
            let shape = v["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            (k.clone(), Raw { dtype: v["dtype"].as_str().unwrap().into(), shape, bytes: b[8 + n + at(v, 0)..8 + n + at(v, 1)].to_vec() })
        })
        .collect();
    (raw, config)
}

pub struct Tiny {
    pub model: Arc<CmfModel>,
    pub raw: BTreeMap<String, Raw>,
    pub g: Globals,
    pub layers: Vec<Layer>,
    pub cfg: Cfg,
    pub st: State,
}

/// The model of `fixtures/{dir}` as a file of architecture `name`.
pub fn tiny(dir: &str, name: &str) -> Tiny {
    let (raw, config) = fixture(dir);
    let tc = &config["text_config"];
    let g = |k: &str| tc[k].as_u64().unwrap();
    let either = |a: &Value, b: &Value| if a.is_null() { b.clone() } else { a.clone() };
    let arch: ModelArch = serde_json::from_value(json!({
        "arch_name": name, "hidden_size": g("hidden_size"), "intermediate_size": g("intermediate_size"), "num_layers": g("num_hidden_layers"),
        "num_attention_heads": g("num_attention_heads"), "num_kv_heads": g("num_key_value_heads"), "head_dim": g("qk_nope_head_dim") + g("qk_rope_head_dim"),
        "v_head_dim": g("v_head_dim"), "vocab_size": g("vocab_size"), "layer_types": vec!["FullAttention"; g("num_hidden_layers") as usize],
        "rms_norm_eps": tc["rms_norm_eps"], "rope_theta": either(&tc["rope_theta"], &tc["rope_parameters"]["rope_theta"]), "max_position_embeddings": g("max_position_embeddings"),
        "linear_conv_kernel_dim": null, "linear_num_key_heads": null, "linear_num_value_heads": null,
        "moe": { "num_experts": either(&tc["num_experts"], &tc["n_routed_experts"]), "top_k": g("num_experts_per_tok"), "moe_intermediate_size": g("moe_intermediate_size"),
            "norm_topk_prob": true, "shared_expert_intermediate_size": g("moe_intermediate_size"), "router_sigmoid": true, "routed_scaling_factor": tc["routed_scaling_factor"] },
    }))
    .unwrap();
    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!("{dir}_tiny_{}_{}.cmf", std::process::id(), SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    let mut w = CmfStreamWriter::new(&path, 1 << 17).unwrap();
    for (name, r) in raw.iter().filter(|(k, _)| !k.starts_with("case.")) {
        let v: Vec<u8> = r.f32().iter().flat_map(|x| x.to_le_bytes()).collect();
        w.push(name, TensorDtype::F32, &r.shape, &v).unwrap();
    }
    let header: CmfHeader = serde_json::from_value(json!({
        "format": "cmf", "version": cortiq_core::CMF_VERSION, "arch": arch, "quant_type": QuantType::F32,
        "provenance": { name: { "text_config": tc, "vision_config": config["vision_config"], "image_token_id": config["image_token_id"] } },
    }))
    .unwrap();
    w.finish(&header, None, None).unwrap();
    let model = Arc::new(CmfModel::open(&path).unwrap());
    // the mapping outlives the name
    #[cfg(unix)]
    std::fs::remove_file(&path).unwrap();
    let (g, layers, cfg, st) = glm_loop::load(&model, &arch).unwrap();
    Tiny { model, raw, g, layers, cfg, st }
}

/// The largest difference over the reference's spread.
pub fn off(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let rms = (want.iter().map(|x| x * x).sum::<f32>() / want.len() as f32).sqrt();
    got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) / rms
}

pub fn ids(r: &Raw) -> Vec<u32> {
    r.i32().into_iter().map(|x| x as u32).collect()
}

/// The cases of `renders` that `template` does not give word for word.
pub fn renders(template: &str, renders: &str) -> Vec<String> {
    let mut t = cortiq_engine::tokenizer::Tokenizer::byte_level();
    t.chat_template = Some(template.into());
    let fx: Value = serde_json::from_str(renders).unwrap();
    let mut wrong = Vec::new();
    for c in fx["cases"].as_array().unwrap() {
        let got = t.render_chat_or_tekken_json(c["messages"].as_array().unwrap(), c["tools"].as_array().map(|t| &t[..]), c["enable_thinking"].as_bool(), c["reasoning_effort"].as_str());
        if got.as_deref() != Ok(c["expected"].as_str().unwrap()) {
            wrong.push(format!("{}\n got {got:?}\nwant {:?}", c["name"], c["expected"]));
        }
    }
    wrong
}
