//! GLM-5.4 (`glm_loop`) against its reference: `fixtures/glm_loop/tiny.safetensors` is a small random model of the
//! reference code (transformers PR 52355: nine layers, four of them run twice, sparse attention past eight positions, a
//! window of six), with its answers for a text and for a picture's positions and embeddings.

use cortiq_core::CmfModel;
use cortiq_core::format::{CmfHeader, CmfStreamWriter};
use cortiq_core::types::{ModelArch, QuantType, TensorDtype};
use cortiq_engine::glm_loop::{self, Cfg, Globals, Layer, Media, State};
use cortiq_engine::glm_loop_vision::{Tower, places};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::Arc;

struct Raw {
    dtype: String,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

impl Raw {
    fn f32(&self) -> Vec<f32> {
        match self.dtype.as_str() {
            "F32" => self.bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(),
            "BF16" => self.bytes.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect(),
            d => panic!("{d}"),
        }
    }

    fn i32(&self) -> Vec<i32> {
        assert_eq!(self.dtype, "I32");
        self.bytes.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect()
    }
}

fn fixture() -> (BTreeMap<String, Raw>, Value) {
    let b = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/glm_loop/tiny.safetensors")).unwrap();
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

struct Tiny {
    model: Arc<CmfModel>,
    raw: BTreeMap<String, Raw>,
    g: Globals,
    layers: Vec<Layer>,
    cfg: Cfg,
    st: State,
}

fn tiny() -> Tiny {
    let (raw, config) = fixture();
    let tc = &config["text_config"];
    let g = |k: &str| tc[k].as_u64().unwrap();
    let arch: ModelArch = serde_json::from_value(json!({
        "arch_name": "glm_loop", "hidden_size": g("hidden_size"), "intermediate_size": g("intermediate_size"), "num_layers": g("num_hidden_layers"),
        "num_attention_heads": g("num_attention_heads"), "num_kv_heads": g("num_key_value_heads"), "head_dim": g("qk_nope_head_dim") + g("qk_rope_head_dim"),
        "v_head_dim": g("v_head_dim"), "vocab_size": g("vocab_size"), "layer_types": vec!["FullAttention"; g("num_hidden_layers") as usize],
        "rms_norm_eps": tc["rms_norm_eps"], "rope_theta": tc["rope_parameters"]["rope_theta"], "max_position_embeddings": g("max_position_embeddings"),
        "linear_conv_kernel_dim": null, "linear_num_key_heads": null, "linear_num_value_heads": null,
        "moe": { "num_experts": g("n_routed_experts"), "top_k": g("num_experts_per_tok"), "moe_intermediate_size": g("moe_intermediate_size"),
            "norm_topk_prob": true, "shared_expert_intermediate_size": g("moe_intermediate_size"), "router_sigmoid": true, "routed_scaling_factor": tc["routed_scaling_factor"] },
    }))
    .unwrap();
    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!("glm_loop_tiny_{}_{}.cmf", std::process::id(), SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    let mut w = CmfStreamWriter::new(&path, 1 << 17).unwrap();
    for (name, r) in raw.iter().filter(|(k, _)| !k.starts_with("case.")) {
        let v: Vec<u8> = r.f32().iter().flat_map(|x| x.to_le_bytes()).collect();
        w.push(name, TensorDtype::F32, &r.shape, &v).unwrap();
    }
    let header: CmfHeader = serde_json::from_value(json!({
        "format": "cmf", "version": cortiq_core::CMF_VERSION, "arch": arch, "quant_type": QuantType::F32,
        "provenance": { "glm_loop": { "text_config": tc, "vision_config": config["vision_config"] } },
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
fn off(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let rms = (want.iter().map(|x| x * x).sum::<f32>() / want.len() as f32).sqrt();
    got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) / rms
}

fn ids(r: &Raw) -> Vec<u32> {
    r.i32().into_iter().map(|x| x as u32).collect()
}

#[test]
fn a_text_answers_as_the_reference() {
    let mut t = tiny();
    let (ids, want) = (ids(&t.raw["case.text.ids"]), t.raw["case.text.logits"].f32());
    let got = glm_loop::all_logits(&t.g, &t.layers, &t.cfg, &mut t.st, &ids, None, None);
    assert!(off(&got, &want) < 1e-3, "{}", off(&got, &want));
}

#[test]
fn a_prompt_and_its_answer_read_as_one_text() {
    let mut t = tiny();
    let (ids, want) = (ids(&t.raw["case.text.ids"]), t.raw["case.text.logits"].f32());
    let row = |i: usize| &want[i * t.cfg.vocab..(i + 1) * t.cfg.vocab];
    let mut lg = Vec::new();
    // a prompt past the sparse and the window limits, then a token at a time
    assert_eq!(glm_loop::forward_prompt(&t.g, &t.layers, &t.cfg, &mut t.st, &ids[..17], 0, None, &mut lg, None), 17);
    assert!(off(&lg, row(16)) < 1e-3);
    for i in 17..ids.len() {
        glm_loop::forward_token(&t.g, &t.layers, &t.cfg, &mut t.st, ids[i], i, None, &mut lg, true, None);
        assert!(off(&lg, row(i)) < 1e-3, "token {i}: {}", off(&lg, row(i)));
    }
    // the next turn parts with the last one at token 12 and is read on from there
    let mut turn = ids[..25].to_vec();
    turn[12] += 1;
    assert_eq!(glm_loop::cached_prefix(&mut t.st, &turn), 12);
    assert_eq!(glm_loop::cached_prefix(&mut t.st, &ids[..20]), 19);
    glm_loop::forward_prompt(&t.g, &t.layers, &t.cfg, &mut t.st, &ids[12..20], 12, None, &mut lg, None);
    assert!(off(&lg, row(19)) < 1e-3);
}

#[test]
fn the_tower_sees_as_the_reference() {
    let t = tiny();
    let c = |k: &str| &t.raw[&format!("case.image.{k}")];
    let grid = c("grid").i32();
    let got = Tower::load(&t.model).unwrap().forward(&c("pixels").f32(), grid[1] as usize, grid[2] as usize);
    assert!(off(&got, &c("features").f32()) < 1e-3, "{}", off(&got, &c("features").f32()));
    let (at, first) = (c("positions").i32(), ids(c("ids")).iter().position(|&x| x == 300).unwrap());
    let n = at.len() / 3;
    assert_eq!(places(n, &[(first, 2, 3)]), (0..n).map(|i| [at[i], at[n + i], at[2 * n + i]]).collect::<Vec<_>>());
}

#[test]
fn a_picture_takes_its_grid_positions() {
    let mut t = tiny();
    let c = |k: &str| &t.raw[&format!("case.image.{k}")];
    let (ids, want, at) = (ids(c("ids")), c("logits").f32(), c("positions").i32());
    let n = ids.len();
    let first = ids.iter().position(|&x| x == 300).unwrap();
    let media = Media { spans: vec![(first, 6)], rows: c("features").f32(), places: (0..n - 5).map(|i| [at[i], at[n + i], at[2 * n + i]]).collect() };
    // the text goes on from the end of the picture
    for i in 0..n {
        assert_eq!(media.place(i), [at[i], at[n + i], at[2 * n + i]], "position {i}");
    }
    let got = glm_loop::all_logits(&t.g, &t.layers, &t.cfg, &mut t.st, &ids, None, Some(&media));
    assert!(off(&got, &want) < 1e-3, "{}", off(&got, &want));
}

/// Tools, thoughts, tool answers out of order or without ids: every dialog as transformers renders it.
#[test]
fn the_chat_template_renders_as_transformers() {
    let mut t = cortiq_engine::tokenizer::Tokenizer::byte_level();
    t.chat_template = Some(include_str!("fixtures/glm_loop/chat_template.jinja").into());
    let fx: Value = serde_json::from_str(include_str!("fixtures/glm_loop/chat_renders.json")).unwrap();
    let mut wrong = Vec::new();
    for c in fx["cases"].as_array().unwrap() {
        let got = t.render_chat_or_tekken_json(c["messages"].as_array().unwrap(), c["tools"].as_array().map(|t| &t[..]), None, c["reasoning_effort"].as_str());
        if got.as_deref() != Ok(c["expected"].as_str().unwrap()) {
            wrong.push(format!("{}\n got {got:?}\nwant {:?}", c["name"], c["expected"]));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n\n"));
}
