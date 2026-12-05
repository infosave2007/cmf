//! `cortiq convert --loop-sidecar` on a synthetic loop checkpoint: the sidecar
//! holds exactly the tensors the looped forward reads, byte for byte and under
//! the checkpoint's names, with the checkpoint's `loop_config` in its header;
//! a checkpoint that describes another function is refused.
//!
//! The checkpoint has the real stream geometry (4 streams of 2048, the only
//! one the converter accepts) with rank-2 matrices and three pass slots, so it
//! stays a few megabytes.

use cortiq_core::CmfModel;
use cortiq_core::format::TensorSpec;
use cortiq_core::types::TensorDtype;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const HC: usize = 4;
const HIDDEN: usize = 2048;
const WIDE: usize = HC * HIDDEN;
const RANK: usize = 2;
const MAX_PASSES: usize = 4;
const MIXERS: [usize; 4] = [15, 19, 23, 27];

type Tensor = (String, Vec<usize>, Vec<f32>);

/// A deterministic value stream in about ±0.5.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32 - 0.5
    }
    fn tensor(&mut self, name: String, shape: &[usize]) -> Tensor {
        let n = shape.iter().product();
        (name, shape.to_vec(), (0..n).map(|_| self.next()).collect())
    }
}

/// The 46 tensors of the adapter: ten of the entry, nine per mixer.
fn live() -> Vec<Tensor> {
    let mut r = Rng(11);
    let per_stream = [HC, HIDDEN];
    let table = [MAX_PASSES - 1, HC, HIDDEN];
    let mut t = Vec::new();
    for n in ["norm_s.weight", "norm_a.weight", "g_state_base", "g_mix_base"] {
        t.push(r.tensor(format!("workspace_entry.{n}"), &per_stream));
    }
    for n in ["g_state_pass", "g_state_rem", "g_mix_pass", "g_mix_rem"] {
        t.push(r.tensor(format!("workspace_entry.{n}"), &table));
    }
    t.push(r.tensor("workspace_entry.entry_a".into(), &[RANK, 2 * WIDE]));
    t.push(r.tensor("workspace_entry.entry_b".into(), &[WIDE, RANK]));
    for l in MIXERS {
        for n in ["norm.weight", "gamma", "delta_kappa"] {
            t.push(r.tensor(format!("cross_pass_mixers.{l}.{n}"), &per_stream));
        }
        for n in ["gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"] {
            t.push(r.tensor(format!("cross_pass_mixers.{l}.{n}"), &table));
        }
        t.push(r.tensor(format!("cross_pass_mixers.{l}.mix_a"), &[RANK, WIDE]));
        t.push(r.tensor(format!("cross_pass_mixers.{l}.mix_b"), &[WIDE, RANK]));
    }
    assert_eq!(t.len(), 46);
    t
}

/// LoRA pairs as the trainer saves them: a random A, a zero B, and on a core
/// layer the two per-pass scale tables.
fn lora() -> Vec<Tensor> {
    let mut r = Rng(5);
    let mut t = Vec::new();
    for (site, core) in [("layers.12.linear_attn.out_proj", true), ("layers.30.mlp.shared_expert.up_proj", false)] {
        t.push(r.tensor(format!("{site}.lora_a"), &[RANK, 16]));
        t.push((format!("{site}.lora_b"), vec![16, RANK], vec![0.0; 16 * RANK]));
        if core {
            t.push(r.tensor(format!("{site}.pass_delta"), &[MAX_PASSES - 1, RANK]));
            t.push(r.tensor(format!("{site}.rem_delta"), &[MAX_PASSES - 1, RANK]));
        }
    }
    t
}

/// The published `loop_config`, with this test's ranks and pass counts.
fn loop_config() -> serde_json::Value {
    serde_json::json!({
        "core_start": 12, "core_end": 28, "num_passes": 2, "max_passes": MAX_PASSES, "max_trained_passes": 3,
        "hc_count": HC, "hidden_size": HIDDEN, "entry_rank": RANK, "mixer_rank": RANK, "mixer_layers": MIXERS,
        "lora_rank": RANK, "lora_alpha": 32.0, "coda_lora_rank": RANK, "coda_lora_layers": 8, "gate_lora_rank": RANK,
        "coda_gate_lora_rank": 0, "per_pass_conditioning": true, "fp32_lora_eval": false, "grad_checkpoint": true,
        "s_hat_mode": "rms_match", "mixer_source": "core_exit", "loop_cd_omega": 0.0, "loop_cd_ref": "first",
        "loop_cd_rms_match": true, "loop_cd_rms_mode": "per_stream", "delta_rms_match": true, "anchor_dropout": 0.2,
    })
}

fn sha256(path: &Path) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(std::fs::read(path).unwrap()).iter().map(|b| format!("{b:02x}")).collect()
}

/// `ckpt_best.safetensors` and `ckpt_best.json` in `dir`; the JSON records
/// the file's hash unless another one is given.
fn checkpoint(dir: &Path, tensors: &[Tensor], config: &serde_json::Value, recorded_sha: Option<&str>) -> PathBuf {
    let mut head = serde_json::Map::new();
    head.insert("__metadata__".into(), serde_json::json!({"format": "looped-qwen4-exp-v1"}));
    let mut at = 0usize;
    for (n, shape, v) in tensors {
        assert_eq!(shape.iter().product::<usize>(), v.len(), "{n}");
        head.insert(n.clone(), serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [at, at + v.len() * 4]}));
        at += v.len() * 4;
    }
    let h = serde_json::to_vec(&head).unwrap();
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend(h);
    for (_, _, v) in tensors {
        out.extend(v.iter().flat_map(|x| x.to_le_bytes()));
    }
    let path = dir.join("ckpt_best.safetensors");
    std::fs::write(&path, out).unwrap();
    let sha = recorded_sha.map(str::to_string).unwrap_or_else(|| sha256(&path));
    let meta = serde_json::json!({
        "format": "looped-qwen4-exp-v1", "version": 1, "step": 40, "sha256": sha,
        "num_tensors": tensors.len(), "loop_config": config,
    });
    std::fs::write(dir.join("ckpt_best.json"), serde_json::to_string_pretty(&meta).unwrap()).unwrap();
    path
}

fn cortiq(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_cortiq")).args(args).env("CMF_GPU", "0").env("RUST_LOG", "warn").output().expect("spawn cortiq")
}

fn convert(checkpoint: &Path, output: &Path) -> Output {
    cortiq(&["convert", "--model", checkpoint.to_str().unwrap(), "--output", output.to_str().unwrap(), "--loop-sidecar"])
}

/// The conversion is refused with `reason` in its message and leaves no file.
fn refused(out: &Output, sidecar: &Path, reason: &str) {
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "the conversion must be refused");
    assert!(err.contains(reason), "expected {reason:?} in: {err}");
    assert!(!sidecar.exists(), "a refused conversion must not leave a sidecar");
    let left: Vec<_> = std::fs::read_dir(sidecar.parent().unwrap()).unwrap().map(|e| e.unwrap().file_name()).filter(|n| n.to_string_lossy().contains(".part-")).collect();
    assert!(left.is_empty(), "a refused conversion must not leave a partial file: {left:?}");
}

/// A base header with the hyper-connection geometry the adapter is for; `ple`
/// is the one-indexed layer of its PLE.
fn base_model(path: &Path, ple: usize) {
    let arch = serde_json::json!({
        "arch_name": "qwen4_moe", "hidden_size": HIDDEN, "intermediate_size": 16, "num_layers": 40,
        "num_attention_heads": 16, "num_kv_heads": 2, "head_dim": 128, "vocab_size": 16,
        "layer_types": vec!["FullAttention"; 40], "rms_norm_eps": 1e-6, "max_position_embeddings": 64,
        "qwen4_exp": {
            "hc_count": HC, "hc_lowrank": 8, "indexer_n_heads": 1, "indexer_kv_heads": 1, "indexer_head_dim": 128,
            "indexer_budget": 1, "indexer_compress_ratio": 1, "ple_layer_ids": [ple], "ple_embed_dim": 8,
            "ple_conv_kernel_size": 2, "ngram_size": 2, "heads_per_ngram": 1, "ngram_vocab_size_base": 16,
            "make_ngram_vocab_size_divisible_by": 1, "split_ngram_parts": 1, "seed": 0,
        },
    });
    let header: cortiq_core::CmfHeader =
        serde_json::from_value(serde_json::json!({"version": cortiq_core::CMF_VERSION, "arch": arch, "quant_type": "F32"})).unwrap();
    let norm = TensorSpec {
        name: "model.norm.weight".into(),
        dtype: TensorDtype::F32,
        shape: vec![HIDDEN],
        data: vec![0u8; HIDDEN * 4],
    };
    CmfModel::write(path, &header, &[norm], None, None).unwrap();
}

#[test]
fn writes_the_live_tensors_and_the_source_record() {
    let tmp = tempfile::tempdir().unwrap();
    let live = live();
    let mut all = lora();
    all.extend(live.iter().cloned());
    let config = loop_config();
    let ckpt = checkpoint(tmp.path(), &all, &config, None);
    let sidecar = tmp.path().join("model-q4tp.loop.cmf");

    let out = convert(&ckpt, &sidecar);
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "convert: {}", String::from_utf8_lossy(&out.stderr));
    assert!(text.contains("tensors: 46 F32") && text.contains("6 LoRA tensors"), "{text}");
    assert!(text.contains("core: layers 12..27") && text.contains("mixers before layers 15, 19, 23, 27"), "{text}");
    assert!(text.contains("passes: 2 by default, trained up to 3, at most 4"), "{text}");
    assert!(text.contains("matches ckpt_best.json"), "{text}");

    let model = CmfModel::open(&sidecar).unwrap();
    assert_eq!(model.arch().arch_name, "qwen4_loop_sidecar");
    assert_eq!(model.tensors.len(), 46);
    assert!(model.tensors.iter().all(|t| t.name.starts_with("loop.") && t.dtype == TensorDtype::F32 && !t.name.contains("lora")));
    for (name, shape, values) in &live {
        let name = format!("loop.{name}");
        let e = model.tensor(&name).unwrap_or_else(|| panic!("no {name}"));
        assert_eq!(e.dtype, TensorDtype::F32, "{name}");
        assert_eq!(&e.shape, shape, "{name}");
        let want: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert!(model.tensor_bytes(&name).unwrap() == want.as_slice(), "{name}: payload changed");
    }
    // shapes and orientation of the checkpoint, spelled out for the matrices
    assert_eq!(model.tensor("loop.workspace_entry.entry_a").unwrap().shape, [RANK, 2 * WIDE]);
    assert_eq!(model.tensor("loop.workspace_entry.entry_b").unwrap().shape, [WIDE, RANK]);
    assert_eq!(model.tensor("loop.cross_pass_mixers.15.mix_a").unwrap().shape, [RANK, WIDE]);
    assert_eq!(model.tensor("loop.cross_pass_mixers.27.mix_b").unwrap().shape, [WIDE, RANK]);
    assert_eq!(model.tensor("loop.workspace_entry.norm_a.weight").unwrap().shape, [HC, HIDDEN]);
    assert_eq!(model.tensor("loop.cross_pass_mixers.15.gamma_pass").unwrap().shape, [MAX_PASSES - 1, HC, HIDDEN]);

    let record = model.header.provenance.as_ref().unwrap()["loop"].as_object().unwrap();
    let config = config.as_object().unwrap();
    for (key, value) in config {
        assert_eq!(&record[key], value, "loop_config.{key} must be recorded unchanged");
    }
    assert_eq!(record.len(), config.len() + 5);
    assert_eq!(record["format"], "looped-qwen4-exp-v1");
    assert_eq!(record["step"], 40);
    assert_eq!(record["source_repo"], "sliderforthewin/Looped-Qwen4-35B-A3B");
    assert_eq!(record["source_file"], "ckpt_best.safetensors");
    assert_eq!(record["source_sha256"], sha256(&ckpt).as_str());

    // `info` reads the sidecar's header: here the file named is the sidecar itself
    let info = cortiq(&["info", sidecar.to_str().unwrap()]);
    let text = String::from_utf8_lossy(&info.stdout).into_owned();
    assert!(info.status.success(), "info: {}", String::from_utf8_lossy(&info.stderr));
    let line = text.lines().find(|l| l.trim_start().starts_with("Looped:")).unwrap_or_else(|| panic!("no Looped line in: {text}"));
    for part in ["core layers 12..27", "mixers before 15, 19, 23, 27", "2 passes by default, trained up to 3, at most 4", "sliderforthewin/Looped-Qwen4-35B-A3B"] {
        assert!(line.contains(part), "expected {part:?} in: {line}");
    }

    // an existing sidecar is never replaced
    let again = convert(&ckpt, &sidecar);
    assert!(!again.status.success() && String::from_utf8_lossy(&again.stderr).contains("already exists"));
}

#[test]
fn goes_beside_a_base_it_fits() {
    let tmp = tempfile::tempdir().unwrap();
    let mut all = lora();
    all.extend(live());
    let ckpt = checkpoint(tmp.path(), &all, &loop_config(), None);

    // the PLE of the base sits in its second layer, before the core
    let base = tmp.path().join("model-q4tp.cmf");
    base_model(&base, 2);
    let out = convert(&ckpt, &base);
    assert!(out.status.success(), "convert: {}", String::from_utf8_lossy(&out.stderr));
    let sidecar = cortiq_core::loop_sidecar_path(&base);
    assert_eq!(sidecar, tmp.path().join("model-q4tp.loop.cmf"));
    let model = CmfModel::open(&sidecar).unwrap();
    assert_eq!(model.tensors.len(), 46);
    let checked = &model.header.provenance.as_ref().unwrap()["base_checked"];
    assert_eq!(checked["filename"], "model-q4tp.cmf");
    assert_eq!(checked["num_layers"], 40);

    // `info` on the base names the sidecar beside it
    let info = cortiq(&["info", base.to_str().unwrap()]);
    let text = String::from_utf8_lossy(&info.stdout).into_owned();
    assert!(info.status.success(), "info: {}", String::from_utf8_lossy(&info.stderr));
    assert!(text.contains("Looped:      sidecar model-q4tp.loop.cmf: core layers 12..27"), "{text}");

    // a base whose PLE is inside the core cannot be looped: its history exists once
    let other = tmp.path().join("other.cmf");
    base_model(&other, 14);
    refused(&convert(&ckpt, &other), &cortiq_core::loop_sidecar_path(&other), "PLE in layer 13");
}

#[test]
fn refuses_a_trained_lora_b() {
    let tmp = tempfile::tempdir().unwrap();
    let mut all = lora();
    let b = all.iter_mut().find(|t| t.0 == "layers.30.mlp.shared_expert.up_proj.lora_b").unwrap();
    b.2[7] = 1e-3;
    all.extend(live());
    let ckpt = checkpoint(tmp.path(), &all, &loop_config(), None);
    let sidecar = tmp.path().join("m.loop.cmf");
    refused(&convert(&ckpt, &sidecar), &sidecar, "layers.30.mlp.shared_expert.up_proj.lora_b is not all zero");
}

#[test]
fn refuses_another_mixer_source() {
    let tmp = tempfile::tempdir().unwrap();
    let mut all = lora();
    all.extend(live());
    let mut config = loop_config();
    config["mixer_source"] = "layer_tap".into();
    let ckpt = checkpoint(tmp.path(), &all, &config, None);
    let sidecar = tmp.path().join("m.loop.cmf");
    refused(&convert(&ckpt, &sidecar), &sidecar, "mixer_source \"layer_tap\" is not supported");
}

#[test]
fn refuses_a_file_its_json_does_not_describe() {
    let tmp = tempfile::tempdir().unwrap();
    let mut all = lora();
    all.extend(live());
    let ckpt = checkpoint(tmp.path(), &all, &loop_config(), Some(&"0".repeat(64)));
    let sidecar = tmp.path().join("m.loop.cmf");
    refused(&convert(&ckpt, &sidecar), &sidecar, "sha256");

    // without the JSON there is nothing that says which function the tensors are for
    std::fs::remove_file(tmp.path().join("ckpt_best.json")).unwrap();
    refused(&convert(&ckpt, &sidecar), &sidecar, "ckpt_best.json");
}

#[test]
fn refuses_an_empty_core() {
    // The runtime's loader refuses a core without a layer, so no sidecar is
    // written for one. Without mixers the range is the only thing wrong here.
    let tmp = tempfile::tempdir().unwrap();
    let entry: Vec<Tensor> = live().into_iter().filter(|t| t.0.starts_with("workspace_entry.")).collect();
    let mut config = loop_config();
    config["core_end"] = config["core_start"].clone();
    config["mixer_layers"] = serde_json::json!([]);
    let ckpt = checkpoint(tmp.path(), &entry, &config, None);
    let sidecar = tmp.path().join("m.loop.cmf");
    refused(&convert(&ckpt, &sidecar), &sidecar, "is not 0 < core_start < core_end");
}

#[test]
fn takes_the_mixers_in_any_order_and_the_step_as_written() {
    // Both are read the same way by the runtime's loader: the mixer list as a
    // set (the tensors are named by layer), the step for its load line only.
    let tmp = tempfile::tempdir().unwrap();
    let live = live();
    let mut config = loop_config();
    config["mixer_layers"] = serde_json::json!([27, 15, 23, 19]);
    let ckpt = checkpoint(tmp.path(), &live, &config, None);
    let meta_path = tmp.path().join("ckpt_best.json");
    let mut meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&meta_path).unwrap()).unwrap();
    meta["step"] = serde_json::json!(40.5);
    std::fs::write(&meta_path, serde_json::to_string_pretty(&meta).unwrap()).unwrap();
    let sidecar = tmp.path().join("m.loop.cmf");

    let out = convert(&ckpt, &sidecar);
    assert!(out.status.success(), "convert: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(text.contains("mixers before layers 27, 15, 23, 19"), "{text}");

    let model = CmfModel::open(&sidecar).unwrap();
    assert_eq!(model.tensors.len(), 46);
    let record = model.header.provenance.as_ref().unwrap()["loop"].as_object().unwrap();
    assert_eq!(record["mixer_layers"], serde_json::json!([27, 15, 23, 19]));
    assert_eq!(record["step"], serde_json::json!(40.5));
    // every mixer's tensors sit under their own layer's name
    for (name, shape, values) in live.iter().filter(|t| t.0.starts_with("cross_pass_mixers.")) {
        let name = format!("loop.{name}");
        assert_eq!(&model.tensor(&name).unwrap_or_else(|| panic!("no {name}")).shape, shape, "{name}");
        let want: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert!(model.tensor_bytes(&name).unwrap() == want.as_slice(), "{name}: payload changed");
    }
}
