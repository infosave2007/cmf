//! Pack Mistral 5 / NemoChonk (`mistral_large5`: Flash 422B-A24B & Nano 95B-A7B)
//! checkpoints (`params.json` + `consolidated-*.safetensors` + `tekken.json`) into `.cmf`.
//!
//! Supports:
//! * `q4tp` (`auto` default): routed experts `w1`/`w2` in `q4tp`; dense trunk,
//!   embeddings and `lm_head` in `q8_2f`.
//! * `q2tp` (`q2tp-v2` profile): routed experts `w1` in `q2tp` (`encode_q2tp_v2`),
//!   routed experts `w2` in `q4tp`, dense trunk (GDP, DSA MQA, shared experts,
//!   dense FFN, latent down/up) in `q4tp`, embeddings and `lm_head` in `q8_2f`.
//!   Pass `--tensor-quant "*.experts.*.w2=q2tp"` for full 2-bit routed experts.
//! * `mxfp4`: routed experts repacked losslessly as native `mxfp4`, dense trunk
//!   and embeddings in `q8_2f`.
//! * `q8_2f`: all linear matrices in `q8_2f`.
//!
//! Routed experts are stored without their dead neurons ([`live_neurons`]; not in `mxfp4`, where regrouping the columns
//! would not be lossless), so each has its own width. `CMF_NC_FULL_EXPERTS=1` keeps them whole.
//!
//! Small / precision-critical weights (norms, wide residual logits, GDP
//! `w_decay`/`w_beta`/`conv1d`/`A_log`/`dt_bias`, indexer `wk`/`weights_proj`,
//! MoE `gate`/`router_biases`) are always kept in exact `f32`.

use crate::convert::{
    Quant, open_safetensors, quantize_2d, tensor_quant_override, to_f32, unpack_mxfp4,
    SafeTensors, TensorMeta,
};
use cortiq_core::format::{CmfHeader, CmfStreamWriter, TokenizerBundle};
use cortiq_core::mxfp4;
use cortiq_core::types::{ModelArch, QuantType, TensorDtype};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub const ARCH_NAME: &str = "mistral_large5";

/// Detect a Mistral 5 / NemoChonk checkpoint directory (`params.json` with
/// `hybrid_layer_pattern`, `gdp`, and `residual.wide_residual`).
pub fn detect_dir(dir: &Path) -> bool {
    let Ok(bytes) = std::fs::read(dir.join("params.json")) else {
        return false;
    };
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return false;
    };
    v.get("hybrid_layer_pattern").and_then(|x| x.as_str()).is_some()
        && v.get("gdp").is_some()
        && v.get("residual").and_then(|r| r.get("wide_residual")).is_some()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Profile {
    Q8,
    Q4,
    Q2,
    Mxfp4,
}

fn parse_profile(s: &str) -> anyhow::Result<Profile> {
    Ok(match s.trim().to_ascii_lowercase().as_str() {
        "q8_2f" | "q82f" | "q8" => Profile::Q8,
        "auto" | "q4tp" | "q4" => Profile::Q4,
        "q2tp" | "q2tp-v2" | "q2tp_v2" | "q2" => Profile::Q2,
        "mxfp4" | "fp4" => Profile::Mxfp4,
        other => anyhow::bail!(
            "mistral_large5: unknown --quant '{other}' (q4tp | q2tp | mxfp4 | q8_2f | auto)"
        ),
    })
}

fn profile_name(p: Profile) -> &'static str {
    match p {
        Profile::Q8 => "q8_2f",
        Profile::Q4 => "q4tp",
        Profile::Q2 => "q2tp",
        Profile::Mxfp4 => "mxfp4",
    }
}

/// Target codec for a canonical 2-D matrix name under `profile`.
fn matrix_codec(name: &str, profile: Profile) -> Quant {
    if let Some(q) = tensor_quant_override(name) {
        return q;
    }
    if name.contains(".experts.") {
        return match profile {
            Profile::Q8 => Quant::Q8_2f,
            Profile::Q4 => Quant::Q4TiledP,
            Profile::Q2 if name.ends_with(".w2.weight") => Quant::Q4TiledP,
            Profile::Q2 => Quant::Q2TiledP,
            Profile::Mxfp4 => Quant::Mxfp4,
        };
    }
    if profile == Profile::Q2 && !(name == "model.embed_tokens.weight" || name == "lm_head.weight") {
        return Quant::Q4TiledP;
    }
    Quant::Q8_2f
}

/// Precision-critical or small 2-D weights kept exact in `f32`.
fn keep_f32(name: &str) -> bool {
    name.ends_with(".mlp.gate.weight")
        || name.ends_with(".gdp.w_decay.weight")
        || name.ends_with(".gdp.w_beta.weight")
        || name.ends_with(".indexer.wk.weight")
        || name.ends_with(".indexer.weights_proj.weight")
}

#[derive(Clone, Debug, Serialize)]
struct BlockSpec {
    block_idx: usize,
    raw_mixer_idx: usize,
    raw_ffn_idx: Option<usize>,
    mixer_type: &'static str, // "gdp" | "dsa"
    ffn_type: &'static str,   // "none" | "dense" | "moe"
    use_sparse: bool,
    has_indexer: bool,
}

fn parse_blocks(pattern: &str, sharing: Option<&str>) -> anyhow::Result<Vec<BlockSpec>> {
    let sharing_vec: Vec<&str> = sharing
        .map(|s| s.split(',').map(str::trim).collect())
        .unwrap_or_default();
    if !sharing_vec.is_empty() {
        anyhow::ensure!(
            sharing_vec.len() == pattern.len(),
            "mistral_large5: dsa.sharing len {} != hybrid_layer_pattern len {}",
            sharing_vec.len(),
            pattern.len()
        );
    }

    let mut blocks: Vec<BlockSpec> = Vec::new();
    for (raw_idx, ch) in pattern.chars().enumerate() {
        match ch {
            'M' | '*' => {
                let mixer_type = if ch == 'M' { "gdp" } else { "dsa" };
                let (use_sparse, has_indexer) = if ch != '*' {
                    (false, false)
                } else if sharing_vec.is_empty() {
                    (true, true)
                } else {
                    match sharing_vec[raw_idx] {
                        "full" => (true, true),
                        "shared" => (true, false),
                        "off" => (false, false),
                        other => anyhow::bail!(
                            "mistral_large5: unknown dsa.sharing mode '{other}' at {raw_idx}"
                        ),
                    }
                };
                let block_idx = blocks.len();
                blocks.push(BlockSpec {
                    block_idx,
                    raw_mixer_idx: raw_idx,
                    raw_ffn_idx: None,
                    mixer_type,
                    ffn_type: "none",
                    use_sparse,
                    has_indexer,
                });
            }
            '-' | 'E' => {
                let last = blocks.last_mut().ok_or_else(|| {
                    anyhow::anyhow!(
                        "mistral_large5: FFN '{ch}' at {raw_idx} without preceding mixer"
                    )
                })?;
                anyhow::ensure!(
                    last.ffn_type == "none",
                    "mistral_large5: unexpected '{ch}' at {raw_idx} after FFN '{}'",
                    last.ffn_type
                );
                if ch == '-' {
                    last.ffn_type = "dense";
                    last.raw_ffn_idx = Some(raw_idx);
                } else {
                    last.ffn_type = "moe";
                    // Shortcut-MoE weights live under the preceding mixer's raw index.
                    last.raw_ffn_idx = Some(last.raw_mixer_idx);
                }
            }
            other => {
                anyhow::bail!(
                    "mistral_large5: unexpected symbol '{other}' at {raw_idx} in hybrid_layer_pattern"
                );
            }
        }
    }
    anyhow::ensure!(!blocks.is_empty(), "mistral_large5: empty hybrid_layer_pattern");
    Ok(blocks)
}

struct Sources {
    files: Vec<SafeTensors>,
    by_name: HashMap<String, (usize, usize)>,
}

impl Sources {
    fn open(dir: &Path) -> anyhow::Result<Self> {
        let mut names: Vec<_> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        names.sort();
        anyhow::ensure!(!names.is_empty(), "{}: no .safetensors files", dir.display());
        let mut files = Vec::with_capacity(names.len());
        let mut by_name = HashMap::new();
        for p in names {
            let st = open_safetensors(&p)?;
            let fi = files.len();
            for (ti, m) in st.tensors.iter().enumerate() {
                by_name.insert(m.name.clone(), (fi, ti));
            }
            files.push(st);
        }
        Ok(Self { files, by_name })
    }
}

trait TensorLookup: Sync {
    fn get(&self, name: &str) -> Option<(&SafeTensors, &TensorMeta)>;
}

impl TensorLookup for Sources {
    fn get(&self, name: &str) -> Option<(&SafeTensors, &TensorMeta)> {
        self.by_name
            .get(name)
            .map(|&(f, t)| (&self.files[f], &self.files[f].tensors[t]))
    }
}

struct SingleShard {
    st: SafeTensors,
    by_name: HashMap<String, usize>,
}

impl SingleShard {
    fn open(path: &Path) -> anyhow::Result<Self> {
        let st = open_safetensors(path)?;
        let by_name = st
            .tensors
            .iter()
            .enumerate()
            .map(|(i, m)| (m.name.clone(), i))
            .collect();
        Ok(Self { st, by_name })
    }
}

impl TensorLookup for SingleShard {
    fn get(&self, name: &str) -> Option<(&SafeTensors, &TensorMeta)> {
        self.by_name.get(name).map(|&ti| (&self.st, &self.st.tensors[ti]))
    }
}

struct PlanItem {
    group: &'static str,
    src_w: String,
    src_s: Option<String>,
    dst_name: String,
    is_matrix: bool,
    quant: Quant,
    parallel: bool,
}

struct EncodedTensor {
    group: &'static str,
    dst_name: String,
    dtype: TensorDtype,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

/// Neurons an expert's width is a multiple of: a reader needs whole groups of 32, the host's AVX kernels take eight such
/// groups at a time. Against 32 it adds 0.7 % to Flash's experts.
const LIVE_STEP: usize = 256;

/// The neurons of a routed expert that can change its output, in their order, or `None` when all are kept. An expert is
/// `w2 · relu(w1 · x)²`: a neuron whose column of `w2` is zero in every row adds nothing whatever `w1` holds. Flash has
/// 37 % of them in its first 16 MoE layers. The width stays a multiple of [`LIVE_STEP`], filled up with dead neurons.
fn live_neurons(src: &dyn TensorLookup, item: &PlanItem) -> Option<Vec<usize>> {
    if item.group != "experts" || matches!(item.quant, Quant::Mxfp4) || std::env::var_os("CMF_NC_FULL_EXPERTS").is_some() {
        return None;
    }
    let stem = item.src_w.strip_suffix(".w1.weight").or_else(|| item.src_w.strip_suffix(".w2.weight"))?;
    // both matrices are cut alike or not at all: a pair over two source files stays whole
    src.get(&format!("{stem}.w1.weight"))?;
    let (f, m) = src.get(&format!("{stem}.w2.weight"))?;
    let &[rows, packed] = m.shape.as_slice() else { return None };
    if m.dtype != "U8" || rows == 0 || packed % 16 != 0 {
        return None;
    }
    let mut seen = vec![0u8; packed];
    for row in f.bytes(m).chunks_exact(packed) {
        for (s, &b) in seen.iter_mut().zip(row) {
            *s |= b & 0x77; // without the signs: -0 is zero too
        }
    }
    let alive = |c: usize| (seen[c / 2] >> (4 * (c % 2))) & 7 != 0;
    let cols = packed * 2;
    let n = (0..cols).filter(|&c| alive(c)).count();
    let keep = n.next_multiple_of(LIVE_STEP).max(LIVE_STEP);
    if keep >= cols {
        return None;
    }
    let mut fill = keep - n;
    let kept: Vec<usize> = (0..cols)
        .filter(|&c| {
            alive(c) || {
                let take = fill > 0;
                fill -= usize::from(take);
                take
            }
        })
        .collect();
    Some(kept)
}

fn encode_item(src: &dyn TensorLookup, item: &PlanItem) -> anyhow::Result<EncodedTensor> {
    let (wf, wm) = src
        .get(&item.src_w)
        .ok_or_else(|| anyhow::anyhow!("mistral_large5: tensor {} missing", item.src_w))?;
    if !item.is_matrix || keep_f32(&item.dst_name) || matches!(item.quant, Quant::F16) {
        let v = to_f32(&wm.dtype, wf.bytes(wm))?;
        let mut b = Vec::with_capacity(v.len() * 4);
        for x in &v {
            b.extend_from_slice(&x.to_le_bytes());
        }
        return Ok(EncodedTensor {
            group: item.group,
            dst_name: item.dst_name.clone(),
            dtype: TensorDtype::F32,
            shape: wm.shape.clone(),
            bytes: b,
        });
    }
    anyhow::ensure!(
        wm.shape.len() == 2,
        "{}: expected 2-D, got {:?}",
        item.src_w,
        wm.shape
    );
    if wm.dtype == "U8" {
        let src_s = item
            .src_s
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("{}: missing weight_scale name", item.src_w))?;
        let (sf, sm) = src
            .get(src_s)
            .ok_or_else(|| anyhow::anyhow!("mistral_large5: tensor {src_s} missing"))?;
        let rows = wm.shape[0];
        let cols_packed = wm.shape[1];
        let cols = cols_packed * 2;
        anyhow::ensure!(
            sm.dtype == "U8" && sm.shape == [rows, cols / 32],
            "{src_s}: scale shape {:?} vs weight {:?}",
            sm.shape,
            wm.shape
        );
        if matches!(item.quant, Quant::Mxfp4) {
            let packed = mxfp4::repack(wf.bytes(wm), sf.bytes(sm), rows, cols)
                .map_err(|er| anyhow::anyhow!("{}: {er}", item.src_w))?;
            return Ok(EncodedTensor {
                group: item.group,
                dst_name: item.dst_name.clone(),
                dtype: TensorDtype::Mxfp4,
                shape: vec![rows, cols],
                bytes: packed,
            });
        }
        let mut vals = unpack_mxfp4(wf.bytes(wm), sf.bytes(sm), rows, cols_packed)?;
        let (mut rows, mut cols) = (rows, cols);
        if let Some(live) = live_neurons(src, item) {
            if item.src_w.ends_with(".w1.weight") {
                vals = live.iter().flat_map(|&r| &vals[r * cols..(r + 1) * cols]).copied().collect();
                rows = live.len();
            } else {
                vals = vals.chunks_exact(cols).flat_map(|row| live.iter().map(|&c| row[c])).collect();
                cols = live.len();
            }
        }
        let (dt, bytes) = quantize_2d(item.quant, &vals, rows, cols);
        return Ok(EncodedTensor {
            group: item.group,
            dst_name: item.dst_name.clone(),
            dtype: dt,
            shape: vec![rows, cols],
            bytes,
        });
    }
    let vals = to_f32(&wm.dtype, wf.bytes(wm))?;
    let (rows, cols) = (wm.shape[0], wm.shape[1]);
    if matches!(item.quant, Quant::Mxfp4) {
        anyhow::ensure!(
            cols % mxfp4::GROUP == 0,
            "{}: mxfp4 requires cols % 32 == 0, got {cols}",
            item.dst_name
        );
        let bytes = mxfp4::quantize(&vals, rows, cols);
        return Ok(EncodedTensor {
            group: item.group,
            dst_name: item.dst_name.clone(),
            dtype: TensorDtype::Mxfp4,
            shape: vec![rows, cols],
            bytes,
        });
    }
    let (dt, bytes) = quantize_2d(item.quant, &vals, rows, cols);
    Ok(EncodedTensor {
        group: item.group,
        dst_name: item.dst_name.clone(),
        dtype: dt,
        shape: vec![rows, cols],
        bytes,
    })
}

fn ensure_shard(dir: &Path, shard: &str) -> anyhow::Result<(std::path::PathBuf, bool)> {
    let local = dir.join(shard);
    if local.exists() {
        return Ok((local, false));
    }
    let repo = std::env::var("CMF_NC_HF_REPO").map_err(|_| {
        anyhow::anyhow!(
            "mistral_large5: shard {} missing and CMF_NC_HF_REPO not set",
            local.display()
        )
    })?;
    let tmp_dir = std::env::var_os("CMF_NC_TMP_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| dir.join(".hf_tmp"));
    std::fs::create_dir_all(&tmp_dir)?;
    let t_dl = std::time::Instant::now();
    eprintln!("  downloading {shard} from {repo}...");
    let py = std::env::var("CMF_NC_PYTHON").unwrap_or_else(|_| "python3".to_string());
    let status = std::process::Command::new(&py)
        .env("HF_XET_HIGH_PERFORMANCE", "1")
        .env("HF_HUB_ENABLE_HF_TRANSFER", "1")
        .args([
            "-c",
            "import sys; from huggingface_hub import hf_hub_download; hf_hub_download(sys.argv[1], sys.argv[2], local_dir=sys.argv[3])",
            &repo,
            shard,
            tmp_dir
                .to_str()
                .ok_or_else(|| anyhow::anyhow!("non-utf8 path"))?,
        ])
        .status()?;
    anyhow::ensure!(status.success(), "hf_hub_download failed for {repo}/{shard}");
    let downloaded = tmp_dir.join(shard);
    anyhow::ensure!(
        downloaded.exists(),
        "downloaded shard {} missing",
        downloaded.display()
    );
    eprintln!(
        "  downloaded {shard} in {:.1}s",
        t_dl.elapsed().as_secs_f64()
    );
    Ok((downloaded, true))
}

struct Out {
    w: CmfStreamWriter,
    census: std::collections::BTreeMap<&'static str, (usize, u64, u64)>,
    t0: std::time::Instant,
    n: usize,
}

impl Out {
    fn push(
        &mut self,
        group: &'static str,
        name: &str,
        dt: TensorDtype,
        shape: &[usize],
        bytes: &[u8],
    ) -> anyhow::Result<()> {
        self.w
            .push(name, dt, shape, bytes)
            .map_err(|e| anyhow::anyhow!("write {name}: {e}"))?;
        let e = self.census.entry(group).or_default();
        e.0 += 1;
        e.1 += shape.iter().product::<usize>() as u64;
        e.2 += bytes.len() as u64;
        self.n += 1;
        if self.n % 2000 == 0 {
            eprintln!("  {} tensors, {:.0}s", self.n, self.t0.elapsed().as_secs_f64());
        }
        Ok(())
    }
}

fn process_items(
    src: &dyn TensorLookup,
    items: &[&PlanItem],
    out: &mut Out,
) -> anyhow::Result<()> {
    let par_items: Vec<&PlanItem> = items.iter().copied().filter(|it| it.parallel).collect();
    let seq_items: Vec<&PlanItem> = items.iter().copied().filter(|it| !it.parallel).collect();
    for it in seq_items {
        let enc = encode_item(src, it)?;
        out.push(enc.group, &enc.dst_name, enc.dtype, &enc.shape, &enc.bytes)?;
    }
    if par_items.is_empty() {
        return Ok(());
    }
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .clamp(1, 64);
    for chunk in par_items.chunks((threads * 4).max(64)) {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let results: Vec<std::sync::Mutex<Option<anyhow::Result<EncodedTensor>>>> =
            (0..chunk.len()).map(|_| std::sync::Mutex::new(None)).collect();
        std::thread::scope(|s| {
            for _ in 0..threads.min(chunk.len()) {
                s.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= chunk.len() {
                        break;
                    }
                    let res = encode_item(src, chunk[i]);
                    *results[i].lock().unwrap() = Some(res);
                });
            }
        });
        for slot in results {
            let enc = slot.into_inner().unwrap().unwrap()?;
            out.push(enc.group, &enc.dst_name, enc.dtype, &enc.shape, &enc.bytes)?;
        }
    }
    Ok(())
}

fn should_ignore_source(name: &str) -> bool {
    name.starts_with("mtp")
        || name.starts_with("vision_encoder.")
        || name.starts_with("patch_merger.")
        || name.starts_with("pre_mm_projector_norm.")
        || name.starts_with("vision_language_adapter.")
        || name.ends_with(".qscale_weight")
}

/// Convert a Mistral 5 / NemoChonk checkpoint directory `dir` to `output` with `--quant quant`.
pub fn convert(dir: &Path, quant: &str, output: &str) -> anyhow::Result<()> {
    let profile = parse_profile(quant)?;
    let t0 = std::time::Instant::now();
    let params_bytes = std::fs::read(dir.join("params.json"))
        .map_err(|e| anyhow::anyhow!("{}: params.json: {e}", dir.display()))?;
    let params: serde_json::Value = serde_json::from_slice(&params_bytes)?;

    let g = |obj: &serde_json::Value, k: &str| -> anyhow::Result<usize> {
        obj.get(k)
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .ok_or_else(|| anyhow::anyhow!("mistral_large5: params.json missing {k}"))
    };
    let dim = g(&params, "dim")?;
    let hidden_dim = g(&params, "hidden_dim")?;
    let n_heads = g(&params, "n_heads")?;
    let n_kv_heads = g(&params, "n_kv_heads")?;
    let head_dim = g(&params, "head_dim")?;
    let vocab_size = g(&params, "vocab_size")?;
    let max_pos = g(&params, "max_position_embeddings")?;
    let norm_eps = params
        .get("norm_eps")
        .and_then(|v| v.as_f64())
        .unwrap_or(1e-5);
    let rope_theta = params
        .get("rope_theta")
        .and_then(|v| v.as_f64())
        .unwrap_or(10000.0);
    let pattern = params
        .get("hybrid_layer_pattern")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow::anyhow!("mistral_large5: missing hybrid_layer_pattern"))?;
    let sharing = params
        .get("dsa")
        .and_then(|d| d.get("sharing"))
        .and_then(|v| v.as_str());
    let blocks = parse_blocks(pattern, sharing)?;

    let moe = params
        .get("moe")
        .ok_or_else(|| anyhow::anyhow!("mistral_large5: missing moe"))?;
    let num_experts = g(moe, "num_experts")?;
    let top_k = g(moe, "num_experts_per_tok")?;
    let expert_hidden_dim = g(moe, "expert_hidden_dim")?;
    let num_shared = g(moe, "num_shared_experts")?;
    let latent_dim = g(moe, "expert_latent_dim")?;
    let routed_scale = moe
        .get("routed_scale")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0);
    let router_bias_space = moe
        .get("router_bias_space")
        .and_then(|v| v.as_str())
        .unwrap_or("logit");

    let gdp = params
        .get("gdp")
        .ok_or_else(|| anyhow::anyhow!("mistral_large5: missing gdp"))?;
    let _gdp_qk_heads = g(gdp, "n_qk_heads")?;
    let _gdp_v_heads = g(gdp, "n_v_heads")?;
    let _gdp_conv = g(gdp, "conv_kernel_size")?;

    let num_moe_blocks = blocks.iter().filter(|b| b.ffn_type == "moe").count();
    let n_out_estimate = num_moe_blocks * (2 * num_experts + 24) + blocks.len() * 24 + 32;
    let gap = CmfStreamWriter::head_reserve_for(n_out_estimate, 64);

    let mut plan: Vec<PlanItem> = Vec::with_capacity(n_out_estimate);
    let push_f32 = |plan: &mut Vec<PlanItem>, src_w: String, dst_name: String| {
        plan.push(PlanItem {
            group: "skeleton",
            src_w,
            src_s: None,
            dst_name,
            is_matrix: false,
            quant: Quant::Q8_2f,
            parallel: false,
        });
    };
    let push_mat = |plan: &mut Vec<PlanItem>,
                    group: &'static str,
                    src_w: String,
                    src_s: Option<String>,
                    dst_name: String,
                    parallel: bool| {
        let q = matrix_codec(&dst_name, profile);
        plan.push(PlanItem {
            group,
            src_w,
            src_s,
            dst_name,
            is_matrix: true,
            quant: q,
            parallel,
        });
    };

    // ---- Globals
    for (srcn, dst) in [
        ("tok_embeddings.weight", "model.embed_tokens.weight"),
        ("output.weight", "lm_head.weight"),
    ] {
        push_mat(&mut plan, "skeleton", srcn.to_string(), None, dst.to_string(), false);
    }
    for (srcn, dst) in [
        ("norm.weight", "model.norm.weight"),
        (
            "wide_residual_readout.read_logit",
            "model.wide_residual_readout.read_logit",
        ),
    ] {
        push_f32(&mut plan, srcn.to_string(), dst.to_string());
    }

    // ---- Decoder blocks
    for blk in &blocks {
        let b = blk.block_idx;
        let rm = blk.raw_mixer_idx;
        let rp = format!("layers.{rm}.");
        let dp = format!("model.layers.{b}.");

        for (srcn, dst) in [
            ("attention_connection.reader.read_logit", "attn_wr.read_logit"),
            ("attention_connection.writer.write_logit", "attn_wr.write_logit"),
            (
                "attention_connection.writer.discount.retention_logit",
                "attn_wr.retention_logit",
            ),
            ("attention_norm.weight", "input_layernorm.weight"),
        ] {
            push_f32(&mut plan, format!("{rp}{srcn}"), format!("{dp}{dst}"));
        }

        if blk.mixer_type == "gdp" {
            for proj in ["wq", "wk", "wv", "wo", "wo_gate"] {
                push_mat(
                    &mut plan,
                    "skeleton",
                    format!("{rp}attention.{proj}.weight"),
                    None,
                    format!("{dp}gdp.{proj}.weight"),
                    false,
                );
            }
            for (srcn, dst) in [
                ("attention.w_decay.weight", "gdp.w_decay.weight"),
                ("attention.w_beta.weight", "gdp.w_beta.weight"),
                ("attention.q_conv1d.weight", "gdp.q_conv1d.weight"),
                ("attention.k_conv1d.weight", "gdp.k_conv1d.weight"),
                ("attention.v_conv1d.weight", "gdp.v_conv1d.weight"),
                ("attention.o_norm.weight", "gdp.o_norm.weight"),
                ("attention.decay.A_log", "gdp.A_log"),
                ("attention.decay.dt_bias", "gdp.dt_bias"),
            ] {
                push_f32(&mut plan, format!("{rp}{srcn}"), format!("{dp}{dst}"));
            }
        } else {
            for proj in ["wq", "wk", "wv", "wo"] {
                push_mat(
                    &mut plan,
                    "skeleton",
                    format!("{rp}attention.{proj}.weight"),
                    None,
                    format!("{dp}self_attn.{proj}.weight"),
                    false,
                );
            }
            if blk.has_indexer {
                push_mat(
                    &mut plan,
                    "skeleton",
                    format!("{rp}attention.indexer.wq_b.weight"),
                    None,
                    format!("{dp}self_attn.indexer.wq_b.weight"),
                    false,
                );
                for (srcn, dst) in [
                    ("attention.indexer.wk.weight", "self_attn.indexer.wk.weight"),
                    (
                        "attention.indexer.weights_proj.weight",
                        "self_attn.indexer.weights_proj.weight",
                    ),
                    (
                        "attention.indexer.q_input_norm.weight",
                        "self_attn.indexer.q_input_norm.weight",
                    ),
                    (
                        "attention.indexer.q_input_norm.bias",
                        "self_attn.indexer.q_input_norm.bias",
                    ),
                    ("attention.indexer.k_norm.weight", "self_attn.indexer.k_norm.weight"),
                    ("attention.indexer.k_norm.bias", "self_attn.indexer.k_norm.bias"),
                ] {
                    push_f32(&mut plan, format!("{rp}{srcn}"), format!("{dp}{dst}"));
                }
            }
        }

        if blk.ffn_type == "none" {
            continue;
        }
        let rf = blk.raw_ffn_idx.expect("raw_ffn_idx set");
        let fp = format!("layers.{rf}.");
        for (srcn, dst) in [
            ("ffn_connection.reader.read_logit", "ffn_wr.read_logit"),
            ("ffn_connection.writer.write_logit", "ffn_wr.write_logit"),
            (
                "ffn_connection.writer.discount.retention_logit",
                "ffn_wr.retention_logit",
            ),
            ("ffn_norm.weight", "post_attention_layernorm.weight"),
        ] {
            push_f32(&mut plan, format!("{fp}{srcn}"), format!("{dp}{dst}"));
        }

        if blk.ffn_type == "dense" {
            for wname in ["w1", "w2"] {
                push_mat(
                    &mut plan,
                    "skeleton",
                    format!("{fp}ffn.ffn.{wname}.weight"),
                    None,
                    format!("{dp}mlp.{wname}.weight"),
                    false,
                );
            }
            continue;
        }

        for (srcn, dst) in [
            ("shortcut_moe_reader.read_logit", "mlp.shortcut_read_logit"),
            ("shortcut_moe_pre_norm.weight", "mlp.shortcut_norm.weight"),
            ("gate.weight", "mlp.gate.weight"),
            ("router_biases", "mlp.router_biases"),
            ("routed_expert_norm.weight", "mlp.routed_expert_norm.weight"),
        ] {
            push_f32(&mut plan, format!("{fp}{srcn}"), format!("{dp}{dst}"));
        }
        for (srcn, dst) in [
            ("routed_expert_down_proj.weight", "mlp.routed_expert_down_proj.weight"),
            ("routed_expert_up_proj.weight", "mlp.routed_expert_up_proj.weight"),
            ("shared_experts.w1.weight", "mlp.shared_experts.w1.weight"),
            ("shared_experts.w2.weight", "mlp.shared_experts.w2.weight"),
        ] {
            push_mat(
                &mut plan,
                "skeleton",
                format!("{fp}{srcn}"),
                None,
                format!("{dp}{dst}"),
                false,
            );
        }
        for e in 0..num_experts {
            for wname in ["w1", "w2"] {
                let src_w = format!("{fp}experts.{e}.{wname}.weight");
                let src_s = format!("{fp}experts.{e}.{wname}.weight_scale");
                let dst_w = format!("{dp}mlp.experts.{e}.{wname}.weight");
                push_mat(&mut plan, "experts", src_w, Some(src_s), dst_w, true);
            }
        }
    }

    let vocab = std::fs::read(dir.join("tekken.json"))
        .map_err(|e| anyhow::anyhow!("{}: tekken.json: {e}", dir.display()))?;

    let tmp = format!("{output}.part");
    let w = CmfStreamWriter::new(&tmp, gap).map_err(|e| anyhow::anyhow!("create {tmp}: {e}"))?;
    let mut out = Out {
        w,
        census: Default::default(),
        t0,
        n: 0,
    };

    let idx_path = dir.join("consolidated.safetensors.index.json");
    if idx_path.exists() {
        #[derive(serde::Deserialize)]
        struct StIndex {
            weight_map: HashMap<String, String>,
        }
        let idx_bytes = std::fs::read(&idx_path)?;
        let st_idx: StIndex = serde_json::from_slice(&idx_bytes)?;
        let mut consumed: HashSet<String> = HashSet::with_capacity(plan.len() * 2);
        let mut by_shard: std::collections::BTreeMap<String, Vec<&PlanItem>> = Default::default();
        for it in &plan {
            let shard = st_idx
                .weight_map
                .get(&it.src_w)
                .ok_or_else(|| anyhow::anyhow!("mistral_large5: tensor {} missing from index", it.src_w))?;
            consumed.insert(it.src_w.clone());
            if let Some(ref sname) = it.src_s {
                if let Some(s_shard) = st_idx.weight_map.get(sname) {
                    anyhow::ensure!(
                        s_shard == shard,
                        "mistral_large5: split scale {sname} ({s_shard}) vs weight {} ({shard})",
                        it.src_w
                    );
                    consumed.insert(sname.clone());
                }
            }
            by_shard.entry(shard.clone()).or_default().push(it);
        }
        let mut left: Vec<&String> = st_idx
            .weight_map
            .keys()
            .filter(|k| !consumed.contains(*k) && !should_ignore_source(k))
            .collect();
        left.sort();
        anyhow::ensure!(
            left.is_empty(),
            "mistral_large5: source tensors left unpacked: {:?}",
            &left[..left.len().min(20)]
        );
        let total_shards = by_shard.len();
        for (si, (shard_name, items)) in by_shard.into_iter().enumerate() {
            let (shard_path, is_tmp) = ensure_shard(dir, &shard_name)?;
            {
                let shard = SingleShard::open(&shard_path)?;
                process_items(&shard, &items, &mut out)?;
            }
            if is_tmp {
                let _ = std::fs::remove_file(&shard_path);
                if let Some(custom) = std::env::var_os("CMF_NC_TMP_DIR") {
                    let _ = std::fs::remove_dir_all(std::path::PathBuf::from(custom).join(".cache"));
                } else {
                    let _ = std::fs::remove_dir_all(dir.join(".hf_tmp"));
                }
            }
            eprintln!(
                "  shard {}/{} ({shard_name}) done, {:.0}s",
                si + 1,
                total_shards,
                t0.elapsed().as_secs_f64()
            );
        }
    } else {
        let src = Sources::open(dir)?;
        let mut consumed: HashSet<String> = HashSet::with_capacity(plan.len() * 2);
        for it in &plan {
            anyhow::ensure!(
                src.by_name.contains_key(&it.src_w),
                "mistral_large5: tensor {} missing",
                it.src_w
            );
            consumed.insert(it.src_w.clone());
            if let Some(ref sname) = it.src_s {
                if src.by_name.contains_key(sname) {
                    consumed.insert(sname.clone());
                }
            }
        }
        let mut left: Vec<&String> = src
            .by_name
            .keys()
            .filter(|k| !consumed.contains(*k) && !should_ignore_source(k))
            .collect();
        left.sort();
        anyhow::ensure!(
            left.is_empty(),
            "mistral_large5: source tensors left unpacked: {:?}",
            &left[..left.len().min(20)]
        );
        let refs: Vec<&PlanItem> = plan.iter().collect();
        process_items(&src, &refs, &mut out)?;
    }

    for (grp, (n, wts, b)) in &out.census {
        eprintln!(
            "  {grp}: {n} tensors, {:.2} B weights -> {:.2} GB",
            *wts as f64 / 1e9,
            *b as f64 / 1e9
        );
    }

    let arch: ModelArch = serde_json::from_value(serde_json::json!({
        "arch_name": ARCH_NAME,
        "hidden_size": dim,
        "intermediate_size": hidden_dim,
        "num_layers": blocks.len(),
        "num_attention_heads": n_heads,
        "num_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "layer_types": vec!["FullAttention"; blocks.len()],
        "rms_norm_eps": norm_eps,
        "rope_theta": rope_theta,
        "tie_word_embeddings": params.get("tied_embeddings").and_then(|v| v.as_bool()).unwrap_or(false),
        "max_position_embeddings": max_pos,
        "linear_conv_kernel_dim": null,
        "linear_num_key_heads": null,
        "linear_num_value_heads": null,
        "moe": {
            "num_experts": num_experts,
            "top_k": top_k,
            "moe_intermediate_size": expert_hidden_dim,
            "norm_topk_prob": true,
            "shared_expert_intermediate_size": expert_hidden_dim * num_shared,
            "router_sigmoid": true,
            "routed_scaling_factor": routed_scale,
            "latent_dim": latent_dim,
        },
    }))?;

    let provenance = serde_json::json!({
        "source": dir.display().to_string(),
        "base_model": "mistralai/NemoChonk",
        "quant": profile_name(profile),
        "router_bias_space": router_bias_space,
        "mistral_large5": {
            "params": params,
            "blocks": blocks,
        },
    });
    let bundle = TokenizerBundle {
        chat_template: None,
        eos_token_ids: vec![2],
        bos_token_id: Some(1),
        pad_token_id: Some(11),
    };
    let header = CmfHeader {
        format: "cmf".into(),
        version: cortiq_core::CMF_VERSION,
        arch,
        quant_type: match profile {
            Profile::Q8 => QuantType::Q8_2f,
            Profile::Q4 | Profile::Q2 | Profile::Mxfp4 => QuantType::Q4Block,
        },
        provenance: Some(provenance),
        tokenizer_config: Some(bundle),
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
    let count = out.w.tensor_count();
    out.w
        .finish(&header, None, Some(&vocab))
        .map_err(|e| anyhow::anyhow!("finish {tmp}: {e}"))?;
    std::fs::rename(&tmp, output)?;
    let size = std::fs::metadata(output)?.len();
    eprintln!(
        "{output}: {count} tensors, {:.2} GB ({}) in {:.0}s",
        size as f64 / 1e9,
        profile_name(profile),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn hf_token() -> Option<String> {
    if let Some(t) = crate::convert::hf_token_from_env() {
        return Some(t);
    }
    let home = std::env::var_os("HOME").map(std::path::PathBuf::from)?;
    let tok = std::fs::read_to_string(home.join(".cache/huggingface/token")).ok()?;
    let trimmed = tok.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

fn http_get_range(
    agent: &ureq::Agent,
    url: &str,
    token: Option<&str>,
    start: u64,
    end: u64,
) -> anyhow::Result<Vec<u8>> {
    use std::io::Read;
    let range_hdr = format!("bytes={}-{}", start, end - 1);
    for attempt in 0..5u32 {
        let mut req = agent.get(url).set("Range", &range_hdr);
        if let Some(tok) = token {
            req = req.set("Authorization", &format!("Bearer {tok}"));
        }
        match req.call() {
            Ok(resp) => {
                let mut buf = Vec::with_capacity((end - start) as usize);
                resp.into_reader().read_to_end(&mut buf)?;
                anyhow::ensure!(
                    buf.len() as u64 == end - start,
                    "short range read {start}..{end}: got {} bytes",
                    buf.len()
                );
                return Ok(buf);
            }
            Err(e) if attempt < 4 => {
                eprintln!("  range {start}..{end} retry {}: {e}", attempt + 1);
                std::thread::sleep(std::time::Duration::from_millis(500 * (1u64 << attempt)));
            }
            Err(e) => return Err(anyhow::anyhow!("HTTP range {start}..{end} {url}: {e}")),
        }
    }
    unreachable!()
}

fn is_vision_source(name: &str) -> bool {
    name.starts_with("vision_encoder.")
        || name.starts_with("patch_merger.")
        || name.starts_with("pre_mm_projector_norm.")
        || name.starts_with("vision_language_adapter.")
}

fn map_vision_tensor_name(src_name: &str) -> Option<(String, bool)> {
    // Returns `(canonical_dst_name, keep_f32)`.
    if src_name == "vision_encoder.patch_conv.weight" {
        return Some(("vis.patch_conv.weight".into(), false));
    }
    if src_name == "vision_encoder.ln_pre.weight" {
        return Some(("vis.ln_pre.weight".into(), true));
    }
    if src_name == "pre_mm_projector_norm.weight" {
        return Some(("vis.pre_mm_projector_norm.weight".into(), true));
    }
    if src_name == "patch_merger.merging_layer.weight" {
        return Some(("vis.patch_merger.merging_layer.weight".into(), false));
    }
    if let Some(rest) = src_name.strip_prefix("vision_encoder.transformer.layers.") {
        let keep_f32 = rest.ends_with(".attention_norm.weight") || rest.ends_with(".ffn_norm.weight");
        return Some((format!("vis.layers.{rest}"), keep_f32));
    }
    if let Some(rest) = src_name.strip_prefix("vision_language_adapter.") {
        return Some((format!("vis.adapter.{rest}"), false));
    }
    None
}

struct VisionSpan<'a> {
    name: &'a str,
    dtype: String,
    shape: Vec<usize>,
    off0: u64,
    off1: u64,
}

fn fetch_shard_range(
    repo: &str,
    shard: &str,
    wanted: &[&str],
    label: &str,
) -> anyhow::Result<Vec<(String, String, Vec<usize>, Vec<u8>)>> {
    let url = format!("https://huggingface.co/{repo}/resolve/main/{shard}");
    let tok = hf_token();
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(std::time::Duration::from_secs(30))
        .timeout_read(std::time::Duration::from_secs(180))
        .build();
    let hdr_len_bytes = http_get_range(&agent, &url, tok.as_deref(), 0, 8)?;
    let hdr_len = u64::from_le_bytes(hdr_len_bytes[..8].try_into()?);
    anyhow::ensure!(
        hdr_len > 0 && hdr_len < 128 * 1024 * 1024,
        "unexpected safetensors header len {hdr_len} in {shard}"
    );
    let hdr_raw = http_get_range(&agent, &url, tok.as_deref(), 8, 8 + hdr_len)?;
    let hdr: serde_json::Value = serde_json::from_slice(&hdr_raw)?;
    let obj = hdr
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("invalid safetensors header object in {shard}"))?;
    let base = 8 + hdr_len;
    let wanted_set: HashSet<&str> = wanted.iter().copied().collect();
    let mut spans: Vec<VisionSpan<'_>> = Vec::with_capacity(wanted.len());
    for (name, val) in obj {
        if !wanted_set.contains(name.as_str()) {
            continue;
        }
        let dtype = val
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow::anyhow!("missing dtype for {name}"))?
            .to_string();
        let shape: Vec<usize> = val
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow::anyhow!("missing shape for {name}"))?
            .iter()
            .filter_map(|x| x.as_u64().map(|u| u as usize))
            .collect();
        let offs = val
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow::anyhow!("missing data_offsets for {name}"))?;
        let off0 = offs.first().and_then(|v| v.as_u64()).unwrap_or(0) + base;
        let off1 = offs.get(1).and_then(|v| v.as_u64()).unwrap_or(0) + base;
        spans.push(VisionSpan { name: name.as_str(), dtype, shape, off0, off1 });
    }
    anyhow::ensure!(
        spans.len() == wanted_set.len(),
        "{shard}: expected {} {label} tensors, header had {}",
        wanted_set.len(),
        spans.len()
    );
    spans.sort_by_key(|s| s.off0);

    // Coalesce nearby/adjacent byte ranges into <= 64 MiB HTTP range requests.
    const MAX_GAP: u64 = 1024 * 1024;
    const MAX_CHUNK: u64 = 64 * 1024 * 1024;
    let mut groups: Vec<(u64, u64, Vec<usize>)> = Vec::new();
    for (idx, sp) in spans.iter().enumerate() {
        if let Some(last) = groups.last_mut() {
            let new_end = last.1.max(sp.off1);
            if sp.off0 <= last.1 + MAX_GAP && new_end - last.0 <= MAX_CHUNK {
                last.1 = new_end;
                last.2.push(idx);
                continue;
            }
        }
        groups.push((sp.off0, sp.off1, vec![idx]));
    }
    let total_bytes: u64 = groups.iter().map(|g| g.1 - g.0).sum();
    eprintln!(
        "  streaming {} {label} tensors from {repo}/{shard} ({:.2} GB in {} range requests)...",
        spans.len(),
        total_bytes as f64 / 1e9,
        groups.len()
    );
    let mut fetched = 0u64;
    let mut out = Vec::with_capacity(spans.len());
    for (gi, (g0, g1, idxs)) in groups.iter().enumerate() {
        let buf = http_get_range(&agent, &url, tok.as_deref(), *g0, *g1)?;
        fetched += buf.len() as u64;
        if gi % 8 == 0 || gi + 1 == groups.len() {
            eprintln!("  {label} fetch: {:.2}/{:.2} GB", fetched as f64 / 1e9, total_bytes as f64 / 1e9);
        }
        for &idx in idxs {
            let sp = &spans[idx];
            let rel0 = (sp.off0 - g0) as usize;
            let rel1 = (sp.off1 - g0) as usize;
            out.push((sp.name.to_string(), sp.dtype.clone(), sp.shape.clone(), buf[rel0..rel1].to_vec()));
        }
    }
    Ok(out)
}

/// Write the Mistral 5 / NemoChonk Pixtral vision sidecar (`.vision.cmf`) from a checkpoint directory.
/// If source safetensors shards are absent locally and `CMF_NC_HF_REPO` is set, only the vision byte
/// spans are fetched via HTTP Range requests (~3.4 GB instead of full shards).
pub fn write_vision_sidecar(dir: &Path, output: &Path) -> anyhow::Result<std::path::PathBuf> {
    let t0 = std::time::Instant::now();
    let params_bytes = std::fs::read(dir.join("params.json"))
        .map_err(|e| anyhow::anyhow!("{}: params.json: {e}", dir.display()))?;
    let params: serde_json::Value = serde_json::from_slice(&params_bytes)?;
    let vis = params
        .get("vision_encoder")
        .ok_or_else(|| anyhow::anyhow!("mistral_large5: params.json missing vision_encoder"))?;
    let text_dim = params
        .get("dim")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| anyhow::anyhow!("mistral_large5: params.json missing dim"))? as usize;
    let norm_eps = params.get("norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-5);

    let idx_path = dir.join("consolidated.safetensors.index.json");
    let mut shard_tensors: std::collections::BTreeMap<String, Vec<String>> = std::collections::BTreeMap::new();
    let single = dir.join("consolidated-00001-of-00001.safetensors");
    if idx_path.exists() {
        let idx: serde_json::Value = serde_json::from_slice(&std::fs::read(&idx_path)?)?;
        let wm = idx
            .get("weight_map")
            .and_then(|m| m.as_object())
            .ok_or_else(|| anyhow::anyhow!("consolidated.safetensors.index.json missing weight_map"))?;
        for (name, file) in wm {
            if is_vision_source(name) {
                let f = file
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("non-string shard name for {name}"))?;
                shard_tensors.entry(f.to_string()).or_default().push(name.clone());
            }
        }
    } else if single.exists() {
        let st = open_safetensors(&single)?;
        let names: Vec<String> = st
            .tensors
            .iter()
            .filter(|m| is_vision_source(&m.name))
            .map(|m| m.name.clone())
            .collect();
        shard_tensors.insert("consolidated-00001-of-00001.safetensors".into(), names);
    } else {
        anyhow::bail!("mistral_large5 vision: neither index nor single shard in {}", dir.display());
    }
    anyhow::ensure!(
        !shard_tensors.is_empty(),
        "mistral_large5 vision: no vision tensors found in {}",
        dir.display()
    );

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let tmp = output.with_file_name(format!(
        "{}.part",
        output.file_name().and_then(|s| s.to_str()).unwrap_or("vision.cmf")
    ));
    let n_vis_est: usize = shard_tensors.values().map(Vec::len).sum::<usize>() + 4;
    let gap = CmfStreamWriter::head_reserve_for(n_vis_est, 64);
    let mut writer = CmfStreamWriter::new(&tmp, gap).map_err(|e| anyhow::anyhow!("create {}: {e}", tmp.display()))?;
    let mut entries: Vec<(String, TensorDtype, Vec<usize>, Vec<u8>)> = Vec::new();
    let repo_opt = std::env::var("CMF_NC_HF_REPO").ok().filter(|s| !s.trim().is_empty());

    for (shard, names) in &shard_tensors {
        let local = dir.join(shard);
        if local.exists() {
            let st = open_safetensors(&local)?;
            for name in names {
                let meta = st
                    .tensors
                    .iter()
                    .find(|t| t.name == *name)
                    .ok_or_else(|| anyhow::anyhow!("{shard}: missing {name}"))?;
                let (dst_name, keep_f32) = map_vision_tensor_name(name)
                    .ok_or_else(|| anyhow::anyhow!("unrecognized vision tensor {name}"))?;
                let vals = to_f32(&meta.dtype, st.bytes(meta))?;
                anyhow::ensure!(vals.iter().all(|v| v.is_finite()), "vision tensor {name} has non-finite values");
                let (dt, bytes) = if keep_f32 {
                    (TensorDtype::F32, vals.iter().flat_map(|v| v.to_le_bytes()).collect())
                } else {
                    (TensorDtype::F16, crate::convert::encode_f16(&vals))
                };
                entries.push((dst_name, dt, meta.shape.clone(), bytes));
            }
        } else if let Some(ref repo) = repo_opt {
            let refs: Vec<&str> = names.iter().map(String::as_str).collect();
            let raw_list = fetch_shard_range(repo, shard, &refs, "vision")?;
            for (name, dtype, shape, raw) in raw_list {
                let (dst_name, keep_f32) = map_vision_tensor_name(&name)
                    .ok_or_else(|| anyhow::anyhow!("unrecognized vision tensor {name}"))?;
                let vals = to_f32(&dtype, &raw)?;
                anyhow::ensure!(vals.iter().all(|v| v.is_finite()), "vision tensor {name} has non-finite values");
                let (dt, bytes) = if keep_f32 {
                    (TensorDtype::F32, vals.iter().flat_map(|v| v.to_le_bytes()).collect())
                } else {
                    (TensorDtype::F16, crate::convert::encode_f16(&vals))
                };
                entries.push((dst_name, dt, shape, bytes));
            }
        } else {
            anyhow::bail!("mistral_large5 vision: shard {shard} missing and CMF_NC_HF_REPO not set");
        }
    }

    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let n_vis = entries.len();
    for (name, dt, shape, bytes) in entries {
        writer.push(&name, dt, &shape, &bytes).map_err(|e| anyhow::anyhow!("write {name}: {e}"))?;
    }

    let mut cfg_val = vis.clone();
    if let Some(obj) = cfg_val.as_object_mut() {
        obj.insert("text_dim".into(), serde_json::json!(text_dim));
        obj.insert("norm_eps".into(), serde_json::json!(norm_eps));
        obj.entry("image_mean").or_insert_with(|| serde_json::json!([0.48145466, 0.4578275, 0.40821073]));
        obj.entry("image_std").or_insert_with(|| serde_json::json!([0.26862954, 0.26130258, 0.27577711]));
        obj.entry("rescale_factor").or_insert_with(|| serde_json::json!(1.0 / 255.0));
    }
    let cfg_bytes = serde_json::to_vec(&cfg_val)?;
    writer
        .push("vis.config_json", TensorDtype::U8, &[cfg_bytes.len()], &cfg_bytes)
        .map_err(|e| anyhow::anyhow!("write vis.config_json: {e}"))?;

    let arch: ModelArch = serde_json::from_value(serde_json::json!({
        "arch_name": ARCH_NAME,
        "hidden_size": vis.get("hidden_size").and_then(|v| v.as_u64()).unwrap_or(2048),
        "intermediate_size": vis.get("intermediate_size").and_then(|v| v.as_u64()).unwrap_or(6144),
        "num_layers": vis.get("num_hidden_layers").and_then(|v| v.as_u64()).unwrap_or(30),
        "num_attention_heads": vis.get("num_attention_heads").and_then(|v| v.as_u64()).unwrap_or(16),
        "num_kv_heads": vis.get("num_attention_heads").and_then(|v| v.as_u64()).unwrap_or(16),
        "head_dim": vis.get("hidden_size").and_then(|v| v.as_u64()).unwrap_or(2048)
            / vis.get("num_attention_heads").and_then(|v| v.as_u64()).unwrap_or(16).max(1),
        "vocab_size": params.get("vocab_size").and_then(|v| v.as_u64()).unwrap_or(262144),
        "layer_types": Vec::<String>::new(),
        "rms_norm_eps": norm_eps,
        "rope_theta": vis.get("rope_theta").and_then(|v| v.as_f64()).unwrap_or(10000.0),
        "tie_word_embeddings": false,
        "max_position_embeddings": params.get("max_position_embeddings").and_then(|v| v.as_u64()).unwrap_or(131072),
    }))?;
    let source_shards: Vec<String> = shard_tensors.keys().cloned().collect();
    let provenance = serde_json::json!({
        "kind": "nemochonk_vision_sidecar",
        "source": repo_opt.unwrap_or_else(|| dir.display().to_string()),
        "source_files": source_shards,
        "nemochonk_vision": cfg_val,
        "converter": format!("cortiq {}", env!("CARGO_PKG_VERSION")),
    });
    let header = CmfHeader {
        format: "cmf".into(),
        version: cortiq_core::CMF_VERSION,
        arch,
        quant_type: QuantType::F16,
        provenance: Some(provenance),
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
    writer.finish(&header, None, None).map_err(|e| anyhow::anyhow!("finish {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, output)?;
    let size = std::fs::metadata(output)?.len();
    eprintln!(
        "{}: {n_vis} vision tensors + config, {:.2} GB (F16) in {:.1}s",
        output.display(),
        size as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );
    Ok(output.to_path_buf())
}

fn is_mtp_source(name: &str) -> bool {
    name.starts_with("mtp_layers.0.")
        || matches!(
            name,
            "mtp_linear.weight" | "mtp_norm.weight" | "mtp_norm_e.weight" | "mtp_norm_h.weight"
        )
}

/// Returns `(canonical_name, is_matrix)` for a NemoChonk MTP source tensor, or `None` for sidecar
/// companion tensors (`*.weight_scale`, `*.qscale_weight`).
fn map_mtp_tensor_name(name: &str) -> Option<(String, bool)> {
    if name.ends_with(".weight_scale") || name.ends_with(".qscale_weight") {
        return None;
    }
    match name {
        "mtp_linear.weight" => return Some(("mtp.linear.weight".into(), true)),
        "mtp_norm.weight" => return Some(("mtp.norm.weight".into(), false)),
        "mtp_norm_e.weight" => return Some(("mtp.norm_e.weight".into(), false)),
        "mtp_norm_h.weight" => return Some(("mtp.norm_h.weight".into(), false)),
        _ => {}
    }
    let rest = name.strip_prefix("mtp_layers.0.")?;
    match rest {
        "attention_norm.weight" => Some(("mtp.0.attention_norm.weight".into(), false)),
        "ffn_norm.weight" => Some(("mtp.0.ffn_norm.weight".into(), false)),
        "gate.weight" => Some(("mtp.0.mlp.gate.weight".into(), false)),
        "router_biases" => Some(("mtp.0.mlp.router_biases".into(), false)),
        "routed_expert_norm.weight" => Some(("mtp.0.mlp.routed_expert_norm.weight".into(), false)),
        "routed_expert_down_proj.weight" => Some(("mtp.0.mlp.routed_expert_down_proj.weight".into(), true)),
        "routed_expert_up_proj.weight" => Some(("mtp.0.mlp.routed_expert_up_proj.weight".into(), true)),
        "shared_experts.w1.weight" => Some(("mtp.0.mlp.shared_experts.w1.weight".into(), true)),
        "shared_experts.w2.weight" => Some(("mtp.0.mlp.shared_experts.w2.weight".into(), true)),
        "attention.wq.weight" => Some(("mtp.0.self_attn.wq.weight".into(), true)),
        "attention.wk.weight" => Some(("mtp.0.self_attn.wk.weight".into(), true)),
        "attention.wv.weight" => Some(("mtp.0.self_attn.wv.weight".into(), true)),
        "attention.wo.weight" => Some(("mtp.0.self_attn.wo.weight".into(), true)),
        "attention.indexer.wq_b.weight" => Some(("mtp.0.self_attn.indexer.wq_b.weight".into(), true)),
        "attention.indexer.wk.weight" => Some(("mtp.0.self_attn.indexer.wk.weight".into(), false)),
        "attention.indexer.weights_proj.weight" => Some(("mtp.0.self_attn.indexer.weights_proj.weight".into(), false)),
        "attention.indexer.q_input_norm.weight" => Some(("mtp.0.self_attn.indexer.q_input_norm.weight".into(), false)),
        "attention.indexer.q_input_norm.bias" => Some(("mtp.0.self_attn.indexer.q_input_norm.bias".into(), false)),
        "attention.indexer.k_norm.weight" => Some(("mtp.0.self_attn.indexer.k_norm.weight".into(), false)),
        "attention.indexer.k_norm.bias" => Some(("mtp.0.self_attn.indexer.k_norm.bias".into(), false)),
        other if other.starts_with("experts.") => Some((format!("mtp.0.mlp.{other}"), true)),
        _ => None,
    }
}

/// Write the Mistral 5 / NemoChonk native depth-3 MTP sidecar (`.mtp.cmf`).
/// If source safetensors shards are absent locally and `CMF_NC_HF_REPO` is set, only the MTP byte
/// spans are fetched via HTTP Range requests (~6.52 GB instead of full shards).
pub fn write_mtp_sidecar(dir: &Path, quant: &str, output: &Path) -> anyhow::Result<std::path::PathBuf> {
    let t0 = std::time::Instant::now();
    let profile = parse_profile(quant)?;
    let params_bytes = std::fs::read(dir.join("params.json"))
        .map_err(|e| anyhow::anyhow!("{}: params.json: {e}", dir.display()))?;
    let params: serde_json::Value = serde_json::from_slice(&params_bytes)?;
    let mtp_cfg = params
        .get("mtp")
        .ok_or_else(|| anyhow::anyhow!("mistral_large5: params.json missing mtp section"))?;
    let dim = params
        .get("dim")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| anyhow::anyhow!("mistral_large5: params.json missing dim"))? as usize;
    let norm_eps = params.get("norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-5);
    let depth = mtp_cfg.get("depth").and_then(|v| v.as_u64()).unwrap_or(3) as usize;

    let idx_path = dir.join("consolidated.safetensors.index.json");
    let mut shard_tensors: std::collections::BTreeMap<String, Vec<String>> = std::collections::BTreeMap::new();
    let single = dir.join("consolidated-00001-of-00001.safetensors");
    if idx_path.exists() {
        let idx: serde_json::Value = serde_json::from_slice(&std::fs::read(&idx_path)?)?;
        let wm = idx
            .get("weight_map")
            .and_then(|m| m.as_object())
            .ok_or_else(|| anyhow::anyhow!("consolidated.safetensors.index.json missing weight_map"))?;
        for (name, file) in wm {
            if is_mtp_source(name) {
                let f = file
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("non-string shard name for {name}"))?;
                shard_tensors.entry(f.to_string()).or_default().push(name.clone());
            }
        }
    } else if single.exists() {
        let st = open_safetensors(&single)?;
        let names: Vec<String> = st
            .tensors
            .iter()
            .filter(|m| is_mtp_source(&m.name))
            .map(|m| m.name.clone())
            .collect();
        shard_tensors.insert("consolidated-00001-of-00001.safetensors".into(), names);
    } else {
        anyhow::bail!("mistral_large5 mtp: neither index nor single shard in {}", dir.display());
    }
    anyhow::ensure!(
        !shard_tensors.is_empty(),
        "mistral_large5 mtp: no mtp tensors found in {}",
        dir.display()
    );

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let tmp = output.with_file_name(format!(
        "{}.part",
        output.file_name().and_then(|s| s.to_str()).unwrap_or("mtp.cmf")
    ));

    let repo_opt = std::env::var("CMF_NC_HF_REPO").ok().filter(|s| !s.trim().is_empty());
    let mut raw_map: HashMap<String, (String, Vec<usize>, Vec<u8>)> = HashMap::new();
    for (shard, names) in &shard_tensors {
        let local = dir.join(shard);
        if local.exists() {
            let st = open_safetensors(&local)?;
            for name in names {
                let meta = st
                    .tensors
                    .iter()
                    .find(|t| t.name == *name)
                    .ok_or_else(|| anyhow::anyhow!("{shard}: missing {name}"))?;
                raw_map.insert(
                    name.clone(),
                    (meta.dtype.clone(), meta.shape.clone(), st.bytes(meta).to_vec()),
                );
            }
        } else if let Some(ref repo) = repo_opt {
            let refs: Vec<&str> = names.iter().map(String::as_str).collect();
            let raw_list = fetch_shard_range(repo, shard, &refs, "mtp")?;
            for (name, dtype, shape, raw) in raw_list {
                raw_map.insert(name, (dtype, shape, raw));
            }
        } else {
            anyhow::bail!("mistral_large5 mtp: shard {shard} missing and CMF_NC_HF_REPO not set");
        }
    }

    let mut targets: Vec<(String, String, bool)> = Vec::new();
    for src_name in raw_map.keys() {
        if let Some((dst_name, is_mat)) = map_mtp_tensor_name(src_name) {
            targets.push((src_name.clone(), dst_name, is_mat));
        }
    }
    targets.sort_by(|a, b| a.1.cmp(&b.1));
    anyhow::ensure!(!targets.is_empty(), "mistral_large5 mtp: no mapped tensors");

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(targets.len())
        .max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let next_ref = &next;
    let raw_ref = &raw_map;
    let targets_ref = &targets;
    let out_slots: Vec<std::sync::Mutex<Option<anyhow::Result<EncodedTensor>>>> =
        (0..targets.len()).map(|_| std::sync::Mutex::new(None)).collect();
    let out_ref = &out_slots;
    std::thread::scope(|sc| {
        let mut handles = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            handles.push(sc.spawn(move || {
                loop {
                    let i = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= targets_ref.len() {
                        break;
                    }
                    let (src_name, dst_name, is_mat) = &targets_ref[i];
                    let res = (|| -> anyhow::Result<EncodedTensor> {
                        let (dtype, shape, raw) = raw_ref
                            .get(src_name)
                            .ok_or_else(|| anyhow::anyhow!("missing raw tensor {src_name}"))?;
                        if *is_mat {
                            anyhow::ensure!(shape.len() == 2, "expected 2D matrix {src_name}, got {shape:?}");
                            let q = matrix_codec(dst_name, profile);
                            let (rows, cols, vals) = if dtype == "U8" && src_name.contains(".experts.") {
                                let sc_name = src_name.replace(".weight", ".weight_scale");
                                let (_, _, sc_raw) = raw_ref
                                    .get(&sc_name)
                                    .ok_or_else(|| anyhow::anyhow!("missing MXFP4 scale {sc_name}"))?;
                                let rows = shape[0];
                                let cols_packed = shape[1];
                                let vals = unpack_mxfp4(raw, sc_raw, rows, cols_packed)?;
                                (rows, cols_packed * 2, vals)
                            } else {
                                (shape[0], shape[1], to_f32(dtype, raw)?)
                            };
                            anyhow::ensure!(
                                vals.iter().all(|v| v.is_finite()),
                                "mtp tensor {src_name} has non-finite values"
                            );
                            let (dt, bytes) = quantize_2d(q, &vals, rows, cols);
                            Ok(EncodedTensor {
                                group: "mtp",
                                dst_name: dst_name.clone(),
                                dtype: dt,
                                shape: vec![rows, cols],
                                bytes,
                            })
                        } else {
                            let vals = to_f32(dtype, raw)?;
                            anyhow::ensure!(
                                vals.iter().all(|v| v.is_finite()),
                                "mtp tensor {src_name} has non-finite values"
                            );
                            let bytes = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                            Ok(EncodedTensor {
                                group: "mtp",
                                dst_name: dst_name.clone(),
                                dtype: TensorDtype::F32,
                                shape: shape.clone(),
                                bytes,
                            })
                        }
                    })();
                    *out_ref[i].lock().unwrap() = Some(res);
                }
            }));
        }
        for h in handles {
            h.join().expect("mtp encode worker panicked");
        }
    });
    let encoded_results: Vec<anyhow::Result<EncodedTensor>> = out_slots
        .into_iter()
        .map(|m| m.into_inner().unwrap().unwrap())
        .collect();

    drop(raw_map);
    let gap = CmfStreamWriter::head_reserve_for(targets.len() + 4, 64);
    let mut writer = CmfStreamWriter::new(&tmp, gap).map_err(|e| anyhow::anyhow!("create {}: {e}", tmp.display()))?;
    let mut n_written = 0usize;
    for res in encoded_results {
        let enc = res?;
        writer
            .push(&enc.dst_name, enc.dtype, &enc.shape, &enc.bytes)
            .map_err(|e| anyhow::anyhow!("write {}: {e}", enc.dst_name))?;
        n_written += 1;
    }

    let mut cfg_val = mtp_cfg.clone();
    if let Some(obj) = cfg_val.as_object_mut() {
        obj.insert("dim".into(), serde_json::json!(dim));
        obj.insert("norm_eps".into(), serde_json::json!(norm_eps));
        obj.insert("depth".into(), serde_json::json!(depth));
        obj.insert("profile".into(), serde_json::json!(profile_name(profile)));
    }
    let cfg_bytes = serde_json::to_vec(&cfg_val)?;
    writer
        .push("mtp.config_json", TensorDtype::U8, &[cfg_bytes.len()], &cfg_bytes)
        .map_err(|e| anyhow::anyhow!("write mtp.config_json: {e}"))?;

    let arch: ModelArch = serde_json::from_value(serde_json::json!({
        "arch_name": ARCH_NAME,
        "hidden_size": dim,
        "intermediate_size": params.get("hidden_dim").and_then(|v| v.as_u64()).unwrap_or(22528),
        "num_layers": 1,
        "num_attention_heads": params.get("n_heads").and_then(|v| v.as_u64()).unwrap_or(32),
        "num_kv_heads": params.get("n_kv_heads").and_then(|v| v.as_u64()).unwrap_or(1),
        "head_dim": params.get("head_dim").and_then(|v| v.as_u64()).unwrap_or(256),
        "vocab_size": params.get("vocab_size").and_then(|v| v.as_u64()).unwrap_or(262144),
        "layer_types": Vec::<String>::new(),
        "rms_norm_eps": norm_eps,
        "rope_theta": params.get("rope_theta").and_then(|v| v.as_f64()).unwrap_or(10000.0),
        "tie_word_embeddings": false,
        "max_position_embeddings": params.get("max_position_embeddings").and_then(|v| v.as_u64()).unwrap_or(131072),
    }))?;
    let source_shards: Vec<String> = shard_tensors.keys().cloned().collect();
    let provenance = serde_json::json!({
        "kind": "nemochonk_mtp_sidecar",
        "source": repo_opt.unwrap_or_else(|| dir.display().to_string()),
        "source_files": source_shards,
        "nemochonk_mtp": cfg_val,
        "converter": format!("cortiq {}", env!("CARGO_PKG_VERSION")),
    });
    let quant_type = match profile {
        Profile::Q8 => QuantType::Q8_2f,
        Profile::Q4 | Profile::Q2 | Profile::Mxfp4 => QuantType::Q4Block,
    };
    let header = CmfHeader {
        format: "cmf".into(),
        version: cortiq_core::CMF_VERSION,
        arch,
        quant_type,
        provenance: Some(provenance),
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
    writer.finish(&header, None, None).map_err(|e| anyhow::anyhow!("finish {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, output)?;
    let size = std::fs::metadata(output)?.len();
    eprintln!(
        "{}: {n_written} mtp tensors + config, {:.2} GB ({}) in {:.1}s",
        output.display(),
        size as f64 / 1e9,
        profile_name(profile),
        t0.elapsed().as_secs_f64()
    );
    Ok(output.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_flash_and_nano_hybrid_patterns() {
        let flash = "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
        let fb = parse_blocks(flash, None).unwrap();
        assert_eq!(fb.len(), 52);
        assert_eq!(fb.iter().filter(|b| b.mixer_type == "gdp").count(), 40);
        assert_eq!(fb.iter().filter(|b| b.mixer_type == "dsa").count(), 12);
        assert_eq!(fb.iter().filter(|b| b.ffn_type == "moe").count(), 36);
        assert_eq!(fb.iter().filter(|b| b.ffn_type == "dense").count(), 4);
        assert_eq!(fb[0].raw_mixer_idx, 0);
        assert_eq!(fb[0].raw_ffn_idx, Some(1));
        assert_eq!(fb[3].raw_mixer_idx, 5);
        assert_eq!(fb[3].ffn_type, "moe");
        assert_eq!(fb[3].raw_ffn_idx, Some(5));

        let nano = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
        let nb = parse_blocks(nano, None).unwrap();
        assert_eq!(nb.len(), 40);
        assert_eq!(nb.iter().filter(|b| b.mixer_type == "gdp").count(), 32);
        assert_eq!(nb.iter().filter(|b| b.mixer_type == "dsa").count(), 8);
        assert_eq!(nb.iter().filter(|b| b.ffn_type == "moe").count(), 28);
        assert_eq!(nb.iter().filter(|b| b.ffn_type == "dense").count(), 4);
    }

    #[test]
    fn nemochonk_profile_codecs() {
        let _env = crate::convert::tests::ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        crate::convert::set_tensor_quant_overrides(&[]).unwrap();
        let w1 = "model.layers.3.mlp.experts.7.w1.weight";
        let w2 = "model.layers.3.mlp.experts.7.w2.weight";
        assert_eq!(matrix_codec(w1, Profile::Q4), Quant::Q4TiledP);
        assert_eq!(matrix_codec(w2, Profile::Q4), Quant::Q4TiledP);
        assert_eq!(matrix_codec(w1, Profile::Q2), Quant::Q2TiledP);
        assert_eq!(matrix_codec(w2, Profile::Q2), Quant::Q4TiledP);
        assert_eq!(matrix_codec(w1, Profile::Mxfp4), Quant::Mxfp4);
        assert_eq!(
            matrix_codec("model.layers.3.gdp.wq.weight", Profile::Q2),
            Quant::Q4TiledP
        );
        assert_eq!(
            matrix_codec("model.layers.3.gdp.wq.weight", Profile::Q4),
            Quant::Q8_2f
        );
        assert_eq!(matrix_codec("lm_head.weight", Profile::Q2), Quant::Q8_2f);
        assert!(keep_f32("model.layers.3.mlp.gate.weight"));
        assert!(keep_f32("model.layers.3.gdp.w_decay.weight"));
        assert!(keep_f32("model.layers.3.gdp.w_beta.weight"));
    }

    /// `model` (experts of `kept` neurons) against the same checkpoint converted whole: the first matrix holds the kept
    /// rows bit for bit, the second the same columns up to the quantizer's new groups, and the logits agree.
    fn narrow_experts_match_whole(
        dir: &Path,
        quant: &str,
        model: &cortiq_core::CmfModel,
        logits: &[f32],
        kept: &[usize],
        alive: &dyn Fn(usize, usize) -> bool,
    ) {
        use cortiq_core::format::features::NARROW_EXPERTS;
        let path = dir.join(format!("whole_{quant}.cmf"));
        // ENV_LOCK is held by the caller
        unsafe { std::env::set_var("CMF_NC_FULL_EXPERTS", "1") };
        let done = convert(dir, quant, path.to_str().unwrap());
        unsafe { std::env::remove_var("CMF_NC_FULL_EXPERTS") };
        done.unwrap();
        let whole = std::sync::Arc::new(cortiq_core::CmfModel::open(&path).unwrap());
        assert_ne!(model.required_features & NARROW_EXPERTS, 0, "{quant}: an older reader must refuse the file");
        assert_eq!(whole.required_features & NARROW_EXPERTS, 0, "{quant}: whole experts need nothing new");
        let find = |m: &cortiq_core::CmfModel, n: &str| m.tensors.iter().find(|t| t.name == n).unwrap().clone();
        let floats = |m: &cortiq_core::CmfModel, t: &cortiq_core::TensorEntry| {
            let mut v = vec![0f32; t.n_elems()];
            cortiq_core::quant::dequant_tensor(t, m.entry_bytes(t), &mut v).unwrap();
            v
        };
        for (e, &k) in kept.iter().enumerate() {
            let (n1, n2) = (format!("model.layers.1.mlp.experts.{e}.w1.weight"), format!("model.layers.1.mlp.experts.{e}.w2.weight"));
            let (a1, a2, b1, b2) = (find(model, &n1), find(model, &n2), find(&whole, &n1), find(&whole, &n2));
            let (lat, full) = (b2.shape[0], b2.shape[1]);
            assert_eq!((a1.shape.as_slice(), a2.shape.as_slice()), (&[k, lat][..], &[lat, k][..]), "{quant}: expert {e}");
            let (x1, x2, y1, y2) = (floats(model, &a1), floats(model, &a2), floats(&whole, &b1), floats(&whole, &b2));
            // the kept neurons are the live ones and the first dead ones
            let mut spare = k - (0..full).filter(|&c| alive(e, c)).count().min(k);
            let cols: Vec<usize> = (0..full)
                .filter(|&c| k == full || alive(e, c) || { let t = spare > 0; spare -= usize::from(t); t })
                .collect();
            assert_eq!(cols.len(), k);
            let top = y2.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (i, &c) in cols.iter().enumerate() {
                let (row, was) = (&x1[i * lat..(i + 1) * lat], &y1[c * lat..(c + 1) * lat]);
                if quant == "q8_2f" {
                    // its column field is fitted to all the rows there are
                    assert!(row.iter().zip(was).all(|(a, b)| (a - b).abs() < 2e-3), "{quant}: expert {e} neuron {c}");
                } else {
                    assert_eq!(row, was, "{quant}: expert {e} neuron {c}");
                }
                for r in 0..lat {
                    let (a, b) = (x2[r * k + i], y2[r * full + c]);
                    assert!((a - b).abs() <= 0.2 * top, "{quant}: expert {e} w2[{r}][{c}]: {a} against {b}");
                }
            }
        }
        let mut pipe = cortiq_engine::Pipeline::from_model(&whole, cortiq_engine::SamplerConfig::default()).unwrap();
        let base = pipe.prefill_next_logits(&[3, 17, 25, 42, 70, 99], None);
        let (dot, na, nb) = logits.iter().zip(&base).fold((0f64, 0f64, 0f64), |(d, a, b), (&x, &y)| {
            (d + x as f64 * y as f64, a + (x as f64).powi(2), b + (y as f64).powi(2))
        });
        let cos = dot / (na * nb).sqrt().max(1e-12);
        eprintln!("[narrow experts] {quant}: cosine to the whole file {cos:.6}");
        assert!(cos > 0.995, "{quant}: narrow against whole: cosine {cos}");
    }

    #[test]
    fn convert_synthetic_safetensors_q4tp_and_q2tp_v2_and_run_pipeline() {
        use base64::Engine;
        let dir = std::env::temp_dir().join(format!("cmf_nc_e2e_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let dim = 64usize;
        let hd_dense = 128usize;
        let vocab = 280usize;
        let nr = 3usize;
        let qkh = 4usize;
        let vh = 4usize;
        let qk_hd = 32usize;
        let v_hd = 16usize;
        let nh = 3usize;
        let conv_k = 4usize;
        let mqa_h = 4usize;
        let mqa_kvh = 1usize;
        let mqa_hd = 32usize;
        let ix_nh = 2usize;
        let ix_hd = 32usize;
        let ne = 4usize;
        let lat = 32usize;
        let exp_hd = 768usize;
        // live neurons of each expert: all, 350 (512 kept), 128 (256 kept), all but one (all kept)
        let alive = |e: usize, c: usize| match e {
            1 => c % 11 < 5,
            2 => c % 6 == 1,
            3 => c != 7,
            _ => true,
        };
        let kept = [768usize, 512, 256, 768];
        assert_eq!((0..exp_hd).filter(|&c| alive(1, c)).count().next_multiple_of(LIVE_STEP), kept[1]);
        assert_eq!((0..exp_hd).filter(|&c| alive(2, c)).count().next_multiple_of(LIVE_STEP), kept[2]);

        let params = serde_json::json!({
            "dim": dim, "n_layers": 5, "head_dim": mqa_hd, "hidden_dim": hd_dense,
            "n_heads": mqa_h, "n_kv_heads": mqa_kvh, "rope_theta": 10000.0,
            "norm_eps": 1e-5, "vocab_size": vocab, "tied_embeddings": false,
            "max_position_embeddings": 1024,
            "dsa": {"topk": 4, "n_heads": ix_nh, "head_dim": ix_hd, "norm_eps": 1e-6, "sharing": "off,off,full,off,off"},
            "moe": {"num_experts": ne, "num_experts_per_tok": 2, "routed_scale": 3.16, "expert_hidden_dim": exp_hd, "num_shared_experts": 1, "expert_latent_dim": lat, "router_bias_space": "score"},
            "hybrid_layer_pattern": "M-*EM",
            "squared_relu_tanh_clamp_scale": 16.0,
            "gdp": {"n_qk_heads": qkh, "n_v_heads": vh, "qk_head_dim": qk_hd, "v_head_dim": v_hd, "conv_kernel_size": conv_k, "decay": {"activation": "softplus", "lower_bound": null}, "num_householder": nh},
            "residual": {"wide_residual": {"num_residuals": nr, "retention": {"max_forget": 0.1}}}
        });
        std::fs::write(dir.join("params.json"), serde_json::to_vec(&params).unwrap()).unwrap();

        let b64 = |b: &[u8]| base64::engine::general_purpose::STANDARD.encode(b);
        let tekken = serde_json::json!({
            "config": {"pattern": "\\S+|\\s+", "num_vocab_tokens": vocab, "default_num_special_tokens": 16, "version": "v15"},
            "vocab": (0..vocab - 16).map(|r| serde_json::json!({"rank": r, "token_bytes": b64(&[(r & 0xFF) as u8])})).collect::<Vec<_>>(),
            "special_tokens": [{"rank": 0, "token_str": "<unk>", "is_control": true}, {"rank": 1, "token_str": "<s>", "is_control": true}, {"rank": 2, "token_str": "</s>", "is_control": true}]
        });
        std::fs::write(dir.join("tekken.json"), serde_json::to_vec(&tekken).unwrap()).unwrap();

        let mut seed = 0x123456789ABCDEF0u64;
        let mut rvec = |n: usize, sc: f32| -> Vec<f32> {
            (0..n).map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (((seed >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * sc
            }).collect()
        };
        let bf16_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect()
        };
        let f32_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let mut blobs: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        let add_bf16 = |blobs: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>, n: String, sh: Vec<usize>, v: Vec<f32>| {
            blobs.push((n, "BF16", sh, bf16_bytes(&v)));
        };
        add_bf16(&mut blobs, "tok_embeddings.weight".into(), vec![vocab, dim], rvec(vocab * dim, 0.2));
        add_bf16(&mut blobs, "output.weight".into(), vec![vocab, dim], rvec(vocab * dim, 0.05));
        add_bf16(&mut blobs, "norm.weight".into(), vec![dim], vec![1.0; dim]);
        add_bf16(&mut blobs, "wide_residual_readout.read_logit".into(), vec![nr], rvec(nr, 0.2));
        // Ignored tensors that Nano/Flash carry:
        add_bf16(&mut blobs, "mtp_linear.weight".into(), vec![dim, dim * 2], vec![0.0; dim * dim * 2]);
        blobs.push(("layers.1.ffn.ffn.w1.qscale_weight".into(), "F32", vec![hd_dense, dim / 32], f32_bytes(&vec![1.0; hd_dense * (dim / 32)])));

        // Block 0 (raw mixer 0 = M, raw ffn 1 = -):
        for (l, is_gdp, is_dense, is_moe) in [(0usize, true, false, false), (1, false, true, false), (2, false, false, true), (4, true, false, false)] {
            if is_gdp || l == 2 {
                add_bf16(&mut blobs, format!("layers.{l}.attention_connection.reader.read_logit"), vec![nr], rvec(nr, 0.3));
                add_bf16(&mut blobs, format!("layers.{l}.attention_connection.writer.write_logit"), vec![nr], rvec(nr, 0.3));
                add_bf16(&mut blobs, format!("layers.{l}.attention_connection.writer.discount.retention_logit"), vec![nr], rvec(nr, 0.5));
                add_bf16(&mut blobs, format!("layers.{l}.attention_norm.weight"), vec![dim], vec![1.0; dim]);
            }
            if is_gdp {
                let (qd, kd, vd, od) = (qkh * qk_hd, qkh * nh * qk_hd, vh * nh * v_hd, vh * v_hd);
                add_bf16(&mut blobs, format!("layers.{l}.attention.wq.weight"), vec![qd, dim], rvec(qd * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.wk.weight"), vec![kd, dim], rvec(kd * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.wv.weight"), vec![vd, dim], rvec(vd * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.wo.weight"), vec![dim, od], rvec(dim * od, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.wo_gate.weight"), vec![od, dim], rvec(od * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.w_decay.weight"), vec![vh, dim], rvec(vh * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.w_beta.weight"), vec![vh * nh, dim], rvec(vh * nh * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.q_conv1d.weight"), vec![qd, conv_k], rvec(qd * conv_k, 0.1));
                add_bf16(&mut blobs, format!("layers.{l}.attention.k_conv1d.weight"), vec![kd, conv_k], rvec(kd * conv_k, 0.1));
                add_bf16(&mut blobs, format!("layers.{l}.attention.v_conv1d.weight"), vec![vd, conv_k], rvec(vd * conv_k, 0.1));
                add_bf16(&mut blobs, format!("layers.{l}.attention.o_norm.weight"), vec![od], vec![1.0; od]);
                add_bf16(&mut blobs, format!("layers.{l}.attention.decay.A_log"), vec![vh], rvec(vh, 0.2));
                add_bf16(&mut blobs, format!("layers.{l}.attention.decay.dt_bias"), vec![vh], rvec(vh, 0.2));
            } else if l == 2 {
                let (qd, kvd, iqd) = (mqa_h * mqa_hd, mqa_kvh * mqa_hd, ix_nh * ix_hd);
                add_bf16(&mut blobs, format!("layers.{l}.attention.wq.weight"), vec![qd, dim], rvec(qd * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.wk.weight"), vec![kvd, dim], rvec(kvd * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.wv.weight"), vec![kvd, dim], rvec(kvd * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.wo.weight"), vec![dim, qd], rvec(dim * qd, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.indexer.wq_b.weight"), vec![iqd, dim], rvec(iqd * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.indexer.wk.weight"), vec![ix_hd, dim], rvec(ix_hd * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.indexer.weights_proj.weight"), vec![ix_nh, dim], rvec(ix_nh * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.indexer.q_input_norm.weight"), vec![dim], vec![1.0; dim]);
                add_bf16(&mut blobs, format!("layers.{l}.attention.indexer.q_input_norm.bias"), vec![dim], vec![0.0; dim]);
                add_bf16(&mut blobs, format!("layers.{l}.attention.indexer.k_norm.weight"), vec![ix_hd], vec![1.0; ix_hd]);
                add_bf16(&mut blobs, format!("layers.{l}.attention.indexer.k_norm.bias"), vec![ix_hd], vec![0.0; ix_hd]);
            }
            if is_dense || is_moe {
                add_bf16(&mut blobs, format!("layers.{l}.ffn_connection.reader.read_logit"), vec![nr], rvec(nr, 0.3));
                add_bf16(&mut blobs, format!("layers.{l}.ffn_connection.writer.write_logit"), vec![nr], rvec(nr, 0.3));
                add_bf16(&mut blobs, format!("layers.{l}.ffn_connection.writer.discount.retention_logit"), vec![nr], rvec(nr, 0.5));
                add_bf16(&mut blobs, format!("layers.{l}.ffn_norm.weight"), vec![dim], vec![1.0; dim]);
            }
            if is_dense {
                add_bf16(&mut blobs, format!("layers.{l}.ffn.ffn.w1.weight"), vec![hd_dense, dim], rvec(hd_dense * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.ffn.ffn.w2.weight"), vec![dim, hd_dense], rvec(dim * hd_dense, 0.05));
            }
            if is_moe {
                add_bf16(&mut blobs, format!("layers.{l}.shortcut_moe_reader.read_logit"), vec![nr], rvec(nr, 0.3));
                add_bf16(&mut blobs, format!("layers.{l}.shortcut_moe_pre_norm.weight"), vec![dim], vec![1.0; dim]);
                add_bf16(&mut blobs, format!("layers.{l}.gate.weight"), vec![ne, dim], rvec(ne * dim, 0.1));
                blobs.push((format!("layers.{l}.router_biases"), "F32", vec![ne], f32_bytes(&rvec(ne, 0.1))));
                add_bf16(&mut blobs, format!("layers.{l}.routed_expert_norm.weight"), vec![lat], vec![1.0; lat]);
                add_bf16(&mut blobs, format!("layers.{l}.routed_expert_down_proj.weight"), vec![lat, dim], rvec(lat * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.routed_expert_up_proj.weight"), vec![dim, lat], rvec(dim * lat, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.shared_experts.w1.weight"), vec![exp_hd, dim], rvec(exp_hd * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.shared_experts.w2.weight"), vec![dim, exp_hd], rvec(dim * exp_hd, 0.05));
                for e in 0..ne {
                    for (wn, rows, cols) in [("w1", exp_hd, lat), ("w2", lat, exp_hd)] {
                        let mut vals = rvec(rows * cols, 0.08);
                        if wn == "w2" {
                            vals.iter_mut().enumerate().filter(|(i, _)| !alive(e, i % cols)).for_each(|(_, v)| *v = 0.0);
                        }
                        let packed = mxfp4::quantize(&vals, rows, cols);
                        let (codes, scales) = mxfp4::planes(&packed, rows, cols);
                        blobs.push((format!("layers.{l}.experts.{e}.{wn}.weight"), "U8", vec![rows, cols / 2], codes.to_vec()));
                        blobs.push((format!("layers.{l}.experts.{e}.{wn}.weight_scale"), "U8", vec![rows, cols / 32], scales.to_vec()));
                    }
                }
            }
        }

        // Write valid single-shard safetensors
        let mut data_buf = Vec::new();
        let mut hdr = serde_json::Map::new();
        for (name, dtype, shape, bytes) in blobs {
            let start = data_buf.len();
            data_buf.extend_from_slice(&bytes);
            let end = data_buf.len();
            hdr.insert(name, serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}));
        }
        let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
        while hdr_bytes.len() % 8 != 0 { hdr_bytes.push(b' '); }
        let mut st_file = Vec::with_capacity(8 + hdr_bytes.len() + data_buf.len());
        st_file.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        st_file.extend_from_slice(&hdr_bytes);
        st_file.extend_from_slice(&data_buf);
        std::fs::write(dir.join("consolidated-00001-of-00001.safetensors"), &st_file).unwrap();

        assert!(detect_dir(&dir));
        let _env = crate::convert::tests::ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::convert::set_tensor_quant_overrides(&[]).unwrap();

        let mut prev_logits: Option<Vec<f32>> = None;
        let sample_tokens: Vec<u32> = (0..22u32).map(|i| 16 + (i * 11) % 240).collect();
        for quant in ["q8_2f", "q4tp", "q2tp-v2"] {
            let out_cmf = dir.join(format!("out_{quant}.cmf"));
            convert(&dir, quant, out_cmf.to_str().unwrap()).unwrap();
            let model = std::sync::Arc::new(cortiq_core::CmfModel::open(&out_cmf).unwrap());
            let mut pipe = cortiq_engine::Pipeline::from_model(&model, cortiq_engine::SamplerConfig::default()).unwrap();
            let logits = pipe.prefill_next_logits(&[3, 17, 25, 42, 70, 99], None);
            assert_eq!(logits.len(), vocab);
            narrow_experts_match_whole(&dir, quant, &model, &logits, &kept, &alive);
            assert!(logits.iter().all(|v| v.is_finite()), "{quant}: non-finite logits");

            if matches!(std::env::var("CMF_GPU").as_deref(), Ok("cuda" | "wgpu"))
                && cortiq_engine::gpu::enabled()
            {
                let (g, layers, cfg, _) = cortiq_engine::nemochonk::load(&model, model.arch()).unwrap();
                let mut st_cpu = cortiq_engine::nemochonk::State::new(&layers, &cfg);
                let mut cpu_tok = Vec::new();
                for (p, &tid) in sample_tokens.iter().enumerate() {
                    cortiq_engine::nemochonk::forward_token_cpu(
                        &g, &layers, &cfg, &mut st_cpu, tid, p, None, &mut cpu_tok, p + 1 == sample_tokens.len(),
                    );
                }
                let st_gpu = cortiq_engine::nemochonk::State::new(&layers, &cfg);
                let mut gpu_tok = Vec::new();
                for (p, &tid) in sample_tokens.iter().enumerate() {
                    let ok = cortiq_engine::gpu::nemochonk_forward(
                        &g,
                        &layers,
                        &cfg,
                        st_gpu.sequence_id,
                        &[tid],
                        p,
                        p + 1 == sample_tokens.len(),
                        &mut gpu_tok,
                        None,
                    );
                    assert!(ok, "{quant}: GPU forward_token declined/failed at pos {p}");
                }
                let tok_diff = cpu_tok.iter().zip(&gpu_tok).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(tok_diff < 2e-3, "{quant}: GPU token vs CPU diff={tok_diff}");

                let mut st_cpu_p = cortiq_engine::nemochonk::State::new(&layers, &cfg);
                let mut cpu_p = Vec::new();
                cortiq_engine::nemochonk::forward_prompt_cpu(&g, &layers, &cfg, &mut st_cpu_p, &sample_tokens, 0, None, &mut cpu_p);
                let st_gpu_p = cortiq_engine::nemochonk::State::new(&layers, &cfg);
                let mut gpu_p = Vec::new();
                let ok_p = cortiq_engine::gpu::nemochonk_forward(
                    &g,
                    &layers,
                    &cfg,
                    st_gpu_p.sequence_id,
                    &sample_tokens,
                    0,
                    true,
                    &mut gpu_p,
                    None,
                );
                assert!(ok_p, "{quant}: GPU forward_prompt declined/failed");
                let p_diff = cpu_p.iter().zip(&gpu_p).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(p_diff < 2e-3, "{quant}: GPU big-prompt vs CPU diff={p_diff}");
                eprintln!("[GPU PASS] {quant}: tok_diff={tok_diff:.6}, prompt_diff={p_diff:.6}");
            }

            if let Some(ref base) = prev_logits {
                let dot: f64 = logits.iter().zip(base).map(|(&a, &b)| a as f64 * b as f64).sum();
                let na = logits.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
                let nb = base.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
                let cos = dot / (na * nb).max(1e-12);
                assert!(cos > 0.90, "{quant}: cosine similarity vs q8_2f too low: {cos}");
            } else {
                prev_logits = Some(logits);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_vision_sidecar_and_run_pipeline() {
        use base64::Engine;
        let dir = std::env::temp_dir().join(format!("cmf_nc_vis_e2e_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let (dim, hd_dense, vocab, nr) = (64usize, 128usize, 280usize, 3usize);
        let (qkh, vh, qk_hd, v_hd, nh, conv_k) = (4usize, 4usize, 32usize, 16usize, 3usize, 4usize);
        let (mqa_h, mqa_kvh, mqa_hd, ix_nh, ix_hd) = (4usize, 1usize, 32usize, 2usize, 32usize);
        let (ne, lat, exp_hd) = (4usize, 32usize, 64usize);
        // Tiny Pixtral ViT: 1 layer, hidden=32, 2 heads (hd=16), inter=64, patch_size=14, merge=2
        let (vhid, vheads, vinter, vpatch, vmerge) = (32usize, 2usize, 64usize, 14usize, 2usize);

        let params = serde_json::json!({
            "dim": dim, "n_layers": 5, "head_dim": mqa_hd, "hidden_dim": hd_dense,
            "n_heads": mqa_h, "n_kv_heads": mqa_kvh, "rope_theta": 10000.0,
            "norm_eps": 1e-5, "vocab_size": vocab, "tied_embeddings": false,
            "max_position_embeddings": 1024,
            "dsa": {"topk": 4, "n_heads": ix_nh, "head_dim": ix_hd, "norm_eps": 1e-6, "sharing": "off,off,full,off,off"},
            "moe": {"num_experts": ne, "num_experts_per_tok": 2, "routed_scale": 3.16, "expert_hidden_dim": exp_hd, "num_shared_experts": 1, "expert_latent_dim": lat, "router_bias_space": "score"},
            "hybrid_layer_pattern": "M-*EM",
            "squared_relu_tanh_clamp_scale": 16.0,
            "gdp": {"n_qk_heads": qkh, "n_v_heads": vh, "qk_head_dim": qk_hd, "v_head_dim": v_hd, "conv_kernel_size": conv_k, "decay": {"activation": "softplus", "lower_bound": null}, "num_householder": nh},
            "residual": {"wide_residual": {"num_residuals": nr, "retention": {"max_forget": 0.1}}},
            "vision_encoder": {
                "image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13,
                "intermediate_size": vinter, "num_hidden_layers": 1, "num_attention_heads": vheads,
                "mm_projector_id": "patch_merge", "spatial_merge_size": vmerge,
                "hidden_size": vhid, "num_channels": 3, "image_size": 280, "max_image_size": 280,
                "patch_size": vpatch, "rope_theta": 10000.0,
                "add_pre_mm_projector_layer_norm": true, "adapter_bias": false,
                "projector_gelu_tanh_approximate": true
            }
        });
        std::fs::write(dir.join("params.json"), serde_json::to_vec(&params).unwrap()).unwrap();

        let b64 = |b: &[u8]| base64::engine::general_purpose::STANDARD.encode(b);
        let tekken = serde_json::json!({
            "config": {"pattern": "\\S+|\\s+", "num_vocab_tokens": vocab, "default_num_special_tokens": 16, "version": "v15"},
            "vocab": (0..vocab - 16).map(|r| serde_json::json!({"rank": r, "token_bytes": b64(&[(r & 0xFF) as u8])})).collect::<Vec<_>>(),
            "special_tokens": [
                {"rank": 0, "token_str": "<unk>", "is_control": true},
                {"rank": 1, "token_str": "<s>", "is_control": true},
                {"rank": 2, "token_str": "</s>", "is_control": true},
                {"rank": 3, "token_str": "[INST]", "is_control": true},
                {"rank": 4, "token_str": "[/INST]", "is_control": true},
                {"rank": 10, "token_str": "[IMG]", "is_control": true},
                {"rank": 12, "token_str": "[IMG_BREAK]", "is_control": true},
                {"rank": 13, "token_str": "[IMG_END]", "is_control": true}
            ]
        });
        std::fs::write(dir.join("tekken.json"), serde_json::to_vec(&tekken).unwrap()).unwrap();

        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut rvec = |n: usize, sc: f32| -> Vec<f32> {
            (0..n).map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (((seed >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * sc
            }).collect()
        };
        let bf16_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect()
        };
        let f32_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let mut blobs: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        let add_bf16 = |blobs: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>, n: String, sh: Vec<usize>, v: Vec<f32>| {
            blobs.push((n, "BF16", sh, bf16_bytes(&v)));
        };
        add_bf16(&mut blobs, "tok_embeddings.weight".into(), vec![vocab, dim], rvec(vocab * dim, 0.2));
        add_bf16(&mut blobs, "output.weight".into(), vec![vocab, dim], rvec(vocab * dim, 0.05));
        add_bf16(&mut blobs, "norm.weight".into(), vec![dim], vec![1.0; dim]);
        add_bf16(&mut blobs, "wide_residual_readout.read_logit".into(), vec![nr], rvec(nr, 0.2));
        for (l, is_gdp, is_dense, is_moe) in [(0usize, true, false, false), (1, false, true, false), (2, false, false, true), (4, true, false, false)] {
            if is_gdp || l == 2 {
                add_bf16(&mut blobs, format!("layers.{l}.attention_connection.reader.read_logit"), vec![nr], rvec(nr, 0.3));
                add_bf16(&mut blobs, format!("layers.{l}.attention_connection.writer.write_logit"), vec![nr], rvec(nr, 0.3));
                add_bf16(&mut blobs, format!("layers.{l}.attention_connection.writer.discount.retention_logit"), vec![nr], rvec(nr, 0.5));
                add_bf16(&mut blobs, format!("layers.{l}.attention_norm.weight"), vec![dim], vec![1.0; dim]);
            }
            if is_gdp {
                let (qd, kd, vd, od) = (qkh * qk_hd, qkh * nh * qk_hd, vh * nh * v_hd, vh * v_hd);
                add_bf16(&mut blobs, format!("layers.{l}.attention.wq.weight"), vec![qd, dim], rvec(qd * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.wk.weight"), vec![kd, dim], rvec(kd * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.wv.weight"), vec![vd, dim], rvec(vd * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.wo.weight"), vec![dim, od], rvec(dim * od, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.wo_gate.weight"), vec![od, dim], rvec(od * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.w_decay.weight"), vec![vh, dim], rvec(vh * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.w_beta.weight"), vec![vh * nh, dim], rvec(vh * nh * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.q_conv1d.weight"), vec![qd, conv_k], rvec(qd * conv_k, 0.1));
                add_bf16(&mut blobs, format!("layers.{l}.attention.k_conv1d.weight"), vec![kd, conv_k], rvec(kd * conv_k, 0.1));
                add_bf16(&mut blobs, format!("layers.{l}.attention.v_conv1d.weight"), vec![vd, conv_k], rvec(vd * conv_k, 0.1));
                add_bf16(&mut blobs, format!("layers.{l}.attention.o_norm.weight"), vec![od], vec![1.0; od]);
                add_bf16(&mut blobs, format!("layers.{l}.attention.decay.A_log"), vec![vh], rvec(vh, 0.2));
                add_bf16(&mut blobs, format!("layers.{l}.attention.decay.dt_bias"), vec![vh], rvec(vh, 0.2));
            } else if l == 2 {
                let (qd, kvd, iqd) = (mqa_h * mqa_hd, mqa_kvh * mqa_hd, ix_nh * ix_hd);
                add_bf16(&mut blobs, format!("layers.{l}.attention.wq.weight"), vec![qd, dim], rvec(qd * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.wk.weight"), vec![kvd, dim], rvec(kvd * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.wv.weight"), vec![kvd, dim], rvec(kvd * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.wo.weight"), vec![dim, qd], rvec(dim * qd, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.indexer.wq_b.weight"), vec![iqd, dim], rvec(iqd * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.indexer.wk.weight"), vec![ix_hd, dim], rvec(ix_hd * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.indexer.weights_proj.weight"), vec![ix_nh, dim], rvec(ix_nh * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.attention.indexer.q_input_norm.weight"), vec![dim], vec![1.0; dim]);
                add_bf16(&mut blobs, format!("layers.{l}.attention.indexer.q_input_norm.bias"), vec![dim], vec![0.0; dim]);
                add_bf16(&mut blobs, format!("layers.{l}.attention.indexer.k_norm.weight"), vec![ix_hd], vec![1.0; ix_hd]);
                add_bf16(&mut blobs, format!("layers.{l}.attention.indexer.k_norm.bias"), vec![ix_hd], vec![0.0; ix_hd]);
            }
            if is_dense || is_moe {
                add_bf16(&mut blobs, format!("layers.{l}.ffn_connection.reader.read_logit"), vec![nr], rvec(nr, 0.3));
                add_bf16(&mut blobs, format!("layers.{l}.ffn_connection.writer.write_logit"), vec![nr], rvec(nr, 0.3));
                add_bf16(&mut blobs, format!("layers.{l}.ffn_connection.writer.discount.retention_logit"), vec![nr], rvec(nr, 0.5));
                add_bf16(&mut blobs, format!("layers.{l}.ffn_norm.weight"), vec![dim], vec![1.0; dim]);
            }
            if is_dense {
                add_bf16(&mut blobs, format!("layers.{l}.ffn.ffn.w1.weight"), vec![hd_dense, dim], rvec(hd_dense * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.ffn.ffn.w2.weight"), vec![dim, hd_dense], rvec(dim * hd_dense, 0.05));
            }
            if is_moe {
                add_bf16(&mut blobs, format!("layers.{l}.shortcut_moe_reader.read_logit"), vec![nr], rvec(nr, 0.3));
                add_bf16(&mut blobs, format!("layers.{l}.shortcut_moe_pre_norm.weight"), vec![dim], vec![1.0; dim]);
                add_bf16(&mut blobs, format!("layers.{l}.gate.weight"), vec![ne, dim], rvec(ne * dim, 0.1));
                blobs.push((format!("layers.{l}.router_biases"), "F32", vec![ne], f32_bytes(&rvec(ne, 0.1))));
                add_bf16(&mut blobs, format!("layers.{l}.routed_expert_norm.weight"), vec![lat], vec![1.0; lat]);
                add_bf16(&mut blobs, format!("layers.{l}.routed_expert_down_proj.weight"), vec![lat, dim], rvec(lat * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.routed_expert_up_proj.weight"), vec![dim, lat], rvec(dim * lat, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.shared_experts.w1.weight"), vec![exp_hd, dim], rvec(exp_hd * dim, 0.05));
                add_bf16(&mut blobs, format!("layers.{l}.shared_experts.w2.weight"), vec![dim, exp_hd], rvec(dim * exp_hd, 0.05));
                for e in 0..ne {
                    for (wn, rows, cols) in [("w1", exp_hd, lat), ("w2", lat, exp_hd)] {
                        let packed = mxfp4::quantize(&rvec(rows * cols, 0.08), rows, cols);
                        let (codes, scales) = mxfp4::planes(&packed, rows, cols);
                        blobs.push((format!("layers.{l}.experts.{e}.{wn}.weight"), "U8", vec![rows, cols / 2], codes.to_vec()));
                        blobs.push((format!("layers.{l}.experts.{e}.{wn}.weight_scale"), "U8", vec![rows, cols / 32], scales.to_vec()));
                    }
                }
            }
        }
        // Vision encoder tensors
        add_bf16(&mut blobs, "vision_encoder.patch_conv.weight".into(), vec![vhid, 3, vpatch, vpatch], rvec(vhid * 3 * vpatch * vpatch, 0.05));
        add_bf16(&mut blobs, "vision_encoder.ln_pre.weight".into(), vec![vhid], vec![1.0; vhid]);
        add_bf16(&mut blobs, "vision_encoder.transformer.layers.0.attention_norm.weight".into(), vec![vhid], vec![1.0; vhid]);
        add_bf16(&mut blobs, "vision_encoder.transformer.layers.0.ffn_norm.weight".into(), vec![vhid], vec![1.0; vhid]);
        for k in ["wq", "wk", "wv", "wo"] {
            add_bf16(&mut blobs, format!("vision_encoder.transformer.layers.0.attention.{k}.weight"), vec![vhid, vhid], rvec(vhid * vhid, 0.05));
        }
        add_bf16(&mut blobs, "vision_encoder.transformer.layers.0.feed_forward.w1.weight".into(), vec![vinter, vhid], rvec(vinter * vhid, 0.05));
        add_bf16(&mut blobs, "vision_encoder.transformer.layers.0.feed_forward.w2.weight".into(), vec![vhid, vinter], rvec(vhid * vinter, 0.05));
        add_bf16(&mut blobs, "vision_encoder.transformer.layers.0.feed_forward.w3.weight".into(), vec![vinter, vhid], rvec(vinter * vhid, 0.05));
        add_bf16(&mut blobs, "pre_mm_projector_norm.weight".into(), vec![vhid], vec![1.0; vhid]);
        add_bf16(&mut blobs, "patch_merger.merging_layer.weight".into(), vec![vhid, vhid * vmerge * vmerge], rvec(vhid * vhid * vmerge * vmerge, 0.05));
        add_bf16(&mut blobs, "vision_language_adapter.w_in.weight".into(), vec![dim, vhid], rvec(dim * vhid, 0.05));
        add_bf16(&mut blobs, "vision_language_adapter.w_out.weight".into(), vec![dim, dim], rvec(dim * dim, 0.05));

        let mut data_buf = Vec::new();
        let mut hdr = serde_json::Map::new();
        for (name, dtype, shape, bytes) in blobs {
            let start = data_buf.len();
            data_buf.extend_from_slice(&bytes);
            let end = data_buf.len();
            hdr.insert(name, serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}));
        }
        let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
        while hdr_bytes.len() % 8 != 0 { hdr_bytes.push(b' '); }
        let mut st_file = Vec::with_capacity(8 + hdr_bytes.len() + data_buf.len());
        st_file.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        st_file.extend_from_slice(&hdr_bytes);
        st_file.extend_from_slice(&data_buf);
        std::fs::write(dir.join("consolidated-00001-of-00001.safetensors"), &st_file).unwrap();

        let _env = crate::convert::tests::ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::convert::set_tensor_quant_overrides(&[]).unwrap();

        let out_cmf = dir.join("nc-q4tp.cmf");
        convert(&dir, "q4tp", out_cmf.to_str().unwrap()).unwrap();
        let out_vis = dir.join("nc.vision.cmf");
        write_vision_sidecar(&dir, &out_vis).unwrap();

        let png_path = dir.join("img.png");
        let (w, h) = (28u32, 28u32);
        let mut raw_scan = Vec::with_capacity((h as usize) * (1 + (w as usize) * 3));
        for y in 0..h {
            raw_scan.push(0u8); // filter=None
            for x in 0..w {
                raw_scan.push((x * 9) as u8);
                raw_scan.push((y * 9) as u8);
                raw_scan.push(128u8);
            }
        }
        let crc32 = |data: &[u8]| -> u32 {
            let mut c = 0xffff_ffffu32;
            for &b in data {
                c ^= b as u32;
                for _ in 0..8 {
                    c = if c & 1 != 0 { (c >> 1) ^ 0xedb8_8320 } else { c >> 1 };
                }
            }
            !c
        };
        let adler32 = |data: &[u8]| -> u32 {
            let (mut s1, mut s2) = (1u32, 0u32);
            for &b in data {
                s1 = (s1 + b as u32) % 65521;
                s2 = (s2 + s1) % 65521;
            }
            (s2 << 16) | s1
        };
        let mut z = vec![0x78u8, 0x01, 0x01];
        let zlen = raw_scan.len() as u16;
        z.extend_from_slice(&zlen.to_le_bytes());
        z.extend_from_slice(&(!zlen).to_le_bytes());
        z.extend_from_slice(&raw_scan);
        z.extend_from_slice(&adler32(&raw_scan).to_be_bytes());
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut push_chunk = |tag: &[u8; 4], payload: &[u8]| {
            png.extend_from_slice(&(payload.len() as u32).to_be_bytes());
            let mut body = Vec::with_capacity(4 + payload.len());
            body.extend_from_slice(tag);
            body.extend_from_slice(payload);
            let c = crc32(&body);
            png.extend_from_slice(&body);
            png.extend_from_slice(&c.to_be_bytes());
        };
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&w.to_be_bytes());
        ihdr.extend_from_slice(&h.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        push_chunk(b"IHDR", &ihdr);
        push_chunk(b"IDAT", &z);
        push_chunk(b"IEND", &[]);
        std::fs::write(&png_path, &png).unwrap();

        let model = std::sync::Arc::new(cortiq_core::CmfModel::open(&out_cmf).unwrap());
        let mut pipe = cortiq_engine::Pipeline::from_model(&model, cortiq_engine::SamplerConfig::default()).unwrap();
        assert!(pipe.nemochonk_vision().is_some());

        let msgs = vec![serde_json::json!({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": png_path.to_string_lossy()}},
                {"type": "text", "text": "Hi"}
            ]
        })];
        let prep = cortiq_engine::nemochonk_vision::prepare_for_pipeline(&mut pipe, &msgs, None, None, None, None).unwrap();
        let media = prep.media.expect("media");
        assert_eq!(media.tokens(), 1);
        assert!(prep.token_ids.contains(&10));
        assert!(prep.token_ids.contains(&13));
        let res = pipe.generate_nemochonk_media(&prep.token_ids, media, 2, None, None).unwrap();
        assert_eq!(res.tokens_generated, 2);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
