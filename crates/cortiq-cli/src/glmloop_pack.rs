//! GLM-5.4 (`glm_loop`) checkpoint → CMF, by parts.
//!
//! The release is 780 GB of MXFP8 (E4M3 elements, one UE8M0 multiplier per 32
//! values of a row) and a full q4tp file is 400 GB: neither fits the disk of a
//! rented machine. So the conversion is cut by layers. `glmloop-part` packs one
//! layer (or the globals, the draft layer, the vision tower) from the shards
//! that hold it into payload files with a manifest beside each; `glmloop-join`
//! reads the manifests alone and lays the finished file out: its head
//! (envelope, header, directory), its tail (the tokenizer) and the list of
//! byte ranges between them, so the file can be streamed out of parts that
//! never stand on one disk together. With `--write` it writes the file itself.
//!
//! Tensor names are the release's without `language_model.`, the draft layer
//! under `model.mtp.0.`, the vision tower under `vision.`. Rotary channels
//! keep the release's interleaved order and MLA heads their `[nope | rope]`
//! split. What the release leaves in bf16 (norms, routers, the indexer's head
//! weights, the loop gates, the vision tower) is stored bit for bit; the
//! vocabulary edges are q8_2f, everything else is q4tp, and in the q2tp-v2
//! file the routed experts' gate and up projections are 2-bit.
//!
//! Ling-3.3-flash (`ling3_pack`) goes the same way: a `Release` says what its
//! tensors are called, what is kept as it is and what its header holds.

use crate::convert::{Quant, SafeTensors, TensorMeta, open_safetensors, quantize_2d, to_f32, unpack_fp8_scale_inv, unpack_mxfp8_rowwise};
use anyhow::{Context, anyhow, bail, ensure};
use cortiq_core::format::{CmfHeader, CmfStreamWriter, TokenizerBundle};
use cortiq_core::hash64;
use cortiq_core::types::{ModelArch, QuantType, TensorDtype};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const ARCH_NAME: &str = "glm_loop";

pub fn detect(config: &Value) -> bool {
    config.get("model_type").and_then(|v| v.as_str()) == Some(ARCH_NAME)
}

/// What one of the checkpoints this packer reads differs in from another.
pub(crate) struct Release {
    pub arch: &'static str,
    pub detect: fn(&Value) -> bool,
    /// Whether `quantization_config` is the FP8 this release came in.
    pub fp8: fn(&Value) -> bool,
    /// A tensor's name in the release, how many layers there are → its part, its name in the file.
    pub place: fn(&str, usize) -> Option<(What, String)>,
    /// The part file a tensor's payload goes to, per codec asked for; `common` holds what every profile shares.
    pub kinds_of: fn(&str) -> &'static [(&'static str, Quant)],
    /// A tensor (by its name in the file) that is kept bit for bit.
    pub verbatim: fn(&str, &TensorMeta) -> bool,
    /// `text_config`'s name for the number of experts, and whether a layer has them.
    pub experts: &'static str,
    pub sparse: fn(&Value, usize) -> bool,
    pub header: fn(&JoinOpts, &Value, usize, serde_json::Map<String, Value>) -> anyhow::Result<CmfHeader>,
}

const GLM: Release = Release {
    arch: ARCH_NAME,
    detect,
    fp8: |q| q["quant_method"] == "mxfp8" && q["scale_fmt"] == "ue8m0" && q["weight_block_size"] == json!([1, 32]),
    place,
    kinds_of,
    verbatim,
    experts: "n_routed_experts",
    sparse: |tc, l| tc["mlp_layer_types"][l] == "sparse",
    header,
};

fn release_of(config: &Value, at: &Path) -> anyhow::Result<&'static Release> {
    [&GLM, &crate::ling3_pack::LING].into_iter().find(|r| (r.detect)(config)).ok_or_else(|| anyhow!("{}: neither GLM-5.4 nor Ling-3.3-flash", at.display()))
}

pub(crate) fn read_json(p: &Path) -> anyhow::Result<Value> {
    serde_json::from_slice(&std::fs::read(p).with_context(|| p.display().to_string())?).with_context(|| p.display().to_string())
}

/// What one part packs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum What {
    Globals,
    Layer(usize),
    Mtp,
    Vision,
}

impl What {
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        Ok(match s {
            "globals" => Self::Globals,
            "mtp" => Self::Mtp,
            "vision" => Self::Vision,
            n => Self::Layer(n.parse().map_err(|_| anyhow!("--what {n}: a layer number, globals, mtp or vision"))?),
        })
    }

    fn stem(self) -> String {
        match self {
            Self::Globals => "globals".into(),
            Self::Layer(l) => format!("l{l:02}"),
            Self::Mtp => "mtp".into(),
            Self::Vision => "vision".into(),
        }
    }
}

/// The release's name of a tensor → (its part, its name in the file).
/// `n_layers` is where the draft layer sits.
fn place(src: &str, n_layers: usize) -> Option<(What, String)> {
    if let Some(r) = src.strip_prefix("model.visual.") {
        return Some((What::Vision, format!("vision.{r}")));
    }
    if src == "lm_head.weight" || src.starts_with("loop_region_gate_") {
        return Some((What::Globals, src.to_string()));
    }
    let r = src.strip_prefix("model.language_model.")?;
    let Some(l) = r.strip_prefix("layers.") else {
        return Some((What::Globals, format!("model.{r}")));
    };
    let (li, rest) = l.split_once('.')?;
    let li: usize = li.parse().ok()?;
    Some(if li == n_layers { (What::Mtp, format!("model.mtp.0.{rest}")) } else { (What::Layer(li), format!("model.layers.{li}.{rest}")) })
}

/// The part file a tensor's payload goes to, per codec asked for.
/// `common` holds what every profile shares.
fn kinds_of(name: &str) -> &'static [(&'static str, Quant)] {
    let expert = name.contains(".mlp.experts.");
    if expert && !name.ends_with(".down_proj.weight") {
        return &[("gu4", Quant::Q4TiledP), ("gu2", Quant::Q2TiledP)];
    }
    if name == "model.embed_tokens.weight" || name == "lm_head.weight" || name.ends_with(".indexer.wq_b.weight") || name.ends_with(".indexer.wk.weight") {
        return &[("common", Quant::Q8_2f)];
    }
    &[("common", Quant::Q4TiledP)]
}

/// A tensor the release keeps out of FP8 and this file keeps bit for bit.
fn verbatim(name: &str, m: &TensorMeta) -> bool {
    matches!(m.dtype.as_str(), "BF16" | "F32") && !matches!(name, "model.embed_tokens.weight" | "lm_head.weight" | "model.mtp.0.eh_proj.weight")
}

/// Execution order inside a part: the layer's own tensors first, then expert
/// by expert with its three projections side by side.
fn order_key(name: &str) -> (usize, usize, usize, String) {
    let part = |n: &str| if n.contains("gate_proj") { 0 } else if n.contains("up_proj") { 1 } else { 2 };
    if let Some((_, r)) = name.split_once(".mlp.experts.")
        && let Some((e, rest)) = r.split_once('.')
        && let Ok(e) = e.parse::<usize>()
    {
        return (1, e, part(rest), String::new());
    }
    (0, 0, 0, name.to_string())
}

#[derive(Clone, Debug)]
struct Entry {
    name: String,
    dtype: TensorDtype,
    shape: Vec<usize>,
    off: u64,
    nbytes: u64,
    hash: u64,
}

/// A part being written: `<stem>.<kind>.bin` and, when finished, its manifest
/// `<stem>.<kind>.json`. The manifest appears last, so its presence says the
/// payload is whole.
struct PartOut {
    file: std::io::BufWriter<std::fs::File>,
    bin: PathBuf,
    manifest: PathBuf,
    entries: Vec<Entry>,
    at: u64,
}

impl PartOut {
    fn new(dir: &Path, stem: &str, kind: &str) -> anyhow::Result<Self> {
        let bin = dir.join(format!("{stem}.{kind}.bin"));
        let manifest = dir.join(format!("{stem}.{kind}.json"));
        let _ = std::fs::remove_file(&manifest);
        let file = std::io::BufWriter::with_capacity(1 << 22, std::fs::File::create(&bin).with_context(|| bin.display().to_string())?);
        Ok(Self { file, bin, manifest, entries: Vec::new(), at: 0 })
    }

    fn push(&mut self, name: &str, dtype: TensorDtype, shape: &[usize], data: &[u8]) -> anyhow::Result<()> {
        self.file.write_all(data)?;
        self.entries.push(Entry { name: name.into(), dtype, shape: shape.to_vec(), off: self.at, nbytes: data.len() as u64, hash: hash64(data) });
        self.at += data.len() as u64;
        Ok(())
    }

    fn finish(mut self) -> anyhow::Result<u64> {
        self.file.flush()?;
        self.file.get_ref().sync_all()?;
        write_manifest(&self.manifest, &self.entries, self.at)?;
        eprintln!("  {}: {} tensors, {:.3} GB", self.bin.display(), self.entries.len(), self.at as f64 / 1e9);
        Ok(self.at)
    }
}

fn write_manifest(path: &Path, entries: &[Entry], bytes: u64) -> anyhow::Result<()> {
    let list: Vec<Value> = entries.iter().map(|e| json!([e.name, e.dtype.id(), e.shape, e.off, e.nbytes, format!("{:016x}", e.hash)])).collect();
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_vec(&json!({ "bytes": bytes, "tensors": list }))?)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn read_manifest(path: &Path) -> anyhow::Result<(Vec<Entry>, u64)> {
    let v = read_json(path)?;
    let bad = || anyhow!("{}: not a part manifest", path.display());
    let bytes = v["bytes"].as_u64().ok_or_else(bad)?;
    let mut out = Vec::new();
    let mut at = 0u64;
    for t in v["tensors"].as_array().ok_or_else(bad)? {
        let e = Entry {
            name: t[0].as_str().ok_or_else(bad)?.to_string(),
            dtype: t[1].as_u64().and_then(|d| TensorDtype::from_id(d as u8)).ok_or_else(bad)?,
            shape: t[2].as_array().ok_or_else(bad)?.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect(),
            off: t[3].as_u64().ok_or_else(bad)?,
            nbytes: t[4].as_u64().ok_or_else(bad)?,
            hash: u64::from_str_radix(t[5].as_str().ok_or_else(bad)?, 16).map_err(|_| bad())?,
        };
        ensure!(e.off == at, "{}: {} starts at {}, not {at}", path.display(), e.name, e.off);
        at += e.nbytes;
        out.push(e);
    }
    ensure!(at == bytes, "{}: {at} bytes listed, {bytes} recorded", path.display());
    Ok((out, bytes))
}

/// One matrix or vector of the source in f32.
fn values(f: &SafeTensors, m: &TensorMeta, scale: Option<(&SafeTensors, &TensorMeta)>) -> anyhow::Result<Vec<f32>> {
    match m.dtype.as_str() {
        "F8_E4M3" => {
            let (sf, sm) = scale.ok_or_else(|| anyhow!("{}: FP8 without its scales", m.name))?;
            if sm.dtype == "F32" {
                ensure!(m.shape.len() == 2, "{}: FP8 {:?}", m.name, m.shape);
                return unpack_fp8_scale_inv(f.bytes(m), &to_f32("F32", sf.bytes(sm))?, m.shape[0], m.shape[1], 128);
            }
            ensure!(m.shape.len() == 2 && sm.dtype == "U8", "{}: FP8 {:?} with {} scales", m.name, m.shape, sm.dtype);
            ensure!(sm.shape == [m.shape[0], m.shape[1] / 32], "{}: scales {:?} for {:?}", m.name, sm.shape, m.shape);
            unpack_mxfp8_rowwise(f.bytes(m), sf.bytes(sm), m.shape[0], m.shape[1])
        }
        d => to_f32(d, f.bytes(m)),
    }
}

struct Job {
    name: String,
    at: (usize, usize),
    scale: Option<(usize, usize)>,
}

type Packed = Vec<(&'static str, TensorDtype, Vec<u8>)>;

/// Pack `what` from the shards in `src` into `out`. `kinds` limits the expert
/// codecs written (`gu4`, `gu2`); `common` is always written.
pub fn part(src: &Path, config_dir: &Path, what: What, kinds: &[String], out: &Path) -> anyhow::Result<()> {
    let t0 = std::time::Instant::now();
    let config = read_json(&config_dir.join("config.json"))?;
    let rel = release_of(&config, config_dir)?;
    let (arch, q) = (rel.arch, &config["quantization_config"]);
    ensure!(
        (rel.fp8)(q),
        "{arch}: not the FP8 this packer reads: {}",
        json!({ "quant_method": q["quant_method"], "fmt": q["fmt"], "scale_fmt": q["scale_fmt"], "weight_block_size": q["weight_block_size"] })
    );
    let n_layers = config["text_config"]["num_hidden_layers"].as_u64().ok_or_else(|| anyhow!("{arch}: no num_hidden_layers"))? as usize;

    let mut paths: Vec<PathBuf> = std::fs::read_dir(src)?.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "safetensors")).collect();
    paths.sort();
    let files: Vec<SafeTensors> = paths.iter().map(|p| open_safetensors(p)).collect::<anyhow::Result<_>>()?;
    let mut by_name: HashMap<&str, (usize, usize)> = HashMap::new();
    for (fi, f) in files.iter().enumerate() {
        for (ti, m) in f.tensors.iter().enumerate() {
            by_name.insert(&m.name, (fi, ti));
        }
    }
    let mut jobs: Vec<Job> = Vec::new();
    for (&n, &at) in &by_name {
        if n.ends_with(".weight_scale_inv") {
            continue;
        }
        let Some((w, name)) = (rel.place)(n, n_layers) else { bail!("{arch}: unknown tensor {n}") };
        if w == what {
            jobs.push(Job { name, at, scale: by_name.get(format!("{n}_scale_inv").as_str()).copied() });
        }
    }
    jobs.sort_by_key(|j| order_key(&j.name));
    // the release's index says what this part must hold
    let index = read_json(&config_dir.join("model.safetensors.index.json"))?;
    let have: HashSet<&str> = jobs.iter().map(|j| j.name.as_str()).collect();
    let mut want = 0usize;
    for n in index["weight_map"].as_object().ok_or_else(|| anyhow!("no weight_map"))?.keys().filter(|n| !n.ends_with(".weight_scale_inv")) {
        if let Some((w, name)) = (rel.place)(n, n_layers)
            && w == what
        {
            ensure!(have.contains(name.as_str()), "{arch}: {n} is not in the shards of {}", src.display());
            want += 1;
        }
    }
    ensure!(want == jobs.len() && want > 0, "{arch}: {} tensors found for {what:?}, the index lists {want}", jobs.len());

    std::fs::create_dir_all(out)?;
    let stem = what.stem();
    let mut outs: BTreeMap<&'static str, PartOut> = BTreeMap::new();
    let wanted = |k: &str| k == "common" || kinds.iter().any(|x| x == k);

    // A worker packs one tensor at a time on one thread; the writer puts the
    // results back into the jobs' order.
    let threads = crate::convert::encode_threads().max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done_to = std::sync::atomic::AtomicUsize::new(0);
    let pack = |j: &Job| -> anyhow::Result<Packed> {
        let f = &files[j.at.0];
        let m = &f.tensors[j.at.1];
        if (rel.verbatim)(&j.name, m) {
            // the router's choice bias comes in f32, everything else of these in bf16
            let dt = if m.dtype == "F32" { TensorDtype::F32 } else { TensorDtype::Bf16 };
            return Ok(vec![("common", dt, f.bytes(m).to_vec())]);
        }
        ensure!(m.shape.len() == 2, "{}: {} of shape {:?}", m.name, m.dtype, m.shape);
        let v = values(f, m, j.scale.map(|(a, b)| (&files[a], &files[a].tensors[b])))?;
        ensure!(v.iter().all(|x| x.is_finite()), "{}: a value that is not finite", m.name);
        Ok((rel.kinds_of)(&j.name)
            .iter()
            .filter(|(k, _)| wanted(k))
            .map(|&(k, q)| {
                let (dt, b) = quantize_2d(q, &v, m.shape[0], m.shape[1]);
                (k, dt, b)
            })
            .collect())
    };
    let (tx, rx) = std::sync::mpsc::channel::<(usize, anyhow::Result<Packed>)>();
    std::thread::scope(|s| -> anyhow::Result<()> {
        for _ in 0..threads {
            let (tx, next, done_to, jobs, pack) = (tx.clone(), &next, &done_to, &jobs, &pack);
            s.spawn(move || {
                crate::convert::one_encode_thread(|| {
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= jobs.len() {
                            break;
                        }
                        // stay near the writer: a slow early tensor must not let the rest pile up
                        while i > done_to.load(std::sync::atomic::Ordering::Acquire) + 6 * threads {
                            std::thread::sleep(std::time::Duration::from_millis(2));
                        }
                        let r = pack(&jobs[i]);
                        let failed = r.is_err();
                        if tx.send((i, r)).is_err() || failed {
                            next.store(jobs.len(), std::sync::atomic::Ordering::Relaxed);
                            break;
                        }
                    }
                })
            });
        }
        drop(tx);
        let mut wait: BTreeMap<usize, Packed> = BTreeMap::new();
        let mut at = 0usize;
        let mut first_err = None;
        for (i, r) in rx {
            match r {
                Ok(p) if first_err.is_none() => {
                    wait.insert(i, p);
                }
                Ok(_) => {}
                Err(e) => {
                    first_err.get_or_insert(e);
                    done_to.store(usize::MAX / 2, std::sync::atomic::Ordering::Release);
                }
            }
            while first_err.is_none()
                && let Some(p) = wait.remove(&at)
            {
                let j = &jobs[at];
                let shape = &files[j.at.0].tensors[j.at.1].shape;
                for (k, dt, b) in p {
                    if !outs.contains_key(k) {
                        outs.insert(k, PartOut::new(out, &stem, k)?);
                    }
                    outs.get_mut(k).unwrap().push(&j.name, dt, shape, &b)?;
                }
                at += 1;
                done_to.store(at, std::sync::atomic::Ordering::Release);
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => {
                ensure!(at == jobs.len(), "{arch}: {at} of {} tensors packed", jobs.len());
                Ok(())
            }
        }
    })?;
    let mut total = 0;
    for (_, o) in outs {
        total += o.finish()?;
    }
    eprintln!("{stem}: {} tensors, {:.2} GB in {:.1}s", jobs.len(), total as f64 / 1e9, t0.elapsed().as_secs_f64());
    Ok(())
}

pub(crate) struct JoinOpts<'a> {
    pub config_dir: &'a Path,
    /// Where the manifests are (and, with `write`, the payloads).
    pub parts: &'a Path,
    /// Part kinds in order; a later kind's tensor replaces an earlier one's.
    pub kinds: &'a [String],
    /// The profile's name in the header (`q4tp`, `q2tp-v2`).
    pub quant: &'a str,
    /// `{"<layer>": [kept expert ids]}`; `"mtp"` cuts the draft layer.
    pub keep: Option<&'a Path>,
    /// What the cut was chosen by, for the header.
    pub keep_note: Option<&'a str>,
    pub mtp: bool,
    pub vision: bool,
    pub output: &'a Path,
    pub write: bool,
}

enum From {
    Part(String),
    Inline(Vec<u8>),
}

/// The rows `ids` of a router table (`[experts, width]` or `[experts]`).
fn slice_rows(b: &[u8], n: usize, ids: &[usize]) -> Vec<u8> {
    let w = b.len() / n;
    ids.iter().flat_map(|&i| b[i * w..(i + 1) * w].iter().copied()).collect()
}

pub fn join(o: &JoinOpts) -> anyhow::Result<()> {
    let config = read_json(&o.config_dir.join("config.json"))?;
    let rel = release_of(&config, o.config_dir)?;
    let tc = &config["text_config"];
    let g = |k: &str| tc[k].as_u64().map(|v| v as usize).ok_or_else(|| anyhow!("{}: text_config has no {k}", rel.arch));
    let n_layers = g("num_hidden_layers")?;
    let n_exp = g(rel.experts)?;
    let keep: BTreeMap<String, Vec<usize>> = match o.keep {
        None => BTreeMap::new(),
        Some(p) => serde_json::from_value(read_json(p)?).with_context(|| format!("{}: {{\"layer\": [ids]}}", p.display()))?,
    };
    for (k, ids) in &keep {
        ensure!(!ids.is_empty() && ids.iter().all(|&e| e < n_exp) && ids.windows(2).all(|w| w[0] < w[1]), "keep list of layer {k}: ids must rise and stay below {n_exp}");
    }

    let mut stems = vec!["globals".to_string()];
    stems.extend((0..n_layers).map(|l| format!("l{l:02}")));
    if o.mtp {
        stems.push("mtp".into());
    }
    if o.vision {
        stems.push("vision".into());
    }
    // ---- the tensors in the file's order
    let mut list: Vec<(Entry, From)> = Vec::new();
    let mut readers: HashMap<String, std::fs::File> = HashMap::new();
    let mut read = |part: &str, e: &Entry| -> anyhow::Result<Vec<u8>> {
        if !readers.contains_key(part) {
            readers.insert(part.to_string(), std::fs::File::open(o.parts.join(format!("{part}.bin"))).with_context(|| format!("{part}.bin"))?);
        }
        let f = readers.get_mut(part).unwrap();
        let mut b = vec![0u8; e.nbytes as usize];
        f.seek(SeekFrom::Start(e.off))?;
        f.read_exact(&mut b)?;
        ensure!(hash64(&b) == e.hash, "{part}: {} does not match its hash", e.name);
        Ok(b)
    };
    let mut kept_ids = serde_json::Map::new();
    for stem in &stems {
        let mut here: BTreeMap<(usize, usize, usize, String), (Entry, String)> = BTreeMap::new();
        for k in o.kinds {
            let p = o.parts.join(format!("{stem}.{k}.json"));
            if !p.exists() {
                continue;
            }
            for e in read_manifest(&p)?.0 {
                here.insert(order_key(&e.name), (e, format!("{stem}.{k}")));
            }
        }
        ensure!(!here.is_empty(), "no manifests of {stem} in {}", o.parts.display());
        let li = stem.strip_prefix('l').and_then(|s| s.parse::<usize>().ok());
        let moe = here.keys().any(|k| k.0 == 1);
        if moe {
            let n = here.keys().filter(|k| k.0 == 1).count();
            ensure!(n == 3 * n_exp, "{stem}: {n} expert tensors, not {}", 3 * n_exp);
        }
        let ids = keep.get(&li.map_or(stem.clone(), |l| l.to_string())).filter(|_| moe);
        if let Some(ids) = ids {
            kept_ids.insert(li.map_or("mtp".into(), |l| l.to_string()), json!(ids));
        }
        for (key, (mut e, part)) in here {
            let Some(ids) = ids else {
                list.push((e, From::Part(part)));
                continue;
            };
            if key.0 == 1 {
                let Ok(new) = ids.binary_search(&key.1) else { continue };
                e.name = e.name.replacen(&format!(".experts.{}.", key.1), &format!(".experts.{new}."), 1);
                list.push((e, From::Part(part)));
            } else if e.name.ends_with(".mlp.gate.weight") || e.name.ends_with(".mlp.gate.e_score_correction_bias") {
                let b = slice_rows(&read(&part, &e)?, n_exp, ids);
                e.shape[0] = ids.len();
                (e.off, e.nbytes, e.hash) = (0, b.len() as u64, hash64(&b));
                list.push((e, From::Inline(b)));
            } else {
                list.push((e, From::Part(part)));
            }
        }
    }

    let kept: std::collections::BTreeSet<usize> = (0..n_layers).filter_map(|l| keep.get(&l.to_string()).map(Vec::len)).collect();
    let cut_all = (0..n_layers).filter(|&l| (rel.sparse)(tc, l)).all(|l| keep.contains_key(&l.to_string()));
    let n_now = if kept.len() == 1 && cut_all { *kept.iter().next().unwrap() } else { n_exp };
    let header = (rel.header)(o, &config, n_now, kept_ids)?;
    let vocab = std::fs::read(o.config_dir.join("tokenizer.json")).context("tokenizer.json")?;

    // ---- the file, or its head, tail and the ranges between
    let name_len = list.iter().map(|(e, _)| e.name.len()).sum::<usize>() / list.len().max(1) + 1;
    let gap = CmfStreamWriter::head_reserve_for(list.len(), name_len);
    let tmp = PathBuf::from(format!("{}.part", o.output.display()));
    let mut w = CmfStreamWriter::new(&tmp, gap).map_err(|e| anyhow!("create {}: {e}", tmp.display()))?;
    let mut inline: Vec<u8> = Vec::new();
    let mut segments: Vec<Value> = Vec::new();
    let mut end = 0u64;
    for (e, from) in &list {
        let off = match from {
            From::Inline(b) => {
                w.push(&e.name, e.dtype, &e.shape, b).map_err(|x| anyhow!("{}: {x}", e.name))?;
                w.data_len() - e.nbytes
            }
            From::Part(p) if o.write => {
                let b = read(p, e)?;
                w.push_bounded_prehashed(&e.name, e.dtype, &e.shape, &b, e.hash, 1 << 24).map_err(|x| anyhow!("{}: {x}", e.name))?;
                w.data_len() - e.nbytes
            }
            From::Part(_) => w.push_hole(&e.name, e.dtype, &e.shape, e.nbytes, e.hash).map_err(|x| anyhow!("{}: {x}", e.name))?,
        };
        if off > end {
            segments.push(json!(["zero", 0, off - end]));
        }
        match from {
            From::Part(p) => segments.push(json!([p, e.off, e.nbytes])),
            From::Inline(b) => {
                segments.push(json!(["inline", inline.len(), b.len()]));
                inline.extend_from_slice(b);
            }
        }
        end = off + e.nbytes;
    }
    let (count, data_len) = (w.tensor_count(), w.data_len());
    let data_off = w.data_offset();
    w.finish(&header, None, Some(&vocab)).map_err(|e| anyhow!("finish {}: {e}", tmp.display()))?;
    let size = std::fs::metadata(&tmp)?.len();
    if o.write {
        std::fs::rename(&tmp, o.output)?;
        eprintln!("{}: {count} tensors, {:.2} GB", o.output.display(), size as f64 / 1e9);
        return Ok(());
    }
    let side = |x: &str| PathBuf::from(format!("{}.{x}", o.output.display()));
    let mut f = std::fs::File::open(&tmp)?;
    let mut head = vec![0u8; data_off as usize];
    f.read_exact(&mut head)?;
    f.seek(SeekFrom::Start(data_off + data_len))?;
    let mut tail = Vec::new();
    f.read_to_end(&mut tail)?;
    drop(f);
    std::fs::remove_file(&tmp)?;
    std::fs::write(side("head"), &head)?;
    std::fs::write(side("tail"), &tail)?;
    std::fs::write(side("inline"), &inline)?;
    std::fs::write(side("plan.json"), serde_json::to_vec(&json!({ "bytes": size, "tensors": count, "data_off": data_off, "segments": segments }))?)?;
    eprintln!("{}: {count} tensors, {:.2} GB laid out in {} ranges", o.output.display(), size as f64 / 1e9, segments.len());
    Ok(())
}

fn header(o: &JoinOpts, config: &Value, n_exp: usize, kept_ids: serde_json::Map<String, Value>) -> anyhow::Result<CmfHeader> {
    let tc = &config["text_config"];
    let g = |k: &str| tc[k].as_u64().map(|v| v as usize).ok_or_else(|| anyhow!("glm_loop: text_config has no {k}"));
    let n_layers = g("num_hidden_layers")?;
    ensure!(
        tc["rope_interleave"] == true && tc["indexer_rope_interleave"] == true && tc["scoring_func"] == "sigmoid" && tc["norm_topk_prob"] == true && tc["n_group"] == 1,
        "glm_loop: a geometry this runtime does not know"
    );
    let (nope, rope) = (g("qk_nope_head_dim")?, g("qk_rope_head_dim")?);
    let arch: ModelArch = serde_json::from_value(json!({
        "arch_name": ARCH_NAME,
        "hidden_size": g("hidden_size")?,
        "intermediate_size": g("intermediate_size")?,
        "num_layers": n_layers,
        "num_attention_heads": g("num_attention_heads")?,
        "num_kv_heads": g("num_key_value_heads")?,
        "head_dim": nope + rope,
        "v_head_dim": g("v_head_dim")?,
        "vocab_size": g("vocab_size")?,
        "layer_types": vec!["FullAttention"; n_layers],
        "rms_norm_eps": tc["rms_norm_eps"].as_f64().unwrap_or(1e-5),
        "rope_theta": tc["rope_parameters"]["rope_theta"].as_f64().ok_or_else(|| anyhow!("glm_loop: no rope_theta"))?,
        "max_position_embeddings": g("max_position_embeddings")?,
        "linear_conv_kernel_dim": null,
        "linear_num_key_heads": null,
        "linear_num_value_heads": null,
        "mla": {
            "kv_lora_rank": g("kv_lora_rank")?,
            "qk_rope_head_dim": rope,
            "qk_nope_head_dim": nope,
            "v_head_dim": g("v_head_dim")?,
            "q_lora_rank": g("q_lora_rank")?,
        },
        "moe": {
            "num_experts": n_exp,
            "top_k": g("num_experts_per_tok")?,
            "moe_intermediate_size": g("moe_intermediate_size")?,
            "norm_topk_prob": true,
            "shared_expert_intermediate_size": g("moe_intermediate_size")? * g("n_shared_experts")?,
            "router_sigmoid": true,
            "routed_scaling_factor": tc["routed_scaling_factor"].as_f64().unwrap_or(1.0),
        },
    }))?;
    let side = |f: &str| read_json(&o.config_dir.join(f)).unwrap_or(Value::Null);
    let provenance = json!({
        "source": "zai-org/GLM-5.4",
        "base_model": "zai-org/GLM-5.4",
        "quant": o.quant,
        "license": "GLM-5.4 License",
        "glm_loop": {
            "text_config": tc,
            "vision_config": config.get("vision_config"),
            "image_token_id": config.get("image_token_id"),
            "image_start_token_id": config.get("image_start_token_id"),
            "image_end_token_id": config.get("image_end_token_id"),
            "video_token_id": config.get("video_token_id"),
            "rope_layout": "interleaved",
            "mtp": o.mtp,
            "processor": side("processor_config.json"),
        },
    });
    finish_header(o, config, arch, provenance, n_exp, g("n_routed_experts")?, kept_ids)
}

/// What every release's header has beside its architecture and its own provenance: the tokenizer's side, the sampling, the cut.
pub(crate) fn finish_header(o: &JoinOpts, config: &Value, arch: ModelArch, mut provenance: Value, n_exp: usize, n_src: usize, kept_ids: serde_json::Map<String, Value>) -> anyhow::Result<CmfHeader> {
    let generation = read_json(&o.config_dir.join("generation_config.json")).unwrap_or(Value::Null);
    let ids = |v: &Value| -> Vec<u32> {
        match v {
            Value::Array(a) => a.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect(),
            v => v.as_u64().map(|x| x as u32).into_iter().collect(),
        }
    };
    let mut eos = ids(&generation["eos_token_id"]);
    if eos.is_empty() {
        eos = ids(&config["eos_token_id"]);
    }
    ensure!(!eos.is_empty(), "{}: no eos_token_id", arch.arch_name);
    let mut sampling = serde_json::Map::new();
    for (k, to) in [("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k")] {
        if let Some(v) = generation.get(k).filter(|v| v.is_number()) {
            sampling.insert(to.into(), v.clone());
        }
    }
    if !sampling.is_empty() {
        provenance["sampling"] = Value::Object(sampling);
    }
    if !kept_ids.is_empty() {
        provenance["moe_defrag"] = json!({
            "tool": format!("cortiq glmloop-join {}", env!("CARGO_PKG_VERSION")),
            "num_experts_pre": n_src,
            "keep": n_exp,
            "chosen_by": o.keep_note,
            "kept_ids": Value::Object(kept_ids),
        });
    }
    let template = std::fs::read_to_string(o.config_dir.join("chat_template.jinja")).ok().filter(|s| !s.trim().is_empty());
    ensure!(template.is_some(), "{}: no chat_template.jinja in {}", arch.arch_name, o.config_dir.display());
    Ok(CmfHeader {
        format: "cmf".into(),
        version: cortiq_core::CMF_VERSION,
        arch,
        quant_type: QuantType::Q4Block,
        provenance: Some(provenance),
        tokenizer_config: Some(TokenizerBundle {
            chat_template: template,
            eos_token_ids: eos,
            bos_token_id: None,
            pad_token_id: config["text_config"]["pad_token_id"].as_u64().map(|x| x as u32),
        }),
        section_hashes: None,
        skills: Vec::new(),
        shard: None,
        calibration: None,
        routing: None,
        genome: None,
        lineage: Vec::new(),
        router: None,
        segments: Vec::new(),
    })
}

/// `cortiq glmloop-part` arguments: a struct of its own (not fields of the `Commands` variant), so that `main`'s parse and
/// dispatch frames stay small.
#[derive(clap::Args, Debug)]
pub(crate) struct PartCli {
    /// Directory with the shards that hold this part
    #[arg(long)]
    src: String,
    /// Directory with config.json and model.safetensors.index.json
    #[arg(long)]
    config: String,
    /// A layer number, globals, mtp or vision
    #[arg(long)]
    what: String,
    /// Codecs of the experts' gate/up projections to write
    #[arg(long, value_delimiter = ',', default_value = "gu4,gu2")]
    kinds: Vec<String>,
    #[arg(short, long)]
    output: String,
}

/// `cortiq glmloop-part`.
#[inline(never)]
pub(crate) fn run_part(a: PartCli) -> anyhow::Result<()> {
    for k in &a.kinds {
        ensure!(matches!(k.as_str(), "gu4" | "gu2"), "--kinds {k}: gu4 or gu2");
    }
    part(a.src.as_ref(), a.config.as_ref(), What::parse(&a.what)?, &a.kinds, a.output.as_ref())
}

/// `cortiq glmloop-join` arguments (a struct of its own, as `PartCli`).
#[derive(clap::Args, Debug)]
pub(crate) struct JoinCli {
    /// Directory with config.json, the tokenizer and the chat template
    #[arg(long)]
    config: String,
    /// Directory with the manifests (and the payloads, with --write)
    #[arg(long)]
    parts: String,
    /// Part kinds; a later one's tensors replace an earlier one's
    #[arg(long, value_delimiter = ',', default_value = "common,gu4")]
    kinds: Vec<String>,
    /// The profile's name in the header
    #[arg(long, default_value = "q4tp")]
    quant: String,
    /// Expert cut: {"<layer>": [kept expert ids], "mtp": [...]}
    #[arg(long)]
    keep: Option<String>,
    /// What the cut was chosen by (recorded in the header)
    #[arg(long)]
    keep_note: Option<String>,
    /// Leave the draft layer out
    #[arg(long, default_value_t = false)]
    no_mtp: bool,
    /// Leave the vision tower out
    #[arg(long, default_value_t = false)]
    no_vision: bool,
    #[arg(long, default_value_t = false)]
    write: bool,
    #[arg(short, long)]
    output: String,
}

/// `cortiq glmloop-join`.
#[inline(never)]
pub(crate) fn run_join(a: JoinCli) -> anyhow::Result<()> {
    join(&JoinOpts {
        config_dir: a.config.as_ref(),
        parts: a.parts.as_ref(),
        kinds: &a.kinds,
        quant: &a.quant,
        keep: a.keep.as_deref().map(Path::new),
        keep_note: a.keep_note.as_deref(),
        mtp: !a.no_mtp,
        vision: !a.no_vision,
        output: a.output.as_ref(),
        write: a.write,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use cortiq_core::CmfModel;

    pub(crate) const D: usize = 64;
    pub(crate) const EXPERTS: usize = 6;

    /// A deterministic byte stream; E4M3 codes stay clear of the two NaNs.
    pub(crate) struct Rng(pub u64);
    impl Rng {
        pub(crate) fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 24
        }
        pub(crate) fn fp8(&mut self) -> u8 {
            let b = (self.next() & 0xff) as u8;
            if b & 0x7f == 0x7f { b & 0x80 } else { b }
        }
    }

    pub(crate) struct Src {
        head: serde_json::Map<String, Value>,
        data: Vec<u8>,
        map: serde_json::Map<String, Value>,
        pub rng: Rng,
    }

    impl Src {
        pub(crate) fn new() -> Self {
            Self { head: Default::default(), data: Vec::new(), map: Default::default(), rng: Rng(7) }
        }
        /// One shard with its index, beside a tokenizer and `config`.
        pub(crate) fn finish(self, dir: &Path, config: &Value) {
            let h = serde_json::to_vec(&Value::Object(self.head)).unwrap();
            let mut f = (h.len() as u64).to_le_bytes().to_vec();
            f.extend(h);
            f.extend(self.data);
            std::fs::write(dir.join("model-00001-of-00001.safetensors"), f).unwrap();
            std::fs::write(dir.join("model.safetensors.index.json"), json!({ "weight_map": self.map }).to_string()).unwrap();
            std::fs::write(dir.join("tokenizer.json"), "{}").unwrap();
            std::fs::write(dir.join("chat_template.jinja"), "{{ messages }}").unwrap();
            std::fs::write(dir.join("generation_config.json"), r#"{"eos_token_id":[5,6],"temperature":1.0,"top_p":0.95}"#).unwrap();
            std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        }
        pub(crate) fn put(&mut self, name: &str, dtype: &str, shape: &[usize], b: Vec<u8>) {
            let at = self.data.len();
            self.data.extend(b);
            self.head.insert(name.into(), json!({ "dtype": dtype, "shape": shape, "data_offsets": [at, self.data.len()] }));
            self.map.insert(name.into(), json!("model-00001-of-00001.safetensors"));
        }
        fn fp8(&mut self, name: &str, r: usize, c: usize) {
            let w = (0..r * c).map(|_| self.rng.fp8()).collect();
            let s = (0..r * c / 32).map(|_| 112 + (self.rng.next() % 5) as u8).collect();
            self.put(&format!("{name}.weight"), "F8_E4M3", &[r, c], w);
            self.put(&format!("{name}.weight_scale_inv"), "U8", &[r, c / 32], s);
        }
        pub(crate) fn bf16(&mut self, name: &str, shape: &[usize]) {
            let n: usize = shape.iter().product();
            let b = (0..n).flat_map(|_| ((((self.rng.next() % 2001) as f32 / 1000.0 - 1.0).to_bits() >> 16) as u16).to_le_bytes()).collect();
            self.put(name, "BF16", shape, b);
        }
        fn layer(&mut self, li: usize, moe: bool) {
            let p = format!("model.language_model.layers.{li}");
            self.bf16(&format!("{p}.input_layernorm.weight"), &[D]);
            self.bf16(&format!("{p}.post_attention_layernorm.weight"), &[D]);
            self.fp8(&format!("{p}.self_attn.q_a_proj"), 32, D);
            self.fp8(&format!("{p}.self_attn.o_proj"), D, 64);
            if !moe {
                for k in ["gate_proj", "up_proj"] {
                    self.fp8(&format!("{p}.mlp.{k}"), 96, D);
                }
                self.fp8(&format!("{p}.mlp.down_proj"), D, 96);
                return;
            }
            self.bf16(&format!("{p}.mlp.gate.weight"), &[EXPERTS, D]);
            let bias = (0..EXPERTS).flat_map(|_| ((self.rng.next() % 2001) as f32 / 1000.0 - 1.0).to_le_bytes()).collect();
            self.put(&format!("{p}.mlp.gate.e_score_correction_bias"), "F32", &[EXPERTS], bias);
            for e in 0..EXPERTS {
                self.fp8(&format!("{p}.mlp.experts.{e}.gate_proj"), 32, D);
                self.fp8(&format!("{p}.mlp.experts.{e}.up_proj"), 32, D);
                self.fp8(&format!("{p}.mlp.experts.{e}.down_proj"), D, 32);
            }
        }
    }

    fn release(dir: &Path) {
        let mut s = Src::new();
        s.bf16("model.language_model.embed_tokens.weight", &[96, D]);
        s.bf16("lm_head.weight", &[96, D]);
        s.bf16("model.language_model.norm.weight", &[D]);
        for c in 0..2 {
            s.bf16(&format!("loop_region_gate_1_{c}.weight"), &[1, D]);
            s.bf16(&format!("loop_region_gate_1_{c}.bias"), &[1]);
        }
        s.layer(0, false);
        s.layer(1, true);
        s.layer(2, true);
        s.bf16("model.language_model.layers.2.eh_proj.weight", &[D, 2 * D]);
        s.bf16("model.visual.patch_embed.proj.weight", &[8, 3, 2, 2, 2]);
        let config = json!({
            "model_type": "glm_loop",
            "quantization_config": { "quant_method": "mxfp8", "scale_fmt": "ue8m0", "weight_block_size": [1, 32] },
            "text_config": {
                "hidden_size": D, "intermediate_size": 96, "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 2,
                "qk_nope_head_dim": 16, "qk_rope_head_dim": 16, "v_head_dim": 32, "kv_lora_rank": 32, "q_lora_rank": 32, "vocab_size": 96,
                "rms_norm_eps": 1e-5, "rope_parameters": { "rope_theta": 8000000 }, "max_position_embeddings": 4096, "n_routed_experts": EXPERTS,
                "num_experts_per_tok": 2, "moe_intermediate_size": 32, "n_shared_experts": 1, "routed_scaling_factor": 2.5, "norm_topk_prob": true,
                "scoring_func": "sigmoid", "n_group": 1, "rope_interleave": true, "indexer_rope_interleave": true, "pad_token_id": 5,
                "mlp_layer_types": ["dense", "sparse"],
            },
        });
        s.finish(dir, &config);
    }

    pub(crate) fn opts<'a>(dir: &'a Path, parts: &'a Path, kinds: &'a [String], out: &'a Path) -> JoinOpts<'a> {
        JoinOpts { config_dir: dir, parts, kinds, quant: "q2tp-v2", keep: None, keep_note: None, mtp: true, vision: true, output: out, write: true }
    }

    #[test]
    fn parts_join_into_the_same_file_streamed_or_written() {
        let _env = crate::convert::tests::ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("hf");
        let parts = tmp.path().join("parts");
        std::fs::create_dir_all(&dir).unwrap();
        release(&dir);
        let both = ["gu4".to_string(), "gu2".to_string()];
        for w in [What::Globals, What::Layer(0), What::Layer(1), What::Mtp, What::Vision] {
            part(&dir, &dir, w, &both, &parts).unwrap();
        }
        assert!(part(&dir, &dir, What::Layer(7), &both, &parts).is_err());

        let kinds = ["common".to_string(), "gu2".to_string()];
        let (a, b) = (tmp.path().join("a.cmf"), tmp.path().join("b.cmf"));
        join(&opts(&dir, &parts, &kinds, &a)).unwrap();
        join(&JoinOpts { write: false, ..opts(&dir, &parts, &kinds, &b) }).unwrap();
        // the ranges of the plan, streamed, are the written file
        let side = |x: &str| std::fs::read(format!("{}.{x}", b.display())).unwrap();
        let plan: Value = serde_json::from_slice(&side("plan.json")).unwrap();
        let mut s = side("head");
        for g in plan["segments"].as_array().unwrap() {
            let (from, at, n) = (g[0].as_str().unwrap(), g[1].as_u64().unwrap() as usize, g[2].as_u64().unwrap() as usize);
            match from {
                "zero" => s.resize(s.len() + n, 0),
                "inline" => s.extend_from_slice(&side("inline")[at..at + n]),
                p => s.extend_from_slice(&std::fs::read(parts.join(format!("{p}.bin"))).unwrap()[at..at + n]),
            }
        }
        s.extend(side("tail"));
        assert_eq!(s.len() as u64, plan["bytes"].as_u64().unwrap());
        assert!(s == std::fs::read(&a).unwrap(), "the streamed file differs from the written one");

        let m = CmfModel::open(&a).unwrap();
        assert!(m.verify().is_empty());
        let dt = |n: &str| m.tensor(n).unwrap_or_else(|| panic!("{n}")).dtype;
        assert_eq!(dt("model.layers.1.mlp.experts.3.up_proj.weight"), TensorDtype::Q2TiledP);
        assert_eq!(dt("model.layers.1.mlp.experts.3.down_proj.weight"), TensorDtype::Q4TiledP);
        assert_eq!(dt("model.mtp.0.mlp.experts.5.gate_proj.weight"), TensorDtype::Q2TiledP);
        assert_eq!(dt("model.mtp.0.eh_proj.weight"), TensorDtype::Q4TiledP);
        assert_eq!(dt("model.layers.1.self_attn.o_proj.weight"), TensorDtype::Q4TiledP);
        assert_eq!(dt("lm_head.weight"), TensorDtype::Q8_2f);
        for n in ["loop_region_gate_1_1.weight", "model.layers.0.input_layernorm.weight", "vision.patch_embed.proj.weight", "model.layers.1.mlp.gate.weight"] {
            assert_eq!(dt(n), TensorDtype::Bf16, "{n}");
        }
        assert_eq!(dt("model.layers.1.mlp.gate.e_score_correction_bias"), TensorDtype::F32);
        assert_eq!(m.header.tokenizer_config.as_ref().unwrap().eos_token_ids, [5, 6]);

        // a worker's one-thread encoding is the ordinary encoder's
        let src = open_safetensors(&dir.join("model-00001-of-00001.safetensors")).unwrap();
        let of = |n: &str| src.tensors.iter().find(|t| t.name == n).unwrap();
        let n = "model.language_model.layers.1.mlp.experts.2.gate_proj.weight";
        let v = values(&src, of(n), Some((&src, of(&format!("{n}_scale_inv"))))).unwrap();
        let (_, want) = quantize_2d(Quant::Q2TiledP, &v, 32, D);
        assert!(m.tensor_bytes("model.layers.1.mlp.experts.2.gate_proj.weight").unwrap() == want);

        // a cut keeps the listed experts, renumbered, with their router rows
        let keep = tmp.path().join("keep.json");
        std::fs::write(&keep, r#"{"1":[0,2,3,5]}"#).unwrap();
        let c = tmp.path().join("c.cmf");
        join(&JoinOpts { keep: Some(&keep), keep_note: Some("test"), ..opts(&dir, &parts, &kinds, &c) }).unwrap();
        let cut = CmfModel::open(&c).unwrap();
        assert!(cut.verify().is_empty());
        assert_eq!(cut.arch().moe.as_ref().unwrap().num_experts, 4);
        for (new, old) in [0usize, 2, 3, 5].into_iter().enumerate() {
            for k in ["gate_proj", "up_proj", "down_proj"] {
                let e = |x: usize| format!("model.layers.1.mlp.experts.{x}.{k}.weight");
                assert!(cut.tensor_bytes(&e(new)).unwrap() == m.tensor_bytes(&e(old)).unwrap());
            }
            let row = |m: &CmfModel, i: usize| m.tensor_bytes("model.layers.1.mlp.gate.weight").unwrap()[i * 2 * D..(i + 1) * 2 * D].to_vec();
            assert_eq!(row(&cut, new), row(&m, old));
        }
        assert!(cut.tensor("model.layers.1.mlp.experts.4.up_proj.weight").is_none());
        assert_eq!(cut.tensor("model.mtp.0.mlp.gate.weight").unwrap().shape, [EXPERTS, D]);
    }
}
