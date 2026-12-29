//! Pack TelegramMessenger/TinyASR into one `.cmf`: any number of language
//! packs, the voice activity model and the language router.
//!
//! `cortiq convert --model <dir> --output x.cmf` comes here when `<dir>` (or
//! its `models/`) holds `*.tzf.gz` files. `CMF_TINYASR_ONLY=en-ru-uk,be`
//! keeps some of the packs.
//!
//! The language detector comes from `checkpoints/float32/tinylid`, the
//! examples its router learns the languages from out of
//! `CMF_TINYASR_VOICES=<dir>`: `<dir>/<language>/*.wav`, a few dozen clips
//! each or more. A language there that the detector's own head has never
//! heard of is routed all the same.
//!
//! The weights keep the 4-bit grid they were trained on; nothing is
//! quantized again. What changes is how they are written down: the packs are
//! fine-tuned from common ancestors, so each is entropy-coded against its
//! nearest relatives (`cortiq_engine::tinyasr::pack`). What the released
//! files hold in float32 (biases, convolutions, positions) becomes half
//! precision, the stack projections 8-bit.

use cortiq_core::CmfModel;
use cortiq_core::format::{CmfHeader, TensorSpecRef};
use cortiq_core::types::{ModelArch, QuantType, TensorDtype};
use cortiq_engine::tinyasr::lid::{Lid, Topology};
use cortiq_engine::tinyasr::pack::{self, Codes, Data, Tensor, Weights};
use cortiq_engine::tinyasr::{ARCH_NAME, HEARD};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Packs whose version of a language is preferred when several have it.
const FIRST: [&str; 3] = ["en-ru-uk", "en-es-it-pt", "bn"];
/// A pack may need this many others unpacked before it.
const MAX_RELATIVES: usize = 4;

/// `f` over the items on every core, results in order.
fn spread<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done: Vec<std::sync::Mutex<Option<R>>> = items.iter().map(|_| std::sync::Mutex::new(None)).collect();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(items.len());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(item) = items.get(i) else { break };
                    *done[i].lock().unwrap() = Some(f(item));
                }
            });
        }
    });
    done.into_iter().map(|d| d.into_inner().unwrap().unwrap()).collect()
}

/// The packs of a directory, `(name, path)`.
fn packs_of(dir: &Path) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    for d in [dir.join("models"), dir.to_path_buf()] {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let file = e.file_name().to_string_lossy().to_string();
            if let Some(name) = file.strip_suffix(".tzf.gz").or(file.strip_suffix(".tzf")) {
                if !out.iter().any(|(n, _)| n == name) {
                    out.push((name.to_string(), e.path()));
                }
            }
        }
    }
    out.sort();
    out
}

pub(crate) fn detect(dir: &Path) -> bool {
    dir.is_dir() && !packs_of(dir).is_empty()
}

fn read_file(path: &Path) -> anyhow::Result<Vec<u8>> {
    let raw = std::fs::read(path).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
    if raw.starts_with(&[0x1f, 0x8b]) {
        let mut out = Vec::new();
        flate2::read::GzDecoder::new(raw.as_slice()).read_to_end(&mut out).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        return Ok(out);
    }
    Ok(raw)
}

/// A released pack.
struct Source {
    name: String,
    cfg: BTreeMap<String, i64>,
    text: BTreeMap<String, String>,
    pieces: Vec<String>,
    weights: Weights,
}

struct Cursor<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> anyhow::Result<&'a [u8]> {
        let s = self.b.get(self.at..self.at.saturating_add(n)).ok_or_else(|| anyhow::anyhow!("the file is cut short"))?;
        self.at += n;
        Ok(s)
    }
    fn u8(&mut self) -> anyhow::Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> anyhow::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn string(&mut self) -> anyhow::Result<String> {
        let n = u16::from_le_bytes(self.take(2)?.try_into()?) as usize;
        Ok(std::str::from_utf8(self.take(n)?)?.to_string())
    }
    fn align(&mut self) -> anyhow::Result<()> {
        self.take(self.at.wrapping_neg() % 4).map(|_| ())
    }
}

/// Kept out of the file: the end-of-utterance head of live captions and the scales no path reads.
fn unused(name: &str) -> bool {
    name.starts_with("eou_head.") || name.contains(".layers.") && name.ends_with(".bypass_scale") && !name.contains(".bypass.") && !name.contains(".bypass_mid.")
}

fn parse(name: &str, b: &[u8]) -> anyhow::Result<Source> {
    let mut c = Cursor { b, at: 0 };
    let magic = c.take(4)?;
    anyhow::ensure!(magic.starts_with(b"TZF") && (b'1'..=b'7').contains(&magic[3]), "not a TinyASR pack this version knows");
    let mut cfg = BTreeMap::new();
    for _ in 0..c.u32()? {
        let k = c.string()?;
        cfg.insert(k, c.u32()? as i32 as i64);
    }
    let mut text = BTreeMap::new();
    if magic[3] > b'2' {
        for _ in 0..c.u32()? {
            let k = c.string()?;
            text.insert(k, c.string()?);
        }
    }
    let mut tensors = Vec::new();
    for _ in 0..c.u32()? {
        let tname = c.string()?;
        let (kind, nd) = (c.u8()?, c.u8()? as usize);
        let shape = (0..nd).map(|_| Ok(c.u32()? as usize)).collect::<anyhow::Result<Vec<_>>>()?;
        let len: usize = shape.iter().product();
        let data = if kind == 0 {
            c.align()?;
            let v: Vec<f32> = c.take(4 * len)?.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            if nd == 2 && tname.ends_with(".proj.weight") { Data::Codes(Codes::round(&v, shape[0], 8, 64)) } else { Data::F16(pack::f16_bits(&v)) }
        } else {
            let (bits, group, half) = (c.u8()?, c.u32()? as usize, c.u8()? != 0);
            anyhow::ensure!(nd >= 2 && matches!(bits, 4 | 8) && group > 0 && shape[0] > 0, "{tname}: an unknown grid");
            c.align()?;
            let (rows, cols) = (shape[0], len / shape[0]);
            let wide = cols.div_ceil(group) * group;
            let raw = c.take(if bits == 4 { (rows * wide).div_ceil(2) } else { rows * wide })?;
            let code = |i: usize| if bits == 4 { (raw[i / 2] >> (4 * (i % 2)) & 15) as i8 - 8 } else { raw[i] as i8 };
            let mut q = Vec::with_capacity(len);
            for r in 0..rows {
                q.extend((0..cols).map(|k| code(r * wide + k)));
            }
            c.align()?;
            let n = rows * wide / group;
            let scale = if half {
                c.take(2 * n)?.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect()
            } else {
                pack::f16_bits(&c.take(4 * n)?.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>())
            };
            // one scale a row: the padding beyond the row holds no weights
            Data::Codes(Codes { bits, rows, cols, group: group.min(cols.max(1)), q, scale })
        };
        if !unused(&tname) {
            tensors.push(Tensor { name: tname, shape, data });
        }
    }
    let pieces = (0..c.u32()?).map(|_| c.string()).collect::<anyhow::Result<Vec<_>>>()?;
    anyhow::ensure!(!pieces.iter().any(|p| p.contains('\n')), "a unit with a line break");
    Ok(Source { name: name.to_string(), cfg, text, pieces, weights: Weights::new(tensors) })
}

/// Every eighth group of rows of the 4-bit matrices: enough to tell how close two packs are.
fn sample(w: &Weights) -> Weights {
    let tensors = w
        .tensors
        .iter()
        .filter_map(|t| match &t.data {
            Data::Codes(c) if c.bits == 4 && c.rows >= 64 => {
                let g = c.groups();
                let rows: Vec<usize> = (0..c.rows).step_by(16).collect();
                let q = rows.iter().flat_map(|r| c.q[r * c.cols..(r + 1) * c.cols].iter().copied()).collect();
                let scale = rows.iter().flat_map(|r| c.scale[r * g..(r + 1) * g].iter().copied()).collect();
                let data = Data::Codes(Codes { bits: 4, rows: rows.len(), cols: c.cols, group: c.group, q, scale });
                Some(Tensor { name: t.name.clone(), shape: vec![rows.len(), c.cols], data })
            }
            _ => None,
        })
        .collect();
    Weights { tensors }
}

/// The order to write the packs in and the relatives each is stored against.
fn family(packs: &[Source], names: &[String]) -> anyhow::Result<Vec<(usize, Vec<usize>)>> {
    let small: Vec<Weights> = spread(packs, |p| sample(&p.weights));
    let n = packs.len();
    let kin = |a: usize, b: usize| packs[a].cfg.contains_key("arch") == packs[b].cfg.contains_key("arch");
    let size = |i: usize, of: &[usize]| -> usize {
        let of: Vec<&Weights> = of.iter().map(|p| &small[*p]).collect();
        pack::encode_pack(&small[i], &of, names).map_or(usize::MAX, |b| b.len())
    };
    let pairs: Vec<(usize, usize)> = (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).filter(|(i, j)| *i == *j || kin(*i, *j)).collect();
    let cost: BTreeMap<(usize, usize), usize> = spread(&pairs, |&(i, j)| ((i, j), size(i, if i == j { &[] } else { std::slice::from_ref(&j) }))).into_iter().collect();
    let mut order: Vec<(usize, Vec<usize>)> = Vec::new();
    // everything that has to be unpacked before pack `i`
    let mut needs: Vec<std::collections::BTreeSet<usize>> = vec![Default::default(); n];
    for arch in [false, true] {
        let group: Vec<usize> = (0..n).filter(|i| packs[*i].cfg.contains_key("arch") == arch).collect();
        let Some(&root) = group.iter().min_by_key(|r| group.iter().map(|i| cost[&(*i, **r)]).sum::<usize>()) else { continue };
        order.push((root, Vec::new()));
        let mut placed = vec![root];
        while placed.len() < group.len() {
            let gain = |i: usize, p: usize| cost[&(i, i)] as i64 - cost[&(i, p)] as i64;
            let (i, p) = group
                .iter()
                .filter(|i| !placed.contains(i))
                .flat_map(|i| placed.iter().map(move |p| (*i, *p)))
                .filter(|(_, p)| needs[*p].len() < MAX_RELATIVES)
                .max_by_key(|(i, p)| (gain(*i, *p), std::cmp::Reverse((*i, *p))))
                .unwrap();
            let mut need = needs[p].clone();
            need.insert(p);
            let mut parents = vec![p];
            // a second relative, when it says something the first does not
            let others: Vec<usize> = placed
                .iter()
                .copied()
                .filter(|q| *q != p)
                .filter(|q| {
                    let mut all = need.clone();
                    all.extend(&needs[*q]);
                    all.insert(*q);
                    all.len() <= MAX_RELATIVES
                })
                .collect();
            let second = spread(&others, |&q| (size(i, &[p, q]), q)).into_iter().min();
            if let Some((_, q)) = second.filter(|(s, _)| (*s as f64) < 0.985 * cost[&(i, p)] as f64) {
                parents.push(q);
                need.extend(needs[q].clone());
                need.insert(q);
            }
            needs[i] = need;
            placed.push(i);
            order.push((i, parents));
        }
    }
    Ok(order)
}

/// The named tensors of an ONNX file, sub-graphs included.
fn onnx_tensors(b: &[u8]) -> anyhow::Result<BTreeMap<String, (Vec<usize>, Vec<f32>)>> {
    fn varint(b: &[u8], i: &mut usize) -> anyhow::Result<u64> {
        let (mut v, mut s) = (0u64, 0);
        loop {
            let x = *b.get(*i).ok_or_else(|| anyhow::anyhow!("onnx: cut short"))?;
            *i += 1;
            v |= ((x & 127) as u64) << s;
            s += 7;
            if x < 128 || s > 63 {
                return Ok(v);
            }
        }
    }
    fn fields(b: &[u8]) -> anyhow::Result<Vec<(u64, u64, &[u8])>> {
        let (mut i, mut out) = (0, Vec::new());
        while i < b.len() {
            let key = varint(b, &mut i)?;
            let (v, n) = match key & 7 {
                0 => (varint(b, &mut i)?, 0),
                1 => (0, 8),
                2 => (0, varint(b, &mut i)? as usize),
                5 => (0, 4),
                _ => anyhow::bail!("onnx: an unknown field"),
            };
            let s = b.get(i..i.saturating_add(n)).ok_or_else(|| anyhow::anyhow!("onnx: cut short"))?;
            i += n;
            out.push((key >> 3, v, s));
        }
        Ok(out)
    }
    fn graph(b: &[u8], out: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>) -> anyhow::Result<()> {
        for (f, _, s) in fields(b)? {
            match f {
                // a node: the graphs among its attributes
                1 => {
                    for (_, _, a) in fields(s)?.into_iter().filter(|x| x.0 == 5) {
                        for (_, _, g) in fields(a)?.into_iter().filter(|x| x.0 == 6) {
                            graph(g, out)?;
                        }
                    }
                }
                5 => {
                    let (mut name, mut dims, mut raw, mut kind) = (String::new(), Vec::new(), &[][..], 0);
                    for (f, v, s) in fields(s)? {
                        match f {
                            1 if s.is_empty() => dims.push(v as usize),
                            1 => {
                                let mut i = 0;
                                while i < s.len() {
                                    dims.push(varint(s, &mut i)? as usize);
                                }
                            }
                            2 => kind = v,
                            8 => name = String::from_utf8_lossy(s).to_string(),
                            4 | 9 => raw = s,
                            _ => {}
                        }
                    }
                    if kind == 1 && raw.len() == 4 * dims.iter().product::<usize>() {
                        out.insert(name, (dims, raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()));
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
    let mut out = BTreeMap::new();
    for (_, _, g) in fields(b)?.into_iter().filter(|x| x.0 == 7) {
        graph(g, &mut out)?;
    }
    Ok(out)
}

/// Clips of a language the router learns at most from, and the main directions it keeps.
const CLIPS: usize = 1000;
const DIRECTIONS: usize = 4;

/// The language detector as released in float32: its weights under the names
/// `cortiq_engine::tinyasr::lid` knows, 8-bit but for the norms and the head,
/// and the languages of its head.
fn detector(dir: &Path) -> anyhow::Result<Option<(Weights, Vec<String>)>> {
    let Some(d) = [dir.join("checkpoints/float32/tinylid"), dir.join("tinylid")].into_iter().find(|d| d.join("model.safetensors").is_file()) else { return Ok(None) };
    let config: serde_json::Value = serde_json::from_slice(&std::fs::read(d.join("config.json"))?)?;
    let codes: Vec<String> = config["langs"].as_array().into_iter().flatten().filter_map(|v| v.as_str()).map(|s| s.to_string()).collect();
    let src = cortiq_engine::vae::read_safetensors(&d.join("model.safetensors")).map_err(anyhow::Error::msg)?;
    let get = |n: &str| src.get(n).ok_or_else(|| anyhow::anyhow!("{}: no tensor {n}", d.display()));
    let mut out = Vec::new();
    // The network was trained on this grid (`qat` of its config), and what is
    // released in float32 lies beside it: finer codes of those weights make a
    // worse detector. 4 bits, a step for 32 weights, in the first convolution
    // one for a whole row.
    let mut codes_of = |name: &str, v: &[f32], rows: usize| {
        let cols = v.len() / rows;
        let group = if name == "conv1" { cols } else { 32 };
        out.push(Tensor { name: format!("{name}.weight"), shape: vec![rows, cols], data: Data::Codes(Codes::round(v, rows, 4, group)) });
    };
    for (to, from) in [("conv1", "encoder.conv1"), ("conv2", "encoder.conv2"), ("pool", "attn"), ("head", "head")] {
        // a convolution stays as released, [out][in][3]
        let t = get(&format!("{from}.weight"))?;
        codes_of(to, &t.data, t.shape[0]);
    }
    let layers = (0..).take_while(|l| src.contains_key(&format!("encoder.layers.{l}.fc1.weight"))).count();
    let of = |l: usize, n: &str| format!("encoder.layers.{l}.{n}");
    for l in 0..layers {
        let (q, k) = (get(&of(l, "self_attn.q_proj.weight"))?, get(&of(l, "self_attn.k_proj.weight"))?);
        codes_of(&format!("layers.{l}.qk"), &[&q.data[..], &k.data].concat(), 2 * q.shape[0]);
        for (to, from) in [("v", "self_attn.v_proj"), ("o", "self_attn.out_proj"), ("fc1", "fc1"), ("fc2", "fc2")] {
            let t = get(&of(l, &format!("{from}.weight")))?;
            codes_of(&format!("layers.{l}.{to}"), &t.data, t.shape[0]);
        }
    }
    let mut plain = |name: String, shape: Vec<usize>, v: &[f32]| out.push(Tensor { name, shape, data: Data::F16(pack::f16_bits(v)) });
    let mut copies = vec![("conv1.bias".to_string(), "encoder.conv1.bias".to_string()), ("conv2.bias".into(), "encoder.conv2.bias".into())];
    copies.extend([("pool.bias".into(), "attn.bias".into()), ("head.bias".into(), "head.bias".into())]);
    for (to, from) in [("norm", "encoder.layer_norm"), ("head_norm", "norm")] {
        copies.extend(["weight", "bias"].map(|w| (format!("{to}.{w}"), format!("{from}.{w}"))));
    }
    for l in 0..layers {
        let q = get(&of(l, "self_attn.q_proj.bias"))?;
        // keys have no bias
        plain(format!("layers.{l}.qk.bias"), vec![2 * q.data.len()], &[&q.data[..], &vec![0.0; q.data.len()]].concat());
        for (to, from) in [("v", "self_attn.v_proj"), ("o", "self_attn.out_proj"), ("fc1", "fc1"), ("fc2", "fc2")] {
            copies.push((format!("layers.{l}.{to}.bias"), of(l, &format!("{from}.bias"))));
        }
        for (to, from) in [("norm1", "self_attn_layer_norm"), ("norm2", "final_layer_norm")] {
            copies.extend(["weight", "bias"].map(|w| (format!("layers.{l}.{to}.{w}"), of(l, &format!("{from}.{w}")))));
        }
    }
    for (to, from) in copies {
        let t = get(&from)?;
        plain(to, t.shape.clone(), &t.data);
    }
    Ok(Some((Weights::new(out), codes)))
}

/// The router: a topology of its own for every language of `dir`, fitted by
/// the engine's router from that language's clips alone. Only `spoken`
/// languages, those the file writes, are looked at.
fn topologies(w: &Weights, codes: &[String], dir: &Path, spoken: &std::collections::BTreeSet<&str>) -> anyhow::Result<Vec<Topology>> {
    let copy = w.tensors.iter().map(|t| Tensor { name: t.name.clone(), shape: t.shape.clone(), data: t.data.clone() }).collect();
    let lid = Lid::new(Weights::new(copy), codes.to_vec(), Vec::new()).map_err(anyhow::Error::msg)?;
    let pool = cortiq_engine::pool::Pool::from_env();
    let sorted = |d: &Path| -> anyhow::Result<Vec<PathBuf>> {
        let mut v = std::fs::read_dir(d).map_err(|e| anyhow::anyhow!("{}: {e}", d.display()))?.flatten().map(|e| e.path()).collect::<Vec<_>>();
        v.sort();
        Ok(v)
    };
    let mut out = Vec::new();
    for d in sorted(dir)?.into_iter().filter(|d| d.is_dir()) {
        let code = d.file_name().unwrap_or_default().to_string_lossy().to_string();
        if !spoken.contains(code.as_str()) {
            continue;
        }
        let clips: Vec<PathBuf> = sorted(&d)?.into_iter().filter(|f| f.extension().is_some_and(|e| e == "wav")).take(CLIPS).collect();
        let mut phi: Vec<Vec<f32>> = Vec::with_capacity(clips.len());
        let mut short: Vec<f32> = Vec::with_capacity(clips.len());
        let own = codes.iter().position(|c| *c == code);
        for part in clips.chunks(64) {
            let sound = spread(part, |f| cortiq_engine::tinyasr::read_audio(f)).into_iter().collect::<Result<Vec<_>, _>>().map_err(anyhow::Error::msg)?;
            let heads: Vec<&[f32]> = sound.iter().map(|s| &s[..s.len().min(HEARD)]).collect();
            for h in lid.hear(&heads, pool.as_deref()) {
                let first = codes.iter().zip(&h.logits).filter(|(c, _)| spoken.contains(c.as_str())).fold(f32::MIN, |a, (_, v)| a.max(*v));
                short.extend(own.map(|i| first - h.logits[i]));
                phi.push(h.phi);
            }
        }
        let fitted = cortiq_engine::router::fit_descriptor_parts(&phi, &[], 0, DIRECTIONS).filter(|t| t.rank == DIRECTIONS);
        let Some(t) = fitted else {
            eprintln!("  router: {code} has too few clips ({}), left out", phi.len());
            continue;
        };
        let get = |s: &str| cortiq_engine::router::decode_f16(s).ok_or_else(|| anyhow::anyhow!("{code}: a damaged descriptor"));
        short.sort_by(f32::total_cmp);
        let missed = short.get(short.len() / 2).copied().unwrap_or(0.0);
        eprintln!("  router: {code} from {} clips, error {:.3}, missed by the head by {missed:.1}", phi.len(), t.err_mean.unwrap_or(0.0));
        let (mean, basis) = (get(&t.mean)?, get(&t.basis)?);
        out.push(Topology { code, mean, basis, missed });
    }
    Ok(out)
}

struct Planned {
    name: String,
    dtype: TensorDtype,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn half(name: String, shape: Vec<usize>, v: &[f32]) -> Planned {
    Planned { name, dtype: TensorDtype::F16, shape, bytes: pack::f16_bits(v).iter().flat_map(|b| b.to_le_bytes()).collect() }
}

fn blob(name: String, bytes: Vec<u8>) -> Planned {
    Planned { name, dtype: TensorDtype::U8, shape: vec![bytes.len()], bytes }
}

pub fn convert(dir: &Path, output: &str) -> anyhow::Result<()> {
    let t0 = std::time::Instant::now();
    let mut files = packs_of(dir);
    if let Ok(only) = std::env::var("CMF_TINYASR_ONLY") {
        let want: Vec<&str> = only.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
        if let Some(w) = want.iter().find(|w| !files.iter().any(|(n, _)| n == *w)) {
            anyhow::bail!("CMF_TINYASR_ONLY: no pack '{w}' in {}", dir.display());
        }
        files.retain(|(n, _)| want.contains(&n.as_str()));
    }
    let packs: Vec<Source> = spread(&files, |(name, path)| parse(name, &read_file(path)?).map_err(|e| anyhow::anyhow!("{}: {e}", path.display())))
        .into_iter()
        .collect::<anyhow::Result<_>>()?;
    // a file of one language has nothing to tell apart
    let spoken: std::collections::BTreeSet<&str> = packs.iter().flat_map(|p| p.text.iter()).filter(|(k, _)| k.strip_prefix("lang.").is_some_and(|k| k.parse::<usize>().is_ok())).map(|(_, tag)| cortiq_engine::tinyasr::spoken(tag)).collect();
    let heard = if spoken.len() > 1 { detector(dir)? } else { None };
    let lid = heard.iter().flat_map(|(w, _)| &w.tensors);
    let mut names: Vec<String> = packs.iter().flat_map(|p| &p.weights.tensors).chain(lid).map(|t| t.name.clone()).collect();
    names.sort();
    names.dedup();
    let order = family(&packs, &names)?;
    let place = |i: usize| order.iter().position(|(o, _)| *o == i).unwrap();
    let blobs: Vec<Vec<u8>> = spread(&order, |(i, parents)| {
        let of: Vec<&Weights> = parents.iter().map(|p| &packs[*p].weights).collect();
        pack::encode_pack(&packs[*i].weights, &of, &names).map_err(|e| anyhow::anyhow!("{}: {e}", packs[*i].name))
    })
    .into_iter()
    .collect::<anyhow::Result<_>>()?;
    let mut planned = vec![blob("names".into(), names.join("\n").into_bytes())];
    let (mut meta, mut languages) = (Vec::new(), Vec::new());
    for ((i, parents), b) in order.iter().zip(blobs) {
        let p = &packs[*i];
        let of: Vec<&str> = parents.iter().map(|p| packs[*p].name.as_str()).collect();
        eprintln!("  {}: {:.1} MB{}", p.name, b.len() as f64 / 1e6, if of.is_empty() { String::new() } else { format!(" against {}", of.join(" and ")) });
        let mut k = 0;
        while let Some(tag) = p.text.get(&format!("lang.{k}")) {
            languages.push((tag.clone(), place(*i), k, FIRST.iter().position(|f| *f == p.name).unwrap_or(FIRST.len())));
            k += 1;
        }
        planned.push(blob(format!("pack.{}", p.name), b));
        planned.push(blob(format!("pieces.{}", p.name), p.pieces.join("\n").into_bytes()));
        meta.push(serde_json::json!({"name": p.name, "parents": parents.iter().map(|p| place(*p)).collect::<Vec<_>>(), "cfg": p.cfg, "text": p.text}));
    }
    languages.sort_by(|a, b| (&a.0, a.3, a.1).cmp(&(&b.0, b.3, b.1)));
    match &heard {
        Some((w, codes)) => {
            let b = pack::encode_pack(w, &[], &names).map_err(anyhow::Error::msg)?;
            eprintln!("  language detector: {:.1} MB, {} languages", b.len() as f64 / 1e6, codes.len());
            planned.push(blob("lid".into(), b));
            planned.push(blob("lid.languages".into(), codes.join("\n").into_bytes()));
            if let Some(voices) = std::env::var_os("CMF_TINYASR_VOICES") {
                let t = topologies(w, codes, Path::new(&voices), &spoken)?;
                anyhow::ensure!(!t.is_empty(), "CMF_TINYASR_VOICES: no <language>/*.wav there");
                let all: Vec<f32> = t.iter().flat_map(|t| t.mean.iter().chain(&t.basis)).copied().collect();
                planned.push(half("lid.router".into(), vec![t.len(), 1 + DIRECTIONS, t[0].mean.len()], &all));
                planned.push(half("lid.router.missed".into(), vec![t.len()], &t.iter().map(|t| t.missed).collect::<Vec<_>>()));
                planned.push(blob("lid.router.languages".into(), t.iter().map(|t| t.code.as_str()).collect::<Vec<_>>().join("\n").into_bytes()));
            }
        }
        None if spoken.len() > 1 => eprintln!("  no tinylid: the language will have to be named"),
        None => {}
    }
    match [dir.join("models/silero_vad.onnx.gz"), dir.join("silero_vad.onnx.gz"), dir.join("silero_vad.onnx")].iter().find(|p| p.is_file()) {
        Some(p) => {
            for (name, (shape, v)) in onnx_tensors(&read_file(p)?)? {
                if let Some(n) = name.strip_prefix("16k/").filter(|n| !n.starts_with("stft.")) {
                    planned.push(half(format!("vad.{n}"), shape, &v));
                }
            }
        }
        None => eprintln!("  no silero_vad.onnx: the file will not transcribe recordings over 30 s"),
    }
    planned.sort_by(|a, b| a.name.cmp(&b.name));
    let refs: Vec<TensorSpecRef> = planned.iter().map(|p| TensorSpecRef { name: p.name.clone(), dtype: p.dtype, shape: p.shape.clone(), data: &p.bytes }).collect();
    let arch: ModelArch = serde_json::from_value(serde_json::json!({
        "arch_name": ARCH_NAME,
        "hidden_size": 512,
        "intermediate_size": 2048,
        "num_layers": 1,
        "num_attention_heads": 8,
        "num_kv_heads": 8,
        "head_dim": 48,
        "vocab_size": packs.iter().map(|p| p.pieces.len()).max().unwrap_or(0),
        "layer_types": ["FullAttention"],
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 1500,
        "linear_conv_kernel_dim": 0,
        "linear_num_key_heads": 0,
        "linear_num_value_heads": 0,
    }))?;
    let provenance = serde_json::json!({
        "source": "TelegramMessenger/TinyASR",
        "base_model": "TelegramMessenger/TinyASR",
        "license": "GPL-3.0-or-later with the additional permission of its LICENSE-EXCEPTION.md; voice activity: Silero VAD, MIT",
        "quant": "as released: 4-bit, groups of 64",
        "tinyasr": {
            "version": 1,
            "packs": meta,
            "languages": languages.iter().map(|(tag, pack, index, _)| serde_json::json!({"tag": tag, "pack": pack, "index": index})).collect::<Vec<_>>(),
        },
    });
    let header = CmfHeader {
        format: "cmf".into(),
        version: cortiq_core::CMF_VERSION,
        arch,
        quant_type: QuantType::Q4Block,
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
    CmfModel::write_ref(output, &header, &refs, None, None).map_err(|e| anyhow::anyhow!("write {output}: {e}"))?;
    eprintln!("{output}: TinyASR, {} packs, {} languages, {:.1} MB in {:.1}s", packs.len(), languages.len(), std::fs::metadata(output)?.len() as f64 / 1e6, t0.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_released_pack_is_read() {
        let mut b = b"TZF3".to_vec();
        let s = |b: &mut Vec<u8>, s: &str| {
            b.extend((s.len() as u16).to_le_bytes());
            b.extend(s.as_bytes());
        };
        let pad = |b: &mut Vec<u8>| b.resize(b.len().div_ceil(4) * 4, 0);
        b.extend(1u32.to_le_bytes());
        s(&mut b, "n_langs");
        b.extend(1u32.to_le_bytes());
        b.extend(1u32.to_le_bytes());
        s(&mut b, "lang.0");
        s(&mut b, "ru");
        b.extend(2u32.to_le_bytes());
        s(&mut b, "a.weight");
        b.extend([1, 2]);
        b.extend(2u32.to_le_bytes());
        b.extend(3u32.to_le_bytes());
        b.push(4);
        b.extend(4u32.to_le_bytes());
        b.push(1);
        pad(&mut b);
        // rows [1, −2, 7] and [0, 3, −7], each padded to four
        b.extend([0x69, 0x8F, 0xB8, 0x81]);
        for v in [0.5f32, 2.0] {
            b.extend(pack::f16_bits(&[v])[0].to_le_bytes());
        }
        s(&mut b, "b.bias");
        b.extend([0, 1]);
        b.extend(1u32.to_le_bytes());
        pad(&mut b);
        b.extend(1.5f32.to_le_bytes());
        b.extend(1u32.to_le_bytes());
        s(&mut b, "▁а");
        let p = parse("x", &b).unwrap();
        assert_eq!(p.weights.get("a.weight").unwrap().floats(), [0.5, -1.0, 3.5, 0.0, 6.0, -14.0]);
        assert_eq!(p.weights.get("b.bias").unwrap().floats(), [1.5]);
        assert_eq!((p.text["lang.0"].as_str(), p.pieces[0].as_str(), p.cfg["n_langs"]), ("ru", "▁а", 1));
        assert!(parse("x", &b[..b.len() - 3]).is_err());
    }
}
