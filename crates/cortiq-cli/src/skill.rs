//! `cortiq skill` — bake, list and route-fit swarm skills (spec §9).
//!
//! A skill is a set of full-shape replacement tensors appended to the
//! container (`skill.{id}.{tensor}`), plus a registry record with the
//! recon-argmin selection subspace and the honest quality contract.
//! `skill add` grafts them from a REAL donor checkpoint of the same
//! architecture (any HF repo or local dir): the donor's chosen tensors
//! are quantized with the backbone's own per-tensor encoding and the
//! file is rewritten append-style — backbone bytes never change,
//! storage scales as |backbone| + Σ|deltas|.

use crate::convert::{
    Quant, canon_name, hf_download, looks_like_repo, open_model, parse_quant, quantize_2d, to_f32,
};
use anyhow::Context as _;
use base64::Engine as _;
use cortiq_core::mask::{MaskCatalog, MaskPriority, TaskMask};
use cortiq_core::quant::f32_to_f16;
use cortiq_core::{
    CmfModel, SelectionDescriptor, SkillRecord, TensorDtype, TensorEntry, TensorSpec,
};
use cortiq_engine::skillbake::{AnswerSpan, answer_targets};
use cortiq_engine::{Pipeline, SamplerConfig};
use std::path::Path;
use std::sync::Arc;

/// Bitfield bytes for `n` attention heads.
fn nh_bytes(n: usize) -> usize {
    n.div_ceil(8)
}

/// Which tensor families a skill replaces.
#[derive(Clone, Copy, PartialEq)]
pub enum Families {
    Ffn,
    Attn,
    All,
}

impl Families {
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        Ok(match s {
            "ffn" => Self::Ffn,
            "attn" => Self::Attn,
            "all" => Self::All,
            other => anyhow::bail!("unknown --tensors '{other}' (ffn | attn | all)"),
        })
    }

    fn suffixes(self) -> &'static [&'static str] {
        const FFN: &[&str] = &[
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ];
        const ATTN: &[&str] = &[
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
        ];
        const ALL: &[&str] = &[
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
        ];
        match self {
            Self::Ffn => FFN,
            Self::Attn => ATTN,
            Self::All => ALL,
        }
    }
}

/// Parse `--layers`: `all`, `A-B`, or `i,j,k`.
pub fn parse_layers(spec: &str, num_layers: usize) -> anyhow::Result<Vec<usize>> {
    if spec == "all" {
        return Ok((0..num_layers).collect());
    }
    if let Some((a, b)) = spec.split_once('-') {
        let (a, b): (usize, usize) = (a.trim().parse()?, b.trim().parse()?);
        anyhow::ensure!(
            a <= b && b < num_layers,
            "--layers {spec}: out of 0..{num_layers}"
        );
        return Ok((a..=b).collect());
    }
    let mut v = Vec::new();
    for part in spec.split(',') {
        let i: usize = part.trim().parse()?;
        anyhow::ensure!(
            i < num_layers,
            "--layers {spec}: layer {i} out of 0..{num_layers}"
        );
        v.push(i);
    }
    anyhow::ensure!(!v.is_empty(), "--layers {spec}: empty");
    Ok(v)
}

fn b64_f16(v: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(v.len() * 2);
    for &x in v {
        bytes.extend_from_slice(&f32_to_f16(x).to_le_bytes());
    }
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// Fit the recon-argmin selection subspace from example prompts: the
/// φ(x) mean plus a rank-K PCA basis (power iteration + deflation) of
/// the centered φ cloud. Rank is clamped to N−1 — with one prompt the
/// subspace degenerates to pure distance-to-mean, which still routes.
fn fit_selection(
    pipeline: &mut Pipeline,
    prompts: &[String],
    phi_layer: usize,
    rank: usize,
) -> SelectionDescriptor {
    let hidden = pipeline.hidden_size;
    let phis: Vec<Vec<f32>> = prompts
        .iter()
        .map(|p| {
            let ids = pipeline.tokenizer.encode(p);
            pipeline.probe_phi(&ids, phi_layer)
        })
        .collect();
    let n = phis.len();
    let mut mean = vec![0f32; hidden];
    for phi in &phis {
        for (m, v) in mean.iter_mut().zip(phi) {
            *m += v / n as f32;
        }
    }
    let mut centered: Vec<Vec<f32>> = phis
        .iter()
        .map(|phi| phi.iter().zip(&mean).map(|(v, m)| v - m).collect())
        .collect();
    let rank = rank.min(n.saturating_sub(1)).min(8);
    let mut basis: Vec<f32> = Vec::with_capacity(rank * hidden);
    for _ in 0..rank {
        // Power iteration on Σ ccᵀ (implicitly, via the N vectors).
        let mut v = vec![1f32; hidden];
        for _ in 0..50 {
            let mut next = vec![0f32; hidden];
            for c in &centered {
                let dot: f32 = c.iter().zip(&v).map(|(a, b)| a * b).sum();
                for (nx, cv) in next.iter_mut().zip(c) {
                    *nx += dot * cv;
                }
            }
            let norm = next.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            for x in next.iter_mut() {
                *x /= norm;
            }
            v = next;
        }
        // Deflate: remove the found component from every sample.
        for c in centered.iter_mut() {
            let dot: f32 = c.iter().zip(&v).map(|(a, b)| a * b).sum();
            for (cv, bv) in c.iter_mut().zip(&v) {
                *cv -= dot * bv;
            }
        }
        basis.extend_from_slice(&v);
    }
    SelectionDescriptor {
        metric: "mse".into(),
        phi_layer,
        mean: b64_f16(&mean),
        basis: b64_f16(&basis),
        rank,
        err_mean: None,
        err_std: None,
        holdout: None,
        holdout_n: None,
    }
}

/// Read routing prompts without forcing one-line market windows.  Plain
/// text keeps the historical one-prompt-per-line contract; JSONL accepts a
/// string or an object with a `prompt`/`text` field, so structured examples
/// can retain their embedded newlines exactly.
fn load_prompts(path: &str) -> anyhow::Result<Vec<String>> {
    let text = std::fs::read_to_string(path)?;
    let jsonl = text
        .lines()
        .find(|line| !line.trim().is_empty())
        .is_some_and(|line| {
            let first = line.trim_start().as_bytes().first().copied();
            matches!(first, Some(b'{') | Some(b'"'))
        });
    let prompts = if jsonl {
        text.lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| {
                let value: serde_json::Value = serde_json::from_str(line)
                    .with_context(|| format!("{path}: invalid JSONL prompt"))?;
                let prompt = value
                    .as_str()
                    .or_else(|| value.get("prompt").and_then(|v| v.as_str()))
                    .or_else(|| value.get("text").and_then(|v| v.as_str()))
                    .context(
                        "JSONL prompt must be a string or contain string field 'prompt'/'text'",
                    )?;
                Ok(prompt.to_string())
            })
            .collect::<anyhow::Result<Vec<_>>>()?
    } else {
        text.lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .map(String::from)
            .collect()
    };
    anyhow::ensure!(!prompts.is_empty(), "--prompts {path}: no prompts");
    Ok(prompts)
}

fn dtype_to_quant(d: TensorDtype, weight_quant: Option<&str>) -> Option<Quant> {
    Some(match d {
        TensorDtype::Q8Row => Quant::Q8Row,
        TensorDtype::Q8_2f => Quant::Q8_2f,
        TensorDtype::Q4Block => Quant::Q4Block,
        TensorDtype::Q4Tiled => Quant::Q4Tiled,
        TensorDtype::Q4TiledP => Quant::Q4TiledP,
        TensorDtype::Q2TiledP => Quant::Q2TiledP,
        TensorDtype::F16 => Quant::F16,
        TensorDtype::Vbit | TensorDtype::VbitRo => Quant::Vbit,
        // q1 and q1p deliberately share the Q1 on-disk dtype.  New
        // converters record the encoder in provenance; old files keep the
        // conservative q1 fallback and can still request --skill-quant q1p.
        TensorDtype::Q1 if weight_quant == Some("q1p") => Quant::Q1p,
        TensorDtype::Q1 => Quant::Q1,
        // q1g is a lossless repack of q1 (one scale per 128-group); a graft
        // is encoded on the same ±s grid as q1 tiles (`requant --quant q1g`
        // can fold it afterwards).
        TensorDtype::Q1G => Quant::Q1,
        TensorDtype::Q1S => Quant::Q1s,
        TensorDtype::Q1T => Quant::Q1t,
        TensorDtype::Mxfp4 => Quant::Mxfp4,
        _ => return None,
    })
}

/// Store a freshly trained FCD master in the two-field 8-bit codec.  Its row
/// and column fields retain substantially more of a small coordinated update
/// than ordinary row-Q8 at essentially the same bytes/weight.  The replica's
/// f32 held score remains the reference; the rebuilt runtime is gated below.
fn encode_trained_fcd(vals: &[f32], rows: usize, cols: usize) -> (TensorDtype, Vec<u8>) {
    quantize_2d(Quant::Q8_2f, vals, rows, cols)
}

fn is_identity_keep(kept: &[usize], original: usize) -> bool {
    kept.len() == original && kept.iter().copied().eq(0..original)
}

fn weight_quant_hint(model: &CmfModel) -> Option<&str> {
    model
        .header
        .provenance
        .as_ref()?
        .get("weight_quant")?
        .as_str()
}

/// PPL of a text file through an (optionally overlaid) pipeline —
/// the claim-16 quality gate, same math as `cortiq ppl`.
fn ppl_of(
    model: &Arc<CmfModel>,
    skill: Option<&str>,
    text: &str,
    max_tokens: usize,
) -> anyhow::Result<f64> {
    let mut p = Pipeline::from_model_with_skill(model, SamplerConfig::default(), skill)
        .map_err(|e| anyhow::anyhow!(e))?;
    let mut ids = p.tokenizer.with_bos(p.tokenizer.encode(text));
    ids.truncate(max_tokens);
    p.ppl_ids(&ids).map_err(|e| anyhow::anyhow!(e))
}

#[allow(clippy::too_many_arguments)]
pub fn run_skill_add(
    model_path: &str,
    from: &str,
    id: &str,
    name: Option<&str>,
    layers_spec: &str,
    families: Families,
    prompts_file: Option<&str>,
    phi_layer: Option<usize>,
    rank: usize,
    quality_file: Option<&str>,
    quality_tokens: usize,
    decision_threshold: Option<f32>,
    min_delta: f32,
    skill_quant: Option<&str>,
    mean_bits: Option<f32>,
    sparse: Option<f32>,
    output: Option<&str>,
    hf_token: Option<&str>,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        id.chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'),
        "skill id must be [A-Za-z0-9_-]"
    );
    if let Some(k) = sparse {
        anyhow::ensure!(
            (0.05..=0.95).contains(&k),
            "--sparse {k}: keep fraction must be within 0.05..=0.95"
        );
        anyhow::ensure!(
            prompts_file.is_some(),
            "--sparse needs --prompts: the DTG-MA mask is derived from the task's activations"
        );
    }
    if let Some(t) = decision_threshold {
        anyhow::ensure!(
            t.is_finite() && (0.0..=1.0).contains(&t),
            "--decision-threshold must be finite and in [0, 1]"
        );
    }
    if let Some(b) = mean_bits {
        crate::convert::set_vbit_mean_bits(b);
    }
    let model = Arc::new(CmfModel::open(model_path)?);
    crate::knowledge::refuse_genome_rewrite(&model, "skill add")?;
    let num_layers = model.arch().num_layers;
    let layers = parse_layers(layers_spec, num_layers)?;

    // ── donor: local dir or HF repo (cached download) ──
    let donor_dir = if looks_like_repo(from) && !Path::new(from).exists() {
        hf_download(from, hf_token)?
    } else {
        Path::new(from).to_path_buf()
    };
    let shards = open_model(&donor_dir)?;
    println!("donor: {} ({} shard(s))", donor_dir.display(), shards.len());

    // ── graft: donor tensors for the chosen layers/families, quantized
    //    with the backbone's own per-tensor encoding ──
    let mut wanted: Vec<String> = Vec::new();
    for &li in &layers {
        for suf in families.suffixes() {
            wanted.push(format!("model.layers.{li}.{suf}"));
        }
    }
    let mut new_tensors: Vec<TensorSpec> = Vec::new();
    let mut ffn_vals: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut skipped: Vec<String> = Vec::new();
    let mut unchanged = 0usize;
    let mut unchanged_bytes = 0u64;
    let mut deltas: Vec<(String, f32)> = Vec::new();
    for want in &wanted {
        let Some(entry) = model.tensors.iter().find(|t| &t.name == want) else {
            skipped.push(format!("{want} (not in backbone)"));
            continue;
        };
        let mut found = false;
        'shards: for sh in &shards {
            for m in &sh.tensors {
                if canon_name(&m.name).as_deref() != Some(want.as_str()) {
                    continue;
                }
                anyhow::ensure!(
                    m.shape == entry.shape,
                    "{want}: donor shape {:?} != backbone {:?} — different architecture?",
                    m.shape,
                    entry.shape
                );
                let vals = to_f32(&m.dtype, sh.bytes(m))?;
                found = true;
                if sparse.is_some() && want.contains(".mlp.") {
                    ffn_vals.push((want.clone(), entry.shape.clone(), vals.clone()));
                }
                // Delta gate: neurons the fine-tune never touched are
                // not worth bytes. Compare the donor against the
                // backbone through the reference decoder and drop
                // tensors whose relative change is below --min-delta —
                // the runtime reads the backbone entry for them, which
                // is exactly what the donor holds there anyway.
                if min_delta > 0.0 {
                    let n: usize = entry.shape.iter().product();
                    let mut base = vec![0f32; n];
                    cortiq_core::quant::dequant_tensor(entry, model.tensor_bytes(want)?, &mut base)
                        .map_err(|e| anyhow::anyhow!("{want}: dequant: {e}"))?;
                    let mut dd = 0f64;
                    let mut bb = 0f64;
                    for (d, b) in vals.iter().zip(&base) {
                        let diff = (d - b) as f64;
                        dd += diff * diff;
                        bb += (*b as f64) * (*b as f64);
                    }
                    let rel = (dd / bb.max(1e-30)).sqrt() as f32;
                    deltas.push((want.clone(), rel));
                    if rel < min_delta {
                        unchanged += 1;
                        unchanged_bytes += entry.nbytes;
                        break 'shards;
                    }
                }
                let (out_dim, in_dim) = (entry.shape[0], entry.shape[1]);
                // A skill may live in a cheaper encoding than the
                // backbone (--skill-quant, spec §3 per-tensor dtypes):
                // the overlay is small next to the backbone, so its
                // bytes are often better spent halved.
                let q = match skill_quant {
                    Some(sq) => parse_quant(sq)?,
                    None => match dtype_to_quant(entry.dtype, weight_quant_hint(&model)) {
                        Some(q) => q,
                        None => {
                            anyhow::bail!("{want}: backbone dtype {:?} unsupported", entry.dtype)
                        }
                    },
                };
                let (dtype, data) = quantize_2d(q, &vals, out_dim, in_dim);
                new_tensors.push(TensorSpec {
                    name: format!("skill.{id}.{want}"),
                    dtype,
                    shape: entry.shape.clone(),
                    data,
                });
                break 'shards;
            }
        }
        if !found {
            skipped.push(format!("{want} (not in donor)"));
        }
    }
    anyhow::ensure!(
        !new_tensors.is_empty(),
        "no matching donor tensors{} — wrong --from{}?",
        if unchanged > 0 {
            " above --min-delta"
        } else {
            ""
        },
        if unchanged > 0 {
            " or threshold too high"
        } else {
            ""
        }
    );
    if !skipped.is_empty() {
        for s in &skipped {
            println!("  skipped: {s}");
        }
    }
    if min_delta > 0.0 && !deltas.is_empty() {
        let mut sorted: Vec<f32> = deltas.iter().map(|(_, d)| *d).collect();
        sorted.sort_by(f32::total_cmp);
        println!(
            "delta gate ≥ {min_delta}: kept {} / dropped {} unchanged tensor(s) (−{:.1} MB); \
             rel-delta min {:.4} / median {:.4} / max {:.4}",
            new_tensors.len(),
            unchanged,
            unchanged_bytes as f64 / 1e6,
            sorted.first().unwrap(),
            sorted[sorted.len() / 2],
            sorted.last().unwrap()
        );
    }
    // The registry's layer list reflects what is actually stored.
    let layers: Vec<usize> = layers
        .into_iter()
        .filter(|li| {
            new_tensors.iter().any(|t| {
                t.name
                    .strip_prefix(&format!("skill.{id}.model.layers.{li}."))
                    .is_some()
            })
        })
        .collect();
    let delta_bytes: usize = new_tensors.iter().map(|t| t.data.len()).sum();
    println!(
        "skill '{id}': {} tensors over {} layer(s), +{:.1} MB",
        new_tensors.len(),
        layers.len(),
        delta_bytes as f64 / 1e6
    );

    // ── selection subspace from example prompts (recon-argmin routing) ──
    let selection = match prompts_file {
        Some(pf) => {
            let prompts = load_prompts(pf)?;
            let phi_layer = phi_layer.unwrap_or(num_layers * 2 / 3);
            let mut p = Pipeline::from_model(&model, SamplerConfig::default())
                .map_err(|e| anyhow::anyhow!(e))?;
            let sel = fit_selection(&mut p, &prompts, phi_layer, rank);
            println!(
                "selection: φ-layer {phi_layer}, rank {} from {} prompt(s)",
                sel.rank,
                prompts.len()
            );
            Some(sel)
        }
        None => {
            println!(
                "selection: none (no --prompts) — `route`/`--route-dynamic` will skip this skill"
            );
            None
        }
    };

    // ── rebuild the container: old tensors byte-for-byte + the skill ──
    let mut tensors: Vec<TensorSpec> = Vec::with_capacity(model.tensors.len() + new_tensors.len());
    for t in &model.tensors {
        if t.name.starts_with(&format!("skill.{id}.")) {
            continue; // re-baking the same id replaces its tensors
        }
        tensors.push(TensorSpec {
            name: t.name.clone(),
            dtype: t.dtype,
            shape: t.shape.clone(),
            data: model.tensor_bytes(&t.name)?.to_vec(),
        });
    }
    tensors.extend(new_tensors);

    let mut header = model.header.clone();
    header.skills.retain(|s| s.id != id);
    header.skills.push(SkillRecord {
        id: id.to_string(),
        name: name.map(String::from),
        layers: layers.clone(),
        selection,
        input_mask_task: None,
        quality: decision_threshold.map(|t| {
            serde_json::json!({
                "decision_threshold": t,
                "decision_policy": "positive_class_probability",
                "positive_class_index": 1,
            })
        }), // measured below, on the REBUILT file
        base_dir_hash: None,
        kind: None,
        overrides: Vec::new(),
        bound: None,
        state_effect: None,
        status: None,
        gate: None,
        prompt_contract: None,
        origin: None,
        experts: None,
        lookup: None,
        base_arch: None,
        task: None,
        provenance: None,
    });

    let out_path = output.unwrap_or(model_path).to_string();
    let tmp = format!("{out_path}.tmp");
    let mut catalog = model.masks.clone();
    CmfModel::write(
        &tmp,
        &header,
        &tensors,
        if catalog.masks.is_empty() {
            None
        } else {
            Some(&catalog)
        },
        model.vocab.as_deref(),
    )?;

    // ── DTG-MA sparse bake (Patent 2): derive the task-guided FFN mask
    //    from the skill's own prompts run through the OVERLAID model,
    //    zero the dead neurons in the stored skill tensors and let vbit
    //    water-filling sink them to its bit floor. With the mask active
    //    the zeroed neurons are never read — mathematically identical
    //    to the donor (a dead neuron contributes act·0). ──
    if let Some(keep) = sparse {
        let prompts = load_prompts(prompts_file.unwrap())?;
        let probe_model = Arc::new(CmfModel::open(&tmp)?);
        let mut p =
            Pipeline::from_model_with_skill(&probe_model, SamplerConfig::default(), Some(id))
                .map_err(|e| anyhow::anyhow!(e))?;
        let mut mass = vec![vec![0f64; model.arch().intermediate_size]; num_layers];
        for prompt in &prompts {
            let ids = p.tokenizer.encode(prompt);
            for (li, row) in p.probe_ffn_mass(&ids).into_iter().enumerate() {
                for (a, v) in mass[li].iter_mut().zip(row) {
                    *a += v;
                }
            }
        }
        drop(p);
        drop(probe_model);
        let inter = model.arch().intermediate_size;
        let keep_n = ((inter as f32 * keep).ceil() as usize).clamp(1, inter);
        let mut ffn_bits: Vec<Vec<u8>> = Vec::with_capacity(num_layers);
        let mut keep_sets: Vec<Vec<bool>> = Vec::with_capacity(num_layers);
        for row in &mass {
            let mut order: Vec<usize> = (0..inter).collect();
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
            let mut alive = vec![false; inter];
            for &n in order.iter().take(keep_n) {
                alive[n] = true;
            }
            let mut bits = vec![0u8; inter.div_ceil(8)];
            for (n, &a) in alive.iter().enumerate() {
                if a {
                    bits[n / 8] |= 1 << (n % 8);
                }
            }
            keep_sets.push(alive);
            ffn_bits.push(bits);
        }
        // Re-encode the skill's FFN tensors with dead neurons zeroed:
        // gate/up rows and down columns. vbit gives zero rows its bit
        // floor, so the dead neurons cost ~3 bits instead of 8.
        let vq = match skill_quant {
            Some(sq) => parse_quant(sq)?,
            None => Quant::Vbit,
        };
        if skill_quant.is_none() && mean_bits.is_none() {
            // Live rows deserve full precision; the mean budget is what
            // water-filling needs so they float to ~8 bits while the
            // zeroed rows sink to the floor.
            crate::convert::set_vbit_mean_bits((3.0 + 5.0 * keep).clamp(3.0, 8.0));
        }
        let mut saved = 0usize;
        for (name, shape, vals) in &ffn_vals {
            let li: usize = name
                .strip_prefix("model.layers.")
                .and_then(|r| r.split('.').next())
                .and_then(|n| n.parse().ok())
                .context("ffn tensor without layer index")?;
            let alive = &keep_sets[li];
            let (rows, cols) = (shape[0], shape[1]);
            let mut z = vals.clone();
            if name.ends_with("down_proj.weight") {
                // [hidden, inter]: the neuron axis is the columns.
                for r in 0..rows {
                    for (c, a) in alive.iter().enumerate() {
                        if !a {
                            z[r * cols + c] = 0.0;
                        }
                    }
                }
            } else {
                // gate/up [inter, hidden]: the neuron axis is the rows.
                for (r, a) in alive.iter().enumerate() {
                    if !a {
                        z[r * cols..(r + 1) * cols].fill(0.0);
                    }
                }
            }
            let (dtype, data) = quantize_2d(vq, &z, rows, cols);
            let skill_name = format!("skill.{id}.{name}");
            if let Some(t) = tensors.iter_mut().find(|t| t.name == skill_name) {
                saved += t.data.len().saturating_sub(data.len());
                t.dtype = dtype;
                t.shape = shape.clone();
                t.data = data;
            }
        }
        let sparsity = 1.0 - keep_n as f32 / inter as f32;
        println!(
            "sparse bake: keep {keep_n}/{inter} neurons/layer (sparsity {:.0}%), −{:.1} MB",
            sparsity * 100.0,
            saved as f64 / 1e6
        );
        // The mask is an ordinary task in the catalog, linked to the
        // skill via input_mask_task — `run --skill` activates it.
        catalog.masks.retain(|m| m.name != id);
        let task_id = catalog
            .masks
            .iter()
            .map(|m| m.task_id + 1)
            .max()
            .unwrap_or(1);
        catalog.masks.push(TaskMask {
            task_id,
            name: id.to_string(),
            description: Some(format!("DTG-MA mask of skill '{id}' (keep {keep:.2})")),
            sparsity,
            quality: None,
            ffn_masks: ffn_bits,
            head_masks: vec![vec![0xffu8; nh_bytes(model.arch().num_attention_heads)]; num_layers],
            layer_gates: vec![true; num_layers],
            expert_masks: Vec::new(),
            parent: None,
            priority: MaskPriority::Normal,
            has_hot_pack: false,
        });
        if let Some(rec) = header.skills.iter_mut().find(|s| s.id == id) {
            rec.input_mask_task = Some(id.to_string());
        }
        CmfModel::write(
            &tmp,
            &header,
            &tensors,
            Some(&catalog),
            model.vocab.as_deref(),
        )?;
    }

    // ── claim-16 quality gate: overlaid vs backbone on held-out text,
    //    measured through the rebuilt file and recorded in the registry.
    //    A sparse skill is measured WITH its mask active — that is how
    //    it runs. ──
    if let Some(qf) = quality_file {
        let text = std::fs::read_to_string(qf)?;
        let probe = Arc::new(CmfModel::open(&tmp)?);
        let backbone = ppl_of(&probe, None, &text, quality_tokens)?;
        let overlaid = if sparse.is_some() {
            let mask = probe
                .masks
                .get(id)
                .context("sparse bake lost its mask")?
                .clone();
            let mut p = Pipeline::from_model_with_skill(&probe, SamplerConfig::default(), Some(id))
                .map_err(|e| anyhow::anyhow!(e))?;
            let mut ids = p.tokenizer.with_bos(p.tokenizer.encode(&text));
            ids.truncate(quality_tokens);
            p.ppl_ids_masked(&ids, &mask)
                .map_err(|e| anyhow::anyhow!(e))?
        } else {
            ppl_of(&probe, Some(id), &text, quality_tokens)?
        };
        println!(
            "quality ({qf}): backbone PPL {backbone:.3} → skill PPL {overlaid:.3} ({:+.1}%)",
            (overlaid / backbone - 1.0) * 100.0
        );
        drop(probe);
        let mut header2 = header.clone();
        if let Some(rec) = header2.skills.iter_mut().find(|s| s.id == id) {
            let mut quality = serde_json::json!({
                "metric": "ppl",
                "backbone": (backbone * 1000.0).round() / 1000.0,
                "overlaid": (overlaid * 1000.0).round() / 1000.0,
                "file": Path::new(qf).file_name().map(|f| f.to_string_lossy().into_owned()),
                "tokens": quality_tokens,
                "masked": sparse.is_some(),
            });
            if let Some(t) = decision_threshold {
                quality["decision_threshold"] = serde_json::json!(t);
                quality["decision_policy"] = serde_json::json!("positive_class_probability");
                quality["positive_class_index"] = serde_json::json!(1);
            }
            rec.quality = Some(quality);
        }
        CmfModel::write(
            &tmp,
            &header2,
            &tensors,
            if catalog.masks.is_empty() {
                None
            } else {
                Some(&catalog)
            },
            model.vocab.as_deref(),
        )?;
    }

    // Verify before replacing anything.
    let check = CmfModel::open(&tmp)?;
    anyhow::ensure!(
        check.skill_tensors(id).count() > 0,
        "rebuilt file lost the skill tensors — refusing"
    );
    drop(check);
    drop(model);
    std::fs::rename(&tmp, &out_path)?;
    println!("✓ wrote {out_path}");
    Ok(())
}

/// Cut a baked specialist against its base into a standalone skill file:
/// the tensors whose directory hashes differ, the mask catalog, and the
/// identity keys (`base_dir_hash`, `base_arch`, `task`) that let `apply`
/// refuse the wrong base. Payloads are borrowed straight from the
/// specialist's mmap — a 2.4 GB specialist exports without materializing.
/// A soft-folded skill stored as its gains (`skill export --gains-from`):
/// instead of each folded `down_proj`, the layer's per-neuron gain σ(m) — 0
/// for a dead neuron — as an f32 vector named `{tensor}{GAIN_SUFFIX}`.
/// `skill apply` rebuilds the tensor from the base (its dequantized columns ×
/// the gains, in the codec the bake picks), byte for byte what the bake wrote.
const GAIN_SUFFIX: &str = ".skillgain";

/// A `--mask-scope linear` skill: per projection, the gain σ(m) of each output
/// row, as an f32 vector named `{tensor}{ROWGAIN_SUFFIX}`; `skill apply`
/// scales the base's rows and re-encodes them in the tensor's own codec.
const ROWGAIN_SUFFIX: &str = ".skillrowgain";

/// A gain vector rather than a tensor (rebuilt against the base on apply).
fn is_gain(name: &str) -> bool {
    name.ends_with(GAIN_SUFFIX) || name.ends_with(ROWGAIN_SUFFIX)
}

/// `name` on `base` with each output row `r` scaled by `gains[r]`, encoded in
/// the tensor's own codec (q8_2f when the width is not a multiple of 32).
fn fold_rows(base: &CmfModel, name: &str, gains: &[f32]) -> anyhow::Result<(TensorDtype, Vec<usize>, Vec<u8>)> {
    let e = base.tensors.iter().find(|t| t.name == name).with_context(|| format!("the base has no tensor {name}"))?;
    anyhow::ensure!(e.shape.len() == 2 && e.shape[0] == gains.len(), "{name}: {:?} does not take {} row gains", e.shape, gains.len());
    let (rows, cols) = (e.shape[0], e.shape[1]);
    let mut vals = vec![0f32; rows * cols];
    cortiq_core::quant::dequant_tensor(e, base.tensor_bytes(name)?, &mut vals).map_err(|e| anyhow::anyhow!(e))?;
    for (row, &g) in vals.chunks_exact_mut(cols).zip(gains) {
        for v in row.iter_mut() {
            *v *= g;
        }
    }
    let q_rowsafe = dtype_to_quant(e.dtype, weight_quant_hint(base)).with_context(|| format!("{name}: unsupported dtype {:?}", e.dtype))?;
    let q = if cols % 32 == 0 { q_rowsafe } else { Quant::Q8_2f };
    let (dtype, data) = quantize_2d(q, &vals, rows, cols);
    Ok((dtype, vec![rows, cols], data))
}

/// The bake's soft fold of `name` (a `[hidden, inter]` down_proj) by `gains`
/// on `base`: dequantize, scale the columns, encode as `skill bake` encodes a
/// full-shape folded down_proj (the layer's gate codec; q8_2f when the width
/// is not a multiple of 32).
///
/// With `values` (`skill apply --values-from`) the matrix is read from that
/// file, the one the gains were trained on, and encoded in the codec `base`
/// holds this tensor in: a 4-bit base gets `gains x the 8-bit values`
/// quantized once, not its own 4-bit values quantized a second time.
///
/// `exact` (the gains of a MoE expert) keeps a `q8_2f` matrix's codes: the gains
/// go into its column field ([`fold_q8_2f_columns`]). The bake's own fold of a
/// dense layer is not exact, and `skill export --gains-from` matches it byte for byte.
fn fold_down(base: &CmfModel, values: Option<&CmfModel>, name: &str, gains: &[f32], exact: bool) -> anyhow::Result<(TensorDtype, Vec<usize>, Vec<u8>)> {
    let target = base.tensors.iter().find(|t| t.name == name).with_context(|| format!("the base has no tensor {name}"))?;
    let from = values.unwrap_or(base);
    let e = from.tensors.iter().find(|t| t.name == name).with_context(|| format!("--values-from has no tensor {name}"))?;
    anyhow::ensure!(e.shape == target.shape, "{name}: {:?} in --values-from against {:?} in the base", e.shape, target.shape);
    anyhow::ensure!(
        e.shape.len() == 2 && e.shape[1] == gains.len(),
        "{name}: {:?} does not take {} gains",
        e.shape,
        gains.len()
    );
    let (rows, cols) = (e.shape[0], e.shape[1]);
    let q = if values.is_some() {
        dtype_to_quant(target.dtype, weight_quant_hint(base)).with_context(|| format!("{name}: unsupported dtype in the base"))?
    } else {
        let gate = name.replace(".down_proj.", ".gate_proj.");
        let gate_dtype = base.tensors.iter().find(|t| t.name == gate).map_or(e.dtype, |t| t.dtype);
        let q_rowsafe = dtype_to_quant(gate_dtype, weight_quant_hint(base)).context("unsupported ffn dtype")?;
        if cols % 32 == 0 { q_rowsafe } else { Quant::Q8_2f }
    };
    // q8_2f into q8_2f: the gains go into the column field, the codes are not rounded a second time
    if exact && e.dtype == TensorDtype::Q8_2f && matches!(q, Quant::Q8_2f) {
        let data = fold_q8_2f_columns(from.tensor_bytes(name)?, rows, cols, gains)?;
        return Ok((TensorDtype::Q8_2f, vec![rows, cols], data));
    }
    let mut vals = vec![0f32; rows * cols];
    cortiq_core::quant::dequant_tensor(e, from.tensor_bytes(name)?, &mut vals).map_err(|e| anyhow::anyhow!(e))?;
    for row in vals.chunks_exact_mut(cols) {
        for (v, &g) in row.iter_mut().zip(gains) {
            // a dead column is zeroed before the fold, as the bake does
            *v = if g == 0.0 { 0.0 } else { *v * g };
        }
    }
    let (dtype, data) = quantize_2d(q, &vals, rows, cols);
    Ok((dtype, vec![rows, cols], data))
}

/// A `q8_2f` matrix (int8 codes, f16 row scales, f16 column field: `w = code x row x column`) with its columns
/// scaled by `gains`: each gain multiplies its column's field value, the codes and the row scales stay as they
/// are, so the fold costs one f16 rounding a column. A column whose gain is 0, or whose field would fall under
/// the smallest f16 the codec stores, gets zero codes.
fn fold_q8_2f_columns(bytes: &[u8], rows: usize, cols: usize, gains: &[f32]) -> anyhow::Result<Vec<u8>> {
    use cortiq_core::quant::{f16_to_f32, f32_to_f16};
    const TINY: f32 = 6.103_515_6e-5;
    anyhow::ensure!(bytes.len() == rows * cols + 2 * rows + 2 * cols && gains.len() == cols, "q8_2f fold: unexpected tensor size");
    let mut out = bytes.to_vec();
    let field = rows * cols + 2 * rows;
    for (j, &g) in gains.iter().enumerate() {
        let at = field + 2 * j;
        let c = f16_to_f32(u16::from_le_bytes([bytes[at], bytes[at + 1]])) * g;
        if g == 0.0 || c.abs() < TINY {
            for r in 0..rows {
                out[r * cols + j] = 0;
            }
        } else {
            out[at..at + 2].copy_from_slice(&f32_to_f16(c).to_le_bytes());
        }
    }
    Ok(out)
}

/// A `q4tp` or `q2tp` matrix with its rows scaled by `gains`. Every scale of row `r` is `2^(lo + c x step)`, so a
/// gain adds `log2(gain)` to the row's `lo`: the weight codes and the rung codes stay as they are, and the fold
/// costs one f16 rounding of `lo` a row (under 0.3 % of the scale). A row whose gain is 0 gets zero weights.
fn fold_tp_rows(bytes: &[u8], rows: usize, cols: usize, gains: &[f32], two_bit: bool) -> anyhow::Result<Vec<u8>> {
    use cortiq_core::quant::{f16_to_f32, f32_to_f16, q2tp_sections, q4tp_sections};
    anyhow::ensure!(rows > 0 && cols > 0 && cols % 32 == 0 && gains.len() == rows, "tp fold: {rows} x {cols} does not take {} row gains", gains.len());
    let (params, codes, stride) = if two_bit { q2tp_sections(rows, cols) } else { q4tp_sections(rows, cols) };
    anyhow::ensure!(bytes.len() == codes + rows * stride, "tp fold: unexpected tensor size");
    let per_row = params / rows;
    let mut out = bytes.to_vec();
    for (r, &g) in gains.iter().enumerate() {
        anyhow::ensure!(g.is_finite() && g >= 0.0, "tp fold: gain {g} of row {r}");
        if g == 0.0 {
            if two_bit {
                // the 2-bit grid has no zero: rung 0 is the exact-zero scale
                out[codes + r * stride..codes + (r + 1) * stride].fill(0);
            } else {
                // nibble 8 is the zero weight
                out[r * per_row..(r + 1) * per_row].fill(0x88);
            }
            continue;
        }
        let at = params + r * 4;
        let lo = f16_to_f32(u16::from_le_bytes([bytes[at], bytes[at + 1]])) + g.log2();
        out[at..at + 2].copy_from_slice(&f32_to_f16(lo).to_le_bytes());
    }
    Ok(out)
}

/// A MoE expert's tensor (a routed expert or the shared one): its gains fold without a second rounding.
fn is_expert(name: &str) -> bool {
    name.contains(".mlp.experts.") || name.contains(".mlp.shared_expert.")
}

/// A Qwen4 n-gram table projection (`q8_2f` in every profile): its column gains fold into the column field.
fn is_ple_proj(name: &str) -> bool {
    name.contains(".ple.") && (name.ends_with(".key_proj.weight") || name.ends_with(".value_proj.weight"))
}

/// The gains of an expert whose `up_proj` is `q4tp` or `q2tp` on `base`, folded into that matrix's row ladders:
/// the gain of neuron `j` scales `silu(gate_j x) * (up_j x)`, which is linear in row `j` of `up_proj`, so
/// `down_proj` is left as it is. `None` when the expert's `up_proj` is in another codec.
fn fold_up_rows(base: &CmfModel, down: &str, gains: &[f32]) -> anyhow::Result<Option<TensorSpec>> {
    let name = down.replace(".down_proj.", ".up_proj.");
    let Some(e) = base.tensors.iter().find(|t| t.name == name) else { return Ok(None) };
    let two_bit = match e.dtype {
        TensorDtype::Q4TiledP => false,
        TensorDtype::Q2TiledP => true,
        _ => return Ok(None),
    };
    anyhow::ensure!(e.shape.len() == 2 && e.shape[0] == gains.len(), "{name}: {:?} does not take {} row gains", e.shape, gains.len());
    let data = fold_tp_rows(base.tensor_bytes(&name)?, e.shape[0], e.shape[1], gains, two_bit)?;
    Ok(Some(TensorSpec { name, dtype: e.dtype, shape: e.shape.clone(), data }))
}

/// The gain tensors of `skill` rebuilt into full tensors against `base`.
fn expand_gains(base: &CmfModel, values: Option<&CmfModel>, skill: &CmfModel) -> anyhow::Result<Vec<TensorSpec>> {
    let mut out = Vec::new();
    for t in skill.tensors.iter().filter(|t| is_gain(&t.name)) {
        let rows = t.name.ends_with(ROWGAIN_SUFFIX);
        let name = &t.name[..t.name.len() - if rows { ROWGAIN_SUFFIX.len() } else { GAIN_SUFFIX.len() }];
        let bytes = skill.tensor_bytes(&t.name)?;
        anyhow::ensure!(t.dtype == TensorDtype::F32 && bytes.len() % 4 == 0, "{}: gains must be f32", t.name);
        let gains: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        anyhow::ensure!(!rows || values.is_none(), "{}: --values-from folds column gains only", t.name);
        if !rows && is_expert(name) {
            if let Some(up) = fold_up_rows(base, name, &gains)? {
                out.push(up);
                continue;
            }
        }
        let (dtype, shape, data) = if rows { fold_rows(base, name, &gains)? } else { fold_down(base, values, name, &gains, is_expert(name) || is_ple_proj(name))? };
        out.push(TensorSpec { name: name.to_string(), dtype, shape, data });
    }
    Ok(out)
}

/// `skill export --gains-from` of a `--mask-scope linear` checkpoint: the
/// skill is the base plus a row-gain vector per gained projection, read from
/// the checkpoint's `linear_logits` and `linear_modules` (no specialist diff).
fn export_linear(base: &CmfModel, id: &str, name: Option<&str>, output: &str, ck: &str, doc: &serde_json::Value) -> anyhow::Result<()> {
    use cortiq_core::TensorSpecRef;
    let logits = doc.get("linear_logits").and_then(|v| v.as_array()).with_context(|| format!("{ck}: no linear_logits"))?;
    let mods = doc.get("linear_modules").and_then(|v| v.as_array()).with_context(|| format!("{ck}: no linear_modules"))?;
    anyhow::ensure!(logits.len() == mods.len(), "{ck}: {} logit layers against {} module layers", logits.len(), mods.len());
    let mut gains: Vec<(String, Vec<u8>, usize)> = Vec::new();
    let mut layers = Vec::new();
    for (li, (row, ms)) in logits.iter().zip(mods).enumerate() {
        let row: Vec<f32> = row.as_array().context("a linear logit row is not an array")?.iter().map(|x| x.as_f64().unwrap_or(f64::NAN) as f32).collect();
        let mut at = 0usize;
        for m in ms.as_array().context("a module row is not an array")? {
            let tname = m.get(0).and_then(|v| v.as_str()).context("a module has no name")?;
            let rows = m.get(1).and_then(|v| v.as_u64()).context("a module has no row count")? as usize;
            anyhow::ensure!(at + rows <= row.len(), "{ck}: layer {li}'s logits end before {tname}");
            let e = base.tensors.iter().find(|t| t.name == tname).with_context(|| format!("the base has no tensor {tname}"))?;
            anyhow::ensure!(e.shape.first() == Some(&rows), "{tname}: {:?} against {rows} gains", e.shape);
            let g: Vec<u8> = row[at..at + rows].iter().flat_map(|&l| (1.0 / (1.0 + (-l).exp())).to_le_bytes()).collect();
            gains.push((format!("{tname}{ROWGAIN_SUFFIX}"), g, rows));
            at += rows;
        }
        anyhow::ensure!(at == row.len(), "{ck}: layer {li} has {} logits, its modules {at}", row.len());
        layers.push(li);
    }
    let refs: Vec<TensorSpecRef> = gains.iter().map(|(n, b, rows)| TensorSpecRef { name: n.clone(), dtype: TensorDtype::F32, shape: vec![*rows], data: b.as_slice() }).collect();
    let mut header = base.header.clone();
    header.skills = vec![SkillRecord {
        id: id.to_string(),
        name: name.map(str::to_string),
        layers,
        selection: None,
        input_mask_task: None,
        quality: None,
        base_dir_hash: Some(format!("{:016x}", base.dir_hash())),
        kind: None,
        overrides: Vec::new(),
        bound: None,
        state_effect: None,
        status: None,
        gate: None,
        prompt_contract: None,
        origin: None,
        experts: None,
        lookup: None,
        base_arch: Some(base.header.arch.arch_name.clone()),
        task: None,
        provenance: Some(serde_json::json!({
            "linear_gains": true,
            "checkpoint": std::path::Path::new(ck).file_name().map(|s| s.to_string_lossy().into_owned()),
            "step": doc.get("step"),
            "projections": refs.len(),
        })),
    }];
    CmfModel::write_ref(output, &header, &refs, None, None)?;
    let n: usize = gains.iter().map(|g| g.2).sum();
    println!(
        "✓ skill '{id}': {n} row gains over {} projections | {:.3} MB (`skill apply` scales the base's rows)",
        refs.len(),
        std::fs::metadata(output)?.len() as f64 / 1e6
    );
    Ok(())
}

/// A Qwen4 MoE gains skill: for every expert of every layer (the routed ones, then the shared one) the gains of
/// its neurons as a `{down_proj}{GAIN_SUFFIX}` vector — `gmax`·σ(m) (`gmax` 1 unless the bake ran under
/// `CMF_BAKE_Q4_GAIN_MAX`), or 0 for a gate under `tau`. `skill apply` folds
/// them into a scale the expert's codec stores apart from the weight codes: the row ladders of a `q4tp` or `q2tp`
/// `up_proj`, the column field of a `q8_2f` `down_proj`. `ple` = (layer, logits `[pdim]`) of the n-gram table's
/// channel gains: one gain a column of that layer's `ple.key_proj` and `ple.value_proj` (`q8_2f`: their column
/// fields).
#[allow(clippy::too_many_arguments)]
fn write_q4_gains(
    base: &CmfModel,
    id: &str,
    name: Option<&str>,
    output: &str,
    logits: &[Vec<f32>],
    ple: Option<(usize, &[f32])>,
    experts: usize,
    inter: usize,
    tau: f32,
    soft: bool,
    gmax: f32,
    provenance: serde_json::Value,
) -> anyhow::Result<()> {
    use cortiq_core::TensorSpecRef;
    anyhow::ensure!(logits.len() == base.header.arch.num_layers, "the mask has {} layers, the base {}", logits.len(), base.header.arch.num_layers);
    let mut gains: Vec<(String, Vec<u8>)> = Vec::with_capacity(logits.len() * (experts + 1));
    let (mut closed, mut total) = (0usize, 0usize);
    for (li, row) in logits.iter().enumerate() {
        anyhow::ensure!(row.len() == (experts + 1) * inter, "layer {li}: {} logits, expected {} experts x {inter}", row.len(), experts + 1);
        for (e, l) in row.chunks_exact(inter).enumerate() {
            let p = if e < experts { format!("model.layers.{li}.mlp.experts.{e}.") } else { format!("model.layers.{li}.mlp.shared_expert.") };
            let tname = format!("{p}down_proj.weight");
            let t = base.tensors.iter().find(|t| t.name == tname).with_context(|| format!("the base has no tensor {tname}"))?;
            anyhow::ensure!(t.shape.len() == 2 && t.shape[1] == inter, "{tname}: {:?} against {inter} gains", t.shape);
            anyhow::ensure!(
                !base.tensors.iter().any(|t| t.name == format!("{p}down_proj.t.weight") || t.name.starts_with(&format!("{p}down_proj.tube"))),
                "{tname}: the base stores this expert transposed or in tubes; a gains skill folds the plain layout only"
            );
            let g: Vec<u8> = l
                .iter()
                .flat_map(|&m| {
                    let s = gmax / (1.0 + (-m).exp());
                    total += 1;
                    let g: f32 = if s > tau {
                        if soft { s } else { 1.0 }
                    } else {
                        closed += 1;
                        0.0
                    };
                    g.to_le_bytes()
                })
                .collect();
            gains.push((format!("{tname}{GAIN_SUFFIX}"), g));
        }
    }
    let mut ple_note = String::new();
    if let Some((li, l)) = ple {
        let gate = |m: f32| -> f32 {
            let s = gmax / (1.0 + (-m).exp());
            if s > tau { if soft { s } else { 1.0 } } else { 0.0 }
        };
        let g: Vec<u8> = l.iter().flat_map(|&m| gate(m).to_le_bytes()).collect();
        for proj in ["key_proj", "value_proj"] {
            let tname = format!("model.layers.{li}.ple.{proj}.weight");
            let t = base.tensors.iter().find(|t| t.name == tname).with_context(|| format!("the base has no tensor {tname}"))?;
            anyhow::ensure!(t.shape.len() == 2 && t.shape[1] == l.len(), "{tname}: {:?} against {} channel gains", t.shape, l.len());
            gains.push((format!("{tname}{GAIN_SUFFIX}"), g.clone()));
        }
        let (lo, hi) = l.iter().map(|&m| gate(m)).fold((f32::MAX, f32::MIN), |(a, b), x| (a.min(x), b.max(x)));
        ple_note = format!(" + {} n-gram channel gains ({lo:.3}..{hi:.3})", l.len());
    }
    let refs: Vec<TensorSpecRef> = gains.iter().map(|(n, b)| TensorSpecRef { name: n.clone(), dtype: TensorDtype::F32, shape: vec![b.len() / 4], data: b.as_slice() }).collect();
    let mut header = base.header.clone();
    header.skills = vec![SkillRecord {
        id: id.to_string(),
        name: name.map(str::to_string),
        layers: (0..logits.len()).collect(),
        selection: None,
        input_mask_task: None,
        quality: None,
        base_dir_hash: Some(format!("{:016x}", base.dir_hash())),
        kind: None,
        overrides: Vec::new(),
        bound: None,
        state_effect: None,
        status: None,
        gate: None,
        prompt_contract: None,
        origin: None,
        experts: None,
        lookup: None,
        base_arch: Some(base.header.arch.arch_name.clone()),
        task: None,
        provenance: Some(provenance),
    }];
    CmfModel::write_ref(output, &header, &refs, None, None)?;
    println!(
        "✓ skill '{id}': {total} neuron gains over {} experts ({closed} closed){ple_note} | {:.3} MB (`skill apply` folds them into the base)",
        logits.len() * (experts + 1),
        std::fs::metadata(output)?.len() as f64 / 1e6
    );
    Ok(())
}

/// A Qwen4 MoE checkpoint's n-gram table gains: `ple_layer` and `ple_logits`, when the bake learnt them.
fn q4_ple_logits(doc: &serde_json::Value) -> anyhow::Result<Option<(usize, Vec<f32>)>> {
    let (Some(li), Some(l)) = (doc.get("ple_layer").and_then(|v| v.as_u64()), doc.get("ple_logits").and_then(|v| v.as_array())) else {
        return Ok(None);
    };
    let l: Vec<f32> = l.iter().map(|x| x.as_f64().map(|v| v as f32).context("ple_logits: a non-numeric logit")).collect::<anyhow::Result<_>>()?;
    Ok(Some((li as usize, l)))
}

/// `skill export --gains-from` of a Qwen4 MoE bake checkpoint: the skill is the base plus the gains of the
/// checkpoint's mask (no specialist diff).
fn export_q4(base: &CmfModel, id: &str, name: Option<&str>, output: &str, ck: &str, doc: &serde_json::Value) -> anyhow::Result<()> {
    let logits: Vec<Vec<f32>> = doc
        .get("selected_logits")
        .and_then(|v| v.as_array())
        .with_context(|| format!("{ck} has no selected_logits"))?
        .iter()
        .map(|l| l.as_array().map(|a| a.iter().map(|x| x.as_f64().unwrap_or(f64::NAN) as f32).collect()))
        .collect::<Option<_>>()
        .context("selected_logits: not a list of lists")?;
    let n = |k: &str| doc.get(k).and_then(|v| v.as_u64()).map(|v| v as usize).with_context(|| format!("{ck}: no `{k}`"));
    let tau = doc.get("tau").and_then(|v| v.as_f64()).with_context(|| format!("{ck}: no `tau`"))? as f32;
    let soft = doc.get("soft_fold").and_then(|v| v.as_bool()).with_context(|| format!("{ck}: no `soft_fold`"))?;
    let ple = q4_ple_logits(doc).with_context(|| format!("{ck}: the n-gram table's gains"))?;
    let gmax = doc.get("gain_max").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
    write_q4_gains(
        base,
        id,
        name,
        output,
        &logits,
        ple.as_ref().map(|(li, l)| (*li, l.as_slice())),
        n("experts")?,
        n("inter")?,
        tau,
        soft,
        gmax,
        serde_json::json!({
            "q4_gains": true,
            "checkpoint": std::path::Path::new(ck).file_name().map(|s| s.to_string_lossy().into_owned()),
            "step": doc.get("step"),
            "gain_max": gmax,
        }),
    )
}

pub fn run_skill_export(
    specialist_path: &str,
    base_path: &str,
    id: &str,
    name: Option<&str>,
    output: &str,
    gains_from: Option<&str>,
) -> anyhow::Result<()> {
    use cortiq_core::TensorSpecRef;
    let spec = CmfModel::open(specialist_path)?;
    let base = CmfModel::open(base_path)?;
    crate::knowledge::refuse_genome_rewrite(&base, "skill export")?;
    if let Some(ck) = gains_from {
        let doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(ck).with_context(|| format!("reading {ck}"))?)
            .with_context(|| format!("parsing {ck}"))?;
        if doc.get("linear_logits").is_some_and(|v| !v.is_null()) {
            return export_linear(&base, id, name, output, ck, &doc);
        }
        if doc.get("family").and_then(|v| v.as_str()) == Some("qwen4_moe") {
            return export_q4(&base, id, name, output, ck, &doc);
        }
    }
    if spec.header.arch.arch_name != base.header.arch.arch_name
        || spec.header.arch.num_layers != base.header.arch.num_layers
        || spec.header.arch.hidden_size != base.header.arch.hidden_size
    {
        anyhow::bail!(
            "specialist and base disagree on architecture ({} vs {}) — nothing to cut",
            spec.header.arch.arch_name,
            base.header.arch.arch_name
        );
    }
    anyhow::ensure!(
        spec.header.arch.linear_core_identity() == base.header.arch.linear_core_identity(),
        "specialist and base disagree on linear-core identity (kind, selector, or geometry) — nothing to cut"
    );
    let base_by_name: std::collections::HashMap<&str, u64> = base
        .tensors
        .iter()
        .map(|t| (t.name.as_str(), t.hash))
        .collect();
    let mut refs: Vec<TensorSpecRef> = Vec::new();
    let mut layers: Vec<usize> = Vec::new();
    let sbytes = spec.primary_bytes();
    // `skill add` stores a donor as `skill.<id>.<base tensor name>` in an
    // otherwise complete CMF. Exporting that record must strip the namespace,
    // not compare the whole augmented model against the base. This is the
    // bridge from a BF16/FCD donor to a genuinely standalone q8_2f overlay.
    let embedded_prefix = format!("skill.{id}.");
    let embedded = spec
        .header
        .skills
        .iter()
        .find(|record| record.id == id)
        .filter(|_| {
            spec.tensors
                .iter()
                .any(|entry| entry.name.starts_with(&embedded_prefix))
        });
    if embedded.is_some() {
        for e in spec
            .tensors
            .iter()
            .filter(|entry| entry.name.starts_with(&embedded_prefix))
        {
            let name = e.name[embedded_prefix.len()..].to_string();
            anyhow::ensure!(
                base_by_name.contains_key(name.as_str()),
                "embedded skill tensor {name} is absent from the base"
            );
            let abs = spec
                .entry_abs_offset(e)
                .ok_or_else(|| anyhow::anyhow!("tensor {} out of bounds", e.name))?;
            refs.push(TensorSpecRef {
                name: name.clone(),
                dtype: e.dtype,
                shape: e.shape.clone(),
                data: &sbytes[abs..abs + e.nbytes as usize],
            });
            if let Some(li) = name
                .strip_prefix("model.layers.")
                .and_then(|r| r.split('.').next())
                .and_then(|s| s.parse::<usize>().ok())
            {
                if !layers.contains(&li) {
                    layers.push(li);
                }
            }
        }
    } else {
        for e in &spec.tensors {
            if base_by_name.get(e.name.as_str()) == Some(&e.hash) {
                continue; // byte-identical to the base — the base carries it
            }
            let abs = spec
                .entry_abs_offset(e)
                .ok_or_else(|| anyhow::anyhow!("tensor {} out of bounds", e.name))?;
            refs.push(TensorSpecRef {
                name: e.name.clone(),
                dtype: e.dtype,
                shape: e.shape.clone(),
                data: &sbytes[abs..abs + e.nbytes as usize],
            });
            if let Some(li) = e
                .name
                .strip_prefix("model.layers.")
                .and_then(|r| r.split('.').next())
                .and_then(|s| s.parse::<usize>().ok())
            {
                if !layers.contains(&li) {
                    layers.push(li);
                }
            }
        }
    }
    if refs.is_empty() {
        anyhow::bail!("specialist and base are byte-identical — no skill to export");
    }
    layers.sort_unstable();
    // --gains-from: each changed down_proj that the checkpoint's mask logits
    // rebuild byte for byte from the base (a soft fold) travels as its gains;
    // every other changed tensor (an FCD-trained layer) travels whole.
    let mut gain_bytes: Vec<(usize, String, Vec<u8>, usize)> = Vec::new();
    if let Some(ck) = gains_from {
        let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(ck).with_context(|| format!("reading {ck}"))?)
            .with_context(|| format!("parsing {ck}"))?;
        let logits: Vec<Vec<f32>> = j
            .get("selected_logits")
            .and_then(|v| v.as_array())
            .with_context(|| format!("{ck} has no selected_logits (a skill bake checkpoint)"))?
            .iter()
            .map(|l| l.as_array().map(|a| a.iter().map(|x| x.as_f64().unwrap_or(f64::NAN) as f32).collect()))
            .collect::<Option<_>>()
            .context("selected_logits: not a list of lists")?;
        for (ri, r) in refs.iter().enumerate() {
            let Some(li) = r
                .name
                .strip_prefix("model.layers.")
                .and_then(|x| x.strip_suffix(".mlp.down_proj.weight"))
                .and_then(|x| x.parse::<usize>().ok())
            else {
                continue;
            };
            let Some(l) = logits.get(li) else { continue };
            if r.shape.len() != 2 || r.shape[1] != l.len() {
                continue;
            }
            let (rows, cols) = (r.shape[0], r.shape[1]);
            // a dead neuron's column is zero in the specialist
            let e = spec.tensors.iter().find(|t| t.name == r.name).context("specialist tensor")?;
            let mut sv = vec![0f32; rows * cols];
            cortiq_core::quant::dequant_tensor(e, r.data, &mut sv).map_err(|e| anyhow::anyhow!(e))?;
            let gains: Vec<f32> = (0..cols)
                .map(|c| {
                    let alive = (0..rows).any(|row| sv[row * cols + c] != 0.0);
                    if alive { 1.0 / (1.0 + (-l[c]).exp()) } else { 0.0 }
                })
                .collect();
            let (dtype, _, data) = fold_down(&base, None, &r.name, &gains, false)?;
            if dtype == r.dtype && data.as_slice() == r.data {
                gain_bytes.push((ri, format!("{}{GAIN_SUFFIX}", r.name), gains.iter().flat_map(|g| g.to_le_bytes()).collect(), cols));
            }
        }
        anyhow::ensure!(
            !gain_bytes.is_empty(),
            "--gains-from: no changed down_proj is the base folded by {ck}'s gains — another checkpoint, or not a soft-folded skill"
        );
    }
    let n_tensors = refs.len();
    let (n_gains, n_whole) = (gain_bytes.len(), n_tensors - gain_bytes.len());
    if gains_from.is_some() {
        let as_gain: std::collections::HashSet<usize> = gain_bytes.iter().map(|g| g.0).collect();
        let mut kept: Vec<TensorSpecRef> = refs
            .iter()
            .enumerate()
            .filter(|(i, _)| !as_gain.contains(i))
            .map(|(_, r)| TensorSpecRef { name: r.name.clone(), dtype: r.dtype, shape: r.shape.clone(), data: r.data })
            .collect();
        kept.extend(
            gain_bytes
                .iter()
                .map(|(_, n, b, cols)| TensorSpecRef { name: n.clone(), dtype: TensorDtype::F32, shape: vec![*cols], data: b.as_slice() }),
        );
        refs = kept;
    }
    let mut header = if embedded.is_some() {
        base.header.clone()
    } else {
        spec.header.clone()
    };
    let embedded_record = embedded.cloned();
    header.skills = vec![SkillRecord {
        id: id.to_string(),
        name: name.map(str::to_string).or_else(|| {
            embedded_record
                .as_ref()
                .and_then(|record| record.name.clone())
        }),
        layers: layers.clone(),
        selection: None,
        input_mask_task: embedded_record
            .as_ref()
            .and_then(|record| record.input_mask_task.clone()),
        quality: embedded_record
            .as_ref()
            .and_then(|record| record.quality.clone()),
        base_dir_hash: Some(format!("{:016x}", base.dir_hash())),
        kind: None,
        overrides: Vec::new(),
        bound: None,
        state_effect: None,
        status: None,
        gate: None,
        prompt_contract: None,
        origin: None,
        experts: None,
        lookup: None,
        base_arch: Some(base.header.arch.arch_name.clone()),
        task: embedded_record
            .as_ref()
            .and_then(|record| record.task.clone())
            .or_else(|| {
                (!spec.masks.default_task.is_empty()).then(|| spec.masks.default_task.clone())
            }),
        provenance: Some(serde_json::json!({
            "cut_from": std::path::Path::new(specialist_path)
                .file_name().map(|s| s.to_string_lossy().into_owned()),
            "tensors": n_tensors,
            "embedded": embedded_record.is_some(),
            "gains": gains_from.is_some(),
        })),
    }];
    let catalog = (!spec.masks.masks.is_empty()).then(|| spec.masks.clone());
    CmfModel::write_ref(output, &header, &refs, catalog.as_ref(), None)?;
    let sz = std::fs::metadata(output)?.len();
    if gains_from.is_some() {
        println!(
            "  {n_gains} folded down_proj rebuilt from the base byte for byte (the file carries their gains), {n_whole} tensor(s) stored whole"
        );
    }
    println!(
        "✓ skill '{id}': {} tensor(s) across layers {:?}, {} masks | {:.3} MB (specialist was {:.1} MB)",
        refs.len(),
        layers,
        spec.masks.masks.len(),
        sz as f64 / 1e6,
        std::fs::metadata(specialist_path)?.len() as f64 / 1e6,
    );
    Ok(())
}

/// Attach a standalone skill to its base: verify the identity keys, lay
/// the skill's tensors over the base's, carry the skill's masks, write
/// the specialist. Both payload sets are borrowed mmaps.
pub fn run_skill_apply(
    base_path: &str,
    skill_path: &str,
    output: &str,
    force: bool,
    overlay: bool,
    values_from: Option<&str>,
) -> anyhow::Result<()> {
    use cortiq_core::TensorSpecRef;
    let base = CmfModel::open(base_path)?;
    let skill = CmfModel::open(skill_path)?;
    let values = values_from.map(CmfModel::open).transpose()?;
    crate::knowledge::refuse_genome_rewrite(&base, "skill apply")?;
    let rec = skill
        .header
        .skills
        .iter()
        .find(|s| s.base_dir_hash.is_some())
        .ok_or_else(|| {
            anyhow::anyhow!("{skill_path} carries no standalone-skill record — not a skill file")
        })?;
    let want = rec.base_dir_hash.as_deref().unwrap_or_default();
    // with --values-from the skill's key is that file's: the base only receives the folded tensors
    let have = format!("{:016x}", values.as_ref().unwrap_or(&base).dir_hash());
    if want != have {
        if force {
            eprintln!(
                "warning: base directory hash {have} does not match the skill's key {want} — \
                 --force accepted, the result is unsupported territory"
            );
        } else {
            anyhow::bail!(
                "this skill was cut against a different base (key {want}, this base {have}).\n\
                 The right base is '{}' with exactly those bytes; --force overrides.",
                rec.base_arch.as_deref().unwrap_or("?"),
            );
        }
    }
    let base_linear = base.header.arch.linear_core_identity();
    let skill_linear = skill.header.arch.linear_core_identity();
    if base_linear != skill_linear {
        if force {
            eprintln!(
                "warning: base linear-core identity does not match the skill (kind, selector, or geometry) — --force accepted, the result is unsupported territory"
            );
        } else {
            anyhow::bail!(
                "this skill uses a different linear-core operator/selector than the base; refusing to substitute it. --force overrides explicitly."
            );
        }
    }
    // gains (`skill export --gains-from`) rebuild their tensors from the base
    anyhow::ensure!(
        !overlay || !skill.tensors.iter().any(|t| is_gain(&t.name) && is_expert(&t.name)),
        "the gains of MoE experts fold into the base's own tensors; --overlay carries dense layers only"
    );
    let expanded = expand_gains(&base, values.as_ref(), &skill)?;
    if overlay {
        return apply_as_overlay(&base, &skill, rec, output, &expanded);
    }
    let rebuilt: std::collections::HashMap<&str, &TensorSpec> = expanded.iter().map(|t| (t.name.as_str(), t)).collect();
    let over: std::collections::HashMap<&str, &TensorEntry> =
        skill.tensors.iter().filter(|t| !is_gain(&t.name)).map(|t| (t.name.as_str(), t)).collect();
    let bbytes = base.primary_bytes();
    let sbytes = skill.primary_bytes();
    let mut refs: Vec<TensorSpecRef> = Vec::with_capacity(base.tensors.len());
    let mut replaced = 0usize;
    for e in &base.tensors {
        if let Some(t) = rebuilt.get(e.name.as_str()) {
            replaced += 1;
            refs.push(TensorSpecRef { name: t.name.clone(), dtype: t.dtype, shape: t.shape.clone(), data: &t.data });
            continue;
        }
        let (src, m, bytes) = match over.get(e.name.as_str()) {
            Some(s) => (*s, &skill, sbytes),
            None => (e, &base, bbytes),
        };
        let abs = m
            .entry_abs_offset(src)
            .ok_or_else(|| anyhow::anyhow!("tensor {} out of bounds", src.name))?;
        if over.contains_key(e.name.as_str()) {
            replaced += 1;
        }
        refs.push(TensorSpecRef {
            name: src.name.clone(),
            dtype: src.dtype,
            shape: src.shape.clone(),
            data: &bytes[abs..abs + src.nbytes as usize],
        });
    }
    // A baked skill may carry a physically defragmented FFN: its tensor
    // shapes (and therefore arch.intermediate_size) need not match the
    // original backbone.  The standalone skill was cut from that exact
    // specialist, so its header is the authoritative overlay header; the
    // base still supplies byte-identical shared tensors and the tokenizer.
    // With --values-from the output is the base in its own codecs with the
    // folded tensors: the base's header describes it, the skill's header is
    // the header of the file the gains were trained on.
    let mut header = if values.is_some() { base.header.clone() } else { skill.header.clone() };
    // The record rides along minus the binding keys: the output is a
    // complete model again, not a partial file.
    let mut carried = rec.clone();
    carried.base_dir_hash = None;
    header.skills = vec![carried];
    let catalog = (!skill.masks.masks.is_empty()).then(|| skill.masks.clone());
    CmfModel::write_ref(
        output,
        &header,
        &refs,
        catalog.as_ref(),
        base.vocab.as_deref(),
    )?;
    println!(
        "✓ applied skill '{}': {replaced} tensor(s) replaced, {} masks carried → {output}",
        rec.id,
        skill.masks.masks.len()
    );
    Ok(())
}

/// `skill apply --overlay`: the base whole, the skill's tensors beside it as
/// `skill.{id}.{name}` (the runtime's tensor-source indirection reads them
/// in place of `{name}` under `--skill {id}`), the record carried without its
/// binding key, the skill's masks added to the base's catalog. A skill whose
/// tensor shapes differ from the base's (a physically defragmented FFN)
/// cannot ride beside the base: it is refused, by name.
fn apply_as_overlay(
    base: &CmfModel,
    skill: &CmfModel,
    rec: &SkillRecord,
    output: &str,
    expanded: &[TensorSpec],
) -> anyhow::Result<()> {
    use cortiq_core::TensorSpecRef;
    let id = rec.id.as_str();
    anyhow::ensure!(
        !base.header.skills.iter().any(|s| s.id == id),
        "the base already carries a skill '{id}' — give the overlay another id"
    );
    let base_by_name: std::collections::HashMap<&str, &TensorEntry> =
        base.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    let bbytes = base.primary_bytes();
    let sbytes = skill.primary_bytes();
    let mut refs: Vec<TensorSpecRef> = Vec::with_capacity(base.tensors.len() + skill.tensors.len());
    for e in &base.tensors {
        let abs = base
            .entry_abs_offset(e)
            .ok_or_else(|| anyhow::anyhow!("tensor {} out of bounds", e.name))?;
        refs.push(TensorSpecRef {
            name: e.name.clone(),
            dtype: e.dtype,
            shape: e.shape.clone(),
            data: &bbytes[abs..abs + e.nbytes as usize],
        });
    }
    for t in expanded {
        refs.push(TensorSpecRef { name: format!("skill.{id}.{}", t.name), dtype: t.dtype, shape: t.shape.clone(), data: &t.data });
    }
    for e in skill.tensors.iter().filter(|t| !is_gain(&t.name)) {
        let b = base_by_name.get(e.name.as_str()).ok_or_else(|| {
            anyhow::anyhow!("skill tensor {} is absent from the base — nothing to overlay it on", e.name)
        })?;
        anyhow::ensure!(
            b.shape == e.shape,
            "skill tensor {} is {:?}, the base's {:?}: a defragmented skill cannot overlay \
             the base at inference — apply it without --overlay",
            e.name,
            e.shape,
            b.shape
        );
        let abs = skill
            .entry_abs_offset(e)
            .ok_or_else(|| anyhow::anyhow!("tensor {} out of bounds", e.name))?;
        refs.push(TensorSpecRef {
            name: format!("skill.{id}.{}", e.name),
            dtype: e.dtype,
            shape: e.shape.clone(),
            data: &sbytes[abs..abs + e.nbytes as usize],
        });
    }
    let mut header = base.header.clone();
    let mut carried = rec.clone();
    carried.base_dir_hash = None;
    header.skills.push(carried);
    // The skill's masks ride along only when its record links one: a mask in
    // the catalog of a file whose default task it lacks is what the runtime
    // falls back to, so a soft-folded skill's unlinked mask would turn the
    // base itself masked (and onto the host's sparse FFN arm).
    let mut catalog = base.masks.clone();
    let linked = rec.input_mask_task.as_deref();
    let mut dropped = 0usize;
    for m in &skill.masks.masks {
        if linked != Some(m.name.as_str()) {
            dropped += 1;
            continue;
        }
        anyhow::ensure!(
            !catalog.masks.iter().any(|b| b.name == m.name),
            "the skill's mask '{}' is already in the base's catalog",
            m.name
        );
        catalog.masks.push(m.clone());
    }
    if dropped > 0 {
        println!("  {dropped} mask(s) of the skill not linked by its record — left out (the base stays unmasked)");
    }
    let catalog = (!catalog.masks.is_empty()).then_some(catalog);
    CmfModel::write_ref(output, &header, &refs, catalog.as_ref(), base.vocab.as_deref())?;
    println!(
        "✓ skill '{id}' overlaid: {} tensor(s) beside the base's {} → {output} (run --skill {id}){}",
        skill.tensors.len(),
        base.tensors.len(),
        match &rec.input_mask_task {
            Some(t) => format!("; the record links task mask '{t}', which --skill activates"),
            None => String::new(),
        }
    );
    Ok(())
}

pub fn run_skill_list(model_path: &str) -> anyhow::Result<()> {
    let model = CmfModel::open(model_path)?;
    if model.header.skills.is_empty() {
        println!("no skills — a flat backbone");
        return Ok(());
    }
    println!("{} skill(s):", model.header.skills.len());
    for s in &model.header.skills {
        // An embedded skill stores names below `skill.<id>.*`.  A
        // standalone skill cut by `skill export`, however, intentionally
        // keeps the original model tensor names so `skill apply` can overlay
        // them directly.  Its base binding is the unambiguous discriminator.
        let standalone = s.base_dir_hash.is_some();
        let (tensor_count, bytes): (usize, u64) = if standalone {
            (
                model.tensors.len(),
                model.tensors.iter().map(|t| t.nbytes).sum(),
            )
        } else {
            (
                model.skill_tensors(&s.id).count(),
                model
                    .tensors
                    .iter()
                    .filter(|t| t.name.starts_with(&format!("skill.{}.", s.id)))
                    .map(|t| t.nbytes)
                    .sum(),
            )
        };
        let routable = if s.selection.is_some() {
            "routable"
        } else if standalone {
            "standalone overlay"
        } else {
            "no selection"
        };
        println!(
            "  {:<10} {:<24} {} tensor(s), {:.1} MB, layers {:?}, {}",
            s.id,
            s.name.as_deref().unwrap_or("—"),
            tensor_count,
            bytes as f64 / 1e6,
            s.layers,
            routable
        );
        if let Some(q) = &s.quality {
            println!("      quality: {q}");
        }
    }
    Ok(())
}

/// Split text files into fixed token chunks (the recipe's calibration
/// format: 256-token windows, first `held` are the held-out gate).
fn corpus_chunks(
    tok: &cortiq_engine::tokenizer::Tokenizer,
    files: &[String],
    chunk: usize,
    need: usize,
) -> anyhow::Result<Vec<Vec<u32>>> {
    let mut out = Vec::new();
    for f in files {
        let ids = tok.encode(&std::fs::read_to_string(f)?);
        let mut i = 0usize;
        while i + chunk < ids.len() {
            out.push(ids[i..i + chunk].to_vec());
            i += chunk;
        }
        if out.len() >= need {
            break;
        }
    }
    out.truncate(need);
    Ok(out)
}

/// Byte ranges of complete ChatML training records.
///
/// A focused classification corpus is normally a concatenation of rendered
/// conversations.  Cutting that byte/token stream every N tokens destroys
/// the sample boundary: a 450-token example trained with `--chunk 256` then
/// reaches its label without the beginning of its own prompt.  Keep this
/// helper deliberately task-agnostic — a record can teach market direction,
/// sentiment, intent, moderation, or any other one-token label.
fn chat_record_ranges(text: &str, start: &str) -> Vec<std::ops::Range<usize>> {
    let starts: Vec<usize> = text.match_indices(start).map(|(at, _)| at).collect();
    starts
        .iter()
        .enumerate()
        .map(|(index, &start)| start..starts.get(index + 1).copied().unwrap_or(text.len()))
        .collect()
}

/// Token-length audit for focused ChatML records selected from a corpus.
///
/// Focused bake must never silently train on an arbitrary tail of a record:
/// the complete system instruction, user input, and assistant answer are one
/// causal example.  Records shorter than the requested fixed width are
/// right-padded (which cannot change the answer hidden state); oversized
/// records are rejected with their observed maximum so the caller must
/// choose a wider chunk explicitly.
#[derive(Clone, Debug, Default)]
struct FocusedCorpusStats {
    files: usize,
    records_seen: usize,
    records_scored: usize,
    tokens_min: usize,
    tokens_max: usize,
    tokens_total: usize,
    padded_records: usize,
    truncated_records: usize,
}

impl FocusedCorpusStats {
    fn merge(&mut self, other: &Self) {
        self.files += other.files;
        self.records_seen += other.records_seen;
        self.records_scored += other.records_scored;
        self.tokens_total += other.tokens_total;
        self.tokens_min = if self.records_scored == other.records_scored {
            other.tokens_min
        } else {
            self.tokens_min.min(other.tokens_min)
        };
        self.tokens_max = self.tokens_max.max(other.tokens_max);
        self.padded_records += other.padded_records;
        self.truncated_records += other.truncated_records;
    }
}

/// Load focused ChatML records one by one, preserve their causal prefix, and
/// right-pad them to a common batchable length.  Returns `None` for ordinary
/// text so the established streaming LM chunker remains the fallback.
#[allow(clippy::too_many_arguments)]
fn focused_chat_record_chunks(
    tok: &cortiq_engine::tokenizer::Tokenizer,
    files: &[String],
    chunk: usize,
    need: usize,
    focus_ids: &[u32],
    focus_follow_ids: &[u32],
    span: Option<&AnswerSpan>,
    record_start: &str,
    drop_oversize: bool,
    length_buckets: bool,
    mut kept: Option<&mut Vec<usize>>,
) -> anyhow::Result<Option<(Vec<Vec<u32>>, FocusedCorpusStats)>> {
    let mut out = Vec::new();
    let mut saw_chat_records = false;
    let mut stats = FocusedCorpusStats::default();
    let pad = tok
        .eos_token_id
        .or_else(|| focus_follow_ids.first().copied())
        .unwrap_or(0);
    for file in files {
        let text = std::fs::read_to_string(file)?;
        let ranges = chat_record_ranges(&text, record_start);
        if ranges.is_empty() {
            continue;
        }
        saw_chat_records = true;
        stats.files += 1;
        for range in ranges {
            stats.records_seen += 1;
            let mut ids = tok.encode(&text[range]);
            let scored = match span {
                Some(sp) => answer_targets(&ids, sp).is_some(),
                None => (1..ids.len()).any(|index| {
                    focus_ids.contains(&ids[index])
                        && (focus_follow_ids.is_empty()
                            || (index + 1 < ids.len()
                                && focus_follow_ids.contains(&ids[index + 1])))
                }),
            };
            if !scored {
                continue;
            }
            stats.records_scored += 1;
            stats.tokens_min = if stats.records_scored == 1 {
                ids.len()
            } else {
                stats.tokens_min.min(ids.len())
            };
            stats.tokens_max = stats.tokens_max.max(ids.len());
            stats.tokens_total += ids.len();
            if ids.len() > chunk && drop_oversize {
                // Counted, never cut: a record that does not fit is left
                // out whole rather than trained on an arbitrary tail.
                stats.truncated_records += 1;
                continue;
            }
            anyhow::ensure!(
                ids.len() <= chunk,
                "focused ChatML record {}/{} has {} tokens, exceeding --chunk {}. Increase --chunk or pass --drop-oversize; truncation is disabled to preserve the complete record",
                stats.records_seen,
                file,
                ids.len(),
                chunk,
            );
            if ids.len() < chunk {
                stats.padded_records += 1;
                // Length buckets: pad to the record's length rounded up to
                // 32 (at most the chunk) — the trainer batches equal lengths,
                // so a record costs its own width, not a quarter-chunk bucket
                // (64-aligned buckets padded 87-token records to 128: a
                // quarter of every product was padding). Right padding never
                // reaches a record's own positions: its scores do not change.
                let width = if length_buckets {
                    ids.len().div_ceil(32).saturating_mul(32).clamp(32, chunk)
                } else {
                    chunk
                };
                ids.resize(width, pad);
            }
            out.push(ids);
            if let Some(k) = kept.as_deref_mut() {
                // Ordinal of the record across the files, as a renderer's
                // index lists them.
                k.push(stats.records_seen - 1);
            }
            if out.len() == need {
                return Ok(Some((out, stats)));
            }
        }
    }
    if saw_chat_records {
        return Ok(Some((out, stats)));
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
fn scored_corpus_chunks(
    tok: &cortiq_engine::tokenizer::Tokenizer,
    files: &[String],
    chunk: usize,
    need: usize,
    focus_ids: &[u32],
    focus_follow_ids: &[u32],
    focus_desc: &str,
    span: Option<&AnswerSpan>,
    record_start: &str,
    drop_oversize: bool,
    length_buckets: bool,
    kept: Option<&mut Vec<usize>>,
) -> anyhow::Result<(Vec<Vec<u32>>, Option<FocusedCorpusStats>)> {
    if (!focus_ids.is_empty() || span.is_some())
        && let Some((chunks, stats)) = focused_chat_record_chunks(
            tok,
            files,
            chunk,
            need,
            focus_ids,
            focus_follow_ids,
            span,
            record_start,
            drop_oversize,
            length_buckets,
            kept,
        )?
    {
        anyhow::ensure!(
            chunks.len() >= need,
            "corpus has only {} complete scored chat records containing [{focus_desc}]; need {need}",
            chunks.len()
        );
        return Ok((chunks, Some(stats)));
    }
    anyhow::ensure!(
        span.is_none(),
        "answer-span scoring needs chat records starting with {record_start:?}; none found in the corpus files"
    );
    let raw_need = if focus_ids.is_empty() {
        need
    } else {
        need.saturating_mul(16)
    };
    let mut chunks = corpus_chunks(tok, files, chunk, raw_need)?;
    if !focus_ids.is_empty() {
        chunks.retain(|ids| {
            (1..ids.len()).any(|index| {
                focus_ids.contains(&ids[index])
                    && (focus_follow_ids.is_empty()
                        || (index + 1 < ids.len() && focus_follow_ids.contains(&ids[index + 1])))
            })
        });
    }
    anyhow::ensure!(
        chunks.len() >= need,
        "corpus has only {} scored chunks{}; need {need}",
        chunks.len(),
        if focus_ids.is_empty() {
            String::new()
        } else {
            format!(" containing [{focus_desc}]")
        }
    );
    chunks.truncate(need);
    Ok((chunks, None))
}

/// `cortiq skill bake` — the native DTG-MA recipe (Patent 2), no
/// Python: train the L1 mask to its denoising bottom, FCD-polish the
/// last layers, and write a standalone defragged specialist whose
/// pruned neurons are neither stored nor computed (claims 9/10).
#[allow(clippy::too_many_arguments)]
pub fn run_skill_bake(
    model_path: &str,
    files: &[String],
    held_files: &[String],
    output: &str,
    steps_a: usize,
    steps_b: usize,
    lr_a: f64,
    lr_b: f64,
    eval_every: usize,
    fcd_layers: usize,
    chunk: usize,
    held: usize,
    calib_chunks: usize,
    batch: usize,
    fcd_batch: usize,
    focus_tokens: Option<&str>,
    record_start: &str,
    answer_after: Option<&str>,
    answer_end: Option<&str>,
    drop_oversize: bool,
    length_buckets: bool,
    mask_from: Option<&str>,
    soft_fold: bool,
    no_defrag: bool,
    mask_name: &str,
    fcd_attn: bool,
    fcd_sgd: bool,
    through_attn: bool,
    checkpoint_dir: Option<&str>,
    held_tags: Option<&str>,
    target_sparsity: f64,
    l1_aggression: f64,
    l1_init: f64,
    l1_step: f64,
    tau: f32,
    mask_init: f32,
    softplus_l1: bool,
    checkpoint_accuracy: bool,
    checkpoint_min_accuracy: Option<f64>,
    checkpoint_min_balanced_accuracy: Option<f64>,
    checkpoint_raw_priority: bool,
    ffn_align: usize,
    uniform_inter: bool,
    archaeology_report: Option<&str>,
    analysis_only: bool,
    skip_runtime_gate: bool,
    mask_linear: bool,
    lin_l1: f64,
) -> anyhow::Result<()> {
    anyhow::ensure!(chunk >= 2, "--chunk must be at least 2");
    anyhow::ensure!(!mask_linear || through_attn, "--mask-scope linear trains through the attention branches: add --through-attn");
    // a checkpoint of a --mask-scope linear run carries its output-row logits
    let lin_logits: Option<Vec<Vec<f32>>> = match mask_from {
        Some(path) if mask_linear => {
            let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(path).with_context(|| format!("reading --mask-from {path}"))?)
                .with_context(|| format!("parsing --mask-from {path}"))?;
            match doc.get("linear_logits").filter(|v| !v.is_null()) {
                Some(rows) => Some(
                    rows.as_array()
                        .context("--mask-from: linear_logits is not an array")?
                        .iter()
                        .map(|row| {
                            row.as_array()
                                .context("--mask-from: a linear logit row is not an array")?
                                .iter()
                                .map(|x| x.as_f64().map(|v| v as f32).context("--mask-from: non-numeric linear logit"))
                                .collect::<anyhow::Result<Vec<f32>>>()
                        })
                        .collect::<anyhow::Result<Vec<Vec<f32>>>>()?,
                ),
                None => None,
            }
        }
        _ => None,
    };
    anyhow::ensure!(held > 0, "--held must be positive");
    anyhow::ensure!(calib_chunks >= 12, "--calib-chunks must be at least 12");
    anyhow::ensure!(batch > 0, "--batch must be positive");
    anyhow::ensure!(fcd_batch > 0, "--fcd-batch must be positive");
    anyhow::ensure!(eval_every > 0, "--eval-every must be positive");
    anyhow::ensure!(l1_init >= 0.0, "--l1-init must be non-negative");
    anyhow::ensure!(l1_step >= 0.0, "--l1-step must be non-negative");
    anyhow::ensure!(
        tau.is_finite() && tau > 0.0 && tau < 1.0,
        "--tau must be in (0, 1)"
    );
    anyhow::ensure!(mask_init.is_finite(), "--mask-init must be finite");
    for (name, value) in [
        ("--checkpoint-min-accuracy", checkpoint_min_accuracy),
        (
            "--checkpoint-min-balanced-accuracy",
            checkpoint_min_balanced_accuracy,
        ),
    ] {
        if let Some(value) = value {
            anyhow::ensure!(
                value.is_finite() && (0.0..=1.0).contains(&value),
                "{name} must be finite and in [0, 1]"
            );
        }
    }
    let model = Arc::new(CmfModel::open(model_path)?);
    crate::knowledge::refuse_genome_rewrite(&model, "skill bake")?;
    let vocab_bytes = model
        .vocab
        .clone()
        .context("model has no embedded tokenizer")?;
    let tok = cortiq_engine::tokenizer::Tokenizer::from_bytes(&vocab_bytes)
        .map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
    let focus_ids: Vec<u32> = focus_tokens
        .unwrap_or("")
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|label| {
            let ids = tok.encode(label);
            anyhow::ensure!(
                ids.len() == 1,
                "--focus-tokens entry {label:?} encodes to {} tokens; each entry must be exactly one token",
                ids.len()
            );
            Ok(ids[0])
        })
        .collect::<anyhow::Result<_>>()?;
    let focus_follow_ids = if focus_ids.is_empty() {
        Vec::new()
    } else {
        let ids = tok.encode("<|im_end|>");
        anyhow::ensure!(
            ids.len() == 1,
            "tokenizer encodes <|im_end|> to {} tokens; terminal answer focus requires one",
            ids.len()
        );
        ids
    };
    // Answer-span scoring: the rendered generation prompt and the turn
    // terminator, as the model's own tokenizer sees them.
    let answer_span = match (answer_after, answer_end) {
        (Some(after), Some(end)) => {
            anyhow::ensure!(
                focus_ids.is_empty(),
                "--answer-after and --focus-tokens are mutually exclusive"
            );
            let start = tok.encode(after);
            anyhow::ensure!(!start.is_empty(), "--answer-after {after:?} encodes to no tokens");
            let end_ids = tok.encode(end);
            anyhow::ensure!(
                end_ids.len() == 1,
                "--answer-end {end:?} encodes to {} tokens; it must be exactly one",
                end_ids.len()
            );
            // Every id's text, so the held score can grade whole verdicts
            // (the JSON values) instead of the span's scaffolding tokens.
            let values = cortiq_engine::skillbake::TokenText(std::sync::Arc::new(
                (0..tok.vocab_size() as u32).map(|id| tok.decode_token(id)).collect(),
            ));
            Some(AnswerSpan {
                start,
                end: end_ids[0],
                values: Some(values),
            })
        }
        (None, None) => None,
        _ => anyhow::bail!("--answer-after and --answer-end go together"),
    };
    let focus_desc = if answer_span.is_some() {
        "answer span"
    } else {
        focus_tokens.unwrap_or("")
    };
    anyhow::ensure!(
        !checkpoint_accuracy || !focus_ids.is_empty() || answer_span.is_some(),
        "--checkpoint-accuracy needs --focus-tokens or --answer-after/--answer-end"
    );
    anyhow::ensure!(
        !checkpoint_raw_priority || !focus_ids.is_empty(),
        "--checkpoint-raw-priority needs --focus-tokens"
    );
    let mut held_kept: Vec<usize> = Vec::new();
    let (chunks, held_n, focused_stats) = if held_files.is_empty() {
        let need = calib_chunks + held;
        let (chunks, stats) = scored_corpus_chunks(
            &tok,
            files,
            chunk,
            need,
            &focus_ids,
            &focus_follow_ids,
            focus_desc,
            answer_span.as_ref(),
            record_start,
            drop_oversize,
            length_buckets,
            None,
        )?;
        (chunks, held, stats)
    } else {
        let (held_chunks, held_stats) = scored_corpus_chunks(
            &tok,
            held_files,
            chunk,
            held,
            &focus_ids,
            &focus_follow_ids,
            focus_desc,
            answer_span.as_ref(),
            record_start,
            drop_oversize,
            length_buckets,
            Some(&mut held_kept),
        )?;
        let (calib, calib_stats) = scored_corpus_chunks(
            &tok,
            files,
            chunk,
            calib_chunks,
            &focus_ids,
            &focus_follow_ids,
            focus_desc,
            answer_span.as_ref(),
            record_start,
            drop_oversize,
            length_buckets,
            None,
        )?;
        let mut joined = held_chunks;
        joined.extend(calib);
        let stats = match (held_stats, calib_stats) {
            (Some(mut held), Some(calib)) => {
                held.merge(&calib);
                Some(held)
            }
            (Some(stats), None) | (None, Some(stats)) => Some(stats),
            (None, None) => None,
        };
        (joined, held, stats)
    };
    println!(
        "bake: {} calib + {held_n} held chunks of {chunk} tokens{} | batch {batch} | FCD last {fcd_layers} layer(s){}",
        chunks.len().saturating_sub(held_n),
        if held_files.is_empty() {
            ""
        } else {
            " (dedicated validation files)"
        },
        match (focus_tokens, answer_after) {
            (Some(v), _) => format!(" | focused targets [{v}]"),
            (None, Some(a)) => format!(" | answer-span loss after {a:?}"),
            (None, None) => String::new(),
        }
    );
    if let Some(stats) = &focused_stats {
        let mean = stats.tokens_total as f64 / stats.records_scored.max(1) as f64;
        println!(
            "focused-record audit: files={} seen={} scored={} tokens min/mean/max={}/{:.1}/{} padded={} oversize={} policy={}",
            stats.files,
            stats.records_seen,
            stats.records_scored,
            stats.tokens_min,
            mean,
            stats.tokens_max,
            stats.padded_records,
            stats.truncated_records,
            if drop_oversize { "drop-oversize" } else { "reject-oversize" },
        );
    }
    let hyper = cortiq_engine::skillbake::BakeHyper {
        steps_a,
        steps_b,
        lr_a,
        lr_b,
        eval_every,
        fcd_layers,
        batch,
        fcd_batch,
        target_sparsity,
        l1_init,
        l1_step,
        tau,
        l1_mult: l1_aggression,
        mask_init,
        softplus_l1,
        checkpoint_accuracy,
        checkpoint_min_accuracy,
        checkpoint_min_balanced_accuracy,
        checkpoint_raw_priority,
        // The in-file task mask is exact bits: no alignment padding, no
        // forced uniform width — those exist for physically cut tensors.
        align: if no_defrag { 1 } else { ffn_align },
        uniform_inter: uniform_inter && !no_defrag,
        focus_tokens: focus_ids,
        focus_follow_tokens: focus_follow_ids,
        answer_span: answer_span.clone(),
        soft_fold,
        fcd_attn,
        fcd_sgd,
        through_attn,
        mask_linear,
        lin_l1,
        lin_logits,
        held_tags: match held_tags {
            Some(path) => {
                anyhow::ensure!(!held_files.is_empty(), "--held-tags names records of --held-files");
                let text = std::fs::read_to_string(path).with_context(|| format!("reading --held-tags {path}"))?;
                let mut names: Vec<String> = Vec::new();
                let mut by_record: Vec<usize> = Vec::new();
                for (i, line) in text.lines().filter(|l| !l.trim().is_empty()).enumerate() {
                    let v: serde_json::Value = serde_json::from_str(line)
                        .with_context(|| format!("--held-tags {path}: line {}", i + 1))?;
                    let name = v.get("family").and_then(|f| f.as_str()).unwrap_or("?").to_string();
                    let at = names.iter().position(|n| *n == name).unwrap_or_else(|| {
                        names.push(name);
                        names.len() - 1
                    });
                    by_record.push(at);
                }
                anyhow::ensure!(
                    held_kept.iter().all(|&r| r < by_record.len()),
                    "--held-tags {path} lists {} records; the held files have more",
                    by_record.len()
                );
                Some(cortiq_engine::skillbake::HeldTags {
                    names,
                    of: held_kept.iter().map(|&r| by_record[r]).collect(),
                })
            }
            None => None,
        },
        checkpoint_dir: match checkpoint_dir {
            Some(d) => {
                std::fs::create_dir_all(d).with_context(|| format!("creating --checkpoint-dir {d}"))?;
                Some(d.to_string())
            }
            None => None,
        },
        mask_logits: match mask_from {
            Some(path) => {
                let doc: serde_json::Value = serde_json::from_slice(
                    &std::fs::read(path).with_context(|| format!("reading --mask-from {path}"))?,
                )
                .with_context(|| format!("parsing --mask-from {path}"))?;
                let rows = doc
                    .get("selected_logits")
                    .and_then(|v| v.as_array())
                    .context("--mask-from: no `selected_logits` array (an archaeology report)")?;
                let mut l = rows
                    .iter()
                    .map(|row| {
                        row.as_array()
                            .context("--mask-from: a logit row is not an array")?
                            .iter()
                            .map(|x| x.as_f64().map(|v| v as f32).context("--mask-from: non-numeric logit"))
                            .collect::<anyhow::Result<Vec<f32>>>()
                    })
                    .collect::<anyhow::Result<Vec<Vec<f32>>>>()?;
                // a Qwen4 MoE bake's n-gram table gains ride past the layers' rows
                if let Some((_, p)) = q4_ple_logits(&doc).context("--mask-from")? {
                    l.push(p);
                }
                // a mask saved under another gain ceiling keeps its gains under this run's
                let (from, to) = (doc.get("gain_max").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32, cortiq_engine::skillbake::q4_gain_max());
                if from != to {
                    for m in l.iter_mut().flatten() {
                        *m = cortiq_engine::skillbake::q4_logit_rescale(*m, from, to);
                    }
                    println!("--mask-from: gains up to {from}x moved to logits of gains up to {to}x (the same gains)");
                }
                Some(l)
            }
            None => None,
        },
        ..Default::default()
    };
    if model.arch().qwen4_exp.is_some() {
        // The routed family: one gain per expert neuron, the whole run on a CUDA card. There is no FCD
        // phase and nothing is cut: the result is a gains skill, `skill apply` folds it into the base.
        anyhow::ensure!(!mask_linear, "--mask-scope linear is not built for the Qwen4 MoE family");
        if steps_b > 0 {
            println!("note: the Qwen4 MoE bake has no FCD phase; --steps-b {steps_b} is ignored");
        }
        let r = cortiq_engine::qwen4_exp::bake::skill_bake_q4(&model, &chunks, held_n, &hyper, |line| println!("{line}"))
            .map_err(|e| anyhow::anyhow!(e))?;
        println!(
            "=== bake (qwen4 moe): whole-answer macro {:.2}% → {:.2}% | PPL {:.3} → {:.3} | best step {} | {:.1}s",
            r.base.whole_macro * 100.0,
            r.best.whole_macro * 100.0,
            r.base.ppl,
            r.best.ppl,
            r.best_step,
            r.sec
        );
        for (tag, acc, n) in &r.best.per_tag {
            println!("    {tag}: {:.2}% of {n}", acc * 100.0);
        }
        return write_q4_gains(
            &model,
            mask_name,
            None,
            output,
            &r.logits,
            r.ple.as_ref().map(|(li, l)| (*li, l.as_slice())),
            r.experts,
            r.inter,
            tau,
            soft_fold,
            r.gain_max,
            serde_json::json!({
                "q4_gains": true,
                "gain_max": r.gain_max,
                "step": r.best_step,
                "held_whole_macro": r.best.whole_macro,
                "held_whole_micro": r.best.whole_micro,
                "held_ppl": r.best.ppl,
                "base_whole_macro": r.base.whole_macro,
                "base_ppl": r.base.ppl,
            }),
        );
    }
    let (report, arts) =
        cortiq_engine::skillbake::skill_bake(&model, &chunks, held_n, &hyper, |line| {
            println!("{line}");
        })
        .map_err(|e| anyhow::anyhow!(e))?;
    let verdict = if report.backbone.is_nan() {
        "baseline skipped (CMF_BAKE_SKIP_BASELINE)"
    } else if report.overlaid <= report.backbone {
        "SPECIALIST ≤ baseline ✓"
    } else {
        "did not beat baseline"
    };
    println!(
        "=== bake: baseline {:.3} | mask {:.3} | mask+FCD {:.3} | pruned {:.2}% | {:.1}s → {verdict}",
        report.backbone,
        report.masked,
        report.overlaid,
        report.pruned_ratio * 100.0,
        report.sec
    );
    if let Some((base_acc, base_bal, mask_acc, mask_bal, fcd_acc, fcd_bal)) = report
        .backbone_accuracy
        .zip(report.backbone_balanced_accuracy)
        .zip(
            report
                .masked_accuracy
                .zip(report.masked_balanced_accuracy)
                .zip(
                    report
                        .overlaid_accuracy
                        .zip(report.overlaid_balanced_accuracy),
                ),
        )
        .map(|((a, b), ((c, d), (e, f)))| (a, b, c, d, e, f))
    {
        println!(
            "=== focused classes: accuracy {:.2}% → mask {:.2}% → FCD {:.2}% ({:+.2} pp) | balanced {:.2}% → mask {:.2}% → FCD {:.2}% ({:+.2} pp)",
            base_acc * 100.0,
            mask_acc * 100.0,
            fcd_acc * 100.0,
            (fcd_acc - base_acc) * 100.0,
            base_bal * 100.0,
            mask_bal * 100.0,
            fcd_bal * 100.0,
            (fcd_bal - base_bal) * 100.0,
        );
    }

    if answer_span.is_some()
        && let Some(((base_acc, mask_acc), fcd_acc)) = report
            .backbone_accuracy
            .zip(report.masked_accuracy)
            .zip(report.overlaid_accuracy)
    {
        println!(
            "=== answer-span token accuracy (held-out, teacher-forced): {:.2}% → mask {:.2}% → FCD {:.2}% ({:+.2} pp)",
            base_acc * 100.0,
            mask_acc * 100.0,
            fcd_acc * 100.0,
            (fcd_acc - base_acc) * 100.0,
        );
    }

    if let Some(path) = archaeology_report {
        let keep_indices: Vec<Vec<usize>> = arts
            .keep
            .iter()
            .map(|layer| {
                layer
                    .iter()
                    .enumerate()
                    .filter_map(|(index, &alive)| alive.then_some(index))
                    .collect()
            })
            .collect();
        let keep_visit_indices: Vec<Vec<usize>> = arts
            .keep_visits
            .iter()
            .map(|layer| {
                layer
                    .iter()
                    .enumerate()
                    .filter_map(|(index, &alive)| alive.then_some(index))
                    .collect()
            })
            .collect();
        let doc = serde_json::json!({
            "schema": "cmf-archaeology-v1",
            "model": model_path,
            "focus_tokens": focus_tokens,
            "hyper": {
                "record_start": record_start,
                "answer_after": answer_after,
                "answer_end": answer_end,
                "steps_a": steps_a,
                "lr_a": lr_a,
                "eval_every": eval_every,
                "target_sparsity": target_sparsity,
                "l1_aggression": l1_aggression,
                "l1_init": l1_init,
                "l1_step": l1_step,
                "tau": tau,
                "mask_init": mask_init,
                "sparsity_penalty": if softplus_l1 { "softplus_logit" } else { "sigmoid_gate" },
                "checkpoint_metric": if checkpoint_accuracy { "hard_balanced_accuracy" } else { "hard_ppl" },
                "checkpoint_min_accuracy": checkpoint_min_accuracy,
                "checkpoint_min_balanced_accuracy": checkpoint_min_balanced_accuracy,
                "checkpoint_raw_priority": checkpoint_raw_priority,
                "ffn_align": ffn_align,
                "uniform_inter": uniform_inter,
                "focused_record_audit": focused_stats.as_ref().map(|stats| serde_json::json!({
                    "files": stats.files,
                    "records_seen": stats.records_seen,
                    "records_scored": stats.records_scored,
                    "tokens_min": stats.tokens_min,
                    "tokens_mean": stats.tokens_total as f64 / stats.records_scored.max(1) as f64,
                    "tokens_max": stats.tokens_max,
                    "padded_records": stats.padded_records,
                    "truncated_records": stats.truncated_records,
                    "truncation_policy": "reject-oversize",
                })),
            },
            "score": {
                "backbone_ppl": report.backbone,
                "masked_ppl": report.masked,
                "backbone_accuracy": report.backbone_accuracy,
                "masked_accuracy": report.masked_accuracy,
                "overlaid_accuracy": report.overlaid_accuracy,
                "backbone_balanced_accuracy": report.backbone_balanced_accuracy,
                "masked_balanced_accuracy": report.masked_balanced_accuracy,
                "overlaid_balanced_accuracy": report.overlaid_balanced_accuracy,
                "pruned_ratio": report.pruned_ratio,
            },
            "selected_step": report.selected_step,
            "checkpoints": arts.checkpoints.iter().map(|checkpoint| serde_json::json!({
                "step": checkpoint.step,
                "l1": checkpoint.l1,
                "ppl": checkpoint.ppl,
                "sparsity": checkpoint.sparsity,
                "accuracy": checkpoint.accuracy,
                "balanced_accuracy": checkpoint.balanced_accuracy,
                "logits": &checkpoint.logits,
            })).collect::<Vec<_>>(),
            "kept_per_layer": &report.kept_per_layer,
            "keep_indices": keep_indices,
            "keep_visit_indices": keep_visit_indices,
            // `logits` is kept for compatibility with the first report
            // revision. New consumers should spell out which trajectory
            // point they need: selected for the shipped hard mask, final
            // for archaeology of the optimizer itself.
            "logits": &arts.logits,
            "selected_logits": &arts.logits,
            "final_logits": &arts.final_logits,
        });
        let bytes = serde_json::to_vec_pretty(&doc)?;
        std::fs::write(path, bytes)
            .with_context(|| format!("writing archaeology report {path}"))?;
        println!("✓ archaeology report {path}");
    }

    if analysis_only {
        println!("analysis complete; specialist write skipped by --analysis-only");
        return Ok(());
    }

    // ── write the standalone defragged specialist ──
    let hidden = model.arch().hidden_size;
    let nl = model.arch().num_layers;
    let orig_inter = model.arch().intermediate_size;
    let mut tensors: Vec<TensorSpec> = Vec::new();
    for t in &model.tensors {
        // FFN tensors are rebuilt below; everything else copies raw.
        // Rebuild only the backbone FFNs. Qwen3.5 can also carry an MTP
        // block under `model.mtp.layers.*`; it is outside the trained mask
        // geometry and must be copied byte-for-byte.
        if t.name.starts_with("model.layers.")
            && (t.name.contains(".mlp.gate_proj.")
                || t.name.contains(".mlp.up_proj.")
                || t.name.contains(".mlp.down_proj."))
        {
            continue;
        }
        // Full-layer FCD: the trained attention projections, head gate and
        // norm gains of those layers are written below from the masters.
        if let Some(rest) = t.name.strip_prefix("model.layers.") {
            let li: Option<usize> = rest.split('.').next().and_then(|s| s.parse().ok());
            if let Some(li) = li
                && arts.attn.get(li).is_some_and(|m| m.is_some())
                && (rest.contains(".self_attn.q_proj.")
                    || rest.contains(".self_attn.k_proj.")
                    || rest.contains(".self_attn.v_proj.")
                    || rest.contains(".self_attn.o_proj.")
                    || rest.contains(".self_attn.g_proj.")
                    || rest.contains(".input_layernorm.")
                    || rest.contains(".post_attention_layernorm."))
            {
                continue;
            }
        }
        if t.name.starts_with("skill.") {
            continue; // a defragged specialist is a standalone file
        }
        tensors.push(TensorSpec {
            name: t.name.clone(),
            dtype: t.dtype,
            shape: t.shape.clone(),
            data: model.tensor_bytes(&t.name)?.to_vec(),
        });
    }
    let deq = |name: &str| -> anyhow::Result<Vec<f32>> {
        let e = model
            .tensors
            .iter()
            .find(|t| t.name == name)
            .context("missing tensor")?;
        let mut out = vec![0f32; e.shape.iter().product()];
        cortiq_core::quant::dequant_tensor(e, model.tensor_bytes(name)?, &mut out)
            .map_err(|e| anyhow::anyhow!(e))?;
        Ok(out)
    };
    // A Looped Transformer's weights serve every pass, so a neuron may
    // be dead in one visit and load-bearing in the other. Physical row
    // removal is only legal for the union — and remapping per-visit
    // bitfields onto compacted indices buys bytes at the cost of a
    // second index space. So for looped models the file keeps its full
    // FFN shape and the sparsity ships as a per-visit task mask the
    // runtime applies each pass (format feature LOOP_MASKS).
    // `--no-defrag` keeps the full FFN shape for every model and ships the
    // mask as a CMF task mask (the format's own DTG-MA record): the file
    // stays the whole model, the runtime zeroes the dead neurons per
    // layer, and the specialist is a mask catalog entry plus the tensors
    // Phase B / soft-fold touched — no physical cut.
    let loops = model.arch().num_loops.max(1);
    let full_shape = loops > 1 || no_defrag;
    let mut max_kept = 0usize;
    for li in 0..nl {
        let alive = &arts.keep[li];
        let kept: Vec<usize> = if full_shape {
            (0..orig_inter).collect()
        } else {
            alive
                .iter()
                .enumerate()
                .filter(|(_, a)| **a)
                .map(|(i, _)| i)
                .collect()
        };
        anyhow::ensure!(!kept.is_empty(), "layer {li}: 0 live neurons");
        max_kept = max_kept.max(kept.len());
        let trained = arts.gate_up[li].is_some();
        let shape_unchanged = is_identity_keep(&kept, orig_inter);
        // Soft-fold changes a layer's down_proj whenever any kept neuron's
        // gain is not exactly 1 — i.e. always; dead neurons keep their
        // column (the mask zeroes them) so the delta against the backbone
        // is the fold alone.
        let folded = soft_fold && loops == 1;
        // Do not turn a frozen layer into a false skill delta.  Even a
        // nominally idempotent q8_2f -> f32 -> q8_2f round-trip can choose
        // slightly different row/column fields, changing all three hashes.
        // When no neuron was physically removed, the exact source payload is
        // already the correct frozen tensor and must be copied byte-for-byte.
        if !trained && shape_unchanged && !folded {
            for suffix in ["gate_proj", "up_proj", "down_proj"] {
                let name = format!("model.layers.{li}.mlp.{suffix}.weight");
                let entry = model
                    .tensors
                    .iter()
                    .find(|tensor| tensor.name == name)
                    .with_context(|| format!("missing tensor {name}"))?;
                tensors.push(TensorSpec {
                    name,
                    dtype: entry.dtype,
                    shape: entry.shape.clone(),
                    data: model.tensor_bytes(&entry.name)?.to_vec(),
                });
            }
            continue;
        }
        let (gate_f, up_f) = match &arts.gate_up[li] {
            Some((g, u)) => (g.clone(), u.clone()),
            None => (
                deq(&format!("model.layers.{li}.mlp.gate_proj.weight"))?,
                deq(&format!("model.layers.{li}.mlp.up_proj.weight"))?,
            ),
        };
        // gather live rows (gate/up) and live columns (down).
        let mut gate_k = Vec::with_capacity(kept.len() * hidden);
        let mut up_k = Vec::with_capacity(kept.len() * hidden);
        for &r in &kept {
            gate_k.extend_from_slice(&gate_f[r * hidden..(r + 1) * hidden]);
            up_k.extend_from_slice(&up_f[r * hidden..(r + 1) * hidden]);
        }
        let down_f = &arts.down[li];
        // Soft-Fold (Patent 2, mode 26): a surviving neuron's learned gain
        // σ(m) rides into its down_proj column — exactly the gate the bake
        // evaluated and Phase B trained against. One mask row per layer on
        // an unlooped stack (looped models keep the runtime task mask).
        // Soft-fold at full shape: a dead neuron's down column is ZEROED, so
        // the file is the exact specialist even when served without its
        // task mask (the mask then only lets the sparse arm skip rows).
        let fold: Vec<f32> = if soft_fold && loops == 1 {
            kept.iter()
                .map(|&c| {
                    if alive[c] {
                        1.0 / (1.0 + (-arts.logits[li][c]).exp())
                    } else {
                        0.0
                    }
                })
                .collect()
        } else {
            vec![1.0; kept.len()]
        };
        let mut down_k = Vec::with_capacity(hidden * kept.len());
        for r in 0..hidden {
            for (&c, &f) in kept.iter().zip(&fold) {
                down_k.push(down_f[r * orig_inter + c] * f);
            }
        }
        let base_dtype = model
            .tensors
            .iter()
            .find(|t| t.name == format!("model.layers.{li}.mlp.gate_proj.weight"))
            .map(|t| t.dtype)
            .context("gate tensor missing")?;
        let q_rowsafe = dtype_to_quant(base_dtype, weight_quant_hint(&model))
            .context("unsupported ffn dtype")?;
        // down's IN dim shrinks: grouped codecs need in % 32 == 0.
        let q_down = if kept.len() % 32 == 0 {
            q_rowsafe
        } else {
            Quant::Q8_2f
        };
        // A freshly TRAINED master carries millions of coordinated, very
        // small FCD corrections. Requantizing to q4 erased a measured 7.9%
        // held-PPL gain, while ordinary q8-row erased a smaller update
        // completely. q8_2f is the compact trained-master codec: its separate
        // row and column fields recover most of the q8->f16 quality gap at
        // essentially the same bytes/weight. Frozen layers retain their own
        // source codec; the real-runtime gate below verifies the written file.
        for (suffix, vals, rows, cols, frozen_q) in [
            ("gate_proj", &gate_k, kept.len(), hidden, q_rowsafe),
            ("up_proj", &up_k, kept.len(), hidden, q_rowsafe),
            ("down_proj", &down_k, hidden, kept.len(), q_down),
        ] {
            if !trained && shape_unchanged && suffix != "down_proj" {
                // Untouched at full shape: the source bytes are the tensor.
                let name = format!("model.layers.{li}.mlp.{suffix}.weight");
                let entry = model
                    .tensors
                    .iter()
                    .find(|tensor| tensor.name == name)
                    .with_context(|| format!("missing tensor {name}"))?;
                tensors.push(TensorSpec {
                    name,
                    dtype: entry.dtype,
                    shape: entry.shape.clone(),
                    data: model.tensor_bytes(&entry.name)?.to_vec(),
                });
                continue;
            }
            let (dtype, data) = if trained {
                encode_trained_fcd(vals, rows, cols)
            } else {
                quantize_2d(frozen_q, vals, rows, cols)
            };
            tensors.push(TensorSpec {
                name: format!("model.layers.{li}.mlp.{suffix}.weight"),
                dtype,
                shape: vec![rows, cols],
                data,
            });
        }
    }
    // Full-layer FCD layers: q/k/v split back out of the fused master,
    // o_proj, the head gate and both norm gains (gains and gate stay f32;
    // the projections take the trained-master codec).
    let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    for (li, m) in arts.attn.iter().enumerate() {
        let Some(m) = m else { continue };
        let p = format!("model.layers.{li}.");
        let shape_of = |name: &str| -> anyhow::Result<Vec<usize>> {
            Ok(model
                .tensors
                .iter()
                .find(|t| t.name == name)
                .with_context(|| format!("missing tensor {name}"))?
                .shape
                .clone())
        };
        let qs = shape_of(&format!("{p}self_attn.q_proj.weight"))?;
        let ks = shape_of(&format!("{p}self_attn.k_proj.weight"))?;
        let vs = shape_of(&format!("{p}self_attn.v_proj.weight"))?;
        let (qrows, krows, vrows) = (qs[0], ks[0], vs[0]);
        anyhow::ensure!(
            m.wqkv.len() == (qrows + krows + vrows) * hidden,
            "layer {li}: fused qkv master has {} values, expected {}",
            m.wqkv.len(),
            (qrows + krows + vrows) * hidden
        );
        let mut off = 0usize;
        for (suffix, rows) in [("q_proj", qrows), ("k_proj", krows), ("v_proj", vrows)] {
            let vals = &m.wqkv[off * hidden..(off + rows) * hidden];
            let (dtype, data) = encode_trained_fcd(vals, rows, hidden);
            tensors.push(TensorSpec {
                name: format!("{p}self_attn.{suffix}.weight"),
                dtype,
                shape: vec![rows, hidden],
                data,
            });
            off += rows;
        }
        let os = shape_of(&format!("{p}self_attn.o_proj.weight"))?;
        let (dtype, data) = encode_trained_fcd(&m.wo, os[0], os[1]);
        tensors.push(TensorSpec {
            name: format!("{p}self_attn.o_proj.weight"),
            dtype,
            shape: os.clone(),
            data,
        });
        if let Some(g) = &m.gproj {
            let gs = shape_of(&format!("{p}self_attn.g_proj.weight"))?;
            tensors.push(TensorSpec {
                name: format!("{p}self_attn.g_proj.weight"),
                dtype: TensorDtype::F32,
                shape: gs,
                data: f32_bytes(g),
            });
        }
        for (suffix, vals) in [("input_layernorm", &m.iln), ("post_attention_layernorm", &m.pln)] {
            tensors.push(TensorSpec {
                name: format!("{p}{suffix}.weight"),
                dtype: TensorDtype::F32,
                shape: vec![vals.len()],
                data: f32_bytes(vals),
            });
        }
    }
    let mut header = model.header.clone();
    header.skills.clear();
    header.arch.intermediate_size = max_kept;
    let mut prov = header
        .provenance
        .take()
        .unwrap_or_else(|| serde_json::json!({}));
    prov["defrag"] = serde_json::json!({
        "recipe": if soft_fold { "skill-bake L1+FCD soft-fold (native)" } else { "skill-bake L1+FCD (native)" },
        "shipped_as": if full_shape { "task-mask" } else { "defrag" },
        "mask_name": mask_name,
        "pre_intermediate": orig_inter,
        "post_intermediate_max": max_kept,
        "kept_per_layer": report.kept_per_layer,
        "pruned_ratio": (report.pruned_ratio * 10000.0).round() / 10000.0,
        "quality": {"metric": "ppl", "backbone": (report.backbone * 1000.0).round() / 1000.0,
                     "masked": (report.masked * 1000.0).round() / 1000.0,
                     "overlaid": (report.overlaid * 1000.0).round() / 1000.0,
                     "held_out_chunks": held_n,
                     "held_out_source": if held_files.is_empty() { "training-prefix" } else { "dedicated-files" },
                     "focus_tokens": focus_tokens,
                     "trained_fcd_dtype": "q8_2f"},
    });
    header.provenance = Some(prov);
    // The per-visit mask, when there is one to ship.
    let ffn_b = orig_inter.div_ceil(8);
    let visit_mask: Option<TaskMask> = full_shape.then(|| {
        let ffn_masks: Vec<Vec<u8>> = arts
            .keep_visits
            .iter()
            .map(|alive| {
                let mut row = vec![0u8; ffn_b];
                for (j, &a) in alive.iter().enumerate() {
                    if a {
                        row[j / 8] |= 1 << (j % 8);
                    }
                }
                row
            })
            .collect();
        TaskMask {
            task_id: 1,
            name: mask_name.to_string(),
            description: Some(if loops > 1 {
                "DTG-MA per-visit mask (loop-aware bake)".to_string()
            } else {
                format!(
                    "DTG-MA task mask (skill bake, {}; serve/run with --task {mask_name})",
                    if soft_fold { "soft-fold gains in down_proj" } else { "hard" }
                )
            }),
            sparsity: report.pruned_ratio as f32,
            // The bake's own held-out verdict rides with the mask: the
            // answer-span token accuracy when one was measured, else the
            // held-out PPL ratio specialist/backbone.
            quality: Some(match report.overlaid_accuracy {
                Some(acc) => cortiq_core::mask::Quality {
                    metric: "heldout_answer_token_acc".into(),
                    value: acc as f32,
                    baseline_dense: report.backbone_accuracy.map(|a| a as f32),
                    n_samples: Some(held_n as u32),
                    dataset_sha256: None,
                },
                None => cortiq_core::mask::Quality {
                    metric: "heldout_ppl_ratio".into(),
                    value: (report.overlaid / report.backbone.max(1e-9)) as f32,
                    baseline_dense: Some(1.0),
                    n_samples: Some(held_n as u32),
                    dataset_sha256: None,
                },
            }),
            ffn_masks,
            // ALL-ONES, not empty: the codec writes a zero row for a
            // missing entry, and a zero head row means "no active
            // heads" — the loader then forces f32 storage for the head
            // path and attention itself is masked away. An FFN-only
            // mask must say so explicitly.
            head_masks: {
                let hb = model.arch().num_attention_heads.div_ceil(8);
                let mut row = vec![0xFFu8; hb];
                let tail = model.arch().num_attention_heads % 8;
                if tail != 0 {
                    row[hb - 1] = (1u8 << tail) - 1;
                }
                vec![row; nl]
            },
            // Per VISIT like the ffn rows: the runtime gates layers
            // by the virtual index, and a short list read as a dead
            // second pass.
            layer_gates: vec![true; nl * loops],
            expert_masks: Vec::new(),
            parent: None,
            has_hot_pack: false,
            priority: MaskPriority::Primary,
        }
    });
    // A soft-folded file is the exact specialist with no mask applied (dead
    // columns are zeroed), so it ships with the mask recorded but NOT the
    // default task: the runtime's masked FFN arm is a host path, and the
    // unmasked file serves on the device at full speed. `--task <name>`
    // still selects the mask (the sparse arm) when wanted.
    let soft_exact = soft_fold && loops == 1;
    let catalog = visit_mask.as_ref().map(|m| MaskCatalog {
        masks: vec![m.clone()],
        default_task: if soft_exact { "general".to_string() } else { mask_name.to_string() },
    });
    let tmp = format!("{output}.tmp");
    CmfModel::write(
        &tmp,
        &header,
        &tensors,
        catalog.as_ref(),
        model.vocab.as_deref(),
    )?;

    if skip_runtime_gate {
        drop(model);
        std::fs::rename(&tmp, output)?;
        println!("runtime gate skipped by --skip-runtime-gate");
        println!("✓ wrote {output}");
        return Ok(());
    }

    // ── end-to-end gate: held-out PPL through the REAL runtime ──
    let held_ids: Vec<&Vec<u32>> = chunks[..held.min(chunks.len())].iter().collect();
    let runtime_ppl = |path: &str, mask: Option<&TaskMask>| -> anyhow::Result<f64> {
        let m = Arc::new(CmfModel::open(path)?);
        let mut p =
            Pipeline::from_model(&m, SamplerConfig::default()).map_err(|e| anyhow::anyhow!(e))?;
        let mut nll = 0f64;
        let mut n = 0usize;
        for c in &held_ids {
            let (l, k) = p
                .nll_ids_masked(c, 0, mask)
                .map_err(|e| anyhow::anyhow!(e))?;
            nll += l;
            n += k;
        }
        Ok((nll / n.max(1) as f64).exp())
    };
    // The bake's device residency (f32 weights, planes) and the runtime's
    // do not fit one card together — hand the VRAM back first.
    cortiq_engine::gpu::bake_release();
    let rt_base = runtime_ppl(model_path, None)?;
    // Masked scoring rides the batched sweep since the masked-inference
    // fast path (activation zeroing inside the fused arms) — the
    // specialist is scored the way it is meant to be served: mask active,
    // quantized storage untouched, batched speed.
    let rt_spec = runtime_ppl(&tmp, if soft_exact { None } else { visit_mask.as_ref() })?;
    println!(
        "runtime gate (held-out, real engine): backbone {rt_base:.3} → specialist {rt_spec:.3} ({:+.1}%)",
        (rt_spec / rt_base - 1.0) * 100.0
    );
    drop(model);
    std::fs::rename(&tmp, output)?;
    println!("✓ wrote {output}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The exact q8_2f fold: every column of the folded matrix is its gain times the column before, to the f16
    /// rounding of the column field, the codes and row scales untouched; a closed column is zero.
    #[test]
    fn tp_fold_scales_the_row_ladders() {
        use cortiq_core::quant::{dequant_q2tp, dequant_q4tp};
        let (rows, cols) = (12usize, 64usize);
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let vals: Vec<f32> = (0..rows * cols).map(|i| next() * 0.02 * (1.0 + (i / cols) as f32 * 0.4)).collect();
        let gains: Vec<f32> = (0..rows).map(|r| if r == 5 { 0.0 } else { 0.03 + 0.085 * r as f32 }).collect();
        for two_bit in [false, true] {
            let bytes = if two_bit { crate::convert::encode_q2tp(&vals, rows, cols) } else { crate::convert::encode_q4tp(&vals, rows, cols) };
            let folded = fold_tp_rows(&bytes, rows, cols, &gains, two_bit).unwrap();
            assert_eq!(folded.len(), bytes.len());
            let (mut before, mut after) = (vec![0f32; rows * cols], vec![0f32; rows * cols]);
            if two_bit {
                dequant_q2tp(&bytes, rows, cols, &mut before);
                dequant_q2tp(&folded, rows, cols, &mut after);
            } else {
                dequant_q4tp(&bytes, rows, cols, &mut before);
                dequant_q4tp(&folded, rows, cols, &mut after);
            }
            assert!(before.iter().any(|v| *v != 0.0));
            for r in 0..rows {
                for j in 0..cols {
                    let (want, got) = (before[r * cols + j] * gains[r], after[r * cols + j]);
                    if r == 5 {
                        assert_eq!(got, 0.0, "two_bit {two_bit}: closed row {r} column {j}");
                    } else {
                        assert!((got - want).abs() <= want.abs() * 4e-3 + 1e-12, "two_bit {two_bit}: row {r} column {j}: {got} against {want}");
                    }
                }
            }
            assert!(fold_tp_rows(&bytes, rows, cols, &gains[1..], two_bit).is_err());
        }
    }

    #[test]
    fn q8_2f_fold_scales_the_column_field() {
        use cortiq_core::quant::{dequant_q8_2f, encode_q8_2f};
        let (rows, cols) = (24usize, 16usize);
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let vals: Vec<f32> = (0..rows * cols).map(|i| next() * (1.0 + (i % cols) as f32 * 0.3)).collect();
        let bytes = encode_q8_2f(&vals, rows, cols);
        let gains: Vec<f32> = (0..cols).map(|j| if j == 3 { 0.0 } else { 0.05 + 0.06 * j as f32 }).collect();
        let folded = fold_q8_2f_columns(&bytes, rows, cols, &gains).unwrap();
        assert_eq!(folded.len(), bytes.len());
        // the row scales are the same bytes; the codes too, outside the closed column
        assert_eq!(folded[rows * cols..rows * cols + 2 * rows], bytes[rows * cols..rows * cols + 2 * rows]);
        let (mut before, mut after) = (vec![0f32; rows * cols], vec![0f32; rows * cols]);
        dequant_q8_2f(&bytes, rows, cols, &mut before);
        dequant_q8_2f(&folded, rows, cols, &mut after);
        for r in 0..rows {
            for j in 0..cols {
                let (want, got) = (before[r * cols + j] * gains[j], after[r * cols + j]);
                if j == 3 {
                    assert_eq!(got, 0.0);
                } else {
                    assert_eq!(folded[r * cols + j], bytes[r * cols + j]);
                    assert!((got - want).abs() <= want.abs() * 1e-3 + 1e-9, "row {r} column {j}: {got} against {want}");
                }
            }
        }
        assert!(fold_q8_2f_columns(&bytes, rows, cols, &gains[1..]).is_err());
    }

    #[test]
    fn layers_specs() {
        assert_eq!(parse_layers("all", 4).unwrap(), vec![0, 1, 2, 3]);
        assert_eq!(parse_layers("1-2", 4).unwrap(), vec![1, 2]);
        assert_eq!(parse_layers("0,3", 4).unwrap(), vec![0, 3]);
        assert!(parse_layers("2-9", 4).is_err());
        assert!(parse_layers("9", 4).is_err());
        assert!(parse_layers("", 4).is_err());
    }

    #[test]
    fn families_parse() {
        assert!(Families::parse("ffn").is_ok());
        assert!(Families::parse("attn").is_ok());
        assert!(Families::parse("all").is_ok());
        assert!(Families::parse("norms").is_err());
        assert_eq!(Families::Ffn.suffixes().len(), 3);
        assert_eq!(Families::All.suffixes().len(), 7);
    }

    #[test]
    fn routing_prompts_accept_multiline_jsonl() {
        let path = std::env::temp_dir().join(format!(
            "cortiq-skill-prompts-{}-{}.jsonl",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        std::fs::write(
            &path,
            "{\"prompt\":\"line 1\\nline 2\"}\n\"plain json string\"\n",
        )
        .unwrap();
        let prompts = load_prompts(path.to_str().unwrap()).unwrap();
        let _ = std::fs::remove_file(path);
        assert_eq!(prompts, vec!["line 1\nline 2", "plain json string"]);
    }

    #[test]
    fn focused_chat_corpus_is_split_on_examples_not_arbitrary_token_windows() {
        let text = concat!(
            "prefix that is not a record\n",
            "<|im_start|>system\na<|im_end|>\n<|im_start|>assistant\nUP<|im_end|>\n",
            "<|im_start|>system\nb<|im_end|>\n<|im_start|>assistant\nDOWN<|im_end|>\n",
        );
        let ranges = chat_record_ranges(text, "<|im_start|>system");
        assert_eq!(ranges.len(), 2);
        assert!(text[ranges[0].clone()].starts_with("<|im_start|>system\na"));
        assert!(text[ranges[0].clone()].contains("assistant\nUP"));
        assert!(!text[ranges[0].clone()].contains("assistant\nDOWN"));
        assert!(text[ranges[1].clone()].contains("assistant\nDOWN"));
    }

    #[test]
    fn q4tp_backbone_codec_is_preserved_by_skills() {
        assert!(matches!(
            dtype_to_quant(TensorDtype::Q4TiledP, None),
            Some(Quant::Q4TiledP)
        ));
    }

    #[test]
    fn trained_fcd_uses_two_field_q8_not_row_q8() {
        let (rows, cols) = (8usize, 64usize);
        let vals: Vec<f32> = (0..rows * cols)
            .map(|i| (i as f32 * 0.031).sin() * 0.05)
            .collect();
        let (dtype, bytes) = encode_trained_fcd(&vals, rows, cols);
        assert_eq!(dtype, TensorDtype::Q8_2f);
        assert_eq!(bytes.len(), rows * cols + rows * 2 + cols * 2);
    }

    #[test]
    fn only_an_exact_identity_keep_can_copy_frozen_ffn_bytes() {
        assert!(is_identity_keep(&[0, 1, 2, 3], 4));
        assert!(!is_identity_keep(&[0, 1, 3], 4));
        assert!(!is_identity_keep(&[0, 2, 1, 3], 4));
    }

    #[test]
    fn every_skill_compatible_codec_round_trips_to_an_encoder() {
        let cases = [
            (TensorDtype::Q8Row, None, Quant::Q8Row),
            (TensorDtype::Q8_2f, None, Quant::Q8_2f),
            (TensorDtype::Q4Block, None, Quant::Q4Block),
            (TensorDtype::Q4Tiled, None, Quant::Q4Tiled),
            (TensorDtype::Q4TiledP, None, Quant::Q4TiledP),
            (TensorDtype::Q2TiledP, None, Quant::Q2TiledP),
            (TensorDtype::VbitRo, None, Quant::Vbit),
            (TensorDtype::Q1, None, Quant::Q1),
            (TensorDtype::Q1, Some("q1p"), Quant::Q1p),
            (TensorDtype::Q1G, None, Quant::Q1),
            (TensorDtype::Q1S, None, Quant::Q1s),
            (TensorDtype::Q1T, None, Quant::Q1t),
            (TensorDtype::F16, None, Quant::F16),
        ];
        for (dtype, hint, expected) in cases {
            assert_eq!(dtype_to_quant(dtype, hint), Some(expected), "{dtype:?}");
        }
    }

    #[test]
    fn every_skill_codec_encodes_and_dequantizes_finite_weights() {
        use cortiq_core::quant::dequant_tensor;

        let (rows, cols) = (4usize, 64usize);
        let vals: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32 * 0.173).sin() + (i as f32 * 0.037).cos()) * 0.2)
            .collect();
        let cases = [
            (Quant::Q8Row, TensorDtype::Q8Row),
            (Quant::Q8_2f, TensorDtype::Q8_2f),
            (Quant::Q4Block, TensorDtype::Q4Block),
            (Quant::Q4Tiled, TensorDtype::Q4Tiled),
            (Quant::Q4TiledP, TensorDtype::Q4TiledP),
            (Quant::Q2TiledP, TensorDtype::Q2TiledP),
            (Quant::Vbit, TensorDtype::VbitRo),
            (Quant::Q1, TensorDtype::Q1),
            (Quant::Q1p, TensorDtype::Q1),
            (Quant::Q1s, TensorDtype::Q1S),
            (Quant::Q1t, TensorDtype::Q1T),
            (Quant::F16, TensorDtype::F16),
        ];

        for (quant, expected_dtype) in cases {
            let (dtype, data) = quantize_2d(quant, &vals, rows, cols);
            assert_eq!(dtype, expected_dtype, "{quant:?}");
            assert!(!data.is_empty(), "{quant:?}");
            let entry = TensorEntry {
                name: format!("codec.{quant:?}"),
                dtype,
                shape: vec![rows, cols],
                off: 0,
                nbytes: data.len() as u64,
                shard: 0,
                hash: 0,
            };
            let mut restored = vec![0.0f32; vals.len()];
            dequant_tensor(&entry, &data, &mut restored).unwrap();
            assert!(restored.iter().all(|v| v.is_finite()), "{quant:?}");
            assert!(restored.iter().any(|v| *v != 0.0), "{quant:?}");
        }
    }
}
