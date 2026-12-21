//! `cortiq lookup-topics`: ready answers for QUESTIONS in any wording. One
//! keyless `lookup` record (spec §9.5.2) per topic and language, each with
//! its own topology (spec §9.4: the mean and the principal rows of the frozen
//! φ of its example questions), and contrast classes beside them: messages
//! that only look alike and belong to the model itself. The router chooses by
//! the smallest reconstruction error, the chosen record answers with its
//! card word for word. Everything goes into a copy of the base in one tail
//! append: the weights, the other skills and their topologies do not move.

use crate::knowledge::{phi_backend_label, sha256_hex};
use crate::lookup::{PHI_PARITY_TOL, fit_phis, runtime_parity_check, system_phi};
use anyhow::Context;
use cortiq_core::knowledge::{
    BACKBONE_CLASS_ID,
    KEY_NORM, LineageEvent, LookupInfo, SkillBound, hex64, lookup_state_effect, lookup_tensors,
    normalize_key, normalized_key_hash, skill_kind,
};
use cortiq_core::{CmfHeader, CmfModel, SelectionDescriptor, SkillRecord, TensorSpec};
use cortiq_engine::router::{self, RouteOptions};
use cortiq_engine::{Pipeline, SamplerConfig};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

pub struct TopicsArgs<'a> {
    pub base: &'a str,
    /// `{"topic": {"lang": "answer"}}`.
    pub cards: &'a str,
    /// JSONL `{"prompt", "lang", "topic"}`, with `"system"` for a message behind
    /// a system turn; a topic without a card is contrast.
    pub prompts: &'a str,
    /// Record ids are `{prefix}_{topic}_{lang}`.
    pub prefix: &'a str,
    pub out: &'a str,
    pub rank: usize,
    pub contrast_rank: usize,
    pub target_fpr: f32,
    /// The topic of messages whose system text gives the model another part.
    pub roles: Option<&'a str>,
    /// Raw φ of `prompts` computed elsewhere.
    pub phi: Option<&'a str>,
    /// The route-eval summary measured on a trial file of the same build.
    pub gate: Option<&'a str>,
}

/// Every `HOLD_EVERY`-th question of a class is kept out of the fit the
/// calibration is measured on.
const HOLD_EVERY: usize = 10;

struct Row {
    prompt: String,
    lang: String,
    topic: String,
    system: Option<String>,
}

struct Class {
    id: String,
    topic: String,
    lang: String,
    /// `None` = the contrast class: it has no answer, its messages stay with the model.
    card: Option<String>,
    rows: Vec<usize>,
}

fn read_classes(a: &TopicsArgs<'_>, cards: &str, rows: &[Row]) -> anyhow::Result<Vec<Class>> {
    let cards: BTreeMap<String, BTreeMap<String, String>> =
        serde_json::from_str(cards).with_context(|| format!("{}: expected {{\"topic\": {{\"lang\": \"answer\"}}}}", a.cards))?;
    let mut by_class: BTreeMap<(&str, &str), Vec<usize>> = BTreeMap::new();
    for (i, r) in rows.iter().enumerate() {
        by_class.entry((&r.topic, &r.lang)).or_default().push(i);
    }
    let mut out = Vec::new();
    for (topic, by_lang) in &cards {
        for (lang, text) in by_lang {
            anyhow::ensure!(!text.trim().is_empty(), "{}: '{topic}' / '{lang}' is empty", a.cards);
            out.push(Class {
                id: format!("{}_{topic}_{lang}", a.prefix),
                topic: topic.clone(),
                lang: lang.clone(),
                card: Some(text.clone()),
                rows: by_class.remove(&(topic.as_str(), lang.as_str())).unwrap_or_default(),
            });
        }
    }
    // What is left has no answer: the contrast, one class per topic and language.
    for ((topic, lang), rows) in by_class {
        anyhow::ensure!(!cards.contains_key(topic), "{}: topic '{topic}' has messages in '{lang}' and no card in it", a.prompts);
        out.push(Class { id: format!("{}_{topic}_{lang}", a.prefix), topic: topic.into(), lang: lang.into(), card: None, rows });
    }
    for c in &out {
        anyhow::ensure!(
            c.rows.len() >= 2 * HOLD_EVERY,
            "{}: {} messages for topic '{}' in '{}' — at least {}",
            a.prompts,
            c.rows.len(),
            c.topic,
            c.lang,
            2 * HOLD_EVERY
        );
    }
    Ok(out)
}

fn read_rows(path: &str) -> anyhow::Result<(Vec<Row>, String)> {
    let bytes = std::fs::read(path).with_context(|| path.to_string())?;
    let text = std::str::from_utf8(&bytes).with_context(|| format!("{path}: not UTF-8"))?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let v: Value = serde_json::from_str(line).with_context(|| format!("{path}:{}", i + 1))?;
        let s = |k: &str| {
            v[k].as_str().filter(|s| !s.trim().is_empty()).map(str::to_string)
                .ok_or_else(|| anyhow::anyhow!("{path}:{}: no \"{k}\"", i + 1))
        };
        let system = v["system"].as_str().filter(|s| !s.trim().is_empty()).map(str::to_string);
        out.push(Row { prompt: s("prompt")?, lang: s("lang")?, topic: s("topic")?, system });
    }
    Ok((out, sha256_hex(&bytes)))
}

/// Where the file's other classes send their own held-out messages: the
/// share kept by the class before and after, and the decisions that changed.
fn neighbours(before: &CmfHeader, after: &CmfHeader, contrast: &[String]) -> Vec<Value> {
    let opts = RouteOptions { include_quarantine: true };
    let (read_before, read_after) = (router::Topologies::new(before), router::Topologies::new(after));
    let target = |t: &router::Topologies, h: &CmfHeader, phi: &[f32]| -> String {
        let d = t.route(h, phi, opts);
        match d.skill() {
            Some(id) if !contrast.iter().any(|c| c == id) => id.to_string(),
            _ => BACKBONE_CLASS_ID.to_string(),
        }
    };
    let h = before.arch.hidden_size;
    let mut classes: Vec<(&str, &SelectionDescriptor)> = Vec::new();
    if let Some(r) = &before.router {
        classes.push((BACKBONE_CLASS_ID, &r.base));
    }
    for s in router::calibration_classes(before) {
        classes.extend(s.selection.as_ref().map(|d| (s.id.as_str(), d)));
    }
    classes
        .into_iter()
        .filter_map(|(id, d)| {
            let hold = router::decode_f16(d.holdout.as_ref()?)?;
            let (mut n, mut was, mut is, mut changed) = (0usize, 0usize, 0usize, BTreeMap::<String, usize>::new());
            for phi in hold.chunks_exact(h) {
                let (a, b) = (target(&read_before, before, phi), target(&read_after, after, phi));
                n += 1;
                was += usize::from(a == id);
                is += usize::from(b == id);
                if a != b {
                    *changed.entry(format!("{a} → {b}")).or_default() += 1;
                }
            }
            Some(json!({"class": id, "held_out": n, "kept_before": was, "kept_after": is, "changed": changed}))
        })
        .collect()
}

pub fn cmd_lookup_topics(a: TopicsArgs<'_>) -> anyhow::Result<()> {
    anyhow::ensure!(a.rank >= 1 && a.contrast_rank >= 1, "--rank and --contrast-rank must be ≥ 1");
    anyhow::ensure!((0.0..1.0).contains(&a.target_fpr), "--target-fpr must be in [0, 1)");
    anyhow::ensure!(!Path::new(a.out).exists(), "--out {} exists", a.out);
    let cards_text = std::fs::read_to_string(a.cards).with_context(|| a.cards.to_string())?;
    let (rows, rows_sha) = read_rows(a.prompts)?;
    let classes = read_classes(&a, &cards_text, &rows)?;
    if let Some(t) = a.roles {
        anyhow::ensure!(
            classes.iter().any(|c| c.topic == t && c.card.is_none()),
            "{}: no messages for --roles {t}, or it has a card",
            a.prompts
        );
        // A ready answer is then chosen on the question alone, so it is fitted on that.
        let behind = classes.iter().find(|c| c.card.is_some() && c.rows.iter().any(|&i| rows[i].system.is_some()));
        anyhow::ensure!(
            behind.is_none(),
            "{}: '{}' has messages behind a system text; with --roles they belong to a topic without a card",
            a.prompts,
            behind.map_or("", |c| c.id.as_str())
        );
    }
    let contrast: Vec<String> = classes.iter().filter(|c| c.card.is_none()).map(|c| c.id.clone()).collect();

    let model = Arc::new(CmfModel::open(a.base).with_context(|| a.base.to_string())?);
    let genome = model.header.genome.clone().ok_or_else(|| anyhow::anyhow!("{}: not a sealed genome", a.base))?;
    let spec = match &model.header.router {
        Some(r) if r.phi.pool != cortiq_core::knowledge::phi_pool::KEY_SPAN => r.phi.clone(),
        _ => anyhow::bail!("{}: needs router policy v2 on the whole message (cortiq route-fit)", a.base),
    };
    for c in &classes {
        anyhow::ensure!(!model.header.skills.iter().any(|s| s.id == c.id), "{}: record '{}' exists", a.base, c.id);
    }

    // φ of every message by the runtime, or from a file (replayed below).
    anyhow::ensure!(
        spec.system.is_some() || rows.iter().all(|r| r.system.is_none()),
        "{}: messages behind a system turn, and the router of {} does not read one",
        a.prompts,
        a.base
    );
    let mut probe = Pipeline::from_model(&model, SamplerConfig::default())?;
    let phi: Vec<Vec<f32>> = match a.phi {
        Some(_) => {
            let mut prompts: Vec<String> = rows.iter().map(|r| r.prompt.clone()).collect();
            fit_phis(&model, &mut probe, &spec, &mut prompts, a.phi, "topics")?
        }
        None => rows.iter().map(|r| system_phi(&mut probe, &spec, r.system.as_deref(), &r.prompt)).collect(),
    };
    drop(probe);

    let descriptor = |c: &Class, held: bool| -> anyhow::Result<SelectionDescriptor> {
        let pick = |hold: bool| -> Vec<Vec<f32>> {
            let part = |k: usize| held && k % HOLD_EVERY == HOLD_EVERY - 1;
            c.rows.iter().enumerate().filter(|(k, _)| part(*k) == hold).map(|(_, &i)| phi[i].clone()).collect()
        };
        let rank = if c.card.is_some() { a.rank } else { a.contrast_rank };
        router::fit_descriptor_parts(&pick(false), &pick(true), spec.layer, rank)
            .ok_or_else(|| anyhow::anyhow!("'{}' does not fit", c.id))
    };
    // One fit is one core's work and the classes are independent.
    let fit_all = |held: bool| -> anyhow::Result<Vec<SelectionDescriptor>> {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get()).min(classes.len());
        let mut done: Vec<(usize, anyhow::Result<SelectionDescriptor>)> = std::thread::scope(|s| {
            let work = || {
                let mut mine = Vec::new();
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(c) = classes.get(i) else { return mine };
                    mine.push((i, descriptor(c, held)));
                }
            };
            let threads: Vec<_> = (0..workers).map(|_| s.spawn(work)).collect();
            threads.into_iter().flat_map(|t| t.join().expect("a fit does not panic")).collect()
        });
        done.sort_by_key(|d| d.0);
        done.into_iter().map(|d| d.1).collect()
    };
    let record = |c: &Class, selection: SelectionDescriptor| SkillRecord {
        id: c.id.clone(),
        name: Some(match &c.card {
            Some(_) => format!("{} / {} ({})", a.prefix, c.topic, c.lang),
            None => format!("{} / {}, no answer ({})", a.prefix, c.topic, c.lang),
        }),
        kind: Some(skill_kind::LOOKUP.into()),
        lookup: Some(LookupInfo {
            entries: 1,
            keys: 1,
            key_norm: KEY_NORM.into(),
            langs: vec![c.lang.clone()],
            fields: Vec::new(),
            policy: None,
            route_margin: None,
            min_key_share: None,
            keyless: Some(true),
        }),
        bound: Some(SkillBound {
            genome_id: genome.id.clone(),
            generation: genome.generation,
            master_trunk_hash: genome.master_trunk_hash.clone(),
        }),
        state_effect: Some(lookup_state_effect()),
        selection: Some(selection),
        status: Some("quarantine".into()),
        origin: Some(json!({
            "trigger": "user_corpus",
            "dataset_sha256": [rows_sha, sha256_hex(cards_text.as_bytes())],
            "messages": c.rows.len(),
            "topic": c.topic,
            "contrast": c.card.is_none(),
            "builder": "cortiq lookup-topics",
        })),
        ..Default::default()
    };

    // The calibration is measured on questions kept out of the fit; the
    // topologies then take every question at the same temperature and θ.
    let mut trial = model.header.clone();
    trial.skills.extend(classes.iter().zip(fit_all(true)?).map(|(c, d)| record(c, d)));
    let (cal, mut measured) = router::calibrate_v2(&trial, a.target_fpr).map_err(|e| anyhow::anyhow!("{e}"))?;
    drop(trial);
    let records: Vec<SkillRecord> = classes.iter().zip(fit_all(false)?).map(|(c, d)| record(c, d)).collect();
    let mut header = model.header.clone();
    header.skills.extend(records.iter().cloned());
    let hash = hex64(router::skills_hash(&header));
    measured["in_sha256"] = json!(rows_sha);
    measured["fitter"] = json!("cortiq lookup-topics");
    measured["held_out"] = json!(format!("one question in {HOLD_EVERY}; the stored topologies are refitted on all"));
    measured["phi_backend"] = json!(phi_backend_label());
    if let Some(r) = header.router.as_mut() {
        r.skills_hash = hash.clone();
        r.measured = Some(measured.clone());
        r.system_roles.extend(classes.iter().filter(|c| a.roles == Some(c.topic.as_str())).map(|c| c.id.clone()));
    }
    header.routing = Some(cal.clone());
    // One message of every class, and one behind a system turn where it has any.
    let cases: Vec<(Option<&str>, &str, &[f32])> = classes
        .iter()
        .flat_map(|c| {
            let with = c.rows.iter().find(|&&i| rows[i].system.is_some());
            let plain = c.rows.iter().find(|&&i| rows[i].system.is_none());
            plain.into_iter().chain(with)
        })
        .map(|&i| (rows[i].system.as_deref(), rows[i].prompt.as_str(), phi[i].as_slice()))
        .collect();
    let runtime_check = runtime_parity_check(&model, &header, &cases, PHI_PARITY_TOL)?;
    let beside = neighbours(&model.header, &header, &contrast);

    // A gate measured on a trial file of this very build opens the records
    // at once; without it they wait in quarantine, like any fresh record.
    let gate: Option<Value> = match a.gate {
        None => None,
        Some(path) => {
            let g: Value = serde_json::from_str(&std::fs::read_to_string(path).with_context(|| path.to_string())?)?;
            anyhow::ensure!(g["status"] == "measured", "{path}: not a measured gate (cortiq route-eval)");
            anyhow::ensure!(g["gate"]["pass"] == true, "{path}: the gate did not pass: {}", g["gate"]);
            anyhow::ensure!(
                g["skills_hash"] == hash.as_str(),
                "{path}: measured on skills_hash {}, this build has {hash} — measure a trial file of this build",
                g["skills_hash"]
            );
            Some(g)
        }
    };
    let before: Vec<String> = model
        .header
        .skills
        .iter()
        .filter(|s| s.is_v2() && s.status.as_deref() == Some("active"))
        .map(|s| s.id.clone())
        .collect();
    let trunk = model.trunk_hash();
    drop(model);

    let tensors: Vec<Vec<TensorSpec>> = classes
        .iter()
        .zip(&records)
        .map(|(c, r)| {
            let key = normalize_key(&format!("{} {} {}", a.prefix, c.topic, c.lang));
            let slot = json!({"card": c.card.as_deref().unwrap_or(""), "fields": {}}).to_string();
            lookup_tensors(&c.id, r.lookup.as_ref().expect("set above"), &[(normalized_key_hash(&key), 0)], &[&slot])
                .map_err(|e| anyhow::anyhow!("{e}"))
        })
        .collect::<anyhow::Result<_>>()?;
    let event = LineageEvent::now(
        0,
        "skill_committed",
        json!({
            "kind": skill_kind::LOOKUP,
            "records": classes.iter().map(|c| &c.id).collect::<Vec<_>>(),
            "dataset_sha256": rows_sha,
            "skills_hash": hash,
            "gated": gate.is_some(),
            "builder": "cortiq lookup-topics",
        }),
    );
    let tmp = format!("{}.{}.tmp", a.out, std::process::id());
    let written = (|| -> anyhow::Result<()> {
        std::fs::copy(a.base, &tmp).with_context(|| format!("copy {} → {tmp}", a.base))?;
        let (router_new, skills_gate) = (header.router.clone(), gate.clone());
        let given = records.into_iter().zip(tensors.iter().map(Vec::as_slice)).collect();
        CmfModel::append_skills(
            &tmp,
            given,
            |h| {
                h.router = router_new;
                h.routing = Some(cal.clone());
                // The skills beside the new records answer to a new decision
                // surface: the same gate covers them, or they wait for one.
                for s in h.skills.iter_mut() {
                    let new = classes.iter().find(|c| c.id == s.id);
                    if new.is_none() && !before.contains(&s.id) {
                        continue;
                    }
                    match &skills_gate {
                        Some(g) if new.is_none_or(|c| c.card.is_some()) => {
                            s.gate = Some(g.clone());
                            s.status = Some("active".into());
                        }
                        Some(_) => {}
                        None if new.is_none() => s.status = Some("stale_regate".into()),
                        None => {}
                    }
                }
            },
            Some(event),
        )
        .map_err(|e| anyhow::anyhow!("{e}"))?;
        let after = CmfModel::open(&tmp)?;
        anyhow::ensure!(after.trunk_hash() == trunk, "the trunk hash changed — this must not happen");
        anyhow::ensure!(hex64(router::skills_hash(&after.header)) == hash, "the written topologies hash differently");
        drop(after);
        std::fs::rename(&tmp, a.out).with_context(|| a.out.to_string())
    })();
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.context("lookup-topics"));
    }
    let report = json!({
        "file": a.out,
        "records": classes.iter().map(|c| json!({"id": c.id, "messages": c.rows.len(), "contrast": c.card.is_none()})).collect::<Vec<_>>(),
        "temperature": cal.temperature,
        "novelty_theta": cal.novelty_theta,
        "calibration": measured,
        "beside": beside,
        "runtime_check": runtime_check,
        "skills_hash": hash,
        "status": if gate.is_some() { "active" } else { "quarantine" },
        "trunk_hash": hex64(trunk),
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
