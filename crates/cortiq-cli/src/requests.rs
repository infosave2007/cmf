//! `cortiq request-kinds`: what a request to a skill asks for, read by the
//! engine and kept in the file ([`RequestKinds`], spec §9.4). One isolated
//! topology per kind from example phrases (the mean and the principal rows of
//! their frozen φ), no gradient anywhere. The margin a kind that asks for a
//! change must win by is measured on phrases kept out of the fit. The weights
//! and the router's own topologies do not move: only the header changes, in a
//! copy of the base.

use crate::knowledge::{phi_backend_label, sha256_hex};
use anyhow::Context;
use cortiq_core::knowledge::{LineageEvent, RequestKinds, hex64, phi_pool};
use cortiq_core::{CmfModel, SelectionDescriptor};
use cortiq_engine::router::{self, RequestKind};
use cortiq_engine::{Pipeline, SamplerConfig};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

pub struct KindsArgs<'a> {
    pub base: &'a str,
    pub skill: &'a str,
    /// JSONL `{"prompt", "kind"}`; a row with `"fit_only": true` goes into
    /// every fit and is never measured (made-up variants of a phrase).
    pub phrases: &'a str,
    pub grants: Vec<String>,
    pub rank: usize,
    /// Share of held-out phrases that ask for no change and may still be read as asking for one.
    pub target: f32,
    pub admit: Option<f32>,
    pub out: &'a str,
}

/// Every phrase is measured once by topologies that never saw it.
const FOLDS: usize = 5;

struct Phrase {
    text: String,
    kind: Option<String>,
    fit_only: bool,
}

fn read_phrases(path: &str) -> anyhow::Result<(Vec<Phrase>, String)> {
    let bytes = std::fs::read(path).with_context(|| path.to_string())?;
    let mut out = Vec::new();
    for (i, line) in std::str::from_utf8(&bytes)?.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let v: Value = serde_json::from_str(line).with_context(|| format!("{path}:{}", i + 1))?;
        let prompt = v["prompt"].as_str().filter(|s| !s.trim().is_empty());
        let prompt = prompt.ok_or_else(|| anyhow::anyhow!("{path}:{}: no \"prompt\"", i + 1))?;
        let kind = v["kind"].as_str().map(str::to_string);
        out.push(Phrase { text: prompt.to_string(), kind, fit_only: v["fit_only"] == true });
    }
    Ok((out, sha256_hex(&bytes)))
}

/// φ of one message as [`router::request_kind`] computes it.
fn phi_of(p: &mut Pipeline, model: &CmfModel, text: &str) -> Vec<f32> {
    let spec = &model.header.router.as_ref().expect("checked").phi;
    let (ids, span) = router::phi_span_ids(spec, &p.tokenizer.encode_plain(text));
    p.probe_phi_span(&ids, spec.layer, span)
}

/// `n` independent jobs over the machine's cores, the results in order.
fn each<T: Send>(n: usize, job: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let workers = std::thread::available_parallelism().map_or(1, |c| c.get()).min(n).max(1);
    let mut done: Vec<(usize, T)> = std::thread::scope(|s| {
        let work = || {
            let mut mine = Vec::new();
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n {
                    return mine;
                }
                mine.push((i, job(i)));
            }
        };
        let threads: Vec<_> = (0..workers).map(|_| s.spawn(work)).collect();
        threads.into_iter().flat_map(|t| t.join().expect("a job does not panic")).collect()
    });
    done.sort_by_key(|d| d.0);
    done.into_iter().map(|d| d.1).collect()
}

pub fn cmd_request_kinds(a: KindsArgs<'_>) -> anyhow::Result<()> {
    anyhow::ensure!(a.rank >= 1 && (0.0..1.0).contains(&a.target), "--rank must be ≥ 1, --target in [0, 1)");
    anyhow::ensure!(!Path::new(a.out).exists(), "--out {} exists", a.out);
    let (rows, sha) = read_phrases(a.phrases)?;
    let model = Arc::new(CmfModel::open(a.base).with_context(|| a.base.to_string())?);
    let spec = match &model.header.router {
        Some(r) if r.phi.pool == phi_pool::SPAN_MEAN => r.phi.clone(),
        _ => anyhow::bail!("{}: needs router policy v2 on the whole message (cortiq route-fit)", a.base),
    };
    anyhow::ensure!(model.header.skills.iter().any(|s| s.id == a.skill), "{}: no skill '{}'", a.base, a.skill);
    // Per kind: the phrases that are measured, and those that only help to fit.
    let (mut kinds, mut extra): (BTreeMap<String, Vec<usize>>, BTreeMap<String, Vec<usize>>) = Default::default();
    for (i, r) in rows.iter().enumerate() {
        let k = r.kind.as_ref().ok_or_else(|| anyhow::anyhow!("{}: a phrase without \"kind\"", a.phrases))?;
        kinds.entry(k.clone()).or_default();
        if r.fit_only { &mut extra } else { &mut kinds }.entry(k.clone()).or_default().push(i);
    }
    let few = kinds.iter().find(|(_, v)| v.len() < 2 * FOLDS);
    anyhow::ensure!(few.is_none(), "{}: {} phrases of '{}'", a.phrases, few.map_or(0, |f| f.1.len()), few.map_or("", |f| f.0));
    for g in &a.grants {
        anyhow::ensure!(kinds.contains_key(g), "--grants {g}: no such kind in {}", a.phrases);
    }

    let mut probe = Pipeline::from_model(&model, SamplerConfig::default())?;
    let phi: Vec<Vec<f32>> = rows.iter().map(|r| phi_of(&mut probe, &model, &r.text)).collect();
    drop(probe);
    let names: Vec<&String> = kinds.keys().collect();
    // The phrases of a kind take turns in the folds, so each fold sees every kind.
    let fit = |kind: usize, out: Option<usize>| -> anyhow::Result<SelectionDescriptor> {
        let train: Vec<Vec<f32>> = kinds[names[kind]]
            .iter()
            .enumerate()
            .filter(|(k, _)| out != Some(k % FOLDS))
            .map(|(_, i)| i)
            .chain(extra.get(names[kind]).into_iter().flatten())
            .map(|&i| phi[i].clone())
            .collect();
        router::fit_descriptor_parts(&train, &[], spec.layer, a.rank)
            .ok_or_else(|| anyhow::anyhow!("'{}' does not fit", names[kind]))
    };
    let held = each(FOLDS * names.len(), |j| fit(j % names.len(), Some(j / names.len())));
    let held = held.into_iter().collect::<anyhow::Result<Vec<_>>>()?;
    let reader = |topologies: &[SelectionDescriptor], margin: f32, apart: f32, limit: Option<f32>| RequestKinds {
        kinds: names.iter().map(|n| (*n).clone()).zip(topologies.iter().cloned()).collect(),
        grants: a.grants.clone(),
        margin,
        apart,
        limit,
        measured: None,
    };
    // (kind, how it is read by the topologies without it)
    let mut seen: Vec<(&String, RequestKind)> = Vec::new();
    for f in 0..FOLDS {
        let mut h = model.header.clone();
        h.skills.retain(|s| s.id == a.skill);
        h.skills[0].requests = Some(reader(&held[f * names.len()..(f + 1) * names.len()], 0.0, 0.0, None));
        for (n, of) in &kinds {
            for (_, &i) in of.iter().enumerate().filter(|(k, _)| k % FOLDS == f) {
                let r = router::request_kind_in(&h, a.skill, &phi[i]).ok_or_else(|| anyhow::anyhow!("unreadable topologies"))?;
                seen.push((n, r));
            }
        }
    }
    let grant = |k: &str| a.grants.iter().any(|g| g == k);
    // How far a change leads over everything that is none, on the phrases that ask for none.
    let lead = |r: &RequestKind| -> f32 {
        let best = |g: bool| r.errors.iter().find(|e| grant(&e.0) == g).map_or(f32::INFINITY, |e| e.1);
        best(false) - best(true)
    };
    // How far the nearest change leads over the next one.
    let clear = |r: &RequestKind| -> f32 {
        let mut e = r.errors.iter().filter(|e| grant(&e.0)).map(|e| e.1);
        let first = e.next().unwrap_or(f32::INFINITY);
        e.next().unwrap_or(f32::INFINITY) - first
    };
    let none = seen.iter().filter(|(n, _)| !grant(n)).count();
    // The smallest lead that leaves at most the target share of `of` phrases wrong.
    let bound = |mut wrong: Vec<f32>, of: usize| -> f32 {
        wrong.retain(|l| *l > 0.0);
        wrong.sort_by(|x, y| y.total_cmp(x));
        wrong.get((of as f32 * a.target) as usize).copied().unwrap_or(0.0)
    };
    let margin = bound(seen.iter().filter(|(n, _)| !grant(n)).map(|(_, r)| lead(r)).collect(), none);
    let another = |n: &str, r: &RequestKind| grant(n) && lead(r) > margin && r.errors[0].0 != n;
    let apart = bound(seen.iter().filter(|(n, r)| another(n, r)).map(|(_, r)| clear(r)).collect(), seen.len() - none);
    // The farthest held-out phrase still belongs; a tenth more for what nobody wrote down.
    let limit = seen.iter().filter_map(|(_, r)| r.errors.first()).map(|e| e.1).fold(0f32, f32::max) * 1.1;

    let read = |r: &RequestKind| -> String {
        let (near, e) = &r.errors[0];
        if *e <= limit && (!grant(near) || (lead(r) > margin && clear(r) > apart)) { near.clone() } else { "?".into() }
    };
    let mut table: BTreeMap<&str, BTreeMap<String, usize>> = BTreeMap::new();
    for (n, r) in &seen {
        *table.entry(n.as_str()).or_default().entry(read(r)).or_default() += 1;
    }
    let count = |f: &dyn Fn(&str, &str) -> bool| seen.iter().filter(|(n, r)| f(n, &read(r))).count();
    let measured = json!({
        "phrases": seen.len(),
        "fit_only": rows.len() - seen.len(),
        "phrases_sha256": sha,
        "rank": a.rank,
        "held_out": format!("{FOLDS} folds, every phrase read by topologies fitted without it; the stored ones are fitted on all"),
        "right": count(&|n, r| n == r),
        "no_change_asked": none,
        "read_as_a_change": count(&|n, r| !grant(n) && grant(r)),
        "change_asked": seen.len() - none,
        "change_not_seen": count(&|n, r| grant(n) && !grant(r)),
        "one_change_for_another": count(&|n, r| grant(n) && grant(r) && n != r),
        "table": table,
        "phi_backend": phi_backend_label(),
        "fitter": "cortiq request-kinds",
    });
    let all = each(names.len(), |k| fit(k, None)).into_iter().collect::<anyhow::Result<Vec<_>>>()?;
    let mut given = reader(&all, margin, apart, Some(limit));
    given.measured = Some(measured.clone());

    let (trunk, skills_hash) = (model.trunk_hash(), router::skills_hash(&model.header));
    drop(model);
    let tmp = format!("{}.{}.tmp", a.out, std::process::id());
    let written = (|| -> anyhow::Result<()> {
        std::fs::copy(a.base, &tmp).with_context(|| format!("copy {} → {tmp}", a.base))?;
        CmfModel::update_header_append(&tmp, |h| {
            if let Some(s) = h.skills.iter_mut().find(|s| s.id == a.skill) {
                s.requests = Some(given.clone());
                s.admit = a.admit.or(s.admit);
            }
            let seq = h.lineage.last().map_or(0, |e| e.seq + 1);
            h.lineage.push(LineageEvent::now(seq, "request_kinds", json!({"skill": a.skill, "phrases_sha256": sha, "admit": a.admit})));
        })
        .map_err(|e| anyhow::anyhow!("{e}"))?;
        let after = Arc::new(CmfModel::open(&tmp)?);
        anyhow::ensure!(after.trunk_hash() == trunk, "the trunk hash changed — this must not happen");
        anyhow::ensure!(router::skills_hash(&after.header) == skills_hash, "the router's topologies changed — this must not happen");
        // The file answers as the fit did: a fresh pipeline reads every eighth phrase again.
        let mut p = Pipeline::from_model(&after, SamplerConfig::default())?;
        for (i, Phrase { text, .. }) in rows.iter().enumerate().step_by(8) {
            let (now, then) = (router::request_kind(&after, &mut p, a.skill, text), router::request_kind_of(&after, a.skill, &phi[i]));
            let same = matches!((&now, &then), (Some(x), Some(y)) if x.kind == y.kind);
            anyhow::ensure!(same, "{text:?} is read as {now:?}, in the fit as {then:?}");
        }
        std::fs::rename(&tmp, a.out).with_context(|| a.out.to_string())
    })();
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.context("request-kinds"));
    }
    let report = json!({
        "file": a.out, "skill": a.skill, "kinds": kinds.iter().map(|(k, v)| (k.clone(), v.len())).collect::<BTreeMap<_, _>>(),
        "grants": a.grants, "margin": margin, "apart": apart, "limit": limit, "admit": a.admit, "measured": measured, "trunk_hash": hex64(trunk),
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

/// Read messages with the topologies a file carries: one JSON line per message.
pub fn cmd_request_kind(model: &str, skill: &str, messages: &str) -> anyhow::Result<()> {
    let (rows, _) = read_phrases(messages)?;
    let model = Arc::new(CmfModel::open(model).with_context(|| model.to_string())?);
    let mut p = Pipeline::from_model(&model, SamplerConfig::default())?;
    for Phrase { text, kind: want, .. } in rows {
        let r = router::request_kind(&model, &mut p, skill, &text)
            .ok_or_else(|| anyhow::anyhow!("skill '{skill}' carries no request kinds (cortiq request-kinds)"))?;
        let mut v = r.json();
        v["prompt"] = json!(text);
        if let Some(w) = want {
            v["want"] = json!(w);
        }
        println!("{v}");
    }
    Ok(())
}
