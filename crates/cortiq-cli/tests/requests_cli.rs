//! `cortiq request-kinds` and `cortiq request-kind` through the binary on a
//! synthetic file with a router and one skill. CPU (`CMF_GPU=0`).

#[path = "../../cortiq-engine/tests/common/embryo_synth.rs"]
mod embryo_synth;
#[path = "../../cortiq-engine/tests/common/knowledge_synth.rs"]
mod knowledge_synth;

use cortiq_core::CmfModel;
use cortiq_engine::router;
use knowledge_synth::SKILL_ID;
use std::process::{Command, Output};

fn cortiq(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_cortiq")).args(args).env("CMF_GPU", "0").output().expect("spawn cortiq")
}

#[test]
fn request_kinds_are_fitted_kept_and_read() {
    // SAFETY: the only test of this binary; set before any pipeline exists.
    unsafe { std::env::set_var("CMF_GPU", "0") };
    let dir = std::env::temp_dir().join(format!("cmf-requests-cli-{}", std::process::id()));
    let files = knowledge_synth::write_knowledge_pair(&dir, &embryo_synth::SynthGeom::tiny_gdn_bounded(), "active");
    let at = |n: &str| dir.join(n).to_str().unwrap().to_string();
    let (f1, phrases, out) = (files.f1.to_str().unwrap().to_string(), at("phrases.jsonl"), at("out.cmf"));
    let words = ["milk", "bread", "rent", "a call to Ann", "the car", "dentist", "tickets", "shoes", "lamp", "post", "gift", "tea"];
    let line = |p: String, k: &str| serde_json::json!({"prompt": p, "kind": k}).to_string() + "\n";
    let text: String = words
        .iter()
        .flat_map(|w| [line(format!("12345 {w} 67890"), "add"), line(format!("ЪЪЪ {w} ЫЫЫ?"), "read")])
        .collect();
    let more = serde_json::json!({"prompt": "12345 a new lamp 67890", "kind": "add", "fit_only": true}).to_string();
    std::fs::write(&phrases, text.clone() + &more + "\n").unwrap();
    let base = std::fs::read(&f1).unwrap();
    let args = ["request-kinds", &f1, "--skill", SKILL_ID, "--phrases", &phrases, "--grants", "add", "--rank", "2", "--admit", "0.9", "--out", &out];
    let r = cortiq(&args);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let report: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
    assert_eq!((&report["measured"]["phrases"], &report["measured"]["fit_only"]), (&24.into(), &1.into()), "{report}");
    assert_eq!(std::fs::read(&f1).unwrap(), base, "the base is not touched");

    let (a, b) = (CmfModel::open(&f1).unwrap(), CmfModel::open(&out).unwrap());
    assert_eq!(a.trunk_hash(), b.trunk_hash());
    assert_eq!(router::skills_hash(&a.header), router::skills_hash(&b.header));
    let s = b.header.skills.iter().find(|s| s.id == SKILL_ID).unwrap();
    let q = s.requests.as_ref().unwrap();
    assert_eq!((s.admit, q.grants.len(), q.kinds.len()), (Some(0.9), 1, 2));
    assert_eq!(b.header.lineage.last().unwrap().event, "request_kinds");

    let r = cortiq(&["request-kind", &out, "--skill", SKILL_ID, "--messages", &phrases]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let rows: Vec<serde_json::Value> =
        String::from_utf8(r.stdout).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(rows.len(), 25);
    for v in &rows {
        assert!(v["kind"].is_null() || v["kind"] == v["want"], "{v}");
        assert_eq!(v["grants"], v["kind"] == "add", "{v}");
    }

    // Refusals leave nothing behind.
    let gone = at("no.cmf");
    for (bad, why) in [
        (vec!["request-kinds", &f1, "--skill", "nobody", "--phrases", &phrases, "--out", &gone], "no skill"),
        (vec!["request-kinds", &f1, "--skill", SKILL_ID, "--phrases", &phrases, "--grants", "fly", "--out", &gone], "no such kind"),
        (vec!["request-kinds", &f1, "--skill", SKILL_ID, "--phrases", &phrases, "--out", &out], "exists"),
        (vec!["request-kind", &f1, "--skill", SKILL_ID, "--messages", &phrases], "no request kinds"),
    ] {
        let r = cortiq(&bad);
        assert!(!r.status.success() && String::from_utf8_lossy(&r.stderr).contains(why), "{why}: {}", String::from_utf8_lossy(&r.stderr));
    }
    assert!(!std::path::Path::new(&gone).exists());
    let _ = std::fs::remove_dir_all(&dir);
}
