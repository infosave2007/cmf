//! A copy of a routed file with one more task lane, taken from a `skill-bake` of the same trunk. Nothing that is in the
//! file changes: its tensors, its skills and the topologies of its router stay byte-identical, the new class joins them.
//!
//! cargo run --release -p cortiq-engine --example add_lane -- IN.cmf SKILL_ID BAKED.cmf OUT.cmf [recalibrate]
//!
//! The temperature and the novelty bound of IN are kept, so an old class answers as before wherever the new one is not
//! the nearest; `recalibrate` fits both again over all the classes. A TRIAL file: the lane's gate is marked as such.
use cortiq_core::format::{CmfModel, TensorSpec};
use cortiq_core::knowledge::LineageEvent;
use cortiq_engine::router;
use serde_json::json;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (input, id, baked, out) = (&a[0], &a[1], &a[2], &a[3]);
    let again = a.get(4).is_some_and(|x| x == "recalibrate");
    assert!(!std::path::Path::new(out).exists(), "choose a new file");
    let (m, b) = (CmfModel::open(input).unwrap(), CmfModel::open(baked).unwrap());
    // IN may hold more than the trunk the lane was made on (cards, tables); the trunk itself must be the same bytes.
    let mut same = 0;
    for t in b.tensors.iter().filter(|t| !t.name.starts_with("skill.")) {
        let u = m.tensor(&t.name).expect("another trunk");
        assert!(b.entry_bytes(t) == m.entry_bytes(u), "another trunk: {}", t.name);
        same += 1;
    }
    println!("the same trunk: {same} tensors");
    let mut rec = b.header.skills.iter().find(|s| &s.id == id).expect("no such skill in BAKED").clone();
    let (pm, pb) = (m.header.router.as_ref().unwrap(), b.header.router.as_ref().unwrap());
    assert!(pm.phi == pb.phi, "the two routers read another φ");
    rec.status = Some("active".into());
    // A lane of the same kind in IN: its gate, and the generation the file has grown to over the same master trunk.
    let like = m.header.skills.iter().find(|s| s.kind == rec.kind && s.gate.is_some()).expect("no lane of this kind in IN");
    let master = |s: &cortiq_core::SkillRecord| s.bound.as_ref().unwrap().master_trunk_hash.clone();
    assert_eq!(master(like), master(&rec), "another master trunk");
    (rec.gate, rec.bound) = (like.gate.clone(), like.bound.clone());
    let prefix = format!("skill.{id}.");
    let tensors: Vec<TensorSpec> = b
        .tensors
        .iter()
        .filter(|t| t.name.starts_with(&prefix))
        .map(|t| TensorSpec { name: t.name.clone(), dtype: t.dtype, shape: t.shape.clone(), data: b.entry_bytes(t).to_vec() })
        .collect();
    let mut h = m.header.clone();
    h.skills.push(rec.clone());
    let hash = format!("{:016x}", router::skills_hash(&h));
    let cal = again.then(|| router::calibrate_v2(&h, 0.02).unwrap());
    if let Some((c, measured)) = &cal {
        println!("recalibrated: temperature {} θ {} {}", c.temperature, c.novelty_theta, measured["per_skill"]);
    }
    let seq = h.lineage.last().map_or(0, |e| e.seq + 1);
    std::fs::copy(input, out).unwrap();
    CmfModel::append_skills(
        out,
        vec![(rec, &tensors[..])],
        |h| {
            h.router.as_mut().unwrap().skills_hash = hash.clone();
            if let Some((c, _)) = cal {
                h.routing = Some(c);
            }
        },
        Some(LineageEvent::now(seq, "trial_lane", json!({"skill": id, "gate": "copied, a trial file"}))),
    )
    .unwrap();
    let y = CmfModel::open(out).unwrap();
    assert!(y.verify().is_empty() && m.trunk_hash() == y.trunk_hash() && m.vocab == y.vocab);
    for t in &m.tensors {
        assert!(m.entry_bytes(t) == y.entry_bytes(y.tensor(&t.name).unwrap()), "{}", t.name);
    }
    assert!(m.header.provenance == y.header.provenance && y.header.skills.len() == m.header.skills.len() + 1);
    assert!(y.header.skills.iter().find(|s| &s.id == id).unwrap().is_auto_routable());
    println!("{} tensors of `{id}` added, {} others byte-identical", tensors.len(), m.tensors.len());
}
