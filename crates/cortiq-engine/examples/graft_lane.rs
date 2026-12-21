//! A copy of a routed file with one more task lane taken from ANOTHER build of the same genome: the same master trunk in
//! another codec (the lane was baked on the Q8 file, this is the F16 one). The lane's matrices are decoded from the donor
//! and stored in the codec of the file's own lane of the same kind; its record (selection, request kinds, admission limit)
//! comes with it. Nothing that is in the file changes: its tensors, its skills and the topologies of its router stay
//! byte-identical, the new class joins them.
//!
//! cargo run --release -p cortiq-engine --example graft_lane -- IN.cmf SKILL_ID DONOR.cmf OUT.cmf
//!
//! Use `add_lane` when the trunks are the same bytes; this one is for another codec of the same master trunk. The
//! lane holds the donor's values (decoded Q8 in an F16 file is not the F16 training): say so wherever the file is shown.
use cortiq_core::TensorDtype;
use cortiq_core::format::{CmfModel, TensorSpec};
use cortiq_core::knowledge::LineageEvent;
use cortiq_engine::router;
use serde_json::json;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (input, id, donor, out) = (&a[0], &a[1], &a[2], &a[3]);
    assert!(!std::path::Path::new(out).exists(), "choose a new file");
    let (m, d) = (CmfModel::open(input).unwrap(), CmfModel::open(donor).unwrap());
    assert!(m.header.skills.iter().all(|s| &s.id != id), "IN has `{id}` already");
    assert!(m.vocab == d.vocab, "another vocabulary");
    let (pm, pd) = (m.header.router.as_ref().unwrap(), d.header.router.as_ref().unwrap());
    assert!(pm.phi == pd.phi, "the two routers read another φ");
    let mut rec = d.header.skills.iter().find(|s| &s.id == id).expect("no such skill in DONOR").clone();
    // A lane of the same kind in IN: its gate and binding, and the same master trunk as the donor's lane.
    let like = m.header.skills.iter().find(|s| s.kind == rec.kind && s.gate.is_some()).expect("no lane of this kind in IN");
    let master = |s: &cortiq_core::SkillRecord| s.bound.as_ref().unwrap().master_trunk_hash.clone();
    assert_eq!(master(like), master(&rec), "another master trunk");
    (rec.gate, rec.bound) = (like.gate.clone(), like.bound.clone());
    (rec.base_dir_hash, rec.base_arch) = (like.base_dir_hash.clone(), like.base_arch.clone());
    rec.status = Some("active".into());
    // Every tensor of the lane in the codec of the twin tensor of IN's lane: the same bytes when the codec is the same,
    // otherwise the donor's values decoded and written as F16.
    let (prefix, twin) = (format!("skill.{id}."), format!("skill.{}.", like.id));
    let (mut kept, mut recoded) = (0, 0);
    let tensors: Vec<TensorSpec> = d
        .tensors
        .iter()
        .filter(|t| t.name.starts_with(&prefix))
        .map(|t| {
            let u = m.tensor(&format!("{twin}{}", &t.name[prefix.len()..])).unwrap_or_else(|| panic!("no twin of {}", t.name));
            assert_eq!(u.shape, t.shape, "{}", t.name);
            let data = if u.dtype == t.dtype {
                kept += 1;
                d.entry_bytes(t).to_vec()
            } else {
                assert!(u.dtype == TensorDtype::F16, "{}: {:?} → {:?}", t.name, t.dtype, u.dtype);
                let mut v = vec![0f32; t.n_elems()];
                cortiq_core::quant::dequant_tensor(t, d.entry_bytes(t), &mut v).unwrap();
                recoded += 1;
                v.iter().flat_map(|x| cortiq_core::quant::f32_to_f16(*x).to_le_bytes()).collect()
            };
            TensorSpec { name: t.name.clone(), dtype: u.dtype, shape: t.shape.clone(), data }
        })
        .collect();
    let mut h = m.header.clone();
    h.skills.push(rec.clone());
    let hash = format!("{:016x}", router::skills_hash(&h));
    let seq = h.lineage.last().map_or(0, |e| e.seq + 1);
    let event = json!({"skill": id, "from": "another codec of the same master trunk", "donor_trunk": format!("{:016x}", d.trunk_hash()),
        "kept": kept, "recoded_f16": recoded, "gate": "copied, a trial file"});
    std::fs::copy(input, out).unwrap();
    CmfModel::append_skills(
        out,
        vec![(rec, &tensors[..])],
        |h| h.router.as_mut().unwrap().skills_hash = hash.clone(),
        Some(LineageEvent::now(seq, "lane_graft", event)),
    )
    .unwrap();
    let y = CmfModel::open(out).unwrap();
    assert!(y.verify().is_empty() && m.trunk_hash() == y.trunk_hash() && m.vocab == y.vocab);
    for t in &m.tensors {
        assert!(m.entry_bytes(t) == y.entry_bytes(y.tensor(&t.name).unwrap()), "{}", t.name);
    }
    assert!(m.header.provenance == y.header.provenance && y.header.skills.len() == m.header.skills.len() + 1);
    assert!(y.header.skills.iter().find(|s| &s.id == id).unwrap().is_auto_routable());
    println!("`{id}`: {kept} tensors as they were, {recoded} decoded into F16; {} others byte-identical", m.tensors.len());
}
