//! One skill of a file with the weights of a later training of the same skill; everything else stays byte-identical.
//!
//! cargo run --release -p cortiq-core --example replace_skill -- IN.cmf SKILL_ID BAKED.cmf OUT.cmf
//!
//! BAKED is `cortiq-embryo skill-bake` of the new weights on a file with the same master trunk. The record must have
//! the same tensors, types and shapes. The trunk, the router, the other skills and the measured gate are kept: the
//! gate counts the router's decisions, which do not read this skill's weights.
use cortiq_core::format::{CmfModel, TensorSpecRef};
use cortiq_core::knowledge::LineageEvent;
use serde_json::json;
const KEY: &str = "cortiq_portable_v1";
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [input, id, baked, out] = &a[..] else {
        panic!("IN.cmf SKILL_ID BAKED.cmf OUT.cmf")
    };
    assert!(!std::path::Path::new(out).exists(), "choose a new file");
    let (m, b) = (
        CmfModel::open(input).unwrap(),
        CmfModel::open(baked).unwrap(),
    );
    assert!(
        m.masks.masks.is_empty(),
        "a file without a mask catalog is expected"
    );
    let new = b.header.skills.iter().find(|s| &s.id == id).unwrap();
    let prefix = format!("skill.{id}.");
    let mut h = m.header.clone();
    let old = h.skills.iter_mut().find(|s| &s.id == id).unwrap();
    let master = |s: &cortiq_core::SkillRecord| {
        (
            s.kind.clone(),
            s.layers.clone(),
            s.bound.as_ref().unwrap().master_trunk_hash.clone(),
        )
    };
    assert_eq!(
        master(old),
        master(new),
        "another kind of record or another trunk"
    );
    let overrides = |s: &cortiq_core::SkillRecord| serde_json::to_value(&s.overrides).unwrap();
    assert_eq!(overrides(old), overrides(new), "other tensors are replaced");
    (old.quality, old.provenance, old.origin) = (
        new.quality.clone(),
        new.provenance.clone(),
        new.origin.clone(),
    );
    let mut changed = 0;
    let tensors: Vec<TensorSpecRef> = m
        .tensors
        .iter()
        .map(|t| {
            let data = if t.name.starts_with(&prefix) {
                let u = b.tensor(&t.name).unwrap();
                assert!(t.dtype == u.dtype && t.shape == u.shape, "{}", t.name);
                changed += usize::from(t.hash != u.hash);
                b.entry_bytes(u)
            } else {
                m.entry_bytes(t)
            };
            TensorSpecRef {
                name: t.name.clone(),
                dtype: t.dtype,
                shape: t.shape.clone(),
                data,
            }
        })
        .collect();
    let seq = h.lineage.last().map_or(0, |e| e.seq + 1);
    h.lineage.push(LineageEvent::now(
        seq,
        "skill_weights",
        json!({"skill": id, "tensors_changed": changed, "trunk": "unchanged", "router": "unchanged"}),
    ));
    // A small header stays in front and the memory goes into an appended one, as `cortiq memory` writes it.
    let bundle = h
        .provenance
        .as_mut()
        .and_then(|p| p.as_object_mut())
        .and_then(|p| p.remove(KEY));
    CmfModel::write_ref(out, &h, &tensors, None, m.vocab.as_deref()).unwrap();
    drop(tensors);
    if let Some(bundle) = bundle {
        CmfModel::update_header_append(out, |h| h.provenance.as_mut().unwrap()[KEY] = bundle)
            .unwrap();
        let (before, after) = CmfModel::trim_header_tail(out).unwrap();
        if before == after {
            CmfModel::update_header_append(out, |_| {}).unwrap();
            CmfModel::trim_header_tail(out).unwrap();
        }
    }
    let y = CmfModel::open(out).unwrap();
    assert!(y.verify().is_empty() && m.tensors.len() == y.tensors.len() && m.vocab == y.vocab);
    assert!(m.header.provenance == y.header.provenance && m.trunk_hash() == y.trunk_hash());
    let mut kept = 0;
    for t in &m.tensors {
        let u = y.tensor(&t.name).unwrap();
        if t.name.starts_with(&prefix) {
            assert!(b.entry_bytes(b.tensor(&t.name).unwrap()) == y.entry_bytes(u));
        } else {
            assert!(m.entry_bytes(t) == y.entry_bytes(u), "{}", t.name);
            kept += 1;
        }
    }
    println!("{changed} tensors of `{id}` replaced, {kept} others byte-identical, trunk unchanged");
}
