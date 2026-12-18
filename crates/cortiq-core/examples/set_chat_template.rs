//! The next generation of a genome file with another chat template; the weights stay byte-identical.
//!
//! cargo run --release -p cortiq-core --example set_chat_template -- IN.cmf TEMPLATE.jinja OUT.cmf
//!
//! The template is part of the genome's hash, so this is a new file with a parent and a lineage event, not a
//! header edit. Skills are bound to the weights of the master, which do not change, and move to the new generation.
use cortiq_core::format::{CmfModel, TensorSpecRef};
use cortiq_core::knowledge::{GenomeParent, LineageEvent};
use serde_json::json;
const KEY: &str = "cortiq_portable_v1";
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let template = std::fs::read_to_string(&a[1]).unwrap();
    assert!(!std::path::Path::new(&a[2]).exists(), "choose a new file");
    let m = CmfModel::open(&a[0]).unwrap();
    assert!(
        m.masks.masks.is_empty(),
        "a file without a mask catalog is expected"
    );
    let mut h = m.header.clone();
    h.tokenizer_config.as_mut().unwrap().chat_template = Some(template.clone());
    let g = h.genome.as_mut().unwrap();
    g.parent = Some(GenomeParent {
        id: g.id.clone(),
        generation: g.generation,
        master_trunk_hash: g.master_trunk_hash.clone(),
    });
    let old = std::mem::take(&mut g.trunk_hash); // the writer computes the new one
    g.generation += 1;
    let (next, seq) = (g.generation, h.lineage.last().map_or(0, |e| e.seq + 1));
    for s in &mut h.skills {
        if let Some(b) = s.bound.as_mut() {
            b.generation = next;
        }
    }
    h.lineage.push(LineageEvent::now(seq, "chat_template", json!({
        "change": "the template writes offered functions, calls and function results in the trained format",
        "weights": "unchanged", "from_trunk_hash": old, "skills": "bound to the new generation, tensors unchanged"})));
    // The memory goes into an appended header, as `cortiq memory` writes it: a small header stays in front,
    // so a later lesson replaces the appended one and the file grows by the lesson alone.
    let bundle = h
        .provenance
        .as_mut()
        .unwrap()
        .as_object_mut()
        .unwrap()
        .remove(KEY)
        .expect("a file with memory");
    let tensors: Vec<TensorSpecRef> = m
        .tensors
        .iter()
        .map(|t| TensorSpecRef {
            name: t.name.clone(),
            dtype: t.dtype,
            shape: t.shape.clone(),
            data: m.entry_bytes(t),
        })
        .collect();
    CmfModel::write_ref(&a[2], &h, &tensors, None, m.vocab.as_deref()).unwrap();
    drop(tensors);
    drop(m);
    CmfModel::update_header_append(&a[2], |h| h.provenance.as_mut().unwrap()[KEY] = bundle)
        .unwrap();
    let (before, after) = CmfModel::trim_header_tail(&a[2]).unwrap();
    if before == after {
        CmfModel::update_header_append(&a[2], |_| {}).unwrap();
        CmfModel::trim_header_tail(&a[2]).unwrap();
    }
    let (x, y) = (
        CmfModel::open(&a[0]).unwrap(),
        CmfModel::open(&a[2]).unwrap(),
    );
    assert!(y.verify().is_empty() && x.tensors.len() == y.tensors.len() && x.vocab == y.vocab);
    assert!(x.header.provenance == y.header.provenance);
    for t in &x.tensors {
        let u = y.tensor(&t.name).unwrap();
        assert!(
            t.dtype == u.dtype && t.shape == u.shape && x.entry_bytes(t) == y.entry_bytes(u),
            "{}",
            t.name
        );
    }
    println!(
        "{} tensors byte-identical; {}",
        x.tensors.len(),
        serde_json::to_string(&y.header.genome).unwrap()
    );
}
