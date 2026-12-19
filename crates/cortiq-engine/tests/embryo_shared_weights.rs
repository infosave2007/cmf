//! Pipelines of one file read one copy of its weights on the GPU (a server's
//! slots, its router probe, the memory's probe), each with a sequence of its
//! own, and the last of them frees it. Metal, where the copies are counted;
//! the rule itself (`EmbryoGraphModel::shared`) belongs to every backend.

#![cfg(target_os = "macos")]

use cortiq_core::CmfModel;
use cortiq_engine::gpu_metal::embryo::embryo_device_models;
use cortiq_engine::{Pipeline, SamplerConfig};
use std::sync::Arc;

#[path = "common/embryo_synth.rs"]
mod embryo_synth;

#[test]
fn one_copy_of_the_weights_serves_every_pipeline_and_goes_with_the_last() {
    // SAFETY: this binary's only test, before any pipeline exists.
    unsafe {
        std::env::set_var("CMF_GPU", "1");
        std::env::set_var("CMF_EMBRYO_RESIDENT", "1");
    }
    if !cortiq_engine::gpu::enabled_here() {
        eprintln!("skipped: no device");
        return;
    }
    let geom = |seed| embryo_synth::SynthGeom { inter: 1536, seed, ..embryo_synth::SynthGeom::tiny_gdn_bounded() };
    let open = |seed| Arc::new(CmfModel::open(embryo_synth::synth_genome_path_f16(&geom(seed))).unwrap());
    let (file, other) = (open(20261218), open(20261219));
    let vocab = file.arch().vocab_size;
    let new = |m: &Arc<CmfModel>| Pipeline::from_model(m, SamplerConfig { temperature: 0.0, ..Default::default() }).unwrap();
    let turn = |p: &mut Pipeline, ids: &[u32]| p.generate_from_ids(ids, 6, None, None).unwrap().token_ids;
    let (a, b) = (embryo_synth::synth_ids(90, 3, vocab), embryo_synth::synth_ids(70, 5, vocab));

    // What each conversation says alone.
    let alone = |ids: &[u32]| {
        let mut p = new(&file);
        let first = turn(&mut p, ids);
        assert!(p.device_state_bytes().is_some(), "the resident graph runs it");
        let next = [ids, &first, &ids[..9]].concat();
        let second = turn(&mut p, &next);
        (next, first, second)
    };
    let (want_a, want_b) = (alone(&a), alone(&b));
    assert_eq!(embryo_device_models(), 0, "a dropped pipeline left its weights on the card");

    // Two at once, turn by turn, on one copy.
    let (mut pa, mut pb) = (new(&file), new(&file));
    assert_eq!((turn(&mut pa, &a), turn(&mut pb, &b)), (want_a.1.clone(), want_b.1.clone()));
    assert_eq!(embryo_device_models(), 1, "each pipeline keeps a copy of its own");
    assert_eq!((turn(&mut pa, &want_a.0), turn(&mut pb, &want_b.0)), (want_a.2, want_b.2.clone()));

    // Another file has its own; the first stays while one pipeline reads it.
    let mut po = new(&other);
    turn(&mut po, &a);
    assert_eq!(embryo_device_models(), 2);
    drop(pa);
    assert_eq!(embryo_device_models(), 2);
    assert_eq!(turn(&mut new(&file), &b), want_b.1, "a pipeline opened later");
    drop(pb);
    assert_eq!(embryo_device_models(), 1);
    drop(po);
    assert_eq!(embryo_device_models(), 0);
    assert_eq!(turn(&mut new(&file), &a), want_a.1, "and the weights come back after that");
}
