//! Two pipelines of one file share its weights on the GPU, and the device keeps
//! one copy of a probe's head (the framed system turn). That copy belongs to the
//! pipeline that made it: another one must not start from it. Runs where there
//! is a device: Metal here, CUDA with `--features cuda` and `CMF_GPU=cuda`.

use cortiq_core::CmfModel;
use cortiq_engine::{Pipeline, SamplerConfig};
use std::sync::Arc;

#[path = "common/embryo_synth.rs"]
mod embryo_synth;

#[test]
fn a_kept_head_serves_only_the_pipeline_that_made_it() {
    // SAFETY: this binary's only test, before any pipeline exists.
    unsafe {
        if cfg!(target_os = "macos") {
            std::env::set_var("CMF_GPU", "1");
        }
        std::env::set_var("CMF_EMBRYO_RESIDENT", "1");
    }
    if !cortiq_engine::gpu::enabled_here() {
        eprintln!("skipped: no device");
        return;
    }
    let geom = embryo_synth::SynthGeom { inter: 1536, seed: 20261220, ..embryo_synth::SynthGeom::tiny_gdn_bounded() };
    let file = Arc::new(CmfModel::open(embryo_synth::synth_genome_path_f16(&geom)).unwrap());
    let vocab = file.arch().vocab_size;
    let new = || {
        let mut p = Pipeline::from_model(&file, SamplerConfig { temperature: 0.0, ..Default::default() }).unwrap();
        p.set_probe_keep(true);
        p
    };
    // The device keeps whole chunks of a head, the host all of it: the number
    // of ids taken from the kept head tells which of them answered.
    let (kept, head) = (2 * cortiq_engine::gpu::EMBRYO_CHUNK_MAX, 2 * cortiq_engine::gpu::EMBRYO_CHUNK_MAX + 3);
    let len = head + 20;
    // Heads of one length and different words.
    let (a, b) = (embryo_synth::synth_ids(len, 3, vocab), embryo_synth::synth_ids(len, 5, vocab));
    assert_ne!(a[..kept], b[..kept]);
    let phi = |p: &mut Pipeline, ids: &[u32]| -> (Vec<u32>, usize) {
        let v = p.probe_phi_span_head(ids, 0, head..len, head);
        (v.iter().map(|x| x.to_bits()).collect(), p.last_probe_head_reuse())
    };
    let (want_a, want_b) = (phi(&mut new(), &a).0, phi(&mut new(), &b).0);
    assert_ne!(want_a, want_b);

    let (mut pa, mut pb) = (new(), new());
    assert_eq!(phi(&mut pa, &a), (want_a.clone(), 0));
    assert_eq!(phi(&mut pa, &a), (want_a.clone(), kept), "the device takes its own head back");
    assert_eq!(phi(&mut pb, &b), (want_b.clone(), 0));
    assert!(phi(&mut pa, &a).0 == want_a, "A started from the head of B");
    assert!(phi(&mut pb, &b).0 == want_b, "B started from the head of A");
    // A lane that takes over a probe's work says what a fresh pipeline says,
    // also when the other probe has parked its own sequence since.
    let say = |p: &mut Pipeline, ids: &[u32]| p.generate_from_ids(ids, 8, None, None).unwrap().token_ids;
    let (fresh_a, fresh_b) = (say(&mut new(), &a), say(&mut new(), &b));
    phi(&mut pa, &a);
    let from_a = pa.take_probe_prefix().expect("kept");
    phi(&mut pb, &b);
    let from_b = pb.take_probe_prefix().expect("kept");
    for (prefix, ids, want) in [(&from_a, &a, &fresh_a), (&from_b, &b, &fresh_b)] {
        let mut lane = new();
        lane.adopt_probe_prefix(prefix, ids);
        assert_eq!(&say(&mut lane, ids), want);
    }
    // Each still reuses its own when nobody came in between.
    assert_eq!(phi(&mut pb, &b), (want_b, kept));
}
