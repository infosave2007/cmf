//! A request that leaves what was said before it in the middle — a function
//! call rendered into the history in other words, a new conversation under
//! the same system text — goes back to a copy kept at one of the last
//! prompt's turns and answers as a pipeline that read it all. On the host
//! always; on the device where there is one (Metal here, `CMF_GPU` elsewhere).

use cortiq_core::CmfModel;
use cortiq_engine::gpu::{EMBRYO_CHUNK_MAX, cpu_scope, enabled_here};
use cortiq_engine::tokenizer::Tokenizer;
use cortiq_engine::{Pipeline, SamplerConfig};
use std::sync::Arc;

#[path = "common/embryo_synth.rs"]
mod embryo_synth;

const HEADER: u32 = 256;

#[test]
fn a_request_goes_back_to_the_turn_it_shares() {
    // SAFETY: this binary's only test, before any pipeline exists.
    unsafe {
        if cfg!(target_os = "macos") && std::env::var("CMF_GPU").is_err() {
            std::env::set_var("CMF_GPU", "1");
        }
        std::env::set_var("CMF_EMBRYO_RESIDENT", "1");
    }
    let geom = embryo_synth::SynthGeom { inter: 1536, seed: 20261219, ..embryo_synth::SynthGeom::tiny_gdn_bounded() };
    let file = Arc::new(CmfModel::open(embryo_synth::synth_genome_path_f16(&geom)).unwrap());
    cpu_scope(|| check(&file, false));
    if enabled_here() {
        check(&file, true);
    } else {
        eprintln!("skipped on the device: there is none");
    }
}

fn check(file: &Arc<CmfModel>, device: bool) {
    let new = || {
        let mut p = Pipeline::from_model(file, SamplerConfig { temperature: 0.0, ..Default::default() }).unwrap();
        p.tokenizer = Arc::new(Tokenizer::from_bytes(&embryo_synth::synth_vocab_json()).unwrap());
        p
    };
    let words = |n: usize, salt: u64| embryo_synth::synth_ids(n, salt, HEADER as usize);
    let turn = |n: usize, salt: u64| [vec![HEADER], words(n, salt)].concat();
    // system (the functions), question, the header of the answer
    let system = turn(3 * EMBRYO_CHUNK_MAX + 7, 1);
    let first = [system.clone(), turn(90, 2), turn(4, 3)].concat();
    let asked = first.len() - 5;
    let edge = |n: usize| if device { n / EMBRYO_CHUNK_MAX * EMBRYO_CHUNK_MAX } else { n };
    let say = |p: &mut Pipeline, ids: &[u32]| {
        let r = p.generate_from_ids(ids, 6, None, None).unwrap().token_ids;
        assert_eq!(p.device_sequence_position().is_some(), device, "the sequence lives elsewhere");
        (r, ids.len() - p.last_prefill_tokens)
    };
    let mut p = new();
    let (answer, reused) = say(&mut p, &first);
    assert_eq!(reused, 0, "a first request reads everything");
    unsafe { std::env::set_var("CMF_TURN_MARKS", "0") };
    let plain = say(&mut new(), &first).0;
    unsafe { std::env::remove_var("CMF_TURN_MARKS") };
    assert_eq!(answer, plain, "keeping copies changes no answer");

    // The call comes back rendered in other words, then its result.
    let second = [first[..asked].to_vec(), turn(40, 4), turn(30, 5), turn(4, 3)].concat();
    assert_eq!(p.reusable_prefix_len(&second), edge(asked));
    assert_eq!(say(&mut p, &second), (say(&mut new(), &second).0, edge(asked)));
    // The same words go on from the end, as before.
    let on = [second.clone(), say(&mut new(), &second).0, turn(9, 6), turn(4, 3)].concat();
    assert!(p.reusable_prefix_len(&on) >= second.len());
    // Another conversation under the same system text.
    let other = [system.clone(), turn(25, 7), turn(4, 3)].concat();
    assert_eq!(say(&mut p, &other), (say(&mut new(), &other).0, edge(system.len())));
    // Twice: the copy is still there.
    let third = [system.clone(), turn(33, 8), turn(4, 3)].concat();
    assert_eq!(say(&mut p, &third), (say(&mut new(), &third).0, edge(system.len())));
    // Another system text shares nothing.
    let strange = [turn(200, 9), turn(20, 2), turn(4, 3)].concat();
    assert_eq!(say(&mut p, &strange), (say(&mut new(), &strange).0, 0));
}
