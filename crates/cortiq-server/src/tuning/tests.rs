use super::*;
use crate::settings::{CardChoice, Choices, VramModel};

const GB: u64 = 1 << 30;

/// A 200 GB mixture of experts on two cards of 24 GB, with a draft layer.
fn facts() -> Facts {
    let words = |w: &[&str]| w.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let cards = vec![
        CardChoice { index: 0, name: "Card A".into(), memory_total_mb: 24 << 10 },
        CardChoice { index: 1, name: "Card B".into(), memory_total_mb: 24 << 10 },
    ];
    Facts {
        cpu: "Test CPU".into(),
        cores: 8,
        threads: 16,
        ram_mb: Some(256 << 10),
        cards: cards.clone(),
        active: vec![0],
        api: "CUDA".into(),
        card: "Card A".into(),
        model: "Big".into(),
        size: VramModel { model_bytes: 200 * GB, dense_base_bytes: 10 * GB, kv_bytes_per_token: 50_000, is_moe: true, ..VramModel::default() },
        model_context: 262_144,
        context: 65_536,
        slots: 1,
        workers: 15,
        choices: Choices {
            device: words(&["cuda", "wgpu", "0"]),
            cards,
            drafts: words(&["mtp", "off"]),
            draft_depth: vec![1, 2, 3, 4, 5],
            vision: words(&["on", "off"]),
            attention: words(&["off", "all"]),
            memory: true,
            threads: 16,
            ..Choices::default()
        },
        ..Facts::default()
    }
}

fn wish(trials: usize) -> Wish {
    Wish { trials, lang: "ru".into(), ..Wish::default() }
}

fn job(w: Wish) -> Job {
    Job::new(w, facts(), Engine::default())
}

fn speed(j: &Job, write: f64) -> Measure {
    let e = &j.trials[j.on].engine;
    Measure { write, read: Some(write * 10.0), right: Some(true), context: e.context.unwrap_or(65_536), slots: e.slots.unwrap_or(1), runs: 1, ..Measure::default() }
}

/// The trial that runs is measured.
fn measured(j: &mut Job, m: Measure) {
    let t = &mut j.trials[j.on];
    t.measure = Some(match t.measure.take() {
        Some(old) => old.with(m),
        None => m,
    });
    t.state = State::Measured;
}

fn begin_trial(j: &mut Job, i: Idea) {
    j.queue.retain(|q| *q != i);
    j.trials.push(Trial { engine: i.engine, from: i.from, why: i.why, ..Trial::default() });
    j.on = j.trials.len() - 1;
}

fn set(text: &str) -> serde_json::Map<String, serde_json::Value> {
    ideas::parse(text).remove(0).0
}

fn over(j: &Job, text: &str) -> Option<Engine> {
    ideas::over(&j.facts, &j.limits, j.start(), j.start(), &set(text))
}

#[test]
fn the_search_measures_asks_tries_and_checks_the_winner_twice() {
    let mut j = job(wish(3));
    assert_eq!(j.next(), Step::Measure);
    let m = speed(&j, 10.0);
    measured(&mut j, m);
    // The model is asked once the settings of now are known.
    assert_eq!(j.next(), Step::Ask);
    (j.rounds, j.asked_at) = (1, j.known());
    let mut speeds = [12.0, 20.0, 9.0].into_iter();
    let mut seen = Vec::new();
    loop {
        match j.next() {
            Step::Try(i) => {
                seen.push(i.why.clone());
                begin_trial(&mut j, i);
            }
            Step::Ask => (j.rounds, j.asked_at) = (j.rounds + 1, j.known()),
            Step::Measure if j.trials[j.on].measure.is_none() => {
                let m = speed(&j, speeds.next().unwrap());
                measured(&mut j, m);
            }
            other => {
                assert_eq!(other, Step::Go(2), "the fastest is started again: {seen:?}");
                break;
            }
        }
    }
    assert_eq!(seen.len(), 3, "{seen:?}");
    (j.on, j.trials[2].state) = (2, State::Running);
    assert_eq!(j.next(), Step::Measure);
    let m = speed(&j, 18.0);
    measured(&mut j, m);
    assert_eq!(j.trials[2].measure.as_ref().unwrap().write, 19.0);
    assert_eq!((j.next(), j.best()), (Step::Finish, 2));
    j.end = Some(End::Done);
    assert_eq!(j.next(), Step::Rest);
    // Kept or given back.
    j.kept = Some(0);
    assert_eq!(j.next(), Step::Go(0));
    (j.kept, j.end) = (None, Some(End::Stopped));
    assert_eq!(j.next(), Step::Go(0));
}

#[test]
fn a_gain_within_the_spread_changes_nothing() {
    let mut j = job(wish(1));
    let m = speed(&j, 10.0);
    measured(&mut j, m);
    j.rounds = ROUNDS;
    let Step::Try(i) = j.next() else { panic!("{:?}", j.next()) };
    begin_trial(&mut j, i);
    let m = speed(&j, 10.2);
    measured(&mut j, m);
    assert_eq!((j.best(), j.next()), (0, Step::Finish));
}

#[test]
fn faster_and_wrong_is_never_the_best() {
    let mut j = job(wish(2));
    let m = speed(&j, 10.0);
    measured(&mut j, m);
    begin_trial(&mut j, Idea { engine: Engine { device: Some("wgpu".into()), ..Engine::default() }, ..Idea::default() });
    let m = Measure { right: Some(false), ..speed(&j, 50.0) };
    measured(&mut j, m);
    assert_eq!(j.best(), 0);
    assert!(j.changed_answers(&j.trials[1]));
    assert!(j.variants().iter().all(|v| v.0 == 0));
    // A model that never finds the fact is not judged by it.
    j.trials[0].measure.as_mut().unwrap().right = Some(false);
    assert_eq!(j.best(), 1);
}

#[test]
fn a_start_that_failed_is_a_result_and_its_backend_is_left_alone() {
    let mut j = job(wish(5));
    let m = speed(&j, 10.0);
    measured(&mut j, m);
    let vulkan = Engine { device: Some("wgpu".into()), ..Engine::default() };
    begin_trial(&mut j, Idea { engine: vulkan.clone(), ..Idea::default() });
    j.lost("no Vulkan driver", &Engine::default());
    assert_eq!((j.on, j.trials[1].state, j.trials[1].error.as_deref()), (0, State::Failed, Some("no Vulkan driver")));
    assert!(j.dead(&Engine { threads: Some(8), ..vulkan }));
    assert!(!j.dead(&Engine { threads: Some(8), ..Engine::default() }));
    assert!(matches!(j.next(), Step::Ask | Step::Try(_)));
}

#[test]
fn the_persons_limits_come_first_and_no_variant_is_below_them() {
    let mut j = job(Wish { context: Some(131_072), people: Some(2), ..wish(4) });
    let m = speed(&j, 10.0);
    measured(&mut j, m);
    j.rounds = ROUNDS;
    let Step::Try(i) = j.next() else { panic!("{:?}", j.next()) };
    assert_eq!((i.why.as_str(), i.engine.context, i.engine.slots), ("limits", Some(131_072), Some(2)));
    begin_trial(&mut j, i);
    let m = speed(&j, 8.0);
    measured(&mut j, m);
    // Slower than now, but now does not do what was asked.
    assert_eq!(j.best(), 1);
    for (e, why) in ideas::own(&j.facts, &j.limits, Goal::Chat, j.start(), &j.trials[1].engine) {
        assert!(e.context.unwrap() >= 131_072 && e.slots.unwrap() >= 2, "{why}: {e:?}");
    }
}

#[test]
fn the_engines_ideas_fit_the_machine() {
    let words = |f: &Facts, start: &Engine| {
        let l = Limits { context: 32_768, people: 1, ..Limits::default() };
        ideas::own(f, &l, Goal::Chat, start, start).into_iter().map(|x| x.1).collect::<Vec<_>>()
    };
    // A model larger than its card: more cards, a smaller context, the threads that compute the rest.
    let f = facts();
    let list = words(&f, &Engine::default());
    for w in ["draftsOff", "device", "allCards", "lessContext", "threads", "depth"] {
        assert!(list.contains(&w), "{w} in {list:?}");
    }
    for w in ["oneCard", "processor", "vision", "attention", "limits"] {
        assert!(!list.contains(&w), "{w} in {list:?}");
    }
    // A fixed number of guessed words gives way to the helper's own confidence, and what fills two cards is not sent to
    // Vulkan, which has one.
    let e = Engine { drafts: Some("mtp".into()), draft_depth: Some(1), cards: Some("0,1".into()), ..Engine::default() };
    let l = Limits { context: 32_768, people: 1, ..Limits::default() };
    let own = ideas::own(&f, &l, Goal::Chat, &e, &e);
    assert_eq!(own.iter().find(|x| x.1 == "depth").map(|x| x.0.draft_depth), Some(None));
    assert!(own.iter().all(|x| x.0.device.is_none()), "{own:?}");
    // Where one answer holds the card at a time, the number of them is no variant.
    let mut one = facts();
    one.size.single_gpu_slot = true;
    let slots = |n: usize| ideas::kind(&one, &l, &e, &Engine { slots: Some(n), ..e.clone() });
    assert_eq!(slots(1), slots(4));
    // A small one that fits: neither its context nor the threads slow it.
    let mut f = facts();
    f.size = VramModel { model_bytes: GB, dense_base_bytes: GB, kv_bytes_per_token: 1000, ..VramModel::default() };
    f.active = vec![0, 1];
    let list = words(&f, &Engine { memory_mb: Some(4096), ..Engine::default() });
    assert_eq!(list[0], "cap");
    assert!(list.contains(&"oneCard") && list.contains(&"processor"), "{list:?}");
    assert!(!list.contains(&"lessContext") && !list.contains(&"threads"), "{list:?}");
    // The processor alone: its threads first.
    let mut f = facts();
    (f.api, f.card, f.cards, f.active) = (String::new(), String::new(), Vec::new(), Vec::new());
    f.choices = Choices { device: vec!["0".into()], threads: 16, ..Choices::default() };
    assert_eq!(words(&f, &Engine::default()), ["threads"]);
    // What the person wants left alone is left alone.
    let l = Limits { context: 65_536, people: 1, keep: vec!["device".into(), "cards".into()], ..Limits::default() };
    let e = Engine::default();
    assert!(ideas::own(&facts(), &l, Goal::Chat, &e, &e).iter().all(|x| x.0.device.is_none() && x.0.cards.is_none()));
}

#[test]
fn a_models_answer_is_read_however_it_is_written() {
    let text = "Sure! Here are my ideas:\n```json\n[{\"set\": {\"drafts\": \"off\"}, \"why\": \"Drafts  cost\\n time\"},\n \
                {\"threads\": \"8\", \"why\": \"cores\"}, {\"name\": \"x\"}, {\"set\": {\"context\": 3276";
    let list = ideas::parse(text);
    assert_eq!(list.len(), 2, "{list:?}");
    assert_eq!((list[0].1.as_str(), list[1].1.as_str()), ("Drafts cost time", "cores"));
    assert!(ideas::parse("no idea {").is_empty());
    assert_eq!(ideas::parse(r#"[{"set": {"threads": 8}, "why": "one short sentence"}]"#)[0].1, "", "the example's words are no reason");

    let j = job(wish(3));
    assert_eq!(over(&j, r#"{"set": {"threads": "8", "drafts": "off"}}"#), Some(Engine { threads: Some(8), drafts: Some("off".into()), ..Engine::default() }));
    assert_eq!(over(&j, r#"{"set": {"device": "Vulkan", "cards": "0,1"}}"#), Some(Engine { device: Some("wgpu".into()), ..Engine::default() }));
    assert_eq!(over(&j, r#"{"set": {"cards": [1, 0, 7]}}"#), Some(Engine { device: Some("cuda".into()), cards: Some("0,1".into()), ..Engine::default() }));
    // Nothing new, nothing allowed, nothing known, below the limits: no variant.
    for nothing in [
        r#"{"set": {"threads": 15}}"#, r#"{"set": {"device": "cuda"}}"#, r#"{"set": {"drafts": "mtp"}}"#, r#"{"set": {"context": 8192}}"#,
        // More than asked for is only slower.
        r#"{"set": {"context": "128k"}}"#, r#"{"set": {"slots": 4}}"#,
        r#"{"set": {"vision": "off", "attention": "all"}}"#, r#"{"set": {"drafts": "turbo", "speed": 11}}"#, r#"{"set": {"skill": "x"}}"#,
    ] {
        assert_eq!(over(&j, nothing), None, "{nothing}");
    }
    let j = job(Wish { context: Some(16_384), ..wish(3) });
    assert_eq!(over(&j, r#"{"set": {"context": "32k"}}"#), Some(Engine { context: Some(32_768), ..Engine::default() }));
    // A ceiling is the person's to set, and then every variant is under it.
    assert_eq!(over(&j, r#"{"set": {"memory_mb": 20000}}"#), None);
    let mut capped = job(wish(3));
    capped.limits.memory_mb = Some(20_000);
    assert_eq!(over(&capped, r#"{"set": {"threads": 8, "memory_mb": "auto"}}"#), Some(Engine { memory_mb: Some(20_000), threads: Some(8), ..Engine::default() }));
    // What the card must hold does not fit under this one.
    capped.limits.memory_mb = Some(6000);
    assert_eq!(over(&capped, r#"{"set": {"threads": 8}}"#), None);
    // The whole model is on the card: the threads of the processor change nothing.
    let mut small = job(wish(3));
    small.facts.size = VramModel { model_bytes: GB, dense_base_bytes: GB, kv_bytes_per_token: 1000, ..VramModel::default() };
    assert_eq!(over(&small, r#"{"set": {"threads": 8}}"#), None);
    assert_eq!(over(&small, r#"{"set": {"device": "0", "threads": 8}}"#).unwrap().threads, Some(8));
    // Nor does less context, on its own or beside a change that was measured.
    small.limits.context = 16_384;
    assert_eq!(over(&small, r#"{"set": {"context": 16384}}"#), None);
    let less = Engine { context: Some(16_384), device: Some("wgpu".into()), ..Engine::default() };
    assert!(!small.tried(&less));
    small.trials.push(Trial { engine: Engine { device: Some("wgpu".into()), ..Engine::default() }, ..Trial::default() });
    assert!(small.tried(&less));
    let j = job(Wish { allow: vec!["vision".into()], ..wish(3) });
    assert_eq!(over(&j, r#"{"set": {"vision": "off", "attention": "all"}}"#), Some(Engine { vision: Some("off".into()), ..Engine::default() }));
}

#[test]
fn wishes_become_limits_only_as_the_person_wrote_them() {
    let f = facts();
    let heard = |wishes: &str, answer: &str| ideas::heard(&f, wishes, answer);
    let l = heard("Контекст не меньше 32 000, нас двое, не трогай видеокарту", r#"{"context": 32000, "people": 2, "keep": ["device", "colour"]}"#).unwrap();
    assert_eq!((l.context, l.people, l.keep), (32_000, 2, vec!["device".to_string()]));
    assert_eq!(heard("at least 32k", r#"{"context": 32768}"#).unwrap().context, 32_768);
    let l = heard("At least 32000, at most 20 GB of the card", r#"{"context": 32000, "memory_gb": 20, "keep": ["context", "memory_mb"]}"#).unwrap();
    assert_eq!((l.context, l.memory_mb, l.keep), (32_000, Some(20 << 10), vec!["memory_mb".to_string()]));
    // The settings of now take the whole card: the first variant is under the person's ceiling, and only such ones count.
    let mut j = job(wish(3));
    j.limits.memory_mb = l.memory_mb;
    let m = speed(&j, 10.0);
    measured(&mut j, m);
    j.rounds = ROUNDS;
    let Step::Try(i) = j.next() else { panic!() };
    assert_eq!((i.why.as_str(), i.engine.memory_mb), ("limits", Some(20 << 10)));
    begin_trial(&mut j, i);
    let m = speed(&j, 8.0);
    measured(&mut j, m);
    assert_eq!(j.best(), 1);
    // A number nobody wrote is made up.
    assert_eq!(heard("be quick", r#"{"context": 262144, "people": 1}"#).unwrap(), Limits::default());
    assert!(heard("be quick", "I would love to").is_none());
}

/// Taken after a stop, a variant runs as it does after a whole search.
#[test]
fn a_variant_is_taken_from_a_stopped_search_too() {
    let mut j = job(wish(4));
    let m = speed(&j, 10.0);
    measured(&mut j, m);
    begin_trial(&mut j, Idea { engine: Engine { threads: Some(8), ..Engine::default() }, from: Source::Engine, why: "threads".into() });
    let m = speed(&j, 20.0);
    measured(&mut j, m);
    j.end = Some(End::Stopped);
    assert!(matches!(j.next(), Step::Go(0)), "a stop brings the settings of before back");
    (j.on, j.kept) = (0, Some(1));
    assert!(matches!(j.next(), Step::Go(1)));
    j.on = 1;
    assert!(matches!(j.next(), Step::Rest));
}

#[test]
fn variants_pasted_into_the_wishes_go_first() {
    let mut j = job(Wish { wishes: r#"try [{"set": {"threads": 8}, "why": "cores"}] please"#.into(), ..wish(2) });
    let m = speed(&j, 10.0);
    measured(&mut j, m);
    (j.heard, j.rounds) = (Some(true), ROUNDS);
    let Step::Try(i) = j.next() else { panic!() };
    assert_eq!((i.from, i.engine.threads, i.why.as_str()), (Source::Person, Some(8), "cores"));
}

#[test]
fn the_task_names_the_machine_the_measurements_and_the_wishes() {
    let mut j = job(Wish { wishes: "Нас двое".into(), ..wish(2) });
    let m = speed(&j, 10.0);
    measured(&mut j, m);
    let p = ideas::prompt(&j);
    for s in ["Card A, 24 GB, in use", "Card B, 24 GB.", "8 cores, 16 threads", "200.0 GB", "Нас двое", "writes 10.0 tokens/s", "best so far", "Russian", "\"draft_depth\"", "the engine chose 15"] {
        assert!(p.contains(s), "{s:?} in\n{p}");
    }
    // What it may not touch is not offered.
    assert!(!p.contains("\"vision\"") && !p.contains("\"attention\""), "{p}");
    j.limits.keep = vec!["threads".into()];
    assert!(!ideas::prompt(&j).contains("\"threads\""));
}

#[test]
fn a_job_survives_the_trip_to_the_next_process() {
    let mut j = job(Wish { wishes: "Нас двое".into(), ..wish(2) });
    let m = speed(&j, 10.0);
    measured(&mut j, m);
    j.queue.push(Idea { engine: Engine { threads: Some(8), ..Engine::default() }, from: Source::Model, why: "x".into() });
    let plan = Plan { model: "a.cmf".into(), engine: Engine::default(), trial: true, tuning: Some(Box::new(j)) };
    let text = serde_json::to_string(&plan).unwrap();
    assert_eq!(serde_json::from_str::<Plan>(&text).unwrap(), plan);
    // A full search still fits into one environment variable of Windows.
    let mut j = *plan.tuning.unwrap();
    j.wish.wishes = "ж".repeat(WISHES);
    let one = Trial { why: "ж".repeat(180), error: Some("e".repeat(ERROR)), ..j.trials[0].clone() };
    j.trials = vec![one; 25];
    let n = serde_json::to_string(&j).unwrap().chars().count();
    assert!(n < 30_000, "{n}");
}

#[test]
fn the_choice_names_what_each_variant_is_best_for() {
    let mut j = job(wish(4));
    let m = Measure { memory_mb: Some(23_000), ..speed(&j, 10.0) };
    measured(&mut j, m);
    for (threads, write, read, memory) in [(8, 20.0, 300.0, 23_000), (4, 25.0, 100.0, 23_000), (6, 19.5, 300.0, 12_000)] {
        begin_trial(&mut j, Idea { engine: Engine { threads: Some(threads), ..Engine::default() }, ..Idea::default() });
        let m = Measure { read: Some(read), memory_mb: Some(memory), ..speed(&j, write) };
        measured(&mut j, m);
    }
    assert_eq!(j.best(), 2, "{:?}", (1..4).map(|n| j.job_ms(&j.trials[n])).collect::<Vec<_>>());
    let v = j.variants();
    let of = |n: usize| v.iter().find(|x| x.0 == n).map(|x| x.1.clone()).unwrap_or_default();
    assert_eq!((v[0].0, of(0)), (2, vec!["start"]));
    assert!(of(1).contains(&"read") || of(3).contains(&"read"), "{v:?}");
}
