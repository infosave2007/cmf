//! GLM-5.4 (`glm_loop`) on the CUDA stack (`gpu_cuda::hyb::glm_loop`) and on the wgpu one (`gpu_wgpu::nemochonk::glm_loop`)
//! against the host engine, which is equal to the reference (`glm_loop_fixture.rs`): a small random model in the tiled codecs
//! on the card, the same numbers as f32 on the host.
//!
//!     CMF_GPU=cuda cargo test --release -p cortiq-engine --features cuda --test glm_loop_card -- --nocapture
//!     CMF_GPU=wgpu cargo test --release -p cortiq-engine --features gpu --test glm_loop_card -- --nocapture
//!
//! Over four cards with `CMF_CUDA_DEVICES=0,1,2,3 CMF_CUDA_SPREAD=all` (`CMF_CUDA_SPLIT=3,6,9`: where the layers are cut), and with
//! experts that come from the disk with `CMF_GLM_SHELF=1 CMF_NC_HOST_GB=0.002`.

#![cfg(any(feature = "cuda", feature = "gpu"))]

#[path = "common/loop_card.rs"]
mod loop_card;
#[path = "common/tiled_synth.rs"]
mod tiled_synth;

use cortiq_core::format::CmfHeader;
use cortiq_core::types::{ModelArch, QuantType, TensorDtype};
use cortiq_engine::glm_loop::{self, State};
use cortiq_engine::gpu;
use cortiq_engine::pool::Pool;
use loop_card::{BAD, Card, DIM, Files, SMALL, Side, VOCAB, beside, check, greedy, part};
use serde_json::json;

const EXPERTS: usize = 12;
const LAYERS: usize = 11;

impl Files {
    fn layer(&mut self, p: &str, full: bool, dense: bool, experts: usize, up: TensorDtype) {
        use TensorDtype::{Q4TiledP as Q4, Q8_2f as Q8};
        self.norm(&format!("{p}input_layernorm.weight"), DIM);
        self.norm(&format!("{p}post_attention_layernorm.weight"), DIM);
        let a = format!("{p}self_attn.");
        self.mat(&format!("{a}q_a_proj.weight"), 256, DIM, Q4);
        self.norm(&format!("{a}q_a_layernorm.weight"), 256);
        self.mat(&format!("{a}q_b_proj.weight"), 8 * 128, 256, Q4);
        self.mat(&format!("{a}kv_a_proj_with_mqa.weight"), 128, DIM, Q4);
        self.norm(&format!("{a}kv_a_layernorm.weight"), 64);
        self.mat(&format!("{a}kv_b_proj.weight"), 8 * 128, 64, Q4);
        self.mat(&format!("{a}o_proj.weight"), DIM, 8 * 64, Q4);
        if full {
            self.mat(&format!("{a}indexer.wq_b.weight"), 16 * 128, 256, Q8);
            self.mat(&format!("{a}indexer.wk.weight"), 128, DIM, Q8);
            self.norm(&format!("{a}indexer.k_norm.weight"), 128);
            let b = self.rng.normal(128, 0.1);
            self.vec(&format!("{a}indexer.k_norm.bias"), &b, &[128]);
            let w = self.rng.normal(16 * DIM, 0.1);
            self.vec(&format!("{a}indexer.weights_proj.weight"), &w, &[16, DIM]);
        }
        let f = format!("{p}mlp");
        if dense {
            return self.glu(&f, 384, Q4);
        }
        let w = self.rng.normal(experts * DIM, 0.1);
        self.vec(&format!("{f}.gate.weight"), &w, &[experts, DIM]);
        // spread wide: near ties of a random router would fall the other way at the smallest rounding
        let b = self.rng.normal(experts, 0.6);
        self.vec(&format!("{f}.gate.e_score_correction_bias"), &b, &[experts]);
        self.glu(&format!("{f}.shared_experts"), 128, Q4);
        for e in 0..experts {
            self.glu(&format!("{f}.experts.{e}"), 128, up);
        }
    }
}

/// The small model three times; its experts' first matrices in `up`.
fn build(up: TensorDtype, spread: f32) -> Vec<Side> {
    let tc = json!({
        "vocab_size": VOCAB, "hidden_size": DIM, "intermediate_size": 384, "moe_intermediate_size": 128, "num_hidden_layers": LAYERS,
        "num_attention_heads": 8, "routed_scaling_factor": 2.5, "kv_lora_rank": 64, "q_lora_rank": 256, "qk_rope_head_dim": 64,
        "qk_nope_head_dim": 64, "v_head_dim": 64, "num_experts_per_tok": 4, "rms_norm_eps": 1e-5, "index_topk": 160, "index_head_dim": 128,
        "index_n_heads": 16, "first_k_dense_replace": 2, "loop_prelude_layers": 4, "loop_layers": 4, "loop_cycles": 2, "loop_coda_layers": 3,
        "loop_swa_window": 128, "rope_parameters": { "rope_theta": 8000000.0, "mrope_section": [8, 12, 12] },
    });
    let arch: ModelArch = serde_json::from_value(json!({
        "arch_name": "glm_loop", "hidden_size": DIM, "intermediate_size": 384, "num_layers": LAYERS, "num_attention_heads": 8, "num_kv_heads": 8,
        "head_dim": 128, "v_head_dim": 64, "vocab_size": VOCAB, "layer_types": vec!["FullAttention"; LAYERS], "rms_norm_eps": 1e-5,
        "rope_theta": 8000000.0, "max_position_embeddings": 4096, "linear_conv_kernel_dim": null, "linear_num_key_heads": null,
        "linear_num_value_heads": null,
        "moe": { "num_experts": EXPERTS, "top_k": 4, "moe_intermediate_size": 128, "norm_topk_prob": true,
            "shared_expert_intermediate_size": 128, "router_sigmoid": true, "routed_scaling_factor": 2.5 },
    }))
    .unwrap();
    let (mut w, paths) = Files::new(&format!("glm_loop_card_{up:?}"), spread);
    w.mat("model.embed_tokens.weight", VOCAB, DIM, TensorDtype::Q8_2f);
    w.mat("lm_head.weight", VOCAB, DIM, TensorDtype::Q8_2f);
    w.norm("model.norm.weight", DIM);
    for c in 0..2 {
        let v = w.rng.normal(DIM, 0.05);
        w.vec(&format!("loop_region_gate_1_{c}.weight"), &v, &[1, DIM]);
        w.vec(&format!("loop_region_gate_1_{c}.bias"), &[0.3 - c as f32 * 0.5], &[1]);
    }
    for l in 0..LAYERS {
        w.layer(&format!("model.layers.{l}."), l < 3 || l % 4 == 2, l < 2, EXPERTS, up);
    }
    w.mat("model.mtp.0.eh_proj.weight", DIM, 2 * DIM, TensorDtype::Q4TiledP);
    w.norm("model.mtp.0.enorm.weight", DIM);
    w.norm("model.mtp.0.hnorm.weight", DIM);
    w.norm("model.mtp.0.shared_head.norm.weight", DIM);
    // as a file cut to its busiest experts has it: fewer in the draft layer
    w.layer("model.mtp.0.", true, false, EXPERTS - 2, up);
    let header: CmfHeader = serde_json::from_value(json!({
        "format": "cmf", "version": cortiq_core::CMF_VERSION, "arch": arch, "quant_type": QuantType::F32, "provenance": { "glm_loop": { "text_config": tc } },
    }))
    .unwrap();
    w.finish(&header, &arch, paths)
}

#[test]
fn the_card_answers_as_the_host() {
    if !matches!(std::env::var("CMF_GPU").as_deref(), Ok("cuda" | "wgpu")) {
        eprintln!("skipped: CMF_GPU=cuda or CMF_GPU=wgpu runs it");
        return;
    }
    // `RUST_LOG=info`: what the stack says of itself
    let _ = tracing_subscriber::fmt().with_env_filter(tracing_subscriber::EnvFilter::from_default_env()).with_writer(std::io::stderr).try_init();
    let set = |k: &str, v: &str| {
        // SAFETY: the only test of this binary, and no thread of the engine reads the environment meanwhile
        unsafe { std::env::set_var(k, v) }
    };
    set("CMF_GLM_CTX", "1024");
    set("CMF_GLM_TALKS", "4");
    set("CMF_GLM_POOL", "8192");
    // the host's experts by the exact kernels: the int8 ones have tests of their own
    set("CMF_SDOT", "0");
    // `CMF_GLM_TEST=q4tp` or `q2tp`: one of the two files
    let which = std::env::var("CMF_GLM_TEST").unwrap_or_default();
    let pool = Pool::new(8);
    let ids: Vec<u32> = (0..330u32).map(|i| (i * i * 31 + i * 17 + 5) % VOCAB as u32).collect();
    // and `CMF_GLM_TEST_SPREAD=0.5` or `1`: one of the two sizes of its weights
    let only: Option<f32> = std::env::var("CMF_GLM_TEST_SPREAD").ok().and_then(|v| v.parse().ok());
    for (up, spread) in [TensorDtype::Q4TiledP, TensorDtype::Q2TiledP].into_iter().flat_map(|up| [(up, SMALL), (up, 1.0)]) {
        if !which.is_empty() && (which == "q2tp") != (up == TensorDtype::Q2TiledP) || only.is_some_and(|o| o != spread) {
            continue;
        }
        let mut files = build(up, spread);
        let sides = files.split_off(1);
        let mut card = files.remove(0);
        let all = |s: &Side, ids: &[u32]| {
            let _off = gpu::pause_gpu();
            glm_loop::all_logits(&s.g, &s.layers, &s.cfg, &mut State::new(&s.cfg, LAYERS), ids, Some(&pool), None)
        };
        let want: Vec<Vec<f32>> = sides.iter().map(|s| all(s, &ids)).collect();
        let draft: Vec<Vec<f32>> = sides
            .iter()
            .map(|s| {
                let _off = gpu::pause_gpu();
                glm_loop::draft_logits(&s.g, &s.layers, &s.cfg, &ids, Some(&pool), true).unwrap()
            })
            .collect();
        let rows = |a: usize, b: usize| part(&want, a, b);
        // another text, for conversations beside each other
        let other: Vec<u32> = ids.iter().map(|&i| (i * 7 + 3) % VOCAB as u32).collect();
        let told: Vec<Vec<f32>> = sides.iter().map(|s| all(s, &other)).collect();
        let long: Vec<u32> = ids.iter().chain(&other).chain(&ids[..90]).copied().collect();
        let long_told: Vec<Vec<f32>> = sides.iter().map(|s| all(s, &long)).collect();
        let (small, mut plain) = (spread == SMALL, Vec::new());
        // the last one with a host so slow that all experts without a place go over the bus (CUDA; elsewhere there is no such choice)
        let cuda = std::env::var("CMF_GPU").as_deref() == Ok("cuda");
        let turns = [("100000", "2048", ""), ("24", "2048", ""), ("24", "128", ""), ("24", "2048", "100000")];
        for (slots, span, slow) in turns.into_iter().take(if cuda { 4 } else { 3 }) {
            set("CMF_GLM_SLOTS", slots);
            set("CMF_GLM_ROWS", span);
            set("CMF_GLM_HOST_US", slow);
            // a model of its own: the stack is built again
            if span != "2048" || slots != "100000" {
                card = build(up, spread).into_iter().next().unwrap();
            }
            let tag = |t: &str| format!("{up:?} of {spread}, {slots} places, {span} rows{}: {t}", if slow.is_empty() { "" } else { ", by the bus" });
            let mut id = 1u64 << 40;
            let mut fresh = || {
                id += 1;
                Card { s: &card, id }
            };
            let c = fresh();
            let got: Vec<f32> = (0..40).flat_map(|p| c.run(&ids[p..p + 1], p, 1)).collect();
            check(&tag("a token at a time"), &got, rows(0, 40), false, small);
            let c = fresh();
            let got: Vec<f32> = (0..48).step_by(8).flat_map(|p| c.run(&ids[p..p + 8], p, 8)).collect();
            check(&tag("eight at a time"), &got, rows(0, 48), false, small);
            let c = fresh();
            check(&tag("a prompt of 60"), &c.run(&ids[..60], 0, 8), rows(52, 60), false, small);
            let c = fresh();
            check(&tag("a prompt of 300"), &c.run(&ids[..300], 0, 8), rows(292, 300), true, small);
            let got: Vec<f32> = (300..325).flat_map(|p| c.run(&ids[p..p + 1], p, 1)).collect();
            check(&tag("tokens after it"), &got, rows(300, 325), true, small);
            // back to an earlier position, by three
            let got: Vec<f32> = (301..319).step_by(3).flat_map(|p| c.run(&ids[p..p + 3], p, 3)).collect();
            check(&tag("back, three at a time"), &got, rows(301, 319), true, small);
            // four conversations at once, twice: (text, its prompt, up to where, rows of a step)
            let plan = [(&ids, &want, 60, 110, 1), (&other, &told, 300, 325, 1), (&other, &told, 0, 60, 2), (&ids, &want, 200, 245, 3)];
            let short = [(&ids, &want, 9, 40, 1), (&other, &told, 33, 60, 1), (&other, &told, 21, 45, 2), (&ids, &want, 50, 62, 3)];
            let talk = |c: Card, &(ids, _, prompt, end, by): &(&Vec<u32>, &Vec<Vec<f32>>, usize, usize, usize)| {
                if prompt > 0 {
                    c.run(&ids[..prompt], 0, 1);
                }
                let got: Vec<f32> = (prompt..end).step_by(by).flat_map(|p| c.run(&ids[p..p + by], p, by)).collect();
                got
            };
            for (plan, what) in [(&plan, "of four"), (&short, "of four short ones")] {
                let all: Vec<_> = std::thread::scope(|s| {
                    let t: Vec<_> = plan.iter().map(|p| (fresh(), p)).map(|(c, p)| s.spawn(move || talk(c, p))).collect();
                    t.into_iter().map(|t| t.join().unwrap()).collect()
                });
                for (i, (got, &(_, want, prompt, end, _))) in all.iter().zip(plan).enumerate() {
                    check(&tag(&format!("conversation {i} {what}")), got, part(want, prompt, end), end > 64, small);
                }
            }
            if span == "2048" {
                beside(&tag, &card, (&ids, &want), (&long, &long_told), small);
            }
            // the draft layer after the stack has read up to `p`
            let c = fresh();
            c.run(&ids[..250], 0, 1);
            let (mut near, mut own, mut n) = (0, 0, 0);
            // the best token of a row, and one over its chance
            let best = |row: &[f32]| {
                let (t, top) = row.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
                (t, row.iter().map(|x| (x - top).exp()).sum::<f32>())
            };
            for p in 250..270 {
                let d = gpu::glm_loop_draft(&card.g, &card.layers, &card.cfg, c.id, ids[p], p, 2, None, |_| true);
                assert_eq!(d.len(), 2, "the draft layer said nothing at {p}");
                let ((t, sum), (rt, rsum)) = (best(&draft[0][(p - 1) * VOCAB..p * VOCAB]), best(&draft[1][(p - 1) * VOCAB..p * VOCAB]));
                let as_host = |token: usize, chance: f32| usize::from(token == t && (chance - 1.0 / sum).abs() < 0.1 / sum);
                n += 1;
                near += as_host(d[0].0 as usize, d[0].1);
                own += as_host(rt, 1.0 / rsum);
                // every other time the token comes with others
                let k = if p % 2 == 0 { 1 } else { 0 };
                if k == 0 {
                    c.run(&ids[p..p + 1], p, 1);
                } else {
                    c.run(&[ids[p], (ids[p + 1] + 1) % VOCAB as u32], p, 2);
                }
            }
            println!("glm_loop [{}]: {near}/{n} drafts as the host's; the host a rounding away: {own}/{n}", tag("drafts"));
            // weights of the full size: over sixteen roundings of theirs the host agreed with itself in 10 to 19 of the 20
            if near < if small { n - 5 } else { n * 2 / 5 } {
                println!("  !! drafts");
                BAD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            // drafts change nothing in the text
            let (a, _) = greedy(&card, &ids[..70], 40, false);
            let (b, held) = greedy(&card, &ids[..70], 40, true);
            println!("glm_loop [{}]: {held} drafts held; places {:?}", tag("greedy text"), gpu::glm_loop_stats());
            if a != b {
                println!("  {a:?}\n  {b:?}");
            }
            // nine texts at once, with drafts: more conversations than the card has room for
            let card = &card;
            let texts: Vec<Vec<u32>> = std::thread::scope(|s| {
                let t: Vec<_> = (0..9).map(|i| if i % 2 == 0 { &ids[..70] } else { &other[..70] }).map(|p| s.spawn(move || greedy(card, p, 40, true).0)).collect();
                t.into_iter().map(|t| t.join().unwrap()).collect()
            });
            let same = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(a, b)| a == b).count();
            println!("glm_loop [{}]: tokens as alone, of 40: {:?}", tag("nine texts at once"), texts.iter().enumerate().map(|(i, t)| same(t, if i % 2 == 0 { &a } else { &texts[1] })).collect::<Vec<_>>());
            plain.push(a);
        }
        println!("[{up:?}] texts of the three stacks alike: {} {}", plain[0] == plain[1], plain[0] == plain[2]);
    }
    assert_eq!(BAD.load(std::sync::atomic::Ordering::Relaxed), 0, "checks failed");
}
