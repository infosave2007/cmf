//! Ling-3.3-flash (`ling3`) on the CUDA stack of `glm_loop` and on its wgpu one against the host engine, which is equal to the
//! reference (`ling3_fixture.rs`): a small random model in the tiled codecs on the card, the same numbers as f32 on the host.
//!
//!     CMF_GPU=cuda cargo test --release -p cortiq-engine --features cuda --test ling3_card -- --nocapture
//!     CMF_GPU=wgpu cargo test --release -p cortiq-engine --features gpu --test ling3_card -- --nocapture

#![cfg(any(feature = "cuda", feature = "gpu"))]

#[path = "common/loop_card.rs"]
mod loop_card;
#[path = "common/tiled_synth.rs"]
mod tiled_synth;

use cortiq_core::format::CmfHeader;
use cortiq_core::types::{ModelArch, QuantType, TensorDtype};
use cortiq_engine::glm_loop::{self, No, State};
use cortiq_engine::gpu;
use cortiq_engine::pool::Pool;
use loop_card::{BAD, Card, DIM, Files, SMALL, Side, VOCAB, beside, check, greedy, part};
use serde_json::json;

const EXPERTS: usize = 128;
/// 0: latent attention.
const KINDS: [usize; 6] = [8, 0, 8, 8, 0, 8];
/// What bounds the factors of a layer's experts (0: nothing), and how much larger those are where something does.
const LIMITS: [f32; 6] = [0.0, 0.0, 0.0, 0.0, 10.0, 10.0];
const LOUD: f32 = 12.0;
/// The index reads so many positions, in blocks of four.
const TOPK: usize = 160;

impl Files {
    fn latent(&mut self, a: &str) {
        use TensorDtype::{Q4TiledP as Q4, Q8_2f as Q8};
        self.mat(&format!("{a}q_a_proj.weight"), 256, DIM, Q4);
        self.norm(&format!("{a}q_a_layernorm.weight"), 256);
        self.mat(&format!("{a}q_b_proj.weight"), 8 * 192, 256, Q4);
        self.mat(&format!("{a}kv_a_proj_with_mqa.weight"), 128, DIM, Q4);
        self.norm(&format!("{a}kv_a_layernorm.weight"), 64);
        let (kc, vc, g) = (self.rng.normal(8 * 128 * 64, 0.06), self.rng.normal(8 * 64 * 128, 0.06), self.rng.normal(8 * DIM, 0.1));
        self.vec(&format!("{a}w_kc"), &kc, &[8, 128, 64]);
        self.vec(&format!("{a}w_vc"), &vc, &[8, 64, 128]);
        self.vec(&format!("{a}g_proj.weight"), &g, &[8, DIM]);
        self.mat(&format!("{a}o_proj.weight"), DIM, 8 * 128, Q4);
        self.mat(&format!("{a}indexer.wq_b.weight"), 16 * 128, 256, Q8);
        self.mat(&format!("{a}indexer.wk.weight"), 128, DIM, Q8);
        self.mat(&format!("{a}indexer.wk_gate.weight"), 128, DIM, Q8);
        self.norm(&format!("{a}indexer.k_norm.weight"), 128);
        let (b, ape, w) = (self.rng.normal(128, 0.1), self.rng.normal(4 * 128, 0.5), self.rng.normal(16 * DIM, 0.1));
        self.vec(&format!("{a}indexer.k_norm.bias"), &b, &[128]);
        self.vec(&format!("{a}indexer.wk_gate_ape"), &ape, &[4, 128]);
        self.vec(&format!("{a}indexer.weights_proj.weight"), &w, &[16, DIM]);
    }

    fn delta(&mut self, a: &str) {
        for (n, rows) in [("q_proj", 1024), ("k_proj", 1024), ("v_proj", 1024), ("f_proj", 1024), ("g_proj", 1024)] {
            self.mat(&format!("{a}{n}.weight"), rows, DIM, TensorDtype::Q4TiledP);
        }
        let b = self.rng.normal(8 * DIM, self.spread * (DIM as f32).powf(-0.5));
        self.vec(&format!("{a}b_proj.weight"), &b, &[8, DIM]);
        for n in ["q", "k", "v"] {
            let w = self.rng.normal(1024 * 4, 0.6);
            self.vec(&format!("{a}{n}_conv1d.weight"), &w, &[1024, 1, 4]);
        }
        let log = self.rng.normal(8, 0.3);
        self.vec(&format!("{a}A_log"), &log, &[8]);
        // a channel forgets within some ten to some hundred positions
        let dt: Vec<f32> = self.rng.normal(1024, 1.0).iter().map(|x| x - 4.0).collect();
        self.vec(&format!("{a}dt_bias"), &dt, &[1024]);
        self.norm(&format!("{a}o_norm.weight"), 128);
        self.mat(&format!("{a}o_proj.weight"), DIM, 1024, TensorDtype::Q4TiledP);
    }

    /// SwiGLU whose factors reach past `limit` where there is one.
    fn bounded(&mut self, p: &str, inter: usize, up: TensorDtype, limit: f32) {
        if limit == 0.0 {
            return self.glu(p, inter, up);
        }
        let spread = self.spread;
        self.spread = LOUD;
        self.mat(&format!("{p}.gate_proj.weight"), inter, DIM, up);
        self.mat(&format!("{p}.up_proj.weight"), inter, DIM, up);
        self.spread = spread / (LOUD * LOUD);
        self.mat(&format!("{p}.down_proj.weight"), DIM, inter, TensorDtype::Q4TiledP);
        self.spread = spread;
    }

    /// `settled`: the biases alone say which experts a layer takes, so that no rounding changes the choice.
    fn layer(&mut self, l: usize, up: TensorDtype, settled: bool) {
        let p = format!("model.layers.{l}.");
        self.norm(&format!("{p}input_layernorm.weight"), DIM);
        self.norm(&format!("{p}post_attention_layernorm.weight"), DIM);
        let a = format!("{p}self_attn.");
        if KINDS[l] == 0 { self.latent(&a) } else { self.delta(&a) }
        let f = format!("{p}mlp");
        if l == 0 {
            return self.glu(&f, 384, TensorDtype::Q4TiledP);
        }
        let w = self.rng.normal(EXPERTS * DIM, 0.1);
        self.vec(&format!("{f}.gate.weight"), &w, &[EXPERTS, DIM]);
        let mut b = self.rng.normal(EXPERTS, 0.6);
        if settled {
            // more apart than two scores can be, in an order of the layer's own
            b.iter_mut().enumerate().for_each(|(e, b)| *b = ((e * 37 + l * 11) % EXPERTS) as f32 * 1.5);
        }
        self.vec(&format!("{f}.gate.e_score_correction_bias"), &b, &[EXPERTS]);
        self.bounded(&format!("{f}.shared_experts"), 128, TensorDtype::Q4TiledP, LIMITS[l]);
        for e in 0..EXPERTS {
            self.bounded(&format!("{f}.experts.{e}"), 128, up, LIMITS[l]);
        }
    }
}

/// The small model as the card takes it, as the host does, and with weights a rounding away.
fn build(up: TensorDtype, spread: f32, settled: bool) -> Vec<Side> {
    let n = KINDS.len();
    let tc = json!({
        "vocab_size": VOCAB, "hidden_size": DIM, "intermediate_size": 384, "moe_intermediate_size": 128, "num_hidden_layers": n,
        "num_attention_heads": 8, "head_dim": 128, "short_conv_kernel_size": 4, "kda_lower_bound": -5.0, "layer_group_size": KINDS,
        "routed_scaling_factor": 2.5, "kv_lora_rank": 64, "q_lora_rank": 256, "qk_rope_head_dim": 64, "qk_nope_head_dim": 128, "v_head_dim": 128,
        "num_experts": EXPERTS, "num_experts_per_tok": 4, "n_group": 4, "topk_group": 2, "rms_norm_eps": 1e-6, "index_topk": TOPK,
        "index_compress_ratio": 4, "index_head_dim": 128, "index_n_heads": 16, "first_k_dense_replace": 1, "rope_theta": 20000000.0,
        "mrope_section": [8, 12, 12], "expert_swiglu_limit_list": LIMITS, "share_expert_swiglu_limit_list": LIMITS,
    });
    let arch: ModelArch = serde_json::from_value(json!({
        "arch_name": "bailing_hybrid", "hidden_size": DIM, "intermediate_size": 384, "num_layers": n, "num_attention_heads": 8, "num_kv_heads": 8,
        "head_dim": 192, "v_head_dim": 128, "vocab_size": VOCAB, "layer_types": vec!["FullAttention"; n], "rms_norm_eps": 1e-6,
        "rope_theta": 20000000.0, "max_position_embeddings": 4096, "linear_conv_kernel_dim": null, "linear_num_key_heads": null,
        "linear_num_value_heads": null,
        "moe": { "num_experts": EXPERTS, "top_k": 4, "moe_intermediate_size": 128, "norm_topk_prob": true,
            "shared_expert_intermediate_size": 128, "router_sigmoid": true, "routed_scaling_factor": 2.5 },
    }))
    .unwrap();
    let (mut w, paths) = Files::new(&format!("ling3_card_{up:?}"), spread);
    w.mat("model.embed_tokens.weight", VOCAB, DIM, TensorDtype::Q8_2f);
    w.mat("lm_head.weight", VOCAB, DIM, TensorDtype::Q8_2f);
    w.norm("model.norm.weight", DIM);
    for l in 0..n {
        w.layer(l, up, settled);
    }
    let header: CmfHeader = serde_json::from_value(json!({
        "format": "cmf", "version": cortiq_core::CMF_VERSION, "arch": arch, "quant_type": QuantType::F32, "provenance": { "bailing_hybrid": { "text_config": tc } },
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
    let other: Vec<u32> = ids.iter().map(|&i| (i * 7 + 3) % VOCAB as u32).collect();
    // where the choice of 4 from 128 hangs on a rounding, and the state carries what came of it, a prompt's f16 rows leave the host's
    // numbers as far as the host's own weights a rounding away do: there the card is held to that, and to small numbers where the
    // choice is settled
    for (up, settled) in [TensorDtype::Q4TiledP, TensorDtype::Q2TiledP].into_iter().flat_map(|up| [(up, true), (up, false)]) {
        if !which.is_empty() && (which == "q2tp") != (up == TensorDtype::Q2TiledP) {
            continue;
        }
        let mut files = build(up, SMALL, settled);
        let sides = files.split_off(1);
        let mut card = files.remove(0);
        let all = |ids: &[u32]| -> Vec<Vec<f32>> {
            let _off = gpu::pause_gpu();
            sides.iter().map(|s| glm_loop::all_logits(&s.g, &s.layers, &s.cfg, &mut State::new(&s.cfg, KINDS.len()), ids, Some(&pool), None)).collect()
        };
        let long: Vec<u32> = ids.iter().chain(&other).chain(&ids[..90]).copied().collect();
        let (want, told, long_told) = (all(&ids), all(&other), all(&long));
        let rows = |a: usize, b: usize| part(&want, a, b);
        // the last one with a host so slow that all experts without a place go over the bus (CUDA; elsewhere there is no such choice)
        let turns = [("100000", "2048", ""), ("260", "2048", ""), ("260", "128", ""), ("260", "2048", "100000")];
        let cuda = std::env::var("CMF_GPU").as_deref() == Ok("cuda");
        for (slots, span, slow) in turns.into_iter().take(if cuda { 4 } else { 3 }) {
            set("CMF_GLM_SLOTS", slots);
            set("CMF_GLM_ROWS", span);
            set("CMF_GLM_HOST_US", slow);
            // a model of its own: the stack is built again
            if span != "2048" || slots != "100000" {
                card = build(up, SMALL, settled).into_iter().next().unwrap();
            }
            let tag = |t: &str| format!("{up:?}{}, {slots} places, {span} rows{}: {t}", if settled { " settled" } else { "" }, if slow.is_empty() { "" } else { ", by the bus" });
            let mut id = 1u64 << 40;
            let mut fresh = || {
                id += 1;
                Card { s: &card, id }
            };
            let c = fresh();
            let got: Vec<f32> = (0..45).flat_map(|p| c.run(&ids[p..p + 1], p, 1)).collect();
            check(&tag("a token at a time"), &got, rows(0, 45), false, true);
            let c = fresh();
            let got: Vec<f32> = (0..48).step_by(8).flat_map(|p| c.run(&ids[p..p + 8], p, 8)).collect();
            check(&tag("eight at a time"), &got, rows(0, 48), false, true);
            // past where the index begins to choose, in blocks and across them
            let c = fresh();
            let got: Vec<f32> = (0..225).step_by(5).flat_map(|p| c.run(&ids[p..p + 5], p, 5)).collect();
            check(&tag("five at a time, a long way"), &got, rows(0, 225), true, true);
            for n in [9, 62, 150, 163, 164, 167, 230, 330] {
                let got = fresh().run(&ids[..n], 0, 1);
                check(&tag(&format!("a prompt of {n}")), &got, rows(n - 1, n), n > TOPK, settled);
            }
            let c = fresh();
            c.run(&ids[..123], 0, 0);
            let got = c.run(&ids[123..301], 123, 1);
            check(&tag("a prompt in two parts"), &got, rows(300, 301), true, settled);
            let got: Vec<f32> = (301..325).flat_map(|p| c.run(&ids[p..p + 1], p, 1)).collect();
            check(&tag("tokens after it"), &got, rows(301, 325), true, settled);
            // back to where the prompt ended, by three
            let got: Vec<f32> = (301..328).step_by(3).flat_map(|p| c.run(&ids[p..p + 3], p, 3)).collect();
            check(&tag("back behind the prompt, three at a time"), &got, rows(301, 328), true, settled);
            // it cannot go to another place, and says so
            let no = gpu::glm_loop_forward(&card.g, &card.layers, &card.cfg, c.id, &ids[310..311], 310, 1, &mut Vec::new(), None);
            assert_eq!(no, Err(No::Seat), "{}", tag("back to nowhere"));
            assert!(!gpu::glm_loop_holds(c.id));
            // four conversations at once, twice: (text, its prompt, up to where, rows of a step)
            let plan = [(&ids, &want, 60, 110, 1), (&other, &told, 299, 325, 1), (&other, &told, 0, 60, 2), (&ids, &want, 200, 245, 3)];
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
                    check(&tag(&format!("conversation {i} {what}")), got, part(want, prompt, end), end > TOPK, settled || prompt == 0);
                }
            }
            if span == "2048" {
                beside(&tag, &card, (&ids, &want), (&long, &long_told), settled);
            }
            // through the host's side of it: more texts at once than the card has seats, and drafts that are never tried
            let (alone, held) = greedy(&card, &ids[..70], 40, true);
            assert_eq!(held, 0, "a draft with a state that cannot go back");
            let (card, ids, other) = (&card, &ids, &other);
            let texts: Vec<Vec<u32>> = std::thread::scope(|s| {
                let t: Vec<_> = (0..9).map(|i| if i % 2 == 0 { &ids[..70] } else { &other[..70] }).map(|p| s.spawn(move || greedy(card, p, 40, true).0)).collect();
                t.into_iter().map(|t| t.join().unwrap()).collect()
            });
            let same = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(a, b)| a == b).count();
            println!("[{}]: tokens as alone, of 40: {:?}", tag("nine texts at once"), texts.iter().enumerate().map(|(i, t)| same(t, if i % 2 == 0 { &alone } else { &texts[1] })).collect::<Vec<_>>());
            // the next question of a conversation: its history goes on from the mark, and says the same as a new one
            let mut st = State::new(&card.cfg, KINDS.len());
            let mut lg = Vec::new();
            glm_loop::forward_prompt(&card.g, &card.layers, &card.cfg, &mut st, &ids[..200], 0, None, &mut lg, None);
            for p in 200..210 {
                glm_loop::forward_token(&card.g, &card.layers, &card.cfg, &mut st, other[p], p, None, &mut lg, true, None);
            }
            assert_eq!(glm_loop::cached_prefix(&mut st, &ids[..300]), 200, "{}", tag("the mark"));
            glm_loop::forward_prompt(&card.g, &card.layers, &card.cfg, &mut st, &ids[200..300], 200, None, &mut lg, None);
            check(&tag("the next question"), &lg, rows(299, 300), true, settled);
            println!("places {:?}", gpu::glm_loop_stats());
        }
    }
    assert_eq!(BAD.load(std::sync::atomic::Ordering::Relaxed), 0, "checks failed");
}
