//! Hy4-flash (`hy_v4_flash`) on the CUDA stack and on the wgpu graphs against the host engine: a small random model in the
//! tiled codecs on the card, the same numbers as f32 on the host. The conversations go past the sliding window (its rows are
//! a ring on the card, and the learned sink stays in the sum when the first rows have left) and past the index's dense range.
//!
//!     CMF_GPU=cuda cargo test --release -p cortiq-engine --features cuda --test hy4_card -- --nocapture
//!     CMF_GPU=wgpu cargo test --release -p cortiq-engine --features gpu --test hy4_card -- --nocapture

#![cfg(any(feature = "cuda", feature = "gpu"))]

#[path = "common/tiled_synth.rs"]
mod tiled_synth;

use cortiq_core::CmfModel;
use cortiq_core::format::{CmfHeader, CmfStreamWriter};
use cortiq_core::quant::{dequant_q2tp, dequant_q4tp, dequant_q8_2f, encode_q8_2f};
use cortiq_core::types::{ModelArch, QuantType, TensorDtype};
use cortiq_engine::gpu;
use cortiq_engine::hy4::{self, Cfg, Globals, Layer, State};
use cortiq_engine::pool::Pool;
use serde_json::json;
use std::sync::Arc;
use tiled_synth::{encode_q2tp_synth, encode_q4tp_synth};

const DIM: usize = 256;
const HC: usize = 4;
const VOCAB: usize = 512;
const EXPERTS: usize = 24;
const LATENT: usize = 128;
const LORA: usize = 64;
const RANK: usize = 128;
const WINDOW: usize = 128;
/// Positions a sparse layer reads whole.
const DENSE: usize = 256;
/// Layer 0 dense and sparse attention, 1 with an Engram table, then three that slide and a sparse one.
const SLIDES: [bool; 6] = [false, false, true, true, true, false];

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        (self.0 ^= self.0 << 13, self.0 ^= self.0 >> 7, self.0 ^= self.0 << 17);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Normal numbers of spread `s`.
    fn normal(&mut self, n: usize, s: f32) -> Vec<f32> {
        (0..n).map(|_| ((0..12).map(|_| self.next()).sum::<f32>() - 6.0) * s).collect()
    }
}

/// The two files: as the card takes it, and its numbers as f32.
struct Two {
    tiled: CmfStreamWriter,
    plain: CmfStreamWriter,
    rng: Rng,
}

impl Two {
    fn raw(&mut self, name: &str, dtype: TensorDtype, shape: &[usize], b: &[u8]) {
        self.tiled.push(name, dtype, shape, b).unwrap();
        self.plain.push(name, dtype, shape, b).unwrap();
    }

    fn vec(&mut self, name: &str, shape: &[usize], v: &[f32]) {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.raw(name, TensorDtype::F32, shape, &b);
    }

    /// Random numbers of spread `s` about `mean`.
    fn rand(&mut self, name: &str, shape: &[usize], mean: f32, s: f32) {
        let v: Vec<f32> = self.rng.normal(shape.iter().product(), s).iter().map(|x| mean + x).collect();
        self.vec(name, shape, &v);
    }

    fn norm(&mut self, name: &str, n: usize) {
        self.rand(name, &[n], 1.0, 0.2);
    }

    fn mat(&mut self, name: &str, rows: usize, cols: usize, dtype: TensorDtype) {
        let v = self.rng.normal(rows * cols, 0.5 * (cols as f32).powf(-0.5));
        let mut back = vec![0f32; rows * cols];
        let packed = match dtype {
            TensorDtype::Q4TiledP => {
                let b = encode_q4tp_synth(&v, rows, cols);
                dequant_q4tp(&b, rows, cols, &mut back);
                b
            }
            TensorDtype::Q2TiledP => {
                let b = encode_q2tp_synth(&v, rows, cols);
                dequant_q2tp(&b, rows, cols, &mut back);
                b
            }
            _ => {
                let b = encode_q8_2f(&v, rows, cols);
                dequant_q8_2f(&b, rows, cols, &mut back);
                b
            }
        };
        self.tiled.push(name, dtype, &[rows, cols], &packed).unwrap();
        let b: Vec<u8> = back.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.plain.push(name, TensorDtype::F32, &[rows, cols], &b).unwrap();
    }

    /// Gate, up and down of a feed-forward layer `width` wide.
    fn glu(&mut self, p: &str, width: usize, inter: usize, up: TensorDtype, down: TensorDtype) {
        self.mat(&format!("{p}gate_proj.weight"), inter, width, up);
        self.mat(&format!("{p}up_proj.weight"), inter, width, up);
        self.mat(&format!("{p}down_proj.weight"), width, inter, down);
    }

    fn streams(&mut self, p: &str) {
        self.rand(&format!("{p}.fn"), &[2 * HC, HC * DIM], 0.0, 0.05);
        self.rand(&format!("{p}.base"), &[2 * HC], 0.0, 0.3);
        self.vec(&format!("{p}.scale"), &[2], &[0.8, 1.2]);
    }

    /// `rest`: everything but the experts; `up`: the experts' first matrices.
    fn layer(&mut self, li: usize, rest: TensorDtype, up: TensorDtype) {
        let p = format!("model.layers.{li}.");
        self.streams(&format!("{p}attn_hc"));
        self.streams(&format!("{p}ffn_hc"));
        self.norm(&format!("{p}input_layernorm.weight"), DIM);
        self.norm(&format!("{p}post_attention_layernorm.weight"), DIM);
        let (a, nh) = (format!("{p}self_attn."), if SLIDES[li] { 8 } else { 4 });
        self.mat(&format!("{a}q_a_proj.weight"), RANK, DIM, rest);
        self.norm(&format!("{a}q_a_layernorm.weight"), RANK);
        self.mat(&format!("{a}q_b_proj.weight"), nh * 256, RANK, rest);
        self.mat(&format!("{a}kv_a_proj_with_mqa.weight"), LORA + 64, DIM, rest);
        self.norm(&format!("{a}kv_a_layernorm.weight"), LORA);
        self.mat(&format!("{a}kv_b_proj.weight"), nh * (192 + 256), LORA, rest);
        self.mat(&format!("{a}gate_proj.weight"), nh * 256, DIM, rest);
        self.mat(&format!("{a}o_proj.weight"), DIM, nh * 256, rest);
        self.norm(&format!("{a}post_proj_norm.weight"), DIM);
        // large beside the scores: a sink that is lost shows
        self.rand(&format!("{a}sinks"), &[nh], 4.5, 0.5);
        if !SLIDES[li] {
            let i = format!("{a}indexer.");
            self.mat(&format!("{i}query_projection.weight"), 16 * 128, RANK, rest);
            self.rand(&format!("{i}head_weight_projection.weight"), &[16, DIM], 0.0, 0.1);
            self.rand(&format!("{i}token_key_projection.weight"), &[128, DIM], 0.0, 0.06);
            self.norm(&format!("{i}token_key_norm.weight"), 128);
            self.rand(&format!("{i}key_value_projection.weight"), &[128, 128], 0.0, 0.09);
            self.rand(&format!("{i}key_gate_projection.weight"), &[128, 128], 0.0, 0.09);
            self.norm(&format!("{i}key_norm.weight"), 128);
            self.rand(&format!("{i}intra_group_ape"), &[4, 128], 0.0, 0.1);
        }
        let m = format!("{p}mlp.");
        if li == 0 {
            self.glu(&m, DIM, 384, rest, rest);
            self.norm(&format!("{m}post_fc2_norm.weight"), DIM);
        } else {
            self.rand(&format!("{m}gate.weight"), &[EXPERTS, DIM], 0.0, 0.1);
            // spread wide: near ties of a random router would fall the other way at the smallest rounding
            self.rand(&format!("{m}gate.e_score_correction_bias"), &[EXPERTS], 0.0, 0.6);
            self.mat(&format!("{m}latent_down.weight"), LATENT, DIM, rest);
            self.mat(&format!("{m}latent_up.weight"), DIM, LATENT, rest);
            self.glu(&format!("{m}shared_experts."), DIM, 128, rest, rest);
            self.norm(&format!("{m}combine_output_norm.weight"), DIM);
            for e in 0..EXPERTS {
                self.glu(&format!("{m}experts.{e}."), LATENT, 128, up, TensorDtype::Q4TiledP);
            }
        }
        if li == 1 {
            self.engram(&format!("{p}engram."), rest);
        }
    }

    /// Two heads of word pairs and two of triples, 32 values a head.
    fn engram(&mut self, d: &str, rest: TensorDtype) {
        let rows = 101 + 103 + 107 + 109;
        let table: Vec<u8> = (0..rows * 32).map(|_| ((self.rng.next() * 40.0) as u8 + 20) | if self.rng.next() < 0.5 { 0x80 } else { 0 }).collect();
        self.raw(&format!("{d}table"), TensorDtype::U8, &[rows, 32], &table);
        let scale: Vec<u8> = self.rng.normal(rows, 0.1).iter().flat_map(|x| (((1.0 + x).to_bits() >> 16) as u16).to_le_bytes()).collect();
        self.raw(&format!("{d}table_scale"), TensorDtype::Bf16, &[rows], &scale);
        let lookup: Vec<u8> = (0..VOCAB as u32).flat_map(|i| (i * 7 % 400).to_le_bytes()).collect();
        self.raw(&format!("{d}lookup"), TensorDtype::U32, &[VOCAB], &lookup);
        self.rand(&format!("{d}head_norms"), &[4, 32], 1.0, 0.2);
        for j in 0..HC {
            self.mat(&format!("{d}key_projs.{j}.weight"), DIM, 128, rest);
            self.rand(&format!("{d}key_projs.{j}.bias"), &[DIM], 0.0, 0.05);
            self.norm(&format!("{d}norm_key.{j}.weight"), DIM);
            self.norm(&format!("{d}norm_query.{j}.weight"), DIM);
        }
        self.mat(&format!("{d}value_proj.weight"), DIM, 128, rest);
        self.rand(&format!("{d}value_proj.bias"), &[DIM], 0.0, 0.05);
        self.rand(&format!("{d}pre_gamma"), &[DIM], 0.3, 0.05);
        self.rand(&format!("{d}hc_scales"), &[HC, DIM], 0.2, 0.05);
    }
}

struct Side {
    g: Arc<Globals>,
    layers: Arc<Vec<Layer>>,
    cfg: Arc<Cfg>,
}

impl Side {
    fn state(&self) -> State {
        // the parts are the model's, the state is a new one
        hy4::load(&self.g.model, &self.g.model.header.arch).unwrap().3
    }
}

/// The small model twice.
fn build(rest: TensorDtype, up: TensorDtype) -> [Side; 2] {
    let n = SLIDES.len();
    let kinds: Vec<&str> = SLIDES.iter().map(|&s| if s { "sliding_attention" } else { "deepseek_sparse_attention" }).collect();
    let mlp: Vec<&str> = (0..n).map(|l| if l == 0 { "dense" } else { "sparse" }).collect();
    let tc = json!({
        "hc_mult": HC, "hc_eps": 1e-6, "hc_magnitude": 2.0, "sliding_window": WINDOW, "layer_types": kinds, "mlp_layer_types": mlp,
        "rope_parameters": { "sliding_attention": { "rope_theta": 10000.0 }, "deepseek_sparse_attention": { "rope_theta": 10000000.0 } },
        "compressed_indexer_num_attention_heads": 16, "compressed_indexer_head_dim": 128, "compressed_indexer_compress_ratio": 4,
        "compressed_indexer_group_topk": DENSE / 4, "num_experts_per_tok": 4, "routed_scaling_factor": 2.0, "swiglu_limit": 10.0,
        "routed_expert_hidden_size": LATENT, "engram_pad_id": 2, "engram_max_ngram_size": 3, "engram_n_head_per_ngram": 2,
        "engram": { "1": { "layer_id": 2, "multipliers": [1000003, 998244353, 754974721] } },
        "engram_layer_head_vocab_sizes": { "2": [[101, 103], [107, 109]] },
    });
    let arch: ModelArch = serde_json::from_value(json!({
        "arch_name": hy4::ARCH_NAME, "hidden_size": DIM, "intermediate_size": 384, "num_layers": n, "num_attention_heads": 4, "num_kv_heads": 4,
        "head_dim": 256, "v_head_dim": 256, "vocab_size": VOCAB, "layer_types": vec!["FullAttention"; n], "rms_norm_eps": 1e-5,
        "rope_theta": 10000000.0, "rope_local_base_freq": 10000.0, "sliding_window": WINDOW, "attention_sink": true,
        "attention_heads_per_layer": SLIDES.map(|s| if s { 8 } else { 4 }), "max_position_embeddings": 4096,
        "linear_conv_kernel_dim": null, "linear_num_key_heads": null, "linear_num_value_heads": null,
        "mla": { "kv_lora_rank": LORA, "qk_rope_head_dim": 64, "qk_nope_head_dim": 192, "v_head_dim": 256, "q_lora_rank": RANK },
        "moe": { "num_experts": EXPERTS, "top_k": 4, "moe_intermediate_size": 128, "norm_topk_prob": true,
            "shared_expert_intermediate_size": 128, "router_sigmoid": true, "routed_scaling_factor": 2.0 },
    }))
    .unwrap();
    let at = |k: &str| std::env::temp_dir().join(format!("hy4_card_{}_{up:?}_{k}.cmf", std::process::id()));
    let paths = [at("tiled"), at("plain")];
    let mut w = Two { tiled: CmfStreamWriter::new(&paths[0], 1 << 18).unwrap(), plain: CmfStreamWriter::new(&paths[1], 1 << 18).unwrap(), rng: Rng(0x5EED_CAFE_BEEF_4321) };
    w.mat("model.embed_tokens.weight", VOCAB, DIM, TensorDtype::Q8_2f);
    w.mat("lm_head.weight", VOCAB, DIM, TensorDtype::Q8_2f);
    w.norm("model.norm.weight", DIM);
    w.rand("model.hc_head.fn", &[HC, HC * DIM], 0.0, 0.05);
    w.rand("model.hc_head.base", &[HC], 0.0, 0.3);
    w.vec("model.hc_head.scale", &[1], &[1.0]);
    for l in 0..n {
        w.layer(l, rest, up);
    }
    let header: CmfHeader = serde_json::from_value(json!({
        "format": "cmf", "version": cortiq_core::CMF_VERSION, "arch": arch, "quant_type": QuantType::F32,
        "provenance": { "hy4_flash": { "text_config": tc, "rope_layout": "half_split" } },
    }))
    .unwrap();
    w.tiled.finish(&header, None, None).unwrap();
    w.plain.finish(&header, None, None).unwrap();
    paths.map(|p| {
        let model = Arc::new(CmfModel::open(&p).unwrap());
        let _ = std::fs::remove_file(&p);
        let (g, layers, cfg, _) = hy4::load(&model, &arch).unwrap();
        Side { g, layers, cfg }
    })
}

/// A conversation on the card.
struct Talk<'a> {
    s: &'a Side,
    st: State,
    pos: usize,
}

impl Talk<'_> {
    /// `ids[self.pos..to]` as a prompt; the logits of its last row.
    fn read(&mut self, ids: &[u32], to: usize) -> Vec<f32> {
        let mut lg = Vec::new();
        let n = hy4::forward_prompt(&self.s.g, &self.s.layers, &self.s.cfg, &mut self.st, &ids[self.pos..to], self.pos, None, &mut lg);
        assert_eq!(n, to - self.pos, "the card did not take rows {}..{to}", self.pos);
        self.pos = to;
        lg
    }

    /// The same a token at a time; the logits of each.
    fn step(&mut self, ids: &[u32], to: usize) -> Vec<f32> {
        let (mut all, mut lg) = (Vec::new(), Vec::new());
        for p in self.pos..to {
            hy4::forward_token(&self.s.g, &self.s.layers, &self.s.cfg, &mut self.st, ids[p], p, None, &mut lg, true);
            all.extend_from_slice(&lg);
        }
        self.pos = to;
        all
    }
}

/// The rows' errors over the reference's spread. `choice`: past the index's dense range, where a random model has near ties
/// at every choice and one that falls the other way is seen in all that follows: the host itself, its embeddings moved by
/// 4e-4 each (the cards' rounding, by what it does before), has 7e-3 there and 0.3 at worst. A card that kept two of the
/// index's matrices in eight bits had 8e-2, and other best tokens in 6 rows of 40.
fn check(bad: &mut usize, label: &str, got: &[f32], want: &[f32], choice: bool) {
    assert_eq!(got.len(), want.len(), "[{label}]");
    let best = |r: &[f32]| r.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    let (mut errs, mut same) = (Vec::new(), 0);
    for (g, w) in got.chunks_exact(VOCAB).zip(want.chunks_exact(VOCAB)) {
        assert!(g.iter().all(|x| x.is_finite()), "[{label}] numbers that are none");
        let sq = |f: &dyn Fn(usize) -> f32| (0..VOCAB).map(|i| f(i) * f(i)).sum::<f32>().sqrt();
        errs.push(sq(&|i| g[i] - w[i]) / sq(&|i| w[i]));
        same += usize::from(best(g) == best(w));
    }
    let n = errs.len();
    errs.sort_by(f32::total_cmp);
    let (mid, worst, few) = if choice { (if n > 8 { 2e-2 } else { 0.1 }, 0.6, n / 10) } else { (1e-2, 0.3, n / 16) };
    let fails = errs[n / 2] >= mid || errs[n - 1] >= worst || same + 1 + few < n;
    println!("hy4 [{label}]: median {:.2e}, worst {:.2e}, best tokens {same}/{n}{}", errs[n / 2], errs[n - 1], if fails { "  !!" } else { "" });
    *bad += usize::from(fails);
}

#[test]
fn the_card_answers_as_the_host() {
    if !matches!(std::env::var("CMF_GPU").as_deref(), Ok("cuda" | "wgpu")) {
        eprintln!("skipped: CMF_GPU=cuda or CMF_GPU=wgpu runs it");
        return;
    }
    let _ = tracing_subscriber::fmt().with_env_filter(tracing_subscriber::EnvFilter::from_default_env()).with_writer(std::io::stderr).try_init();
    // rows of a prompt a pass takes; None: the backend's own number
    let chunk = |n: Option<&str>| {
        // SAFETY: the only test of this binary, and no thread of the engine reads the environment meanwhile
        unsafe {
            match n {
                Some(n) => std::env::set_var("CMF_HY4_PROMPT_CHUNK", n),
                None => std::env::remove_var("CMF_HY4_PROMPT_CHUNK"),
            }
        }
    };
    let pool = Pool::new(8);
    let ids: Vec<u32> = (0..720u32).map(|i| (i * i * 31 + i * 17 + 5) % VOCAB as u32).collect();
    let other: Vec<u32> = ids.iter().map(|&i| (i * 7 + 3) % VOCAB as u32).collect();
    let mut bad = 0;
    for (rest, up) in [(TensorDtype::Q8_2f, TensorDtype::Q4TiledP), (TensorDtype::Q4TiledP, TensorDtype::Q2TiledP)] {
        let [card, host] = build(rest, up);
        let told = [&ids, &other].map(|text| {
            let _off = gpu::pause_gpu();
            let (mut st, mut all, mut lg) = (host.state(), Vec::new(), Vec::new());
            for (p, &t) in text.iter().enumerate() {
                hy4::forward_token(&host.g, &host.layers, &host.cfg, &mut st, t, p, Some(&pool), &mut lg, true);
                all.extend_from_slice(&lg);
            }
            all
        });
        let rows = |t: usize, a: usize, b: usize| &told[t][a * VOCAB..b * VOCAB];
        let tag = |t: &str| format!("{up:?}: {t}");
        let fresh = || Talk { s: &card, st: card.state(), pos: 0 };
        // the window is full from row 128 on, its first rows leave the first block of keys at 192, the ring turns at 256
        for size in [None, Some("40")] {
            chunk(size);
            let size = size.unwrap_or("its own size");
            let mut t = fresh();
            check(&mut bad, &tag(&format!("a prompt of 60, chunks of {size}")), &t.read(&ids, 60), rows(0, 59, 60), false);
            check(&mut bad, &tag("tokens to the dense range's end"), &t.step(&ids, DENSE), rows(0, 60, DENSE), false);
            check(&mut bad, &tag("tokens past it"), &t.step(&ids, 300), rows(0, DENSE, 300), true);
            let mut t = fresh();
            check(&mut bad, &tag(&format!("a prompt of 250, chunks of {size}")), &t.read(&ids, 250), rows(0, 249, 250), false);
            check(&mut bad, &tag("tokens after it"), &t.step(&ids, DENSE), rows(0, 250, DENSE), false);
            let mut t = fresh();
            check(&mut bad, &tag(&format!("a prompt of 640, chunks of {size}")), &t.read(&ids, 640), rows(0, 639, 640), true);
            check(&mut bad, &tag("tokens after it"), &t.step(&ids, 680), rows(0, 640, 680), true);
            check(&mut bad, &tag("the next turn"), &t.read(&ids, 720), rows(0, 719, 720), true);
        }
        // two conversations by turns
        chunk(None);
        let (mut a, mut b) = (fresh(), fresh());
        (a.read(&ids, 100), b.read(&other, 40));
        let (mut ga, mut gb) = (Vec::new(), Vec::new());
        for i in 0..100 {
            ga.extend(a.step(&ids, 101 + i));
            gb.extend(b.step(&other, 41 + i));
        }
        check(&mut bad, &tag("the first of two"), &ga, rows(0, 100, 200), false);
        check(&mut bad, &tag("the second of two"), &gb, rows(1, 40, 140), false);
        // room for half of the experts: Vulkan and DX12 keep them in system memory, a part under slots on the card, and a
        // prompt copies each layer's to the card whole
        if std::env::var("CMF_GPU").as_deref() == Ok("wgpu") && !cfg!(target_os = "macos") {
            let before = gpu::experts_in_system_memory();
            let mut mb = card.g.model.tensors.iter().map(|t| t.nbytes as u64).sum::<u64>() >> 20;
            let card = loop {
                // SAFETY: as above
                unsafe { std::env::set_var("CMF_GRAPH_LIVE_MB", mb.to_string()) };
                let [card, _] = build(rest, up);
                Talk { s: &card, st: card.state(), pos: 0 }.read(&ids, 3);
                if gpu::experts_in_system_memory() > before {
                    break card;
                }
                mb = mb.checked_sub(1).filter(|&m| m > 0).expect("a budget that sends experts to system memory");
            };
            println!("hy4 [{up:?}: {} KB of experts in system memory, {mb} MB for the weights]", (gpu::experts_in_system_memory() - before) >> 10);
            let fresh = || Talk { s: &card, st: card.state(), pos: 0 };
            for n in [3, 60, 250] {
                let mut t = fresh();
                check(&mut bad, &tag(&format!("experts past the card, a prompt of {n}")), &t.read(&ids, n), rows(0, n - 1, n), false);
                check(&mut bad, &tag("experts past the card, tokens after it"), &t.step(&ids, n + 6), rows(0, n, n + 6), false);
            }
            let mut t = fresh();
            check(&mut bad, &tag("experts past the card, a prompt of 640"), &t.read(&ids, 640), rows(0, 639, 640), true);
            check(&mut bad, &tag("experts past the card, tokens after it"), &t.step(&ids, 680), rows(0, 640, 680), true);
            // SAFETY: as above
            unsafe { std::env::remove_var("CMF_GRAPH_LIVE_MB") };
        }
        // four at once, a few rows a step: a CUDA card takes them in common passes, each at its own place in its own text,
        // one past the dense range before the others
        if std::env::var("CMF_GPU").as_deref() != Ok("cuda") {
            continue;
        }
        let talks: Vec<_> = [(0usize, 200usize), (1, 40), (0, 130), (1, 254)].into_iter().map(|(t, at)| (t, at, fresh())).collect();
        let said: Vec<(usize, usize, Vec<f32>)> = std::thread::scope(|sc| {
            let runs: Vec<_> = talks
                .into_iter()
                .enumerate()
                .map(|(i, (t, at, mut talk))| {
                    let text = if t == 0 { &ids } else { &other };
                    sc.spawn(move || {
                        talk.read(text, at);
                        let (mut p, mut all, mut lg) = (at, Vec::new(), Vec::new());
                        while p < at + 90 {
                            // a step ends where the dense range does, as the drafts' do
                            let n = (1 + (p + i) % 4).min(if p < DENSE { DENSE - p } else { 4 });
                            let s = talk.s;
                            hy4::step_rows(&s.g, &s.layers, &s.cfg, &mut talk.st, &text[p..p + n], &mut lg, None).expect("a step on the card");
                            all.extend_from_slice(&lg);
                            p += n;
                        }
                        (t, at, all)
                    })
                })
                .collect();
            runs.into_iter().map(|r| r.join().unwrap()).collect()
        });
        for (t, at, all) in said {
            let n = all.len() / VOCAB;
            check(&mut bad, &tag(&format!("one of four, from {at}")), &all, rows(t, at, at + n), at + n > DENSE);
        }
    }
    assert_eq!(bad, 0, "checks failed");
}
