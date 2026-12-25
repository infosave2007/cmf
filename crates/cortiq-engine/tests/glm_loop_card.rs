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

#[path = "common/tiled_synth.rs"]
mod tiled_synth;

use cortiq_core::CmfModel;
use cortiq_core::format::{CmfHeader, CmfStreamWriter};
use cortiq_core::quant::{dequant_q2tp, dequant_q4tp, dequant_q8_2f, encode_q8_2f};
use cortiq_core::types::{ModelArch, QuantType, TensorDtype};
use cortiq_engine::glm_loop::{self, Cfg, Globals, Layer, State};
use cortiq_engine::gpu;
use cortiq_engine::pool::Pool;
use serde_json::json;
use std::sync::Arc;
use tiled_synth::{encode_q2tp_synth, encode_q4tp_synth};

const DIM: usize = 256;
const VOCAB: usize = 512;
const EXPERTS: usize = 12;
const LAYERS: usize = 11;
/// The spread of the smaller weights: a stack of them passes a rounding on without making it much larger, so that the card's
/// errors have bounds of their own there. One of full size (1.0) makes some choices of experts and positions fall the other way at
/// a rounding, on the host as well: there the bound is what the host does itself.
const SMALL: f32 = 0.5;
/// What a rounding to f16, which the card's matrices go through, changes a number by.
const DUST: f32 = 1.0 / 4096.0;
/// So many roundings: which choice falls the other way, and how far that carries, differs from one to the next.
const ROUGH: usize = 4;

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

/// The files: as the card takes it, its numbers as f32, and those a rounding to f16 away, several times, for how far the model
/// itself carries such a difference.
struct Files {
    tiled: CmfStreamWriter,
    plain: CmfStreamWriter,
    rough: Vec<CmfStreamWriter>,
    rng: Rng,
    dust: Rng,
    /// Of the weights, over the root of a row's length.
    spread: f32,
}

impl Files {
    fn vec(&mut self, name: &str, v: &[f32], shape: &[usize]) {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        for f in [&mut self.tiled, &mut self.plain].into_iter().chain(&mut self.rough) {
            f.push(name, TensorDtype::F32, shape, &b).unwrap();
        }
    }

    /// Weights about one.
    fn norm(&mut self, name: &str, n: usize) {
        let v: Vec<f32> = self.rng.normal(n, 0.2).iter().map(|x| 1.0 + x).collect();
        self.vec(name, &v, &[n]);
    }

    fn mat(&mut self, name: &str, rows: usize, cols: usize, dtype: TensorDtype) {
        let v = self.rng.normal(rows * cols, self.spread * (cols as f32).powf(-0.5));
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
        for f in &mut self.rough {
            let dust = self.dust.normal(rows * cols, DUST);
            let b: Vec<u8> = back.iter().zip(dust).flat_map(|(x, d)| (x * (1.0 + d)).to_le_bytes()).collect();
            f.push(name, TensorDtype::F32, &[rows, cols], &b).unwrap();
        }
    }

    fn glu(&mut self, p: &str, inter: usize, up: TensorDtype) {
        self.mat(&format!("{p}.gate_proj.weight"), inter, DIM, up);
        self.mat(&format!("{p}.up_proj.weight"), inter, DIM, up);
        self.mat(&format!("{p}.down_proj.weight"), DIM, inter, TensorDtype::Q4TiledP);
    }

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

struct Side {
    g: Globals,
    layers: Vec<Layer>,
    cfg: Cfg,
    _file: File,
}

/// Goes with the model: a shelf of experts reads the file as long as it is used.
struct File(std::path::PathBuf);

impl Drop for File {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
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
    static BUILT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let b = BUILT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let at = |k: &str| std::env::temp_dir().join(format!("glm_loop_card_{}_{up:?}_{b}_{k}.cmf", std::process::id()));
    let paths: Vec<_> = ["tiled".into(), "plain".into()].into_iter().chain((0..ROUGH).map(|i| format!("rough{i}"))).map(|k: String| at(&k)).collect();
    let mut to = paths.iter().map(|p| CmfStreamWriter::new(p, 1 << 18).unwrap());
    let mut w = Files { tiled: to.next().unwrap(), plain: to.next().unwrap(), rough: to.collect(), rng: Rng(0x5EED_CAFE_BEEF_1234), dust: Rng(0xD057_D057_1234_5678), spread };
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
    w.tiled.finish(&header, None, None).unwrap();
    w.plain.finish(&header, None, None).unwrap();
    w.rough.into_iter().for_each(|f| f.finish(&header, None, None).map(|_| ()).unwrap());
    let side = |p: std::path::PathBuf| {
        let model = Arc::new(CmfModel::open(&p).unwrap());
        let (g, layers, cfg, _) = glm_loop::load(&model, &arch).unwrap();
        Side { g, layers, cfg, _file: File(p) }
    };
    paths.into_iter().map(side).collect()
}

struct Card<'a> {
    s: &'a Side,
    id: u64,
}

impl Card<'_> {
    /// `ids` at `pos`, the logits of the last `want` rows.
    fn run(&self, ids: &[u32], pos: usize, want: usize) -> Vec<f32> {
        let mut lg = Vec::new();
        assert!(gpu::glm_loop_forward(&self.s.g, &self.s.layers, &self.s.cfg, self.id, ids, pos, want, &mut lg, None).is_ok(), "the card did not take {} rows at {pos}", ids.len());
        assert_eq!(lg.len(), want * VOCAB);
        lg
    }
}

/// Checks that failed: all of them run first.
static BAD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The rows' errors over the reference's spread: the median and the worst below bounds, the same best tokens but a few.
/// `choice`: past the index's topk, where a random model has near ties at every choice and one that falls the other way is
/// seen in all that follows. `rough`: the host's own answers with weights a rounding away; the card may not be much further off than
/// the furthest of them.
fn check(label: &str, got: &[f32], (want, rough): (&[f32], Vec<&[f32]>), choice: bool, small: bool) {
    assert!(got.len() == want.len() && rough.iter().all(|r| r.len() == want.len()));
    let far = |g: &[f32], w: &[f32]| (g.iter().zip(w).map(|(g, w)| (g - w) * (g - w)).sum::<f32>() / w.iter().map(|w| w * w).sum::<f32>()).sqrt();
    let best = |r: &[f32]| r.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    let own: Vec<Vec<f32>> = rough
        .iter()
        .map(|r| {
            let mut e: Vec<f32> = r.chunks_exact(VOCAB).zip(want.chunks_exact(VOCAB)).map(|(r, w)| far(r, w)).collect();
            e.sort_by(f32::total_cmp);
            e
        })
        .collect();
    let own_same = rough.iter().map(|r| r.chunks_exact(VOCAB).zip(want.chunks_exact(VOCAB)).filter(|(r, w)| best(r) == best(w)).count()).min().unwrap();
    let (mut errs, mut same) = (Vec::new(), 0);
    for (g, w) in got.chunks_exact(VOCAB).zip(want.chunks_exact(VOCAB)) {
        assert!(g.iter().all(|x| x.is_finite()), "[{label}] numbers that are none");
        errs.push(far(g, w));
        same += usize::from(best(g) == best(w));
    }
    let n = errs.len();
    let mut sorted = errs.clone();
    sorted.sort_by(f32::total_cmp);
    let over = |v: &[f32]| v.iter().filter(|&&e| e > 0.1).count();
    let most = |i: usize| own.iter().map(|e| e[i]).fold(0.0, f32::max);
    let (own_mid, own_worst, own_over) = (most(n / 2), most(n - 1), own.iter().map(|e| over(e)).max().unwrap());
    println!("glm_loop [{label}]: median {:.2e}, worst {:.2e}, best tokens {same}/{n}, {} rows over 0.1; the host a rounding away: {:.2e}, {:.2e}, {}, best tokens {own_same}", sorted[n / 2], sorted[n - 1], over(&errs), own_mid, own_worst, own_over);
    if sorted[n - 1] > 0.1 {
        println!("  by row: {}", errs.iter().map(|e| format!("{e:.1e}")).collect::<Vec<_>>().join(" "));
    }
    let (mid, worst, few) = match (small, choice) {
        (true, true) => (0.1, 0.6, n / 4),
        (true, false) => (5e-3, 0.3, n / 16),
        _ => (f32::MAX, f32::MAX, n),
    };
    let bad = [
        (sorted[n / 2] >= mid, "median"),
        (sorted[n - 1] >= worst, "worst"),
        (same + 1 + few < n, "best tokens"),
        (sorted[n / 2] > 4.0 * own_mid, "median against the host's own"),
        (over(&errs) > own_over + n / 8 + 2, "rows over 0.1 against the host's own"),
        (same + n / 8 + 2 < own_same, "best tokens against the host's own"),
    ];
    for (is, what) in bad {
        if is {
            println!("  !! {what}");
            BAD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

fn greedy(s: &Side, prompt: &[u32], n: usize, drafts: bool) -> (Vec<u32>, usize) {
    let (mut st, mut lg) = (State::new(&s.cfg, s.layers.len()), Vec::new());
    glm_loop::forward_prompt(&s.g, &s.layers, &s.cfg, &mut st, prompt, 0, None, &mut lg, None);
    let mut ids = prompt.to_vec();
    let best = |r: &[f32]| r.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0))).unwrap().0 as u32;
    ids.push(best(&lg));
    let mut held = 0;
    while ids.len() < prompt.len() + n {
        let pos = ids.len() - 1;
        let r = if drafts { glm_loop::spec_round(&s.g, &s.layers, &s.cfg, &mut st, pos, &ids, 5, None, &|_| false, None) } else { None };
        match r {
            Some(r) => {
                held += r.accepted.len();
                ids.extend(&r.accepted);
                ids.push(r.bonus.unwrap());
            }
            None => {
                glm_loop::forward_token(&s.g, &s.layers, &s.cfg, &mut st, ids[pos], pos, None, &mut lg, true, None);
                ids.push(best(&lg));
            }
        }
    }
    ids.truncate(prompt.len() + n);
    (ids[prompt.len()..].to_vec(), held)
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
        fn part(of: &[Vec<f32>], a: usize, b: usize) -> (&[f32], Vec<&[f32]>) {
            (&of[0][a * VOCAB..b * VOCAB], of[1..].iter().map(|r| &r[a * VOCAB..b * VOCAB]).collect())
        }
        let rows = |a: usize, b: usize| part(&want, a, b);
        // another text, for conversations beside each other
        let other: Vec<u32> = ids.iter().map(|&i| (i * 7 + 3) % VOCAB as u32).collect();
        let told: Vec<Vec<f32>> = sides.iter().map(|s| all(s, &other)).collect();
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
