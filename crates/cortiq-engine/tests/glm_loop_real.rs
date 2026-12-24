//! A GLM-5.4 (`glm_loop`) file on the card against the same file on the host: real weights, a text of its own.
//!
//!     CMF_GLM_FILE=glm.cmf CMF_GPU=cuda|wgpu cargo test --release -p cortiq-engine --features cuda|gpu --test glm_loop_real -- --nocapture
//!
//! `CMF_GLM_TOKENS=N`: tokens of the text (96); of more than 512 only the last ones are compared. `CMF_GLM_TEXT=path`:
//! another text. `CMF_GLM_TIMES=N,N,...`: no host, the time of prompts of these lengths and of 64 tokens after each.
//! `CMF_GLM_WINDOWS=path`: no host, what the texts of a file of u32 (their number, their length, then their tokens) cost, for
//! a comparison with a reference's figures; eight tokens at a time, one at a time and as prompts. With `CMF_GLM_OUT=path`
//! eight at a time alone, and of every row three f32 there: what the next token costs, the best token, its chance.

#![cfg(any(feature = "cuda", feature = "gpu"))]

use cortiq_core::CmfModel;
use cortiq_engine::glm_loop::{self, Globals, Layer, State};
use cortiq_engine::gpu;
use cortiq_engine::pool::Pool;
use cortiq_engine::tokenizer::Tokenizer;
use std::sync::Arc;
use std::time::Instant;

fn best(r: &[f32]) -> usize {
    r.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0
}

/// What the text's next token costs on average, in nats.
fn nll(rows: &[f32], vocab: usize, next: &[u32]) -> f64 {
    let of = |(r, &t): (&[f32], &u32)| {
        let top = r.iter().copied().fold(f32::MIN, f32::max);
        r.iter().map(|&x| f64::from(x - top).exp()).sum::<f64>().ln() - f64::from(r[t as usize] - top)
    };
    rows.chunks_exact(vocab).zip(next).map(of).sum::<f64>() / next.len().max(1) as f64
}

/// How far two ways through a text on the card may be from each other, in the median of the rows. All 78 layers, 106 visits, make
/// much of little: with its norms a rounding to f16 away the host is 0.16 off its own answer after 24 tokens, as far as the card is
/// (0.16), and both have 7 of 9 best tokens (measured on a file with 16 experts a layer). Six of the layers stay below 6e-4.
const WAYS: f64 = 0.2;

/// The median and the worst relative error of the rows, and how many best tokens are the same. False: too far off. `own`: what the
/// host gives with its norms a rounding away, and the card may not be much further from `want` than that.
fn check(label: &str, got: &[f32], want: &[f32], own: Option<&[f32]>, vocab: usize, next: &[u32], secs: f64) -> bool {
    assert_eq!(got.len(), want.len());
    let far = |got: &[f32]| -> (Vec<f64>, usize) {
        let (mut errs, mut same) = (Vec::new(), 0);
        for (g, w) in got.chunks_exact(vocab).zip(want.chunks_exact(vocab)) {
            let far: f64 = g.iter().zip(w).map(|(a, b)| f64::from(a - b).powi(2)).sum();
            errs.push((far / w.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>()).sqrt());
            same += usize::from(best(g) == best(w));
        }
        (errs, same)
    };
    let sorted = |errs: &[f64]| {
        let mut s = errs.to_vec();
        s.sort_by(f64::total_cmp);
        s
    };
    let (errs, same) = far(got);
    let (n, s) = (errs.len(), sorted(&errs));
    let (a, b) = (nll(got, vocab, next), nll(want, vocab, next));
    print!("glm_loop_real [{label}]: median {:.2e}, worst {:.2e}, best tokens {same}/{n}, nll {a:.4} (against {b:.4}), {secs:.2} s", s[n / 2], s[n - 1]);
    let good = match own {
        Some(own) => {
            let (o, own_same) = far(own);
            let o = sorted(&o);
            println!("; the host a rounding away: median {:.2e}, worst {:.2e}, best tokens {own_same}/{n}, nll {:.4}", o[n / 2], o[n - 1], nll(own, vocab, next));
            s[n / 2] <= 4.0 * o[n / 2] && same + n / 8 + 2 >= own_same
        }
        None => {
            println!();
            s[n / 2] < WAYS && same * 10 >= n * 7
        }
    };
    if !(s[n - 1] < 0.1) {
        println!("  by row: {}", errs.iter().map(|e| format!("{e:.0e}")).collect::<Vec<_>>().join(" "));
    }
    good
}

#[test]
fn a_file_on_the_card_answers_as_on_the_host() {
    let Ok(path) = std::env::var("CMF_GLM_FILE") else {
        eprintln!("skipped: CMF_GLM_FILE=<a GLM-5.4 .cmf> runs it");
        return;
    };
    let _ = tracing_subscriber::fmt().with_env_filter(tracing_subscriber::EnvFilter::from_default_env()).with_writer(std::io::stderr).try_init();
    let env = |k: &str| std::env::var(k).ok();
    let text = env("CMF_GLM_TEXT").map_or_else(|| include_str!("../src/glm_loop.rs").to_string(), |p| std::fs::read_to_string(p).unwrap());
    let count = env("CMF_GLM_TOKENS").and_then(|v| v.parse().ok()).unwrap_or(96usize).max(32);
    let model = Arc::new(CmfModel::open(&path).unwrap());
    let ids = Tokenizer::from_bytes(model.vocab.as_ref().unwrap()).unwrap().encode(&text);
    let ids: Vec<u32> = ids.into_iter().take(count).collect();
    let n = ids.len();
    // the prompt, and the first row whose logits the host gives
    let p = n - 9;
    let lo = if n > 512 { p - 8 } else { 0 };
    let arch = model.header.arch.clone();
    let (g, layers, cfg, _) = glm_loop::load(&model, &arch).unwrap();
    if let Some(sizes) = env("CMF_GLM_TIMES") {
        let more = Tokenizer::from_bytes(model.vocab.as_ref().unwrap()).unwrap().encode(&text);
        let mut id = 1u64 << 42;
        let mut run = |ids: &[u32], at: usize, fresh: bool| {
            id += u64::from(fresh);
            let (mut lg, t) = (Vec::new(), Instant::now());
            assert!(gpu::glm_loop_forward(&g, &layers, &cfg, id, ids, at, 1, &mut lg, None).is_ok(), "the card did not take {} rows at {at}", ids.len());
            t.elapsed().as_secs_f64()
        };
        run(&more[..64], 0, true);
        for m in sizes.split(',').map(|s| s.trim().parse::<usize>().unwrap()) {
            let read = [run(&more[..m], 0, true), run(&more[..m], 0, true)];
            let mut one: Vec<f64> = (m..m + 64).map(|p| run(&more[p..p + 1], p, false)).collect();
            one.sort_by(f64::total_cmp);
            let visits = cfg.visits.len() as f64;
            println!(
                "glm_loop_real [{m} tokens]: read in {:.3} s, then {:.3} s ({:.0} us a row and visit); a token {:.2} ms ({:.0} us a visit), the best {:.2}",
                read[0], read[1], read[1] / m as f64 / visits * 1e6, one[32] * 1e3, one[32] / visits * 1e6, one[0] * 1e3
            );
        }
        return;
    }
    if let Some(file) = env("CMF_GLM_WINDOWS") {
        let raw: Vec<u32> = std::fs::read(file).unwrap().chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let (len, v) = (raw[1] as usize, cfg.vocab);
        assert!(len % 8 == 0 && raw.len() == 2 + raw[0] as usize * len);
        let mut id = 1u64 << 43;
        let mut good = true;
        for (w, ids) in raw[2..].chunks_exact(len).enumerate() {
            let mut run = |a: usize, b: usize, rows: usize| -> Vec<f32> {
                id += u64::from(a == 0);
                let mut lg = Vec::new();
                assert!(gpu::glm_loop_forward(&g, &layers, &cfg, id, &ids[a..b], a, rows, &mut lg, None).is_ok(), "the card did not take {a}..{b}");
                lg
            };
            let t = Instant::now();
            let eight: Vec<f32> = (0..len).step_by(8).flat_map(|p| run(p, p + 8, 8)).collect();
            println!("glm_loop_real [window {w}]: nll {:.4} in {:.1} s", nll(&eight[..(len - 1) * v], v, &ids[1..]), t.elapsed().as_secs_f64());
            if let Some(out) = env("CMF_GLM_OUT") {
                // of every row: what the next token costs, the best token and its chance
                use std::io::Write;
                let mut f = std::fs::OpenOptions::new().create(true).append(true).open(out).unwrap();
                for (r, &t) in eight[..(len - 1) * v].chunks_exact(v).zip(&ids[1..]) {
                    let b = best(r);
                    let sum: f64 = r.iter().map(|&x| f64::from(x - r[b]).exp()).sum();
                    let row = [(sum.ln() - f64::from(r[t as usize] - r[b])) as f32, b as f32, (1.0 / sum) as f32];
                    row.iter().for_each(|x| f.write_all(&x.to_le_bytes()).unwrap());
                }
                continue;
            }
            // the same rows by the other ways
            let ends = [len / 8, len / 4, len / 2, 3 * len / 4, len].map(|p| p / 8 * 8);
            let (mut whole, mut parts, mut want, mut next) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for p in ends {
                whole.extend(run(0, p, 8));
                run(0, p - 8, 1);
                parts.extend((p - 8..p).flat_map(|q| run(q, q + 1, 1)));
                want.extend_from_slice(&eight[(p - 8) * v..p * v]);
                next.extend((p - 8..p).map(|q| ids[(q + 1).min(len - 1)]));
            }
            good &= check("  read whole against eight at a time", &whole, &want, None, v, &next, 0.0);
            good &= check("  a token at a time after a prompt against eight", &parts, &want, None, v, &next, 0.0);
        }
        assert!(good, "the card's three ways through a text are too far from each other");
        return;
    }
    let pool = Pool::new(std::thread::available_parallelism().map_or(8, |n| n.get()));
    let t = Instant::now();
    let host = |g: &Globals, layers: &[Layer], drafts: bool| {
        let _off = gpu::pause_gpu();
        let mut st = State::new(&cfg, layers.len());
        if lo == 0 {
            let want = glm_loop::all_logits(g, layers, &cfg, &mut st, &ids, Some(&pool), None);
            (want, if drafts { glm_loop::draft_logits(g, layers, &cfg, &ids, Some(&pool), true) } else { None })
        } else {
            let (mut want, mut lg) = (Vec::new(), Vec::new());
            glm_loop::forward_prompt(g, layers, &cfg, &mut st, &ids[..lo], 0, Some(&pool), &mut lg, None);
            for q in lo..n {
                glm_loop::forward_token(g, layers, &cfg, &mut st, ids[q], q, Some(&pool), &mut lg, true, None);
                want.extend_from_slice(&lg);
            }
            (want, None)
        }
    };
    let (want, draft) = host(&g, &layers, true);
    // the same with every layer's norms a rounding to f16 away: how far the model itself carries such a difference
    let own = {
        let (g, mut layers, _, _) = glm_loop::load(&model, &arch).unwrap();
        let mut x = 0x5EED_CAFE_BEEF_1234u64;
        for w in layers.iter_mut().flat_map(|l| l.in_norm.iter_mut().chain(&mut l.post_norm)) {
            (x ^= x << 13, x ^= x >> 7, x ^= x << 17);
            *w *= 1.0 + if x >> 63 == 0 { 1.0 } else { -1.0 } / 4096.0;
        }
        host(&g, &layers, false).0
    };
    println!("the host: {n} tokens in {:.1} s", t.elapsed().as_secs_f64());
    let v = want.len() / (n - lo);
    let mut id = 1u64 << 41;
    let mut good = true;
    let run = |id: u64, a: usize, b: usize, rows: usize| -> Vec<f32> {
        let mut lg = Vec::new();
        assert!(gpu::glm_loop_forward(&g, &layers, &cfg, id, &ids[a..b], a, rows, &mut lg, None).is_ok(), "the card did not take {a}..{b}");
        lg
    };
    // the first pass builds the stack
    let t = Instant::now();
    run(id, 0, 1, 1);
    println!("the card's stack: {:.1} s", t.elapsed().as_secs_f64());
    let mut next = ids[1..].to_vec();
    next.push(0);
    let steps = [("a token at a time", 1), ("eight at a time", 8)];
    for (label, step) in steps.into_iter().filter(|_| lo == 0) {
        id += 1;
        let m = (n / 2).min(64) / step * step;
        let t = Instant::now();
        let got: Vec<f32> = (0..m).step_by(step).flat_map(|p| run(id, p, p + step, step)).collect();
        good &= check(label, &got, &want[..m * v], Some(&own[..m * v]), v, &next[..m], t.elapsed().as_secs_f64());
    }
    id += 1;
    let t = Instant::now();
    let got = run(id, 0, p, 8);
    good &= check("a prompt", &got, &want[(p - 8 - lo) * v..(p - lo) * v], Some(&own[(p - 8 - lo) * v..(p - lo) * v]), v, &next[p - 8..p], t.elapsed().as_secs_f64());
    let t = Instant::now();
    let got: Vec<f32> = (p..n).flat_map(|p| run(id, p, p + 1, 1)).collect();
    good &= check("tokens after it", &got, &want[(p - lo) * v..], Some(&own[(p - lo) * v..]), v, &next[p..], t.elapsed().as_secs_f64());
    if let Some(draft) = draft {
        // the draft layer after the stack has read up to `p`
        id += 1;
        run(id, 0, p, 1);
        let mut same = 0;
        for q in p..n - 1 {
            let d = gpu::glm_loop_draft(&g, &layers, &cfg, id, ids[q], q, 1, None, |_| true);
            assert_eq!(d.len(), 1, "the draft layer said nothing at {q}");
            same += usize::from(d[0].0 as usize == best(&draft[(q - 1) * v..q * v]));
            run(id, q, q + 1, 1);
        }
        println!("glm_loop_real [drafts]: {same} of {} are the host's", n - 1 - p);
        good &= same + 2 >= n - 1 - p;
    }
    assert!(good, "the card is too far from the host");
}
