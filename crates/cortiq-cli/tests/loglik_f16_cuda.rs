//! A text model's f16 file on the CUDA graph (`gpu::GRAPH_KIND_F16`):
//! `cortiq loglik --scorer device` under `CMF_GPU=cuda` (every request on
//! the batch graph, the final norm and the head on the card) against the
//! host scorer under `CMF_GPU=0` on the same requests — one-token and
//! longer continuations, contexts that share their first tokens.
//!
//! Two processes, because only `CMF_GPU=0` before the backend starts keeps
//! a pipeline off the card. Needs a build with the `cuda` feature, an
//! NVIDIA card and an f16 Llama-class file; skips without the file:
//!
//!     CMF_F16_MODEL=/path/smollm2-360m-instruct-f16.cmf cargo test -p cortiq-cli \
//!         --features cuda --release --test loglik_f16_cuda -- --nocapture
//!
//! Under `CMF_CUDA_PREC=exact` (f32 GEMMs over the halves widened on the
//! card) the scores stay within 1e-3 of the host's; the default takes f16
//! operands (activations rounded to f16), within a few hundredths — on the
//! 400-request ARC/MMLU/HellaSwag pilot with SmolLM2-360M-Instruct f16,
//! 3.9e-5 and 3.4e-2 at most, no question's pick changed.

#![cfg(feature = "cuda")]

use std::collections::HashMap;
use std::process::Command;

fn loglik(model: &str, requests: &std::path::Path, gpu: &str, scorer: &str, prec: &str) -> HashMap<u64, f64> {
    let out = Command::new(env!("CARGO_BIN_EXE_cortiq"))
        .args(["loglik", model, "--requests-jsonl"])
        .arg(requests)
        .args(["--scorer", scorer])
        .env("CMF_GPU", gpu)
        .env("CMF_CUDA_PREC", prec)
        .env("CMF_GROWTH", "off")
        .env("RUST_LOG", "warn")
        .output()
        .expect("spawn cortiq");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "cortiq loglik (CMF_GPU={gpu}, --scorer {scorer}) failed: {err}");
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| {
            let v: serde_json::Value = serde_json::from_str(l).expect("a JSON line");
            (v["i"].as_u64().unwrap(), v["logprob"].as_f64().unwrap())
        })
        .collect()
}

#[test]
fn f16_file_scores_on_the_cuda_graph_as_on_the_host() {
    let Ok(model) = std::env::var("CMF_F16_MODEL") else {
        eprintln!("CMF_F16_MODEL unset — skip");
        return;
    };
    let pre = "The following are questions about the Solar System.\nQuestion: ";
    let qs: [(&str, &[&str]); 4] = [
        ("Which planet is closest to the Sun?\nAnswer:", &[" Mercury", " Venus", " Mars", " the Moon, which is not a planet at all"]),
        ("Which planet is the largest?\nAnswer:", &[" Jupiter", " Saturn", " Neptune"]),
        ("Which of these is a dwarf planet?\nA. Pluto\nB. Mars\nC. Venus\nD. Earth\nAnswer:", &[" A", " B", " C", " D"]),
        ("How long does the Earth take to go once around the Sun?\nAnswer:", &[" About 365 days, which is one year.", " One day."]),
    ];
    let mut lines = String::new();
    for (q, choices) in qs {
        for c in choices {
            lines += &serde_json::json!({"context": format!("{pre}{q}"), "continuation": c}).to_string();
            lines.push('\n');
        }
    }
    let dir = std::env::temp_dir().join(format!("cortiq-loglik-f16-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let requests = dir.join("requests.jsonl");
    std::fs::write(&requests, lines).unwrap();
    let host = loglik(&model, &requests, "0", "shared", "fast");
    for (prec, tol) in [("exact", 1e-3), ("fast", 0.1)] {
        let dev = loglik(&model, &requests, "cuda", "device", prec);
        assert_eq!(host.len(), dev.len());
        let mut worst = 0f64;
        for (i, h) in &host {
            let d = dev[i];
            worst = worst.max((d - h).abs());
            assert!((d - h).abs() < tol, "CMF_CUDA_PREC={prec}, request {i}: device {d} against host {h}");
        }
        eprintln!("CMF_CUDA_PREC={prec}: {} requests on the device within {worst:.2e} of the host's", host.len());
    }
    let _ = std::fs::remove_dir_all(&dir);
}
