//! Cortiq inference engine — sparse forward pass, attention, tokenization, sampling.

pub mod attention;
pub mod chat_template;
pub mod cpuprof;
pub mod audiovae;
pub mod blr;
pub mod bounded;
pub mod call_guard;
pub mod d1;
pub mod d1_parse;
pub mod dflash;
pub mod dit;
pub mod dsv4;
pub mod dory;
pub mod dory2;
#[cfg_attr(not(any(feature = "gpu", target_os = "macos")), allow(dead_code))]
mod dory2_dev;
pub mod dsv41;
pub mod dsv41_encoding;
pub mod dsv41_vision;
pub mod egemma2;
pub mod egemma2_audio;
pub mod egemma2_mm;
pub mod egemma2_vision;
pub(crate) mod expert_store;
pub mod fcd;
pub mod fcd_ops;
pub mod flito;
pub mod genesis;
#[cfg(feature = "gpu")]
pub mod nvg_train;
#[cfg(feature = "gpu")]
pub mod nvg_dev;
pub mod f32_backend;
pub mod g3n;
pub mod gigaam;
pub mod tinyasr;
pub mod g4e;
pub mod gptq_capture;
pub mod glm5_next;
pub mod glm_loop;
pub(crate) mod glm_loop_talks;
pub mod glm_loop_vision;
pub mod host_gemm;
pub mod hy4;
pub mod ling3;
pub mod ling3_vision;
pub mod hy4_vision;
pub mod maxwell;
pub mod nemochonk;
pub(crate) mod expert_shelf;
pub(crate) mod nemochonk_host;
pub(crate) mod nemochonk_talks;
pub mod muse_vision;
pub mod nemochonk_vision;
pub mod inkling;
pub mod ideogram;
pub mod ideogramgen;
pub mod gpu;
#[cfg(all(feature = "gpu", any(target_os = "linux", target_os = "windows")))]
mod pcie;
#[cfg(target_os = "macos")]
pub mod gpu_metal;
#[cfg(feature = "cuda")]
pub mod gpu_cuda;
#[cfg(feature = "gpu")]
pub mod gpu_wgpu;
/// The wgpu crate the device types of `gpu_wgpu` come from (offline tools
/// hold buffers across calls).
#[cfg(feature = "gpu")]
pub use wgpu;
pub mod imagegen;
pub mod inference;
mod kept_rows;
#[cfg(target_arch = "aarch64")]
mod half_rows;
pub mod kv_cache;
pub mod lfm3_audio;
pub mod lfm3_speech;
pub mod omnivoice;
pub mod voxtream;
pub mod voxtream_mimi;
pub mod voxtream_spk;
pub mod voxtream_text;
mod omnivoice_langs;
pub mod qwen3_tts;
pub mod haru;
pub mod fish_dac;
pub mod drama3;
pub mod lfm3_vl;
pub mod linear_core;
pub mod loader;
pub mod lookup;
pub mod tools;
pub mod mimo_moe;
mod moe_read;
pub(crate) mod minicpm_tail;
pub mod ltxaudio;
pub mod ltxdit;
pub mod ltxdur;
pub mod ltxenc;
pub mod ltxlora;
pub mod ltxpipe;
pub mod ltxte;
pub mod ltxups;
pub mod ltxvae;
pub mod media;
pub mod mimo_audio;
pub mod mimo_mm;
pub mod mimo_ingress;
pub mod mimo_vision;
pub mod minicpm_ocr;
pub mod minicpmo;
pub mod minicpmo_audio;
pub mod minicpmo_tts;
pub mod minicpmo_conformer;
pub mod minicpmo_flow;
pub mod minicpmo_hift;
pub mod minicpmo_vision;
mod minicpmo_video;
pub mod onevision2;
pub mod mm_ab;
pub mod h3imagegen;
pub mod mmh3;
pub mod mmh3ups;
pub mod music3;
pub mod moss_image;
pub mod moss_imagegen;
pub mod nystrom;
#[cfg(target_os = "android")]
pub mod npu;
pub mod pin;
#[cfg_attr(not(any(feature = "cuda", feature = "gpu")), allow(dead_code))]
mod passes;
pub mod pipeline;
/// Gradium Phonon text-to-speech execution for self-contained CMF packages.
#[cfg(feature = "phonon")]
pub mod phonon;
pub mod pool;
pub mod portable;
pub mod chat_memory;
pub mod field;
mod field_guard;
mod field_joint;
mod field_plain;
mod field_role;
mod field_project;
mod field_words;
pub mod portable_roles;
pub mod primal_vae;
pub mod prism;
pub mod qtensor;
pub mod qwen3te;
pub mod qwen3vis;
pub mod qwen4_exp;
pub mod qwen4_vision;
pub mod qwen4_loop;
#[cfg(test)]
mod qwen4_loop_parity;
pub mod qwen4_o1;
pub mod qwen_image;
pub mod qwen_image21;
pub mod qwen_image21_vae;
pub mod qwen_image21gen;
pub mod qwen_image_encoder;
pub mod qwen_image_ops;
pub mod qwen_image_vae;
pub mod qwen_image_vision;
pub mod qwen_imagegen;
pub mod router;
pub mod runtime;
pub mod ksr;
pub mod seedvr2;
#[cfg_attr(not(any(feature = "gpu", feature = "cuda")), allow(dead_code))]
pub(crate) mod seedvr2_plan;
pub mod s2v;
pub mod s2v_enc;
pub mod s2v_vae;
pub mod s2vgen;
pub mod sam3;
pub mod sam3vid;
pub(crate) mod sam3vid_net;
pub mod sampler;
pub mod sensenova;
pub mod skillbake;
pub mod swarm;
pub mod textenc;
pub mod tokenizer;
pub mod uocr;
pub mod vae;
pub mod vae3d;
pub mod videogen;
/// NVIDIA Nemotron 3.5 Transcribe: audio perception + transcription loop.
pub mod nemotron_asr;
/// Nemotron-H hybrid Mamba-2 / attention / MoE decoder.
pub mod nemotron_h;
pub mod nemotron_lm;
/// Native Whisper encoder/decoder inference over CMF checkpoints.
pub mod whisper;
pub mod zimage;
pub mod zimagegen;
/// The native Vulkan lane — an accelerator behind a capability probe,
/// present only where Vulkan is.
#[cfg(all(
    feature = "gpu",
    any(target_os = "linux", target_os = "windows", target_os = "android")
))]
pub use nystrom::NystromState;
pub use pipeline::{GenerateResult, MtpFfnProbe, Pipeline, ProbePrefix, TokenCallback, TokenScore, TokenTrace, DEVICE_SCORE_ROWS};
pub use runtime::CortiqRuntime;

/// Test-only: N empty Metal command-buffer round trips, total seconds.
#[doc(hidden)]
#[cfg(target_os = "macos")]
pub fn gpu_empty_submit_for_test(n: usize) -> f64 {
    gpu_metal::empty_submit_bench(n)
}

/// Test-only: N pipelined empty submits, one final wait.
#[doc(hidden)]
#[cfg(target_os = "macos")]
pub fn gpu_pipelined_submit_for_test(n: usize) -> f64 {
    gpu_metal::pipelined_submit_bench(n)
}

/// Test-only: build a q1 MoeJob trio (weight 1.0).
#[doc(hidden)]
#[cfg(target_os = "macos")]
pub fn gpu_moe_job_for_test(
    gi: usize,
    ui: usize,
    di: usize,
    inter: usize,
    hidden: usize,
    x: Vec<f32>,
) -> gpu::MoeJob<'static> {
    gpu::MoeJob {
        gate: (gi, inter, hidden, &[]),
        up: (ui, inter, hidden, &[]),
        down: (di, hidden, inter, &[]),
        xs_gate: x.clone(),
        xs_up: x,
        down_col: &[],
        w: 1.0,
        q1: true,
        q4t: false,
        q4tp: false,
        gu_q2: false,
        swiglu_limit: 0.0,
        act: 0,
    }
}

/// Test-only: run the metal moe_block on one job.
#[doc(hidden)]
#[cfg(target_os = "macos")]
pub fn gpu_moe_block_for_test(
    model: &std::sync::Arc<cortiq_core::CmfModel>,
    job: gpu::MoeJob<'_>,
    out: &mut [f32],
) -> bool {
    gpu_metal::moe_block(model, &[job], out)
}

/// Test-only: q1 matvec_batch — jobs (idx, rows, cols); first two share
/// x, the third takes xi.
#[doc(hidden)]
#[cfg(target_os = "macos")]
pub fn gpu_batch_q1_for_test(
    model: &std::sync::Arc<cortiq_core::CmfModel>,
    shapes: &[(usize, usize, usize)],
    x: &[f32],
    xi: &[f32],
    outs: &mut [&mut [f32]],
) -> bool {
    let jobs: Vec<gpu::BatchJob> = shapes
        .iter()
        .enumerate()
        .map(|(k, &(idx, rows, cols))| gpu::BatchJob {
            idx,
            rows,
            cols,
            row_scale: &[],
            xs: if k < 2 { x.to_vec() } else { xi.to_vec() },
            layout: gpu::BatchLayout::Q1,
        })
        .collect();
    gpu_metal::matvec_batch(model, &jobs, outs)
}

/// Test-only direct handle to the Metal q1 matvec (micro-benchmarks).
#[doc(hidden)]
#[cfg(target_os = "macos")]
pub fn gpu_q1_matvec_for_test(
    model: &std::sync::Arc<cortiq_core::CmfModel>,
    idx: usize,
    xs: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> bool {
    gpu_metal::q1_matvec(model, idx, xs, rows, cols, out)
}
pub use sampler::SamplerConfig;
/// Re-exported for offline tools (the NVG encoder's f64 GEMMs in the CLI).
pub use matrixmultiply;

/// Device forward of one S2V input for `cortiq s2v-check` (None without a device path).
pub fn s2v_check_device(dit: &s2v::S2vDit, i: &s2v::S2vInput<'_>) -> Option<Vec<f32>> {
    gpu::s2v_check_forward(dit, i)
}
