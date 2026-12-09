---
title: 'CMF (Cortiq): A Self-Describing, Memory-Mappable Model Container and Zero-Copy Rust Runtime for Quantized Foundation Models'
tags:
  - Rust
  - Python
  - machine learning
  - quantization
  - large language models
  - model format
  - GPU inference
authors:
  - name: Oleg Yuryevich Kirichenko
    orcid: 0009-0001-1036-3265
    affiliation: 1
affiliations:
  - name: Independent Researcher
    index: 1
date: 09 December 2026
bibliography: paper.bib
---

# Summary

`CMF` (**Cortiq Model Format**) and its reference runtime **Cortiq** form an Apache-2.0 licensed, self-describing single-file container specification and zero-copy inference stack written in Rust (edition 2024, `cortiq-core` and `cortiq-cli` on crates.io). A single `.cmf` artifact packages quantized model weights, BPE tokenizer data, Jinja-compatible chat metadata, per-task binary sparsity masks, and trainable skill overlays into one page-aligned binary file suitable for memory-mapped CPU and GPU execution (Apple Metal and Vulkan/DX12) without requiring Python or a heavyweight deep-learning framework [@Paszke2019].

The repository supports **17 numerical encodings** spanning 32-bit floats down to sub-1-bit binary low-rank factorizations (`blr`), heterogeneous per-tensor quantization schedules, in-place re-quantization (`cortiq requant`), GGUF import (`cortiq import-gguf`), cryptographic tensor/section integrity verification (`cortiq verify`) and optional Ed25519 signatures (`cortiq sign`), plus a standalone stdlib-plus-NumPy Python reader.

# Statement of need

Deploying quantized foundation models and multi-task domain adaptations across heterogeneous edge and server hardware forces researchers and engineers into fragmented file conventions. Weights often live in one format (`safetensors` or PyTorch `.pt` checkpoints [@Paszke2019]), tokenizer assets and chat templates in sidecar JSON files, task adapters in separate LoRA [@Hu2021LoRA] directories requiring custom merging scripts, and mixed-precision quantization metadata [@Dettmers2022; @Frantar2022; @Ma2024BitNet] in implicit naming rules. Meanwhile, deploying multiple specialized fine-tunes traditionally requires duplicating full multi-gigabyte backbones on disk and in memory, and legacy containers rarely enforce tensor-level cryptographic verification or forward-compatible capability negotiation.

`CMF` resolves this fragmentation by treating a foundation model and its specialized task adaptations as a single auditable, memory-mappable artifact. Pruned feed-forward neurons and Mixture-of-Experts (MoE) blocks occupy zero bytes on disk (`docs/CMF_V2_SPEC.md`, §11), inactive experts and skills are never paged from disk during inference, and a reader that does not recognize a required feature bit cleanly refuses the file instead of silently miscomputing.

# State of the field

Common model distribution formats each solve a subset of the deployment problem:

- **`PyTorch` `.pt` / `safetensors`:** Widely used for training and interchange [@Paszke2019], `safetensors` provides safe zero-copy header mapping, yet stores neither tokenizer/chat templates nor heterogeneous sub-1-bit codecs, task masks, or cryptographic Ed25519 signatures, and requires a full host ML framework at runtime.
- **`GGUF` (`llama.cpp`):** Targets standalone local LLM inference and bundles tokenizer metadata cleanly, yet lacks arbitrary per-tensor codec re-packing without re-conversion, variable pruned per-layer widths, integrated multi-skill task masks inside a single immutable backbone, and fine-grained section integrity hashes.
- **`ONNX` / `MLX` / `EXL3`:** Serve graph exchange, Apple-only array execution, or narrow quantization families, rather than a cross-vendor CPU/Metal/Vulkan container uniting mixed-bit codecs down to sub-1 bit with continual-learning task masks.

Contributing isolated features to existing containers could not deliver per-layer pruned tensor widths, 1-bit neuron/head/expert task gating, or mandatory section hashes without breaking backward compatibility in those formats. Building `CMF` around a dedicated workspace-clean Rust specification enables end-to-end ownership from on-disk alignment ($64$-byte tensor alignment and page-aligned weights) through runtime execution.

# Software design

`cmf` is organized as a nine-crate Cargo workspace supported by Python conversion tools and a formal on-disk specification:

1. **Core Format & Codecs (`cortiq-core`, `cortiq-spectra`):** Implements the CMF v2 header, directory tables, feature-bit negotiation, and 17 codecs—including `f32`/`f16`/`bf16`, `q8_row`/`q8_2f`, `q4_block`/`q4t`/`q4tp` ($4.17\text{ bits/weight}$), `mxfp4`, variable `vbit`/`vbit_ro` ($3\text{--}8$ bits), `q2tp`, ternary `q1t`, binary `q1`/`q1g` ($1.125\text{ bits/weight}$)/`q1s`, and sub-1-bit `blr`—alongside SHA-256 content hashes and Ed25519 signing.
2. **Zero-Copy Execution & GPU Backends (`cortiq-engine`, `cortiq-decision`, `cortiq-embryo`):** Uses `memmap2` and `bytemuck` for zero-copy weight access on CPU (with inlined NEON/SDOT kernels under LTO), Apple Metal (reading directly from the host mapping), and Vulkan/DX12 (`CORTIQ_DECISION_DEVICE=metal|vulkan`). The `cortiq-decision` engine performs low-latency local intent routing and abstention via reconstruction-error resonance without autoregressive token generation (\autoref{fig:latency}). Across published `BANKING77`, `CLINC150`, and `MASSIVE` benchmarks (`docs/decision/hf/BENCHMARKS.md`, `GPU.md`), local single-thread CPU evaluation reaches $3.00\text{--}3.92\,\mathrm{ms}$ p50 latency ($1.10\text{--}1.24\,\mathrm{ms}$ p50 under Vulkan on RTX PRO 4000 Blackwell).
3. **CLI, Server & FFI (`cortiq-cli`, `cortiq-server`, `cortiq-net`, `cortiq-ffi`):** Exposes conversion (`convert`, `import-gguf`), compression (`requant`), auditing (`verify`, `sign`), inference (`run`, `decide --bench`), an `axum` HTTP/WebSocket serving layer, and C-compatible FFI bindings.

![Recorded request-latency distributions for CMF Decision (local single-thread Apple M4 CPU execution vs. remote Cortiq HTTPS server vs. external LLM baseline `jev-1.13` via OpenRouter) across `BANKING77` (3,080 rows), `CLINC150` (4,500 rows), and `MASSIVE` (2,974 rows), generated from `docs/decision/hf/evidence/comparison.json`.\label{fig:latency}](fig_decision_latency.png)

# Research impact statement

`CMF` already supports multiple realized research, tooling, and community outputs:

- **Algorithmic & Theoretical Foundations:** Sub-1-bit sign/metric separation and continual-learning task-masking/core-decomposition primitives implemented in `CMF` are documented across three archived Zenodo monographs [@Kirichenko2026TopologyFirst; @Kirichenko2026DTGMA; @Kirichenko2026FCD] alongside a formal engineering specification (`docs/CMF_V2_SPEC.md`, `ENGINEERING_NVG.md`) and explicit disclosure of measurement scope (`docs/COMPARISON.md`, `docs/decision/hf/BENCHMARKS.md`).
- **Package Ecosystem & Engineering Adoption:** Core Rust crates (`cortiq-core`, `cortiq-cli`) are published and maintained up to `v0.9.38` on crates.io and docs.rs, with cross-platform GitHub Actions CI, an interactive public demonstration Space (`infosave/cmf-decision`), companion router integrations, and **$86$ GitHub stars** on the main repository.
- **Reproducible Governance:** The project ships full community and security governance (`CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `PATENTS.md`, `CITATION.cff` with ORCID [`0009-0001-1036-3265`](https://orcid.org/0009-0001-1036-3265)), explicit `CHANGELOG.md` versioning, and transparent attribution for all external datasets.

# AI usage disclosure

In accordance with the JOSS AI usage policy, generative AI coding assistants (Anthropic Claude and Google Gemini) were used during repository maintenance and manuscript preparation to assist with documentation editing, refactoring, unit-test scaffolding, author-provenance CI checks, and drafting/formatting this `paper.md` summary. The human author designed the CMF binary format specification, the 17 quantization codecs, the zero-copy Rust multi-crate architecture, the GPU kernel integration, and all empirical benchmarks, and personally reviewed, compiled, tested, and assumes sole responsibility for all code, benchmarks, and manuscript text.

# Acknowledgements

The author thanks contributors to the Rust ecosystem (`memmap2`, `bytemuck`, `tokio`, `axum`, `clap`) and the maintainers of open evaluation datasets (`BANKING77`, `CLINC150`, and `MASSIVE`) used to benchmark local skill routing.

# References
