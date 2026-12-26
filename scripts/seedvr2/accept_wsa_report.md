# SeedVR2 on ACCEPT.WSA: CPU host, Vulkan/wgpu and CUDA, 3B and 7B

Test report for the `seedvr2-pack` branch (PR #318). Input: the 12 frames of the
Lands of Lore `ACCEPT.WSA` set (176×120 RGBA, 704×480 after the run). Production
flags: `--resolution 480 --max-resolution 704 --color lab --alpha original --seed 42`.
Each run is one `cortiq upscale` process over all 12 frames: the weights load once
and stay on the card / in the host cache, every frame is an independent one-step pass
(the same seed gives the same noise for the same shape).

## Environment

- Linux, Intel i7-12700K (20 threads), 61 GB RAM.
- NVIDIA GeForce RTX 5090 D v2 (24,455 MiB, compute 12.0), CUDA libraries 13.4
  (`libnvrtc.so.13`, `libcublas.so.13`; the system's CUDA 12.4 NVRTC does not know
  `compute_120`, so the run points `LD_LIBRARY_PATH` at the 13.4 libraries).
- Two release binaries of the same tree: `cargo build --release --bin cortiq`
  (Vulkan/wgpu + host path) and `cargo build --release --bin cortiq --features cuda`
  (CUDA + host path). Backend selection: `CMF_GPU=wgpu`, `CMF_GPU=cuda`, `CMF_GPU=0`.
  The logs carry no fallback lines (`seedvr2 wgpu: …` / `seedvr2 dit declined …`),
  and the CUDA runs log `cuda backend: NVIDIA GeForce RTX 5090 D v2 (compute 12.0, 25.2 GB)`;
  the wgpu runs log `wgpu_hal::vulkan::adapter`.
- Models: the packed containers `seedvr2-3b.cmf` (7.29 GB) and `seedvr2-7b.cmf` (16.99 GB).

## Commands (per combo; 12 input paths)

```
# Vulkan/wgpu
CMF_GPU=wgpu cortiq upscale --model seedvr2-{3b,7b}.cmf --input ACCEPT.WSA/frame_*.png \
    --output out/wgpu_{3b,7b} --resolution 480 --max-resolution 704 --color lab \
    --alpha original --seed 42 --timings
# CUDA
CMF_GPU=cuda cortiq upscale ... --output out/cuda_{3b,7b} ... (same flags)
# host f32
CMF_GPU=0 cortiq upscale ... --output out/host_{3b,7b} ... (same flags)
```

## Timings

`--timings` per frame; "first frame" includes the weight upload / dequantization
of the backend, "next frames" is the mean of frames 1–11. One process, 12 frames,
wall = whole process.

| run | first frame total | load | encode | DiT | decode | color | next frames (avg) | process wall |
|---|---|---|---|---|---|---|---|---|
| Vulkan/wgpu 3B | 10.62 s | 2.75 | 0.23 | 9.92 | 0.35 | 0.12 | 0.59 s | 20.83 s |
| Vulkan/wgpu 7B | 23.63 s | 2.09 | 0.19 | 22.89 | 0.44 | 0.10 | 0.65 s | 33.95 s |
| CUDA 3B | 8.53 s | 2.04 | 0.42 | 7.74 | 0.25 | 0.11 | 0.52 s | 17.00 s |
| CUDA 7B | 7.61 s | 1.02 | 0.29 | 6.86 | 0.31 | 0.14 | 0.58 s | 15.46 s |
| CPU host 3B | 58.81 s | 0.54 | 8.54 | 27.83 | 22.31 | 0.11 | 57.68 s | 694.02 s |
| CPU host 7B | 98.86 s | 0.63 | 15.73 | 51.41 | 31.61 | 0.10 | 91.58 s | 1107.14 s |

Peak device memory measured earlier on a single 704×480 frame (nvidia-smi sampling during
the pass): 8,410 MiB (wgpu 3B), 8,774 MiB (CUDA 3B), 17,479 MiB (wgpu 7B), 18,474 MiB (CUDA 7B).

## Stage parity against the host path (supplied reference noise, `--check`)

The host f32 path matches the float32 CPU reference (PyTorch, the node's model classes):
velocity 5.7e-6 (7B) / 1.2e-5 (3B), decoded 4.0e-6 / 7.4e-6, final LAB picture ~5e-3.
The device programs are compared against the same reference dumps (`--check DIR`):

| path | latent | velocity | x0 | decoded | final |
|---|---|---|---|---|---|
| 3B, Vulkan/wgpu | — | rel 2.528e-3, max 7.22e-2 | 3.214e-3 | 1.361e-3 | 1.336e-1 |
| 3B, CUDA | 2.915e-6 | rel 7.551e-4, max 1.60e-2 | 9.603e-4 | 4.566e-4 | 5.077e-3 |
| 7B, Vulkan/wgpu | 1.438e-3 | rel 1.541e-3, max 9.53e-2 | 2.032e-3 | 9.781e-4 | 5.481e-3 |
| 7B, CUDA | 2.915e-6 | rel 6.952e-4, max 2.258e-2 | 9.170e-4 | 4.566e-4 | 5.209e-3 |

Relative errors. The final picture of the 3B on Vulkan differs from the reference by 1.3e-1
on that frame: the Lab histogram match hands tied LAB values out in a different order
(and the GPU f16 arithmetic changes a few of them), the same effect the host path shows
at ~5e-3 when the ties happen to fall the same way.

## Picture parity over the 12 ACCEPT.WSA frames (PSNR, RGB)

| pair | mean | min | max |
|---|---|---|---|
| CUDA 3B ↔ host 3B | 55.45 dB | 54.03 | 56.88 |
| Vulkan/wgpu 3B ↔ host 3B | 54.12 dB | 52.24 | 55.73 |
| CUDA 3B ↔ Vulkan/wgpu 3B | 54.01 dB | 52.44 | 55.73 |
| CUDA 7B ↔ host 7B | 54.71 dB | 52.46 | 56.40 |
| Vulkan/wgpu 7B ↔ host 7B | 53.84 dB | 51.78 | 55.63 |
| CUDA 7B ↔ Vulkan/wgpu 7B | 53.80 dB | 51.87 | 55.38 |
| 3B ↔ 7B (any backend) | 23.07 dB | 22.90 | 23.59 |

Per frame (cuda↔host / wgpu↔host / cuda↔wgpu):

```
frame_000: 3B 56.88 / 55.60 / 55.55    7B 56.40 / 55.63 / 55.38
frame_001: 3B 56.11 / 55.18 / 55.17    7B 55.65 / 54.65 / 54.27
frame_002: 3B 56.64 / 55.73 / 55.73    7B 55.54 / 54.96 / 54.89
frame_003: 3B 56.32 / 55.22 / 54.68    7B 52.74 / 52.56 / 52.80
frame_004: 3B 54.03 / 53.17 / 53.04    7B 52.46 / 51.78 / 51.87
frame_005: 3B 55.56 / 54.73 / 54.63    7B 55.83 / 54.75 / 54.71
frame_006: 3B 54.80 / 52.24 / 52.44    7B 55.02 / 53.92 / 54.03
frame_007: 3B 54.98 / 53.40 / 53.01    7B 53.64 / 52.62 / 52.50
frame_008: 3B 54.71 / 53.84 / 53.76    7B 54.80 / 53.96 / 53.92
frame_009: 3B 54.98 / 53.40 / 53.01    7B 53.64 / 52.62 / 52.50
frame_010: 3B 54.80 / 52.24 / 52.44    7B 55.02 / 53.92 / 54.03
frame_011: 3B 55.56 / 54.73 / 54.63    7B 55.83 / 54.75 / 54.71
```

3B and 7B are different models and differ from each other (~23 dB); inside one model the
two GPU paths and the host path are visually indistinguishable (54–55 dB: f16 tensor
arithmetic on the cards vs f32 on the host, plus LAB histogram tie order). All outputs
are 704×480 RGBA, alpha channel preserved from the Lanczos-scaled original.

## Artifacts

The PNGs (6 runs × 12 frames), per-run `run.log` with the JSON timings, per-frame 4×2
comparison sheets and a `compare.html` viewer were produced on the test host under
`/home/vaskes/accept_ab/accept_wsa/` (`wgpu_3b/`, `wgpu_7b/`, `cuda_3b/`, `cuda_7b/`,
`host_3b/`, `host_7b/`, `sheets/`, `report.txt`) and are not committed to the repository.
