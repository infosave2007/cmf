# SeedVR2 on Windows: processor, Vulkan/wgpu, DX12/wgpu and CUDA, 3B and 7B

Test report of the head of #320 (`ee3b5a4e`, `cortiq 0.9.70`) with the
`crates/cortiq-engine/src/gpu_wgpu.rs` change of this branch on top: the
SeedVR2 files and `gpu_wgpu.rs` are identical between `ee3b5a4e` and
`906f68d8` (`master`), so the patch on `master` is the same diff.
Input: the 12 frames of the `ACCEPT.WSA` set (176×120 RGBA, 704×480 after the
run), flags `--resolution 480 --max-resolution 704 --color lab --alpha original
--seed 42`, one process per run.

## Environment

- Windows 11 Pro for Workstations 10.0.26300, Windows PowerShell 5.1.
- Intel i7-12700K (12 cores / 20 threads), 63.7 GB RAM.
- NVIDIA GeForce RTX 5090 D v2 (24,455 MiB, compute 12.0, driver 32.0.16.1742);
  an Intel UHD Graphics 770 is also present and not selected.
- CUDA libraries 13.4 on `PATH` (`nvrtc64_120_0.dll`, `cublas64_12.dll`); without
  them `cortiq gpu` reports CUDA unavailable and `CMF_GPU=cuda` stays on the
  processor.
- One release build of the tree:
  `cargo build --locked --release -p cortiq-cli --features gpu,phonon,cuda --target x86_64-pc-windows-msvc`.
- Models: the packed containers `seedvr2-3b.cmf` (7.29 GB) and `seedvr2-7b.cmf` (16.99 GB).

## Commands

```
# the whole run: 9 runs, 21 comparisons against the Linux reference frames
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\\run_tests.ps1 -SkipHashes -SkipCpu
# one run, as the script calls it (WGPU_BACKEND=dx12 shown; others change env only)
set CMF_GPU=wgpu & set WGPU_BACKEND=dx12
cortiq.exe upscale --model seedvr2-3b.cmf --input frame_000.png --output out\\wgpu_dx12_3b ^
    --resolution 480 --max-resolution 704 --color lab --alpha original --seed 42 --timings
```

`run_tests.ps1` is the Windows test kit of this review (it stays on the test
host): it records the machine, runs `cortiq upscale` through the processor,
wgpu (default, Vulkan, DX12), CUDA, `--tile 1024` and `CMF_SEEDVR2_FLASH=0` on
3B and 7B, and compares every output picture with the Linux reference frames of
the same revision (`dataset\\ref\\linux_*`, made on the same card model).
The processor run was skipped in this pass (`-SkipCpu`); its picture is from the
earlier pass and still matches the Linux processor reference.

## Timings (`--timings`, seconds)

The first frame includes the weight upload and, on CUDA, the start of the
kernel compiler; `next` is the mean of frames 1–11.

| run | backend | frames | wall | first | load | encode | dit | decode | color | next |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| default_3b | the default selection | 1 | 12.46 | 7.72 | 2.52 | 0.42 | 6.61 | 0.52 | 0.14 | — |
| wgpu_3b | `CMF_GPU=wgpu` | 12 | 19.54 | 8.02 | 2.71 | 0.66 | 6.61 | 0.59 | 0.14 | 0.62 |
| wgpu_vulkan_3b | `+ WGPU_BACKEND=vulkan` | 1 | 10.03 | 6.20 | 2.25 | 0.36 | 5.28 | 0.40 | 0.13 | — |
| wgpu_dx12_3b | `+ WGPU_BACKEND=dx12` | 1 | 184.17 | 139.42 | 43.39 | 22.57 | 66.48 | 50.19 | 0.15 | — |
| cuda_3b | `CMF_GPU=cuda` | 12 | 12.63 | 4.84 | 1.18 | 0.54 | 3.97 | 0.19 | 0.13 | 0.47 |
| cuda_3b_flash0 | `+ CMF_SEEDVR2_FLASH=0` | 1 | 6.78 | 4.22 | 1.29 | 0.31 | 3.58 | 0.19 | 0.13 | — |
| wgpu_3b_tile | `CMF_GPU=wgpu --tile 1024` | 1 | 13.53 | 8.40 | 2.73 | 0.45 | 7.23 | 0.56 | 0.14 | — |
| wgpu_7b | `CMF_GPU=wgpu` | 12 | 63.90 | 49.38 | 2.66 | 0.42 | 48.39 | 0.40 | 0.15 | 0.65 |
| cuda_7b | `CMF_GPU=cuda` | 12 | 19.19 | 9.08 | 1.25 | 0.32 | 8.16 | 0.42 | 0.15 | 0.54 |

A 704×480 frame is below the `--tile 1024` tile, so one tile is the whole
picture: `wgpu_3b_tile` and `wgpu_3b` are bit-exact (max abs 0).

## Pictures against the Linux reference frames (PSNR, RGB)

All 9 runs exit 0 and all 21 comparisons pass (threshold 45 dB, 40 dB for the
DX12 and tile runs). Mean, then min–max over the frames compared:

| pair | frames | mean | min–max |
|---|---:|---:|---|
| processor 3B ↔ processor Linux | 1 | 89.44 dB | max abs 1 |
| default 3B ↔ wgpu Linux | 1 | 61.38 dB | — |
| wgpu 3B ↔ wgpu Linux | 12 | 60.63 dB | 59.69–61.38 |
| wgpu 3B ↔ CUDA Linux | 12 | 58.04 dB | 54.70–59.73 |
| wgpu 3B ↔ processor Linux (frame 0) | 1 | 59.51 dB | — |
| wgpu/Vulkan 3B ↔ wgpu Linux | 1 | 61.38 dB | — |
| wgpu/DX12 3B ↔ wgpu Linux | 1 | 59.64 dB | — |
| wgpu/DX12 3B ↔ wgpu/Vulkan 3B, this machine | 1 | 59.51 dB | — |
| wgpu `--tile 1024` 3B ↔ wgpu Linux `--tile 1024` | 1 | 61.38 dB | — |
| CUDA 3B ↔ CUDA Linux | 12 | 61.56 dB | 60.34–62.87 |
| CUDA 3B ↔ wgpu Linux | 12 | 57.88 dB | 54.57–60.08 |
| wgpu 3B ↔ CUDA 3B, this machine | 12 | 57.71 dB | 54.71–59.90 |
| CUDA 3B `FLASH=0` ↔ CUDA Linux `FLASH=0` | 1 | 63.78 dB | — |
| CUDA 3B `FLASH=0` (f32 attention) ↔ CUDA 3B (f16) | 1 | 62.89 dB | max abs 8 |
| wgpu 7B ↔ wgpu Linux | 12 | 61.59 dB | 60.76–62.18 |
| wgpu 7B ↔ CUDA Linux | 12 | 59.62 dB | 58.78–61.54 |
| CUDA 7B ↔ CUDA Linux | 12 | 62.86 dB | 62.22–63.66 |
| CUDA 7B ↔ wgpu Linux | 12 | 59.33 dB | 58.08–61.29 |
| wgpu 7B ↔ CUDA 7B, this machine | 12 | 59.61 dB | 58.53–61.46 |
| wgpu 3B ↔ wgpu 7B (different models) | 12 | 23.07 dB | 22.90–23.59 |

Every frame of the 12-frame runs is 59.69 dB or better against its Linux
counterpart; there is no outlying frame. The size of the gap between the same
backend on Linux and on Windows (58–63 dB, a few units over 255 in the worst
pixel) is the LAB histogram tie order the report of #318 describes plus f16
rounding: the processor, which differs only by that ordering, stands at
89.44 dB from its Linux twin and 55–60 dB from the card paths.

f16 attention on CUDA against f32 attention (`CMF_SEEDVR2_FLASH=0`) on the one
frame compared here, 704×480: 62.89 dB, max abs 8. That is the same direction as
the 4–5 dB gap measured at 2048×2048: the f32 attention is the more exact one,
and the environment variable brings it back.

## DX12

On DX12 the run takes the processor path for SeedVR2 itself: wgpu-hal's DX12
adapter exposes neither `SHADER_F16` nor `EXPERIMENTAL_COOPERATIVE_MATRIX`, and
`zi::zctx()` requires both, so `seedvr2::available()` is false. The DX12
picture is therefore the processor's — 89.44 dB from the processor reference,
59.64 dB from the Vulkan one — and the time is the processor's plus FXC: the
load stage (43.39 s) carries FXC compiling the pipelines the run creates, and
the two autoencoder halves (22.57 s encode, 50.19 s decode) are the host f32
ones. Without the `gpu_wgpu.rs` change this run does not start: FXC, the shader
compiler wgpu's DX12 backend uses when `dxcompiler.dll` is absent, refuses
programs of the shared WGSL module (the commit message lists them with their
codes: X3694, X4026, X3663, X3511/X3550, X4586).

Every entry point of the module was compiled on its own through
naga → HLSL → FXC (159 programs of the main module, 153 of the 53 helper
modules). What FXC still refuses after the change is what no DX12 run creates:
the 33 152 B `gqa_attend` and the 44 KB `gqa_attend_part_xg` (the workgroup
ceiling at shader model 5.1, X4586 — `big_attend` is off on DX12, so the
stride-129 and `gqa_attend_part_x/xgb/xt` twins are used), the subgroup and
cooperative-matrix helper modules (DX12 enables neither `SUBGROUP` nor the
cooperative-matrix feature here), and the two embryo route programs (embryo
models, untouched by this branch).

## Not covered

- One card model only (RTX 5090 D v2) on three backends; no other GPU vendor or
  driver.
- macOS/Metal: no Apple hardware here, so no Metal run at all.
- `--check` stage parity on Windows: the runs compared the final PNGs, not the
  latent/velocity/decoded dumps.
- One frame for the DX12, Vulkan and `--tile 1024` runs, and 704×480 only; the
  12-frame runs are the 3B and 7B on wgpu and CUDA.
- The web panel.
