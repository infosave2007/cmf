---
license: mit
library_name: cortiq
base_model: lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B
base_model_relation: quantized
pipeline_tag: image-to-image
tags:
  - cmf
  - cortiq
  - quantized
  - super-resolution
  - image-upscaling
  - image-restoration
  - kandinsky
  - one-step-diffusion
  - cuda
  - vulkan
  - metal
---

# Kandinsky-ImageSR-2.0-Prune-2.7B — CMF

[Kandinsky-ImageSR-2.0-Prune-2.7B](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B) is kandinskylab's one-step
image upscaler, pruned and healed by lvladikov: it enlarges a picture ×2 or ×4, or enhances it at its own size (×1), one
transformer pass a tile, with no prompt, no noise and no seed. Here it is packaged with FLUX.1's autoencoder as a single
[CMF](https://github.com/infosave2007/cmf) file for `cortiq`, a Rust inference engine with no Python and no ML framework: NVIDIA
GPUs through CUDA or Vulkan, Apple silicon through Metal, and the CPU. Measured:

- **NVIDIA L4 (24 GB), CUDA:** 512 → 2048 px (9 tiles) in 11.5 s and 2048 → 8192 px (121 tiles) in 163 s; the authors' PyTorch code in bfloat16 on the same card takes 15.4 s and 203 s.
- **Memory:** 6.2 GB of the card at any output size, against 7.4 GB for PyTorch; the file is 2.34 GB, autoencoder included, against 4.26 GB for the transformer alone.
- **Closer to float32 than the release's own mode:** the 8-bit file's pictures are 46.1 dB PSNR from the float32 reference, the bfloat16 reference's 35.7 dB (16 test scenes, ×4).
- **The same card over Vulkan:** 512 → 2048 px in 12.8 s. **MacBook Air M4, Metal:** 152 s.

[English](#quick-start) · [Русский](#документация-на-русском) · [中文](#中文文档)

## Quick start

```bash
cargo install --locked cortiq-cli
hf download infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf Kandinsky-ImageSR-2.0-Prune-2.7B-q8_2f.cmf --local-dir .
cortiq upscale --model Kandinsky-ImageSR-2.0-Prune-2.7B-q8_2f.cmf --input photo.png --output photo_x4.png --scale 4
```

`--scale` is 1 (enhance), 2 or 4; `--creativity 0..8` sets how much the model redraws (4 by default); several `--input` pictures
run with one load. Use cortiq 0.9.25 or later. Add `--features cuda` to the install for the CUDA backend (`CMF_GPU=cuda`). Prebuilt
binaries for Linux, macOS and Windows are on the [releases page](https://github.com/infosave2007/cmf/releases).

## Examples

512 px inputs of the model repository's test scenes, ×4 with the 8-bit file on CUDA, 1:1 crops of the 2048 px result. In each pair: the input enlarged bicubically on the left, `cortiq upscale` on the right.

![portrait freckles](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/example_portrait_freckles.jpg)

![fox grass](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/example_fox_grass.jpg)

![spiderweb dew](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/example_spiderweb_dew.jpg)

![storefront sign](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/example_storefront_sign.jpg)

![watercolor castle](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/example_watercolor_castle.jpg)

![kingfisher](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/example_kingfisher.jpg)

## Files

| file | weights | size |
|---|---|---:|
| `Kandinsky-ImageSR-2.0-Prune-2.7B-q8_2f.cmf` | 8-bit, **default** | 2.34 GB |
| `Kandinsky-ImageSR-2.0-Prune-2.7B-q4tp.cmf` | 4-bit | 1.33 GB |

One file, nothing else to download: the transformer, FLUX.1's encoder and decoder (Apache-2.0, at the source's 16 bits) and the
configurations. The 300 projections of the 50 blocks are quantized; the embedding, the norms, the per-timestep tables and the
output layer keep the source's precision.

## Quality

16 test scenes of the model's repository shrunk by 4 and upscaled ×4 back (the model's own ground-truth test), the default
creativity, the same inputs for every row. "To f32": against the pictures of the authors' code in plain float32. "To the
original": against the picture before it was shrunk.

| file | PSNR to f32, dB | SSIM to f32 | LPIPS to f32 | PSNR to the original, dB | SSIM | LPIPS |
|---|---:|---:|---:|---:|---:|---:|
| `q8_2f` (default) | 46.14 | 0.9939 | 0.0022 | 25.40 | 0.6825 | 0.2238 |
| `q4tp` | 36.80 | 0.9712 | 0.0132 | 25.32 | 0.6770 | 0.2273 |
| PyTorch, bfloat16 (the release's mode) | 35.72 | 0.9477 | 0.0167 | 25.32 | 0.6784 | 0.2247 |
| PyTorch, float32 (the reference) | — | — | — | 25.40 | 0.6826 | 0.2238 |

## Performance

`cortiq upscale --scale 4`, the second pass in one process (the model loaded, weights on the device): the time from the decoded
picture to the finished one, tiles resized, encoded, transformed, decoded and blended. A tile is 1024 px of output with 25 %
overlap. Card memory is the peak `nvidia-smi` shows above the idle card. Read each backend's section on its own.

### CUDA · NVIDIA L4

Stand: NVIDIA L4 (24 GB), Google Colab (12 vCPU), the CUDA backend (`CMF_GPU=cuda`). The encoder, the transformer and the decoder run on the card; the host resizes and blends the tiles. The reference: the model repository's own `ksr_torch.py` with diffusers' VAE, PyTorch, bfloat16, on the same card and pictures.

![Speed and memory · CUDA · NVIDIA L4](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/speed_cuda_en.png)

| output (x4) | tiles | time, s | PyTorch bf16, s | peak card memory, GB | PyTorch, GB |
|---:|---:|---:|---:|---:|---:|
| 1024 × 1024 | 1 | 1.24 | 1.67 | 6.2 | 7.4 |
| 2048 × 2048 | 9 | 11.5 | 15.4 | 6.2 | 7.4 |
| 4096 × 4096 | 25 | 33.5 | 42.1 | 6.2 | 7.4 |
| 8192 × 8192 | 121 | 163 | 203 | 6.2 | 7.4 |

### Vulkan · NVIDIA L4

Stand: the same NVIDIA L4 (24 GB), over Vulkan (the default backend off macOS).

![Speed and memory · Vulkan · NVIDIA L4](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/speed_vulkan_en.png)

| output (x4) | tiles | time, s | peak card memory, GB |
|---:|---:|---:|---:|
| 1024 × 1024 | 1 | 1.41 | 6.6 |
| 2048 × 2048 | 9 | 12.8 | 6.6 |
| 4096 × 4096 | 25 | 36.2 | 6.6 |
| 8192 × 8192 | 121 | 174 | 6.6 |

### Metal · MacBook Air M4

Stand: MacBook Air M4 (24 GB), fanless, Metal (the default backend on macOS); a tile takes 14–18 s as the chassis warms up. Memory is the process's (the Mac's memory is shared with the GPU).

![Speed and memory · Metal · MacBook Air M4](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/speed_metal_en.png)

| output (x4) | tiles | time, s | peak process memory, GB |
|---:|---:|---:|---:|
| 1024 × 1024 | 1 | 15.0 | 4.1 |
| 2048 × 2048 | 9 | 152 | 4.2 |
| 4096 × 4096 | 25 | 434 | 4.3 |

### CPU · MacBook Air M4

Stand: MacBook Air M4 (24 GB), fanless, CPU only (`CMF_GPU=0`), one pass.

![Speed and memory · CPU · MacBook Air M4](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/speed_cpu_m4_en.png)

| output (x4) | tiles | time, s | peak process memory, GB |
|---:|---:|---:|---:|
| 1024 × 1024 | 1 | 42.8 | 7.1 |
| 1536 × 1536 | 4 | 174 | 7.5 |
| 2048 × 2048 | 9 | 414 | 7.7 |

### CPU · Xeon, 12 vCPU

Stand: the L4 instance's host, Intel Xeon 2.2 GHz (Cascade Lake), 12 vCPU, no GPU (`CMF_GPU=0`), one pass. With AVX-512 VNNI the transformer's eight-bit products run as int8 × int8 (43.8–46.0 dB PSNR from the CUDA picture; `CMF_KSR_INT8=0` keeps the float products).

![Speed and memory · CPU · Xeon, 12 vCPU](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/speed_cpu_en.png)

| output (x4) | tiles | time, s | peak process memory, GB |
|---:|---:|---:|---:|
| 1024 × 1024 | 1 | 144 | 8.9 |
| 1536 × 1536 | 4 | 557 | 8.9 |

## Verify

```bash
sha256sum Kandinsky-ImageSR-2.0-Prune-2.7B-q8_2f.cmf
cortiq verify Kandinsky-ImageSR-2.0-Prune-2.7B-q8_2f.cmf
```

The sums are in the repository's file list. Each stage of a tile (encoder, transformer, decoder) was compared with the reference's
tensors on the same input before any picture: `cortiq upscale --model FILE --check DUMP_DIR` repeats it
([scripts/ksr](https://github.com/infosave2007/cmf/tree/master/scripts/ksr)).

## License and credits

MIT, as the source. The model: [kandinskylab](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0); pruning and healing:
[lvladikov](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B); the autoencoder: FLUX.1-schnell by Black Forest Labs
(Apache-2.0).

## Документация на русском

[Kandinsky-ImageSR-2.0-Prune-2.7B](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B) — модель увеличения картинок от
kandinskylab, сжатая и долеченная lvladikov: увеличивает в 2 или 4 раза или улучшает картинку в её же размере (×1), один проход
трансформера на плитку, без текста, шума и сида. Здесь она упакована вместе с автокодировщиком FLUX.1 в один файл
[CMF](https://github.com/infosave2007/cmf) для `cortiq` — движка на Rust без Python и ML-фреймворков. Измерено:

- **NVIDIA L4 (24 ГБ), CUDA:** 512 → 2048 px (9 плиток) за 11,5 с и 2048 → 8192 px (121 плитка) за 163 с; код авторов на PyTorch в bfloat16 на той же карте — 15,4 с и 203 с.
- **Память:** 6,2 ГБ карты при любом размере результата против 7,4 ГБ у PyTorch; файл — 2,34 ГБ вместе с автокодировщиком против 4,26 ГБ одного трансформера.
- **Ближе к float32, чем собственный режим релиза:** картинки 8-битного файла в 46,1 дБ PSNR от эталона float32, эталона bfloat16 — в 35,7 дБ (16 тестовых сцен, ×4).
- **Та же карта через Vulkan:** 512 → 2048 px за 12,8 с. **MacBook Air M4, Metal:** 152 с.

### Быстрый старт

```bash
cargo install --locked cortiq-cli
hf download infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf Kandinsky-ImageSR-2.0-Prune-2.7B-q8_2f.cmf --local-dir .
cortiq upscale --model Kandinsky-ImageSR-2.0-Prune-2.7B-q8_2f.cmf --input photo.png --output photo_x4.png --scale 4
```

`--scale` — 1 (улучшить), 2 или 4; `--creativity 0..8` — сколько модель дорисовывает (по умолчанию 4); несколько картинок в
`--input` идут с одной загрузкой. Нужна версия cortiq 0.9.25 или новее. Для бэкенда CUDA (`CMF_GPU=cuda`) добавьте к установке
`--features cuda`. Готовые сборки для Linux, macOS и Windows — на [странице релизов](https://github.com/infosave2007/cmf/releases).

### Примеры

Входы 512 px из тестовых сцен репозитория модели, ×4 8-битным файлом на CUDA, фрагменты результата 2048 px в масштабе 1:1. В каждой паре слева — бикубическое увеличение входа, справа — `cortiq upscale`.

![portrait freckles](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/example_portrait_freckles.jpg)

![fox grass](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/example_fox_grass.jpg)

![spiderweb dew](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/example_spiderweb_dew.jpg)

![storefront sign](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/example_storefront_sign.jpg)

![watercolor castle](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/example_watercolor_castle.jpg)

![kingfisher](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/example_kingfisher.jpg)

### Файлы

| файл | веса | размер |
|---|---|---:|
| `Kandinsky-ImageSR-2.0-Prune-2.7B-q8_2f.cmf` | 8 бит, **по умолчанию** | 2,34 ГБ |
| `Kandinsky-ImageSR-2.0-Prune-2.7B-q4tp.cmf` | 4 бита | 1,33 ГБ |

Один файл, больше ничего скачивать не нужно: трансформер, кодировщик и декодер FLUX.1 (Apache-2.0, исходные 16 бит) и
конфигурации. Квантованы 300 проекций 50 блоков; эмбеддинг, нормы, таблицы по шагам и выходной слой — в исходной точности.

### Качество

16 тестовых сцен из репозитория модели уменьшены в 4 раза и увеличены обратно (собственный тест модели), креативность по
умолчанию, входы одинаковы для всех строк. «К f32» — против картинок кода авторов в чистом float32; «к оригиналу» — против картинки
до уменьшения.

| файл | PSNR к f32, дБ | SSIM к f32 | LPIPS к f32 | PSNR к оригиналу, дБ | SSIM | LPIPS |
|---|---:|---:|---:|---:|---:|---:|
| `q8_2f` (по умолчанию) | 46,14 | 0,9939 | 0,0022 | 25,40 | 0,6825 | 0,2238 |
| `q4tp` | 36,80 | 0,9712 | 0,0132 | 25,32 | 0,6770 | 0,2273 |
| PyTorch, bfloat16 (режим релиза) | 35,72 | 0,9477 | 0,0167 | 25,32 | 0,6784 | 0,2247 |
| PyTorch, float32 (эталон) | — | — | — | 25,40 | 0,6826 | 0,2238 |

### Скорость

`cortiq upscale --scale 4`, второй проход в одном процессе (модель загружена, веса на устройстве): время от раскодированной картинки
до готовой — масштабирование, кодировщик, трансформер, декодер, склейка. Плитка — 1024 px результата с перекрытием 25 %. Память карты
— пик `nvidia-smi` сверх простоя. Каждый раздел читается отдельно.

### CUDA · NVIDIA L4

Стенд: NVIDIA L4 (24 ГБ), Google Colab (12 vCPU), бэкенд CUDA (`CMF_GPU=cuda`). Кодировщик, трансформер и декодер идут на карте; хост масштабирует и склеивает плитки. Эталон: `ksr_torch.py` из репозитория модели с VAE из diffusers, PyTorch, bfloat16, на той же карте и тех же картинках.

![Скорость и память · CUDA · NVIDIA L4](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/speed_cuda_ru.png)

| результат (x4) | плиток | время, с | PyTorch bf16, с | пик памяти карты, ГБ | PyTorch, ГБ |
|---:|---:|---:|---:|---:|---:|
| 1024 × 1024 | 1 | 1,24 | 1,67 | 6,2 | 7,4 |
| 2048 × 2048 | 9 | 11,5 | 15,4 | 6,2 | 7,4 |
| 4096 × 4096 | 25 | 33,5 | 42,1 | 6,2 | 7,4 |
| 8192 × 8192 | 121 | 163 | 203 | 6,2 | 7,4 |

### Vulkan · NVIDIA L4

Стенд: та же NVIDIA L4 (24 ГБ), через Vulkan (бэкенд по умолчанию вне macOS).

![Скорость и память · Vulkan · NVIDIA L4](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/speed_vulkan_ru.png)

| результат (x4) | плиток | время, с | пик памяти карты, ГБ |
|---:|---:|---:|---:|
| 1024 × 1024 | 1 | 1,41 | 6,6 |
| 2048 × 2048 | 9 | 12,8 | 6,6 |
| 4096 × 4096 | 25 | 36,2 | 6,6 |
| 8192 × 8192 | 121 | 174 | 6,6 |

### Metal · MacBook Air M4

Стенд: MacBook Air M4 (24 ГБ), без вентилятора, Metal (бэкенд по умолчанию на macOS); плитка занимает 14–18 с по мере нагрева корпуса. Память — процесса (у мака она общая с GPU).

![Скорость и память · Metal · MacBook Air M4](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/speed_metal_ru.png)

| результат (x4) | плиток | время, с | пик памяти процесса, ГБ |
|---:|---:|---:|---:|
| 1024 × 1024 | 1 | 15,0 | 4,1 |
| 2048 × 2048 | 9 | 152 | 4,2 |
| 4096 × 4096 | 25 | 434 | 4,3 |

### CPU · MacBook Air M4

Стенд: MacBook Air M4 (24 ГБ), без вентилятора, только CPU (`CMF_GPU=0`), один проход.

![Скорость и память · CPU · MacBook Air M4](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/speed_cpu_m4_ru.png)

| результат (x4) | плиток | время, с | пик памяти процесса, ГБ |
|---:|---:|---:|---:|
| 1024 × 1024 | 1 | 42,8 | 7,1 |
| 1536 × 1536 | 4 | 174 | 7,5 |
| 2048 × 2048 | 9 | 414 | 7,7 |

### CPU · Xeon, 12 vCPU

Стенд: хост инстанса с L4, Intel Xeon 2,2 ГГц (Cascade Lake), 12 vCPU, без GPU (`CMF_GPU=0`), один проход. При AVX-512 VNNI восьмибитные произведения трансформера идут как int8 × int8 (43,8–46,0 дБ PSNR к картинке CUDA; `CMF_KSR_INT8=0` оставляет float).

![Скорость и память · CPU · Xeon, 12 vCPU](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/speed_cpu_ru.png)

| результат (x4) | плиток | время, с | пик памяти процесса, ГБ |
|---:|---:|---:|---:|
| 1024 × 1024 | 1 | 144 | 8,9 |
| 1536 × 1536 | 4 | 557 | 8,9 |

### Проверка

```bash
sha256sum Kandinsky-ImageSR-2.0-Prune-2.7B-q8_2f.cmf
cortiq verify Kandinsky-ImageSR-2.0-Prune-2.7B-q8_2f.cmf
```

Лицензия MIT, как у источника; автокодировщик FLUX.1-schnell — Apache-2.0.

## 中文文档

[Kandinsky-ImageSR-2.0-Prune-2.7B](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B) 是 kandinskylab 的单步图像超分模型，由
lvladikov 剪枝并修复：放大 2 倍或 4 倍，或在原尺寸增强（×1），每个图块只需一次 Transformer 前向，无需提示词、噪声与随机种子。这里将它与
FLUX.1 的自编码器一起打包成单个 [CMF](https://github.com/infosave2007/cmf) 文件，供 `cortiq`（纯 Rust 推理引擎，无 Python、无机器学习框架）运行。实测：

- **NVIDIA L4（24 GB），CUDA：** 512 → 2048 px（9 个图块）11.5 秒，2048 → 8192 px（121 个图块）163 秒；作者的 PyTorch 代码（bfloat16）在同一张卡上分别为 15.4 秒和 203 秒。
- **显存：** 任意输出尺寸均为 6.2 GB，PyTorch 为 7.4 GB；文件含自编码器共 2.34 GB，而仅 Transformer 原始权重即 4.26 GB。
- **比发布模式更接近 float32：** 8 位文件的图片与 float32 参考相差 46.1 dB PSNR，bfloat16 参考为 35.7 dB（16 个测试场景，×4）。
- **同一张卡使用 Vulkan：** 512 → 2048 px 用时 12.8 秒。**MacBook Air M4，Metal：** 152 秒。

### 快速开始

```bash
cargo install --locked cortiq-cli
hf download infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf Kandinsky-ImageSR-2.0-Prune-2.7B-q8_2f.cmf --local-dir .
cortiq upscale --model Kandinsky-ImageSR-2.0-Prune-2.7B-q8_2f.cmf --input photo.png --output photo_x4.png --scale 4
```

`--scale` 为 1（增强）、2 或 4；`--creativity 0..8` 控制重绘程度（默认 4）；`--input` 可传多张图片，只加载一次。CUDA 后端（`CMF_GPU=cuda`）安装时加
`--features cuda`。请使用 cortiq 0.9.25 或更新版本；Linux、macOS 与 Windows 的预编译程序见[发布页](https://github.com/infosave2007/cmf/releases)。

### 示例

模型仓库测试场景的 512 px 输入，使用 8 位文件在 CUDA 上放大 4 倍，2048 px 结果的 1:1 裁切。每一对：左为输入的双三次放大，右为 `cortiq upscale`。

![portrait freckles](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/example_portrait_freckles.jpg)

![fox grass](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/example_fox_grass.jpg)

![spiderweb dew](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/example_spiderweb_dew.jpg)

![storefront sign](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/example_storefront_sign.jpg)

![watercolor castle](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/example_watercolor_castle.jpg)

![kingfisher](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/example_kingfisher.jpg)

### 文件

| 文件 | 权重 | 大小 |
|---|---|---:|
| `Kandinsky-ImageSR-2.0-Prune-2.7B-q8_2f.cmf` | 8 位，**默认** | 2.34 GB |
| `Kandinsky-ImageSR-2.0-Prune-2.7B-q4tp.cmf` | 4 位 | 1.33 GB |

单个文件，无需其他下载：Transformer、FLUX.1 的编码器与解码器（Apache-2.0，保留源文件的 16 位精度）及配置。50 个块的 300 个投影被量化；嵌入、归一化、
按时间步的表与输出层保持源精度。

### 质量

模型仓库的 16 个测试场景缩小 4 倍后再放大 4 倍（模型自己的对照测试），默认创造力，各行输入相同。“对 f32”：与作者代码纯 float32 的图片比较；“对原图”：与缩小前的图片比较。

| 文件 | 对 f32 的 PSNR，dB | 对 f32 的 SSIM | 对 f32 的 LPIPS | 对原图的 PSNR，dB | SSIM | LPIPS |
|---|---:|---:|---:|---:|---:|---:|
| `q8_2f`（默认） | 46.14 | 0.9939 | 0.0022 | 25.40 | 0.6825 | 0.2238 |
| `q4tp` | 36.80 | 0.9712 | 0.0132 | 25.32 | 0.6770 | 0.2273 |
| PyTorch，bfloat16（发布模式） | 35.72 | 0.9477 | 0.0167 | 25.32 | 0.6784 | 0.2247 |
| PyTorch，float32（参考） | — | — | — | 25.40 | 0.6826 | 0.2238 |

### 性能

`cortiq upscale --scale 4`，同一进程内的第二遍（模型已加载，权重已在设备上）：从解码后的图片到成品的时间，含图块缩放、编码、Transformer、解码与拼接。每个图块为
1024 px 输出，重叠 25 %。显存为 `nvidia-smi` 高于空闲状态的峰值。各后端请分别阅读。

### CUDA · NVIDIA L4

测试平台: NVIDIA L4（24 GB），Google Colab（12 vCPU），CUDA 后端（`CMF_GPU=cuda`）。编码器、Transformer 与解码器都在显卡上运行；主机负责缩放与拼接图块。参考：模型仓库自带的 `ksr_torch.py` 加 diffusers 的 VAE，PyTorch，bfloat16，同一张卡、同样的图片。

![速度与内存 · CUDA · NVIDIA L4](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/speed_cuda_zh.png)

| 输出（x4） | 图块 | 时间，秒 | PyTorch bf16，秒 | 显存峰值，GB | PyTorch，GB |
|---:|---:|---:|---:|---:|---:|
| 1024 × 1024 | 1 | 1.24 | 1.67 | 6.2 | 7.4 |
| 2048 × 2048 | 9 | 11.5 | 15.4 | 6.2 | 7.4 |
| 4096 × 4096 | 25 | 33.5 | 42.1 | 6.2 | 7.4 |
| 8192 × 8192 | 121 | 163 | 203 | 6.2 | 7.4 |

### Vulkan · NVIDIA L4

测试平台: 同一张 NVIDIA L4（24 GB），使用 Vulkan（macOS 以外的默认后端）。

![速度与内存 · Vulkan · NVIDIA L4](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/speed_vulkan_zh.png)

| 输出（x4） | 图块 | 时间，秒 | 显存峰值，GB |
|---:|---:|---:|---:|
| 1024 × 1024 | 1 | 1.41 | 6.6 |
| 2048 × 2048 | 9 | 12.8 | 6.6 |
| 4096 × 4096 | 25 | 36.2 | 6.6 |
| 8192 × 8192 | 121 | 174 | 6.6 |

### Metal · MacBook Air M4

测试平台: MacBook Air M4（24 GB），无风扇，Metal（macOS 的默认后端）；随机身升温每个图块 14–18 秒。内存为进程内存（Mac 的内存与 GPU 共享）。

![速度与内存 · Metal · MacBook Air M4](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/speed_metal_zh.png)

| 输出（x4） | 图块 | 时间，秒 | 进程内存峰值，GB |
|---:|---:|---:|---:|
| 1024 × 1024 | 1 | 15.0 | 4.1 |
| 2048 × 2048 | 9 | 152 | 4.2 |
| 4096 × 4096 | 25 | 434 | 4.3 |

### CPU · MacBook Air M4

测试平台: MacBook Air M4（24 GB），无风扇，仅 CPU（`CMF_GPU=0`），单遍。

![速度与内存 · CPU · MacBook Air M4](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/speed_cpu_m4_zh.png)

| 输出（x4） | 图块 | 时间，秒 | 进程内存峰值，GB |
|---:|---:|---:|---:|
| 1024 × 1024 | 1 | 42.8 | 7.1 |
| 1536 × 1536 | 4 | 174 | 7.5 |
| 2048 × 2048 | 9 | 414 | 7.7 |

### CPU · Xeon，12 vCPU

测试平台: L4 实例的主机，Intel Xeon 2.2 GHz（Cascade Lake），12 vCPU，不使用 GPU（`CMF_GPU=0`），单遍。在支持 AVX-512 VNNI 时，Transformer 的 8 位乘积以 int8 × int8 运行（与 CUDA 图片相差 43.8–46.0 dB PSNR；`CMF_KSR_INT8=0` 保留浮点乘积）。

![速度与内存 · CPU · Xeon，12 vCPU](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf/resolve/main/assets/speed_cpu_zh.png)

| 输出（x4） | 图块 | 时间，秒 | 进程内存峰值，GB |
|---:|---:|---:|---:|
| 1024 × 1024 | 1 | 144 | 8.9 |
| 1536 × 1536 | 4 | 557 | 8.9 |

### 校验

```bash
sha256sum Kandinsky-ImageSR-2.0-Prune-2.7B-q8_2f.cmf
cortiq verify Kandinsky-ImageSR-2.0-Prune-2.7B-q8_2f.cmf
```

许可证 MIT，与来源一致；FLUX.1-schnell 自编码器为 Apache-2.0。
