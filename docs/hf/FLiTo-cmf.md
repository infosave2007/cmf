---
license: other
license_name: apple-amlr
license_link: LICENSE
library_name: cortiq
base_model: apple/FLiTo
base_model_relation: quantized
pipeline_tag: image-to-3d
tags:
  - cmf
  - cortiq
  - image-to-3d
  - 3d
  - gaussian-splatting
  - cuda
  - metal
  - vulkan
---

# FLiTo — CMF

[![Downloads of all our models](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Finfosave2007%2Fcmf%2Fbadges%2Fmodel-downloads.json&label=downloads%2C%20all%20our%20models)](https://huggingface.co/infosave) [![cortiq-core downloads](https://img.shields.io/crates/d/cortiq-core?label=cortiq-core%20downloads&color=2ea44f&logo=rust)](https://crates.io/crates/cortiq-core)

[FLiTo](https://huggingface.co/apple/FLiTo) is a one-step image-to-3D model from Apple's machine learning research: from one
picture of an object it generates the latent tokens of the LiTo tokenizer, which decodes them into 3D Gaussians with
view-dependent colour. Here the one-step generator, the tokenizer's decoders, the DINOv2 image encoder and TRELLIS's
sparse-structure decoder are packed into a single [CMF](https://github.com/infosave2007/cmf) file for `cortiq`, a Rust
inference engine with no Python and no ML framework. Measured:

- **NVIDIA RTX PRO 4000 Blackwell (24 GB, 145 W), CUDA:** 0.59 s a picture, from the picture to about 570 000 Gaussians in host memory (mean of 8 pictures, the model loaded).
- **NVIDIA RTX 3060 (12 GB):** 1.77 s a picture through CUDA, 2.10 s through Vulkan, 4.8 / 5.3 GB of the card at peak.
- **MacBook Air M4 (10-core GPU), Metal:** 17.5 s a picture, 5.9 GB of memory at peak.
- **Closer to float32 than the release's own demo:** the generated latent is 1.8 % from the float32 reference, the bfloat16 demo's 12.4 %; the occupied cells match the float32 ones with IoU 0.993, the demo's 0.958.
- **One file, nothing else to download:** 2.50 GB at 16 bits, 1.50 GB with 8-bit block projections.

**Research use only**, under the Apple Machine Learning Research Model license of the source (see [License](#license-and-credits)).

[English](#quick-start) · [Русский](#документация-на-русском) · [中文](#中文文档)

## Quick start

```bash
cargo install --locked cortiq-cli
hf download infosave/FLiTo-cmf FLiTo-1step-f16.cmf --local-dir .
cortiq sculpt --model FLiTo-1step-f16.cmf --input object.png --output object.ply --render views.png
```

The picture's transparency marks the object: pass a PNG or WebP with the background cut out. `--render` adds a strip of four
views of the result (`--views`, `--size`); several `--input` pictures run with one load into the `--output` directory; `--seed`
picks the noise. The `.ply` holds 3D Gaussians with third-order spherical harmonics, the layout 3D Gaussian Splatting viewers
read. Needs cortiq 0.9.63 or later. Add `--features cuda` to the install for the CUDA backend (`CMF_GPU=cuda`); on a Mac the
Metal backend is built in. Prebuilt binaries for Linux, macOS and Windows are on the
[releases page](https://github.com/infosave2007/cmf/releases).

## Examples

Pictures from TRELLIS's example set (left), the 16-bit file on CUDA, four views of each result rendered by `cortiq sculpt --render`.

![elephant](https://huggingface.co/infosave/FLiTo-cmf/resolve/main/assets/elephant.webp)

![dragon](https://huggingface.co/infosave/FLiTo-cmf/resolve/main/assets/dragon.webp)

![castle](https://huggingface.co/infosave/FLiTo-cmf/resolve/main/assets/castle.webp)

![pirate ship](https://huggingface.co/infosave/FLiTo-cmf/resolve/main/assets/pirate_ship.webp)

![mech](https://huggingface.co/infosave/FLiTo-cmf/resolve/main/assets/mech.webp)

![lantern](https://huggingface.co/infosave/FLiTo-cmf/resolve/main/assets/lantern.webp)

![robot crab](https://huggingface.co/infosave/FLiTo-cmf/resolve/main/assets/robot_crab.webp)

![biplane](https://huggingface.co/infosave/FLiTo-cmf/resolve/main/assets/biplane.webp)

## Files

| file | weights | size |
|---|---|---:|
| `FLiTo-1step-f16.cmf` | 16-bit, **default** | 2.50 GB |
| `FLiTo-1step-q8_2f.cmf` | 8-bit block projections | 1.50 GB |

One file: the generator, the LiTo tokenizer's voxel and Gaussian decoders, DINOv2 ViT-L/14 with registers (Apache-2.0) and
TRELLIS's sparse-structure decoder (MIT). In the 8-bit file the block projections of DINOv2 and of the generator are
quantized; the decoders, the norms and the embeddings keep 16 bits. It is a smaller download only: the GPU programs widen it
to 16 bits at load, so speed and memory are the same, and its objects keep their shape while the fine details drift (below).

## Quality

The elephant of TRELLIS's examples, one noise for every row; each stage is fed the reference's input, so the error is the
stage's own. "f32": the authors' code in float32. "bf16 demo": the same code in the release's demo mode (bfloat16 autocast).

| | latent | cells IoU | views PSNR, dB |
|---|---:|---:|---:|
| `f16`, CUDA, to f32 | 1.8 % | 1.000 | 57.6–61.4 |
| bf16 demo, to f32 | 12.4 % | 0.958 | |

From the picture to the Gaussians in one go (each stage fed by ours), the `f16` file on CUDA is 2.6 % from the float32 latent
and keeps the occupied cells with IoU 0.993. Over the 8 example pictures, the views of the `f16` file on Metal are 36.6–57.6 dB
from the CUDA ones, those on Vulkan (RTX 3060) 36.6–59.0 dB from CUDA's on the same card: as far apart as CUDA on two cards
(36.9–58.7 dB). The views of the `q8_2f` file are 22.9–41.5 dB from those of the `f16` file.

## Performance

`cortiq sculpt --timings` over 8 pictures in one process, the model loaded: the time from the prepared picture to the
Gaussians in host memory. Writing the `.ply` (0.1–0.2 s) is not counted. Read each backend's section on its own.

### CUDA · NVIDIA RTX PRO 4000 Blackwell

Stand: NVIDIA RTX PRO 4000 Blackwell (24 GB, 145 W power limit), the CUDA backend (`CMF_GPU=cuda`).

| stage | time, s |
|---|---:|
| image encoder (DINOv2 + patches) | 0.035 |
| generator (one step) | 0.394 |
| voxels (tokenizer's voxel decoder + TRELLIS) | 0.056 |
| Gaussians (tokenizer's Gaussian decoder) | 0.108 |
| **total** | **0.593** (0.572–0.618) |

The first picture of a process takes 2.1 s: the kernels are built for the card.

### CUDA · NVIDIA RTX 3060

Stand: NVIDIA GeForce RTX 3060 (12 GB, 170 W), the CUDA backend (`CMF_GPU=cuda`); 4.8 GB of the card at peak.

| stage | time, s |
|---|---:|
| image encoder (DINOv2 + patches) | 0.067 |
| generator (one step) | 1.339 |
| voxels (tokenizer's voxel decoder + TRELLIS) | 0.155 |
| Gaussians (tokenizer's Gaussian decoder) | 0.205 |
| **total** | **1.767** (1.722–1.819) |

The first picture of a process takes 2.3 s.

### Vulkan · NVIDIA RTX 3060

Stand: the same RTX 3060, the Vulkan backend (the default without `CMF_GPU=cuda`); 5.3 GB of the card at peak.

| stage | time, s |
|---|---:|
| image encoder (DINOv2 + patches) | 0.085 |
| generator (one step) | 1.529 |
| voxels (tokenizer's voxel decoder + TRELLIS) | 0.204 |
| Gaussians (tokenizer's Gaussian decoder) | 0.275 |
| **total** | **2.093** (2.049–2.157) |

The first picture of a process takes 4.0 s: the shaders are built for the card and kept in a cache for the next run. The
resident Vulkan program needs 16×16 matrix units (NVIDIA); other cards run the model operation by operation.

### Metal · MacBook Air M4

Stand: MacBook Air, Apple M4 with a 10-core GPU, 24 GB, the Metal backend (the default on a Mac).

| stage | time, s |
|---|---:|
| image encoder (DINOv2 + patches) | 0.46 |
| generator (one step) | 14.20 |
| voxels (tokenizer's voxel decoder + TRELLIS) | 1.33 |
| Gaussians (tokenizer's Gaussian decoder) | 1.50 |
| **total** | **17.49** (15.70–18.64) |

The fanless Air slows down over a long run: a single picture takes 15–16 s. The process peaks at 5.9 GB of memory, so a 16 GB
Mac runs it. The products run on Metal 4's `matmul2d` where the GPU has it (M4 and later), on simdgroup matrices before that.

## Verify

```bash
sha256sum FLiTo-1step-f16.cmf
cortiq verify FLiTo-1step-f16.cmf
```

Each stage was compared with the reference's tensors on the same input: `cortiq sculpt --model FILE --check DUMP_DIR` repeats it
([scripts/flito](https://github.com/infosave2007/cmf/tree/master/scripts/flito)).

## License and credits

Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement.

These files are a Model Derivative of [apple/FLiTo](https://huggingface.co/apple/FLiTo) (`flito_1step.ckpt`), for research
purposes only, under the same agreement ([LICENSE](LICENSE)). Changes: the weights are converted from PyTorch to CMF, the
16-bit file stores them in float16 and the 8-bit file quantizes the block projections to 8 bits; DINOv2 (Meta, Apache-2.0) and
the sparse-structure decoder of [TRELLIS](https://github.com/microsoft/TRELLIS) (Microsoft, MIT), which the source code
downloads at runtime, are packed into the same file; the network runs in cortiq's own Rust implementation instead of the
authors' code. Not endorsed by Apple. The example pictures are from TRELLIS's repository (MIT).

Paper: D. Chan, N. Nezakati, M. Kocabas, V. Saragadam, O. Tuzel, J.-H. R. Chang, *FLiTo: Fast High-Fidelity 3D Generation via
Image Supervision*, ICLR 2027 ([arXiv](https://arxiv.org/abs/2612.29504), [code](https://github.com/apple-aiml-research/ml-flito)).

## Документация на русском

[FLiTo](https://huggingface.co/apple/FLiTo) — одношаговая модель «картинка → 3D» от исследователей машинного обучения Apple: по
одной картинке объекта она порождает латентные токены токенизатора LiTo, а тот раскрывает их в 3D-гауссианы с цветом, зависящим
от направления взгляда. Здесь одношаговый генератор, декодеры токенизатора, кодировщик картинки DINOv2 и декодер разреженной
структуры TRELLIS упакованы в один файл [CMF](https://github.com/infosave2007/cmf) для `cortiq` — движка на Rust без Python и
ML-фреймворков. Измерено:

- **NVIDIA RTX PRO 4000 Blackwell (24 ГБ, 145 Вт), CUDA:** 0,59 с на картинку — от картинки до примерно 570 000 гауссиан в памяти (среднее по 8 картинкам, модель загружена).
- **NVIDIA RTX 3060 (12 ГБ):** 1,77 с на картинку через CUDA, 2,10 с через Vulkan, пик 4,8 / 5,3 ГБ карты.
- **MacBook Air M4 (GPU на 10 ядер), Metal:** 17,5 с на картинку, пик памяти 5,9 ГБ.
- **Ближе к float32, чем собственное демо релиза:** порождённый латент в 1,8 % от эталона float32, у демо в bfloat16 — 12,4 %; занятые ячейки совпадают с эталонными с IoU 0,993, у демо — 0,958.
- **Один файл, больше ничего качать не нужно:** 2,50 ГБ в 16 битах, 1,50 ГБ с 8-битными проекциями блоков.

**Только для исследований** — по лицензии Apple Machine Learning Research Model исходника (см. [License](#license-and-credits)).

### Быстрый старт

```bash
cargo install --locked cortiq-cli
hf download infosave/FLiTo-cmf FLiTo-1step-f16.cmf --local-dir .
cortiq sculpt --model FLiTo-1step-f16.cmf --input object.png --output object.ply --render views.png
```

Объект задаёт прозрачность картинки: подайте PNG или WebP с вырезанным фоном. `--render` добавляет полосу из четырёх видов
результата (`--views`, `--size`); несколько картинок в `--input` идут с одной загрузкой в каталог `--output`; `--seed` выбирает
шум. В `.ply` — 3D-гауссианы со сферическими гармониками третьего порядка, формат, который читают просмотрщики 3D Gaussian
Splatting. Нужна версия cortiq 0.9.63 или новее. Для бэкенда CUDA (`CMF_GPU=cuda`) добавьте к установке `--features cuda`; на Mac
бэкенд Metal встроен. Готовые сборки для Linux, macOS и Windows — на [странице релизов](https://github.com/infosave2007/cmf/releases).

### Файлы и качество

`FLiTo-1step-f16.cmf` (16 бит, по умолчанию, 2,50 ГБ) и `FLiTo-1step-q8_2f.cmf` (8-битные проекции блоков DINOv2 и генератора,
1,50 ГБ). 8-битный файл выигрывает только в размере загрузки: программы GPU расширяют его до 16 бит при загрузке, скорость и память
те же; форма объектов сохраняется, мелкие детали смещаются. На 8 картинках-примерах виды файла `f16` на Metal — в 36,6–57,6 дБ PSNR
от видов CUDA, на Vulkan (RTX 3060) — в 36,6–59,0 дБ от CUDA на той же карте, как CUDA на двух разных картах (36,9–58,7 дБ); виды
`q8_2f` — в 22,9–41,5 дБ от видов `f16`. Сравнение со слоями float32 — в таблице Quality выше.

### Скорость

| бэкенд | изображение | генератор | воксели | гауссианы | **всего, с** |
|---|---:|---:|---:|---:|---:|
| CUDA, RTX PRO 4000 Blackwell | 0,035 | 0,394 | 0,056 | 0,108 | **0,593** |
| CUDA, RTX 3060 | 0,067 | 1,339 | 0,155 | 0,205 | **1,767** |
| Vulkan, RTX 3060 | 0,085 | 1,529 | 0,204 | 0,275 | **2,093** |
| Metal, MacBook Air M4 | 0,46 | 14,20 | 1,33 | 1,50 | **17,49** |

Первая картинка процесса: 2,1 с (Blackwell, CUDA), 2,3 с (3060, CUDA), 4,0 с (3060, Vulkan — шейдеры собираются и кэшируются).
Без вентилятора Air замедляется на длинном прогоне: одна картинка — 15–16 с. Программе Vulkan нужны матричные блоки 16×16 (NVIDIA);
на других картах модель идёт по одной операции.

## 中文文档

[FLiTo](https://huggingface.co/apple/FLiTo) 是 Apple 机器学习研究团队的单步"图像 → 3D"模型：从一张物体图片生成 LiTo 分词器的
潜在 token，再由分词器解码为颜色随视角变化的 3D 高斯。这里把单步生成器、分词器的解码器、DINOv2 图像编码器和 TRELLIS 的稀疏结构
解码器打包成一个 [CMF](https://github.com/infosave2007/cmf) 文件，供 `cortiq`（无 Python、无 ML 框架的 Rust 推理引擎）使用。实测：

- **NVIDIA RTX PRO 4000 Blackwell（24 GB，145 W），CUDA：** 每张图片 0.59 秒，从图片到内存中约 57 万个高斯（8 张图片平均，模型已加载）。
- **NVIDIA RTX 3060（12 GB）：** 每张图片 CUDA 1.77 秒，Vulkan 2.10 秒，显存峰值 4.8 / 5.3 GB。
- **MacBook Air M4（10 核 GPU），Metal：** 每张图片 17.5 秒，内存峰值 5.9 GB。
- **比发布版自带的演示更接近 float32：** 生成的潜变量与 float32 参考相差 1.8 %，bfloat16 演示为 12.4 %；占用单元与参考的 IoU 为 0.993，演示为 0.958。
- **一个文件，无需其他下载：** 16 位 2.50 GB，8 位块投影 1.50 GB。

**仅供研究使用**，遵循源模型的 Apple Machine Learning Research Model 许可（见 [License](#license-and-credits)）。

### 快速开始

```bash
cargo install --locked cortiq-cli
hf download infosave/FLiTo-cmf FLiTo-1step-f16.cmf --local-dir .
cortiq sculpt --model FLiTo-1step-f16.cmf --input object.png --output object.ply --render views.png
```

物体由图片的透明度标出：请使用已去除背景的 PNG 或 WebP。`--render` 另存结果的四个视角（`--views`、`--size`）；`--input` 可给多张
图片，一次加载，输出到 `--output` 目录；`--seed` 选择噪声。`.ply` 为三阶球谐的 3D 高斯，3D Gaussian Splatting 查看器可直接读取。
需要 cortiq 0.9.63 或更高版本。CUDA 后端（`CMF_GPU=cuda`）安装时加 `--features cuda`；Mac 上内置 Metal 后端。Linux、macOS 和
Windows 的预编译版本见[发布页](https://github.com/infosave2007/cmf/releases)。

### 文件与质量

`FLiTo-1step-f16.cmf`（16 位，默认，2.50 GB）和 `FLiTo-1step-q8_2f.cmf`（DINOv2 与生成器块投影为 8 位，1.50 GB）。8 位文件只是
下载更小：GPU 程序加载时把它展开为 16 位，速度和内存相同；物体形状不变，细节略有偏移。在 8 张示例图片上，`f16` 文件在 Metal 上的
视图与 CUDA 视图相差 36.6–57.6 dB PSNR，Vulkan（RTX 3060）与同卡 CUDA 相差 36.6–59.0 dB，与两张不同显卡上的 CUDA 之间相当
（36.9–58.7 dB）；`q8_2f` 的视图与 `f16` 相差 22.9–41.5 dB。与 float32 的逐层比较见上方 Quality 表。

### 速度

| 后端 | 图像编码 | 生成器 | 体素 | 高斯 | **合计，秒** |
|---|---:|---:|---:|---:|---:|
| CUDA，RTX PRO 4000 Blackwell | 0.035 | 0.394 | 0.056 | 0.108 | **0.593** |
| CUDA，RTX 3060 | 0.067 | 1.339 | 0.155 | 0.205 | **1.767** |
| Vulkan，RTX 3060 | 0.085 | 1.529 | 0.204 | 0.275 | **2.093** |
| Metal，MacBook Air M4 | 0.46 | 14.20 | 1.33 | 1.50 | **17.49** |

进程的第一张图片：2.1 秒（Blackwell，CUDA）、2.3 秒（3060，CUDA）、4.0 秒（3060，Vulkan：着色器编译并缓存）。无风扇的 Air
在长时间运行时会降频：单张图片 15–16 秒。Vulkan 常驻程序需要 16×16 矩阵单元（NVIDIA）；其他显卡逐个算子运行。
