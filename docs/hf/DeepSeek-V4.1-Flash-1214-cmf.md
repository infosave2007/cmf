---
license: mit
library_name: cortiq
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1214
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
  - cmf
  - cortiq
  - quantized
  - moe
  - q4tp
  - q2tp
  - gptq
  - cuda
  - vulkan
language:
  - en
  - zh
  - ru
---

# DeepSeek-V4.1-Flash-1214 — CMF

[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (384 routed experts and a
shared one, 6 a token, Engram n-gram memory) as single [CMF](https://github.com/infosave2007/cmf) files for `cortiq`,
a Rust engine with no Python. The whole model runs on the GPU through CUDA or Vulkan; experts the card cannot hold
come from host RAM, then from the file.

[English](#quick-start) · [Русский](#документация-на-русском) · [中文](#中文文档)

## Quick start

```bash
cargo install --locked cortiq-cli --features cuda
hf download infosave/DeepSeek-V4.1-Flash-1214-cmf --include "dsv41-1214-code-q2tp.*" --local-dir .
CMF_GPU=cuda cortiq serve dsv41-1214-code-q2tp.cmf --port 8080
```

The files need cortiq 0.9.46 or newer (FP4 Engram tables, experts placed by the routing profile). Without
`--features cuda` the build runs on Vulkan: `CMF_GPU=wgpu` (on a
headless Linux host `libvulkan1 libglvnd0 libegl1 libgl1 libglx0` and `XDG_RUNTIME_DIR=/tmp`).

## Files

| File | Size | Experts a layer | Routed experts | Experts total |
|---|---:|---:|---|---:|
| `dsv41-1214-q4tp.cmf` | 400.5 GB | 384 | q4tp | 290 GB |
| `dsv41-1214-q2tp.cmf` | 309.7 GB | 384 | q2tp-v2 (GPTQ: gate, up q2tp; down q4tp) | 199 GB |
| `dsv41-1214-code-q4tp.cmf` | 211.6 GB | 128 | q4tp | 96.7 GB |
| `dsv41-1214-code-q2tp.cmf` | 213.3 GB | 192 | q2tp-v2 | 99.7 GB |

sha256:
`code-q2tp` `20d8f64706faed566631af45a1338dddcafebe8de15dce938454213be282de2a`,
`code-q4tp` `eab22d6480273a3797715baf3160e3986d71e038add392a8950ca2cf623c5cab`.

Attention, routers, the shared expert and the head are q4tp in every file. The Engram tables (layers 1 and 14) hold
E2M1 nibbles under DeepSeek's E8M0 scales ×64: 104 GB instead of 203, row cosine to the source 0.994.

The `code` files keep the experts a coding mix of prompts uses most (code 35 %, web pages 30 %, reasoning 15 %, agent
traces 10 %, general text 10 %), chosen per layer by the router's weight. The 192-expert cut keeps 87 % of that weight
on code and 73 % on general text; the 128-expert cut 74 % and 55 %, and it slips on copied names and on languages
other than English. **For coding take `code-q2tp`**: the same size, far better text.

Each file has a `.profile` beside it: how often the router picks each expert. cortiq puts the hottest experts on the
card first and the next ones in RAM; download it with the file (`--include "<file>.*"`).

## Performance

RTX PRO 6000 Blackwell (96 GB) with 176 GB RAM, greedy:

| | `code-q2tp` (192 experts) | `code-q4tp` (128 experts) |
|---|---:|---:|
| CUDA, a 256-token coding answer (`cortiq run`) | 63.7 tok/s | 60.7 tok/s |
| CUDA, the server over ten short tasks | 15–51 tok/s | 17–52 tok/s |
| Vulkan, the 256-token answer | 28.3 tok/s | 38.2 tok/s |
| start, file in the page cache | 10 s | 9 s |
| perplexity, wiki.test.raw / code (8 × 512) | 12.96 / 4.25 | 22.95 / 5.06 |
| ten checked tasks | 8 pass | 6 pass |

`code-q2tp` passes Python, Rust, SQL, JSON, a bug fix, arithmetic and a Russian answer; it misses an ISO-duration
parser edge case and ran out of 6000 tokens on a canvas game page. A short request starts with experts the last one
did not use, so the server's speed over different tasks is below one long answer's. The first run after a boot also
reads the Engram rows from the disk: give it a warm-up request.

An A100 40 GB with 83 GB RAM holds 71 % of `code-q4tp`'s experts between the card and RAM and reads the rest from
the disk on every token: 1.3 tok/s.

## Hardware

**The speed is where the experts lie.** A token picks 6 experts in each of 40 layers. One on the card costs nothing
extra, one in host RAM is a copy over PCIe, one in neither is a read of the file.

- 96 GB card: either `code` file, almost all of it on the card.
- 48–80 GB card: a `code` file with RAM for the rest of its 97–100 GB of experts, and more for the page cache of the
  Engram tables (104 GB).
- Full files: card plus RAM ≥ ~300 GB (q4tp) or ~200 GB (q2tp), or several cards.

`cortiq bench` feeds a synthetic prompt whose picks cluster; its decode is a ceiling. Quote `cortiq run` or the server
on real text. Switches: `CMF_DSV41_PROFILE` (another routing profile), `CMF_DSV41_PIN=0` (no pinned experts),
`CMF_DSV41_SPEC=N` or `auto` (DSpark drafts; off by default where experts stream: 52.8 against 63.7 tok/s), `CMF_DSV41_CTX` (cache positions, 32768 by default), `CMF_GPU_VRAM_MB`.

## Usage

The server exposes `/v1/chat/completions`, `/v1/completions`, `/v1/models` and a web interface. The model answers
directly by default; `"enable_thinking": true` turns on its reasoning. DeepSeek recommends temperature 1.0 and top-p
1.0.

## Verify the download

```bash
cortiq verify dsv41-1214-code-q2tp.cmf
```

## License

MIT, as the original weights. CMF and cortiq: [infosave2007/cmf](https://github.com/infosave2007/cmf).

---

## Документация на русском

DeepSeek-V4.1-Flash-1214 в одном файле CMF для `cortiq` (Rust, без Python). Вся модель идёт на GPU через CUDA или
Vulkan; эксперты, которые не помещаются в карту, берутся из RAM, затем из файла.

```bash
cargo install --locked cortiq-cli --features cuda
hf download infosave/DeepSeek-V4.1-Flash-1214-cmf --include "dsv41-1214-code-q2tp.*" --local-dir .
CMF_GPU=cuda cortiq serve dsv41-1214-code-q2tp.cmf --port 8080
```

Нужен cortiq 0.9.46 или новее. Без `--features cuda` сборка работает через Vulkan (`CMF_GPU=wgpu`).

Файлы: `q4tp` (400,5 ГБ, все 384 эксперта), `q2tp` (309,7 ГБ, эксперты q2tp-v2 GPTQ), `code-q4tp` (211,6 ГБ, 128
экспертов на слой), `code-q2tp` (213,3 ГБ, 192 эксперта на слой). Таблицы Engram в E2M1: 104 ГБ вместо 203.
Урезка под код выбрана по весу роутера на смеси: код 35 %, веб-страницы 30 %, рассуждения 15 %, агенты 10 %, общий
текст 10 %. 192 эксперта сохраняют 87 % веса на коде и 73 % на общем тексте, 128 — 74 % и 55 %. **Для кода берите
`code-q2tp`**: тот же размер, текст намного лучше. Рядом с каждым файлом лежит `.profile` — как часто роутер выбирает
каждого эксперта; cortiq ставит самых горячих на карту, следующих в RAM. Скачивайте его вместе с файлом.

RTX PRO 6000 (96 ГБ) и 176 ГБ RAM, `code-q2tp` / `code-q4tp`: CUDA 63,7 / 60,7 ток/с на ответе в 256 токенов,
сервер на десяти коротких задачах 15–51 / 17–52 ток/с, Vulkan 28,3 / 38,2 ток/с, старт 10 / 9 с. Perplexity wiki
12,96 / 22,95, код 4,25 / 5,06. Задачи: 8 / 6 из 10. На A100 40 ГБ + 83 ГБ RAM `code-q4tp` даёт 1,3 ток/с: эксперты
не помещаются в карту и RAM вместе.

Скорость определяется тем, где лежат эксперты: на карте — бесплатно, в RAM — копия по PCIe, иначе — чтение файла.
Карта 96 ГБ: любой `code`-файл. Карта 48–80 ГБ: `code`-файл и RAM на остаток экспертов (97–100 ГБ всего). Полные
файлы: карта + RAM ≥ ~300 ГБ (q4tp) или ~200 ГБ (q2tp). `cortiq bench` даёт потолок, а не скорость диалога.

## 中文文档

DeepSeek-V4.1-Flash-1214 的单文件 CMF 版本，供 `cortiq`（Rust 引擎，无需 Python）使用。整个模型通过 CUDA 或
Vulkan 在 GPU 上运行；显卡放不下的专家先从内存读取，再从文件读取。

```bash
cargo install --locked cortiq-cli --features cuda
hf download infosave/DeepSeek-V4.1-Flash-1214-cmf --include "dsv41-1214-code-q2tp.*" --local-dir .
CMF_GPU=cuda cortiq serve dsv41-1214-code-q2tp.cmf --port 8080
```

需要 cortiq 0.9.46 或更新版本。不加 `--features cuda` 时通过 Vulkan 运行（`CMF_GPU=wgpu`）。

文件：`q4tp`（400.5 GB，全部 384 个专家）、`q2tp`（309.7 GB，专家为 q2tp-v2 GPTQ）、`code-q4tp`（211.6 GB，
每层 128 个专家）、`code-q2tp`（213.3 GB，每层 192 个专家）。Engram 表为 E2M1：104 GB（原为 203 GB）。
编程裁剪按路由权重选出（代码 35%、网页 30%、推理 15%、智能体 10%、通用文本 10%）。128 个专家保留代码权重的 74%、
通用文本的 55%；192 个专家保留 87% 和 73%。**编程请用 `code-q2tp`**：大小相同，文本质量好得多。每个文件旁有
`.profile`（路由选择各专家的频率）；cortiq 先把最热的专家放到显卡，其次放到内存。请与文件一起下载。

RTX PRO 6000（96 GB）+ 176 GB 内存，`code-q2tp` / `code-q4tp`：256 词元代码回答 CUDA 63.7 / 60.7 tok/s，服务器跑
十个短任务 15–51 / 17–52 tok/s，Vulkan 28.3 / 38.2 tok/s，启动 10 / 9 秒。困惑度 wiki 12.96 / 22.95，代码
4.25 / 5.06。任务：10 个中通过 8 / 6 个。A100 40 GB + 83 GB 内存上 `code-q4tp` 为 1.3 tok/s（专家放不进显卡和内存）。

速度取决于专家所在位置：显卡上不额外耗时，内存中需经 PCIe 复制，否则需读文件。96 GB 显卡：任一 `code` 文件。
48–80 GB 显卡：`code` 文件加足够内存（专家共 97–100 GB）。完整文件：显卡 + 内存 ≥ 约 300 GB（q4tp）或约 200 GB
（q2tp）。`cortiq bench` 给出的是上限，而非对话速度。
