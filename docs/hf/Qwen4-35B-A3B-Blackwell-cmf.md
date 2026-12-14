---
license: apache-2.0
library_name: cortiq
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
pipeline_tag: text-generation
tags:
  - cmf
  - cortiq
  - quantized
  - moe
  - nvfp4
  - fp4
  - blackwell
  - cuda
  - speculative-decoding
language:
  - en
  - ru
  - zh
---

# Qwen4-35B-A3B for NVIDIA Blackwell — CMF, NVFP4

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) as one [CMF](https://github.com/infosave2007/cmf) file for
NVIDIA Blackwell cards: the experts are stored in NVFP4, the 4-bit format that the card's tensor cores multiply directly.
Two drafters lie beside it, DFlash 2 and the model's own MTP head. It runs on `cortiq`, a Rust engine with no Python.

Measured on one RTX PRO 6000 Blackwell (96 GB) with `cortiq serve`, one request at a time:

- **Decode:** 332 tok/s in conversation, 573 on JSON, 261 on prose (greedy).
- **Prompt:** 16 700 tokens in 0.96 s, 33 400 in 1.92 s.
- **Accuracy:** perplexity 6.787 on wikitext-2 and 2.947 on source code, against 6.818 and 2.960 for the `q4tp` file.

For any other card, for a Mac or for a CPU take the files of
[Qwen4-35B-A3B-cmf](https://huggingface.co/infosave/Qwen4-35B-A3B-cmf).

[English](#requirements) · [Русский](#документация-на-русском) · [中文](#中文说明)

## Requirements

| | |
|---|---|
| card | NVIDIA Blackwell (compute capability 12.0: RTX 50, RTX PRO Blackwell). Only the RTX PRO 6000 was measured |
| card memory | 25 GB at prompts up to 33 000 tokens; 21 GB with `CMF_GPU_VRAM_MB=22000`, for a 24 GB card |
| system memory | the 11.4 GB n-gram table stays in RAM |
| CUDA | a driver with CUDA 12.9 or newer, and `libnvrtc` of 12.9 or newer on the library path |
| cortiq | a build with CUDA from the branch `qwen4-blackwell`: release 0.9.44 does not read NVFP4 files |

## Quick start

```bash
cargo install --git https://github.com/infosave2007/cmf --branch qwen4-blackwell cortiq-cli --features cuda
hf download infosave/Qwen4-35B-A3B-Blackwell-cmf --include "*.cmf" "*.sha256" --local-dir .
sha256sum -c qwen4-35b-a3b-nvfp4.cmf.sha256
CMF_GPU=cuda cortiq run qwen4-35b-a3b-nvfp4.cmf --no-think --greedy --max-tokens 512 \
  --prompt "Write a concise Python function merge_intervals(intervals) that merges overlapping intervals."
```

The first start compiles the GPU kernels (a little over a minute here) and keeps them in `~/.cache/cortiq/cuda`; later
starts skip that. Keep the three
`.cmf` files in one folder: the drafters are found by their names.

## Server

`cortiq serve` is an OpenAI-compatible HTTP API with a web page on the same port.

```bash
CMF_GPU=cuda CMF_MAX_SEQ=131072 cortiq serve qwen4-35b-a3b-nvfp4.cmf --port 8080 --host 127.0.0.1
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a Python function that checks whether a string is a palindrome."}],
  "max_tokens": 512, "temperature": 0, "enable_thinking": false, "stream": true
}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Explain what a bounded LRU cache is."}],
    extra_body={"reasoning_effort": "low"},
)
print(r.choices[0].message.content)
```

| endpoint | what it does |
|---|---|
| `POST /v1/chat/completions` | a chat turn; `stream: true` sends the answer as it is decoded |
| `POST /v1/completions` | the continuation of a `prompt` |
| `GET /v1/models` | the served model |
| `GET /healthz` | 200 while the server is up |
| `GET /` | the web page |

`--host 127.0.0.1` keeps the server local; the default is every interface, and no API key is checked.

## Settings

| setting | meaning |
|---|---|
| `--no-think`, `--reasoning-effort LEVEL` | the reasoning level: `xhigh`, `high` (the default), `low` or `off` |
| `CMF_MAX_SEQ=N` | the longest conversation, 32 768 tokens by default |
| `CMF_DFLASH_PICK=mtp` | the MTP head drafts instead of DFlash 2: a little faster on prose, slower on JSON |
| `CMF_DFLASH=0` | DFlash 2 is not used |
| `CMF_GPU_VRAM_MB=N` | a limit on the card memory; experts that do not fit stay in system memory |

## Speed

Stand: RTX PRO 6000 Blackwell Server Edition, Google Colab, CUDA.

![Decode speed by kind of text](assets/drafts_cuda_en.png)

| decode, tok/s | conversation | JSON | prose |
|---|---:|---:|---:|
| DFlash 2 (the default) | 332 | 573 | 261 |
| MTP head | 310 | 428 | 270 |
| no drafts | 206 | 206 | 208 |
| DFlash 2, temperature 0.7, top-p 0.95 | 258 | 378 | 212 |
| DFlash 2, thinking on | 337 | 618 | 263 |

One request at a time, up to 1 024 new tokens; greedy and thinking off unless the row says otherwise.

![Speed by prompt length](assets/len_cuda_en.png)

A coding task after N tokens of code, 256 new tokens, greedy, the mean of two runs:

| prompt, tokens | first token, s | prompt, tok/s | decode, tok/s | card memory, GB |
|---:|---:|---:|---:|---:|
| 116 | 0.04 | 2 900 | 451 | 24.0 |
| 1 085 | 0.09 | 11 540 | 359 | 24.0 |
| 4 082 | 0.21 | 19 070 | 354 | 24.0 |
| 7 937 | 0.44 | 18 160 | 361 | 24.0 |
| 15 914 | 0.88 | 18 050 | 334 | 24.7 |
| 32 988 | 1.92 | 17 190 | 271 | 25.2 |
| 60 038 | 3.57 | 16 800 | 224 | 27.3 |

With the engine held to less memory on the same card (`CMF_GPU_VRAM_MB`); every expert still fits. A smaller card is also
slower by itself:

| limit | conversation / JSON / prose, tok/s | 16 700-token prompt, s | card memory, GB |
|---|---:|---:|---:|
| none | 332 / 573 / 261 | 0.96 | 25.3 |
| 30 000 MB | 331 / 573 / 261 | 0.99 | 24.5 |
| 22 000 MB | 312 / 544 / 246 | 1.50 | 20.9 |

## Accuracy

Perplexity over six windows of 16 384 tokens, drafts off, lower is better:

| file | wikitext-2 | source code |
|---|---:|---:|
| `nvfp4` | 6.787 | 2.947 |
| `q4tp` | 6.818 | 2.960 |

Against a PyTorch f32 forward on the original bf16 weights, over 32 answer positions, the mean KL is 0.057 for `nvfp4` and
0.092 for `q4tp`. Thirty-two positions are a check, not a benchmark.

## Files

| file | bytes | what it is |
|---|---:|---|
| `qwen4-35b-a3b-nvfp4.cmf` | 32 794 187 194 | the model: experts in NVFP4, the n-gram table in q4tp, attention, Gated DeltaNet, embeddings and `lm_head` in q8_2f |
| `qwen4-35b-a3b-nvfp4.dflash.cmf` | 526 340 096 | the DFlash 2 drafter of [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), q8_2f |
| `qwen4-35b-a3b-nvfp4.mtp.cmf` | 553 672 704 | the MTP draft head |

Each has a `.sha256` file beside it. `cortiq verify FILE` checks every tensor's hash.

## Troubleshooting

| the log says | what to do |
|---|---|
| `the FP4 tensor cores stay off, their kernels do not build here` | put `libnvrtc` 12.9 or newer on `LD_LIBRARY_PATH`; the model runs without it, its prompts more slowly |
| `the sequence continues on the host path` | the card refused a launch and the CPU took over: please open an [issue](https://github.com/infosave2007/cmf/issues) with the line above it |
| an unknown tensor type when the file is opened | the installed `cortiq` is too old: build it as in Quick start |

## Limits

- Text only: the vision encoder is not included.
- Greedy text may differ between drafters: rows computed together are not rounded exactly as a single row is.
- Prompts up to 60 038 tokens were measured.

## License

The weights are Qwen's, under [Apache-2.0](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE); the DFlash 2
drafter is RadixArk's, under Apache-2.0. CMF and `cortiq` are [Apache-2.0](https://github.com/infosave2007/cmf).

## Документация на русском

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) одним файлом [CMF](https://github.com/infosave2007/cmf) для карт
NVIDIA Blackwell. Эксперты лежат в NVFP4: этот 4-битный формат тензорные ядра карты умножают напрямую. Рядом два
черновика: DFlash 2 и собственная голова MTP. Работает на `cortiq`, движке на Rust без Python.

Измерено на одной RTX PRO 6000 Blackwell (96 ГБ) через `cortiq serve`, один запрос за раз:

- **Генерация:** 332 ток/с в разговоре, 573 на JSON, 261 на прозе (greedy).
- **Промпт:** 16 700 токенов за 0,96 с, 33 400 за 1,92 с.
- **Точность:** перплексия 6,787 на wikitext-2 и 2,947 на коде; у файла `q4tp` 6,818 и 2,960.

Для других карт, Mac и процессора берите файлы
[Qwen4-35B-A3B-cmf](https://huggingface.co/infosave/Qwen4-35B-A3B-cmf).

### Что нужно

| | |
|---|---|
| карта | NVIDIA Blackwell (compute capability 12.0: RTX 50, RTX PRO Blackwell). Измерена только RTX PRO 6000 |
| память карты | 25 ГБ при промптах до 33 000 токенов; 21 ГБ с `CMF_GPU_VRAM_MB=22000`, для карты на 24 ГБ |
| оперативная память | таблица n-грамм на 11,4 ГБ остаётся в ОЗУ |
| CUDA | драйвер с CUDA 12.9 или новее и `libnvrtc` 12.9 или новее в пути библиотек |
| cortiq | сборка с CUDA из ветки `qwen4-blackwell`: релиз 0.9.44 файлы NVFP4 не читает |

### Быстрый старт

```bash
cargo install --git https://github.com/infosave2007/cmf --branch qwen4-blackwell cortiq-cli --features cuda
hf download infosave/Qwen4-35B-A3B-Blackwell-cmf --include "*.cmf" "*.sha256" --local-dir .
sha256sum -c qwen4-35b-a3b-nvfp4.cmf.sha256
CMF_GPU=cuda cortiq run qwen4-35b-a3b-nvfp4.cmf --no-think --greedy --max-tokens 512 \
  --prompt "Напиши функцию на Python, которая объединяет пересекающиеся интервалы."
```

Первый запуск собирает ядра для карты (здесь чуть больше минуты) и хранит их в `~/.cache/cortiq/cuda`, дальше этого
шага нет. Держите три файла `.cmf` в одной папке: черновики находятся по имени.

### Сервер

`cortiq serve` даёт HTTP API, совместимый с OpenAI, и веб-страницу на том же порту.

```bash
CMF_GPU=cuda CMF_MAX_SEQ=131072 cortiq serve qwen4-35b-a3b-nvfp4.cmf --port 8080 --host 127.0.0.1
```

Примеры запроса и клиента OpenAI — в [английском разделе](#server). `--host 127.0.0.1` оставляет сервер локальным; по
умолчанию он слушает все интерфейсы, и ключ API не проверяется.

### Настройки

| настройка | смысл |
|---|---|
| `--no-think`, `--reasoning-effort LEVEL` | уровень размышлений: `xhigh`, `high` (по умолчанию), `low` или `off` |
| `CMF_MAX_SEQ=N` | самый длинный разговор, по умолчанию 32 768 токенов |
| `CMF_DFLASH_PICK=mtp` | черновики пишет голова MTP, а не DFlash 2: на прозе чуть быстрее, на JSON медленнее |
| `CMF_DFLASH=0` | без DFlash 2 |
| `CMF_GPU_VRAM_MB=N` | предел памяти карты; эксперты, что не поместились, остаются в ОЗУ |

### Скорость

Стенд: RTX PRO 6000 Blackwell Server Edition, Google Colab, CUDA.

![Скорость генерации по видам текста](assets/drafts_cuda_ru.png)

| генерация, ток/с | разговор | JSON | проза |
|---|---:|---:|---:|
| DFlash 2 (по умолчанию) | 332 | 573 | 261 |
| голова MTP | 310 | 428 | 270 |
| без черновика | 206 | 206 | 208 |
| DFlash 2, температура 0,7, top-p 0,95 | 258 | 378 | 212 |
| DFlash 2, с размышлениями | 337 | 618 | 263 |

Один запрос за раз, до 1 024 новых токенов; greedy и без размышлений, если в строке не сказано иное.

![Скорость и длина промпта](assets/len_cuda_ru.png)

Задача на код после N токенов кода, 256 новых токенов, greedy, среднее двух прогонов:

| промпт, токенов | первый токен, с | чтение промпта, ток/с | генерация, ток/с | память карты, ГБ |
|---:|---:|---:|---:|---:|
| 116 | 0,04 | 2 900 | 451 | 24,0 |
| 1 085 | 0,09 | 11 540 | 359 | 24,0 |
| 4 082 | 0,21 | 19 070 | 354 | 24,0 |
| 7 937 | 0,44 | 18 160 | 361 | 24,0 |
| 15 914 | 0,88 | 18 050 | 334 | 24,7 |
| 32 988 | 1,92 | 17 190 | 271 | 25,2 |
| 60 038 | 3,57 | 16 800 | 224 | 27,3 |

То же на той же карте, но с пределом памяти для движка (`CMF_GPU_VRAM_MB`); все эксперты ещё помещаются. Карта поменьше и
сама по себе медленнее:

| предел | разговор / JSON / проза, ток/с | промпт 16 700 токенов, с | память карты, ГБ |
|---|---:|---:|---:|
| нет | 332 / 573 / 261 | 0,96 | 25,3 |
| 30 000 МБ | 331 / 573 / 261 | 0,99 | 24,5 |
| 22 000 МБ | 312 / 544 / 246 | 1,50 | 20,9 |

### Точность

Перплексия на шести окнах по 16 384 токена, без черновиков, меньше — лучше:

| файл | wikitext-2 | исходный код |
|---|---:|---:|
| `nvfp4` | 6,787 | 2,947 |
| `q4tp` | 6,818 | 2,960 |

Против прямого прохода PyTorch в f32 на исходных весах bf16 средний KL на 32 позициях ответа равен 0,057 у `nvfp4` и 0,092 у
`q4tp`. Тридцать две позиции — это проверка, а не бенчмарк.

### Если что-то не так

| в журнале | что делать |
|---|---|
| `the FP4 tensor cores stay off, their kernels do not build here` | добавьте `libnvrtc` 12.9 или новее в `LD_LIBRARY_PATH`; модель работает и без неё, но промпт читает медленнее |
| `the sequence continues on the host path` | карта отказалась от запуска, считает процессор: заведите [issue](https://github.com/infosave2007/cmf/issues) со строкой выше |
| неизвестный тип тензора при открытии файла | установлен старый `cortiq`: соберите его, как в быстром старте |

### Ограничения и лицензия

Только текст, кодировщика картинок нет. Жадный текст с разными черновиками может отличаться. Измерены промпты до 60 038
токенов. Веса Qwen и черновик RadixArk распространяются под Apache-2.0, CMF и `cortiq` тоже. Список файлов — в
[английском разделе](#files).

## 中文说明

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 的单个 [CMF](https://github.com/infosave2007/cmf) 文件，面向
NVIDIA Blackwell 显卡：专家以 NVFP4 存储，显卡的张量核心可直接相乘这种 4 位格式。旁边有两个草稿器：DFlash 2 和模型自带的
MTP 头。运行于 `cortiq`，一个不依赖 Python 的 Rust 引擎。

在一块 RTX PRO 6000 Blackwell（96 GB）上用 `cortiq serve` 测得，一次一个请求：

- **生成：** 对话 332 tok/s，JSON 573，散文 261（贪心）。
- **提示词：** 16 700 个 token 用时 0.96 秒，33 400 个用时 1.92 秒。
- **精度：** 困惑度 wikitext-2 为 6.787，源代码为 2.947；`q4tp` 文件为 6.818 和 2.960。

其他显卡、Mac 或 CPU 请使用 [Qwen4-35B-A3B-cmf](https://huggingface.co/infosave/Qwen4-35B-A3B-cmf)。

### 需求

| | |
|---|---|
| 显卡 | NVIDIA Blackwell（compute capability 12.0：RTX 50、RTX PRO Blackwell）。仅测量了 RTX PRO 6000 |
| 显存 | 提示词不超过 33 000 个 token 时为 25 GB；24 GB 显卡可设 `CMF_GPU_VRAM_MB=22000`，占用 21 GB |
| 内存 | 11.4 GB 的 n-gram 表留在内存中 |
| CUDA | 支持 CUDA 12.9 或更新版本的驱动，库路径中有 12.9 或更新的 `libnvrtc` |
| cortiq | 从分支 `qwen4-blackwell` 构建的 CUDA 版本：0.9.44 不能读取 NVFP4 文件 |

### 快速开始

```bash
cargo install --git https://github.com/infosave2007/cmf --branch qwen4-blackwell cortiq-cli --features cuda
hf download infosave/Qwen4-35B-A3B-Blackwell-cmf --include "*.cmf" "*.sha256" --local-dir .
sha256sum -c qwen4-35b-a3b-nvfp4.cmf.sha256
CMF_GPU=cuda cortiq run qwen4-35b-a3b-nvfp4.cmf --no-think --greedy --max-tokens 512 \
  --prompt "写一个合并重叠区间的 Python 函数。"
```

首次启动会编译显卡内核（本机略多于一分钟）并保存在 `~/.cache/cortiq/cuda`，之后不再编译。三个 `.cmf` 文件请放在同一目录：草稿器按文件名查找。

### 服务器

`cortiq serve` 提供兼容 OpenAI 的 HTTP API，同一端口还有网页界面。

```bash
CMF_GPU=cuda CMF_MAX_SEQ=131072 cortiq serve qwen4-35b-a3b-nvfp4.cmf --port 8080 --host 127.0.0.1
```

请求与 OpenAI 客户端示例见[英文部分](#server)。`--host 127.0.0.1` 使服务器仅限本机；默认监听所有网卡，且不检查 API 密钥。

### 设置

| 设置 | 含义 |
|---|---|
| `--no-think`、`--reasoning-effort LEVEL` | 推理级别：`xhigh`、`high`（默认）、`low` 或 `off` |
| `CMF_MAX_SEQ=N` | 最长对话，默认 32 768 个 token |
| `CMF_DFLASH_PICK=mtp` | 由 MTP 头而不是 DFlash 2 起草：散文略快，JSON 较慢 |
| `CMF_DFLASH=0` | 不使用 DFlash 2 |
| `CMF_GPU_VRAM_MB=N` | 显存上限；放不下的专家留在内存中 |

### 速度

测试平台：RTX PRO 6000 Blackwell Server Edition，Google Colab，CUDA。

![不同文本的生成速度](assets/drafts_cuda_zh.png)

| 生成，tok/s | 对话 | JSON | 散文 |
|---|---:|---:|---:|
| DFlash 2（默认） | 332 | 573 | 261 |
| MTP 头 | 310 | 428 | 270 |
| 无草稿 | 206 | 206 | 208 |
| DFlash 2，温度 0.7，top-p 0.95 | 258 | 378 | 212 |
| DFlash 2，开启思考 | 337 | 618 | 263 |

一次一个请求，最多 1 024 个新 token；除非行中另有说明，均为贪心且关闭思考。

![速度随提示词长度的变化](assets/len_cuda_zh.png)

N 个代码 token 之后的编程任务，256 个新 token，贪心，两次运行的平均值：

| 提示词，token | 首个 token，秒 | 读取提示词，tok/s | 生成，tok/s | 显存，GB |
|---:|---:|---:|---:|---:|
| 116 | 0.04 | 2 900 | 451 | 24.0 |
| 1 085 | 0.09 | 11 540 | 359 | 24.0 |
| 4 082 | 0.21 | 19 070 | 354 | 24.0 |
| 7 937 | 0.44 | 18 160 | 361 | 24.0 |
| 15 914 | 0.88 | 18 050 | 334 | 24.7 |
| 32 988 | 1.92 | 17 190 | 271 | 25.2 |
| 60 038 | 3.57 | 16 800 | 224 | 27.3 |

同一块显卡，但限制引擎可用的显存（`CMF_GPU_VRAM_MB`）；所有专家仍能放下。更小的显卡本身也更慢：

| 上限 | 对话 / JSON / 散文，tok/s | 16 700 token 提示词，秒 | 显存，GB |
|---|---:|---:|---:|
| 无 | 332 / 573 / 261 | 0.96 | 25.3 |
| 30 000 MB | 331 / 573 / 261 | 0.99 | 24.5 |
| 22 000 MB | 312 / 544 / 246 | 1.50 | 20.9 |

### 精度

六个 16 384 token 窗口上的困惑度，关闭草稿，越低越好：

| 文件 | wikitext-2 | 源代码 |
|---|---:|---:|
| `nvfp4` | 6.787 | 2.947 |
| `q4tp` | 6.818 | 2.960 |

与原始 bf16 权重上的 PyTorch f32 前向相比，32 个回答位置的平均 KL：`nvfp4` 为 0.057，`q4tp` 为 0.092。这只是检查，不是基准测试。

### 故障排查

| 日志内容 | 处理方法 |
|---|---|
| `the FP4 tensor cores stay off, their kernels do not build here` | 把 12.9 或更新的 `libnvrtc` 加入 `LD_LIBRARY_PATH`；没有它模型也能运行，但读取提示词较慢 |
| `the sequence continues on the host path` | 显卡拒绝了一次启动，由 CPU 接手：请附上前一行日志提交 [issue](https://github.com/infosave2007/cmf/issues) |
| 打开文件时提示未知张量类型 | 安装的 `cortiq` 版本过旧：请按快速开始重新构建 |

### 限制与许可证

仅支持文本，不含视觉编码器。不同草稿器下贪心文本可能不同。测量过的提示词最长为 60 038 个 token。Qwen 的权重与 RadixArk 的
草稿器均为 Apache-2.0，CMF 与 `cortiq` 亦然。文件列表见[英文部分](#files)。
