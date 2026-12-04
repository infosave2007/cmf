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
  - q2tp
  - q4tp
  - q8_2f
  - cuda
  - vulkan
  - metal
language:
  - en
  - ru
  - zh
---

# Qwen4-35B-A3B — CMF

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) is Qwen's mixture-of-experts model on the Qwen4
architecture: 35B parameters with about 3B active per token, beside a 20.5B-parameter n-gram embedding table and a
draft head for multi-token prediction. This repository holds its text model as three standalone
[CMF](https://github.com/infosave2007/cmf) files for `cortiq`, a Rust inference engine with no Python and no ML
framework, each with its draft head in a small `.mtp.cmf` file beside it.

Measured with `cortiq serve` on a writing task (256 tokens after a code context):

- **CUDA, NVIDIA L4 (24 GB):** `q2tp` decodes at 73–105 tok/s, reads a 5 288-token prompt in 2.6 s and takes
  15.6 GB of the card; `q4tp` decodes at 81–101 tok/s. Qwen3.6-35B-A3B's `q4tp` file, run the same way on the same
  card, decodes at 72–88 tok/s, reads a prompt of that length in 3.7 s and takes 19.0 GB.
- **Vulkan, the same card:** `q2tp` decodes at 60–71 tok/s and reads the 5 288-token prompt in 7.5 s.
- **Smaller cards:** on CUDA `q2tp` decodes at 71–86 tok/s within 12 GB, 57–60 within 8 GB and 28–30 within 6 GB;
  on Vulkan at 40–43 within 12 GB and 22–24 within 8 GB. The experts that do not fit stay in system memory.
- **MacBook Air M4 (24 GB, fanless):** `q2tp` runs on the GPU (Metal through wgpu) at 8–10 tok/s.
- **Accuracy:** against an independent PyTorch f32 forward on the original bf16 weights, mean KL 0.04–0.06 for
  `q8_2f`, 0.09–0.13 for `q4tp` and 0.43–0.74 for `q2tp`, the same on CUDA, Vulkan and Metal.

[English](#quick-start) · [Русский](#документация-на-русском) · [中文](#中文说明)

## Quick start

An NVIDIA card through CUDA:

```bash
cargo install cortiq-cli --features cuda
hf download infosave/Qwen4-35B-A3B-cmf qwen4-35b-a3b-q2tp.cmf qwen4-35b-a3b-q2tp.mtp.cmf \
  qwen4-35b-a3b-q2tp.cmf.sha256 --local-dir .
sha256sum -c qwen4-35b-a3b-q2tp.cmf.sha256        # macOS: shasum -a 256 -c qwen4-35b-a3b-q2tp.cmf.sha256
CMF_GPU=cuda cortiq run qwen4-35b-a3b-q2tp.cmf --no-think --greedy --max-tokens 512 \
  --prompt "Write a concise Python function merge_intervals(intervals) that merges overlapping intervals."
```

Vulkan, DX12 or Metal (a build without CUDA):

```bash
cargo install cortiq-cli
cortiq run qwen4-35b-a3b-q2tp.cmf --no-think --greedy --max-tokens 512 \
  --prompt "Write a concise Python function merge_intervals(intervals) that merges overlapping intervals."
```

Use cortiq 0.9.29 or newer. The draft head (`.mtp.cmf`) is loaded when it lies beside the model and drafts three
tokens a step for greedy decoding; without the file the model runs without it. Qwen4's chat template has four
reasoning levels — `xhigh`, `high` (the default), `low` and `off`: `--no-think` asks for `off`, a direct answer, and
`--reasoning-effort LEVEL` picks another.

## Server

`cortiq serve` puts the file behind an OpenAI-compatible HTTP API, with a web dashboard on the same port.

```bash
CMF_GPU=cuda cortiq serve qwen4-35b-a3b-q2tp.cmf --port 8080 --host 127.0.0.1      # NVIDIA, CUDA
cortiq serve qwen4-35b-a3b-q2tp.cmf --port 8080 --host 127.0.0.1                   # Vulkan, DX12, Metal
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a Python function that checks whether a string is a palindrome."}],
  "max_tokens": 512,
  "temperature": 0,
  "enable_thinking": false,
  "stream": true
}'
```

Any OpenAI client works with `base_url="http://127.0.0.1:8080/v1"` and any API key:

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
| `POST /v1/chat/completions` | a chat turn; `stream: true` sends the answer as it is decoded, `tools` lets the model call functions |
| `POST /v1/completions` | the continuation of a `prompt` |
| `GET /v1/models` | the served model |
| `GET /healthz` | 200 while the server is up |
| `GET /` | the web dashboard |

- `CMF_MAX_SEQ` is the longest conversation a request may hold, 32 768 tokens by default (the model is configured
  for 1 048 576).
- `temperature: 0` decodes greedily; `enable_thinking: false` asks for a direct answer, `reasoning_effort` for one
  of the four levels.
- On a card that cannot hold every expert, `CMF_QWEN_PROFILE=qwen4-35b-a3b.profile` (in this repository) starts the
  card's expert cache with the experts these measurements used most.
- `--host 127.0.0.1` keeps the server local; the default is every interface, and no API key is checked.

## Files

| file | bytes | SHA-256 | weights | use it when |
|---|---:|---|---|---|
| `qwen4-35b-a3b-q2tp.cmf` | 26 058 479 034 | `354c79174bbaa12e24c8b23a801e68ed01f503557f14aedf4c458f5b80b9f70c` | routed and shared experts' `gate_proj`/`up_proj` in q2tp, their `down_proj` and the n-gram table in q4tp; attention, Gated DeltaNet, embeddings and `lm_head` in q8_2f; hyper-connections, norms and routers in f16 | the default: the whole model fits a 24 GB card, and it runs on smaller ones |
| `qwen4-35b-a3b-q4tp.cmf` | 31 448 159 674 | `beef4f0b55fd5f5df9155f1ba2672f4fce0800fad72a59e629bd4152b38c5dff` | the experts and the n-gram table in q4tp; the rest as in `q2tp` | fidelity matters more than memory |
| `qwen4-35b-a3b-q8_2f.cmf` | 56 510 137 786 | `82f614d9c780e9ff5c5666f92a7fff8eb24e942d18b2eb68fec2b0c4fdc915bd` | every matrix in q8_2f; hyper-connections, norms and routers in f16 | the closest to the original, for 64 GB of memory and more |
| `qwen4-35b-a3b-q2tp.mtp.cmf` | 385 245 184 | `5b772cad6648179a74c4706f3ef5caa14091d838fb0cb38327b94de73ec34aff` | the draft head for `q2tp` | beside `q2tp` |
| `qwen4-35b-a3b-q4tp.mtp.cmf` | 519 987 200 | `52d0650647ea7f324f25e637d96de50a2d75958e200b59209a8fc32f45302723` | the draft head for `q4tp` | beside `q4tp` |
| `qwen4-35b-a3b-q8_2f.mtp.cmf` | 910 528 512 | `32d6790beda6736ded0c7e930236360efe551abf4ed36398e93399fa9b002f83` | the draft head for `q8_2f` | beside `q8_2f` |
| `qwen4-35b-a3b.profile` | 40 992 | — | how often each layer routed to each expert over 56 480 tokens of chat and code | for `CMF_QWEN_PROFILE` on a smaller card |

Every file carries the tokenizer, chat template and geometry of the source revision
[`c06f0c19`](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c06f0c19d9411aba77f8d5948f69ae825c7161cb); the vision
encoder is not included. `cortiq verify FILE` checks every tensor's hash.

## What the runtime executes

| property | Qwen4-35B-A3B |
|---|---|
| layers | 40: three Gated DeltaNet (linear attention) layers, then one full-attention layer, ten times |
| full attention | 16 query heads, 2 key/value heads, head dimension 256, rotary embedding on a quarter of each head; an indexer (4 heads of 128 over keys compressed 4:1) selects up to 2 048 earlier positions for each query |
| Gated DeltaNet | 16 key heads and 32 value heads of 128 |
| residual stream | 4 hyper-connection streams, mixed through a rank-256 projection around every block |
| experts | 256 routed, 8 a token, width 512, plus a shared expert of width 512 |
| n-gram table | at the second layer: hashes of the last two and three tokens select 16 rows of a 160 003 584 × 128 table (11.4 GB in q4tp) |
| draft head | one hybrid layer with full attention and its own 256 experts (the `.mtp.cmf` file) |
| vocabulary, context | 248 320 tokens; configured for 1 048 576 |

## Accuracy

An independent PyTorch forward in f32 (upstream `transformers` code for `qwen4_moe`, one layer on the GPU at a time)
on the original bf16 weights scored 32 answer positions, teacher-forced, after two prompts: an 898-token request to
review a shell script and a 5 980-token question about a project's README, longer than the indexer's 2 048
positions. The draft head was off, so every position was scored.

| file | backend | top-1, 898 tokens | mean KL, 898 tokens | top-1, 5 980 tokens | mean KL, 5 980 tokens |
|---|---|---:|---:|---:|---:|
| q8_2f | CUDA | 29/32 | 0.057 | — | — |
| q8_2f | Vulkan | 30/32 | 0.037 | — | — |
| q4tp | CUDA | 23/32 | 0.132 | 26/32 | 0.102 |
| q4tp | Vulkan | 23/32 | 0.117 | 26/32 | 0.090 |
| q2tp | CUDA | 20/32 | 0.447 | 22/32 | 0.744 |
| q2tp | Vulkan | 21/32 | 0.430 | 22/32 | 0.716 |
| q2tp | Metal (MacBook Air M4) | 21/32 | 0.468 | — | — |

The backends agree with each other; what separates the files is the quantization, and it grows from `q8_2f` to
`q2tp`. On confident positions the KL stays near zero and it grows where the model weighs several continuations.
`q8_2f` was not scored on the long prompt: on the 24 GB card with 52 GB of RAM its 56 GB are read from disk. Two
prompts with fixed answers are a check, not a quality benchmark.

## Performance

`cortiq serve` with one slot and the draft head beside each file; the client asked for a function after N tokens of
Rust code as context (the prompt is that context plus the task), 256 tokens, greedy, without reasoning, and timed
the first token and the decode rate of the streamed answer. Two runs; the tables give their mean and the text their
range. Peak card memory is `nvidia-smi`'s. The gray line in the two-file figures is Qwen3.6-35B-A3B's `q4tp`
file, measured the same way on the same card. Backends are compared only within their own section.

### CUDA · NVIDIA L4

Stand: NVIDIA L4 (24 GB), 12 vCPU, 52 GB RAM, Google Colab, `CMF_GPU=cuda` on a CUDA build.

![Both files on CUDA](https://huggingface.co/infosave/Qwen4-35B-A3B-cmf/resolve/main/assets/files_cuda_en.png)

| prompt, tokens | first token, s (`q2tp`) | first token, s (`q4tp`) | decode, tok/s (`q2tp`) | decode, tok/s (`q4tp`) |
|---:|---:|---:|---:|---:|
| 116 | 0.10 | 0.15 | 101.4 | 100.2 |
| 1 467 | 0.71 | 0.85 | 93.2 | 93.3 |
| 5 288 | 2.64 | 2.90 | 85.0 | 84.5 |
| 17 232 | 9.89 | 10.6 | 72.8 | 84.8 |

Peak card memory: 15.6 GB for `q2tp`, 20.8 GB for `q4tp`. Qwen3.6-35B-A3B's `q4tp` file on this card, at the
same four lengths: first token after 0.21 / 1.10 / 3.67 / 12.8 s, decode at 86.6 / 87.3 / 82.3 / 72.5 tok/s, peak
19.0 GB. With `cortiq run` (greedy, 192 tokens, two prompts) the draft head takes `q2tp` from 56–57 to
76–78 tok/s.

`q8_2f` (56 GB) does not fit a 24 GB card with 52 GB of RAM: its experts are read from disk, and it decoded at
1.8 tok/s.

#### Smaller cards · CUDA

The same L4 with the rest of its memory held by another process, so that 12, 8 or 6 GB stay free, as on a card of
that size; `q2tp`, one run, with `CMF_QWEN_PROFILE=qwen4-35b-a3b.profile`. The routed experts that do not fit stay in
system memory (52 GB here) and come to the card as the routing asks for them. Memory is what the server itself took
on the card.

![q2tp on smaller cards, CUDA](https://huggingface.co/infosave/Qwen4-35B-A3B-cmf/resolve/main/assets/cards_cuda_en.png)

| card | first token, s (116 / 1 467 / 5 289 tokens) | decode, tok/s (116 / 1 467 / 5 289) | card memory, GB |
|---|---|---|---:|
| 12 GB | 0.18 / 1.44 / 4.14 | 85.6 / 78.1 / 71.4 | 10.4 |
| 8 GB | 0.54 / 1.95 / 5.94 | 60.2 / 58.1 / 57.0 | 6.4 |
| 6 GB | 1.36 / 2.36 / 7.09 | 29.7 / 27.8 / 28.4 | 4.4 |

On a card that holds them all (24 GB) nothing needs setting.

### Vulkan · NVIDIA L4

Stand: the same L4, `CMF_GPU=1` (wgpu over Vulkan).

![Both files on Vulkan](https://huggingface.co/infosave/Qwen4-35B-A3B-cmf/resolve/main/assets/files_vulkan_en.png)

| prompt, tokens | first token, s (`q2tp`) | first token, s (`q4tp`) | decode, tok/s (`q2tp`) | decode, tok/s (`q4tp`) |
|---:|---:|---:|---:|---:|
| 117 | 0.24 | 0.54 | 70.7 | 58.0 |
| 1 468 | 1.89 | 3.29 | 63.5 | 57.3 |
| 5 288 | 7.51 | 8.55 | 64.3 | 55.5 |
| 17 232 | 26.9 | 29.7 | 61.3 | 60.4 |

Peak card memory: 19.0 GB for `q2tp`, 20.6 GB for `q4tp`. Qwen3.6-35B-A3B's `q4tp` file on this card: first
token after 0.27 / 1.94 / 6.93 / 24.9 s, decode at 70.5 / 69.2 / 64.8 / 56.2 tok/s.
With `cortiq run` the draft head takes `q2tp` from 52–54 to 60–61 tok/s. On Vulkan `q4tp`'s experts do
not all stay on the card: the first request after the server starts decoded at 53 tok/s at 116 tokens, the second
at 63.

#### Smaller cards · Vulkan

The same emulation as for CUDA: the rest of the L4 held, `q2tp`, one run, `CMF_QWEN_PROFILE=qwen4-35b-a3b.profile`.

![q2tp on smaller cards, Vulkan](https://huggingface.co/infosave/Qwen4-35B-A3B-cmf/resolve/main/assets/cards_vulkan_en.png)

| card | first token, s (116 / 1 467 / 5 289 tokens) | decode, tok/s (116 / 1 467 / 5 289) | card memory, GB |
|---|---|---|---:|
| 12 GB | 1.24 / 2.76 / 9.28 | 40.9 / 40.4 / 42.7 | 9.2 |
| 8 GB | 1.71 / 3.11 / 10.3 | 24.1 / 22.0 / 22.6 | 6.0 |


### Apple silicon

Stand: MacBook Air M4 (24 GB of unified memory), fanless, with the base M4's memory bus (120 GB/s); `q2tp`,
Metal through wgpu (cortiq has no native Metal path for this architecture yet), `CMF_QWEN_PROFILE` as above.
 7 448 of the 10 240 routed experts stay in GPU
memory; the rest are read from the file as needed.

| prompt, tokens | first token, s | decode, tok/s |
|---:|---:|---:|
| 116 | 3.8–4.7 | 8.8–10.0 |
| 1 468 | 35.9–42.4 | 7.9–9.0 |

The server's peak memory footprint was 13.8 GB. Decoding waits on the GPU's kernels; a native Metal path is the
next step for this model on Apple silicon.

## Limits

- Text in, text out: the vision encoder of the original is not part of these files. Tool calls come out as text in
  Qwen's format; running them, permissions and sandboxing belong to the application.
- The configured 1 048 576-token context is a model field, not a measured guarantee of quality, latency or fit on a
  given card; prompts up to 17 232 tokens were measured.
- The tokenizer encodes a control string that appears inside user text (`<|im_start|>`, say) as the control token;
  the upstream tokenizer encodes it as plain text.

## License

The weights are Qwen's, under [Apache-2.0](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE); this
package derives from `Qwen/Qwen4-35B-A3B` revision `c06f0c19d9411aba77f8d5948f69ae825c7161cb`. CMF and `cortiq`
are [Apache-2.0](https://github.com/infosave2007/cmf).

## Документация на русском

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) — MoE-модель Qwen на архитектуре Qwen4: 35 млрд
параметров, из них около 3 млрд активны на токен, плюс таблица n-грамм на 20,5 млрд параметров и голова-черновик
для предсказания нескольких токенов. Здесь её текстовая модель в виде трёх самостоятельных
[CMF](https://github.com/infosave2007/cmf)-файлов для `cortiq` — движка на Rust без Python и ML-фреймворков; у
каждого рядом лежит своя голова-черновик в небольшом файле `.mtp.cmf`.

Измерено через `cortiq serve` на задаче на письмо (256 токенов после контекста из кода):

- **CUDA, NVIDIA L4 (24 ГБ):** `q2tp` генерирует 73–105 ток/с, читает промпт из 5 288 токенов за 2,6 с и
  занимает 15,6 ГБ карты; `q4tp` генерирует 81–101 ток/с. Файл `q4tp` модели Qwen3.6-35B-A3B, запущенный так же на
  той же карте, генерирует 72–88 ток/с, читает промпт той же длины за 3,7 с и занимает 19,0 ГБ.
- **Vulkan на той же карте:** `q2tp` генерирует 60–71 ток/с и читает тот же промпт за 7,5 с.
- **Карты поменьше:** на CUDA `q2tp` генерирует 71–86 ток/с в 12 ГБ, 57–60 в 8 ГБ и 28–30 в 6 ГБ; на Vulkan —
  40–43 в 12 ГБ и 22–24 в 8 ГБ. Эксперты, что не поместились, остаются в оперативной памяти.
- **MacBook Air M4 (24 ГБ, без вентилятора):** `q2tp` работает на GPU (Metal через wgpu) со скоростью 8–10 ток/с.
- **Точность:** против независимого прямого прохода PyTorch в f32 на исходных весах bf16 средний KL 0,04–0,06 у
  `q8_2f`, 0,09–0,13 у `q4tp` и 0,43–0,74 у `q2tp`, одинаково на CUDA, Vulkan и Metal.

### Быстрый старт

NVIDIA через CUDA:

```bash
cargo install cortiq-cli --features cuda
hf download infosave/Qwen4-35B-A3B-cmf qwen4-35b-a3b-q2tp.cmf qwen4-35b-a3b-q2tp.mtp.cmf \
  qwen4-35b-a3b-q2tp.cmf.sha256 --local-dir .
sha256sum -c qwen4-35b-a3b-q2tp.cmf.sha256        # macOS: shasum -a 256 -c qwen4-35b-a3b-q2tp.cmf.sha256
CMF_GPU=cuda cortiq run qwen4-35b-a3b-q2tp.cmf --no-think --greedy --max-tokens 512 \
  --prompt "Напиши на Python функцию merge_intervals(intervals), которая объединяет пересекающиеся интервалы."
```

Vulkan, DX12 или Metal (сборка без CUDA):

```bash
cargo install cortiq-cli
cortiq run qwen4-35b-a3b-q2tp.cmf --no-think --greedy --max-tokens 512 \
  --prompt "Напиши на Python функцию merge_intervals(intervals), которая объединяет пересекающиеся интервалы."
```

Нужен cortiq 0.9.29 или новее. Голова-черновик (`.mtp.cmf`) подключается, если лежит рядом с моделью, и при жадной
генерации предлагает три токена за шаг; без этого файла модель работает без неё. У шаблона чата Qwen4 четыре уровня
рассуждения — `xhigh`, `high` (по умолчанию), `low` и `off`: `--no-think` просит `off`, то есть прямой ответ,
`--reasoning-effort УРОВЕНЬ` выбирает другой.

### Сервер

`cortiq serve` отдаёт файл через HTTP API, совместимый с OpenAI, и веб-панель на том же порту.

```bash
CMF_GPU=cuda cortiq serve qwen4-35b-a3b-q2tp.cmf --port 8080 --host 127.0.0.1      # NVIDIA, CUDA
cortiq serve qwen4-35b-a3b-q2tp.cmf --port 8080 --host 127.0.0.1                   # Vulkan, DX12, Metal
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Напиши на Python функцию, которая проверяет, является ли строка палиндромом."}],
  "max_tokens": 512,
  "temperature": 0,
  "enable_thinking": false,
  "stream": true
}'
```

Подойдёт любой клиент OpenAI с `base_url="http://127.0.0.1:8080/v1"` и любым ключом API.

| адрес | что делает |
|---|---|
| `POST /v1/chat/completions` | ход диалога; `stream: true` отдаёт ответ по мере генерации, `tools` разрешает модели вызывать функции |
| `POST /v1/completions` | продолжение `prompt` |
| `GET /v1/models` | обслуживаемая модель |
| `GET /healthz` | 200, пока сервер работает |
| `GET /` | веб-панель |

- `CMF_MAX_SEQ` — самый длинный диалог в одном запросе, по умолчанию 32 768 токенов (в конфигурации модели —
  1 048 576).
- `temperature: 0` — жадная генерация; `enable_thinking: false` просит прямой ответ, `reasoning_effort` — один из
  четырёх уровней.
- На карте, куда не помещаются все эксперты, `CMF_QWEN_PROFILE=qwen4-35b-a3b.profile` (лежит в этом репозитории)
  заранее кладёт в кэш экспертов на карте тех, кого эти замеры выбирали чаще всего.
- `--host 127.0.0.1` оставляет сервер локальным; по умолчанию он слушает все интерфейсы и ключ API не проверяет.

### Файлы

| файл | байт | веса | когда брать |
|---|---:|---|---|
| `qwen4-35b-a3b-q2tp.cmf` | 26 058 479 034 | `gate_proj`/`up_proj` маршрутизируемых и общего экспертов в q2tp, их `down_proj` и таблица n-грамм в q4tp; внимание, Gated DeltaNet, эмбеддинги и `lm_head` в q8_2f; гипер-связи, нормы и маршрутизаторы в f16 | по умолчанию: вся модель помещается на карту 24 ГБ и работает на картах поменьше |
| `qwen4-35b-a3b-q4tp.cmf` | 31 448 159 674 | эксперты и таблица n-грамм в q4tp; остальное как в `q2tp` | точность важнее памяти |
| `qwen4-35b-a3b-q8_2f.cmf` | 56 510 137 786 | все матрицы в q8_2f; гипер-связи, нормы и маршрутизаторы в f16 | ближе всего к оригиналу, для 64 ГБ памяти и больше |
| `qwen4-35b-a3b-q2tp.mtp.cmf` | 385 245 184 | голова-черновик для `q2tp` | рядом с `q2tp` |
| `qwen4-35b-a3b-q4tp.mtp.cmf` | 519 987 200 | голова-черновик для `q4tp` | рядом с `q4tp` |
| `qwen4-35b-a3b-q8_2f.mtp.cmf` | 910 528 512 | голова-черновик для `q8_2f` | рядом с `q8_2f` |
| `qwen4-35b-a3b.profile` | 40 992 | как часто каждый слой выбирал каждого эксперта на 56 480 токенах чата и кода | для `CMF_QWEN_PROFILE` на карте поменьше |

Контрольные суммы SHA-256 — в английской таблице и в файлах `.sha256`. В каждом файле — токенизатор, шаблон чата и
геометрия ревизии [`c06f0c19`](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c06f0c19d9411aba77f8d5948f69ae825c7161cb);
визуального энкодера нет. `cortiq verify ФАЙЛ` проверяет хеш каждого тензора.

### Что исполняет движок

| свойство | Qwen4-35B-A3B |
|---|---|
| слои | 40: три слоя Gated DeltaNet (линейное внимание), затем один слой полного внимания, десять раз |
| полное внимание | 16 голов запросов, 2 головы ключей/значений, размер головы 256, вращение на четверти каждой головы; индексатор (4 головы по 128 над ключами, сжатыми 4:1) выбирает для каждого запроса до 2 048 прежних позиций |
| Gated DeltaNet | 16 голов ключей и 32 головы значений по 128 |
| остаточный поток | 4 потока гипер-связей, смешиваемые проекцией ранга 256 вокруг каждого блока |
| эксперты | 256 маршрутизируемых, 8 на токен, ширина 512, плюс общий эксперт ширины 512 |
| таблица n-грамм | на втором слое: хеши последних двух и трёх токенов выбирают 16 строк таблицы 160 003 584 × 128 (11,4 ГБ в q4tp) |
| голова-черновик | один гибридный слой с полным вниманием и своими 256 экспертами (файл `.mtp.cmf`) |
| словарь, контекст | 248 320 токенов; в конфигурации 1 048 576 |

### Точность

Независимый прямой проход PyTorch в f32 (код `qwen4_moe` из upstream `transformers`, по одному слою на GPU) на
исходных весах bf16 оценил 32 позиции ответа с принудительной подстановкой после двух промптов: просьбы на 898
токенов проверить shell-скрипт и вопроса на 5 980 токенов о README проекта — длиннее 2 048 позиций индексатора.
Голова-черновик была выключена, так что оценивалась каждая позиция.

| файл | бэкенд | top-1, 898 токенов | средний KL, 898 токенов | top-1, 5 980 токенов | средний KL, 5 980 токенов |
|---|---|---:|---:|---:|---:|
| q8_2f | CUDA | 29/32 | 0,057 | — | — |
| q8_2f | Vulkan | 30/32 | 0,037 | — | — |
| q4tp | CUDA | 23/32 | 0,132 | 26/32 | 0,102 |
| q4tp | Vulkan | 23/32 | 0,117 | 26/32 | 0,090 |
| q2tp | CUDA | 20/32 | 0,447 | 22/32 | 0,744 |
| q2tp | Vulkan | 21/32 | 0,430 | 22/32 | 0,716 |
| q2tp | Metal (MacBook Air M4) | 21/32 | 0,468 | — | — |

Бэкенды сходятся друг с другом; файлы различает квантование, и расхождение растёт от `q8_2f` к `q2tp`. На
уверенных позициях KL почти нулевой, растёт он там, где модель взвешивает несколько продолжений. `q8_2f` на длинном
промпте не оценивался: на карте 24 ГБ при 52 ГБ ОЗУ его 56 ГБ читаются с диска. Два промпта с заданными ответами —
проверка, а не бенчмарк качества.

### Скорость

`cortiq serve` с одним слотом и головой-черновиком рядом с каждым файлом; клиент просил написать функцию после N
токенов кода на Rust как контекста (промпт — этот контекст плюс задача), 256 токенов, жадно, без рассуждения, и
засекал первый токен и скорость генерации потокового ответа. Два прогона; в таблицах среднее, в тексте — разброс.
Пик памяти карты — по `nvidia-smi`. Серая линия на графиках двух файлов — файл `q4tp` модели Qwen3.6-35B-A3B,
измеренный так же на той же карте. Бэкенды сравниваются только внутри своего раздела.

#### CUDA · NVIDIA L4

Стенд: NVIDIA L4 (24 ГБ), 12 vCPU, 52 ГБ ОЗУ, Google Colab, `CMF_GPU=cuda` в сборке с CUDA.

![Оба файла на CUDA](https://huggingface.co/infosave/Qwen4-35B-A3B-cmf/resolve/main/assets/files_cuda_ru.png)

| промпт, токенов | первый токен, с (`q2tp`) | первый токен, с (`q4tp`) | генерация, ток/с (`q2tp`) | генерация, ток/с (`q4tp`) |
|---:|---:|---:|---:|---:|
| 116 | 0,10 | 0,15 | 101,4 | 100,2 |
| 1 467 | 0,71 | 0,85 | 93,2 | 93,3 |
| 5 288 | 2,64 | 2,90 | 85,0 | 84,5 |
| 17 232 | 9,89 | 10,6 | 72,8 | 84,8 |

Пик памяти карты: 15,6 ГБ у `q2tp`, 20,8 ГБ у `q4tp`. Файл `q4tp` модели Qwen3.6-35B-A3B на этой карте на тех же
четырёх длинах: первый токен через 0,21 / 1,10 / 3,67 / 12,8 с, генерация 86,6 / 87,3 / 82,3 / 72,5 ток/с, пик
19,0 ГБ. В `cortiq run` (жадно, 192 токена, два промпта) голова-черновик поднимает `q2tp` с 56–57 до 76–78 ток/с.
`q8_2f` (56 ГБ) не помещается на карту 24 ГБ при 52 ГБ ОЗУ: его эксперты читаются с диска, генерация —
1,8 ток/с.

##### Карты поменьше · CUDA

Та же L4, остаток памяти занят другим процессом, так что свободно 12, 8 или 6 ГБ, как на карте такого размера;
`q2tp`, один прогон, `CMF_QWEN_PROFILE=qwen4-35b-a3b.profile`. Маршрутизируемые эксперты, что не поместились,
остаются в оперативной памяти (здесь 52 ГБ) и приходят на карту, когда их выбирает маршрутизатор. Память — то, что
занял на карте сам сервер.

![q2tp на картах поменьше, CUDA](https://huggingface.co/infosave/Qwen4-35B-A3B-cmf/resolve/main/assets/cards_cuda_ru.png)

| карта | первый токен, с (116 / 1 467 / 5 289 токенов) | генерация, ток/с (116 / 1 467 / 5 289) | память карты, ГБ |
|---|---|---|---:|
| 12 ГБ | 0,18 / 1,44 / 4,14 | 85,6 / 78,1 / 71,4 | 10,4 |
| 8 ГБ | 0,54 / 1,95 / 5,94 | 60,2 / 58,1 / 57,0 | 6,4 |
| 6 ГБ | 1,36 / 2,36 / 7,09 | 29,7 / 27,8 / 28,4 | 4,4 |

На карте, где помещаются все эксперты (24 ГБ), ничего настраивать не нужно.

#### Vulkan · NVIDIA L4

Стенд: та же L4, `CMF_GPU=1` (wgpu поверх Vulkan).

![Оба файла на Vulkan](https://huggingface.co/infosave/Qwen4-35B-A3B-cmf/resolve/main/assets/files_vulkan_ru.png)

| промпт, токенов | первый токен, с (`q2tp`) | первый токен, с (`q4tp`) | генерация, ток/с (`q2tp`) | генерация, ток/с (`q4tp`) |
|---:|---:|---:|---:|---:|
| 117 | 0,24 | 0,54 | 70,7 | 58,0 |
| 1 468 | 1,89 | 3,29 | 63,5 | 57,3 |
| 5 288 | 7,51 | 8,55 | 64,3 | 55,5 |
| 17 232 | 26,9 | 29,7 | 61,3 | 60,4 |

Пик памяти карты: 19,0 ГБ у `q2tp`, 20,6 ГБ у `q4tp`. Файл `q4tp` модели Qwen3.6-35B-A3B на этой карте: первый
токен через 0,27 / 1,94 / 6,93 / 24,9 с, генерация 70,5 / 69,2 / 64,8 / 56,2 ток/с.
В `cortiq run` голова-черновик поднимает `q2tp` с 52–54 до 60–61 ток/с. На Vulkan эксперты `q4tp` не все
остаются на карте: первый запрос после запуска сервера генерировал 53 ток/с на 116 токенах, второй — 63.

##### Карты поменьше · Vulkan

Та же эмуляция, что для CUDA: остаток L4 занят, `q2tp`, один прогон, `CMF_QWEN_PROFILE=qwen4-35b-a3b.profile`.

![q2tp на картах поменьше, Vulkan](https://huggingface.co/infosave/Qwen4-35B-A3B-cmf/resolve/main/assets/cards_vulkan_ru.png)

| карта | первый токен, с (116 / 1 467 / 5 289 токенов) | генерация, ток/с (116 / 1 467 / 5 289) | память карты, ГБ |
|---|---|---|---:|
| 12 ГБ | 1,24 / 2,76 / 9,28 | 40,9 / 40,4 / 42,7 | 9,2 |
| 8 ГБ | 1,71 / 3,11 / 10,3 | 24,1 / 22,0 / 22,6 | 6,0 |


#### Apple silicon

Стенд: MacBook Air M4 (24 ГБ общей памяти), без вентилятора, с шиной памяти базового M4 (120 ГБ/с);
`q2tp`, Metal через wgpu (своего пути Metal для этой архитектуры в cortiq пока нет), `CMF_QWEN_PROFILE`, как выше.
 В памяти GPU держатся 7 448 из 10 240 маршрутизируемых экспертов;
остальные читаются из файла по мере надобности.

| промпт, токенов | первый токен, с | генерация, ток/с |
|---:|---:|---:|
| 116 | 3,8–4,7 | 8,8–10,0 |
| 1 468 | 35,9–42,4 | 7,9–9,0 |

Пиковый объём памяти сервера — 13,8 ГБ. Генерация упирается в ядра GPU; следующий шаг для этой модели на Apple
silicon — собственный путь Metal.

### Ограничения и лицензия

- Текст на входе, текст на выходе: визуального энкодера оригинала в этих файлах нет. Вызовы инструментов выходят
  текстом в формате Qwen; их исполнение, права и песочница — забота приложения.
- Контекст 1 048 576 токенов — поле конфигурации модели, а не измеренная гарантия качества, задержки или
  помещаемости на конкретную карту; измерены промпты до 17 232 токенов.
- Управляющая строка внутри пользовательского текста (например, `<|im_start|>`) кодируется как управляющий токен;
  токенизатор upstream кодирует её как обычный текст.
- Веса принадлежат Qwen и распространяются по [Apache-2.0](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE);
  пакет получен из `Qwen/Qwen4-35B-A3B` ревизии `c06f0c19d9411aba77f8d5948f69ae825c7161cb`. CMF и `cortiq` —
  [Apache-2.0](https://github.com/infosave2007/cmf).

## 中文说明

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 是 Qwen 基于 Qwen4 架构的混合专家模型：共 350 亿参数，
每个 token 约 30 亿参数处于激活状态，另有一张 205 亿参数的 n-gram 嵌入表和一个用于多 token 预测的草稿头。
本仓库将其文本模型打包为三个独立的 [CMF](https://github.com/infosave2007/cmf) 文件，供 `cortiq` 使用：一个
Rust 推理引擎，不需要 Python，也不需要机器学习框架。每个文件旁边都有一个小的 `.mtp.cmf` 文件，存放它的草稿头。

用 `cortiq serve` 在写作任务上实测（代码上下文之后生成 256 个 token）：

- CUDA，NVIDIA L4（24 GB）：`q2tp` 生成 73–105 tok/s，5 288 个 token 的提示词 2.6 秒读完，占用 15.6 GB 显存；
  `q4tp` 生成 81–101 tok/s。Qwen3.6-35B-A3B 的 `q4tp` 文件在同一张卡上以同样方式运行，生成 72–88 tok/s，同样
  长度的提示词需 3.7 秒，占用 19.0 GB。
- 同一张卡上的 Vulkan：`q2tp` 生成 60–71 tok/s，同一提示词 7.5 秒读完。
- 更小的显卡：在 CUDA 上，`q2tp` 在 12 GB 内生成 71–86 tok/s，8 GB 内 57–60，6 GB 内 28–30；在 Vulkan 上，
  12 GB 内 40–43，8 GB 内 22–24。放不下的专家留在系统内存中。
- MacBook Air M4（24 GB，无风扇）：`q2tp` 在 GPU 上运行（通过 wgpu 使用 Metal），8–10 tok/s。
- 准确性：与在原始 bf16 权重上运行的独立 PyTorch f32 前向相比，平均 KL：`q8_2f` 为 0.04–0.06，`q4tp` 为
  0.09–0.13，`q2tp` 为 0.43–0.74，CUDA、Vulkan 与 Metal 上一致。

### 快速开始

NVIDIA 显卡（CUDA）：

```bash
cargo install cortiq-cli --features cuda
hf download infosave/Qwen4-35B-A3B-cmf qwen4-35b-a3b-q2tp.cmf qwen4-35b-a3b-q2tp.mtp.cmf \
  qwen4-35b-a3b-q2tp.cmf.sha256 --local-dir .
sha256sum -c qwen4-35b-a3b-q2tp.cmf.sha256        # macOS: shasum -a 256 -c qwen4-35b-a3b-q2tp.cmf.sha256
CMF_GPU=cuda cortiq run qwen4-35b-a3b-q2tp.cmf --no-think --greedy --max-tokens 512 \
  --prompt "用 Python 写一个函数 merge_intervals(intervals)，合并重叠的区间。"
```

Vulkan、DX12 或 Metal（不带 CUDA 的构建）：

```bash
cargo install cortiq-cli
cortiq run qwen4-35b-a3b-q2tp.cmf --no-think --greedy --max-tokens 512 \
  --prompt "用 Python 写一个函数 merge_intervals(intervals)，合并重叠的区间。"
```

需要 cortiq 0.9.29 或更新版本。草稿头（`.mtp.cmf`）放在模型旁边时会自动加载，贪心解码时每步起草三个 token；
没有这个文件，模型照常运行。Qwen4 的对话模板有四个推理级别——`xhigh`、`high`（默认）、`low` 和 `off`：
`--no-think` 选择 `off`，即直接回答，`--reasoning-effort LEVEL` 选择其他级别。

### 服务器

`cortiq serve` 通过兼容 OpenAI 的 HTTP API 提供模型，同一端口上还有网页控制台。

```bash
CMF_GPU=cuda cortiq serve qwen4-35b-a3b-q2tp.cmf --port 8080 --host 127.0.0.1      # NVIDIA，CUDA
cortiq serve qwen4-35b-a3b-q2tp.cmf --port 8080 --host 127.0.0.1                   # Vulkan、DX12、Metal
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "用 Python 写一个函数，判断字符串是否为回文。"}],
  "max_tokens": 512,
  "temperature": 0,
  "enable_thinking": false,
  "stream": true
}'
```

任何 OpenAI 客户端都可以使用 `base_url="http://127.0.0.1:8080/v1"` 和任意 API key。

| 接口 | 作用 |
|---|---|
| `POST /v1/chat/completions` | 一轮对话；`stream: true` 边解码边返回，`tools` 允许模型调用函数 |
| `POST /v1/completions` | 续写 `prompt` |
| `GET /v1/models` | 当前提供的模型 |
| `GET /healthz` | 服务器运行时返回 200 |
| `GET /` | 网页控制台 |

- `CMF_MAX_SEQ` 是单个请求可容纳的最长对话，默认 32 768 个 token（模型配置为 1 048 576）。
- `temperature: 0` 为贪心解码；`enable_thinking: false` 请求直接回答，`reasoning_effort` 选择四个级别之一。
- 在放不下全部专家的显卡上，`CMF_QWEN_PROFILE=qwen4-35b-a3b.profile`（在本仓库中）会预先把这些测量中最常用的
  专家放进显卡上的专家缓存。
- `--host 127.0.0.1` 让服务器只在本机可见；默认监听所有网络接口，且不检查 API key。

### 文件

| 文件 | 字节 | 权重 | 适用场景 |
|---|---:|---|---|
| `qwen4-35b-a3b-q2tp.cmf` | 26 058 479 034 | 路由专家与共享专家的 `gate_proj`/`up_proj` 为 q2tp，其 `down_proj` 与 n-gram 表为 q4tp；注意力、Gated DeltaNet、嵌入和 `lm_head` 为 q8_2f；超连接、归一化与路由器为 f16 | 默认选择：整个模型可放进 24 GB 显卡，也能在更小的显卡上运行 |
| `qwen4-35b-a3b-q4tp.cmf` | 31 448 159 674 | 专家与 n-gram 表为 q4tp；其余同 `q2tp` | 精度比内存更重要时 |
| `qwen4-35b-a3b-q8_2f.cmf` | 56 510 137 786 | 所有矩阵为 q8_2f；超连接、归一化与路由器为 f16 | 最接近原始模型，需要 64 GB 及以上内存 |
| `qwen4-35b-a3b-q2tp.mtp.cmf` | 385 245 184 | `q2tp` 的草稿头 | 与 `q2tp` 放在一起 |
| `qwen4-35b-a3b-q4tp.mtp.cmf` | 519 987 200 | `q4tp` 的草稿头 | 与 `q4tp` 放在一起 |
| `qwen4-35b-a3b-q8_2f.mtp.cmf` | 910 528 512 | `q8_2f` 的草稿头 | 与 `q8_2f` 放在一起 |
| `qwen4-35b-a3b.profile` | 40 992 | 在 56 480 个对话与代码 token 上，每一层选择每个专家的频率 | 在更小的显卡上用于 `CMF_QWEN_PROFILE` |

SHA-256 校验和见英文表格和 `.sha256` 文件。每个文件都包含源修订版
[`c06f0c19`](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c06f0c19d9411aba77f8d5948f69ae825c7161cb) 的分词器、
对话模板和结构参数；不包含视觉编码器。`cortiq verify FILE` 会校验每个张量的哈希。

### 运行时执行的结构

| 属性 | Qwen4-35B-A3B |
|---|---|
| 层 | 40 层：三层 Gated DeltaNet（线性注意力）接一层全注意力，重复十次 |
| 全注意力 | 16 个查询头，2 个键/值头，头维度 256，旋转位置编码作用于每个头的四分之一；索引器（4 个 128 维的头，作用于按 4:1 压缩的键）为每个查询选出最多 2 048 个之前的位置 |
| Gated DeltaNet | 16 个键头和 32 个值头，每个 128 维 |
| 残差流 | 4 路超连接，每个块前后通过秩为 256 的投影混合 |
| 专家 | 256 个路由专家，每个 token 选 8 个，宽度 512，另有一个宽度 512 的共享专家 |
| n-gram 表 | 位于第二层：最近两个和三个 token 的哈希从一张 160 003 584 × 128 的表中选出 16 行（q4tp 下 11.4 GB） |
| 草稿头 | 一个带全注意力和自身 256 个专家的混合层（`.mtp.cmf` 文件） |
| 词表、上下文 | 248 320 个 token；配置为 1 048 576 |

### 精度

在原始 bf16 权重上运行的独立 PyTorch f32 前向（上游 `transformers` 的 `qwen4_moe` 代码，每次一层在 GPU 上）
以教师强制方式在两个提示词之后为 32 个答案位置打分：一个 898 个 token 的 shell 脚本审查请求，以及一个
5 980 个 token、关于某项目 README 的问题，长于索引器的 2 048 个位置。草稿头关闭，因此每个位置都被评分。

| 文件 | 后端 | top-1，898 token | 平均 KL，898 token | top-1，5 980 token | 平均 KL，5 980 token |
|---|---|---:|---:|---:|---:|
| q8_2f | CUDA | 29/32 | 0.057 | — | — |
| q8_2f | Vulkan | 30/32 | 0.037 | — | — |
| q4tp | CUDA | 23/32 | 0.132 | 26/32 | 0.102 |
| q4tp | Vulkan | 23/32 | 0.117 | 26/32 | 0.090 |
| q2tp | CUDA | 20/32 | 0.447 | 22/32 | 0.744 |
| q2tp | Vulkan | 21/32 | 0.430 | 22/32 | 0.716 |
| q2tp | Metal（MacBook Air M4） | 21/32 | 0.468 | — | — |

各后端结果一致；区分文件的是量化，偏差从 `q8_2f` 到 `q2tp` 逐步增大。在模型有把握的位置 KL 接近零，在模型权衡
多种续写的位置 KL 增大。`q8_2f` 没有在长提示词上评分：在 24 GB 显卡、52 GB 内存的机器上，它的 56 GB 要从磁盘
读取。两个有固定答案的提示词只是检查，不是质量基准。

### 速度

`cortiq serve`，单个槽位，每个文件旁边放着草稿头；客户端在 N 个 Rust 代码 token 的上下文之后请求写一个函数
（提示词 = 该上下文 + 任务），256 个 token，贪心，不推理，记录流式回答的首个 token 时间和生成速度。运行两次；
表格给出平均值，正文给出范围。显存峰值来自 `nvidia-smi`。两个文件图中的灰线是 Qwen3.6-35B-A3B 的 `q4tp` 文件，在同一张卡上以同样方式测得。
不同后端只在各自小节内比较。

#### CUDA · NVIDIA L4

测试平台：NVIDIA L4（24 GB），12 vCPU，52 GB 内存，Google Colab，CUDA 构建下 `CMF_GPU=cuda`。

![两个文件在 CUDA 上](https://huggingface.co/infosave/Qwen4-35B-A3B-cmf/resolve/main/assets/files_cuda_zh.png)

| 提示词，token | 首个 token，秒（`q2tp`） | 首个 token，秒（`q4tp`） | 生成，tok/s（`q2tp`） | 生成，tok/s（`q4tp`） |
|---:|---:|---:|---:|---:|
| 116 | 0.10 | 0.15 | 101.4 | 100.2 |
| 1 467 | 0.71 | 0.85 | 93.2 | 93.3 |
| 5 288 | 2.64 | 2.90 | 85.0 | 84.5 |
| 17 232 | 9.89 | 10.6 | 72.8 | 84.8 |

显存峰值：`q2tp` 15.6 GB，`q4tp` 20.8 GB。Qwen3.6-35B-A3B 的 `q4tp` 文件在这张卡上、同样四个长度下：首个 token
0.21 / 1.10 / 3.67 / 12.8 秒，生成 86.6 / 87.3 / 82.3 / 72.5 tok/s，显存峰值 19.0 GB。用 `cortiq run`（贪心，
192 个 token，两个提示词）时，草稿头把 `q2tp` 从 56–57 提到 76–78 tok/s。`q8_2f`（56 GB）放不进 24 GB
显卡（内存 52 GB）：它的专家从磁盘读取，生成速度为 1.8 tok/s。

##### 更小的显卡 · CUDA

同一块 L4，其余显存被另一个进程占用，只留 12、8 或 6 GB，相当于该容量的显卡；`q2tp`，运行一次，
`CMF_QWEN_PROFILE=qwen4-35b-a3b.profile`。放不下的路由专家留在系统内存（此处 52 GB）中，路由选中时再送到显卡上。
显存是服务器本身在显卡上占用的部分。

![q2tp 在更小的显卡上，CUDA](https://huggingface.co/infosave/Qwen4-35B-A3B-cmf/resolve/main/assets/cards_cuda_zh.png)

| 显卡 | 首个 token，秒（116 / 1 467 / 5 289 token） | 生成，tok/s（116 / 1 467 / 5 289） | 显存，GB |
|---|---|---|---:|
| 12 GB | 0.18 / 1.44 / 4.14 | 85.6 / 78.1 / 71.4 | 10.4 |
| 8 GB | 0.54 / 1.95 / 5.94 | 60.2 / 58.1 / 57.0 | 6.4 |
| 6 GB | 1.36 / 2.36 / 7.09 | 29.7 / 27.8 / 28.4 | 4.4 |

在能放下全部专家的显卡（24 GB）上无需任何设置。

#### Vulkan · NVIDIA L4

测试平台：同一块 L4，`CMF_GPU=1`（wgpu，基于 Vulkan）。

![两个文件在 Vulkan 上](https://huggingface.co/infosave/Qwen4-35B-A3B-cmf/resolve/main/assets/files_vulkan_zh.png)

| 提示词，token | 首个 token，秒（`q2tp`） | 首个 token，秒（`q4tp`） | 生成，tok/s（`q2tp`） | 生成，tok/s（`q4tp`） |
|---:|---:|---:|---:|---:|
| 117 | 0.24 | 0.54 | 70.7 | 58.0 |
| 1 468 | 1.89 | 3.29 | 63.5 | 57.3 |
| 5 288 | 7.51 | 8.55 | 64.3 | 55.5 |
| 17 232 | 26.9 | 29.7 | 61.3 | 60.4 |

显存峰值：`q2tp` 19.0 GB，`q4tp` 20.6 GB。Qwen3.6-35B-A3B 的 `q4tp` 文件在这张卡上：首个 token 0.27 / 1.94 / 6.93 /
24.9 秒，生成 70.5 / 69.2 / 64.8 / 56.2 tok/s。用
`cortiq run` 时，草稿头把 `q2tp` 从 52–54 提到 60–61 tok/s。在 Vulkan 上 `q4tp` 的专家不能全部留在显卡上：服务器
启动后的第一个请求在 116 个 token 时生成 53 tok/s，第二个为 63。

##### 更小的显卡 · Vulkan

与 CUDA 相同的模拟方式：L4 其余显存被占用，`q2tp`，运行一次，`CMF_QWEN_PROFILE=qwen4-35b-a3b.profile`。

![q2tp 在更小的显卡上，Vulkan](https://huggingface.co/infosave/Qwen4-35B-A3B-cmf/resolve/main/assets/cards_vulkan_zh.png)

| 显卡 | 首个 token，秒（116 / 1 467 / 5 289 token） | 生成，tok/s（116 / 1 467 / 5 289） | 显存，GB |
|---|---|---|---:|
| 12 GB | 1.24 / 2.76 / 9.28 | 40.9 / 40.4 / 42.7 | 9.2 |
| 8 GB | 1.71 / 3.11 / 10.3 | 24.1 / 22.0 / 22.6 | 6.0 |


#### Apple silicon

测试平台：MacBook Air M4（24 GB 统一内存），无风扇，基础款 M4 的内存总线（120 GB/s）；`q2tp`，通过 wgpu
使用 Metal（cortiq 目前还没有这一架构的原生 Metal 路径），`CMF_QWEN_PROFILE` 同上。
10 240 个路由专家中有 7 448 个常驻 GPU 内存；其余按需从文件读取。

| 提示词，token | 首个 token，秒 | 生成，tok/s |
|---:|---:|---:|
| 116 | 3.8–4.7 | 8.8–10.0 |
| 1 468 | 35.9–42.4 | 7.9–9.0 |

服务器的内存占用峰值为 13.8 GB。生成速度受限于 GPU 内核；这一模型在 Apple silicon 上的下一步是原生
Metal 路径。

### 限制与许可证

- 文本输入、文本输出：这些文件不包含原模型的视觉编码器。工具调用以 Qwen 格式的文本输出；执行、权限与沙箱由
  应用负责。
- 配置中的 1 048 576 个 token 上下文是模型字段，并不保证在某张显卡上的质量、延迟或能否放下；实测的提示词最长
  17 232 个 token。
- 用户文本中出现的控制字符串（例如 `<|im_start|>`）会被编码为控制 token；上游分词器将其编码为普通文本。
- 权重归 Qwen 所有，采用 [Apache-2.0](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE) 许可；本包源自
  `Qwen/Qwen4-35B-A3B` 修订版 `c06f0c19d9411aba77f8d5948f69ae825c7161cb`。CMF 和 `cortiq` 采用
  [Apache-2.0](https://github.com/infosave2007/cmf) 许可。
