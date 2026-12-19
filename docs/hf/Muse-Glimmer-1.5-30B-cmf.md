---
license: apache-2.0
library_name: cortiq
base_model: meta-models/Muse-Glimmer-1.5-30B
base_model_relation: quantized
pipeline_tag: text-generation
tags:
  - cmf
  - cortiq
  - quantized
  - q4tp
  - q2tp
  - gptq
  - dflash
  - speculative-decoding
  - cuda
  - vulkan
language:
  - en
  - zh
  - ru
---

# Muse Glimmer 1.5 30B — CMF

![Downloads of this model](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Finfosave%2FMuse-Glimmer-1.5-30B-cmf%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=downloads&color=ff9d00&logo=huggingface) [![Downloads of all our models](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Finfosave2007%2Fcmf%2Fbadges%2Fmodel-downloads.json&label=downloads%2C%20all%20our%20models)](https://huggingface.co/infosave) [![cortiq-core downloads](https://img.shields.io/crates/d/cortiq-core?label=cortiq-core%20downloads&color=2ea44f&logo=rust)](https://crates.io/crates/cortiq-core)

[Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) is Meta's dense model for agents and
coding: 29.6B parameters, 52 layers, a reasoning level set per request. This repository holds its text model as
single [CMF](https://github.com/infosave2007/cmf) files for `cortiq`, a Rust engine with no Python, with the release's
DFlash-2 drafter beside them.

On a 24 GB NVIDIA L4 the calibrated 4-bit file writes code at 32.5 tok/s (14.4 without the drafter) and the 2-bit one at 37.3 (17.1). Their perplexity over 30 720 tokens of five kinds of text is 1.2 % and 15.2 % above the original's.

[English](#quick-start) · [Русский](#документация-на-русском) · [中文](#中文说明)

## Quick start

An NVIDIA card through CUDA:

```bash
cargo install --locked cortiq-cli --features cuda
hf download infosave/Muse-Glimmer-1.5-30B-cmf muse-glimmer-1.5-30b-q4tp.cmf muse-glimmer-1.5-30b-q4tp.dflash.cmf --local-dir .
CMF_GPU=cuda cortiq run muse-glimmer-1.5-30b-q4tp.cmf --reasoning-effort low --max-tokens 1024 \
  --prompt "Write a Python function merge_intervals(intervals) that merges overlapping intervals."
```

Vulkan or DX12 (a build without CUDA):

```bash
cargo install --locked cortiq-cli
cortiq run muse-glimmer-1.5-30b-q4tp.cmf --reasoning-effort low --max-tokens 1024 \
  --prompt "Write a Python function merge_intervals(intervals) that merges overlapping intervals."
```

Use cortiq 0.9.55 or newer. The drafter (`.dflash.cmf`) is loaded when it lies beside the model and the card holds
both. The model always reasons before it answers; `--reasoning-effort` takes `low`, `medium`, `high` or `xhigh`, the
default. Without sampling flags an answer is sampled as the release recommends: temperature 1.0, top-p 0.95, top-k 64.

## Server

`cortiq serve` is an OpenAI-compatible HTTP API with a web interface on the same port.

```bash
CMF_GPU=cuda cortiq serve muse-glimmer-1.5-30b-q4tp.cmf --port 8080 --host 127.0.0.1      # NVIDIA, CUDA
cortiq serve muse-glimmer-1.5-30b-q4tp.cmf --port 8080 --host 127.0.0.1                   # Vulkan, DX12
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "muse-glimmer-1.5-30b",
  "messages": [{"role": "user", "content": "Write a Python function that checks whether a string is a palindrome."}],
  "max_tokens": 1024, "reasoning_effort": "low", "stream": true
}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.chat.completions.create(
    model="muse-glimmer-1.5-30b",
    messages=[{"role": "user", "content": "Explain what a bounded LRU cache is."}],
    reasoning_effort="high",
)
print(r.choices[0].message.content)
```

| address | what it does |
|---|---|
| `POST /v1/chat/completions` | a chat turn; `stream: true` sends the answer as it is decoded, `tools` lets the model call functions; the reasoning comes apart from the answer in `reasoning_content` |
| `POST /v1/completions` | the continuation of a `prompt` |
| `GET /v1/models` | the served model |
| `GET /health` | the server's state as JSON |
| `/`, `/test`, `/settings` | the web interface: chat, a speed test of the model on this computer, settings changed while it runs |

`CMF_MAX_SEQ` is the longest conversation a request may hold, 32 768 tokens by default. `--host 127.0.0.1` keeps the
server local; the default is every interface, and no API key is checked.

## Files

| file | bytes | SHA-256 | weights | use it when |
|---|---:|---|---|---|
| `muse-glimmer-1.5-30b-q4tp.cmf` | 15 812 595 817 | `f2c8f1bbcab32847a917c37a7fefc3b56ea1fb76327fa3340196396038dcfe74` | 4 bits, calibrated (GPTQ); embedding and head in 8 bits | a 24 GB card: the best accuracy that fits |
| `muse-glimmer-1.5-30b-q4tp.dflash.cmf` | 1 759 813 632 | `93b3269c79c62f7cee4255a513b8b5840ca1e48b2690b9fb3a2414d367b18919` | the DFlash-2 drafter, 4 bits | beside the file of the same name |
| `muse-glimmer-1.5-30b-q2tp.cmf` | 12 357 013 609 | `4d706fa0d22b10e3b90039dc831f16f44f43201d7c9643851b407d9e30635acf` | gate and up projections in 2 bits, the rest in 4, calibrated; embedding and head in 8 bits | a 16 GB card, or more speed |
| `muse-glimmer-1.5-30b-q2tp.dflash.cmf` | 1 759 813 632 | `9c1abb10b20e83af066e3227e5238af3ceba45cd5919aeffb144a130222c0c82` | the DFlash-2 drafter, 4 bits | beside the file of the same name |
| `muse-glimmer-1.5-30b-q8_2f.cmf` | 27 909 181 545 | `104d0165e44471b440b31d1960642e38b7d042c87a1e8aae4b3ce5c3f21f6d4c` | every matrix in 8 bits | a card with 32 GB of memory or more |
| `muse-glimmer-1.5-30b-q8_2f.dflash.cmf` | 1 759 813 632 | `63a3165df33587e71de662f4cc92c02d23d69296c4661a8b2cbdc2139e9d25b7` | the DFlash-2 drafter, 4 bits | beside the file of the same name |

Every file carries the tokenizer, the chat template and the geometry of the source revision
[`4bc2b405`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa).
`cortiq verify FILE` checks every tensor's hash.

## What the runtime executes

| property | Muse Glimmer 1.5 30B |
|---|---|
| layers | 52: three with a sliding window of 2 048 tokens, then one over the whole context, thirteen times |
| attention | 32 query heads and 2 key/value heads of 128, normalized queries and keys, a gate on the output; rotary positions on the sliding layers only |
| feed-forward | SwiGLU, 6 656 → 19 968 |
| norms | before and after every block |
| drafter | DFlash 2: 5 layers that read the model's layers 1, 13, 25, 37 and 49 and draft a block of up to 15 tokens in one pass |
| vocabulary, context | 202 048 tokens; configured for more than 1M |

## Accuracy

Mean negative log-likelihood per token, lower is better, on 15 sequences of 2 048 tokens: Wikipedia, code, the model's own answers, Russian and Chinese. The original is an independent PyTorch run of Meta's `transformers` code in f32 on the release's weights; the files were scored by `cortiq loglik` on CUDA. None of these texts took part in the calibration.

| text | original, f32 | `q4tp` | `q2tp` |
|---|---:|---:|---:|
| Wikipedia | 2.000 | 2.024 | 2.167 |
| code | 0.905 | 0.928 | 1.062 |
| the model's own answers | 2.111 | 2.096 | 2.165 |
| Russian | 2.055 | 2.073 | 2.217 |
| Chinese | 2.202 | 2.222 | 2.423 |
| all | 1.845 | 1.857 | 1.986 |

Ten small tasks through the server (code that is then run, SQL, JSON, arithmetic, a Russian question, a web page), greedy, low reasoning: `q4tp` 10 of 10, `q2tp` 10 of 10 on CUDA; on Vulkan with the drafter: `q4tp` 9 of 10, `q2tp` 9 of 10.

## Performance

cortiq 0.9.54 (CUDA) and 0.9.55 (Vulkan), `cortiq serve` with one slot: a function to write after N tokens of code, 256 tokens, greedy. Two runs, their mean; the runs differ by at most 20.6 % in decode. Peak card memory is `nvidia-smi`'s.

### CUDA · NVIDIA L4

NVIDIA L4 (24 GB), 12 vCPU, 52 GB RAM, Google Colab, `CMF_GPU=cuda`.

![Both files on CUDA](https://huggingface.co/infosave/Muse-Glimmer-1.5-30B-cmf/resolve/main/assets/files_cuda_en.png)

| prompt, tokens | first token, s (`q4tp`) | first token, s (`q2tp`) | decode, tok/s (`q4tp`) | decode, tok/s (`q2tp`) | without the drafter (`q4tp`) | without the drafter (`q2tp`) |
|---:|---:|---:|---:|---:|---:|---:|
| 210 | 0.88 | 0.83 | 32.5 | 37.3 | 14.4 | 17.1 |
| 1 160 | 2.63 | 2.45 | 25.0 | 35.7 | 14.2 | 16.9 |
| 4 006 | 7.22 | 7.04 | 23.9 | 27.6 | 13.9 | 16.4 |
| 14 993 | 27.0 | 26.8 | 23.4 | 25.2 | 13.3 | 15.8 |

Peak card memory: 18.7 GB for `q4tp`, 15.3 GB for `q2tp`, the drafter included.

The drafter saves most on code and least on free text. `cortiq run`, greedy, 400 tokens after a short prompt, decode in tok/s:

| text | with the drafter (`q4tp`) | without (`q4tp`) | with the drafter (`q2tp`) | without (`q2tp`) |
|---|---:|---:|---:|---:|
| code | 29.8 | 14.2 | 45.5 | 16.8 |
| English prose | 22.6 | 14.2 | 24.4 | 16.9 |
| Russian | 18.2 | 14.2 | 20.4 | 16.9 |

### Vulkan · NVIDIA L4

NVIDIA L4 (24 GB), 12 vCPU, 52 GB RAM, Google Colab, `CMF_GPU=1`.

![Both files on Vulkan](https://huggingface.co/infosave/Muse-Glimmer-1.5-30B-cmf/resolve/main/assets/files_vulkan_en.png)

| prompt, tokens | first token, s (`q4tp`) | first token, s (`q2tp`) | decode, tok/s (`q4tp`) | decode, tok/s (`q2tp`) | without the drafter (`q4tp`) | without the drafter (`q2tp`) |
|---:|---:|---:|---:|---:|---:|---:|
| 210 | 0.79 | 1.01 | 27.1 | 23.4 | 13.7 | 15.6 |
| 1 160 | 3.16 | 4.12 | 23.4 | 21.8 | 13.5 | 15.4 |
| 4 007 | 10.2 | 13.2 | 20.6 | 21.0 | 13.3 | 15.2 |
| 14 993 | 41.5 | 53.5 | 22.6 | 17.9 | 12.9 | 14.6 |

Peak card memory: 19.4 GB for `q4tp`, 15.9 GB for `q2tp`, the drafter included.

The drafter saves most on code and least on free text. `cortiq run`, greedy, 400 tokens after a short prompt, decode in tok/s:

| text | with the drafter (`q4tp`) | without (`q4tp`) | with the drafter (`q2tp`) | without (`q2tp`) |
|---|---:|---:|---:|---:|
| code | 21.9 | 13.5 | 23.2 | 15.4 |
| English prose | 16.3 | 13.5 | 15.5 | 15.4 |
| Russian | 15.6 | 13.4 | 14.5 | 15.3 |

On Vulkan the answer with the drafter can differ from the one without it where two words are almost equally likely; `CMF_DFLASH=0` leaves the drafter out.

## Limits

- Text only: the perception encoder is not in these files.
- `q8_2f` does not fit a 24 GB card whole; it was not measured here.
- Prompts up to 14 993 tokens were measured; the configured context is a field of the model, not a promise of
  quality or speed at that length.

## License

The weights are Meta's, under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0); this package derives from
`meta-models/Muse-Glimmer-1.5-30B` and `meta-models/Muse-Glimmer-1.5-30B-assistant`. CMF and `cortiq` are
[Apache 2.0](https://github.com/infosave2007/cmf).

## Документация на русском

[Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) — плотная модель Meta для агентов и
кода: 29,6 млрд параметров, 52 слоя, глубина рассуждения задаётся в запросе. Здесь её текстовая модель в виде отдельных
[CMF](https://github.com/infosave2007/cmf)-файлов для `cortiq`, движка на Rust без Python; рядом лежит черновая модель
DFlash-2 из того же релиза.

На NVIDIA L4 (24 ГБ) откалиброванный 4-битный файл пишет код со скоростью 32,5 ток/с (без черновой модели 14,4), 2-битный — 37,3 (17,1). Перплексия на 30 720 токенах пяти видов текста выше, чем у оригинала, на 1,2 % и 15,2 %.

### Быстрый старт

Карта NVIDIA через CUDA:

```bash
cargo install --locked cortiq-cli --features cuda
hf download infosave/Muse-Glimmer-1.5-30B-cmf muse-glimmer-1.5-30b-q4tp.cmf muse-glimmer-1.5-30b-q4tp.dflash.cmf --local-dir .
CMF_GPU=cuda cortiq run muse-glimmer-1.5-30b-q4tp.cmf --reasoning-effort low --max-tokens 1024 \
  --prompt "Напиши на Python функцию merge_intervals(intervals), которая объединяет пересекающиеся интервалы."
```

Vulkan или DX12 (сборка без CUDA):

```bash
cargo install --locked cortiq-cli
cortiq run muse-glimmer-1.5-30b-q4tp.cmf --reasoning-effort low --max-tokens 1024 \
  --prompt "Напиши на Python функцию merge_intervals(intervals), которая объединяет пересекающиеся интервалы."
```

Нужен cortiq 0.9.55 или новее. Черновая модель (`.dflash.cmf`) подключается сама, если лежит рядом с основной и обе
помещаются на карту. Модель всегда рассуждает перед ответом; `--reasoning-effort` принимает `low`, `medium`, `high` и
`xhigh` (по умолчанию). Если не задавать сэмплирование, действуют значения, которые рекомендует релиз: температура 1,0,
top-p 0,95, top-k 64.

### Сервер

`cortiq serve` — это HTTP API, совместимый с OpenAI, и веб-интерфейс на том же порту.

```bash
CMF_GPU=cuda cortiq serve muse-glimmer-1.5-30b-q4tp.cmf --port 8080 --host 127.0.0.1      # NVIDIA, CUDA
cortiq serve muse-glimmer-1.5-30b-q4tp.cmf --port 8080 --host 127.0.0.1                   # Vulkan, DX12
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "muse-glimmer-1.5-30b",
  "messages": [{"role": "user", "content": "Напиши на Python функцию, которая проверяет, является ли строка палиндромом."}],
  "max_tokens": 1024, "reasoning_effort": "low", "stream": true
}'
```

Подойдёт любой клиент OpenAI с `base_url="http://127.0.0.1:8080/v1"` и любым ключом API.

| адрес | что делает |
|---|---|
| `POST /v1/chat/completions` | ход диалога; `stream: true` отдаёт ответ по мере генерации, `tools` разрешает модели вызывать функции; рассуждение приходит отдельно от ответа, в `reasoning_content` |
| `POST /v1/completions` | продолжение `prompt` |
| `GET /v1/models` | обслуживаемая модель |
| `GET /health` | состояние сервера в JSON |
| `/`, `/test`, `/settings` | веб-интерфейс: чат, проверка скорости модели на этом компьютере, настройки, которые меняются на ходу |

`CMF_MAX_SEQ` — самый длинный диалог в одном запросе, по умолчанию 32 768 токенов. `--host 127.0.0.1` оставляет сервер
локальным; по умолчанию он слушает все интерфейсы и ключ API не проверяет.

### Файлы

| файл | байт | веса | когда брать |
|---|---:|---|---|
| `muse-glimmer-1.5-30b-q4tp.cmf` | 15 812 595 817 | 4 бита с калибровкой (GPTQ); эмбеддинги и голова в 8 битах | карта 24 ГБ: лучшая точность из тех, что помещаются |
| `muse-glimmer-1.5-30b-q4tp.dflash.cmf` | 1 759 813 632 | черновая модель DFlash-2, 4 бита | рядом с файлом того же имени |
| `muse-glimmer-1.5-30b-q2tp.cmf` | 12 357 013 609 | проекции gate и up в 2 битах, остальное в 4, с калибровкой; эмбеддинги и голова в 8 битах | карта 16 ГБ или нужна скорость |
| `muse-glimmer-1.5-30b-q2tp.dflash.cmf` | 1 759 813 632 | черновая модель DFlash-2, 4 бита | рядом с файлом того же имени |
| `muse-glimmer-1.5-30b-q8_2f.cmf` | 27 909 181 545 | все матрицы в 8 битах | карта с 32 ГБ памяти и больше |
| `muse-glimmer-1.5-30b-q8_2f.dflash.cmf` | 1 759 813 632 | черновая модель DFlash-2, 4 бита | рядом с файлом того же имени |

Контрольные суммы SHA-256 — в английской таблице. В каждом файле лежат токенизатор, шаблон чата и геометрия исходной
ревизии [`4bc2b405`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa).
`cortiq verify ФАЙЛ` проверяет хеш каждого тензора.

### Что исполняет движок

| свойство | Muse Glimmer 1.5 30B |
|---|---|
| слои | 52: три со скользящим окном в 2 048 токенов, затем один по всему контексту, и так тринадцать раз |
| внимание | 32 головы запросов и 2 головы ключей и значений по 128, нормированные запросы и ключи, гейт на выходе; поворот позиций только в слоях с окном |
| полносвязный блок | SwiGLU, 6 656 → 19 968 |
| нормы | до и после каждого блока |
| черновая модель | DFlash 2: 5 слоёв, читают слои 1, 13, 25, 37 и 49 основной модели и предлагают до 15 токенов за один проход |
| словарь, контекст | 202 048 токенов; в конфигурации больше 1M |

### Точность

Средний отрицательный логарифм правдоподобия на токен, меньше — лучше; 15 последовательностей по 2 048 токенов: Википедия, код, ответы самой модели, русский и китайский. Оригинал — независимый прогон кода Meta из `transformers` на PyTorch в f32 с весами релиза; файлы оценены командой `cortiq loglik` на CUDA. В калибровке эти тексты не участвовали.

| текст | оригинал, f32 | `q4tp` | `q2tp` |
|---|---:|---:|---:|
| Википедия | 2,000 | 2,024 | 2,167 |
| код | 0,905 | 0,928 | 1,062 |
| ответы самой модели | 2,111 | 2,096 | 2,165 |
| русский | 2,055 | 2,073 | 2,217 |
| китайский | 2,202 | 2,222 | 2,423 |
| всё вместе | 1,845 | 1,857 | 1,986 |

Десять небольших задач через сервер (код, который затем запускается, SQL, JSON, арифметика, вопрос по-русски, веб-страница), greedy, рассуждение low: `q4tp` — 10 из 10, `q2tp` — 10 из 10 на CUDA; на Vulkan с черновой моделью: `q4tp` — 9 из 10, `q2tp` — 9 из 10.

### Скорость

cortiq 0.9.54 (CUDA) и 0.9.55 (Vulkan), `cortiq serve` с одним слотом: написать функцию после N токенов кода, 256 токенов, greedy. Среднее двух прогонов, разброс генерации не больше 20,6 %. Пик памяти карты — по `nvidia-smi`.

#### CUDA · NVIDIA L4

NVIDIA L4 (24 ГБ), 12 vCPU, 52 ГБ ОЗУ, Google Colab, `CMF_GPU=cuda`.

![Оба файла на CUDA](https://huggingface.co/infosave/Muse-Glimmer-1.5-30B-cmf/resolve/main/assets/files_cuda_ru.png)

| промпт, токенов | первый токен, с (`q4tp`) | первый токен, с (`q2tp`) | генерация, ток/с (`q4tp`) | генерация, ток/с (`q2tp`) | без черновой модели (`q4tp`) | без черновой модели (`q2tp`) |
|---:|---:|---:|---:|---:|---:|---:|
| 210 | 0,88 | 0,83 | 32,5 | 37,3 | 14,4 | 17,1 |
| 1 160 | 2,63 | 2,45 | 25,0 | 35,7 | 14,2 | 16,9 |
| 4 006 | 7,22 | 7,04 | 23,9 | 27,6 | 13,9 | 16,4 |
| 14 993 | 27,0 | 26,8 | 23,4 | 25,2 | 13,3 | 15,8 |

Пик памяти карты: 18,7 ГБ у `q4tp`, 15,3 ГБ у `q2tp`, вместе с черновой моделью.

Больше всего черновая модель экономит на коде, меньше всего — на свободном тексте. `cortiq run`, greedy, 400 токенов после короткого промпта, генерация в ток/с:

| текст | с черновой моделью (`q4tp`) | без неё (`q4tp`) | с черновой моделью (`q2tp`) | без неё (`q2tp`) |
|---|---:|---:|---:|---:|
| код | 29,8 | 14,2 | 45,5 | 16,8 |
| английская проза | 22,6 | 14,2 | 24,4 | 16,9 |
| русский текст | 18,2 | 14,2 | 20,4 | 16,9 |

#### Vulkan · NVIDIA L4

NVIDIA L4 (24 ГБ), 12 vCPU, 52 ГБ ОЗУ, Google Colab, `CMF_GPU=1`.

![Оба файла на Vulkan](https://huggingface.co/infosave/Muse-Glimmer-1.5-30B-cmf/resolve/main/assets/files_vulkan_ru.png)

| промпт, токенов | первый токен, с (`q4tp`) | первый токен, с (`q2tp`) | генерация, ток/с (`q4tp`) | генерация, ток/с (`q2tp`) | без черновой модели (`q4tp`) | без черновой модели (`q2tp`) |
|---:|---:|---:|---:|---:|---:|---:|
| 210 | 0,79 | 1,01 | 27,1 | 23,4 | 13,7 | 15,6 |
| 1 160 | 3,16 | 4,12 | 23,4 | 21,8 | 13,5 | 15,4 |
| 4 007 | 10,2 | 13,2 | 20,6 | 21,0 | 13,3 | 15,2 |
| 14 993 | 41,5 | 53,5 | 22,6 | 17,9 | 12,9 | 14,6 |

Пик памяти карты: 19,4 ГБ у `q4tp`, 15,9 ГБ у `q2tp`, вместе с черновой моделью.

Больше всего черновая модель экономит на коде, меньше всего — на свободном тексте. `cortiq run`, greedy, 400 токенов после короткого промпта, генерация в ток/с:

| текст | с черновой моделью (`q4tp`) | без неё (`q4tp`) | с черновой моделью (`q2tp`) | без неё (`q2tp`) |
|---|---:|---:|---:|---:|
| код | 21,9 | 13,5 | 23,2 | 15,4 |
| английская проза | 16,3 | 13,5 | 15,5 | 15,4 |
| русский текст | 15,6 | 13,4 | 14,5 | 15,3 |

На Vulkan ответ с черновой моделью может отличаться от ответа без неё там, где два слова почти равновероятны; `CMF_DFLASH=0` отключает черновую модель.

### Ограничения и лицензия

- Только текст: энкодера изображений в этих файлах нет.
- `q8_2f` целиком на карту 24 ГБ не помещается, здесь он не измерялся.
- Измерены промпты до 14 993 токенов; длина контекста в конфигурации — поле модели, а не обещание качества и
  скорости на такой длине.

Веса принадлежат Meta, лицензия [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0); файлы получены из
`meta-models/Muse-Glimmer-1.5-30B` и `meta-models/Muse-Glimmer-1.5-30B-assistant`. CMF и `cortiq` —
[Apache 2.0](https://github.com/infosave2007/cmf).

## 中文说明

[Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) 是 Meta 面向智能体与编程的稠密模型：
296 亿参数，52 层，推理深度由每次请求设定。本仓库以独立的 [CMF](https://github.com/infosave2007/cmf) 文件提供其文本模型，
由 `cortiq`（无需 Python 的 Rust 引擎）运行；旁边附有同一发布中的 DFlash-2 草稿模型。

在 24 GB 的 NVIDIA L4 上，经校准的 4 位文件写代码的速度为 32.5 tok/s（不用草稿模型为 14.4），2 位文件为 37.3（17.1）。在五类文本共 30 720 个 token 上，两者的困惑度分别比原始模型高 1.2 % 和 15.2 %。

### 快速开始

NVIDIA 显卡，CUDA：

```bash
cargo install --locked cortiq-cli --features cuda
hf download infosave/Muse-Glimmer-1.5-30B-cmf muse-glimmer-1.5-30b-q4tp.cmf muse-glimmer-1.5-30b-q4tp.dflash.cmf --local-dir .
CMF_GPU=cuda cortiq run muse-glimmer-1.5-30b-q4tp.cmf --reasoning-effort low --max-tokens 1024 \
  --prompt "用 Python 写一个函数 merge_intervals(intervals)，合并重叠的区间。"
```

Vulkan 或 DX12（不含 CUDA 的构建）：

```bash
cargo install --locked cortiq-cli
cortiq run muse-glimmer-1.5-30b-q4tp.cmf --reasoning-effort low --max-tokens 1024 \
  --prompt "用 Python 写一个函数 merge_intervals(intervals)，合并重叠的区间。"
```

需要 cortiq 0.9.55 或更新版本。草稿模型（`.dflash.cmf`）放在主模型旁边、且显卡装得下两者时自动加载。模型在回答前总会先推理；
`--reasoning-effort` 可取 `low`、`medium`、`high` 或 `xhigh`（默认）。不指定采样参数时采用发布方推荐值：温度 1.0，top-p 0.95，
top-k 64。

### 服务器

`cortiq serve` 提供与 OpenAI 兼容的 HTTP API，同一端口上还有网页界面。

```bash
CMF_GPU=cuda cortiq serve muse-glimmer-1.5-30b-q4tp.cmf --port 8080 --host 127.0.0.1      # NVIDIA，CUDA
cortiq serve muse-glimmer-1.5-30b-q4tp.cmf --port 8080 --host 127.0.0.1                   # Vulkan、DX12
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "muse-glimmer-1.5-30b",
  "messages": [{"role": "user", "content": "用 Python 写一个判断字符串是否为回文的函数。"}],
  "max_tokens": 1024, "reasoning_effort": "low", "stream": true
}'
```

任何 OpenAI 客户端都可使用：`base_url="http://127.0.0.1:8080/v1"`，API 密钥任意。

| 地址 | 作用 |
|---|---|
| `POST /v1/chat/completions` | 一轮对话；`stream: true` 边生成边返回，`tools` 允许模型调用函数；推理内容单独放在 `reasoning_content` |
| `POST /v1/completions` | 续写 `prompt` |
| `GET /v1/models` | 当前提供的模型 |
| `GET /health` | 服务器状态（JSON） |
| `/`、`/test`、`/settings` | 网页界面：聊天、在本机测试模型速度、运行中修改设置 |

`CMF_MAX_SEQ` 是单次请求允许的最长对话，默认 32 768 个 token。`--host 127.0.0.1` 使服务器仅本机可用；默认监听所有网络接口，
且不校验 API 密钥。

### 文件

| 文件 | 字节 | 权重 | 适用场景 |
|---|---:|---|---|
| `muse-glimmer-1.5-30b-q4tp.cmf` | 15 812 595 817 | 4 位，经校准（GPTQ）；词嵌入和输出头为 8 位 | 24 GB 显卡：可装下的文件中精度最高 |
| `muse-glimmer-1.5-30b-q4tp.dflash.cmf` | 1 759 813 632 | DFlash-2 草稿模型，4 位 | 放在同名文件旁边 |
| `muse-glimmer-1.5-30b-q2tp.cmf` | 12 357 013 609 | gate 和 up 投影为 2 位，其余 4 位，经校准；词嵌入和输出头为 8 位 | 16 GB 显卡，或更看重速度 |
| `muse-glimmer-1.5-30b-q2tp.dflash.cmf` | 1 759 813 632 | DFlash-2 草稿模型，4 位 | 放在同名文件旁边 |
| `muse-glimmer-1.5-30b-q8_2f.cmf` | 27 909 181 545 | 所有矩阵为 8 位 | 32 GB 及以上显存的显卡 |
| `muse-glimmer-1.5-30b-q8_2f.dflash.cmf` | 1 759 813 632 | DFlash-2 草稿模型，4 位 | 放在同名文件旁边 |

SHA-256 校验和见英文表格。每个文件都包含源版本
[`4bc2b405`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa)
的分词器、聊天模板和结构参数。`cortiq verify 文件` 会校验每个张量的哈希。

### 运行时执行的结构

| 属性 | Muse Glimmer 1.5 30B |
|---|---|
| 层 | 52 层：三层使用 2 048 token 的滑动窗口，接一层覆盖整个上下文，重复十三次 |
| 注意力 | 32 个查询头，2 个键值头，每头 128 维；查询和键经过归一化，输出带门控；仅滑动窗口层使用旋转位置编码 |
| 前馈 | SwiGLU，6 656 → 19 968 |
| 归一化 | 每个模块前后各一次 |
| 草稿模型 | DFlash 2：5 层，读取主模型第 1、13、25、37、49 层，一次前向最多起草 15 个 token |
| 词表、上下文 | 202 048 个 token；配置上限超过 1M |

### 准确度

每个 token 的平均负对数似然，越低越好；共 15 段、每段 2 048 个 token：维基百科、代码、模型自己的回答、俄语和中文。原始模型一列是用 PyTorch 以 f32 独立运行 Meta 的 `transformers` 代码和发布权重的结果；各文件由 `cortiq loglik` 在 CUDA 上评分。这些文本均未用于校准。

| 文本 | 原始模型，f32 | `q4tp` | `q2tp` |
|---|---:|---:|---:|
| 维基百科 | 2.000 | 2.024 | 2.167 |
| 代码 | 0.905 | 0.928 | 1.062 |
| 模型自己的回答 | 2.111 | 2.096 | 2.165 |
| 俄语 | 2.055 | 2.073 | 2.217 |
| 中文 | 2.202 | 2.222 | 2.423 |
| 合计 | 1.845 | 1.857 | 1.986 |

通过服务器完成的十个小任务（会实际运行的代码、SQL、JSON、算术、一个俄语问题、一个网页），贪心解码，推理深度 low：`q4tp` 10/10，`q2tp` 10/10（CUDA）；在 Vulkan 上使用草稿模型时：`q4tp` 9/10，`q2tp` 9/10。

### 速度

cortiq 0.9.54 (CUDA) 和 0.9.55 (Vulkan)，`cortiq serve`，单槽位：在 N 个 token 的代码之后写一个函数，生成 256 个 token，贪心解码。取两次运行的平均值，生成速度相差不超过 20.6 %。显存峰值取自 `nvidia-smi`。

#### CUDA · NVIDIA L4

NVIDIA L4（24 GB），12 vCPU，52 GB 内存，Google Colab，`CMF_GPU=cuda`。

![CUDA 上的两个文件](https://huggingface.co/infosave/Muse-Glimmer-1.5-30B-cmf/resolve/main/assets/files_cuda_zh.png)

| 提示词 token 数 | 首个 token，秒 (`q4tp`) | 首个 token，秒 (`q2tp`) | 生成，tok/s (`q4tp`) | 生成，tok/s (`q2tp`) | 不用草稿模型 (`q4tp`) | 不用草稿模型 (`q2tp`) |
|---:|---:|---:|---:|---:|---:|---:|
| 210 | 0.88 | 0.83 | 32.5 | 37.3 | 14.4 | 17.1 |
| 1 160 | 2.63 | 2.45 | 25.0 | 35.7 | 14.2 | 16.9 |
| 4 006 | 7.22 | 7.04 | 23.9 | 27.6 | 13.9 | 16.4 |
| 14 993 | 27.0 | 26.8 | 23.4 | 25.2 | 13.3 | 15.8 |

显存峰值（含草稿模型）：`q4tp` 18.7 GB，`q2tp` 15.3 GB。

草稿模型在代码上收益最大，在自由文本上最小。`cortiq run`，贪心解码，短提示词后生成 400 个 token，单位 tok/s：

| 文本 | 使用草稿模型 (`q4tp`) | 不使用 (`q4tp`) | 使用草稿模型 (`q2tp`) | 不使用 (`q2tp`) |
|---|---:|---:|---:|---:|
| 代码 | 29.8 | 14.2 | 45.5 | 16.8 |
| 英文散文 | 22.6 | 14.2 | 24.4 | 16.9 |
| 俄文 | 18.2 | 14.2 | 20.4 | 16.9 |

#### Vulkan · NVIDIA L4

NVIDIA L4（24 GB），12 vCPU，52 GB 内存，Google Colab，`CMF_GPU=1`。

![Vulkan 上的两个文件](https://huggingface.co/infosave/Muse-Glimmer-1.5-30B-cmf/resolve/main/assets/files_vulkan_zh.png)

| 提示词 token 数 | 首个 token，秒 (`q4tp`) | 首个 token，秒 (`q2tp`) | 生成，tok/s (`q4tp`) | 生成，tok/s (`q2tp`) | 不用草稿模型 (`q4tp`) | 不用草稿模型 (`q2tp`) |
|---:|---:|---:|---:|---:|---:|---:|
| 210 | 0.79 | 1.01 | 27.1 | 23.4 | 13.7 | 15.6 |
| 1 160 | 3.16 | 4.12 | 23.4 | 21.8 | 13.5 | 15.4 |
| 4 007 | 10.2 | 13.2 | 20.6 | 21.0 | 13.3 | 15.2 |
| 14 993 | 41.5 | 53.5 | 22.6 | 17.9 | 12.9 | 14.6 |

显存峰值（含草稿模型）：`q4tp` 19.4 GB，`q2tp` 15.9 GB。

草稿模型在代码上收益最大，在自由文本上最小。`cortiq run`，贪心解码，短提示词后生成 400 个 token，单位 tok/s：

| 文本 | 使用草稿模型 (`q4tp`) | 不使用 (`q4tp`) | 使用草稿模型 (`q2tp`) | 不使用 (`q2tp`) |
|---|---:|---:|---:|---:|
| 代码 | 21.9 | 13.5 | 23.2 | 15.4 |
| 英文散文 | 16.3 | 13.5 | 15.5 | 15.4 |
| 俄文 | 15.6 | 13.4 | 14.5 | 15.3 |

在 Vulkan 上，当两个词的概率几乎相同时，使用草稿模型的回答可能与不使用时不同；`CMF_DFLASH=0` 可关闭草稿模型。

### 限制与许可

- 仅支持文本：这些文件不含视觉编码器。
- `q8_2f` 无法完整装入 24 GB 显卡，此处未作测量。
- 实测提示词最长 14 993 个 token；配置中的上下文长度只是模型字段，不代表该长度下的质量或速度。

权重归 Meta 所有，采用 [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) 许可；本文件由
`meta-models/Muse-Glimmer-1.5-30B` 和 `meta-models/Muse-Glimmer-1.5-30B-assistant` 转换而来。CMF 与 `cortiq` 采用
[Apache 2.0](https://github.com/infosave2007/cmf) 许可。
