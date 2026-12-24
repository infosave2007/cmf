---
license: other
license_name: openmdw-1.1
license_link: https://openmdw.ai/license/1-1/
library_name: cortiq
base_model: nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16
base_model_relation: quantized
pipeline_tag: text-generation
tags:
  - cmf
  - cortiq
  - quantized
  - q4tp
  - q8_2f
  - dory
  - nemotron
  - looped-transformer
  - hybrid
  - cuda
  - vulkan
  - metal
language:
  - en
  - ru
  - zh
---

# Nemotron-Labs Dory 2.0 4B — CMF

![Downloads of this model](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Finfosave%2FNemotron-Labs-Dory2.0-4B-cmf%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=downloads&color=ff9d00&logo=huggingface) [![Downloads of all our models](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Finfosave2007%2Fcmf%2Fbadges%2Fmodel-downloads.json&label=downloads%2C%20all%20our%20models)](https://huggingface.co/infosave) [![cortiq-core downloads](https://img.shields.io/crates/d/cortiq-core?label=cortiq-core%20downloads&color=2ea44f&logo=rust)](https://crates.io/crates/cortiq-core)

[Dory 2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) is NVIDIA's looped hybrid of
recurrent (Gated DeltaProduct) and attention layers: a shared block of 24 layers runs one to four times over the same
weights, between 14 input and 14 output layers. It reasons in `<think>` and calls tools; its language is English. Here it
comes as single [CMF](https://github.com/infosave2007/cmf) files for `cortiq`, a Rust inference engine with no Python
and no ML framework: NVIDIA GPUs through CUDA or Vulkan/DX12, AMD and Intel GPUs through Vulkan/DX12, Apple silicon
through Metal, and the CPU.

On a 12 GB RTX 3060 through CUDA the turbo file answers at 73–79 tok/s after prompts of 1 000 to 64 000 tokens, reads
those 64 000 tokens in 29 s and stays within 3.7 GB of the card. Eight answers at once come at 310 tok/s together.

[English](#quick-start) · [Русский](#документация-на-русском) · [中文](#中文说明)

## Quick start

An NVIDIA card through CUDA (the CUDA toolkit's `libnvrtc` and `libcublas`, 12.x or 13.x, at run time):

```bash
cargo install cortiq-cli --features cuda
hf download infosave/Nemotron-Labs-Dory2.0-4B-cmf dory2-turbo.cmf --local-dir .
CMF_GPU=cuda cortiq run dory2-turbo.cmf --prompt "Write a Rust function that reverses a list." --no-think
```

Vulkan, DX12 or Metal:

```bash
cargo install cortiq-cli
cortiq run dory2-turbo.cmf --prompt "Write a Rust function that reverses a list." --no-think
```

These files need cortiq 0.9.68. Until it is released, install from the branch:
`cargo install --git https://github.com/infosave2007/cmf --branch dory2 cortiq-cli` (add `--features cuda` for CUDA).

`--no-think` asks for a direct answer. Without it the model reasons first, so raise `--max-tokens`. `--loops N` sets how
many times the shared block runs, 1 to 4; the files run it twice.

## Server

`cortiq serve` puts the file behind an OpenAI-compatible HTTP API, with a web chat on the same port.

```bash
CMF_GPU=cuda CMF_MAX_SEQ=131072 cortiq serve dory2-turbo.cmf --port 8080 --host 127.0.0.1   # NVIDIA, CUDA
CMF_MAX_SEQ=131072 cortiq serve dory2-turbo.cmf --port 8080 --host 127.0.0.1                # Vulkan, DX12, Metal
```

A request:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "dory2",
  "messages": [{"role": "user", "content": "Write a Rust function that reverses a list."}],
  "max_tokens": 512,
  "enable_thinking": false,
  "stream": true
}'
```

Any OpenAI client works with `base_url="http://127.0.0.1:8080/v1"` and any API key:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.chat.completions.create(
    model="dory2",
    messages=[{"role": "user", "content": open("report.txt").read() + "\n\nSummarize it."}],
    extra_body={"enable_thinking": False},
)
print(r.choices[0].message.content)
```

| endpoint | what it does |
|---|---|
| `POST /v1/chat/completions` | a chat turn; `stream: true` sends the answer as it is decoded, `tools` lets the model call functions |
| `POST /v1/responses` | OpenAI's Responses API for agents |
| `POST /v1/completions` | the continuation of a `prompt` |
| `GET /v1/models` | the served model |
| `GET /healthz` | 200 while the server is up |
| `GET /` | the web chat |

- `CMF_MAX_SEQ` is the longest conversation a request may hold, 32 768 tokens by default. A longer request gets HTTP 400
  with the code `context_length_exceeded`.
- `CMF_SERVE_SLOTS=N` answers N requests at once; they share the passes over the model. The default is one for every four
  processor threads, four at most.
- `enable_thinking: false` asks for a direct answer, as `--no-think` does; without it the model reasons first, so give it
  a larger `max_tokens`. Without a `temperature` the model's own sampling applies: 1.0 with `top_p` 0.95.
- A turn that continues the conversation reads only what is new: 0.1–0.2 s to the first token after 32 000 tokens.
- `model` may be any name. `--host 127.0.0.1` keeps the server local; the default is every interface, and no key is checked.

## Files

| file | weights | size | wikitext-2 ppl | GSM8K, of 60 | use |
|---|---|---:|---:|---:|---|
| `dory2-turbo.cmf` | 4-bit GPTQ, 8-bit head | 2.36 GB | 15.15 | 53 | the weights of `q4tp`, made for long prompts; **default** |
| `dory2-q4tp.cmf` | 4-bit GPTQ, 8-bit head | 2.36 GB | 15.16 | 54 | every row of a conversation exact, two loops for a prompt too |
| `dory2-q8_2f.cmf` | 8-bit | 4.09 GB | 14.76 | 52 | closest to the original |

Perplexity: twelve 512-token windows of wikitext-2 test; the original weights in f16 score 14.72 on them. GSM8K: the first
60 questions of the test, direct answers, greedy. CUDA and Vulkan give the same perplexity to 0.02.

## What the turbo file does

**A far field.** Past 8 192 tokens the attention layers keep the first 4 rows and the last 3 584 exact, and sum up the
others in 32 landmarks per head. The memory and the cost of a token stop growing with the text. Patent application
No. 19/738,763.

**Exact rows.** A far field alone loses a password. The rows it would lose are scored by what the layers do with them, with
no word lists, and the top 2 048 stay exact. A code hidden in 40 000 characters and asked for in the next turn came back in
14 of 14 direct answers and in 13 of 14 answers with reasoning. The standard file with reasoning also gives 13 of 14.

**A prompt in one loop.** Its rows go through the shared block once, the last 256 of them twice.

## Performance

### CUDA

Stand: NVIDIA RTX 3060 (12 GB), `cortiq bench --core` after a prompt of that length.

![Answer speed and first token by the prompt's length](https://huggingface.co/infosave/Nemotron-Labs-Dory2.0-4B-cmf/resolve/main/assets/length_en.png)

| prompt, tokens | | `turbo` | `q4tp` | `q8_2f` |
|---:|---|---:|---:|---:|
| 1 000 | answer, tok/s | **79.4** | 79.5 | 51.9 |
| | first token | **0.49 s** | 0.57 s | 0.57 s |
| | card memory, peak | **3.37 GB** | 3.38 GB | 4.95 GB |
| 4 000 | answer, tok/s | **76.3** | 76.4 | 50.6 |
| | first token | **1.69 s** | 2.30 s | 2.30 s |
| | card memory, peak | **3.43 GB** | 3.45 GB | 5.02 GB |
| 16 000 | answer, tok/s | **73.8** | 69.2 | 47.3 |
| | first token | **7.7 s** | 10.3 s | 10.3 s |
| | card memory, peak | **3.71 GB** | 4.25 GB | 5.82 GB |
| 32 000 | answer, tok/s | **73.2** | 61.3 | 43.8 |
| | first token | **14.7 s** | 23.9 s | 23.8 s |
| | card memory, peak | **3.71 GB** | 5.07 GB | 6.64 GB |
| 64 000 | answer, tok/s | **73.7** | — | — |
| | first token | **28.8 s** | — | — |
| | card memory, peak | **3.71 GB** | — | — |

Several requests at once, sampled at the model's own temperature:

![Tokens per second for all answers together, CUDA](https://huggingface.co/infosave/Nemotron-Labs-Dory2.0-4B-cmf/resolve/main/assets/several_cuda_en.png)

### Vulkan

Stand: the same RTX 3060 (12 GB).

| prompt, tokens | | `turbo` | `q4tp` | `q8_2f` |
|---:|---|---:|---:|---:|
| 1 000 | answer, tok/s | **75.7** | 75.7 | 52.7 |
| | first token | **0.59 s** | 0.73 s | 0.82 s |
| | card memory, peak | **2.96 GB** | 2.95 GB | 4.49 GB |
| 4 000 | answer, tok/s | **74.0** | 73.9 | 51.9 |
| | first token | **2.1 s** | 3.0 s | 3.3 s |
| | card memory, peak | **3.07 GB** | 3.11 GB | 4.65 GB |
| 16 000 | answer, tok/s | **71.1** | 65.4 | 47.4 |
| | first token | **9.5 s** | 12.9 s | 14.3 s |
| | card memory, peak | **3.71 GB** | 3.79 GB | 5.33 GB |
| 32 000 | answer, tok/s | **71.1** | 56.0 | 42.2 |
| | first token | **21.0 s** | 28.9 s | 31.8 s |
| | card memory, peak | **4.24 GB** | 4.46 GB | 6.01 GB |
| 64 000 | answer, tok/s | **56.6** | — | — |
| | first token | **50.4 s** | — | — |
| | card memory, peak | **5.28 GB** | — | — |

![Tokens per second for all answers together, Vulkan](https://huggingface.co/infosave/Nemotron-Labs-Dory2.0-4B-cmf/resolve/main/assets/several_vulkan_en.png)

### Metal

Stand: MacBook Air M4 (24 GB).

| prompt, tokens | | `turbo` | `q4tp` | `q8_2f` |
|---:|---|---:|---:|---:|
| 1 000 | answer, tok/s | **26.9** | 26.3 | 17.3 |
| | first token | **3.2 s** | 4.3 s | 4.7 s |
| 4 000 | answer, tok/s | **26.7** | 26.6 | — |
| | first token | **12.5 s** | 18.3 s | — |

Eight sampled answers at once with `q4tp`: 76 tok/s together, 30 one by one.

## Limits

- A fact is safe as long as its rows are among the 2 048 exact ones. Rows that arrive after the prompt stay exact while they
  are among the last 3 584, then go to the far field.
- On Vulkan and Metal the rows of a prompt stay on the card until all of it is read, so the peak still grows with a long
  prompt; on CUDA it does not.
- A turn that changes an older part of a long conversation reads the conversation again.

## License

Weights: [OpenMDW-1.1](https://openmdw.ai/license/1-1/). U.S. patent application filed with the USPTO: No. 19/738,763
(July 13, 2026). Title and the patent grant: [PATENTS.md](https://github.com/infosave2007/cmf/blob/master/PATENTS.md).

---

## Документация на русском

[Dory 2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) — циклический гибрид NVIDIA из
рекуррентных слоёв (Gated DeltaProduct) и слоёв внимания: общий блок из 24 слоёв проходит от одного до четырёх раз по одним
и тем же весам, между 14 входными и 14 выходными слоями. Модель рассуждает в `<think>` и вызывает инструменты; её язык —
английский. Здесь она лежит одиночными файлами [CMF](https://github.com/infosave2007/cmf) для `cortiq`, движка на Rust без
Python и ML-фреймворков: GPU NVIDIA через CUDA или Vulkan/DX12, GPU AMD и Intel через Vulkan/DX12, Apple silicon через
Metal и процессор.

На RTX 3060 с 12 ГБ через CUDA турбо-файл отвечает со скоростью 73–79 ток/с после промптов от 1 000 до 64 000 токенов,
читает эти 64 000 токенов за 29 с и занимает не больше 3,7 ГБ карты. Восемь ответов сразу идут вместе на 310 ток/с.

### Быстрый старт

Карта NVIDIA через CUDA (при запуске нужны `libnvrtc` и `libcublas` 12.x или 13.x из CUDA toolkit):

```bash
cargo install cortiq-cli --features cuda
hf download infosave/Nemotron-Labs-Dory2.0-4B-cmf dory2-turbo.cmf --local-dir .
CMF_GPU=cuda cortiq run dory2-turbo.cmf --prompt "Write a Rust function that reverses a list." --no-think
```

Vulkan, DX12 или Metal:

```bash
cargo install cortiq-cli
cortiq run dory2-turbo.cmf --prompt "Write a Rust function that reverses a list." --no-think
```

Файлам нужен cortiq 0.9.68. Пока он не вышел, ставьте из ветки:
`cargo install --git https://github.com/infosave2007/cmf --branch dory2 cortiq-cli` (для CUDA добавьте `--features cuda`).

`--no-think` просит прямой ответ. Без него модель сначала рассуждает, поэтому увеличьте `--max-tokens`. `--loops N` задаёт,
сколько раз проходит общий блок, от 1 до 4; в файлах стоит два.

### Сервер

`cortiq serve` открывает файл через HTTP API, совместимый с OpenAI, и веб-чат на том же порту.

```bash
CMF_GPU=cuda CMF_MAX_SEQ=131072 cortiq serve dory2-turbo.cmf --port 8080 --host 127.0.0.1   # NVIDIA, CUDA
CMF_MAX_SEQ=131072 cortiq serve dory2-turbo.cmf --port 8080 --host 127.0.0.1                # Vulkan, DX12, Metal
```

Запрос:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "dory2",
  "messages": [{"role": "user", "content": "Write a Rust function that reverses a list."}],
  "max_tokens": 512,
  "enable_thinking": false,
  "stream": true
}'
```

Подойдёт любой клиент OpenAI с `base_url="http://127.0.0.1:8080/v1"` и любым ключом API:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.chat.completions.create(
    model="dory2",
    messages=[{"role": "user", "content": open("report.txt").read() + "\n\nSummarize it."}],
    extra_body={"enable_thinking": False},
)
print(r.choices[0].message.content)
```

| адрес | что делает |
|---|---|
| `POST /v1/chat/completions` | реплика чата; `stream: true` отдаёт ответ по мере декодирования, `tools` даёт модели вызывать функции |
| `POST /v1/responses` | Responses API от OpenAI для агентов |
| `POST /v1/completions` | продолжение `prompt` |
| `GET /v1/models` | обслуживаемая модель |
| `GET /healthz` | 200, пока сервер работает |
| `GET /` | веб-чат |

- `CMF_MAX_SEQ` — самый длинный диалог в запросе, по умолчанию 32 768 токенов. Запрос длиннее получает HTTP 400 с кодом
  `context_length_exceeded`.
- `CMF_SERVE_SLOTS=N` отвечает на N запросов сразу, проходы по модели у них общие. По умолчанию — один на каждые четыре
  потока процессора, не больше четырёх.
- `enable_thinking: false` просит прямой ответ, как `--no-think`; без него модель сначала рассуждает, так что дайте ей
  больше `max_tokens`. Без `temperature` действуют настройки самой модели: 1,0 и `top_p` 0,95.
- Реплика, продолжающая диалог, читает только новое: 0,1–0,2 с до первого токена после 32 000 токенов.
- `model` может быть любым именем. `--host 127.0.0.1` оставляет сервер локальным; по умолчанию он слушает все интерфейсы и
  ключи не проверяет.

### Файлы

| файл | веса | размер | ppl на wikitext-2 | GSM8K, из 60 | назначение |
|---|---|---:|---:|---:|---|
| `dory2-turbo.cmf` | 4 бита GPTQ, выходная матрица 8 бит | 2,36 ГБ | 15,15 | 53 | веса `q4tp`, для длинных промптов; **по умолчанию** |
| `dory2-q4tp.cmf` | 4 бита GPTQ, выходная матрица 8 бит | 2,36 ГБ | 15,16 | 54 | все строки диалога точно, промпт тоже в два цикла |
| `dory2-q8_2f.cmf` | 8 бит | 4,09 ГБ | 14,76 | 52 | ближе всего к оригиналу |

Перплексия: двенадцать окон по 512 токенов из wikitext-2 test; исходные веса в f16 дают на них 14,72. GSM8K: первые 60
вопросов теста, прямые ответы, жадно. Перплексия на CUDA и Vulkan совпадает до 0,02.

### Что делает турбо-файл

**Дальнее поле.** После 8 192 токенов слои внимания держат точно первые 4 строки и последние 3 584, а остальные сводят к 32
опорным точкам на голову. Память и цена токена перестают расти вместе с текстом. Заявка на патент № 19/738,763.

**Точные строки.** Одно дальнее поле теряет пароль. Строки, которые оно потеряло бы, получают оценку по работе самих слоёв,
без списков слов, и лучшие 2 048 остаются точными. Код, спрятанный в 40 000 символов и спрошенный в следующей реплике,
вернулся в 14 из 14 прямых ответов и в 13 из 14 ответов с рассуждением. Обычный файл с рассуждением даёт те же 13 из 14.

**Промпт за один цикл.** Его строки проходят общий блок один раз, последние 256 — два.

### Скорость

#### CUDA

Стенд: NVIDIA RTX 3060 (12 ГБ), `cortiq bench --core` после промпта такой длины.

![Скорость ответа и первый токен в зависимости от длины промпта](https://huggingface.co/infosave/Nemotron-Labs-Dory2.0-4B-cmf/resolve/main/assets/length_ru.png)

| промпт, токенов | | `turbo` | `q4tp` | `q8_2f` |
|---:|---|---:|---:|---:|
| 1 000 | ответ, ток/с | **79,4** | 79,5 | 51,9 |
| | первый токен | **0,49 с** | 0,57 с | 0,57 с |
| | память карты, пик | **3,37 ГБ** | 3,38 ГБ | 4,95 ГБ |
| 4 000 | ответ, ток/с | **76,3** | 76,4 | 50,6 |
| | первый токен | **1,69 с** | 2,30 с | 2,30 с |
| | память карты, пик | **3,43 ГБ** | 3,45 ГБ | 5,02 ГБ |
| 16 000 | ответ, ток/с | **73,8** | 69,2 | 47,3 |
| | первый токен | **7,7 с** | 10,3 с | 10,3 с |
| | память карты, пик | **3,71 ГБ** | 4,25 ГБ | 5,82 ГБ |
| 32 000 | ответ, ток/с | **73,2** | 61,3 | 43,8 |
| | первый токен | **14,7 с** | 23,9 с | 23,8 с |
| | память карты, пик | **3,71 ГБ** | 5,07 ГБ | 6,64 ГБ |
| 64 000 | ответ, ток/с | **73,7** | — | — |
| | первый токен | **28,8 с** | — | — |
| | память карты, пик | **3,71 ГБ** | — | — |

Несколько запросов сразу, сэмплинг с температурой самой модели:

![Токенов в секунду на все ответы вместе, CUDA](https://huggingface.co/infosave/Nemotron-Labs-Dory2.0-4B-cmf/resolve/main/assets/several_cuda_ru.png)

#### Vulkan

Стенд: та же RTX 3060 (12 ГБ).

| промпт, токенов | | `turbo` | `q4tp` | `q8_2f` |
|---:|---|---:|---:|---:|
| 1 000 | ответ, ток/с | **75,7** | 75,7 | 52,7 |
| | первый токен | **0,59 с** | 0,73 с | 0,82 с |
| | память карты, пик | **2,96 ГБ** | 2,95 ГБ | 4,49 ГБ |
| 4 000 | ответ, ток/с | **74,0** | 73,9 | 51,9 |
| | первый токен | **2,1 с** | 3,0 с | 3,3 с |
| | память карты, пик | **3,07 ГБ** | 3,11 ГБ | 4,65 ГБ |
| 16 000 | ответ, ток/с | **71,1** | 65,4 | 47,4 |
| | первый токен | **9,5 с** | 12,9 с | 14,3 с |
| | память карты, пик | **3,71 ГБ** | 3,79 ГБ | 5,33 ГБ |
| 32 000 | ответ, ток/с | **71,1** | 56,0 | 42,2 |
| | первый токен | **21,0 с** | 28,9 с | 31,8 с |
| | память карты, пик | **4,24 ГБ** | 4,46 ГБ | 6,01 ГБ |
| 64 000 | ответ, ток/с | **56,6** | — | — |
| | первый токен | **50,4 с** | — | — |
| | память карты, пик | **5,28 ГБ** | — | — |

![Токенов в секунду на все ответы вместе, Vulkan](https://huggingface.co/infosave/Nemotron-Labs-Dory2.0-4B-cmf/resolve/main/assets/several_vulkan_ru.png)

#### Metal

Стенд: MacBook Air M4 (24 ГБ).

| промпт, токенов | | `turbo` | `q4tp` | `q8_2f` |
|---:|---|---:|---:|---:|
| 1 000 | ответ, ток/с | **26,9** | 26,3 | 17,3 |
| | первый токен | **3,2 с** | 4,3 с | 4,7 с |
| 4 000 | ответ, ток/с | **26,7** | 26,6 | — |
| | первый токен | **12,5 с** | 18,3 с | — |

Восемь ответов с сэмплингом сразу на `q4tp`: 76 ток/с вместе, по одному — 30.

### Ограничения

- Факт в безопасности, пока его строки среди 2 048 точных. Строки, пришедшие после промпта, остаются точными, пока входят в
  последние 3 584, потом уходят в дальнее поле.
- На Vulkan и Metal строки промпта лежат на карте, пока он не прочитан целиком, поэтому пик памяти ещё растёт с длинным
  промптом; на CUDA не растёт.
- Реплика, которая меняет старую часть длинного диалога, читает диалог заново.

### Лицензия

Веса: [OpenMDW-1.1](https://openmdw.ai/license/1-1/). Заявка на патент США, поданная в USPTO: № 19/738,763 (13 июля 2026).
Название и патентный грант: [PATENTS.md](https://github.com/infosave2007/cmf/blob/master/PATENTS.md).

---

## 中文说明

[Dory 2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) 是 NVIDIA 的循环混合模型，由循环层（Gated
DeltaProduct）和注意力层组成：24 层的共享块在同一份权重上运行一到四次，前后各有 14 层输入层和输出层。模型在 `<think>`
中推理，并能调用工具；支持的语言是英语。这里提供单文件 [CMF](https://github.com/infosave2007/cmf)，配合 `cortiq` 使用。`cortiq` 是
Rust 推理引擎，不需要 Python 和机器学习框架：NVIDIA GPU 走 CUDA 或 Vulkan/DX12，AMD、Intel GPU 走 Vulkan/DX12，Apple 芯片走
Metal，也可以用 CPU。

在 12 GB 的 RTX 3060 上走 CUDA，提示词从 1 000 到 64 000 个 token，turbo 文件都以 73–79 tok/s 回答，读完这 64 000 个 token 需要
29 秒，显存不超过 3.7 GB。同时回答八个请求时合计 310 tok/s。

### 快速开始

NVIDIA 显卡走 CUDA（运行时需要 CUDA toolkit 12.x 或 13.x 的 `libnvrtc` 和 `libcublas`）：

```bash
cargo install cortiq-cli --features cuda
hf download infosave/Nemotron-Labs-Dory2.0-4B-cmf dory2-turbo.cmf --local-dir .
CMF_GPU=cuda cortiq run dory2-turbo.cmf --prompt "Write a Rust function that reverses a list." --no-think
```

Vulkan、DX12 或 Metal：

```bash
cargo install cortiq-cli
cortiq run dory2-turbo.cmf --prompt "Write a Rust function that reverses a list." --no-think
```

这些文件需要 cortiq 0.9.68。在它发布之前，请从分支安装：
`cargo install --git https://github.com/infosave2007/cmf --branch dory2 cortiq-cli`（CUDA 请加 `--features cuda`）。

`--no-think` 要求直接回答。不加时模型会先推理，请调大 `--max-tokens`。`--loops N` 设定共享块运行几次，1 到 4；文件默认两次。

### 服务器

`cortiq serve` 通过与 OpenAI 兼容的 HTTP API 提供这个文件，同一端口上还有网页聊天。

```bash
CMF_GPU=cuda CMF_MAX_SEQ=131072 cortiq serve dory2-turbo.cmf --port 8080 --host 127.0.0.1   # NVIDIA, CUDA
CMF_MAX_SEQ=131072 cortiq serve dory2-turbo.cmf --port 8080 --host 127.0.0.1                # Vulkan, DX12, Metal
```

请求：

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "dory2",
  "messages": [{"role": "user", "content": "Write a Rust function that reverses a list."}],
  "max_tokens": 512,
  "enable_thinking": false,
  "stream": true
}'
```

任何 OpenAI 客户端都可以使用，`base_url="http://127.0.0.1:8080/v1"`，API 密钥随意：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.chat.completions.create(
    model="dory2",
    messages=[{"role": "user", "content": open("report.txt").read() + "\n\nSummarize it."}],
    extra_body={"enable_thinking": False},
)
print(r.choices[0].message.content)
```

| 接口 | 作用 |
|---|---|
| `POST /v1/chat/completions` | 一轮对话；`stream: true` 边解码边返回，`tools` 让模型调用函数 |
| `POST /v1/responses` | 面向智能体的 OpenAI Responses API |
| `POST /v1/completions` | 续写 `prompt` |
| `GET /v1/models` | 提供的模型 |
| `GET /healthz` | 服务器运行时返回 200 |
| `GET /` | 网页聊天 |

- `CMF_MAX_SEQ` 是一个请求能容纳的最长对话，默认 32 768 个 token。更长的请求会得到 HTTP 400，代码为 `context_length_exceeded`。
- `CMF_SERVE_SLOTS=N` 同时回答 N 个请求，它们共用对模型的计算。默认每四个处理器线程一个，最多四个。
- `enable_thinking: false` 要求直接回答，和 `--no-think` 一样；不加时模型会先推理，请给更大的 `max_tokens`。不写 `temperature` 时使用模型自己的采样设置：1.0，`top_p` 0.95。
- 接着上文的一轮只读取新的内容：32 000 个 token 之后，首个 token 只需 0.1–0.2 秒。
- `model` 可以是任意名字。`--host 127.0.0.1` 让服务器只在本机可用；默认监听所有网卡，也不检查密钥。

### 文件

| 文件 | 权重 | 大小 | wikitext-2 ppl | GSM8K（共 60 题） | 用途 |
|---|---|---:|---:|---:|---|
| `dory2-turbo.cmf` | 4 位 GPTQ，输出矩阵 8 位 | 2.36 GB | 15.15 | 53 | 与 `q4tp` 相同的权重，用于长提示词；**默认** |
| `dory2-q4tp.cmf` | 4 位 GPTQ，输出矩阵 8 位 | 2.36 GB | 15.16 | 54 | 对话的每一行都精确，提示词也走两次循环 |
| `dory2-q8_2f.cmf` | 8 位 | 4.09 GB | 14.76 | 52 | 最接近原始模型 |

困惑度：wikitext-2 test 的 12 个 512-token 窗口；f16 原始权重为 14.72。GSM8K：测试集前 60 题，直接回答，贪心解码。CUDA 与 Vulkan
的困惑度相差不超过 0.02。

### Turbo 文件做了什么

**远场。** 超过 8 192 个 token 后，注意力层精确保留最前 4 行和最后 3 584 行，其余压缩到每个头 32 个地标。内存和每个 token
的代价不再随文本增长。专利申请号 19/738,763。

**精确行。** 只靠远场会丢失密码。远场会丢失的行，靠各层自身的行为打分，不使用词表，得分最高的 2 048 行保持精确。藏在 40 000
个字符中、在下一轮询问的代码，直接回答时 14 次中 14 次找回，带推理时 14 次中 13 次。普通文件带推理时同样是 14 次中 13 次。

**提示词只走一次循环。** 它的行经过共享块一次，最后 256 行两次。

### 速度

#### CUDA

测试平台：NVIDIA RTX 3060（12 GB），相应长度提示词之后的 `cortiq bench --core`。

![回答速度和首个 token 随提示词长度的变化](https://huggingface.co/infosave/Nemotron-Labs-Dory2.0-4B-cmf/resolve/main/assets/length_zh.png)

| 提示词 token 数 | | `turbo` | `q4tp` | `q8_2f` |
|---:|---|---:|---:|---:|
| 1 000 | 回答，tok/s | **79.4** | 79.5 | 51.9 |
| | 首个 token | **0.49 秒** | 0.57 秒 | 0.57 秒 |
| | 显存峰值 | **3.37 GB** | 3.38 GB | 4.95 GB |
| 4 000 | 回答，tok/s | **76.3** | 76.4 | 50.6 |
| | 首个 token | **1.69 秒** | 2.30 秒 | 2.30 秒 |
| | 显存峰值 | **3.43 GB** | 3.45 GB | 5.02 GB |
| 16 000 | 回答，tok/s | **73.8** | 69.2 | 47.3 |
| | 首个 token | **7.7 秒** | 10.3 秒 | 10.3 秒 |
| | 显存峰值 | **3.71 GB** | 4.25 GB | 5.82 GB |
| 32 000 | 回答，tok/s | **73.2** | 61.3 | 43.8 |
| | 首个 token | **14.7 秒** | 23.9 秒 | 23.8 秒 |
| | 显存峰值 | **3.71 GB** | 5.07 GB | 6.64 GB |
| 64 000 | 回答，tok/s | **73.7** | — | — |
| | 首个 token | **28.8 秒** | — | — |
| | 显存峰值 | **3.71 GB** | — | — |

同时处理多个请求，按模型自己的温度采样：

![所有回答合计每秒 token 数，CUDA](https://huggingface.co/infosave/Nemotron-Labs-Dory2.0-4B-cmf/resolve/main/assets/several_cuda_zh.png)

#### Vulkan

测试平台：同一块 RTX 3060（12 GB）。

| 提示词 token 数 | | `turbo` | `q4tp` | `q8_2f` |
|---:|---|---:|---:|---:|
| 1 000 | 回答，tok/s | **75.7** | 75.7 | 52.7 |
| | 首个 token | **0.59 秒** | 0.73 秒 | 0.82 秒 |
| | 显存峰值 | **2.96 GB** | 2.95 GB | 4.49 GB |
| 4 000 | 回答，tok/s | **74.0** | 73.9 | 51.9 |
| | 首个 token | **2.1 秒** | 3.0 秒 | 3.3 秒 |
| | 显存峰值 | **3.07 GB** | 3.11 GB | 4.65 GB |
| 16 000 | 回答，tok/s | **71.1** | 65.4 | 47.4 |
| | 首个 token | **9.5 秒** | 12.9 秒 | 14.3 秒 |
| | 显存峰值 | **3.71 GB** | 3.79 GB | 5.33 GB |
| 32 000 | 回答，tok/s | **71.1** | 56.0 | 42.2 |
| | 首个 token | **21.0 秒** | 28.9 秒 | 31.8 秒 |
| | 显存峰值 | **4.24 GB** | 4.46 GB | 6.01 GB |
| 64 000 | 回答，tok/s | **56.6** | — | — |
| | 首个 token | **50.4 秒** | — | — |
| | 显存峰值 | **5.28 GB** | — | — |

![所有回答合计每秒 token 数，Vulkan](https://huggingface.co/infosave/Nemotron-Labs-Dory2.0-4B-cmf/resolve/main/assets/several_vulkan_zh.png)

#### Metal

测试平台：MacBook Air M4（24 GB）。

| 提示词 token 数 | | `turbo` | `q4tp` | `q8_2f` |
|---:|---|---:|---:|---:|
| 1 000 | 回答，tok/s | **26.9** | 26.3 | 17.3 |
| | 首个 token | **3.2 秒** | 4.3 秒 | 4.7 秒 |
| 4 000 | 回答，tok/s | **26.7** | 26.6 | — |
| | 首个 token | **12.5 秒** | 18.3 秒 | — |

用 `q4tp` 同时采样八个回答：合计 76 tok/s，逐个回答为 30。

### 限制

- 事实的行只要在 2 048 个精确行之中就是安全的。提示词之后到达的行，在最后 3 584 行之内时保持精确，之后进入远场。
- 在 Vulkan 和 Metal 上，提示词读完之前它的行都留在显卡上，所以显存峰值仍随长提示词增长；CUDA 上不会。
- 改动长对话较早部分的一轮会重新读取整段对话。

### 许可证

权重：[OpenMDW-1.1](https://openmdw.ai/license/1-1/)。已向 USPTO 提交的美国专利申请：No. 19/738,763（2026 年 7 月 13 日）。名称和专利授权见
[PATENTS.md](https://github.com/infosave2007/cmf/blob/master/PATENTS.md)。
