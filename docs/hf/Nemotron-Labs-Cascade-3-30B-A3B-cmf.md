---
license: other
license_name: openmdw-1.1
license_link: https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B
library_name: cortiq
base_model: nvidia/Nemotron-Labs-Cascade-3-30B-A3B
base_model_relation: quantized
pipeline_tag: text-generation
tags:
  - cmf
  - cortiq
  - quantized
  - q4tp
  - q8_2f
  - nemotron
  - nemotron-h
  - mamba-2
  - mixture-of-experts
  - vulkan
  - metal
language:
  - en
  - zh
  - ru
---

# Nemotron-Labs Cascade 3 30B-A3B — CMF

![Downloads of this model](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Finfosave%2FNemotron-Labs-Cascade-3-30B-A3B-cmf%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=downloads&color=ff9d00&logo=huggingface) [![Downloads of all our models](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Finfosave2007%2Fcmf%2Fbadges%2Fmodel-downloads.json&label=downloads%2C%20all%20our%20models)](https://huggingface.co/infosave) [![cortiq-core downloads](https://img.shields.io/crates/d/cortiq-core?label=cortiq-core%20downloads&color=2ea44f&logo=rust)](https://crates.io/crates/cortiq-core)

[Nemotron-Labs Cascade 3 30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) is NVIDIA's hybrid
of Mamba-2, attention and a mixture of experts, built on
[Nemotron 3 Nano 30B-A3B Base](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16): 31.58B
parameters, about 3B of them active per token. It reasons before it answers unless asked not to. This repository holds
the model as single [CMF](https://github.com/infosave2007/cmf) files for `cortiq`, a Rust engine with no Python.

On a MacBook Air M4 with 24 GB the 4-bit file decodes at 31–32 tok/s on the GPU (23–25 on the processor), reading its
experts in place from the file; on an NVIDIA L4 over Vulkan a first check gives 50.5 tok/s.

[English](#quick-start) · [Русский](#документация-на-русском) · [中文](#中文说明)

## Quick start

```bash
cargo install --locked cortiq-cli
huggingface-cli download infosave/Nemotron-Labs-Cascade-3-30B-A3B-cmf nemotron-labs-cascade-3-30b-a3b-q4tp.cmf --local-dir .
cortiq run nemotron-labs-cascade-3-30b-a3b-q4tp.cmf --no-think \
  --prompt "Write a Python function merge_intervals(intervals) that merges overlapping intervals."
```

Use cortiq 0.9.60 or newer; prebuilt binaries are on the [releases page](https://github.com/infosave2007/cmf/releases).
The default build runs the model on the GPU through Vulkan, DX12 or Metal, and on the processor without one. The model
reasons first by default (a ChatML template); `--no-think` asks for a direct answer. Without it, raise `--max-tokens`.

On Apple silicon the GPU is picked by default when the file fits Metal's working set; the experts are read in place from
the file, with no copy. Each start builds the GPU frame once while the model loads, 5–15 s on the M4.

## Server

`cortiq serve` is an OpenAI-compatible HTTP API with a web interface on the same port.

```bash
cortiq serve nemotron-labs-cascade-3-30b-a3b-q4tp.cmf --port 8080 --host 127.0.0.1      # Vulkan, DX12, Metal
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "nemotron-labs-cascade-3-30b-a3b",
  "messages": [{"role": "user", "content": "Write a Python function that checks whether a string is a palindrome."}],
  "max_tokens": 512, "temperature": 0, "enable_thinking": false, "stream": true
}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.chat.completions.create(
    model="nemotron-labs-cascade-3-30b-a3b",
    messages=[{"role": "user", "content": "Explain what a bounded LRU cache is."}],
    max_tokens=2048,
)
print(r.choices[0].message.content)
```

### Agents: the Responses API

`http://127.0.0.1:8080/v1/responses` is OpenAI's API for agents: the model asks for your functions, and the server
remembers the steps. A complete agent with one function:

```python
import json
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")

def get_weather(city):
    return {"city": city, "temperature_c": -7, "sky": "snow"}

tools = [{
    "type": "function", "name": "get_weather", "description": "The weather in a city now.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}]
ask = dict(model="nemotron-labs-cascade-3-30b-a3b", tools=tools, max_output_tokens=2048)

r = client.responses.create(input="What should I wear in Kazan today? Look the weather up first.", **ask)
while calls := [item for item in r.output if item.type == "function_call"]:
    results = [{"type": "function_call_output", "call_id": c.call_id,
                "output": json.dumps(get_weather(**json.loads(c.arguments)))} for c in calls]
    r = client.responses.create(previous_response_id=r.id, input=results, **ask)
print(r.output_text)
```

It also streams and keeps a dialogue by its id (`conversation`). `tools` takes functions only, not OpenAI's hosted
tools. More in [SERVER.md](https://github.com/infosave2007/cmf/blob/master/docs/SERVER.md).

| address | what it does |
|---|---|
| `POST /v1/chat/completions` | a chat turn; `stream: true` sends the answer as it is decoded, `tools` lets the model call functions; the reasoning comes apart from the answer in `reasoning_content` |
| `POST /v1/responses` | the Responses API for agents: functions, streaming, `previous_response_id`, `conversation` |
| `POST /v1/completions` | the continuation of a `prompt` |
| `GET /v1/models` | the served model |
| `GET /health` | the server's state as JSON |
| `/`, `/test`, `/settings` | the web interface: chat, a speed test of the model on this computer, settings changed while it runs |

`enable_thinking: false` asks for a direct answer, as `--no-think` does; with thinking on, give the request a larger
`max_tokens`. The server holds one conversation and continues it from the tokens it has already read. `CMF_MAX_SEQ` is
the longest conversation a request may hold, 32 768 tokens by default. `--host 127.0.0.1` keeps the server local; the
default is every interface, and no API key is checked.

## Files

| file | bytes | SHA-256 | weights | use it when |
|---|---:|---|---|---|
| `nemotron-labs-cascade-3-30b-a3b-q4tp.cmf` | 17 563 822 646 | `828cf40dc6b5b20a874aab490d56d2c41151f27b78ad5dc3e302fe9c12183cc8` | routed experts in 4 bits (`q4tp`); every other matrix in 8 bits (`q8_2f`) | a Mac or a card with 24 GB |
| `nemotron-labs-cascade-3-30b-a3b-q8_2f.cmf` | 31 684 471 350 | `6925e0379e58946f54fb1b7915b87503748a5a4ec591975593512a77c1f69a3f` | every matrix in 8 bits (`q8_2f`) | the closest to the original, with more memory than a 24 GB Mac's GPU holds |

Every file carries the tokenizer and the chat template. `cortiq verify FILE` checks every tensor's hash.

## What the runtime executes

| property | Nemotron-Labs Cascade 3 30B-A3B |
|---|---|
| blocks | 52: 23 Mamba-2, 6 attention, 23 mixture of experts |
| attention | 32 query heads and 2 key/value heads of 128 (GQA), no rotary positions |
| mixture of experts | 128 routed experts, 6 per token; a sigmoid router with a selection bias; relu² experts; one shared expert |
| hidden size, vocabulary | 2 688; 131 072 tokens |
| parameters | 31.58B, about 3B active per token |
| chat | ChatML template; thinking on by default |

## Performance

### Metal · MacBook Air M4

Stand: MacBook Air M4 (24 GB of unified memory, 10-core GPU), fanless; `q4tp`, Metal through wgpu, greedy, thinking
off.

![q4tp on the M4](https://huggingface.co/infosave/Nemotron-Labs-Cascade-3-30B-A3B-cmf/resolve/main/assets/speed_metal_en.png)

| | GPU, Metal through wgpu | processor (`CMF_GPU=0`) |
|---|---:|---:|
| `cortiq run`: decode, tok/s | 31–32 | 23–25 |
| a 467-token prompt, one pass | 4.2 s | 5.6–6.4 s |
| `cortiq serve`, a 100-token prompt: first token; decode | 2.6 s; 26.3 tok/s | 2.8 s; 15.4 tok/s |
| `cortiq serve`, 1 100 tokens | 13.0 s; 24.2 tok/s | 14.1 s; 14.2 tok/s |
| `cortiq serve`, 4 400 tokens | 48.6 s; 21.2 tok/s | 53.6 s; 11.6 tok/s |

The GPU is picked by default when the file fits Metal's working set; the experts are read in place from the file, with
no copy. Each start builds the GPU frame once while the model loads, 5–15 s on the M4. `q8_2f` (31.7 GB) does not fit
a 24 GB Mac's GPU working set and runs on the processor there.

### Vulkan · NVIDIA L4

Stand: NVIDIA L4 (24 GB), Vulkan, Google Colab (12 vCPU, 52 GB of RAM).

A first check, `q4tp`, a short question: the whole 17.56 GB file on the card, 50.5 tok/s decode, and the answer "The
capital of Australia is Canberra."

## Limits

- Text only.
- `q8_2f` (31.7 GB) is larger than a 24 GB card or a 24 GB Mac's GPU working set. On a card the routed experts that do
  not fit are computed on the processor; on the Mac the whole model runs on the processor.
- Prompts up to 4 400 tokens were measured; the configured context is a field of the model, not a promise of quality
  or speed at that length.

## License

The weights are NVIDIA's, under the OpenMDW-1.1 license of the
[source repository](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B); this package derives from
`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`. CMF and `cortiq` are [Apache 2.0](https://github.com/infosave2007/cmf).

## Документация на русском

[Nemotron-Labs Cascade 3 30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) — гибрид NVIDIA из
Mamba-2, внимания и смеси экспертов на основе
[Nemotron 3 Nano 30B-A3B Base](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16): 31,58 млрд
параметров, из них около 3 млрд активны на каждом токене. Если не попросить иначе, модель рассуждает перед ответом.
Здесь она лежит в виде отдельных [CMF](https://github.com/infosave2007/cmf)-файлов для `cortiq`, движка на Rust без
Python.

На MacBook Air M4 с 24 ГБ 4-битный файл генерирует 31–32 ток/с на GPU (23–25 на процессоре) и читает экспертов прямо из
файла; на NVIDIA L4
через Vulkan первая проверка даёт 50,5 ток/с.

### Быстрый старт

```bash
cargo install --locked cortiq-cli
huggingface-cli download infosave/Nemotron-Labs-Cascade-3-30B-A3B-cmf nemotron-labs-cascade-3-30b-a3b-q4tp.cmf --local-dir .
cortiq run nemotron-labs-cascade-3-30b-a3b-q4tp.cmf --no-think \
  --prompt "Напиши на Python функцию merge_intervals(intervals), которая объединяет пересекающиеся интервалы."
```

Нужен cortiq 0.9.60 или новее; готовые сборки — на [странице релизов](https://github.com/infosave2007/cmf/releases).
Обычная сборка запускает модель на GPU через Vulkan, DX12 или Metal, а без GPU — на процессоре. По умолчанию модель
сначала рассуждает (шаблон ChatML); `--no-think` просит прямой ответ. Без него увеличьте `--max-tokens`.

На Apple silicon GPU выбирается сам, если файл помещается в рабочий набор Metal; эксперты читаются прямо из файла, без
копии. Каждый запуск один раз собирает кадр для GPU, пока грузится модель: 5–15 с на M4.

### Сервер

`cortiq serve` — это HTTP API, совместимый с OpenAI, и веб-интерфейс на том же порту.

```bash
cortiq serve nemotron-labs-cascade-3-30b-a3b-q4tp.cmf --port 8080 --host 127.0.0.1      # Vulkan, DX12, Metal
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "nemotron-labs-cascade-3-30b-a3b",
  "messages": [{"role": "user", "content": "Напиши на Python функцию, которая проверяет, является ли строка палиндромом."}],
  "max_tokens": 512, "temperature": 0, "enable_thinking": false, "stream": true
}'
```

Подойдёт любой клиент OpenAI с `base_url="http://127.0.0.1:8080/v1"` и любым ключом API.

#### Агенты: Responses API

`http://127.0.0.1:8080/v1/responses` — API OpenAI для агентов: модель просит вызвать ваши функции, а сервер помнит шаги.
Готовый агент с одной функцией:

```python
import json
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")

def get_weather(city):
    return {"city": city, "temperature_c": -7, "sky": "snow"}

tools = [{
    "type": "function", "name": "get_weather", "description": "The weather in a city now.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}]
ask = dict(model="nemotron-labs-cascade-3-30b-a3b", tools=tools, max_output_tokens=2048)

r = client.responses.create(input="What should I wear in Kazan today? Look the weather up first.", **ask)
while calls := [item for item in r.output if item.type == "function_call"]:
    results = [{"type": "function_call_output", "call_id": c.call_id,
                "output": json.dumps(get_weather(**json.loads(c.arguments)))} for c in calls]
    r = client.responses.create(previous_response_id=r.id, input=results, **ask)
print(r.output_text)
```

Есть поток и диалог на сервере под своим id (`conversation`). В `tools` можно передавать только функции, встроенных
инструментов OpenAI нет. Подробнее в [SERVER.ru.md](https://github.com/infosave2007/cmf/blob/master/docs/SERVER.ru.md).

| адрес | что делает |
|---|---|
| `POST /v1/chat/completions` | ход диалога; `stream: true` отдаёт ответ по мере генерации, `tools` разрешает модели вызывать функции; рассуждение приходит отдельно от ответа, в `reasoning_content` |
| `POST /v1/responses` | Responses API для агентов: функции, поток, `previous_response_id`, `conversation` |
| `POST /v1/completions` | продолжение `prompt` |
| `GET /v1/models` | обслуживаемая модель |
| `GET /health` | состояние сервера в JSON |
| `/`, `/test`, `/settings` | веб-интерфейс: чат, проверка скорости модели на этом компьютере, настройки, которые меняются на ходу |

`enable_thinking: false` просит прямой ответ, как `--no-think`; с рассуждением дайте запросу больший `max_tokens`. Сервер
ведёт один диалог и продолжает его с уже прочитанных токенов. `CMF_MAX_SEQ` — самый длинный диалог в одном запросе, по
умолчанию 32 768 токенов. `--host 127.0.0.1` оставляет сервер локальным; по умолчанию он слушает все интерфейсы и ключ
API не проверяет.

### Файлы

| файл | байт | веса | когда брать |
|---|---:|---|---|
| `nemotron-labs-cascade-3-30b-a3b-q4tp.cmf` | 17 563 822 646 | маршрутизируемые эксперты в 4 битах (`q4tp`); все остальные матрицы в 8 битах (`q8_2f`) | Mac или карта с 24 ГБ |
| `nemotron-labs-cascade-3-30b-a3b-q8_2f.cmf` | 31 684 471 350 | все матрицы в 8 битах (`q8_2f`) | ближе всего к оригиналу; нужно больше памяти, чем вмещает GPU Mac с 24 ГБ |

Контрольные суммы SHA-256 — в английской таблице. В каждом файле лежат токенизатор и шаблон чата. `cortiq verify ФАЙЛ`
проверяет хеш каждого тензора.

### Что исполняет движок

| свойство | Nemotron-Labs Cascade 3 30B-A3B |
|---|---|
| блоки | 52: 23 Mamba-2, 6 внимания, 23 смеси экспертов |
| внимание | 32 головы запросов и 2 головы ключей и значений по 128 (GQA), без поворота позиций |
| смесь экспертов | 128 маршрутизируемых экспертов, 6 на токен; сигмоидный маршрутизатор со смещением выбора; эксперты с relu²; один общий эксперт |
| ширина, словарь | 2 688; 131 072 токена |
| параметры | 31,58 млрд, около 3 млрд активных на токен |
| чат | шаблон ChatML; рассуждение включено по умолчанию |

### Скорость

#### Metal · MacBook Air M4

Стенд: MacBook Air M4 (24 ГБ общей памяти, GPU с 10 ядрами), без вентилятора; `q4tp`, Metal через wgpu, greedy, без
рассуждения.

![q4tp на M4](https://huggingface.co/infosave/Nemotron-Labs-Cascade-3-30B-A3B-cmf/resolve/main/assets/speed_metal_ru.png)

| | GPU, Metal через wgpu | процессор (`CMF_GPU=0`) |
|---|---:|---:|
| `cortiq run`: генерация, ток/с | 31–32 | 23–25 |
| промпт из 467 токенов, один проход | 4,2 с | 5,6–6,4 с |
| `cortiq serve`, промпт 100 токенов: первый токен; генерация | 2,6 с; 26,3 ток/с | 2,8 с; 15,4 ток/с |
| `cortiq serve`, 1 100 токенов | 13,0 с; 24,2 ток/с | 14,1 с; 14,2 ток/с |
| `cortiq serve`, 4 400 токенов | 48,6 с; 21,2 ток/с | 53,6 с; 11,6 ток/с |

GPU выбирается сам, если файл помещается в рабочий набор Metal; эксперты читаются прямо из файла, без копии. Каждый
запуск один раз собирает кадр для GPU, пока грузится модель: 5–15 с на M4. `q8_2f` (31,7 ГБ) в рабочий набор GPU Mac с 24 ГБ не помещается и
работает там на процессоре.

#### Vulkan · NVIDIA L4

Стенд: NVIDIA L4 (24 ГБ), Vulkan, Google Colab (12 vCPU, 52 ГБ ОЗУ).

Первая проверка, `q4tp`, короткий вопрос: весь файл 17,56 ГБ на карте, генерация 50,5 ток/с, ответ «The capital of Australia is Canberra.»

### Ограничения и лицензия

- Только текст.
- `q8_2f` (31,7 ГБ) больше карты с 24 ГБ и рабочего набора GPU Mac с 24 ГБ. На карте маршрутизируемые эксперты, которые
  не поместились, считаются на процессоре; на Mac вся модель работает на процессоре.
- Измерены промпты до 4 400 токенов; длина контекста в конфигурации — поле
  модели, а не обещание качества и скорости на такой длине.

Веса принадлежат NVIDIA, лицензия OpenMDW-1.1 — см.
[исходный репозиторий](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B); файлы получены из
`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`. CMF и `cortiq` — [Apache 2.0](https://github.com/infosave2007/cmf).

## 中文说明

[Nemotron-Labs Cascade 3 30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) 是 NVIDIA 将
Mamba-2、注意力与混合专家结合的混合模型，基于
[Nemotron 3 Nano 30B-A3B Base](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16)：315.8 亿参数，
每个 token 约 30 亿激活。除非另行要求，模型会先推理再回答。本仓库以独立的 [CMF](https://github.com/infosave2007/cmf)
文件提供该模型，由 `cortiq`（无需 Python 的 Rust 引擎）运行。

在 24 GB 的 MacBook Air M4 上，4 位文件在 GPU 上的生成速度为 31–32 tok/s（处理器上为 23–25），专家直接从文件读取；在 NVIDIA L4 上通过
Vulkan，首次检查为 50.5 tok/s。

### 快速开始

```bash
cargo install --locked cortiq-cli
huggingface-cli download infosave/Nemotron-Labs-Cascade-3-30B-A3B-cmf nemotron-labs-cascade-3-30b-a3b-q4tp.cmf --local-dir .
cortiq run nemotron-labs-cascade-3-30b-a3b-q4tp.cmf --no-think \
  --prompt "用 Python 写一个函数 merge_intervals(intervals)，合并重叠的区间。"
```

需要 cortiq 0.9.60 或更新版本；预编译程序见[发布页](https://github.com/infosave2007/cmf/releases)。默认构建通过 Vulkan、
DX12 或 Metal 在 GPU 上运行模型，没有 GPU 时在处理器上运行。模型默认先推理（ChatML 模板）；`--no-think` 要求直接回答。
不加该参数时，请调大 `--max-tokens`。

在 Apple silicon 上，文件能装入 Metal 工作集时默认使用 GPU；专家直接从文件读取，不做拷贝。每次启动在加载模型时构建一次 GPU
frame，M4 上需 5–15 秒。

### 服务器

`cortiq serve` 提供与 OpenAI 兼容的 HTTP API，同一端口上还有网页界面。

```bash
cortiq serve nemotron-labs-cascade-3-30b-a3b-q4tp.cmf --port 8080 --host 127.0.0.1      # Vulkan、DX12、Metal
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "nemotron-labs-cascade-3-30b-a3b",
  "messages": [{"role": "user", "content": "用 Python 写一个判断字符串是否为回文的函数。"}],
  "max_tokens": 512, "temperature": 0, "enable_thinking": false, "stream": true
}'
```

任何 OpenAI 客户端都可使用：`base_url="http://127.0.0.1:8080/v1"`，API 密钥任意。

#### 智能体：Responses API

`http://127.0.0.1:8080/v1/responses` 是 OpenAI 面向智能体的 API：模型请求调用你的函数，服务器记住每一步。带一个函数的完整智能体：

```python
import json
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")

def get_weather(city):
    return {"city": city, "temperature_c": -7, "sky": "snow"}

tools = [{
    "type": "function", "name": "get_weather", "description": "The weather in a city now.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}]
ask = dict(model="nemotron-labs-cascade-3-30b-a3b", tools=tools, max_output_tokens=2048)

r = client.responses.create(input="What should I wear in Kazan today? Look the weather up first.", **ask)
while calls := [item for item in r.output if item.type == "function_call"]:
    results = [{"type": "function_call_output", "call_id": c.call_id,
                "output": json.dumps(get_weather(**json.loads(c.arguments)))} for c in calls]
    r = client.responses.create(previous_response_id=r.id, input=results, **ask)
print(r.output_text)
```

同样支持流式输出和以 id 保存在服务器上的对话（`conversation`）。`tools` 只接受函数，不支持 OpenAI 的托管工具。
详见 [SERVER.zh.md](https://github.com/infosave2007/cmf/blob/master/docs/SERVER.zh.md)。

| 地址 | 作用 |
|---|---|
| `POST /v1/chat/completions` | 一轮对话；`stream: true` 边生成边返回，`tools` 允许模型调用函数；推理内容单独放在 `reasoning_content` |
| `POST /v1/responses` | 面向智能体的 Responses API：函数、流式输出、`previous_response_id`、`conversation` |
| `POST /v1/completions` | 续写 `prompt` |
| `GET /v1/models` | 当前提供的模型 |
| `GET /health` | 服务器状态（JSON） |
| `/`、`/test`、`/settings` | 网页界面：聊天、在本机测试模型速度、运行中修改设置 |

`enable_thinking: false` 要求直接回答，与 `--no-think` 相同；开启推理时请给请求更大的 `max_tokens`。服务器同时保持一个对话，
并从已读取的 token 继续。`CMF_MAX_SEQ` 是单次请求允许的最长对话，默认 32 768 个 token。`--host 127.0.0.1` 使服务器仅本机可用；
默认监听所有网络接口，且不校验 API 密钥。

### 文件

| 文件 | 字节 | 权重 | 适用场景 |
|---|---:|---|---|
| `nemotron-labs-cascade-3-30b-a3b-q4tp.cmf` | 17 563 822 646 | 路由专家为 4 位（`q4tp`）；其余所有矩阵为 8 位（`q8_2f`） | 24 GB 的 Mac 或显卡 |
| `nemotron-labs-cascade-3-30b-a3b-q8_2f.cmf` | 31 684 471 350 | 所有矩阵为 8 位（`q8_2f`） | 最接近原始模型；所需内存超过 24 GB Mac 的 GPU 可用容量 |

SHA-256 校验和见英文表格。每个文件都包含分词器和聊天模板。`cortiq verify 文件` 会校验每个张量的哈希。

### 运行时执行的结构

| 属性 | Nemotron-Labs Cascade 3 30B-A3B |
|---|---|
| 模块 | 52 个：23 个 Mamba-2，6 个注意力，23 个混合专家 |
| 注意力 | 32 个查询头，2 个键值头，每头 128 维（GQA），不使用旋转位置编码 |
| 混合专家 | 128 个路由专家，每个 token 选 6 个；sigmoid 路由器带选择偏置；专家使用 relu² 激活；一个共享专家 |
| 隐藏维度、词表 | 2 688；131 072 个 token |
| 参数 | 315.8 亿，每个 token 约 30 亿激活 |
| 对话 | ChatML 模板；默认开启推理 |

### 速度

#### Metal · MacBook Air M4

测试平台：MacBook Air M4（24 GB 统一内存，10 核 GPU），无风扇；`q4tp`，通过 wgpu 使用 Metal，贪心解码，关闭推理。

![M4 上的 q4tp](https://huggingface.co/infosave/Nemotron-Labs-Cascade-3-30B-A3B-cmf/resolve/main/assets/speed_metal_zh.png)

| | GPU，通过 wgpu 使用 Metal | 处理器（`CMF_GPU=0`） |
|---|---:|---:|
| `cortiq run`：生成，tok/s | 31–32 | 23–25 |
| 467 个 token 的提示词，一次处理 | 4.2 秒 | 5.6–6.4 秒 |
| `cortiq serve`，100 个 token 的提示词：首个 token；生成 | 2.6 秒；26.3 tok/s | 2.8 秒；15.4 tok/s |
| `cortiq serve`，1 100 个 token | 13.0 秒；24.2 tok/s | 14.1 秒；14.2 tok/s |
| `cortiq serve`，4 400 个 token | 48.6 秒；21.2 tok/s | 53.6 秒；11.6 tok/s |

文件能装入 Metal 工作集时默认使用 GPU；专家直接从文件读取，不做拷贝。每次启动在加载模型时构建一次 GPU frame，M4 上需 5–15 秒。`q8_2f`
（31.7 GB）装不进 24 GB Mac 的 GPU 工作集，在那里于处理器上运行。

#### Vulkan · NVIDIA L4

测试平台：NVIDIA L4（24 GB），Vulkan，Google Colab（12 个 vCPU，52 GB 内存）。

首次检查，`q4tp`，一个简短问题：整个 17.56 GB 文件放在显卡上，生成 50.5 tok/s，回答为 “The capital of Australia is Canberra.”

### 限制与许可

- 仅支持文本。
- `q8_2f`（31.7 GB）大于 24 GB 显卡，也大于 24 GB Mac 的 GPU 工作集。在显卡上，装不下的路由专家在处理器上计算；在 Mac 上，
  整个模型在处理器上运行。
- 实测提示词最长 4 400 个 token；配置中的上下文长度只是模型字段，不代表该长度下的质量或速度。

权重归 NVIDIA 所有，采用 OpenMDW-1.1 许可，见[源仓库](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B)；
本文件由 `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` 转换而来。CMF 与 `cortiq` 采用
[Apache 2.0](https://github.com/infosave2007/cmf) 许可。
