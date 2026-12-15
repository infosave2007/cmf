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
a Rust engine with no Python. The whole model runs on the GPU through CUDA or Vulkan; the experts the card cannot hold
come from RAM, then from the file.

Measured on one NVIDIA RTX PRO 6000 Blackwell (96 GB) with 176 GB RAM:

- **Decode:** 63.7 tok/s with CUDA on a 256-token coding answer (`code-q2tp`), 28.3 tok/s with Vulkan.
- **Coding:** 8 of 10 checked tasks solved (Python, Rust, SQL, JSON, a bug fix); perplexity on code 4.25.
- **Start:** 11 s from a file in the page cache. The 99.7 GB of experts lie on the card and in RAM, the hottest first
  by the routing profile beside the file.

[English](#which-file) · [Русский](#документация-на-русском) · [中文](#中文说明)

## Which file

| file | size | experts a layer | for | measured |
|---|---:|---|---|---|
| `dsv41-1214-code-q2tp.cmf` | 213.3 GB | 192 of 384, q2tp-v2 | **coding: take this one** | RTX PRO 6000: CUDA, Vulkan |
| `dsv41-1214-code-q4tp.cmf` | 211.6 GB | 128 of 384, q4tp | coding in English | RTX PRO 6000: CUDA, Vulkan; A100 |
| `dsv41-1214-q2tp.cmf` | 309.7 GB | all 384, q2tp-v2 | any task | not run |
| `dsv41-1214-q4tp.cmf` | 400.5 GB | all 384, q4tp | any task, the closest to the source | not run |

The `code` files keep the experts that a coding mix of prompts uses most (code 35 %, web pages 30 %, reasoning 15 %,
agent traces 10 %, general text 10 %), chosen layer by layer by the router's weight. The 192-expert cut keeps 87 % of
that weight on code and 73 % on general text, the 128-expert cut 74 % and 55 %: it slips on copied names and on
languages other than English. The full files hold every expert (290 GB in `q4tp`, 199 GB in `q2tp`); they were not run
on one stand, as no card and RAM here held them.

## Which backend

| backend | cards | needs | measured on |
|---|---|---|---|
| [CUDA](#cuda) | NVIDIA | the driver, `libnvrtc` and `libcublas` 12.x; cortiq built with `--features cuda` | RTX PRO 6000 Blackwell 96 GB; A100 40 GB |
| [Vulkan](#vulkan) | NVIDIA, AMD, Intel | a Vulkan driver; a plain `cargo install` or the release binaries | RTX PRO 6000 Blackwell 96 GB |

Both were measured on the same card and the same answer; there CUDA is the faster one.

## Download

```bash
hf download infosave/DeepSeek-V4.1-Flash-1214-cmf --include "dsv41-1214-code-q2tp.*" --local-dir .
sha256sum -c dsv41-1214-code-q2tp.cmf.sha256
```

This takes the file, its checksum and its `.profile`: how often the router picks each expert. cortiq puts the hottest
experts on the card first and the next ones in RAM; keep the profile beside the file.

## CUDA

### CUDA · Requirements

| | |
|---|---|
| card | NVIDIA. Measured: RTX PRO 6000 Blackwell (96 GB): the build takes 98.8 GB of it |
| system memory | 176 GB measured: a RAM tier of about 10 GB of experts, and the page cache of the file's Engram tables (104 GB), whose rows are read on the host |
| a smaller card | the experts that neither the card nor RAM holds are read from the file on every token: an A100 40 GB with 83 GB RAM ran `code-q4tp` at 1.3 tok/s |
| libraries | the driver's `libcuda`, `libnvrtc` and `libcublas` 12.x on the library path; the build needs no CUDA toolkit |
| cortiq | 0.9.46 or newer, built with `--features cuda` |
| disk | 214 GB for one coding file, NVMe: the first start reads all of it |

### CUDA · Install and run

```bash
cargo install --locked cortiq-cli --features cuda
cortiq gpu        # says whether the card and the libraries are there
CMF_GPU=cuda cortiq run dsv41-1214-code-q2tp.cmf --greedy --max-tokens 512 \
  --prompt "Write a Python function merge_intervals(intervals) that merges overlapping intervals."
```

The first start compiles the GPU kernels into `~/.cache/cortiq/cuda` and reads the file from the disk; see
[CUDA · Troubleshooting](#cuda-·-troubleshooting).

### CUDA · Speed

![CUDA: decode, start, perplexity and tasks of both coding files](assets/cuda_en.png)

| | `code-q2tp` | `code-q4tp` |
|---|---:|---:|
| decode, a 256-token coding answer (`cortiq run`), tok/s | 63.7 | 60.7 |
| start, the file in the page cache, s | 10.9 | 9.3 |
| decode through `cortiq serve`, ten short tasks, tok/s | 15.7–51.2 | 17–52 |
| perplexity, wiki.test.raw / code | 12.96 / 4.25 | 22.95 / 5.06 |
| tasks solved of 10 | 8 | 6 |

Greedy, one request at a time.

### CUDA · Settings

| setting | meaning |
|---|---|
| `CMF_DSV41_PROFILE=<path>` | another routing profile; by default `<file>.profile` beside the model, without one every layer gets an even share |
| `CMF_DSV41_SPEC=N`, `auto`, `0` | DSpark drafts: N a call, or as many as the timed rounds pick. Off by default on a card that cannot hold every expert: there `auto` gave 52.8 tok/s against 63.7 without |
| `CMF_DSV41_CTX=N` | positions the caches on the card hold; else `CMF_MAX_SEQ`, 32 768 by default |
| `CMF_GPU_VRAM_MB=N` | a limit on card memory; the experts past it go to RAM |
| `CMF_DSV41_PIN=0` | every slot a cache of the last picks instead of pinned experts: much slower, for comparison only |

### CUDA · Troubleshooting

The build says where everything went:

```
deepseek_v41 on CUDA: the drafter left out, its 7.7 GB hold experts instead (CMF_DSV41_SPEC=N or auto loads it)
deepseek_v41 on CUDA: 99.7 GB of experts through 7296 card slots of 13.0 MB (95.2 GB), 6896 of them pinned (hottest first by the routing profile); host memory tier of 813 experts
deepseek_v41 on CUDA: 40 layers of 192 experts, 98.8 GB on the card, 0.13 GB of caches for 32768 positions, prompt calls of 512 rows, built in 10.9 s
```

- **The first start after a boot is slow.** The file goes from the disk into the page cache: on the stand the first
  token came after 511 s, at 10.5 tok/s; the next start took 11 s and decoded at 63.7 tok/s.
- **No "(hottest first by the routing profile)" in the second line:** the `.profile` is not beside the file.
- **`CMF_GPU=cuda` runs on the CPU:** a library is missing; `cortiq gpu` names it.
- **Far slower on a smaller card:** experts are read from the file. Add RAM, or take `code-q4tp`, whose 96.7 GB of
  experts are the fewest.

## Vulkan

### Vulkan · Requirements

| | |
|---|---|
| card | a Vulkan driver. Measured only on the RTX PRO 6000 Blackwell (96 GB) |
| headless Linux | `libvulkan1 libglvnd0 libegl1 libgl1 libglx0` and `XDG_RUNTIME_DIR=/tmp` |
| cortiq | 0.9.46 or newer: a plain `cargo install --locked cortiq-cli` or the release binaries |

### Vulkan · Run

```bash
cargo install --locked cortiq-cli
CMF_GPU=wgpu WGPU_BACKEND=vulkan cortiq run dsv41-1214-code-q2tp.cmf --greedy --max-tokens 512 \
  --prompt "Write a Python function merge_intervals(intervals) that merges overlapping intervals."
```

### Vulkan · Speed

![Vulkan: decode of both coding files, two runs](assets/vulkan_en.png)

| decode, a 256-token coding answer, tok/s | first run | second run |
|---|---:|---:|
| `code-q2tp` | 22.2 | 28.3 |
| `code-q4tp` | 30.2 | 38.2 |

## Server

`cortiq serve` is an OpenAI-compatible HTTP API with a web interface on the same port.

```bash
CMF_GPU=cuda cortiq serve dsv41-1214-code-q2tp.cmf --port 8080 --host 127.0.0.1
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "deepseek-v4.1-flash",
  "messages": [{"role": "user", "content": "Write a Python function that checks whether a string is a palindrome."}],
  "max_tokens": 512, "temperature": 0, "stream": true
}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.chat.completions.create(
    model="deepseek-v4.1-flash",
    messages=[{"role": "user", "content": "Explain what a bounded LRU cache is."}],
    extra_body={"enable_thinking": True},
)
print(r.choices[0].message.content)
```

| address | what it does |
|---|---|
| `POST /v1/chat/completions` | a chat turn; `stream: true` sends the answer as it is decoded; `enable_thinking: true` turns on the model's reasoning |
| `POST /v1/completions` | the continuation of a `prompt` |
| `GET /v1/models` | the served model |
| `GET /health` | the server's state as JSON |
| `/`, `/test`, `/settings` | the web interface: chat, a speed test of the model on this computer, settings changed while it runs |

`--host 127.0.0.1` keeps the server local; the default is every interface, and no API key is checked. DeepSeek
recommends temperature 1.0 and top-p 1.0 for sampled answers.

## Accuracy

| perplexity, 8 windows of 512 tokens | wiki.test.raw | code |
|---|---:|---:|
| `code-q2tp` | 12.96 | 4.25 |
| `code-q4tp` | 22.95 | 5.06 |

![code-q2tp: ten tasks through the server](assets/tasks_en.png)

| task, through `cortiq serve`, greedy | `code-q2tp` | `code-q4tp` |
|---|---|---|
| LRU cache with TTL, Python | solved | not solved |
| bug fix, Python | solved | solved |
| merge intervals, Rust | solved | solved |
| task order with cycles, Python | solved | solved |
| SQL query, SQLite | solved | not solved |
| text to JSON | solved | solved |
| arithmetic in a sentence | solved | not solved |
| an answer in Russian | solved | solved, with slips |
| ISO 8601 durations, Python | not solved | not solved |
| Snake game, one HTML file | 6 000 tokens were not enough | solved |

An answer counts as solved when its code runs and passes the task's checks.

## Files

| file | size | sha256 |
|---|---:|---|
| `dsv41-1214-code-q2tp.cmf` | 213 320 663 449 | `20d8f64706faed566631af45a1338dddcafebe8de15dce938454213be282de2a` |
| `dsv41-1214-code-q4tp.cmf` | 211 642 143 129 | `eab22d6480273a3797715baf3160e3986d71e038add392a8950ca2cf623c5cab` |
| `dsv41-1214-q2tp.cmf` | 309 661 090 201 | `afa09184845d75dfa352ff0f2e83ef0470d37253138d7010d0202d156da7b71b` |
| `dsv41-1214-q4tp.cmf` | 400 493 986 201 | `df515f5945d8e24d19e5e1891d0b60f356782d4c9c0cde5b09157b49bca2e7c2` |

Attention, routers, the shared expert and the head are q4tp in every file. The routed experts are q4tp, or q2tp-v2
(GPTQ: gate and up 2-bit, down 4-bit). The Engram tables (layers 1 and 14) hold E2M1 nibbles under DeepSeek's E8M0
scales: 104 GB instead of 203, a row's cosine to the source 0.994.

## License

MIT, as the original weights. CMF and cortiq: [infosave2007/cmf](https://github.com/infosave2007/cmf).

## Документация на русском

DeepSeek-V4.1-Flash-1214 в одном файле CMF для `cortiq` (Rust, без Python). Вся модель идёт на GPU через CUDA или
Vulkan; эксперты, которые не помещаются в карту, берутся из RAM, затем из файла.

Замеры на одной NVIDIA RTX PRO 6000 Blackwell (96 ГБ) и 176 ГБ RAM:

- **Генерация:** 63,7 ток/с через CUDA на ответе с кодом в 256 токенов (`code-q2tp`), 28,3 ток/с через Vulkan.
- **Код:** решено 8 из 10 проверенных задач (Python, Rust, SQL, JSON, исправление ошибки); перплексия на коде 4,25.
- **Старт:** 11 с, если файл в кэше страниц. 99,7 ГБ экспертов лежат на карте и в RAM, самые горячие первыми по
  профилю маршрутизации рядом с файлом.

### Какой файл

| файл | размер | экспертов на слой | для чего | замерен |
|---|---:|---|---|---|
| `dsv41-1214-code-q2tp.cmf` | 213,3 ГБ | 192 из 384, q2tp-v2 | **код: берите этот** | RTX PRO 6000: CUDA, Vulkan |
| `dsv41-1214-code-q4tp.cmf` | 211,6 ГБ | 128 из 384, q4tp | код на английском | RTX PRO 6000: CUDA, Vulkan; A100 |
| `dsv41-1214-q2tp.cmf` | 309,7 ГБ | все 384, q2tp-v2 | любые задачи | не запускался |
| `dsv41-1214-q4tp.cmf` | 400,5 ГБ | все 384, q4tp | любые задачи, ближе всех к исходнику | не запускался |

Файлы `code` хранят экспертов, которых чаще всего выбирает смесь промптов для кода (код 35 %, веб-страницы 30 %,
рассуждения 15 %, агентные трассы 10 %, общий текст 10 %), по весу роутера в каждом слое. Урезка на 192 эксперта
сохраняет 87 % этого веса на коде и 73 % на общем тексте, на 128 — 74 % и 55 %: она путает скопированные имена и
ошибается в языках, кроме английского. Полные файлы хранят всех экспертов (290 ГБ в `q4tp`, 199 ГБ в `q2tp`); на
одном стенде они не запускались: ни одна карта с RAM здесь их не вмещала.

### Какой бэкенд

| бэкенд | карты | что нужно | где замерен |
|---|---|---|---|
| CUDA | NVIDIA | драйвер, `libnvrtc` и `libcublas` 12.x; cortiq, собранный с `--features cuda` | RTX PRO 6000 Blackwell 96 ГБ; A100 40 ГБ |
| Vulkan | NVIDIA, AMD, Intel | драйвер Vulkan; обычный `cargo install` или готовые сборки | RTX PRO 6000 Blackwell 96 ГБ |

Оба замерены на одной карте и одном ответе; на ней быстрее CUDA.

### Скачать

```bash
hf download infosave/DeepSeek-V4.1-Flash-1214-cmf --include "dsv41-1214-code-q2tp.*" --local-dir .
sha256sum -c dsv41-1214-code-q2tp.cmf.sha256
```

Скачаются файл, его контрольная сумма и `.profile` — как часто роутер выбирает каждого эксперта. cortiq ставит самых
горячих на карту, следующих в RAM; держите профиль рядом с файлом.

### CUDA · Требования

| | |
|---|---|
| карта | NVIDIA. Замерено: RTX PRO 6000 Blackwell (96 ГБ), сборка занимает 98,8 ГБ |
| память хоста | замерено со 176 ГБ: ярус RAM — около 10 ГБ экспертов, и кэш страниц таблиц Engram из файла (104 ГБ), их строки читаются на хосте |
| карта меньше | эксперты, которых нет ни на карте, ни в RAM, читаются из файла на каждом токене: A100 40 ГБ и 83 ГБ RAM дали на `code-q4tp` 1,3 ток/с |
| библиотеки | `libcuda` драйвера, `libnvrtc` и `libcublas` 12.x в пути библиотек; для сборки CUDA Toolkit не нужен |
| cortiq | 0.9.46 или новее, собранный с `--features cuda` |
| диск | 214 ГБ на один файл для кода, NVMe: первый старт читает его целиком |

### CUDA · Установка и запуск

```bash
cargo install --locked cortiq-cli --features cuda
cortiq gpu        # видны ли карта и библиотеки
CMF_GPU=cuda cortiq run dsv41-1214-code-q2tp.cmf --greedy --max-tokens 512 \
  --prompt "Write a Python function merge_intervals(intervals) that merges overlapping intervals."
```

Первый старт компилирует ядра GPU в `~/.cache/cortiq/cuda` и читает файл с диска.

### CUDA · Скорость

![CUDA: генерация, старт, перплексия и задачи обоих файлов для кода](assets/cuda_ru.png)

| | `code-q2tp` | `code-q4tp` |
|---|---:|---:|
| генерация, ответ с кодом в 256 токенов (`cortiq run`), ток/с | 63,7 | 60,7 |
| старт, файл в кэше страниц, с | 10,9 | 9,3 |
| генерация через `cortiq serve`, десять коротких задач, ток/с | 15,7–51,2 | 17–52 |
| перплексия, wiki.test.raw / код | 12,96 / 4,25 | 22,95 / 5,06 |
| решено задач из 10 | 8 | 6 |

Greedy, один запрос за раз.

### CUDA · Настройки

| настройка | что делает |
|---|---|
| `CMF_DSV41_PROFILE=<путь>` | другой профиль маршрутизации; по умолчанию `<файл>.profile` рядом с моделью, без него каждый слой получает равную долю |
| `CMF_DSV41_SPEC=N`, `auto`, `0` | черновики DSpark: N на вызов или столько, сколько выберут замеры раундов. На карте, которая не вмещает всех экспертов, выключены по умолчанию: там `auto` дал 52,8 ток/с против 63,7 без них |
| `CMF_DSV41_CTX=N` | на сколько позиций рассчитаны кэши на карте; иначе `CMF_MAX_SEQ`, по умолчанию 32 768 |
| `CMF_GPU_VRAM_MB=N` | предел памяти карты; эксперты сверх него уходят в RAM |
| `CMF_DSV41_PIN=0` | все слоты — кэш последних выборов вместо закреплённых экспертов: намного медленнее, только для сравнения |

### CUDA · Если что-то не так

Сборка пишет, что куда легло (строки выше, в английской части).

- **Первый старт после загрузки машины медленный.** Файл идёт с диска в кэш страниц: на стенде первый токен пришёл
  через 511 с, генерация 10,5 ток/с; следующий старт — 11 с и 63,7 ток/с.
- **Во второй строке нет «(hottest first by the routing profile)»:** рядом с файлом нет `.profile`.
- **`CMF_GPU=cuda` идёт на CPU:** не хватает библиотеки; `cortiq gpu` её назовёт.
- **На карте меньше намного медленнее:** эксперты читаются из файла. Добавьте RAM или возьмите `code-q4tp`: у него
  экспертов меньше всего, 96,7 ГБ.

### Vulkan · Требования и запуск

| | |
|---|---|
| карта | драйвер Vulkan. Замерено только на RTX PRO 6000 Blackwell (96 ГБ) |
| Linux без экрана | `libvulkan1 libglvnd0 libegl1 libgl1 libglx0` и `XDG_RUNTIME_DIR=/tmp` |
| cortiq | 0.9.46 или новее: обычный `cargo install --locked cortiq-cli` или готовые сборки |

```bash
cargo install --locked cortiq-cli
CMF_GPU=wgpu WGPU_BACKEND=vulkan cortiq run dsv41-1214-code-q2tp.cmf --greedy --max-tokens 512 \
  --prompt "Write a Python function merge_intervals(intervals) that merges overlapping intervals."
```

### Vulkan · Скорость

![Vulkan: генерация обоих файлов для кода, два запуска](assets/vulkan_ru.png)

| генерация, ответ с кодом в 256 токенов, ток/с | первый запуск | второй запуск |
|---|---:|---:|
| `code-q2tp` | 22,2 | 28,3 |
| `code-q4tp` | 30,2 | 38,2 |

### Сервер

`cortiq serve` — HTTP API, совместимый с OpenAI, и веб-интерфейс на том же порту.

```bash
CMF_GPU=cuda cortiq serve dsv41-1214-code-q2tp.cmf --port 8080 --host 127.0.0.1
```

Запросы — как в английской части: `POST /v1/chat/completions` (`stream: true` — ответ по мере генерации,
`enable_thinking: true` — с рассуждением), `POST /v1/completions`, `GET /v1/models`, `GET /health`. Веб-интерфейс:
`/` (чат), `/test` (замер скорости модели на этом компьютере), `/settings` (настройки на ходу). `--host 127.0.0.1`
оставляет сервер локальным; ключ API не проверяется. DeepSeek советует temperature 1.0 и top-p 1.0.

### Точность

| перплексия, 8 окон по 512 токенов | wiki.test.raw | код |
|---|---:|---:|
| `code-q2tp` | 12,96 | 4,25 |
| `code-q4tp` | 22,95 | 5,06 |

![code-q2tp: десять задач через сервер](assets/tasks_ru.png)

| задача, через `cortiq serve`, greedy | `code-q2tp` | `code-q4tp` |
|---|---|---|
| LRU-кэш с TTL, Python | решена | не решена |
| исправить ошибку, Python | решена | решена |
| слить интервалы, Rust | решена | решена |
| порядок задач и циклы, Python | решена | решена |
| SQL-запрос, SQLite | решена | не решена |
| текст в JSON | решена | решена |
| арифметика в одной фразе | решена | не решена |
| ответ на русском | решена | решена, с ошибками в тексте |
| длительности ISO 8601, Python | не решена | не решена |
| игра «Змейка», один файл HTML | не хватило 6 000 токенов | решена |

Задача решена, если код ответа запускается и проходит проверки задачи.

### Файлы

Размеры и sha256 — в таблице «Files» выше. Внимание, роутеры, общий эксперт и голова во всех файлах в q4tp;
маршрутизируемые эксперты — q4tp или q2tp-v2 (GPTQ: gate и up 2 бита, down 4 бита). Таблицы Engram (слои 1 и 14) —
полубайты E2M1 под масштабами E8M0 DeepSeek: 104 ГБ вместо 203, косинус строки к исходной 0,994.

Лицензия MIT, как у исходных весов.

## 中文说明

DeepSeek-V4.1-Flash-1214 的单文件 CMF 版本，供 `cortiq`（Rust 引擎，无需 Python）使用。整个模型通过 CUDA 或
Vulkan 在 GPU 上运行；显卡放不下的专家先从内存读取，再从文件读取。

在一张 NVIDIA RTX PRO 6000 Blackwell（96 GB）+ 176 GB 内存上测得：

- 生成：CUDA 下 256 token 的代码回答 63.7 tok/s（`code-q2tp`），Vulkan 下 28.3 tok/s。
- 编程：10 个检验任务解决 8 个（Python、Rust、SQL、JSON、修复错误）；代码困惑度 4.25。
- 启动：文件在页缓存中时 11 秒。99.7 GB 的专家按文件旁的路由画像从最热的开始放在显卡和内存中。

### 选择文件

| 文件 | 大小 | 每层专家 | 用途 | 测试情况 |
|---|---:|---|---|---|
| `dsv41-1214-code-q2tp.cmf` | 213.3 GB | 384 个中的 192 个，q2tp-v2 | **编程：选这个** | RTX PRO 6000：CUDA、Vulkan |
| `dsv41-1214-code-q4tp.cmf` | 211.6 GB | 384 个中的 128 个，q4tp | 英文编程 | RTX PRO 6000：CUDA、Vulkan；A100 |
| `dsv41-1214-q2tp.cmf` | 309.7 GB | 全部 384 个，q2tp-v2 | 任意任务 | 未运行 |
| `dsv41-1214-q4tp.cmf` | 400.5 GB | 全部 384 个，q4tp | 任意任务，最接近原模型 | 未运行 |

`code` 文件按每层路由权重保留编程提示混合（代码 35%、网页 30%、推理 15%、智能体轨迹 10%、通用文本 10%）最常用的
专家。192 专家裁剪保留代码上 87% 的路由权重、通用文本上 73%；128 专家裁剪为 74% 和 55%，会写错复制的名称，
英语以外的语言也会出错。完整文件保留全部专家（`q4tp` 290 GB，`q2tp` 199 GB）；这里没有能放下它们的显卡加内存，
因此未在单个平台上运行。

### 选择后端

| 后端 | 显卡 | 需要 | 测试平台 |
|---|---|---|---|
| CUDA | NVIDIA | 驱动、`libnvrtc` 和 `libcublas` 12.x；用 `--features cuda` 构建的 cortiq | RTX PRO 6000 Blackwell 96 GB；A100 40 GB |
| Vulkan | NVIDIA、AMD、Intel | Vulkan 驱动；普通 `cargo install` 或发布的二进制文件 | RTX PRO 6000 Blackwell 96 GB |

两者在同一张显卡、同一个回答上测得；在这张卡上 CUDA 更快。

### 下载

```bash
hf download infosave/DeepSeek-V4.1-Flash-1214-cmf --include "dsv41-1214-code-q2tp.*" --local-dir .
sha256sum -c dsv41-1214-code-q2tp.cmf.sha256
```

会下载文件、校验和以及 `.profile`（路由选择各专家的频率）。cortiq 先把最热的专家放到显卡，其次放到内存；请把画像
与文件放在一起。

### CUDA · 要求

| | |
|---|---|
| 显卡 | NVIDIA。实测：RTX PRO 6000 Blackwell（96 GB），构建占用 98.8 GB |
| 主机内存 | 实测 176 GB：约 10 GB 专家的内存层，以及文件中 Engram 表（104 GB）的页缓存，其行在主机上读取 |
| 更小的显卡 | 显卡和内存都放不下的专家每个 token 都从文件读取：A100 40 GB + 83 GB 内存运行 `code-q4tp` 为 1.3 tok/s |
| 库 | 驱动的 `libcuda`、`libnvrtc` 与 `libcublas` 12.x 在库路径中；构建不需要 CUDA Toolkit |
| cortiq | 0.9.46 或更新版本，用 `--features cuda` 构建 |
| 磁盘 | 一个编程文件 214 GB，NVMe：首次启动会完整读取它 |

### CUDA · 安装与运行

```bash
cargo install --locked cortiq-cli --features cuda
cortiq gpu        # 检查显卡和库是否可用
CMF_GPU=cuda cortiq run dsv41-1214-code-q2tp.cmf --greedy --max-tokens 512 \
  --prompt "Write a Python function merge_intervals(intervals) that merges overlapping intervals."
```

首次启动会把 GPU 内核编译到 `~/.cache/cortiq/cuda`，并从磁盘读取文件。

### CUDA · 速度

![CUDA：两个编程文件的生成、启动、困惑度和任务](assets/cuda_zh.png)

| | `code-q2tp` | `code-q4tp` |
|---|---:|---:|
| 生成，256 token 代码回答（`cortiq run`），tok/s | 63.7 | 60.7 |
| 启动，文件在页缓存中，秒 | 10.9 | 9.3 |
| 通过 `cortiq serve` 生成，十个短任务，tok/s | 15.7–51.2 | 17–52 |
| 困惑度，wiki.test.raw / 代码 | 12.96 / 4.25 | 22.95 / 5.06 |
| 10 个任务中解决 | 8 | 6 |

贪心解码，一次一个请求。

### CUDA · 设置

| 设置 | 作用 |
|---|---|
| `CMF_DSV41_PROFILE=<路径>` | 另一个路由画像；默认为模型旁的 `<文件>.profile`，没有时每层平均分配 |
| `CMF_DSV41_SPEC=N`、`auto`、`0` | DSpark 草稿：每次调用 N 个，或按轮次计时选择。显卡放不下全部专家时默认关闭：那里 `auto` 为 52.8 tok/s，不用为 63.7 |
| `CMF_DSV41_CTX=N` | 显卡上缓存的位置数；否则用 `CMF_MAX_SEQ`，默认 32 768 |
| `CMF_GPU_VRAM_MB=N` | 显存上限；超出的专家放到内存 |
| `CMF_DSV41_PIN=0` | 所有槽位作为最近所选专家的缓存，而不固定专家：慢得多，仅供对比 |

### CUDA · 故障排查

构建日志写明各部分放在哪里（见上方英文部分）。

- 开机后首次启动很慢：文件从磁盘读入页缓存。测试平台上首个 token 在 511 秒后出现，生成 10.5 tok/s；下一次启动
  11 秒，生成 63.7 tok/s。
- 第二行没有 "(hottest first by the routing profile)"：文件旁没有 `.profile`。
- `CMF_GPU=cuda` 在 CPU 上运行：缺少某个库，`cortiq gpu` 会指出是哪个。
- 在更小的显卡上慢很多：专家从文件读取。增加内存，或选择专家最少（96.7 GB）的 `code-q4tp`。

### Vulkan · 要求与运行

| | |
|---|---|
| 显卡 | Vulkan 驱动。仅在 RTX PRO 6000 Blackwell（96 GB）上测试 |
| 无显示器的 Linux | `libvulkan1 libglvnd0 libegl1 libgl1 libglx0` 和 `XDG_RUNTIME_DIR=/tmp` |
| cortiq | 0.9.46 或更新版本：普通 `cargo install --locked cortiq-cli` 或发布的二进制文件 |

```bash
cargo install --locked cortiq-cli
CMF_GPU=wgpu WGPU_BACKEND=vulkan cortiq run dsv41-1214-code-q2tp.cmf --greedy --max-tokens 512 \
  --prompt "Write a Python function merge_intervals(intervals) that merges overlapping intervals."
```

### Vulkan · 速度

![Vulkan：两个编程文件的生成，两次运行](assets/vulkan_zh.png)

| 生成，256 token 代码回答，tok/s | 第一次运行 | 第二次运行 |
|---|---:|---:|
| `code-q2tp` | 22.2 | 28.3 |
| `code-q4tp` | 30.2 | 38.2 |

### 服务器

`cortiq serve` 提供兼容 OpenAI 的 HTTP API，并在同一端口提供网页界面。

```bash
CMF_GPU=cuda cortiq serve dsv41-1214-code-q2tp.cmf --port 8080 --host 127.0.0.1
```

请求方式见上方英文部分：`POST /v1/chat/completions`（`stream: true` 边生成边返回，`enable_thinking: true`
开启推理）、`POST /v1/completions`、`GET /v1/models`、`GET /health`。网页界面：`/`（聊天）、`/test`（在本机测速）、
`/settings`（运行中修改设置）。`--host 127.0.0.1` 只在本机开放；不检查 API 密钥。DeepSeek 建议 temperature 1.0、
top-p 1.0。

### 准确度

| 困惑度，8 个 512 token 窗口 | wiki.test.raw | 代码 |
|---|---:|---:|
| `code-q2tp` | 12.96 | 4.25 |
| `code-q4tp` | 22.95 | 5.06 |

![code-q2tp：通过服务器的十个任务](assets/tasks_zh.png)

| 任务，通过 `cortiq serve`，贪心 | `code-q2tp` | `code-q4tp` |
|---|---|---|
| 带 TTL 的 LRU 缓存，Python | 已解决 | 未解决 |
| 修复错误，Python | 已解决 | 已解决 |
| 合并区间，Rust | 已解决 | 已解决 |
| 任务顺序与环，Python | 已解决 | 已解决 |
| SQL 查询，SQLite | 已解决 | 未解决 |
| 文本转 JSON | 已解决 | 已解决 |
| 一句话里的算术 | 已解决 | 未解决 |
| 用俄语回答 | 已解决 | 已解决，文本有错误 |
| ISO 8601 时长，Python | 未解决 | 未解决 |
| 贪吃蛇游戏，单个 HTML 文件 | 6 000 个 token 不够 | 已解决 |

回答中的代码能运行并通过任务检查，才算解决。

### 文件

大小和 sha256 见上方英文 "Files" 表。所有文件中注意力、路由器、共享专家和输出头均为 q4tp；路由专家为 q4tp 或
q2tp-v2（GPTQ：gate 和 up 2 位，down 4 位）。Engram 表（第 1 和 14 层）为 DeepSeek E8M0 比例下的 E2M1 半字节：
104 GB（原为 203 GB），每行与源的余弦相似度 0.994。

许可证：MIT，与原始权重相同。
