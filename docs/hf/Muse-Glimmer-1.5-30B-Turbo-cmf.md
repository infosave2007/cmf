---
license: apache-2.0
library_name: cortiq
base_model: meta-models/Muse-Glimmer-1.5-30B
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
  - cmf
  - cortiq
  - quantized
  - q4tp
  - q2tp
  - long-context
  - linear-attention
  - dflash
  - speculative-decoding
  - vision
  - cuda
language:
  - en
  - zh
  - ru
---

# Muse Glimmer 1.5 30B Turbo — CMF

![Downloads of this model](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Finfosave%2FMuse-Glimmer-1.5-30B-Turbo-cmf%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=downloads&color=ff9d00&logo=huggingface) [![Downloads of all our models](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Finfosave2007%2Fcmf%2Fbadges%2Fmodel-downloads.json&label=downloads%2C%20all%20our%20models)](https://huggingface.co/infosave) [![cortiq-core downloads](https://img.shields.io/crates/d/cortiq-core?label=cortiq-core%20downloads&color=2ea44f&logo=rust)](https://crates.io/crates/cortiq-core)

[Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), Meta's dense model for agents and coding, for
**long texts on an NVIDIA card**. The weights are those of
[Muse-Glimmer-1.5-30B-cmf](https://huggingface.co/infosave/Muse-Glimmer-1.5-30B-cmf); the file's header turns on our O(1) attention from
32 768 tokens, so an answer slows down far less as the text grows. At 124 286 tokens on an A100 the 4-bit file writes
**39.3 tok/s** against 31.4 of the plain one, 1.25 times faster.
One [CMF](https://github.com/infosave2007/cmf) file for `cortiq`, a Rust engine with no Python.

[English](#quick-start) · [Русский](#документация-на-русском) · [中文](#中文说明)

## Quick start

cortiq 0.9.79 or newer, built with CUDA:

```bash
cargo install --locked cortiq-cli --features cuda
hf download infosave/Muse-Glimmer-1.5-30B-Turbo-cmf muse-glimmer-1.5-30b-q4tp-turbo.cmf muse-glimmer-1.5-30b-q4tp-turbo.dflash.cmf --local-dir .
CMF_GPU=cuda cortiq run muse-glimmer-1.5-30b-q4tp-turbo.cmf --reasoning-effort low --max-tokens 1024 --prompt-file book.txt
```

The drafter (`.dflash.cmf`) is loaded when it lies beside the model. No setting is needed for a long text: the context is the model's own,
not 32 768 tokens. The model reasons before it answers; `--reasoning-effort` takes `low`, `medium`, `high` or `xhigh`.

## When to take which file

- **This one:** questions about a long text and a talk about it: a book, a log, a code base, from about 50 000 tokens.
- **[The plain one](https://huggingface.co/infosave/Muse-Glimmer-1.5-30B-cmf):** an overview where every figure counts ([why](#accuracy)), everything shorter, and a card
  with no memory to spare: there every turn past 32 768 tokens reads the conversation from its start with Turbo.
- Without CUDA (Vulkan, DX12, Metal, a processor) this file runs as the plain one.

## Server

An OpenAI-compatible HTTP API with a web interface on the same port:

```bash
CMF_GPU=cuda cortiq serve muse-glimmer-1.5-30b-q4tp-turbo.cmf --port 8080 --host 127.0.0.1
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "muse-glimmer-1.5-30b",
  "messages": [{"role": "user", "content": "Who signed the contract in the report below, and when?\n\n..."}],
  "max_tokens": 1024, "reasoning_effort": "low", "stream": true
}'
```

The Responses API for agents, functions included, is at `/v1/responses`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.responses.create(model="muse-glimmer-1.5-30b", input=open("book.txt").read() + "\n\nWho signs the last contract in the text, and when does it end?", max_output_tokens=2048)
print(r.output_text)
```

`GET /v1/models`, `GET /health`, `POST /v1/completions` are there too; `/` is the chat, `/settings` the settings.
`--host 127.0.0.1` keeps the server local: no API key is checked. More in [SERVER.md](https://github.com/infosave2007/cmf/blob/master/docs/SERVER.md).

## Performance

NVIDIA A100 (40 GB), CUDA, cortiq 0.9.79, `cortiq run`, greedy, with the drafter: a summary of 300 tokens after a text of that length.
The first token includes loading the model. The first two rows are below Turbo's threshold: both files answer them exactly.
Each figure is one answer, so it also moves with the share of drafts that hold (36–49 % here).

![Speed against the length of the text](https://huggingface.co/infosave/Muse-Glimmer-1.5-30B-Turbo-cmf/resolve/main/assets/speed_en.png)

`q4tp`

| text, tokens | first token, s (plain) | first token, s (Turbo) | tok/s (plain) | tok/s (**Turbo**) |
|---:|---:|---:|---:|---:|
| 10 092 | 10.1 | 10.2 | 58.8 | **58.6** |
| 29 201 | 21.0 | 21.1 | 54.8 | **54.2** |
| 66 544 | 50.9 | 52.6 | 40.8 | **46.6** |
| 124 286 | 118.8 | 121.8 | 31.4 | **39.3** |

`q2tp`

| text, tokens | first token, s (plain) | first token, s (Turbo) | tok/s (plain) | tok/s (**Turbo**) |
|---:|---:|---:|---:|---:|
| 10 092 | 9.3 | 9.3 | 48.9 | **49.2** |
| 29 201 | 20.4 | 20.4 | 52.2 | **52.5** |
| 66 544 | 50.6 | 52.1 | 37.1 | **47.1** |
| 124 286 | 119.0 | 121.8 | 31.3 | **43.3** |

`q8_2f`

| text, tokens | first token, s (plain) | first token, s (Turbo) | tok/s (plain) | tok/s (**Turbo**) |
|---:|---:|---:|---:|---:|
| 10 092 | 13.2 | 13.3 | 49.1 | **48.0** |
| 29 201 | 23.7 | 23.8 | 47.7 | **47.9** |
| 66 544 | 52.8 | 54.4 | 34.4 | **37.7** |
| 124 286 | 119.3 | 122.4 | 27.9 | **37.7** |

Card memory at its peak with Turbo, 10 092 to 124 286 tokens, GB: `q4tp` 18.1–21.8, `q2tp` 14.7–18.4, `q8_2f` 30.3–34.1.

## Accuracy

Eight facts hidden in a text of 400 000 characters (118 000 tokens), two such texts: each of the three Turbo files found all 16, as the plain `q4tp` did. Questions of two steps, whose halves stand far apart in 118 000 tokens (`q4tp`): 8 of 8.

**An overview of the whole text** covers all of it, but a figure out of a table can be wrong. Asked for a summary of 124 000 tokens of
documentation, each Turbo file named every part. The figures we checked were right with `q4tp`; `q2tp` mixed up one line of a table, `q8_2f` two scores of
seven and one comparison. The three plain files made no such slip. Where every figure of an overview counts, take the plain file.

Up to 32 768 tokens the file answers as the plain one does, whose accuracy is on
[its page](https://huggingface.co/infosave/Muse-Glimmer-1.5-30B-cmf#accuracy).

**How it works.** The text is read exactly. Then the 13 layers that look at the whole of it keep the last 1 800 rows, the first 4,
4 096 rows chosen by what the layers do with them (numbers, names, codes), a quarter of the text around the places the question looks at (24 576 rows at
most), and 32 landmarks for the rest. What neither the question nor that choice points to is known in outline
only. The other 39 layers have a window of 2 048 tokens by design. Patent application No. 19/738,763.

**The next question** does not read the text again: the card keeps its rows aside, up to 2 GB where that much is free, and chooses the
exact ones anew. Its first word comes after 2 s over 39 000 tokens and after 4.3 s over 118 000, where reading again takes 25 and 111; the plain file needs 0.4 s over 29 000. The host keeps the rows as well where it has the memory: 3 GB for 118 000 tokens.

## Files

| file | bytes | SHA-256 | what it is |
|---|---:|---|---|
| `muse-glimmer-1.5-30b-q4tp-turbo.cmf` | 15 812 595 817 | `9926d18ec81a55bf15efca800a90bfa86ffd0c8025c0d5b3615592b6a4bb22ac` | 4 bits; a 24 GB card |
| `muse-glimmer-1.5-30b-q2tp-turbo.cmf` | 12 357 013 609 | `38e9593ea735b8735c9e2276776a36f7177c75f840492695448d74beff548b7f` | gate and up projections in 2 bits, the rest in 4; a 16 GB card |
| `muse-glimmer-1.5-30b-q8_2f-turbo.cmf` | 27 902 234 729 | `4c4b414d490fc5470c126464a06bb032ccbe03e34e054354d2a416ebe9041fbf` | 8 bits; 40 GB |
| `muse-glimmer-1.5-30b-q4tp-turbo.dflash.cmf` | 1 759 813 632 | `93b3269c79c62f7cee4255a513b8b5840ca1e48b2690b9fb3a2414d367b18919` | the DFlash-2 drafter, beside the model of the same name |
| `muse-glimmer-1.5-30b-q2tp-turbo.dflash.cmf` | 1 759 813 632 | `9c1abb10b20e83af066e3227e5238af3ceba45cd5919aeffb144a130222c0c82` | the DFlash-2 drafter, beside the model of the same name |
| `muse-glimmer-1.5-30b-q8_2f-turbo.dflash.cmf` | 1 759 813 632 | `63a3165df33587e71de662f4cc92c02d23d69296c4661a8b2cbdc2139e9d25b7` | the DFlash-2 drafter, beside the model of the same name |
| `muse-glimmer-1.5-30b.vision.cmf` | 3 853 156 352 | `f33118cb3b40f9956d4ed35c1428a362da38847d613e76b06edce2cd587cec2c` | the vision encoder, beside any of them, for pictures |

Built from the plain file by one command, `cortiq far-turbo in.cmf out.cmf`
([more](https://github.com/infosave2007/cmf/blob/master/docs/QWEN38_TURBO.md#building-a-turbo-file)). `cortiq verify FILE` checks every tensor.

## License

The weights are Meta's, under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). CMF and `cortiq` are
[Apache 2.0](https://github.com/infosave2007/cmf).

## Документация на русском

[Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), плотная модель Meta для агентов и кода, — для **длинных
текстов на карте NVIDIA**. Веса те же, что в
[Muse-Glimmer-1.5-30B-cmf](https://huggingface.co/infosave/Muse-Glimmer-1.5-30B-cmf); заголовок файла включает наше внимание O(1) с
32 768 токенов, и с ростом текста ответ замедляется намного меньше. На 124 286 токенах на A100 4-битный файл пишет
**39,3 ток/с** против 31,4 у обычного, в 1,25 раза быстрее.

### Быстрый старт

Нужен cortiq 0.9.79 или новее, собранный с CUDA:

```bash
cargo install --locked cortiq-cli --features cuda
hf download infosave/Muse-Glimmer-1.5-30B-Turbo-cmf muse-glimmer-1.5-30b-q4tp-turbo.cmf muse-glimmer-1.5-30b-q4tp-turbo.dflash.cmf --local-dir .
CMF_GPU=cuda cortiq run muse-glimmer-1.5-30b-q4tp-turbo.cmf --reasoning-effort low --max-tokens 1024 --prompt-file book.txt
```

Черновая модель (`.dflash.cmf`) подключается сама, если лежит рядом. Для длинного текста ничего настраивать не нужно: контекст — от
самой модели, а не 32 768 токенов. Перед ответом модель рассуждает; `--reasoning-effort` принимает `low`, `medium`, `high`, `xhigh`.

### Какой файл брать

- **Этот:** вопросы о длинном тексте и разговор о нём: книга, журнал, код проекта, примерно от 50 000 токенов.
- **[Обычный](https://huggingface.co/infosave/Muse-Glimmer-1.5-30B-cmf):** обзор, в котором важна каждая цифра ([почему](#точность)), всё, что короче, и карта без запаса памяти: на ней каждый ход длиннее
  32 768 токенов читает с Turbo разговор с начала.
- Без CUDA (Vulkan, DX12, Metal, процессор) этот файл работает как обычный.

### Сервер

HTTP API, совместимый с OpenAI, и веб-интерфейс на том же порту:

```bash
CMF_GPU=cuda cortiq serve muse-glimmer-1.5-30b-q4tp-turbo.cmf --port 8080 --host 127.0.0.1
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "muse-glimmer-1.5-30b",
  "messages": [{"role": "user", "content": "Кто и когда подписал договор из отчёта ниже?\n\n..."}],
  "max_tokens": 1024, "reasoning_effort": "low", "stream": true
}'
```

Для агентов есть Responses API, с функциями, по адресу `/v1/responses`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.responses.create(model="muse-glimmer-1.5-30b", input=open("book.txt").read() + "\n\nWho signs the last contract in the text, and when does it end?", max_output_tokens=2048)
print(r.output_text)
```

Есть и `GET /v1/models`, `GET /health`, `POST /v1/completions`; `/` — чат, `/settings` — настройки. С `--host 127.0.0.1` сервер виден только
с этого компьютера: ключ API не проверяется. Подробнее в [SERVER.ru.md](https://github.com/infosave2007/cmf/blob/master/docs/SERVER.ru.md).

### Скорость

NVIDIA A100 (40 ГБ), CUDA, cortiq 0.9.79, `cortiq run`, жадный выбор, с черновой моделью: пересказ на 300 токенов после текста такой
длины. В первый токен входит загрузка модели. Первые две строки лежат ниже порога Turbo: на них оба файла отвечают точно.
Каждая цифра снята на одном ответе, поэтому на неё влияет и доля принятых черновиков (здесь 36–49 %).

![Скорость и длина текста](https://huggingface.co/infosave/Muse-Glimmer-1.5-30B-Turbo-cmf/resolve/main/assets/speed_ru.png)

`q4tp`

| текст, токенов | первый токен, с (обычный) | первый токен, с (Turbo) | ток/с (обычный) | ток/с (**Turbo**) |
|---:|---:|---:|---:|---:|
| 10 092 | 10,1 | 10,2 | 58,8 | **58,6** |
| 29 201 | 21,0 | 21,1 | 54,8 | **54,2** |
| 66 544 | 50,9 | 52,6 | 40,8 | **46,6** |
| 124 286 | 118,8 | 121,8 | 31,4 | **39,3** |

`q2tp`

| текст, токенов | первый токен, с (обычный) | первый токен, с (Turbo) | ток/с (обычный) | ток/с (**Turbo**) |
|---:|---:|---:|---:|---:|
| 10 092 | 9,3 | 9,3 | 48,9 | **49,2** |
| 29 201 | 20,4 | 20,4 | 52,2 | **52,5** |
| 66 544 | 50,6 | 52,1 | 37,1 | **47,1** |
| 124 286 | 119,0 | 121,8 | 31,3 | **43,3** |

`q8_2f`

| текст, токенов | первый токен, с (обычный) | первый токен, с (Turbo) | ток/с (обычный) | ток/с (**Turbo**) |
|---:|---:|---:|---:|---:|
| 10 092 | 13,2 | 13,3 | 49,1 | **48,0** |
| 29 201 | 23,7 | 23,8 | 47,7 | **47,9** |
| 66 544 | 52,8 | 54,4 | 34,4 | **37,7** |
| 124 286 | 119,3 | 122,4 | 27,9 | **37,7** |

Память карты на пике с Turbo, от 10 092 до 124 286 токенов, ГБ: `q4tp` 18,1–21,8, `q2tp` 14,7–18,4, `q8_2f` 30,3–34,1.

### Точность

Восемь фактов, спрятанных в тексте на 400 000 знаков (118 000 токенов), два таких текста: каждый из трёх файлов Turbo нашёл все 16, как и обычный `q4tp`. Вопросы в два шага, половины которых стоят далеко друг от друга в 118 000 токенов (`q4tp`): 8 из 8.

**Обзор всего текста** охватывает его целиком, но цифра из таблицы может оказаться неверной. Мы попросили пересказать 124 000 токенов документации, и каждый
файл Turbo назвал все части. У `q4tp` проверенные нами цифры верны, `q2tp` перепутал одну строку таблицы, `q8_2f` — два балла из семи и одно сравнение.
Три обычных файла таких ошибок не сделали. Если в обзоре важна каждая цифра, берите обычный файл.

До 32 768 токенов файл отвечает так же, как обычный; его точность — на
[его странице](https://huggingface.co/infosave/Muse-Glimmer-1.5-30B-cmf#точность).

**Как это устроено.** Текст читается точно. Затем 13 слоёв, которые смотрят на весь текст, оставляют последние 1 800 строк, первые 4, 4 096
строк, выбранных по тому, что с ними делают слои (числа, имена, коды), четверть текста вокруг мест,
на которые смотрит вопрос (не больше 24 576 строк), и 32 ориентира на остальное. То, на что не указали ни вопрос, ни этот выбор, известно лишь в общих чертах.
У других 39 слоёв окно в 2 048 токенов по замыслу модели. Заявка на патент № 19/738,763.

**Следующий вопрос** не перечитывает текст: карта держит его строки в стороне, до 2 ГБ, если столько свободно, и выбирает точные заново.
Первое слово появляется через 2 с после 39 000 токенов и через 4,3 с после 118 000, а чтение заново заняло бы 25 и 111 с; обычному файлу после 29 000 хватает 0,4 с. Если памяти достаточно, строки хранит и компьютер: 3 ГБ на 118 000 токенов.

### Файлы

| файл | байт | SHA-256 | что это |
|---|---:|---|---|
| `muse-glimmer-1.5-30b-q4tp-turbo.cmf` | 15 812 595 817 | `9926d18ec81a55bf15efca800a90bfa86ffd0c8025c0d5b3615592b6a4bb22ac` | 4 бита; карта 24 ГБ |
| `muse-glimmer-1.5-30b-q2tp-turbo.cmf` | 12 357 013 609 | `38e9593ea735b8735c9e2276776a36f7177c75f840492695448d74beff548b7f` | проекции gate и up в 2 битах, остальное в 4; карта 16 ГБ |
| `muse-glimmer-1.5-30b-q8_2f-turbo.cmf` | 27 902 234 729 | `4c4b414d490fc5470c126464a06bb032ccbe03e34e054354d2a416ebe9041fbf` | 8 бит; 40 ГБ |
| `muse-glimmer-1.5-30b-q4tp-turbo.dflash.cmf` | 1 759 813 632 | `93b3269c79c62f7cee4255a513b8b5840ca1e48b2690b9fb3a2414d367b18919` | черновая модель DFlash-2, рядом с моделью того же имени |
| `muse-glimmer-1.5-30b-q2tp-turbo.dflash.cmf` | 1 759 813 632 | `9c1abb10b20e83af066e3227e5238af3ceba45cd5919aeffb144a130222c0c82` | черновая модель DFlash-2, рядом с моделью того же имени |
| `muse-glimmer-1.5-30b-q8_2f-turbo.dflash.cmf` | 1 759 813 632 | `63a3165df33587e71de662f4cc92c02d23d69296c4661a8b2cbdc2139e9d25b7` | черновая модель DFlash-2, рядом с моделью того же имени |
| `muse-glimmer-1.5-30b.vision.cmf` | 3 853 156 352 | `f33118cb3b40f9956d4ed35c1428a362da38847d613e76b06edce2cd587cec2c` | кодировщик картинок, рядом с любой из них |

Файл собран из обычного одной командой, `cortiq far-turbo in.cmf out.cmf`
([подробнее](https://github.com/infosave2007/cmf/blob/master/docs/QWEN38_TURBO.ru.md#как-собрать-турбо-файл)). `cortiq verify FILE` проверяет каждый тензор.

## 中文说明

[Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) 是 Meta 面向智能体与编程的稠密模型。本仓库用于**在 NVIDIA 显卡上处理长文本**。权重与
[Muse-Glimmer-1.5-30B-cmf](https://huggingface.co/infosave/Muse-Glimmer-1.5-30B-cmf) 相同;文件头从 32 768 个词元起启用我们的 O(1) 注意力,文本变长时,回答变慢的幅度小得多。在 A100 上,文本为 124 286 个词元时,4 比特文件的速度为 **39.3 tok/s**,普通文件为 31.4,快 1.25 倍。

### 快速开始

需要带 CUDA 构建的 cortiq 0.9.79 或更新版本:

```bash
cargo install --locked cortiq-cli --features cuda
hf download infosave/Muse-Glimmer-1.5-30B-Turbo-cmf muse-glimmer-1.5-30b-q4tp-turbo.cmf muse-glimmer-1.5-30b-q4tp-turbo.dflash.cmf --local-dir .
CMF_GPU=cuda cortiq run muse-glimmer-1.5-30b-q4tp-turbo.cmf --reasoning-effort low --max-tokens 1024 --prompt-file book.txt
```

草稿模型(`.dflash.cmf`)与模型放在一起时会自动加载。长文本无需任何设置:上下文取模型自身的长度,而不是 32 768。模型在回答前会先推理;`--reasoning-effort` 可取 `low`、`medium`、`high`、`xhigh`。

### 选择哪个文件

- **本文件:**针对长文本的提问以及围绕它的对话:书籍、日志、代码库,约 50 000 个词元起。
- **[普通文件](https://huggingface.co/infosave/Muse-Glimmer-1.5-30B-cmf):**每个数字都很重要的全文概述([原因](#准确度))、较短的内容,以及显存没有富余的显卡:在这种显卡上使用 Turbo 时,超过 32 768 个词元后每一轮都会从头读取对话。
- 没有 CUDA 时(Vulkan、DX12、Metal、CPU),本文件按普通文件运行。

### 服务器

与 OpenAI 兼容的 HTTP API,同一端口提供网页界面:

```bash
CMF_GPU=cuda cortiq serve muse-glimmer-1.5-30b-q4tp-turbo.cmf --port 8080 --host 127.0.0.1
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "muse-glimmer-1.5-30b",
  "messages": [{"role": "user", "content": "下面的报告中,合同由谁签署、何时签署?\n\n..."}],
  "max_tokens": 1024, "reasoning_effort": "low", "stream": true
}'
```

面向智能体的 Responses API(含函数调用)位于 `/v1/responses`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.responses.create(model="muse-glimmer-1.5-30b", input=open("book.txt").read() + "\n\nWho signs the last contract in the text, and when does it end?", max_output_tokens=2048)
print(r.output_text)
```

另有 `GET /v1/models`、`GET /health`、`POST /v1/completions`;`/` 是聊天,`/settings` 是设置。`--host 127.0.0.1` 使服务器仅限本机访问:不检查 API 密钥。详见 [SERVER.zh.md](https://github.com/infosave2007/cmf/blob/master/docs/SERVER.zh.md)。

### 性能

NVIDIA A100(40 GB),CUDA,cortiq 0.9.79,`cortiq run`,贪心解码,带草稿模型:在相应长度的文本之后生成 300 个词元的摘要。首个词元时间包含模型加载。前两行低于 Turbo 的阈值:两个文件都精确回答。每个数字取自一次回答,因此也受草稿被接受的比例影响(此处为 36–49%)。

![速度与文本长度](https://huggingface.co/infosave/Muse-Glimmer-1.5-30B-Turbo-cmf/resolve/main/assets/speed_zh.png)

`q4tp`

| 文本,词元 | 首个词元,秒(普通) | 首个词元,秒(Turbo) | tok/s(普通) | tok/s(**Turbo**) |
|---:|---:|---:|---:|---:|
| 10 092 | 10.1 | 10.2 | 58.8 | **58.6** |
| 29 201 | 21.0 | 21.1 | 54.8 | **54.2** |
| 66 544 | 50.9 | 52.6 | 40.8 | **46.6** |
| 124 286 | 118.8 | 121.8 | 31.4 | **39.3** |

`q2tp`

| 文本,词元 | 首个词元,秒(普通) | 首个词元,秒(Turbo) | tok/s(普通) | tok/s(**Turbo**) |
|---:|---:|---:|---:|---:|
| 10 092 | 9.3 | 9.3 | 48.9 | **49.2** |
| 29 201 | 20.4 | 20.4 | 52.2 | **52.5** |
| 66 544 | 50.6 | 52.1 | 37.1 | **47.1** |
| 124 286 | 119.0 | 121.8 | 31.3 | **43.3** |

`q8_2f`

| 文本,词元 | 首个词元,秒(普通) | 首个词元,秒(Turbo) | tok/s(普通) | tok/s(**Turbo**) |
|---:|---:|---:|---:|---:|
| 10 092 | 13.2 | 13.3 | 49.1 | **48.0** |
| 29 201 | 23.7 | 23.8 | 47.7 | **47.9** |
| 66 544 | 52.8 | 54.4 | 34.4 | **37.7** |
| 124 286 | 119.3 | 122.4 | 27.9 | **37.7** |

Turbo 的显存峰值(10 092 至 124 286 个词元,GB):`q4tp` 18.1–21.8, `q2tp` 14.7–18.4, `q8_2f` 30.3–34.1。

### 准确度

在 400 000 个字符(118 000 个词元)的文本中藏入八个事实,共两篇:三个 Turbo 文件各自全部找到 16 个,普通 `q4tp` 文件也是如此。两步问题(两半信息在 118 000 个词元中相距很远,`q4tp`):8 个全对。

**对全文的概述**能覆盖整篇文本,但取自表格的数字可能出错。请各文件总结 124 000 个词元的文档时,每个 Turbo 文件都列出了所有部分。我们核对过的数字中,`q4tp` 全部正确;`q2tp` 弄混了表格中的一行,`q8_2f` 弄错了七个评分中的两个和一处比较。三个普通文件都没有出现这类错误。如果概述中的每个数字都很重要,请使用普通文件。

不超过 32 768 个词元时,回答与普通文件相同;其准确度见[普通文件的页面](https://huggingface.co/infosave/Muse-Glimmer-1.5-30B-cmf#准确度)。

**工作原理。**文本以精确方式读取。之后,13 个关注全文的层保留最后 1 800 行、最前 4 行、按层的实际使用选出的 4 096 行(数字、名称、代码)、问题所关注位置周围四分之一的文本(至多 24 576 行),其余由 32 个地标表示。问题和上述选择都没有指向的内容只保留大概。另外 39 层按模型设计只有 2 048 个词元的窗口。专利申请号 19/738,763。

**下一个问题**不会重新读取文本:显卡把它的行放在一旁(最多 2 GB,前提是有这么多空闲显存),并重新选择精确的行。39 000 个词元之后,首个词在 2 秒后出现,118 000 个之后为 4.3 秒,而重新读取分别需要 25 秒和 111 秒;普通文件在 29 000 个之后需要 0.4 秒。内存足够时,主机也保留这些行:118 000 个词元约 3 GB。

### 文件

| 文件 | 字节 | SHA-256 | 说明 |
|---|---:|---|---|
| `muse-glimmer-1.5-30b-q4tp-turbo.cmf` | 15 812 595 817 | `9926d18ec81a55bf15efca800a90bfa86ffd0c8025c0d5b3615592b6a4bb22ac` | 4 比特;24 GB 显卡 |
| `muse-glimmer-1.5-30b-q2tp-turbo.cmf` | 12 357 013 609 | `38e9593ea735b8735c9e2276776a36f7177c75f840492695448d74beff548b7f` | gate 与 up 投影 2 比特,其余 4 比特;16 GB 显卡 |
| `muse-glimmer-1.5-30b-q8_2f-turbo.cmf` | 27 902 234 729 | `4c4b414d490fc5470c126464a06bb032ccbe03e34e054354d2a416ebe9041fbf` | 8 比特;40 GB |
| `muse-glimmer-1.5-30b-q4tp-turbo.dflash.cmf` | 1 759 813 632 | `93b3269c79c62f7cee4255a513b8b5840ca1e48b2690b9fb3a2414d367b18919` | DFlash-2 草稿模型,与同名模型放在一起 |
| `muse-glimmer-1.5-30b-q2tp-turbo.dflash.cmf` | 1 759 813 632 | `9c1abb10b20e83af066e3227e5238af3ceba45cd5919aeffb144a130222c0c82` | DFlash-2 草稿模型,与同名模型放在一起 |
| `muse-glimmer-1.5-30b-q8_2f-turbo.dflash.cmf` | 1 759 813 632 | `63a3165df33587e71de662f4cc92c02d23d69296c4661a8b2cbdc2139e9d25b7` | DFlash-2 草稿模型,与同名模型放在一起 |
| `muse-glimmer-1.5-30b.vision.cmf` | 3 853 156 352 | `f33118cb3b40f9956d4ed35c1428a362da38847d613e76b06edce2cd587cec2c` | 视觉编码器,与任一模型放在一起,用于图片 |

由普通文件经一条命令生成:`cortiq far-turbo in.cmf out.cmf`([详情](https://github.com/infosave2007/cmf/blob/master/docs/QWEN38_TURBO.zh.md#构建-turbo-文件))。`cortiq verify FILE` 校验每个张量。
