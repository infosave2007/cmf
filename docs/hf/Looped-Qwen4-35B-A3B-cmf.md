---
license: mit
library_name: cortiq
base_model:
  - sliderforthewin/Looped-Qwen4-35B-A3B
  - Qwen/Qwen4-35B-A3B
base_model_relation: adapter
pipeline_tag: text-generation
tags:
  - cmf
  - cortiq
  - looped-transformer
  - recurrent-depth
  - qwen4
  - moe
  - cuda
  - vulkan
language:
  - en
  - ru
  - zh
---

# Looped-Qwen4-35B-A3B — CMF

[Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) is a recurrent-depth adapter
for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): the model's middle sixteen layers run twice (or
three times) for every token, and a small trained module carries the state of one pass into the next. The model's
own weights are untouched. This repository holds the adapter as a 54 MB `.loop.cmf` file for `cortiq`, a Rust
inference engine with no Python and no ML framework. The file goes beside a Qwen4-35B-A3B
[CMF file](https://huggingface.co/infosave/Qwen4-35B-A3B-cmf), and `--loops 2` turns it on.

Measured on an NVIDIA L4 (24 GB) with the `q4tp` file:

- **Likelihood:** on 156 reasoning traces the model wrote itself (GSM8K and HumanEvalFix tasks, 73 939 tokens) a
  second pass lowers the negative log-likelihood per token by 5.9 %, from 0.272 to 0.256, on 155 of the 156 texts:
  by 16.6 % on the GSM8K traces and by 4.5 % on the HumanEvalFix ones. The adapter's PyTorch code on the original
  bf16 weights gives 5.7 % on the same texts.
- **CUDA:** with two passes `cortiq serve` decodes at 62–85 tok/s and reads a 5 288-token prompt in 3.7 s; one pass
  on the same card decodes at 80–110 tok/s and reads it in 2.6 s. Both take 21.3 GB of the card.
- **Vulkan, the same card:** two passes decode at 43–53 tok/s and read the 5 288-token prompt in
  12.0 s; one pass decodes at 52–74 tok/s and reads it in 8.4 s.
- **Not measured here:** scores on task benchmarks. The adapter's authors report theirs on
  [their page](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B).

[English](#quick-start) · [Русский](#документация-на-русском) · [中文](#中文说明)

## Quick start

An NVIDIA card through CUDA:

```bash
cargo install cortiq-cli --features cuda
hf download infosave/Qwen4-35B-A3B-cmf qwen4-35b-a3b-q4tp.cmf qwen4-35b-a3b-q4tp.mtp.cmf --local-dir .
hf download infosave/Looped-Qwen4-35B-A3B-cmf qwen4-35b-a3b-q4tp.loop.cmf qwen4-35b-a3b-q4tp.loop.cmf.sha256 --local-dir .
sha256sum -c qwen4-35b-a3b-q4tp.loop.cmf.sha256   # macOS: shasum -a 256 -c qwen4-35b-a3b-q4tp.loop.cmf.sha256
CMF_GPU=cuda cortiq run qwen4-35b-a3b-q4tp.cmf --loops 2 --max-tokens 2048 \
  --prompt "A train leaves at 9:40 and arrives at 13:05, with two stops of 12 minutes. How long was it moving?"
```

Vulkan, DX12 or Metal (a build without CUDA):

```bash
cargo install cortiq-cli
cortiq run qwen4-35b-a3b-q4tp.cmf --loops 2 --max-tokens 2048 --prompt "..."
```

Use cortiq 0.9.32 or newer. The adapter is found by its name: `<model>.loop.cmf` beside `<model>.cmf`.
`--loops 2` is the setting measured here; `--loops 3` is the depth the adapter was trained at, with the same
likelihood as two passes and a quarter less decode speed, and it is what runs without the flag; `--loops 1` is the
plain model. The gain was measured on reasoning, so leave the model's thinking on (it is by default).

## Server

```bash
CMF_GPU=cuda cortiq serve qwen4-35b-a3b-q4tp.cmf --loops 2 --port 8080 --host 127.0.0.1   # CUDA
cortiq serve qwen4-35b-a3b-q4tp.cmf --loops 2 --port 8080 --host 127.0.0.1                # Vulkan, DX12, Metal
```

The OpenAI-compatible API, its endpoints and options are those of the
[Qwen4-35B-A3B page](https://huggingface.co/infosave/Qwen4-35B-A3B-cmf#server); the pass count is fixed when the
server starts.

## Files

| file | bytes | SHA-256 | goes beside |
|---|---:|---|---|
| `qwen4-35b-a3b-q4tp.loop.cmf` | 54 415 360 | `9837957384c597e933699f05edf7a20d6a9bb1a7ef8ed1f2206cba702a6acd2c` | `qwen4-35b-a3b-q4tp.cmf`, the file measured here |
| `qwen4-35b-a3b-q8_2f.loop.cmf` | 54 415 360 | the same | `qwen4-35b-a3b-q8_2f.cmf` (not measured: it does not fit this card) |
| `qwen4-35b-a3b-q2tp.loop.cmf` | 54 415 360 | the same | `qwen4-35b-a3b-q2tp.cmf`: a second pass lowers its loss by 1.4 % only |

The three are one file under three names: the adapter's tensors are kept in f32 whatever the model's quantization.
It was written by `cortiq convert --loop-sidecar` from `ckpt_best.safetensors` (SHA-256 `ba5ee7d8…e20f`) of
revision [`7b08957d`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/tree/7b08957d6bf36562a825e3c248285c37f6c361b6).

## What the runtime executes

| property | with the adapter |
|---|---|
| schedule | layers 0–11 once, layers 12–27 once per pass, layers 28–39 once, for every token |
| entry | before layer 12 of a second or third pass: the state that entered the first pass, moved towards the previous pass's exit and corrected through a rank-128 projection of both |
| mixers | before layers 15, 19, 23 and 27 of those passes: a rank-128 projection of the previous pass's exit added to the state |
| layer weights | the model's own in every pass (the published checkpoint's LoRA factors are zero) |
| state | each pass keeps its own attention cache and DeltaNet state, as the adapter was trained (`--kv-cache per_loop`); `--kv-cache last_loop` keeps one set |
| draft head | the model's `.mtp.cmf`; a looped pass verifies its drafts |

## Accuracy

The `q4tp` model answered 59 GSM8K problems and 97 HumanEvalFix tasks with its reasoning on (temperature 0.6,
top-p 0.95, top-k 20). `cortiq loglik` then scored every token of each reply, reasoning and answer, given the
prompt, at one, two and three passes: the loss of the model on text it produced without the loop.

![Negative log-likelihood by pass count](https://huggingface.co/infosave/Looped-Qwen4-35B-A3B-cmf/resolve/main/assets/loop_nll_cuda_en.png)

| texts | tokens | 1 pass | 2 passes | 3 passes | PyTorch, bf16: 1 → 2 passes |
|---|---:|---:|---:|---:|---|
| GSM8K reasoning, 59 | 12 393 | 0.186 | 0.155 (−16.6 %) | 0.155 (−16.6 %) | 0.205 → 0.171 (−16.9 %) |
| HumanEvalFix reasoning, 97 | 61 546 | 0.290 | 0.277 (−4.5 %) | 0.277 (−4.5 %) | 0.313 → 0.300 (−4.2 %) |
| all 156 | 73 939 | 0.272 | 0.256 (−5.9 %) | 0.256 (−5.9 %) | 0.295 → 0.278 (−5.7 %) |

The last column is the adapter's own PyTorch code on the original bf16 weights, scoring the same token ids. The
gain of two passes is 0.016 nats a token (95 % interval 0.014–0.018 over texts). It is not a sharper distribution:
the temperature that suits the reference best is 1.0 at every pass count. A third pass adds nothing on these texts.
With the `q2tp` file the second pass lowers the loss by 1.4 % (0.427 → 0.421, 119 of 156 texts): the adapter was
trained on unquantized states.

A lower loss on reasoning text is not a benchmark score: whether more tasks are solved was not measured here.

## Performance

### CUDA · NVIDIA L4

`cortiq serve` with one slot, the `q4tp` file and its draft head; the client asked for a function after N tokens
of Rust code as context, 256 tokens, greedy, without reasoning, and timed the first token and the decode rate of
the streamed answer. Two runs; the table gives their mean and the text their range. One pass is the plain model on
the same card and build.

![One pass and two on CUDA](https://huggingface.co/infosave/Looped-Qwen4-35B-A3B-cmf/resolve/main/assets/loop_serve_cuda_en.png)

| prompt, tokens | 117 | 1 467 | 5 288 | 17 232 |
|---|---:|---:|---:|---:|
| 2 passes: first token, s | 0.18 | 1.03 | 3.71 | 13.8 |
| 1 pass: first token, s | 0.13 | 0.74 | 2.64 | 9.8 |
| 2 passes: decode, tok/s | 84 | 78 | 68 | 63 |
| 1 pass: decode, tok/s | 109 | 103 | 89 | 81 |

Peak card memory is 21.3 GB at either pass count. Keep the `.mtp.cmf` beside the model: without the draft head two
passes decode at 34–43 tok/s. In `cortiq run` (160 tokens after an 898-token prompt) two passes decode at
70.9 tok/s and three at 51.8.

### Vulkan · NVIDIA L4

Stand: the same L4, `CMF_GPU=1` (wgpu over Vulkan), the same task and client. On Vulkan `q4tp`'s experts do
not all stay on this card, so the prompt is streamed layer by layer, at two passes as at one.

![One pass and two on Vulkan](https://huggingface.co/infosave/Looped-Qwen4-35B-A3B-cmf/resolve/main/assets/loop_serve_vulkan_en.png)

| prompt, tokens | 117 | 1 467 | 5 288 | 17 232 |
|---|---:|---:|---:|---:|
| 2 passes: first token, s | 0.69 | 3.23 | 12.0 | 41.9 |
| 1 pass: first token, s | 0.49 | 2.23 | 8.36 | 29.1 |
| 2 passes: decode, tok/s | 51 | 47 | 46 | 45 |
| 1 pass: decode, tok/s | 70 | 60 | 56 | 63 |

Peak card memory is 21.7 GB at two passes and 21.1 GB at one. Without the draft head two passes decode at
29–30 tok/s.

## Limits

- The pass count is one number for a run: the same for every token.
- The authors' optional LoopCD decoding is not implemented.
- The passes run on a CUDA card or on a wgpu card (Vulkan, Metal, DX12). `--kv-cache last_loop` on a wgpu card and a
  stack cut over several cards through the looped layers run on the CPU path.
- Everything on the [Qwen4-35B-A3B page](https://huggingface.co/infosave/Qwen4-35B-A3B-cmf#limits) applies.

## License

The adapter is its authors', under [MIT](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B); the model's
weights are Qwen's, under [Apache-2.0](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE). CMF and
`cortiq` are [Apache-2.0](https://github.com/infosave2007/cmf).

## Документация на русском

[Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) — адаптер рекуррентной глубины
для [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): средние шестнадцать слоёв модели проходят каждый
токен дважды (или трижды), а небольшой обученный модуль переносит состояние одного прохода в следующий. Веса самой
модели не тронуты. Здесь адаптер в виде файла `.loop.cmf` на 54 МБ для `cortiq` — движка на Rust без Python и
ML-фреймворков. Файл кладётся рядом с [CMF-файлом Qwen4-35B-A3B](https://huggingface.co/infosave/Qwen4-35B-A3B-cmf),
включает его `--loops 2`.

Измерено на NVIDIA L4 (24 ГБ) с файлом `q4tp`:

- **Правдоподобие:** на 156 рассуждениях, которые модель написала сама (задачи GSM8K и HumanEvalFix, 73 939
  токенов), второй проход снижает отрицательное лог-правдоподобие на токен на 5,9 %, с 0,272 до 0,256, на 155
  текстах из 156: на 16,6 % на рассуждениях GSM8K и на 4,5 % на HumanEvalFix. PyTorch-код авторов адаптера на
  исходных весах bf16 даёт на тех же текстах 5,7 %.
- **CUDA:** с двумя проходами `cortiq serve` генерирует 62–85 ток/с и читает промпт из 5 288 токенов за 3,7 с;
  один проход на той же карте — 80–110 ток/с и 2,6 с. Оба занимают 21,3 ГБ карты.
- **Vulkan, та же карта:** с двумя проходами генерация 43–53 ток/с, промпт из 5 288 токенов читается за
  12,0 с; один проход — 52–74 ток/с и 8,4 с.
- **Не измерено:** баллы на задачных бенчмарках. Свои авторы адаптера приводят на
  [своей странице](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B).

### Быстрый старт

Карта NVIDIA через CUDA:

```bash
cargo install cortiq-cli --features cuda
hf download infosave/Qwen4-35B-A3B-cmf qwen4-35b-a3b-q4tp.cmf qwen4-35b-a3b-q4tp.mtp.cmf --local-dir .
hf download infosave/Looped-Qwen4-35B-A3B-cmf qwen4-35b-a3b-q4tp.loop.cmf qwen4-35b-a3b-q4tp.loop.cmf.sha256 --local-dir .
sha256sum -c qwen4-35b-a3b-q4tp.loop.cmf.sha256   # macOS: shasum -a 256 -c qwen4-35b-a3b-q4tp.loop.cmf.sha256
CMF_GPU=cuda cortiq run qwen4-35b-a3b-q4tp.cmf --loops 2 --max-tokens 2048 \
  --prompt "Поезд выехал в 9:40 и прибыл в 13:05, сделав две остановки по 12 минут. Сколько времени он был в движении?"
```

Vulkan, DX12 или Metal (сборка без CUDA):

```bash
cargo install cortiq-cli
cortiq run qwen4-35b-a3b-q4tp.cmf --loops 2 --max-tokens 2048 --prompt "..."
```

Нужен cortiq 0.9.32 или новее. Адаптер находится по имени: `<модель>.loop.cmf` рядом с `<модель>.cmf`.
`--loops 2` — режим, измеренный здесь; `--loops 3` — глубина, на которой адаптер обучали: правдоподобие то же, что
у двух проходов, генерация на четверть медленнее, и именно она включается без флага; `--loops 1` — обычная модель.
Выигрыш измерен на рассуждениях, поэтому оставьте режим размышления включённым (он включён по умолчанию).

### Сервер

```bash
CMF_GPU=cuda cortiq serve qwen4-35b-a3b-q4tp.cmf --loops 2 --port 8080 --host 127.0.0.1   # CUDA
cortiq serve qwen4-35b-a3b-q4tp.cmf --loops 2 --port 8080 --host 127.0.0.1                # Vulkan, DX12, Metal
```

OpenAI-совместимый API, его адреса и параметры — как на
[странице Qwen4-35B-A3B](https://huggingface.co/infosave/Qwen4-35B-A3B-cmf#сервер); число проходов задаётся при
запуске сервера.

### Файлы

| файл | байт | SHA-256 | кладётся рядом с |
|---|---:|---|---|
| `qwen4-35b-a3b-q4tp.loop.cmf` | 54 415 360 | `9837957384c597e933699f05edf7a20d6a9bb1a7ef8ed1f2206cba702a6acd2c` | `qwen4-35b-a3b-q4tp.cmf` — файл, измеренный здесь |
| `qwen4-35b-a3b-q8_2f.loop.cmf` | 54 415 360 | тот же | `qwen4-35b-a3b-q8_2f.cmf` (не измерен: не помещается на эту карту) |
| `qwen4-35b-a3b-q2tp.loop.cmf` | 54 415 360 | тот же | `qwen4-35b-a3b-q2tp.cmf`: второй проход снижает его потери лишь на 1,4 % |

Это один файл под тремя именами: тензоры адаптера хранятся в f32 при любой квантизации модели. Он записан
командой `cortiq convert --loop-sidecar` из `ckpt_best.safetensors` (SHA-256 `ba5ee7d8…e20f`) ревизии
[`7b08957d`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/tree/7b08957d6bf36562a825e3c248285c37f6c361b6).

### Что исполняет движок

| свойство | с адаптером |
|---|---|
| расписание | слои 0–11 один раз, слои 12–27 по разу на проход, слои 28–39 один раз — для каждого токена |
| вход | перед слоем 12 второго и третьего прохода: состояние, с которым начинался первый проход, сдвинутое к выходу предыдущего прохода и поправленное проекцией ранга 128 от обоих |
| миксеры | перед слоями 15, 19, 23 и 27 этих проходов: к состоянию добавляется проекция ранга 128 от выхода предыдущего прохода |
| веса слоёв | собственные веса модели в каждом проходе (LoRA-множители опубликованного чекпойнта нулевые) |
| состояние | у каждого прохода свой кэш внимания и своё состояние DeltaNet, как при обучении адаптера (`--kv-cache per_loop`); `--kv-cache last_loop` держит один набор |
| голова-черновик | `.mtp.cmf` модели; её черновики проверяет проход с циклом |

### Точность

Модель `q4tp` ответила на 59 задач GSM8K и 97 задач HumanEvalFix с включённым размышлением (температура 0,6,
top-p 0,95, top-k 20). Затем `cortiq loglik` оценил каждый токен каждого ответа — рассуждение и итог — при данном
промпте с одним, двумя и тремя проходами: потери модели на тексте, который она написала без цикла.

![Отрицательное лог-правдоподобие по числу проходов](https://huggingface.co/infosave/Looped-Qwen4-35B-A3B-cmf/resolve/main/assets/loop_nll_cuda_ru.png)

| тексты | токенов | 1 проход | 2 прохода | 3 прохода | PyTorch, bf16: 1 → 2 прохода |
|---|---:|---:|---:|---:|---|
| рассуждения GSM8K, 59 | 12 393 | 0,186 | 0,155 (−16,6 %) | 0,155 (−16,6 %) | 0,205 → 0,171 (−16,9 %) |
| рассуждения HumanEvalFix, 97 | 61 546 | 0,290 | 0,277 (−4,5 %) | 0,277 (−4,5 %) | 0,313 → 0,300 (−4,2 %) |
| все 156 | 73 939 | 0,272 | 0,256 (−5,9 %) | 0,256 (−5,9 %) | 0,295 → 0,278 (−5,7 %) |

Последний столбец — PyTorch-код авторов адаптера на исходных весах bf16 на тех же id токенов. Выигрыш двух
проходов — 0,016 ната на токен (95 %-й интервал по текстам 0,014–0,018). Это не обострение распределения: лучшая
температура для эталона равна 1,0 при любом числе проходов. Третий проход на этих текстах ничего не добавляет.
С файлом `q2tp` второй проход снижает потери на 1,4 % (0,427 → 0,421, 119 текстов из 156): адаптер обучали на
неквантованных состояниях.

Меньшие потери на тексте рассуждений — не балл бенчмарка: решается ли больше задач, здесь не измерялось.

### Скорость

#### CUDA · NVIDIA L4

`cortiq serve` с одним слотом, файл `q4tp` с головой-черновиком; клиент просил написать функцию после N токенов
кода на Rust, 256 токенов, greedy, без размышления, и замерял первый токен и скорость потока ответа. Два прогона;
в таблице их среднее, в тексте — диапазон. Один проход — обычная модель на той же карте и той же сборке.

![Один проход и два на CUDA](https://huggingface.co/infosave/Looped-Qwen4-35B-A3B-cmf/resolve/main/assets/loop_serve_cuda_ru.png)

| промпт, токенов | 117 | 1 467 | 5 288 | 17 232 |
|---|---:|---:|---:|---:|
| 2 прохода: первый токен, с | 0,18 | 1,03 | 3,71 | 13,8 |
| 1 проход: первый токен, с | 0,13 | 0,74 | 2,64 | 9,8 |
| 2 прохода: генерация, ток/с | 84 | 78 | 68 | 63 |
| 1 проход: генерация, ток/с | 109 | 103 | 89 | 81 |

Пик памяти карты — 21,3 ГБ при любом числе проходов. Держите `.mtp.cmf` рядом с моделью: без головы-черновика два
прохода генерируют 34–43 ток/с. В `cortiq run` (160 токенов после промпта из 898) два прохода дают 70,9 ток/с,
три — 51,8.

#### Vulkan · NVIDIA L4

Стенд: та же L4, `CMF_GPU=1` (wgpu поверх Vulkan), та же задача и тот же клиент. Под Vulkan эксперты `q4tp`
не помещаются на эту карту целиком, поэтому промпт читается потоком слой за слоем — и при двух проходах, и при одном.

![Один проход и два на Vulkan](https://huggingface.co/infosave/Looped-Qwen4-35B-A3B-cmf/resolve/main/assets/loop_serve_vulkan_ru.png)

| промпт, токенов | 117 | 1 467 | 5 288 | 17 232 |
|---|---:|---:|---:|---:|
| 2 прохода: первый токен, с | 0,69 | 3,23 | 12,0 | 41,9 |
| 1 проход: первый токен, с | 0,49 | 2,23 | 8,36 | 29,1 |
| 2 прохода: генерация, ток/с | 51 | 47 | 46 | 45 |
| 1 проход: генерация, ток/с | 70 | 60 | 56 | 63 |

Пик памяти карты — 21,7 ГБ при двух проходах и 21,1 ГБ при одном. Без головы-черновика два прохода генерируют
29–30 ток/с.

### Ограничения и лицензия

- Число проходов — одно на запуск: одинаковое для каждого токена.
- Необязательное декодирование LoopCD авторов не реализовано.
- Проходы исполняет карта CUDA или карта wgpu (Vulkan, Metal, DX12). `--kv-cache last_loop` на карте wgpu и стек,
  разрезанный по нескольким картам внутри зацикленных слоёв, исполняются на CPU.
- Действует всё, что сказано на [странице Qwen4-35B-A3B](https://huggingface.co/infosave/Qwen4-35B-A3B-cmf).

Адаптер принадлежит его авторам, лицензия [MIT](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B); веса
модели — Qwen, [Apache-2.0](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE). CMF и `cortiq` —
[Apache-2.0](https://github.com/infosave2007/cmf).

## 中文说明

[Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) 是
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 的循环深度适配器：模型中间的十六层对每个 token 走两遍
（或三遍），一个小的训练模块把上一遍的状态带入下一遍。模型本身的权重不变。本仓库把该适配器做成 54 MB 的
`.loop.cmf` 文件，供 `cortiq` 使用——一个不依赖 Python 和机器学习框架的 Rust 推理引擎。把它放在
[Qwen4-35B-A3B 的 CMF 文件](https://huggingface.co/infosave/Qwen4-35B-A3B-cmf)旁边，用 `--loops 2` 开启。

在 NVIDIA L4（24 GB）上用 `q4tp` 文件测得：

- **似然：** 在模型自己写出的 156 段推理文本上（GSM8K 与 HumanEvalFix 任务，73 939 个 token），第二遍把每个
  token 的负对数似然降低 5.9 %，从 0.272 降到 0.256，156 段中有 155 段下降：GSM8K 推理降低 16.6 %，
  HumanEvalFix 推理降低 4.5 %。适配器作者的 PyTorch 代码在原始 bf16 权重上对同样的文本给出 5.7 %。
- **CUDA：** 两遍时 `cortiq serve` 的生成速度为 62–85 tok/s，读完 5 288 个 token 的提示词用 3.7 秒；同一块卡上
  一遍为 80–110 tok/s 和 2.6 秒。两者都占用 21.3 GB 显存。
- **Vulkan，同一块卡：** 两遍的生成速度为 43–53 tok/s，读完 5 288 个 token 的提示词用 12.0 秒；
  一遍为 52–74 tok/s 和 8.4 秒。
- **未测量：** 任务基准的得分。适配器作者的结果见[他们的页面](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)。

### 快速开始

NVIDIA 显卡，CUDA：

```bash
cargo install cortiq-cli --features cuda
hf download infosave/Qwen4-35B-A3B-cmf qwen4-35b-a3b-q4tp.cmf qwen4-35b-a3b-q4tp.mtp.cmf --local-dir .
hf download infosave/Looped-Qwen4-35B-A3B-cmf qwen4-35b-a3b-q4tp.loop.cmf qwen4-35b-a3b-q4tp.loop.cmf.sha256 --local-dir .
sha256sum -c qwen4-35b-a3b-q4tp.loop.cmf.sha256   # macOS: shasum -a 256 -c qwen4-35b-a3b-q4tp.loop.cmf.sha256
CMF_GPU=cuda cortiq run qwen4-35b-a3b-q4tp.cmf --loops 2 --max-tokens 2048 \
  --prompt "一列火车 9:40 出发，13:05 到达，中途停靠两次，每次 12 分钟。它实际行驶了多长时间？"
```

Vulkan、DX12 或 Metal（不带 CUDA 的构建）：

```bash
cargo install cortiq-cli
cortiq run qwen4-35b-a3b-q4tp.cmf --loops 2 --max-tokens 2048 --prompt "..."
```

需要 cortiq 0.9.32 或更新版本。适配器按文件名查找：`<模型>.loop.cmf` 与 `<模型>.cmf` 放在一起。`--loops 2` 是
这里测量的设置；`--loops 3` 是适配器训练时的深度：似然与两遍相同，生成速度慢四分之一，不加参数时运行的就是它；
`--loops 1` 是原模型。收益是在推理文本上测得的，所以请保持思考模式开启（默认开启）。

### 服务器

```bash
CMF_GPU=cuda cortiq serve qwen4-35b-a3b-q4tp.cmf --loops 2 --port 8080 --host 127.0.0.1   # CUDA
cortiq serve qwen4-35b-a3b-q4tp.cmf --loops 2 --port 8080 --host 127.0.0.1                # Vulkan, DX12, Metal
```

OpenAI 兼容的 API、接口与选项同 [Qwen4-35B-A3B 页面](https://huggingface.co/infosave/Qwen4-35B-A3B-cmf#服务器)；
遍数在服务器启动时确定。

### 文件

| 文件 | 字节 | SHA-256 | 放在哪个文件旁边 |
|---|---:|---|---|
| `qwen4-35b-a3b-q4tp.loop.cmf` | 54 415 360 | `9837957384c597e933699f05edf7a20d6a9bb1a7ef8ed1f2206cba702a6acd2c` | `qwen4-35b-a3b-q4tp.cmf`，即这里测量的文件 |
| `qwen4-35b-a3b-q8_2f.loop.cmf` | 54 415 360 | 相同 | `qwen4-35b-a3b-q8_2f.cmf`（未测量：这块卡放不下） |
| `qwen4-35b-a3b-q2tp.loop.cmf` | 54 415 360 | 相同 | `qwen4-35b-a3b-q2tp.cmf`：第二遍只把它的损失降低 1.4 % |

三个名字是同一个文件：无论模型如何量化，适配器的张量都以 f32 保存。它由 `cortiq convert --loop-sidecar` 从
`ckpt_best.safetensors`（SHA-256 `ba5ee7d8…e20f`）转换而来，对应修订
[`7b08957d`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/tree/7b08957d6bf36562a825e3c248285c37f6c361b6)。

### 运行时执行的结构

| 属性 | 带适配器时 |
|---|---|
| 调度 | 每个 token：第 0–11 层一次，第 12–27 层每遍一次，第 28–39 层一次 |
| 入口 | 第二、三遍的第 12 层之前：把进入第一遍时的状态向上一遍的出口靠拢，并用两者的 128 秩投影修正 |
| 混合器 | 这些遍的第 15、19、23、27 层之前：把上一遍出口的 128 秩投影加到状态上 |
| 层权重 | 每一遍都用模型自己的权重（已发布检查点的 LoRA 因子为零） |
| 状态 | 每一遍有自己的注意力缓存和 DeltaNet 状态，与适配器训练时一致（`--kv-cache per_loop`）；`--kv-cache last_loop` 只保留一套 |
| 草稿头 | 模型的 `.mtp.cmf`；它的草稿由带循环的一遍来验证 |

### 精度

`q4tp` 模型在开启思考的情况下回答了 59 道 GSM8K 题和 97 个 HumanEvalFix 任务（温度 0.6，top-p 0.95，
top-k 20）。随后 `cortiq loglik` 在给定提示词的条件下，以一遍、两遍、三遍分别为每个回答的每个 token（推理与
答案）打分：即模型对自己不带循环写出的文本的损失。

![不同遍数下的负对数似然](https://huggingface.co/infosave/Looped-Qwen4-35B-A3B-cmf/resolve/main/assets/loop_nll_cuda_zh.png)

| 文本 | token 数 | 1 遍 | 2 遍 | 3 遍 | PyTorch，bf16：1 → 2 遍 |
|---|---:|---:|---:|---:|---|
| GSM8K 推理，59 段 | 12 393 | 0.186 | 0.155（−16.6 %） | 0.155（−16.6 %） | 0.205 → 0.171（−16.9 %） |
| HumanEvalFix 推理，97 段 | 61 546 | 0.290 | 0.277（−4.5 %） | 0.277（−4.5 %） | 0.313 → 0.300（−4.2 %） |
| 全部 156 段 | 73 939 | 0.272 | 0.256（−5.9 %） | 0.256（−5.9 %） | 0.295 → 0.278（−5.7 %） |

最后一列是适配器作者的 PyTorch 代码在原始 bf16 权重上对相同 token id 的打分。两遍的收益为每个 token
0.016 nat（按文本计算的 95 % 区间为 0.014–0.018）。这不是分布变尖：对参考实现最合适的温度在任何遍数下都是
1.0。在这些文本上第三遍没有额外收益。用 `q2tp` 文件时第二遍只把损失降低 1.4 %（0.427 → 0.421，156 段中的
119 段）：适配器是在未量化的状态上训练的。

推理文本上的损失更低不等于基准得分：是否能解出更多任务，这里没有测量。

### 速度

#### CUDA · NVIDIA L4

`cortiq serve`，单槽位，`q4tp` 文件及其草稿头；客户端在 N 个 token 的 Rust 代码之后请求写一个函数，256 个
token，贪心，不带思考，记录首个 token 的时间和流式回答的生成速度。两次运行；表中为平均值，正文为范围。一遍即
同一块卡、同一构建上的原模型。

![CUDA 上的一遍与两遍](https://huggingface.co/infosave/Looped-Qwen4-35B-A3B-cmf/resolve/main/assets/loop_serve_cuda_zh.png)

| 提示词，token 数 | 117 | 1 467 | 5 288 | 17 232 |
|---|---:|---:|---:|---:|
| 2 遍：首个 token，秒 | 0.18 | 1.03 | 3.71 | 13.8 |
| 1 遍：首个 token，秒 | 0.13 | 0.74 | 2.64 | 9.8 |
| 2 遍：生成，tok/s | 84 | 78 | 68 | 63 |
| 1 遍：生成，tok/s | 109 | 103 | 89 | 81 |

两种遍数下显存峰值都是 21.3 GB。请把 `.mtp.cmf` 放在模型旁边：没有草稿头时两遍的生成速度为 34–43 tok/s。
在 `cortiq run` 中（898 个 token 的提示词后生成 160 个 token）两遍为 70.9 tok/s，三遍为 51.8。

#### Vulkan · NVIDIA L4

测试平台：同一块 L4，`CMF_GPU=1`（Vulkan 上的 wgpu），同样的任务和客户端。在 Vulkan 下 `q4tp` 的专家不能全部留在这块卡上，
因此提示词逐层流式读取，两遍和一遍都是如此。

![Vulkan 上的一遍与两遍](https://huggingface.co/infosave/Looped-Qwen4-35B-A3B-cmf/resolve/main/assets/loop_serve_vulkan_zh.png)

| 提示词，token 数 | 117 | 1 467 | 5 288 | 17 232 |
|---|---:|---:|---:|---:|
| 2 遍：首个 token，秒 | 0.69 | 3.23 | 12.0 | 41.9 |
| 1 遍：首个 token，秒 | 0.49 | 2.23 | 8.36 | 29.1 |
| 2 遍：生成，tok/s | 51 | 47 | 46 | 45 |
| 1 遍：生成，tok/s | 70 | 60 | 56 | 63 |

显存峰值：两遍 21.7 GB，一遍 21.1 GB。没有草稿头时两遍的生成速度为 29–30 tok/s。

### 限制与许可证

- 遍数在一次运行中是一个固定的数：每个 token 都相同。
- 作者可选的 LoopCD 解码未实现。
- 各遍由 CUDA 显卡或 wgpu 显卡（Vulkan、Metal、DX12）执行。wgpu 显卡上的 `--kv-cache last_loop`，以及在循环层内被切分到
  多张显卡的堆栈，在 CPU 路径上运行。
- [Qwen4-35B-A3B 页面](https://huggingface.co/infosave/Qwen4-35B-A3B-cmf)上的限制同样适用。

适配器归其作者所有，许可证为 [MIT](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)；模型权重归
Qwen 所有，[Apache-2.0](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE)。CMF 与 `cortiq` 为
[Apache-2.0](https://github.com/infosave2007/cmf)。
