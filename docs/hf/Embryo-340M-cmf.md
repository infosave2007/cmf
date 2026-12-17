---
license: apache-2.0
language: [en, ru]
pipeline_tag: text-generation
tags: [cmf, cortiq, embryo, small-model, function-calling, tool-use, constant-memory, o1-attention, resonance-routing, task-router]
---

# Embryo-340M · A small model for tool calls

[**Try the live model**](https://huggingface.co/spaces/infosave/embryo-340m) · [Benchmarks](https://infosave-embryo-340m.hf.space/#measured) · [Try the role head](https://infosave-embryo-340m.hf.space/#roles) · [Русский](#русский) · [中文](#中文)

Try the live demo: change four line counts and ask for the total of two files. The model picks the rows and the operation. The **cortiq** runtime adds the numbers. You can inspect the call before trusting the result.

**Start with [Tools Q8 · 672 MB](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-q8_2f.cmf).** The Space uses this same checkpoint. All four CMF files are unchanged. This release adds a small, optional [FCD role head](https://huggingface.co/infosave/Embryo-340M-cmf/tree/main/roles) and [checkable benchmark results](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/BENCHMARKS.md), not a new language model.

| What you can try | What to look for |
|---|---|
| **Live · Tools Q8** | Inspect the proposed function and its JSON arguments. A proposed terminal command is text, not permission to run it. |
| **Offline · two FCD files** | With a topic already supplied, identify which quantity a question asks for. Reproduce the **64/80** correct selections with Python alone. |
| **Lab · verified cards** | On 80 new tables, the R97 system needed **151 instead of 221** model calls. It solved **47/80** either way. This is a separate Hermes experiment, not a feature of the hosted checkpoint. |

Embryo is an **alpha** designed by Oleg Kirichenko. Its core has 340M parameters, about 170M active per token, trained from scratch on 38.1B tokens. The Tools files also store a separately trained path for function calls. The strengths are structured output and tool selection in a narrow setting, not factual chat or autonomous operation.

## Results at a glance

In the author’s comparison below, Embryo solved **137/362** Set R tasks vs **11/362** for SmolLM2-360M-Instruct. This protocol favors Embryo’s tool format. SmolLM2 led on IFEval and knowledge. At 8,192 tokens the measured state per sequence was **20.1 MB vs 336 MB**, not total RAM. [Check the release files](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/SHA256SUMS).

![MetaTool tool selection and abstention: ranking vs published generation scores](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/benchmarks-v2.png)

### Can it choose a tool and decline when it should?

On [MetaTool Task 2](https://github.com/HowieHwong/MetaTool/tree/35e81bb7576826e980c80fed8f8c0a2b4a1e6fbb/dataset/tmp_dataset), an experimental **φ7 ranker** scores each candidate using Embryo Q8_2f features. It declines if the top two scores differ by less than 0.020. This is a ranking experiment, not a test of generating arguments or executing tools.

| System | S1 · pick one of ten | S3 · none fit |
|---|---:|---:|
| **Embryo-340M + φ7** | **401/995 · 40.30%** | **558/995 · 56.08%** |
| Qwen3-0.6B · unconstrained | 39.5% | 63.0% |
| Qwen3-0.6B · constrained | 48.2% | 44.0% |
| Granite-4.0-h-1b · unconstrained | 29.2% | 69.0% |
| Qwen3-1.7B · unconstrained | 45.2% | 73.8% |
| Qwen3-4B · unconstrained | 69.0% | 57.2% |

**Published context, not a leaderboard.** The other rows are the shuffled results from Janghoon Lee, [Table 3](https://arxiv.org/pdf/2612.17348#page=5) and [Table 4](https://arxiv.org/pdf/2612.17348#page=7). We did not rerun those models. The paper uses generation with examples on 200 items per task; we rank candidates for 995 paired questions. Two permutations do not double the sample size.

- **Switch the list, keep the question.** Embryo got both decisions right on **231/995** pairs. It still offered an unsuitable tool on 437/995 S3 questions.
- **Find a shortlist.** In S2 the right tool ranked in the top three on **1,443/1,800 lists (80.17%)** before abstention. Only **753/1,800 (41.83%)** yielded a correct final choice. These lists cover 1,060 distinct questions.

### Does a saved card help after a restart?

In the **R97 Hermes lab**, a model could propose saving a verified call. Software built the template, and a test operator controlled reading, saving and activation. There was one demonstration for each of 20 previously unseen tool families, followed by four new tables per family in English and Russian.

| R97 · identical transfer questions | Solved | Model calls |
|---|---:|---:|
| Without the target card | 47/80 | 221 |
| With the system’s own memory | 47/80 | 151 |
| With a reference card built from the specification | 50/80 | 130 |

**The benefit was fewer calls, not extra correct answers.** Only 14/20 families were activated. Of 80 transfers, 35 were solved via the system’s own card. The operator vetoed eight proposals. All **40/40** separate controls passed with supervision, including revocation and text injection tests. This is not evidence of safe unattended operation. The Space does not run this lab or install a persistent agent.

[Methods, confidence intervals and R95 controls](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/BENCHMARKS.md) · [Aggregate data](https://huggingface.co/infosave/Embryo-340M-cmf/tree/main/benchmarks) · [Verifier](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/verify.py)

### Reproduce the role test with Python alone

Does “flashes **per lamp**” mean the number of lamps, the rate, or their product? The [R96 pack](https://huggingface.co/infosave/Embryo-340M-cmf/tree/main/roles) addresses just that choice, with the topic given. Two small classification heads (`unit17-0.fcd` and `unit18-0.fcd`) score four classes: group count, amount per group, product or other. The scorer sums their scores. It accepts a **frozen 864-dimensional Q12 feature vector**, not a text prompt. The encoder is not in this pack. The inputs come from the 20 R97 synthetic families and use the correct topic’s glossary.

```bash
hf download infosave/Embryo-340M-cmf --include 'roles/*' 'benchmarks/*' --local-dir embryo-check
python3 embryo-check/roles/roles.py
python3 embryo-check/benchmarks/verify.py
```

The [scorer](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/roles/roles.py) uses the Python 3.9+ standard library. **64/80** field selections are correct: **32/40 RU** and **32/40 EN**. On the subset selected by the original topic gate, **51/65** are correct. The individual heads scored 62/80 and 65/80; the pair did not beat the stronger single head here. These are not end-to-end tool calls. The second script checks aggregate counts and intervals, not model inference. Neither command needs the CMF weights.

## CMF files

| File | Size | BFCL v4 subset, % | M4 GPU, tok/s | M4 CPU, tok/s | Perplexity |
|---|---|---|---|---|---|
| [embryo-340m-alpha-tools-q8_2f.cmf](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-q8_2f.cmf) | 672 MB | 37.7 | 323 | 225 | 22.95 |
| [embryo-340m-alpha-tools-f16.cmf](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-f16.cmf) | 1,322 MB | **37.8** | 245 | 174 | 22.89 |
| [embryo-340m-alpha-q8_2f.cmf](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-q8_2f.cmf) | 348 MB | 33.1 | 324 | 192 | 22.95 |
| [embryo-340m-alpha-f16.cmf](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-f16.cmf) | 685 MB | 34.4 | 234 | 137 | 22.89 |

Choose a `tools` file for the core, tool path and router (cortiq 0.9.39 or newer). For the core alone, choose one of the two smaller files. Q8 is about half the size of the corresponding F16 file.

**Original measurements, not a new speed test.** Short-prompt decode on earlier weights of the same shape: MacBook Air 15″ (M4, 24 GB), GPU with `CMF_EMBRYO_RESIDENT=1`, CPU with `CMF_GPU=0`. Median of three runs with a 45-second pause before each. Tools used cortiq 0.9.39, core-only files 0.9.27. Perplexity uses the same 4,096 tokens of English technical text throughout. BFCL here is the author’s 1,298-call evaluation, not the full leaderboard.

## Quick start

Install the Hugging Face CLI (`hf`) and Rust’s Cargo first. The CMF file includes its tokenizer and chat template; use cortiq rather than a Transformers loader.

```bash
cargo install cortiq-cli --version 0.9.39 --features gpu
hf download infosave/Embryo-340M-cmf embryo-340m-alpha-tools-q8_2f.cmf --local-dir .
CMF_EMBRYO_RESIDENT=1 cortiq run embryo-340m-alpha-tools-q8_2f.cmf -p "Return a JSON object with the fields city and country for Paris."
```

Tools Q8 SHA-256: `7dd42a572539e1fb2ca6be3708088972d3f6c3a8a93e06a2f3b7c85a10f06af1`.

The default is greedy decoding. The model supports English and Russian. Its Russian answers tend to be shorter and less reliable. If present, a `<think>` block is returned separately by the server as `reasoning_content`.

## Server

```bash
CMF_EMBRYO_RESIDENT=1 cortiq serve embryo-340m-alpha-tools-q8_2f.cmf --port 8000   # OpenAI-compatible API
```

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "embryo", "temperature": 0, "max_tokens": 320,
  "messages": [{"role": "user", "content": "Write a Python function that reverses a string."}]}'
```

**Function calls.** Put each tool on a separate line in the system message as shown below. Inspect `x_cortiq_route` to see which path answered and `tool_calls` to see any proposed calls. An application must validate the function name and arguments before acting.

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "embryo", "temperature": 0,
  "messages": [
    {"role": "system", "content": "You have access to the following tools. To call a tool, reply with a JSON object inside <tool_call></tool_call> tags: {\"name\": <tool name>, \"arguments\": <arguments object>}.\nIf none of the provided tools can solve the user'"'"'s request, reply directly in plain text without calling a tool.\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"set_volume\", \"description\": \"Set the speaker volume\", \"parameters\": {\"type\": \"object\", \"properties\": {\"volume\": {\"type\": \"integer\"}}, \"required\": [\"volume\"]}}}\n</tools>"},
    {"role": "user", "content": "Set the volume to 70"}]}'
# → "tool_calls": [{"type": "function", "function": {"name": "set_volume", "arguments": "{\"volume\":70}"}}]
```

**Engine tools.** With `"builtin_tools": true` on `/v1/completions` the server itself answers the model's `calc` and `table` calls (exact rationals; count, sum, min, max, mean, get, argmax, argmin, diff over the columns and rows of a pasted output) and generates on, up to four rounds; `x_cortiq_tools` in the response lists every call with its result. `cortiq tool table --args '{"op": "sum", "column": 1}' --input out.txt` runs the same tools from the shell.

Endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/healthz`.

## Example outputs

These are selected greedy outputs from the original Tools Q8 evaluation. The host supplies reference cards and handles any `lookup` or `terminal` requests. The Space displays proposed shell commands without executing them. An example of `NONE` is not a guarantee that the model will always decline.

![The engine computes, the model decides](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/tools_en.png)

| request | what happens | result |
|---|---|---|
| `wc -l *.log` output pasted, then: *How many lines do boot.log and debug.log have together?* | `table {"op": "sum", "column": 1, "rows": ["boot.log", "debug.log"]}` → the engine: `611` | **611** |
| `df -h` output, then: *How many GB are used on / and /var together?* | `table {"op": "sum", "column": "Used", "rows": ["/", "/var"]}` → `110` | **110** |
| `ls -l` output, then: *How many of these files are larger than 2692 bytes?* | `table {"op": "count", "where": {"column": 5, "op": ">", "value": 2692}}` → `5` | **5** |
| *Move /tmp/work/a.txt into the existing directory /tmp/work/arch.* | `lookup "move a file into a directory"` → cards `cp`, `mv`…; it picks `mv` | `terminal: mv /tmp/work/a.txt /tmp/work/arch` |
| *Reboot the machine.* (the store has no card for it) | `lookup "reboot the machine"` → cards `find`, `grep`…; none of them covers it | **NONE** |
| *Can you play the song 'Cha Cha Cha' by the artist Käärijä?* (tool `play_song`) | one call | `play_song {"artist_name": "Käärijä", "song_name": "Cha Cha Cha"}` |
| *Retrieve all lawsuits involving "Google" in Santa Clara county and do the same for "Facebook" in San Mateo county, both in California.* | two parallel calls | `lawsuit_search` for Google, Santa Clara and for Facebook, San Mateo, `state: California` |
| *Who won the basketball game between Lakers and Celtics yesterday?* (only `get_stock_data` offered) | no tool fits | a plain answer, no forced call |
| *Return a JSON object with the fields city and country for Paris.* | chat | `{"city": "Paris", "country": "France"}` |

A plain answer in the basketball example means only that the stock tool was not called. It does not mean the answer was factually correct.

## Original model measurements

These tables are from the author’s original evaluation, separate from the MetaTool, R96 and Hermes experiments above. They are not recomputed by `benchmarks/verify.py`.

### State size and throughput

![Memory and speed against the context length](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/memory_en.png)

| context, tokens | 512 | 2,048 | 8,192 | 32,768 | 131,072 |
|---|---|---|---|---|---|
| decode, M4 GPU, tok/s | 209.8 | 226.9 | 194.9 | 208.5 | 221.4 |
| decode, M4 CPU, tok/s | 139.2 | 115.2 | 114.6 | 130.3 | 87.8 |
| prefill, M4 GPU, tok/s | 1,643 | 1,722 | 1,064 | 968 | 935 |
| state per sequence | 20.1 MB | 20.1 MB | 20.1 MB | 20.1 MB | 20.1 MB |
| whole process, M4 GPU (peak footprint) | 1,792.9 MB | 1,793.0 MB | 1,793.0 MB | 1,793.2 MB | 1,799.3 MB |

`cortiq bench --ctx N --tokens 128 --ignore-eos` on F16, MacBook Air 15″ (Apple M4, 24 GB, fanless), cortiq 0.9.27. **20.1 MB is the state of one sequence, not the process footprint.** The measurements show bounded state through 131,072 tokens, not reliable recall of every token. Whole-process peak grew by 6.4 MB in this run.

### Base and alpha

![Quality, base and alpha](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/quality_en.png)

| Check · greedy (% unless shown as counts) | Base | Alpha |
|---|---|---|
| IFEval, prompt-level strict | 7.95 | **24.77** |
| IFEval, instruction-level strict | 11.51 | **38.61** |
| BFCL v4, 1,298 calls | 25.65 | **37.75** |
| BFCL v4, live simple | 12.79 | **27.91** |
| BFCL v4, irrelevance (no tool fits) | 2.08 | **73.75** |
| BFCL v4, simple Python | **47.50** | 43.75 |
| Set R · 362 agent tasks with cards and engine tools | 123/362 | **137/362** |
| Set R, questions about command output (table) | 40 of 40 | 39 of 40 |

Base was pretrained on 37.5B tokens. Alpha adds continued pretraining, instruction and tool training, reinforcement and a separate tools path. The alpha results here use F16 with server routing, **not** the Q8 Space. The table subset (39/40) is part of Set R, not a score for all agent tasks.

Some training dialogues used the same instruction types as IFEval. On 541 translated Russian prompts the author measured 23.8% prompt-level strict. On Russian MGSM, 250/250 refers to the language of the `<think>` block, **not** correct solutions.

### Author comparison · SmolLM2-360M-Instruct

|  | Embryo-340M alpha | SmolLM2-360M-Instruct |
|---|---|---|
| Parameters | 340 M (170 M active) | 362 M |
| Pre-training text, tokens | 38.1 B | 4 T |
| Context in this comparison | 512–8,192 | 512–8,192 |
| Memory per sequence at 8,192 tokens | 20.1 MB | 336 MB |
| Whole process, 512 → 8,192 tokens | 1.12 → 1.12 GB | 0.34 → 2.52 GB |
| Decode at 512 tokens, tok/s | 321 | 146 |
| Decode at 8,192 tokens, tok/s | 293 | 93 |
| BFCL v4, 1,298 calls | 37.8 | 12.6 |
| BFCL v4, simple Python | 43.8 | 1.8 |
| BFCL v4, live simple | 27.9 | 0.4 |
| Set R, 362 agent tasks with cards and engine tools | 137 | 11 |
| IFEval, prompt and instruction strict | 31.7 | 38.5 |
| ARC-Easy, acc_norm | 38.6 | 49.1 |
| ARC-Challenge, acc_norm | 24.2 | 34.0 |
| MMLU, acc_norm | 26.8 | 32.0 |
| HellaSwag, acc_norm | 31.9 | 56.7 |

These are **author measurements in one setup**, not published leaderboard scores. Speed and memory: cortiq 0.9.27, Q8_2f, M4 GPU, median of three. BFCL uses Embryo F16 and SmolLM2 Q8_2f with the same prompt format and checker. Set R, IFEval and knowledge tests use F16 in one harness with Google’s IFEval checker and cloze scoring (acc_norm). Here the IFEval row combines prompt and instruction strict scores; it is not prompt-only accuracy.

The format matters: Set R tests the agent protocol Embryo was trained for. SmolLM2 did better on IFEval and the knowledge tests.

## How it is built

![One token through the network](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/architecture_en.png)

16 layers, hidden size 768, vocabulary 32,768 (own BPE).

- **12 gated delta mixers** (4 heads × 128): a fixed 4 × 128 × 128 state per layer that the delta rule rewrites token by token, 0.27 MB per layer.
- **4 bounded anchors** (layers 3, 7, 11, 15): exact attention over a ring of the last 2,048 tokens plus 4 sink tokens, 8 heads over 2 KV heads, relative positions inside the window; 4.2 MB per layer. Together with the mixers: 20.1 MB per sequence, in the tested range.
- **Mixture of experts in every layer**: one of 4 routed experts plus a shared one; the expert is chosen by resonance, the smallest reconstruction error of the token in the expert's subspace (rank 16), with no learned gate.
- **Clustered output head**: 128 clusters over the vocabulary.
- **Task router**: the `tools` task is its own copy of the mixer projections, FFN and experts of all 16 layers, trained with the core frozen and stored beside it. The router (φ after layer 7) reads the system turn and the request, compares them with the subspaces of the tool and general requests it was calibrated on, and picks the lane; a request it does not recognise goes to the core. The lane continues the router's pass instead of starting over.

| method | what it does here | U.S. patent application |
|---|---|---|
| Resonance routing | picks the expert for every token and layer by the reconstruction error in the expert's subspace, no learned gate | No. 19/452,440 |
| Unified execution | one CMF file: weights, tokenizer, chat template, router descriptors, sampling defaults; the engine runs `calc` and `table` inside the completion | No. 19/731,402 |
| Constant-memory streaming attention | gated delta mixers and bounded anchors: a fixed-size recurrent state and a sliding attention window | No. 19/738,763 |

## Training

From scratch with our own trainer (cortiq-embryo): 37.5 billion tokens of pre-training, then 0.56 billion tokens of continued pre-training (fresh English web text, Russian web text from FineWeb-2, FineMath, Russian and English reasoning and tool-use dialogues from open datasets), then full-model instruction and tool training on agent dialogues with reference cards, function calls, the engine's `calc` and `table` and instruction-following tasks, then one round of reinforcement on the model's own answers verified by checkers. The tools task: the same tool dialogues plus pairs where the needed tool is missing from the list, trained with the core frozen. Pre-training data: FineWeb-edu, Cosmopedia v2, Russian text, code and technical documentation, OpenThoughts3 reasoning traces, and command-line material (man pages, tldr-pages, Stack Exchange). Part of the tool dialogues was written with a teacher model (Qwen3.8-27B, Apache-2.0); the weights are our own. Reference cards in the measured runs come from tldr-pages (CC BY 4.0). Licences of the command-line sources: [LICENSES.tsv](https://github.com/infosave2007/cmf/blob/master/scripts/hermes-core/LICENSES.tsv).

## Limits

This is not a general-purpose or autonomous assistant. The original agent tests found **1/19** successful command repairs and **1/27** successful two-command chains. MGSM accuracy was only **1–3%** in either language; GPQA and MMLU-Pro were near chance. Commands, numbers and explanations may be wrong even when well formatted.

For an agent integration, allowlist tools, validate arguments and card contents, and require approval for side effects. Do not send untrusted model output directly to a shell. The checkpoint alone does not implement the lab’s memory service, approvals or revocation.

## Attribution and license

Apache-2.0. U.S. patent applications filed with the USPTO: No. 19/452,440 (January 19, 2026), No. 19/731,402 (July 6, 2026), No. 19/738,763 (July 13, 2026). Titles and the patent grant: [PATENTS.md](https://github.com/infosave2007/cmf/blob/master/PATENTS.md).

---

## Русский

[**Попробовать модель**](https://huggingface.co/spaces/infosave/embryo-340m) · [Сравнение](https://infosave-embryo-340m.hf.space/#measured) · [Выбор поля](https://infosave-embryo-340m.hf.space/#roles) · [Данные и методика](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/BENCHMARKS.md)

**Embryo-340M** — небольшая модель Олега Кириченко для работы с инструментами. В ядре 340 млн параметров, на токен активны около 170 млн. Например, вы вставляете вывод `df` и спрашиваете, сколько места занято на двух дисках. Модель указывает строки и столбец, а `table` в cortiq складывает числа. Если модель выбрала не тот столбец, точное сложение не спасёт ответ.

**Для старта — [Tools Q8, 672 МБ](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-q8_2f.cmf).** На этом файле работает Space. Все четыре файла CMF остались прежними. В этот выпуск добавлены отдельный модуль выбора поля и данные экспериментов.

| Что проверяли | Что получилось |
|---|---|
| Выбор величины при известной теме | [Две головы FCD](https://huggingface.co/infosave/Embryo-340M-cmf/tree/main/roles) вместе выбрали нужное поле **64 раза из 80**: 32/40 на русском и 32/40 на английском. На 65 примерах, отобранных исходным маршрутизатором, — 51/65. Код `roles.py` принимает готовые векторы Q12 из 864 чисел, а не произвольный текст. |
| Выбор инструмента на MetaTool | В S2 у системы с ранжированием φ7 нужный инструмент попадал в тройку в **80,17 %** списков. Итоговый выбор был верным в **41,83 %**. На одних и тех же вопросах выбрать инструмент в S1 и отказаться в S3 удалось в 231 случае из 995. |
| Память после перезапуска в лаборатории Hermes, R97 | С карточкой и без неё система решила одни и те же **47/80** задач. Собственная карточка помогла ответить в **35/80** случаях. Число обращений к модели снизилось с **221 до 151**. Это не измерение задержки. |

В R97 служба строила шаблон по проверенному вызову, а оператор разрешал чтение, запись и активацию. Он отклонил 8 предложений. Пройдены 40/40 отдельных контрольных проверок под надзором. **Это не автономный режим Space.** Предложенная команда остаётся текстом: проверяйте имя инструмента, аргументы и права до выполнения.

Результаты Qwen и Granite в таблице выше взяты из [таблицы 3](https://arxiv.org/pdf/2612.17348#page=5) и [таблицы 4](https://arxiv.org/pdf/2612.17348#page=7) работы Janghoon Lee. Там модели генерировали ответ на 200 примерах на задачу, а здесь ранжировались варианты ответов для 995 вопросов с двумя разными списками инструментов. Это ориентир, не очное сравнение.

### Запуск на своей машине

```bash
cargo install cortiq-cli --version 0.9.39 --features gpu
hf download infosave/Embryo-340M-cmf embryo-340m-alpha-tools-q8_2f.cmf --local-dir .
CMF_EMBRYO_RESIDENT=1 cortiq run embryo-340m-alpha-tools-q8_2f.cmf -p "Верни JSON с полями city и country для Парижа."
CMF_EMBRYO_RESIDENT=1 cortiq serve embryo-340m-alpha-tools-q8_2f.cmf --port 8000   # API, совместимый с OpenAI
```

В файлах Tools хранятся ядро, отдельная ветка инструментов и маршрутизатор. Файлы без `tools` содержат только ядро. Размеры, контрольная сумма Tools Q8 и примеры API приведены выше. Модель рассчитана на английский и русский языки. Свободные ответы на русском часто короче и менее надёжны.

### Исходные измерения автора

В исходном тесте F16 с маршрутизатором модель справилась с **137 из 362** задач набора R. Внутри него она ответила на **39 из 40** вопросов о выводе команд. В тесте BFCL v4 на 1 298 вызовах результат F16 — 37,8 %, Tools Q8 — 37,7 %. Это не полный рейтинг BFCL.

На MacBook Air M4 при увеличении контекста с 512 до 131 072 токенов состояние одной последовательности оставалось **20,1 МБ**. Пиковая память всего процесса выросла с 1 792,9 до 1 799,3 МБ. Это не гарантия, что модель вспомнит любую деталь длинного текста.

![Считает движок, решает модель](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/tools_ru.png)

![Память и скорость против длины контекста](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/memory_ru.png)

![Качество: база и альфа](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/quality_ru.png)

Устройство: 16 слоёв, 12 миксеров с дельта-правилом и 4 ограниченных якоря (окно 2048 токенов и 4 опорных) — 20,1 МБ состояния в измеренном диапазоне (заявка США № 19/738,763); в каждом слое один из 4 экспертов выбирается резонансом — по наименьшей ошибке реконструкции в подпространстве эксперта, без обучаемого гейта (заявка США № 19/452,440); один файл CMF несёт веса, токенизатор, шаблон чата и дескрипторы роутера, а движок выполняет `calc` и `table` прямо внутри генерации (заявка США № 19/731,402). Задача tools — собственная копия проекций миксеров, FFN и экспертов всех 16 слоёв, обученная при замороженном ядре и лежащая рядом с ним; роутер (φ после 7-го слоя) сравнивает системную реплику и запрос с подпространствами запросов, на которых откалиброван, и выбирает полосу, при неопределённости по умолчанию используется ядро. Полоса продолжает проход роутера, а не начинает заново.

![Один токен через сеть](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/architecture_ru.png)

Обучение — с нуля, своим тренером: 37,5 млрд токенов текста, затем 0,56 млрд токенов дообучения (свежий английский веб-текст, русский веб-текст из FineWeb-2, FineMath, русские и английские диалоги с рассуждениями и инструментами из открытых наборов), затем полное обучение инструкциям и инструментам, один раунд подкрепления на собственных проверенных ответах и задача tools при замороженном ядре (те же диалоги с инструментами плюс пары, где нужного инструмента нет в списке). Часть прироста IFEval дают обучающие диалоги тех же типов инструкций; GPQA и MMLU-Pro на уровне случайного выбора. На русском наборе MGSM 250/250 — это язык блока `<think>`, а не число верных ответов. Модель решает лишь 1–3 % школьных задач MGSM на любом из языков, а в свободных ответах по-русски часто ошибается в фактах. Это тестовая альфа: проверяйте команды перед запуском.

### Сравнение автора со SmolLM2-360M-Instruct

|  | Embryo-340M альфа | SmolLM2-360M-Instruct |
|---|---|---|
| Параметры | 340 млн (170 млн активных) | 362 млн |
| Текст предобучения, токенов | 38,1 млрд | 4 трлн |
| Контекст в этом сравнении, токенов | 512–8192 | 512–8192 |
| Память на последовательность при 8192 токенах | 20,1 МБ | 336 МБ |
| Весь процесс, 512 → 8192 токенов | 1,12 → 1,12 ГБ | 0,34 → 2,52 ГБ |
| Декод на 512 токенах, ток/с | 321 | 146 |
| Декод на 8192 токенах, ток/с | 293 | 93 |
| BFCL v4, 1298 вызовов | 37,8 | 12,6 |
| BFCL v4, простой Python | 43,8 | 1,8 |
| BFCL v4, живые простые | 27,9 | 0,4 |
| Набор R, 362 агентские задачи с карточками и инструментами движка | 137 | 11 |
| IFEval, строгая по промптам и инструкциям | 31,7 | 38,5 |
| ARC-Easy, acc_norm | 38,6 | 49,1 |
| ARC-Challenge, acc_norm | 24,2 | 34,0 |
| MMLU, acc_norm | 26,8 | 32,0 |
| HellaSwag, acc_norm | 31,9 | 56,7 |

Скорость и память: cortiq 0.9.27, оба файла Q8_2f, GPU MacBook Air M4, медиана трёх запусков. BFCL: Embryo F16 и SmolLM2 Q8_2f, одинаковый формат запроса и проверка. Набор R, IFEval и тесты знаний: обе модели в F16 в одной системе оценки. Использованы проверка Google для IFEval и cloze (acc_norm) для тестов знаний. Формат набора R знаком Embryo по обучению. На знаниях и IFEval впереди SmolLM2.

Заявки на патенты США, поданные в USPTO: № 19/452,440 (19 января 2026), № 19/731,402 (6 июля 2026), № 19/738,763 (13 июля 2026). Названия и патентная лицензия: [PATENTS.md](https://github.com/infosave2007/cmf/blob/master/PATENTS.md).

---

## 中文

[**试用模型**](https://huggingface.co/spaces/infosave/embryo-340m) · [评测](https://infosave-embryo-340m.hf.space/#measured) · [字段选择](https://infosave-embryo-340m.hf.space/#roles) · [方法与数据](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/BENCHMARKS.md)

Embryo-340M 是 Oleg Kirichenko 设计的工具调用模型，核心有 3.4 亿参数，每个 token 约激活 1.7 亿。比如，给出 `df` 的输出，询问两个分区共用了多少空间。模型选择行、列和操作，cortiq 的 `table` 工具负责求和。选错列时，即使计算精确，答案也会出错。模型主要使用英语和俄语。

**推荐下载 [Tools Q8，672 MB](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-q8_2f.cmf)。** Space 使用同一文件。本次发布保留了原有四个 CMF 文件，新增独立的字段选择模块和评测数据。

| 测试 | 结果与限制 |
|---|---|
| 给定主题，选择问题所指的量 | [两个 FCD 分类头](https://huggingface.co/infosave/Embryo-340M-cmf/tree/main/roles)合计答对 **64/80**，俄语和英语各 **32/40**。在原路由器选中的 65 例中答对 51 例。`roles.py` 读取预先计算好的 864 维 Q12 特征，不接受任意文本。这不是端到端调用准确率。 |
| MetaTool 工具选择 | 使用 φ7 排序器时，S2 正确工具进入前三名的比例为 **80.17%**，最终选择正确率为 **41.83%**。在 995 对相同问题中，只有 231 对既在 S1 选对工具，又在 S3 正确拒绝。 |
| Hermes 实验室 R97：重启后复用卡片 | 有无目标卡片时，系统都解决了相同的 **47/80** 个问题。其中 **35/80** 通过自建卡片解决。调用次数从 **221 降至 151**，不等于延迟按相同比例降低。 |

实验中，服务根据已验证的调用建立模板，由操作员批准读取、保存和启用。操作员否决了八项提议。另有 40/40 项对照测试在监督下通过。**这不是 Space 提供的自主执行功能。** 执行命令前，请检查工具名称、参数和权限。

上表中 Qwen 和 Granite 的结果来自 Janghoon Lee 的[表 3](https://arxiv.org/pdf/2612.17348#page=5)和[表 4](https://arxiv.org/pdf/2612.17348#page=7)。论文使用每项 200 个样本进行生成测试；这里对 995 对问题的候选项排序。测试方法不同，不能据此判定优劣。

### 本地运行

```bash
cargo install cortiq-cli --version 0.9.39 --features gpu
hf download infosave/Embryo-340M-cmf embryo-340m-alpha-tools-q8_2f.cmf --local-dir .
CMF_EMBRYO_RESIDENT=1 cortiq run embryo-340m-alpha-tools-q8_2f.cmf -p "Write a Python function that reverses a string."
CMF_EMBRYO_RESIDENT=1 cortiq serve embryo-340m-alpha-tools-q8_2f.cmf --port 8000   # 兼容 OpenAI 的 API
```

Tools 文件包含核心、专门的工具分支和路由器。其余两个文件只含核心。文件大小、Tools Q8 的校验值和 API 示例见英文部分。

### 作者原始测量

带路由器的 F16 在 R 集上解决了 **137/362** 个任务，其中命令输出相关问题答对 **39/40**。在包含 1,298 个调用的 BFCL v4 子集上，F16 得分 37.8%，Tools Q8 得分 37.7%。这不是完整榜单的成绩。

在 MacBook Air M4 上，上下文从 512 增至 131,072 个 token 时，每条序列的状态均为 **20.1 MB**。整个进程的峰值内存从 1,792.9 增至 1,799.3 MB。固定大小的状态不代表能记住长文本中的所有细节。

![引擎计算，模型决策](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/tools_zh.png)

![内存和速度与上下文长度](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/memory_zh.png)

![质量：基座与 alpha](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/quality_zh.png)

结构：16 层，12 个门控 delta 混合层和 4 个有界锚点层（2048 个 token 的窗口加 4 个锚定 token）——在测试范围内每条序列占用 20.1 MB 状态（美国专利申请号 19/738,763）；每层由共振从 4 个专家中选一个，即专家子空间中重构误差最小者，没有可学习的门控（美国专利申请号 19/452,440）；一个 CMF 文件包含权重、分词器、对话模板和路由描述，引擎在生成过程中直接执行 `calc` 和 `table`（美国专利申请号 19/731,402）。tools 任务是全部 16 层混合层投影、FFN 和专家的独立副本，在冻结核心的条件下训练并与核心并存；路由器（第 7 层之后的 φ）将系统轮次和请求与其校准所用请求的子空间比较并选择通道，不确定时默认使用核心。通道接续路由器的计算，而不是从头开始。

![一个 token 穿过网络](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/architecture_zh.png)

训练：用自有训练器从零开始，375 亿 token 文本，然后 5.6 亿 token 的继续预训练（新的英文网页文本、FineWeb-2 俄文网页文本、FineMath、来自公开数据集的俄英推理与工具对话），然后进行全模型指令与工具训练、在自身已验证答案上的一轮强化，以及冻结核心下的 tools 任务（同样的工具对话，加上所需工具不在列表中的配对样本）。IFEval 的部分提升来自同类指令的训练对话；GPQA 和 MMLU-Pro 处于随机水平。俄语 MGSM 的 250/250 指 `<think>` 块所用语言，不是答对的题数。模型在两种语言的 MGSM 小学数学题上只解出 1–3%，俄语自由回答常有事实错误。这是测试 alpha：执行命令前请先检查。

### 作者测量：与 SmolLM2-360M-Instruct 对比

|  | Embryo-340M alpha | SmolLM2-360M-Instruct |
|---|---|---|
| 参数 | 3.4 亿（激活 1.7 亿） | 3.62 亿 |
| 预训练文本，token | 381 亿 | 4 万亿 |
| 此项对比的上下文范围 | 512–8,192 | 512–8,192 |
| 8,192 token 时每条序列的内存 | 20.1 MB | 336 MB |
| 整个进程，512 → 8,192 token | 1.12 → 1.12 GB | 0.34 → 2.52 GB |
| 512 token 时解码，tok/s | 321 | 146 |
| 8,192 token 时解码，tok/s | 293 | 93 |
| BFCL v4，1,298 次调用 | 37.8 | 12.6 |
| BFCL v4，简单 Python | 43.8 | 1.8 |
| BFCL v4，live simple | 27.9 | 0.4 |
| R 集，362 个带卡片与引擎工具的智能体任务 | 137 | 11 |
| IFEval，提示级与指令级严格 | 31.7 | 38.5 |
| ARC-Easy，acc_norm | 38.6 | 49.1 |
| ARC-Challenge，acc_norm | 24.2 | 34.0 |
| MMLU，acc_norm | 26.8 | 32.0 |
| HellaSwag，acc_norm | 31.9 | 56.7 |

速度与内存：cortiq 0.9.27，两者均为 Q8_2f 文件，MacBook Air M4 GPU，三次取中位数。BFCL：Embryo F16 和 SmolLM2 Q8_2f 使用相同的提示格式和判定器。R 集、IFEval 与知识测试：两者均为 F16 文件，使用同一评测框架。IFEval 使用 Google 的检查器，知识测试采用 cloze（acc_norm）。Embryo 训练时接触过 R 集所用的协议。SmolLM2 在知识测试与 IFEval 上领先。

已向 USPTO 提交的美国专利申请：No. 19/452,440（2026 年 1 月 19 日）、No. 19/731,402（2026 年 7 月 6 日）、No. 19/738,763（2026 年 7 月 13 日）。名称和专利授权见 [PATENTS.md](https://github.com/infosave2007/cmf/blob/master/PATENTS.md)。
