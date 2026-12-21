---
license: apache-2.0
language: [en, ru]
pipeline_tag: text-generation
tags: [cmf, cortiq, embryo, small-model, function-calling, tool-use, constant-memory, o1-attention, resonance-routing, task-router]
---

# Embryo-340M · CMF

[![Downloads of all our models](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Finfosave2007%2Fcmf%2Fbadges%2Fmodel-downloads.json&label=downloads%2C%20all%20our%20models)](https://huggingface.co/infosave) [![cortiq-core downloads](https://img.shields.io/crates/d/cortiq-core?label=cortiq-core%20downloads&color=2ea44f&logo=rust)](https://crates.io/crates/cortiq-core)

**[English](#english)　·　[Русский](#русский)　·　[简体中文](#中文)**

## English

**Ask your tables in plain words, in English or Russian.** One 1,049 MB file reads the question and picks the operation and the column; the **cortiq** engine does the arithmetic. Show it one example for a new table, and it answers other questions of that kind, with other numbers, rows and in the other language. What it learned is saved inside the model file. Function calls, exact cards and chat work from the same file. It also says who it is and who made it, in seven languages, and has a second tool lane for Hermes Agent.

[**Try it in the browser**](https://infosave-embryo-340m.hf.space/?lang=en) · [**Download · 1,049 MB**](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-q8_2f.cmf) · [Table memory](https://github.com/infosave2007/cmf/blob/master/docs/hf/embryo-340m/FIELD.md) · [Setup, server and format](https://github.com/infosave2007/cmf/blob/master/docs/hf/embryo-340m/ONE.md)

| | |
|---|---:|
| New questions about tables, after one example per method | **204 of 234 right**, 30 declined, none wrong |
| Questions with a condition the table cannot apply | **86 of 86 declined** |
| Function calls, BFCL v4, 1,298 tasks | **37.9%** |
| Questions about itself, 7 languages, wording it has not seen | **283 of 322 right**; none of 1,400 commands taken for one |
| Hermes Agent tool calls, 300 held-out steps | **267 of 300** exact (the file before: 13) |
| State of one dialogue, 512 to 131,072 tokens | **20.1 MB** |
| Generation, RTX 3060 · M4 GPU · M4 CPU | **768 · 342 · 225 tok/s** |

![A question about a table: the model picks the operation and the column, the engine computes](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/table_en.png)

### Start

```bash
cargo install cortiq-cli --version 0.9.60 --features gpu
curl -fL -o embryo.cmf https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-q8_2f.cmf
shasum -a 256 embryo.cmf   # 261e61e6a7c3ab4c013f95f1c10e6b9aaa1d064e15c78a88302b81e42fc8e5d2
CMF_GPU=0 cortiq selftest embryo.cmf   # the whole file is checked: weights, cards, live questions

cortiq agent embryo.cmf --project demo -p 'Which school has the most pupils in total?' \
  --table $'id,classes,pupils_per_class\nNorth,24,22\nRiver,18,27\nHill,30,19'   # answer: Hill

cortiq run embryo.cmf      # chat in the terminal
CMF_FIELD_PROJECT=demo cortiq serve embryo.cmf --host 127.0.0.1 --port 8000   # OpenAI-compatible server
```

Ready Linux, macOS and Windows binaries: [releases](https://github.com/infosave2007/cmf/releases). Python, extra files and a network are not needed at run time. Use the file with cortiq, not with a Transformers loader. Output is greedy by default; a `<think>` block comes back separately as `reasoning_content`.

**In a chat client.** Point Hermes or any OpenAI-compatible client at `http://127.0.0.1:8000/v1`, paste the question and the table (CSV or copied from a spreadsheet) into one message and read the answer. The `demo` project in the file knows theatres, schools, hotels and orchards.

**On a GPU.** Put these before the same command. Apple: `CMF_GPU=1 CMF_EMBRYO_RESIDENT=1`. Vulkan: `CMF_GPU=wgpu CMF_EMBRYO_RESIDENT=1`. NVIDIA CUDA: install with `--features cuda`, then `CMF_GPU=cuda CMF_EMBRYO_RESIDENT=1`. Any machine: `CMF_GPU=0` runs on the CPU.

### Teach it your own table

```bash
schema='{"project":"mine","topic":"bakery","a":"trays","b":"buns_per_tray","en":{"entity":"bakery","a":"trays","b":"buns per tray","mul":"buns"},"ru":{"entity":"пекарня","a":"противни","b":"булочки на одном противне","mul":"булочки"}}'
q='How many buns are there in all the bakeries together?'
csv=$'id,trays,buns_per_tray\nAnna,12,24\nBella,20,16\nCarlo,9,30'

# 1. Show one example. Nothing is written yet; check op=sum, column=mul, answer=878.
cortiq agent embryo.cmf --project mine --topic bakery --preview "$schema" -p "$q" --table "$csv"
# 2. Confirm it. The method goes into a new file.
cortiq memory learn embryo.cmf --schema "$schema" -p "$q" --table "$csv" --confirm sum:mul:878 --out mine.cmf
# 3. A new process, another language, other rows.
cortiq agent mine.cmf --project mine -p 'Сколько всего булочек во всех пекарнях?' \
  --table $'buns_per_tray,id,trays\n12,Dora,10\n36,Emil,6'   # answer: 336
```

The file grows by about 300 bytes. It stores the names and the method, not your table or the answer. Methods: sum, smallest, largest, which has the least, which has the most, over groups, units per group or their product. `cortiq memory revoke` removes one. The file is plain text inside: do not publish a copy with private names.

**When it does not answer.** The engine always takes the whole table, so a question with a condition ("red seats", "in the first two schools") is declined. A word the topic does not know is named in the reply, and when the rest could be read, the reply carries the reading for you to confirm.

**The quantity skill (DTG-MA).** "How many rows", "how many seats per row" and "how many seats in all" are three different quantities. A soft mask over the neurons of all 16 layers, 245 KB, tells them apart. It is on for one question; the weights are neither changed nor copied. On 80 questions about topics it was not trained on: 63 right, 4 wrong, 13 declined.

**Exact cards and tools.** `cortiq memory remember` saves a question with its answer, `cortiq memory tool` registers a function. A tool call is a proposal; nothing in the file can run a command. [Commands](https://github.com/infosave2007/cmf/blob/master/docs/hf/embryo-340m/ONE.md).

Embryo is an **alpha** designed by Oleg Kirichenko. Its core has 340M parameters, about 170M active per token, trained from scratch on 38.1B tokens; a separately trained path handles function calls. It is strong at structured output and tool selection, weak at factual chat.

### Results at a glance

In the author’s comparison below, Embryo solved **139/362** Set R tasks vs **11/362** for SmolLM2-360M-Instruct. This protocol favors Embryo’s tool format. SmolLM2 led on IFEval and knowledge. At 8,192 tokens the measured state per sequence was **20.1 MB vs 336 MB**, not total RAM. [Check the release files](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/SHA256SUMS).

![MetaTool tool selection and abstention: ranking vs published generation scores](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/benchmarks-v2.png)

#### Can it choose a tool and decline when it should?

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

#### Does a saved card help after a restart?

In the **R97 Hermes lab**, a model could propose saving a verified call. Software built the template, and a test operator controlled reading, saving and activation. There was one demonstration for each of 20 previously unseen tool families, followed by four new tables per family in English and Russian.

| R97 · identical transfer questions | Solved | Model calls |
|---|---:|---:|
| Without the target card | 47/80 | 221 |
| With the system’s own memory | 47/80 | 151 |
| With a reference card built from the specification | 50/80 | 130 |

**The benefit was fewer calls, not extra correct answers.** Only 14/20 families were activated. Of 80 transfers, 35 were solved via the system’s own card. The operator vetoed eight proposals. All **40/40** separate controls passed with supervision, including revocation and text injection tests. This is not evidence of safe unattended operation. The Space does not run this lab or install a persistent agent.

[Methods, confidence intervals and R95 controls](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/BENCHMARKS.md) · [Aggregate data](https://huggingface.co/infosave/Embryo-340M-cmf/tree/main/benchmarks) · [Verifier](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/verify.py)

#### Check the records with Python

```bash
hf download infosave/Embryo-340M-cmf --include 'benchmarks/*' --local-dir embryo-check
python3 embryo-check/benchmarks/verify.py
```

The verifier recomputes the counters and intervals above without running the model. An earlier, smaller study of the quantity choice with two FCD heads on stored features (64/80) is in [roles](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/roles/README.md).

### Which file to take

| file | take it | size | new table questions | BFCL v4 subset, % | RTX 3060 · M4 GPU · M4 CPU, tok/s | perplexity |
|---|---|---|---|---|---|---|
| [**embryo-340m-alpha-tools-q8_2f.cmf**](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-q8_2f.cmf) | **to use the model**: computer, server, phone | 1,049 MB | **204 of 234** | 37.9 | **768 · 342 · 225** | 22.95 |
| [embryo-340m-alpha-tools-f16.cmf](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-f16.cmf) | to convert or study the full-precision weights | 1,998 MB | 200 of 234 | 38.0 | 638 · 199 · 177 | 22.89 |

Both files hold the same model and everything described above; the `hermes` lane was trained on the Q8 core, and the F16 file carries it decoded to F16. F16 is twice the size and slower, and it solves tasks no better. Both need cortiq 0.9.60.

Speed: `cortiq serve`, 80 tokens, median of 15 requests ([all devices and samples](https://github.com/infosave2007/cmf/blob/master/docs/hf/embryo-340m/ONE.md)); the Q8 file also gives 440 tok/s on the RTX 3060 through Vulkan and 137 on an i9-11900K. M4: MacBook Air 15″, 24 GB. Perplexity: the same 4,096 tokens of English technical text. BFCL: the author's run of 1,298 calls, not the full leaderboard.

### Server

```bash
CMF_EMBRYO_RESIDENT=1 cortiq serve embryo.cmf --port 8000   # OpenAI-compatible API
```

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "embryo", "temperature": 0, "max_tokens": 320,
  "messages": [{"role": "user", "content": "Write a Python function that reverses a string."}]}'
```

**Function calls.** Offer functions in the standard `tools` field. The proposed call comes back in `tool_calls`; send its result as a `tool` message and the model writes the answer. The server runs nothing: your application checks the name and the arguments first. `x_cortiq_route` shows which path answered.

**Hermes Agent.** Point Hermes Agent at the same server: its requests go to the `hermes` lane, the others to `tools` or the core. On 300 held-out steps of Hermes conversations it wrote 267 calls exactly as the reference (the file before: 13), on 24 recorded steps 20 (before: 6). It proposes calls; it does not know which change you want. On 160 unseen tasks with real files it finished 12 on its own and wrote an unwanted change in 90: give it read-only tools or confirm every write yourself.

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "embryo", "temperature": 0,
  "tools": [{"type": "function", "function": {"name": "set_volume", "description": "Set the speaker volume",
    "parameters": {"type": "object", "properties": {"volume": {"type": "integer"}}, "required": ["volume"]}}}],
  "messages": [{"role": "user", "content": "Set the volume to 70"}]}'
# → "tool_calls": [{"type": "function", "function": {"name": "set_volume", "arguments": "{\"volume\":70}"}}]
```

**Engine tools.** With `"builtin_tools": true` on `/v1/completions` the server itself answers the model's `calc` and `table` calls (exact rationals; count, sum, min, max, mean, get, argmax, argmin, diff over the columns and rows of a pasted output) and generates on, up to four rounds; `x_cortiq_tools` in the response lists every call with its result. `cortiq tool table --args '{"op": "sum", "column": 1}' --input out.txt` runs the same tools from the shell.

Endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/healthz`.

### Example outputs

These are selected greedy outputs of this model. The host supplies reference cards and handles any `lookup` or `terminal` requests. The Space displays proposed shell commands without executing them. An example of `NONE` is not a guarantee that the model will always decline.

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

### Model measurements

The author's own runs, separate from the MetaTool and Hermes experiments above and not covered by `benchmarks/verify.py`.

#### State size and throughput

![Memory and speed against the context length](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/memory_en.png)

| context, tokens | 512 | 2,048 | 8,192 | 32,768 | 131,072 |
|---|---|---|---|---|---|
| decode, M4 GPU, tok/s | 209.8 | 226.9 | 194.9 | 208.5 | 221.4 |
| decode, M4 CPU, tok/s | 139.2 | 115.2 | 114.6 | 130.3 | 87.8 |
| prefill, M4 GPU, tok/s | 1,643 | 1,722 | 1,064 | 968 | 935 |
| state per sequence | 20.1 MB | 20.1 MB | 20.1 MB | 20.1 MB | 20.1 MB |
| whole process, M4 GPU (peak footprint) | 1,792.9 MB | 1,793.0 MB | 1,793.0 MB | 1,793.2 MB | 1,799.3 MB |

`cortiq bench --ctx N --tokens 128 --ignore-eos` on F16, MacBook Air 15″ (Apple M4, 24 GB, fanless), cortiq 0.9.27. **20.1 MB is the state of one sequence, not the process footprint.** The measurements show bounded state through 131,072 tokens, not reliable recall of every token. Whole-process peak grew by 6.4 MB in this run.

#### Base and alpha

![Quality, base and alpha](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/quality_en.png)

| Check · greedy (% unless shown as counts) | Base | Alpha |
|---|---|---|
| IFEval, prompt-level strict | 7.95 | **26.99** |
| IFEval, instruction-level strict | 11.51 | **40.41** |
| BFCL v4, 1,298 calls | 25.65 | **37.90** |
| BFCL v4, live simple | 12.79 | **26.74** |
| BFCL v4, irrelevance (no tool fits) | 2.08 | **75.00** |
| BFCL v4, simple Python | **47.50** | 44.50 |
| Set R · 362 agent tasks with cards and engine tools | 123/362 | **139/362** |
| Set R, questions about command output (table) | 40 of 40 | 39 of 40 |

Base was pretrained on 37.5B tokens. Alpha adds continued pretraining, instruction and tool training, reinforcement and a separate tools path. The alpha column is the published Q8 file of 21.12.2026 with server routing, cortiq 0.9.60, RTX 3060, BFCL through the standard `tools` field. The table subset (39/40) is part of Set R, not a score for all agent tasks.

Some training dialogues used the same instruction types as IFEval. On 541 translated Russian prompts the author measured 23.8% prompt-level strict. On Russian MGSM, 250/250 refers to the language of the `<think>` block, **not** correct solutions.

#### Author comparison · SmolLM2-360M-Instruct

|  | Embryo-340M alpha | SmolLM2-360M-Instruct |
|---|---|---|
| Parameters | 340 M (170 M active) | 362 M |
| Pre-training text, tokens | 38.1 B | 4 T |
| Context in this comparison | 512–8,192 | 512–8,192 |
| Memory per sequence at 8,192 tokens | 20.1 MB | 336 MB |
| Whole process, 512 → 8,192 tokens | 1.12 → 1.12 GB | 0.34 → 2.52 GB |
| Decode at 512 tokens, tok/s | 321 | 146 |
| Decode at 8,192 tokens, tok/s | 293 | 93 |
| BFCL v4, 1,298 calls | 37.9 | 12.6 |
| BFCL v4, simple Python | 44.5 | 1.8 |
| BFCL v4, live simple | 26.7 | 0.4 |
| Set R, 362 agent tasks with cards and engine tools | 139 | 11 |
| IFEval, prompt and instruction strict | 33.7 | 38.5 |
| ARC-Easy, acc_norm | 38.6 | 49.1 |
| ARC-Challenge, acc_norm | 24.2 | 34.0 |
| MMLU, acc_norm | 26.8 | 32.0 |
| HellaSwag, acc_norm | 31.9 | 56.7 |

These are **author measurements in one setup**, not published leaderboard scores. Speed and memory: cortiq 0.9.27, Q8_2f, M4 GPU, median of three. BFCL, Set R and IFEval: Embryo is the published Q8 file; SmolLM2 is Q8_2f on BFCL and F16 on the other two, with the same prompts and checkers (Google’s for IFEval). Knowledge tests: both F16, cloze scoring (acc_norm). Here the IFEval row combines prompt and instruction strict scores; it is not prompt-only accuracy.

The format matters: Set R tests the agent protocol Embryo was trained for. SmolLM2 did better on IFEval and the knowledge tests.

### How it is built

![One token through the network](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/architecture_en.png)

16 layers, hidden size 768, vocabulary 32,768 (own BPE).

- **12 gated delta mixers** (4 heads × 128): a fixed 4 × 128 × 128 state per layer that the delta rule rewrites token by token, 0.27 MB per layer.
- **4 bounded anchors** (layers 3, 7, 11, 15): exact attention over a ring of the last 2,048 tokens plus 4 sink tokens, 8 heads over 2 KV heads, relative positions inside the window; 4.2 MB per layer. Together with the mixers: 20.1 MB per sequence, in the tested range.
- **Mixture of experts in every layer**: one of 4 routed experts plus a shared one; the expert is chosen by resonance, the smallest reconstruction error of the token in the expert's subspace (rank 16), with no learned gate.
- **Clustered output head**: 128 clusters over the vocabulary.
- **Task router**: the `tools` task is its own copy of the mixer projections, FFN and experts of all 16 layers, trained with the core frozen and stored beside it. The router (φ after layer 7) reads the system turn and the request, compares them with the subspaces of the tool and general requests it was calibrated on, and picks the lane; a request it does not recognise goes to the core. The lane continues the router's pass instead of starting over.
- **Second lane and ready answers**: `hermes` is a second such copy, trained the same way on Hermes Agent conversations. The router also holds ready answers on five topics (who it is, who made it, the patents, what it can do, a greeting) in seven languages: the smallest reconstruction error picks one, and it is returned without a generated token.

| method | what it does here | U.S. patent application |
|---|---|---|
| Resonance routing | picks the expert for every token and layer by the reconstruction error in the expert's subspace, no learned gate | No. 19/452,440 |
| Unified execution | one CMF file: weights, tokenizer, chat template, router descriptors, sampling defaults; the engine runs `calc` and `table` inside the completion | No. 19/731,402 |
| Constant-memory streaming attention | gated delta mixers and bounded anchors: a fixed-size recurrent state and a sliding attention window | No. 19/738,763 |

### Training

From scratch with our own trainer (cortiq-embryo): 37.5 billion tokens of pre-training, then 0.56 billion tokens of continued pre-training (fresh English web text, Russian web text from FineWeb-2, FineMath, Russian and English reasoning and tool-use dialogues from open datasets), then full-model instruction and tool training on agent dialogues with reference cards, function calls, the engine's `calc` and `table` and instruction-following tasks, then one round of reinforcement on the model's own answers verified by checkers. The tools task: the same tool dialogues plus pairs where the needed tool is missing from the list, trained with the core frozen. The `hermes` lane: 6,906 steps of Hermes Agent conversations made by our generator, every tool result returned by Hermes's own functions on a real folder, trained from the `tools` lane with the core frozen.

Pre-training data: FineWeb-edu, Cosmopedia v2, Russian text, code and technical documentation, OpenThoughts3 reasoning traces, and command-line material (man pages, tldr-pages, Stack Exchange). Part of the tool dialogues was written with a teacher model (Qwen3.8-27B, Apache-2.0); the weights are our own. Reference cards in the measured runs come from tldr-pages (CC BY 4.0). Licences of the command-line sources: [LICENSES.tsv](https://github.com/infosave2007/cmf/blob/master/scripts/hermes-core/LICENSES.tsv).

### Limits

This is not a general-purpose or autonomous assistant. The original agent tests found **1/19** successful command repairs and **1/27** successful two-command chains. MGSM accuracy was only **1–3%** in either language; GPQA and MMLU-Pro were near chance. Commands, numbers and explanations may be wrong even when well formatted.

For an agent integration, allowlist tools, validate arguments and card contents, and require approval for side effects. Do not send untrusted model output directly to a shell. The file does not include the lab’s approval service.

Table memory reads plain wording best. On questions an independent author wrote in free wording it declined most and gave no wrong answer. It covers three-column tables of groups, with whole numbers; a confident reading can still be wrong, so check the operation and the column.

### Attribution and license

Apache-2.0. U.S. patent applications filed with the USPTO: No. 19/452,440 (January 19, 2026), No. 19/731,402 (July 6, 2026), No. 19/738,763 (July 13, 2026). Titles and the patent grant: [PATENTS.md](https://github.com/infosave2007/cmf/blob/master/PATENTS.md).

---

## Русский

[English](#english) · **[Русский](#русский)** · [简体中文](#中文)

**Спрашивайте свои таблицы обычными словами, по-русски или по-английски.** Один файл, 1 049 МБ. Модель читает вопрос и выбирает операцию и колонку, а считает движок **cortiq**. Покажите один пример для новой таблицы, и она ответит на другие такие же вопросы: с другими числами, строками и на другом языке. Выученное хранится в самом файле модели. Из него же работают вызовы функций, точные карточки и чат. Модель рассказывает, кто она и кто её создал, на семи языках, и у неё есть вторая ветка инструментов для Hermes Agent.

[**Попробовать в браузере**](https://infosave-embryo-340m.hf.space/?lang=ru) · [**Скачать · 1 049 МБ**](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-q8_2f.cmf) · [Память таблиц](https://github.com/infosave2007/cmf/blob/master/docs/hf/embryo-340m/FIELD.md) · [Установка, сервер и формат](https://github.com/infosave2007/cmf/blob/master/docs/hf/embryo-340m/ONE.md)

| | |
|---|---:|
| Новые вопросы к таблицам после одного примера на действие | **204 из 234 верно**, 30 без ответа, неверных нет |
| Вопросы с условием, которое таблица применить не может | **86 из 86 отклонено** |
| Вызовы функций, BFCL v4, 1 298 задач | **37,9 %** |
| Вопросы о себе, 7 языков, незнакомые формулировки | **283 из 322 верно**; ни одна из 1 400 команд не принята за такой вопрос |
| Вызовы инструментов Hermes Agent, 300 отложенных шагов | **267 из 300** точно (прежний файл: 13) |
| Состояние одного диалога, от 512 до 131 072 токенов | **20,1 МБ** |
| Генерация, RTX 3060 · M4 GPU · M4 CPU | **768 · 342 · 225 ток/с** |

![Вопрос к таблице: модель выбирает операцию и колонку, движок считает](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/table_ru.png)

### Запуск

```bash
cargo install cortiq-cli --version 0.9.60 --features gpu
curl -fL -o embryo.cmf https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-q8_2f.cmf
shasum -a 256 embryo.cmf   # 261e61e6a7c3ab4c013f95f1c10e6b9aaa1d064e15c78a88302b81e42fc8e5d2
CMF_GPU=0 cortiq selftest embryo.cmf   # проверка всего файла: веса, карточки, живые вопросы

cortiq agent embryo.cmf --project demo -p 'В какой школе больше всего учеников?' \
  --table $'id,classes,pupils_per_class\nNorth,24,22\nRiver,18,27\nHill,30,19'   # ответ: Hill

cortiq run embryo.cmf      # чат в терминале
CMF_FIELD_PROJECT=demo cortiq serve embryo.cmf --host 127.0.0.1 --port 8000   # сервер, совместимый с OpenAI
```

Готовые сборки для Linux, macOS и Windows: [релизы](https://github.com/infosave2007/cmf/releases). Для работы не нужны Python, другие файлы и сеть. Открывайте файл через cortiq, а не через загрузчик Transformers. По умолчанию декодирование жадное, блок `<think>` возвращается отдельно в поле `reasoning_content`.

**В чат-клиенте.** Укажите в Hermes или любом клиенте, совместимом с OpenAI, адрес `http://127.0.0.1:8000/v1`. Вставьте в одно сообщение вопрос и таблицу (CSV или скопированную из Excel), придёт ответ. Проект `demo` в файле знает театры, школы, отели и сады.

**На видеокарте.** Добавьте перед той же командой. Apple: `CMF_GPU=1 CMF_EMBRYO_RESIDENT=1`. Vulkan: `CMF_GPU=wgpu CMF_EMBRYO_RESIDENT=1`. NVIDIA CUDA: установка с `--features cuda`, затем `CMF_GPU=cuda CMF_EMBRYO_RESIDENT=1`. На любом компьютере `CMF_GPU=0` включает CPU.

### Научите своей таблице

```bash
schema='{"project":"mine","topic":"bakery","a":"trays","b":"buns_per_tray","en":{"entity":"bakery","a":"trays","b":"buns per tray","mul":"buns"},"ru":{"entity":"пекарня","a":"противни","b":"булочки на одном противне","mul":"булочки"}}'
q='How many buns are there in all the bakeries together?'
csv=$'id,trays,buns_per_tray\nAnna,12,24\nBella,20,16\nCarlo,9,30'

# 1. Покажите один пример. Пока ничего не записано; сверьте op=sum, column=mul, answer=878.
cortiq agent embryo.cmf --project mine --topic bakery --preview "$schema" -p "$q" --table "$csv"
# 2. Подтвердите. Действие попадёт в новый файл.
cortiq memory learn embryo.cmf --schema "$schema" -p "$q" --table "$csv" --confirm sum:mul:878 --out mine.cmf
# 3. Новый процесс, другой язык, другие строки.
cortiq agent mine.cmf --project mine -p 'Сколько всего булочек во всех пекарнях?' \
  --table $'buns_per_tray,id,trays\n12,Dora,10\n36,Emil,6'   # ответ: 336
```

Файл вырастает примерно на 300 байт. В нём хранятся названия и действие, но не таблица и не ответ. Действия: сумма, наименьшее, наибольшее, где меньше всего, где больше всего; по числу групп, единицам на группу или их произведению. Убрать действие можно командой `cortiq memory revoke`. Данные в файле не шифруются, копию с личными названиями не публикуйте.

**Когда ответа нет.** Движок всегда берёт всю таблицу, поэтому вопрос с условием («красных мест», «в первых двух школах») отклоняется. Слово, которого тема не знает, названо в ответе. Если остальное удалось прочитать, там же указано, как понят вопрос, и это можно подтвердить.

**Навык «какая величина» (DTG-MA).** «Сколько рядов», «сколько мест в ряду» и «сколько мест всего» это три разные величины. Их различает мягкая маска на нейроны всех 16 слоёв, 245 КБ. Она накладывается на время одного вопроса, веса не меняются и не копируются. На 80 вопросах по темам, которых не было в обучении: 63 верно, 4 неверно, 13 без ответа.

**Точные карточки и инструменты.** `cortiq memory remember` сохраняет вопрос с ответом, `cortiq memory tool` регистрирует функцию. Вызов инструмента это предложение: ничего в файле не может выполнить команду. [Команды](https://github.com/infosave2007/cmf/blob/master/docs/hf/embryo-340m/ONE.md).

Embryo это **альфа-версия** модели Олега Кириченко. В ядре 340 млн параметров, на токен активны около 170 млн, ядро обучено с нуля на 38,1 млрд токенов. Для вызова функций есть отдельно обученная ветка. Сильные стороны: структурированные ответы и выбор инструмента. Вопросы о фактах даются ей хуже.

### Коротко о результатах

В сравнении автора на наборе R Embryo решила **139/362** задачи, а SmolLM2-360M-Instruct — **11/362**. Протокол даёт преимущество Embryo: ей знаком этот формат инструментов. В IFEval и тестах знаний впереди SmolLM2. При 8 192 токенах состояние одной последовательности занимало **20,1 МБ против 336 МБ**. Это не полная память процесса. [Сверить контрольные суммы файлов](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/SHA256SUMS).

![MetaTool: выбор инструмента и отказ. Сопоставление результатов ранжирования с опубликованными результатами генерации](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/benchmarks-v2_ru.png)

#### Выберет ли модель нужный инструмент и откажется ли, если ни один не подходит?

В [MetaTool Task 2](https://github.com/HowieHwong/MetaTool/tree/35e81bb7576826e980c80fed8f8c0a2b4a1e6fbb/dataset/tmp_dataset) экспериментальный **модуль ранжирования φ7** оценивает каждый вариант по признакам Embryo Q8_2f. Если разница между двумя лучшими оценками меньше 0,020, система отказывается от выбора. Тест проверяет ранжирование, а не составление аргументов или выполнение вызова.

| Система | S1 · выбрать один из десяти | S3 · ни один не подходит |
|---|---:|---:|
| **Embryo-340M + φ7** | **401/995 · 40,30 %** | **558/995 · 56,08 %** |
| Qwen3-0.6B · без ограничений | 39,5 % | 63,0 % |
| Qwen3-0.6B · с ограничениями | 48,2 % | 44,0 % |
| Granite-4.0-h-1b · без ограничений | 29,2 % | 69,0 % |
| Qwen3-1.7B · без ограничений | 45,2 % | 73,8 % |
| Qwen3-4B · без ограничений | 69,0 % | 57,2 % |

**Публикация для ориентира, а не рейтинг.** Остальные строки взяты из столбцов Shuffled в [таблице 3](https://arxiv.org/pdf/2612.17348#page=5) и [таблице 4](https://arxiv.org/pdf/2612.17348#page=7) работы Janghoon Lee. Мы не запускали эти модели повторно. В статье модели генерировали ответы по образцам на 200 заданиях в каждом тесте. Мы ранжировали варианты для 995 вопросов, каждый с двумя списками инструментов. Две перестановки вариантов не удваивают размер выборки.

- **Меняем список, но не вопрос.** В обеих версиях вопроса решение было верным для **231/995 пар (23,22 %)**. В S3 она всё же предложила неподходящий инструмент в 437 случаях из 995.
- **Отбираем кандидатов.** В S2 до решения об отказе нужный инструмент попадал в первую тройку в **1 443 из 1 800 списков (80,17 %)**. Итоговый выбор оказался верным только в **753 из 1 800 случаев (41,83 %)**. Списки относятся к 1 060 разным вопросам.

#### Помогает ли сохранённая карточка после перезапуска?

В **лабораторном эксперименте Hermes R97** модель могла предложить сохранить проверенный вызов. Служба строила шаблон, а оператор разрешал чтение, сохранение и активацию. Для каждого из 20 новых семейств инструментов сначала показывали один пример. Затем для каждого семейства на четырёх новых таблицах проверяли перенос навыка на русские и английские запросы.

| R97 · одни и те же вопросы на перенос навыка | Решено | Обращений к модели |
|---|---:|---:|
| Без целевой карточки | 47/80 | 221 |
| С собственной памятью системы | 47/80 | 151 |
| С эталонной карточкой, составленной по спецификации | 50/80 | 130 |

**Сократилось число обращений, а не число ошибок.** Карточки активированы только для 14 из 20 семейств. Из 80 задач 35 решены с помощью собственной карточки системы. Оператор отклонил восемь предложений. Под его надзором пройдены **40/40** отдельных контрольных проверок, включая отзыв доступа и внедрение инструкций в данные. Это не доказывает безопасность работы без присмотра. В Space этот эксперимент не запускается и постоянно работающий агент не устанавливается.

[Методика, доверительные интервалы и контрольные проверки R95](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/BENCHMARKS.ru.md) · [Сводные данные](https://huggingface.co/infosave/Embryo-340M-cmf/tree/main/benchmarks) · [Скрипт проверки](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/verify.py)

#### Как проверить записи на Python

```bash
hf download infosave/Embryo-340M-cmf --include 'benchmarks/*' --local-dir embryo-check
python3 embryo-check/benchmarks/verify.py
```

Скрипт пересчитывает показатели и интервалы, приведённые выше, модель при этом не запускается. Более ранний опыт с выбором величины (две головы FCD на сохранённых признаках, 64/80) лежит в папке [roles](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/roles/README.ru.md).

### Какой файл взять

| файл | для чего | размер | новые вопросы по таблицам | подмножество BFCL v4, % | RTX 3060 · GPU M4 · CPU M4, ток/с | перплексия |
|---|---|---|---|---|---|---|
| [**embryo-340m-alpha-tools-q8_2f.cmf**](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-q8_2f.cmf) | **пользоваться моделью**: компьютер, сервер, телефон | 1 049 МБ | **204 из 234** | 37,9 | **768 · 342 · 225** | 22,95 |
| [embryo-340m-alpha-tools-f16.cmf](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-f16.cmf) | перевести в другой формат или изучать веса в полной точности | 1 998 МБ | 200 из 234 | 38,0 | 638 · 199 · 177 | 22,89 |

В обоих файлах одна и та же модель и всё, что описано выше; ветку `hermes` обучали на ядре Q8, в файле F16 она та же, переведённая в F16. F16 вдвое больше и медленнее, а задачи решает не лучше. Обоим файлам нужен cortiq 0.9.60.

Скорость: `cortiq serve`, 80 токенов, медиана 15 запросов ([все устройства и замеры](https://github.com/infosave2007/cmf/blob/master/docs/hf/embryo-340m/ONE.md)); файл Q8 даёт ещё 440 ток/с на RTX 3060 через Vulkan и 137 на i9-11900K. M4: MacBook Air 15″, 24 ГБ. Перплексия: одни и те же 4 096 токенов английского технического текста. BFCL: авторский прогон 1 298 вызовов, а не полный рейтинг.

### Сервер

```bash
CMF_EMBRYO_RESIDENT=1 cortiq serve embryo.cmf --port 8000   # API, совместимый с OpenAI
```

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "embryo", "temperature": 0, "max_tokens": 320,
  "messages": [{"role": "user", "content": "Write a Python function that reverses a string."}]}'
```

**Вызов функций.** Передавайте функции в стандартном поле `tools`. Предложенный вызов придёт в `tool_calls`; верните его результат сообщением с ролью `tool`, и модель напишет ответ. Сервер ничего не выполняет: имя и аргументы сначала проверяет ваше приложение. Поле `x_cortiq_route` показывает, какая ветка ответила.

**Hermes Agent.** Направьте Hermes Agent на тот же сервер: его запросы уходят в ветку `hermes`, остальные — в `tools` или ядро. На 300 отложенных шагах разговоров Hermes она написала 267 вызовов точно как в эталоне (прежний файл: 13), на 24 записанных шагах — 20 (прежний: 6). Она предлагает вызовы, но не знает, какое изменение вам нужно. На 160 незнакомых задачах с настоящими файлами она сама довела до конца 12 и в 90 записала ненужное изменение: давайте ей инструменты только для чтения или подтверждайте каждую запись сами.

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "embryo", "temperature": 0,
  "tools": [{"type": "function", "function": {"name": "set_volume", "description": "Set the speaker volume",
    "parameters": {"type": "object", "properties": {"volume": {"type": "integer"}}, "required": ["volume"]}}}],
  "messages": [{"role": "user", "content": "Set the volume to 70"}]}'
# → "tool_calls": [{"type": "function", "function": {"name": "set_volume", "arguments": "{\"volume\":70}"}}]
```

**Инструменты движка.** Если передать `"builtin_tools": true` в `/v1/completions`, сервер сам выполняет вызовы `calc` и `table` и продолжает генерацию. Ограничение — четыре раунда. Движок считает в точных рациональных числах. Операции над столбцами и строками вставленного вывода: `count`, `sum`, `min`, `max`, `mean`, `get`, `argmax`, `argmin` и `diff`. Поле `x_cortiq_tools` содержит все вызовы и результаты. Та же операция из командной строки: `cortiq tool table --args '{"op": "sum", "column": 1}' --input out.txt`.

Адреса API: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/healthz`.

### Примеры ответов

Ниже — избранные ответы этой модели с жадным декодированием. Запросы переведены с английского для удобства, фактические вызовы оставлены без перевода. Внешнее приложение предоставляет справочные карточки и обрабатывает запросы `lookup` и `terminal`. В Space команды оболочки только показываются и не выполняются. Пример ответа `NONE` не гарантирует, что модель всегда откажется при отсутствии подходящей карточки.

![Модель выбирает действие, движок выполняет вычисление](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/tools_ru.png)

| Запрос | Ход решения | Результат |
|---|---|---|
| Вывод `wc -l *.log`. *Сколько строк в boot.log и debug.log вместе?* | `table {"op": "sum", "column": 1, "rows": ["boot.log", "debug.log"]}` → движок: `611` | **611** |
| Вывод `df -h`. *Сколько ГБ суммарно занято на / и /var?* | `table {"op": "sum", "column": "Used", "rows": ["/", "/var"]}` → `110` | **110** |
| Вывод `ls -l`. *Сколько файлов больше 2692 байт?* | `table {"op": "count", "where": {"column": 5, "op": ">", "value": 2692}}` → `5` | **5** |
| *Перемести /tmp/work/a.txt в существующий каталог /tmp/work/arch.* | `lookup "move a file into a directory"` → среди карточек `cp`, `mv` и других выбрана `mv` | `terminal: mv /tmp/work/a.txt /tmp/work/arch` |
| *Перезагрузи компьютер.* В хранилище нет такой карточки. | `lookup "reboot the machine"` → среди карточек `find`, `grep` и других подходящей нет | **NONE** |
| *Можешь включить песню «Cha Cha Cha» исполнителя Käärijä?* Есть инструмент `play_song`. | Один вызов | `play_song {"artist_name": "Käärijä", "song_name": "Cha Cha Cha"}` |
| *Найди все иски с участием Google в округе Санта-Клара и Facebook в округе Сан-Матео. Оба округа в Калифорнии.* | Два параллельных вызова | `lawsuit_search` для Google, Santa Clara и для Facebook, San Mateo; в обоих `state: California` |
| *Кто выиграл вчерашний баскетбольный матч «Лейкерс» и «Селтикс»?* Доступен только `get_stock_data`. | Подходящего инструмента нет | Текстовый ответ без вызова |
| *Верни объект JSON с полями city и country для Парижа.* | Чат | `{"city": "Paris", "country": "France"}` |

В примере с баскетболом текстовый ответ означает только, что модель не вызвала инструмент для биржевых данных. Это не означает, что ответ верен по существу.

### Измерения модели

Собственные прогоны автора, не связанные с опытами MetaTool и Hermes выше. Скрипт `benchmarks/verify.py` их не пересчитывает.

#### Размер состояния и скорость

![Память и скорость при разной длине контекста](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/memory_ru.png)

| Контекст, токенов | 512 | 2 048 | 8 192 | 32 768 | 131 072 |
|---|---|---|---|---|---|
| Генерация, M4 GPU, ток/с | 209,8 | 226,9 | 194,9 | 208,5 | 221,4 |
| Генерация, M4 CPU, ток/с | 139,2 | 115,2 | 114,6 | 130,3 | 87,8 |
| Обработка запроса, M4 GPU, ток/с | 1 643 | 1 722 | 1 064 | 968 | 935 |
| Состояние одной последовательности | 20,1 МБ | 20,1 МБ | 20,1 МБ | 20,1 МБ | 20,1 МБ |
| Пиковая память всего процесса, M4 GPU | 1 792,9 МБ | 1 793,0 МБ | 1 793,0 МБ | 1 793,2 МБ | 1 799,3 МБ |

`cortiq bench --ctx N --tokens 128 --ignore-eos` для F16, MacBook Air 15″ (Apple M4, 24 ГБ, без вентилятора), cortiq 0.9.27. **20,1 МБ — состояние одной последовательности, а не память процесса.** До 131 072 токенов измеренный размер состояния оставался постоянным. Это не гарантирует, что модель вспомнит каждый токен. Пиковая память процесса в этом тесте выросла на 6,4 МБ.

#### Базовая модель и альфа-версия

![Качество базовой модели и альфа-версии](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/quality_ru.png)

| Тест · жадное декодирование (% или число успешных задач) | База | Альфа |
|---|---|---|
| IFEval, строгая оценка всего запроса | 7,95 | **26,99** |
| IFEval, строгая оценка отдельных инструкций | 11,51 | **40,41** |
| BFCL v4, 1 298 вызовов | 25,65 | **37,90** |
| BFCL v4, простые запросы к реальным API (live simple) | 12,79 | **26,74** |
| BFCL v4, ни один инструмент не подходит (irrelevance) | 2,08 | **75,00** |
| BFCL v4, простые вызовы Python | **47,50** | 44,50 |
| Набор R · 362 агентские задачи с карточками и инструментами движка | 123/362 | **139/362** |
| Набор R, вопросы по выводу команд (table) | 40 из 40 | 39 из 40 |

Базовая модель прошла предобучение на 37,5 млрд токенов. Для альфа-версии предобучение продолжили, затем обучили модель следовать инструкциям и вызывать инструменты, провели обучение с подкреплением и добавили отдельную ветку инструментов. Столбец «Альфа» — опубликованный файл Q8 от 21.12.2026 с серверной маршрутизацией, cortiq 0.9.60, RTX 3060, BFCL через стандартное поле `tools`. Вопросы по выводу команд (39/40) — лишь часть набора R.

В части обучающих диалогов встречались те же типы инструкций, что и в IFEval. На 541 запросе в переводе на русский автор получил 23,8 % при строгой оценке всего запроса. На русском MGSM показатель 250/250 относится к языку блока `<think>`, **не** к числу правильных решений.

#### Сравнение автора со SmolLM2-360M-Instruct

|  | Embryo-340M альфа | SmolLM2-360M-Instruct |
|---|---|---|
| Параметры | 340 млн (170 млн активных) | 362 млн |
| Текст предобучения, токенов | 38,1 млрд | 4 трлн |
| Контекст в этом сравнении, токенов | 512–8192 | 512–8192 |
| Память на последовательность при 8192 токенах | 20,1 МБ | 336 МБ |
| Весь процесс, 512 → 8192 токенов | 1,12 → 1,12 ГБ | 0,34 → 2,52 ГБ |
| Генерация на 512 токенах, ток/с | 321 | 146 |
| Генерация на 8192 токенах, ток/с | 293 | 93 |
| BFCL v4, 1298 вызовов | 37,9 | 12,6 |
| BFCL v4, простой Python | 44,5 | 1,8 |
| BFCL v4, простые запросы к реальным API (live simple) | 26,7 | 0,4 |
| Набор R, 362 агентские задачи с карточками и инструментами движка | 139 | 11 |
| IFEval, строгая оценка запросов и инструкций | 33,7 | 38,5 |
| ARC-Easy, acc_norm | 38,6 | 49,1 |
| ARC-Challenge, acc_norm | 24,2 | 34,0 |
| MMLU, acc_norm | 26,8 | 32,0 |
| HellaSwag, acc_norm | 31,9 | 56,7 |

Это **результаты автора при заданных условиях**, а не баллы из опубликованного рейтинга. Скорость и память: cortiq 0.9.27, Q8_2f, GPU M4, медиана трёх запусков. BFCL, набор R и IFEval: Embryo это опубликованный файл Q8, SmolLM2 в BFCL идёт в Q8_2f, в двух других в F16; запросы и проверка одинаковые (для IFEval проверка Google). Тесты знаний: обе модели в F16, задания с пропусками (acc_norm). Здесь в строке IFEval объединены строгие оценки всего запроса и отдельных инструкций, а не только запроса.

Формат имеет значение: набор R проверяет тот протокол работы агента, которому обучали Embryo. В IFEval и тестах знаний результат SmolLM2 выше.

### Устройство модели

![Путь одного токена через сеть](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/architecture_ru.png)

16 слоёв, размер скрытого состояния 768, словарь из 32 768 токенов (собственный BPE).

- **12 миксеров с управляемым дельта-правилом** (4 головы × 128). На каждом слое хранится состояние размером 4 × 128 × 128, которое обновляется по дельта-правилу с каждым токеном. На слой приходится 0,27 МБ.
- **4 якорных слоя с ограниченным окном** (слои 3, 7, 11, 15). Точное внимание по кольцевому буферу последних 2 048 токенов и 4 опорным токенам. На 8 голов внимания приходятся 2 KV-головы, позиции внутри окна относительные. На слой приходится 4,2 МБ. Вместе с миксерами — 20,1 МБ на последовательность в измеренном диапазоне.
- **Смесь экспертов на каждом слое.** Один общий эксперт и один из 4 специализированных. Выбор по резонансу: берётся подпространство эксперта (ранг 16), в котором ошибка реконструкции токена минимальна. Отдельного обучаемого механизма выбора нет.
- **Кластеризованная выходная голова.** Словарь разбит на 128 кластеров.
- **Маршрутизация задач.** Для ветки `tools` отдельно скопированы проекции миксеров, блоки FFN и эксперты всех 16 слоёв. Ветка обучена при замороженном ядре и хранится рядом с ним. Маршрутизатор (φ после слоя 7) сопоставляет системное сообщение и запрос с подпространствами инструментальных и общих запросов, на которых он откалиброван. Нераспознанный запрос уходит в ядро. Выбранная ветка продолжает вычисления маршрутизатора, не начиная их заново.
- **Вторая ветка и готовые ответы.** `hermes` — вторая такая копия, обученная так же на разговорах Hermes Agent. В маршрутизаторе есть и готовые ответы на пять тем (кто она, кто её создал, патенты, что она умеет, приветствие) на семи языках: ответ выбирает наименьшая ошибка реконструкции, и он возвращается без сгенерированного токена.

| Метод | Применение в модели | Патентная заявка США |
|---|---|---|
| Резонансная маршрутизация | Для каждого токена на каждом слое эксперт выбирается по ошибке реконструкции в его подпространстве без обучаемого селектора | № 19/452,440 |
| Единое исполнение | В одном файле CMF хранятся веса, токенизатор, шаблон чата, дескрипторы маршрутизатора и параметры генерации по умолчанию. Движок выполняет `calc` и `table` в ходе генерации | № 19/731,402 |
| Потоковое внимание с постоянным расходом памяти | Миксеры с дельта-правилом и ограниченные якоря: рекуррентное состояние фиксированного размера и скользящее окно внимания | № 19/738,763 |

### Обучение

Модель обучалась с нуля в собственной системе cortiq-embryo. Предобучение — 37,5 млрд токенов, затем ещё 0,56 млрд токенов на свежих английских веб-текстах, русском корпусе FineWeb-2, FineMath и открытых русских и английских диалогах с рассуждениями и вызовами инструментов. Затем все веса обучали на диалогах агента со справочными карточками, вызовами функций, операциями `calc` и `table` движка и задачами на выполнение инструкций. Следом прошёл один раунд обучения с подкреплением на собственных ответах модели, прошедших проверку. Для отдельной ветки инструментов ядро заморозили, а к тем же диалогам добавили пары, где нужного инструмента нет в списке. Ветка `hermes`: 6 906 шагов разговоров Hermes Agent из нашего генератора, каждый результат инструмента вернули собственные функции Hermes на настоящей папке; обучена из ветки `tools` при замороженном ядре.

Данные предобучения: FineWeb-edu, Cosmopedia v2, русские тексты, код и техническая документация, примеры рассуждений OpenThoughts3 и материалы по командной строке (страницы man, tldr-pages, Stack Exchange). Часть диалогов с инструментами составлена с помощью модели-учителя Qwen3.8-27B (Apache-2.0). Веса собственные. Справочные карточки в измерениях взяты из tldr-pages (CC BY 4.0). Лицензии источников по командной строке: [LICENSES.tsv](https://github.com/infosave2007/cmf/blob/master/scripts/hermes-core/LICENSES.tsv).

### Ограничения

Это не универсальный и не автономный помощник. В исходных агентских тестах модель исправила команду в **1 из 19** случаев и составила цепочку из двух команд в **1 из 27**. В MGSM точность составила всего **1–3 %** на каждом языке. В GPQA и MMLU-Pro результат близок к случайному выбору. Даже правильно оформленные команды, числа и объяснения могут быть ошибочными.

При интеграции с агентом задайте список разрешённых инструментов, проверяйте аргументы и содержимое карточек, требуйте подтверждения действий, меняющих состояние системы. Не передавайте непроверенный ответ модели напрямую в командную оболочку. Служба подтверждений из лабораторного эксперимента не входит в файл модели.

Память таблиц лучше всего читает обычные формулировки. На вопросы, которые независимый автор написал вольно, она чаще отказывалась отвечать, но ни разу не ошиблась. Подходят таблицы из трёх колонок с группами и целыми числами. Уверенное прочтение тоже может быть неверным, поэтому смотрите на операцию и колонку.

### Авторство и лицензия

Apache-2.0. Заявки на патенты США, поданные в USPTO: № 19/452,440 (19 января 2026 г.), № 19/731,402 (6 июля 2026 г.), № 19/738,763 (13 июля 2026 г.). Названия и условия патентной лицензии: [PATENTS.md](https://github.com/infosave2007/cmf/blob/master/PATENTS.md).

---

## 中文

[English](#english) · [Русский](#русский) · **[简体中文](#中文)**

**用日常语言（英语或俄语）询问你的表格。** 只需一个 1,049 MB 的文件：模型读懂问题并选择运算和列，由 **cortiq** 引擎完成计算。为新表格给出一个示例，它就能回答同类的其他问题，数字、行和语言都可以不同。学到的内容保存在模型文件内。函数调用、精确卡片和对话也使用同一个文件。它还能用七种语言说明自己是谁、由谁创造，并有一条供 Hermes Agent 使用的第二工具分支。

[**在浏览器中试用**](https://infosave-embryo-340m.hf.space/?lang=zh) · [**下载 · 1,049 MB**](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-q8_2f.cmf) · [表格记忆](https://github.com/infosave2007/cmf/blob/master/docs/hf/embryo-340m/FIELD.md) · [安装、服务器与格式](https://github.com/infosave2007/cmf/blob/master/docs/hf/embryo-340m/ONE.md)

| | |
|---|---:|
| 每种方法只给一个示例后，关于表格的新问题 | **234 题中答对 204 题**，30 题未作答，无错误答案 |
| 带有表格无法处理的条件的问题 | **86 题全部拒绝** |
| 函数调用，BFCL v4，1,298 题 | **37.9%** |
| 关于它自己的问题，7 种语言，未见过的问法 | **322 题答对 283 题**；1,400 条命令无一被误认为此类问题 |
| Hermes Agent 工具调用，300 个留出步骤 | **267 / 300** 完全正确（旧文件：13） |
| 单个对话的状态，512 至 131,072 个 token | **20.1 MB** |
| 生成速度，RTX 3060 · M4 GPU · M4 CPU | **768 · 342 · 225 token/秒** |

![关于表格的问题：模型选择运算和列，引擎负责计算](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/table_zh.png)

### 开始使用

```bash
cargo install cortiq-cli --version 0.9.60 --features gpu
curl -fL -o embryo.cmf https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-q8_2f.cmf
shasum -a 256 embryo.cmf   # 261e61e6a7c3ab4c013f95f1c10e6b9aaa1d064e15c78a88302b81e42fc8e5d2
CMF_GPU=0 cortiq selftest embryo.cmf   # 检查整个文件：权重、卡片、实时问题

cortiq agent embryo.cmf --project demo -p 'Which school has the most pupils in total?' \
  --table $'id,classes,pupils_per_class\nNorth,24,22\nRiver,18,27\nHill,30,19'   # 答案：Hill

cortiq run embryo.cmf      # 终端对话
CMF_FIELD_PROJECT=demo cortiq serve embryo.cmf --host 127.0.0.1 --port 8000   # 兼容 OpenAI 的服务器
```

Linux、macOS 和 Windows 的现成程序见 [releases](https://github.com/infosave2007/cmf/releases)。运行时不需要 Python、其他文件或网络。请用 cortiq 打开文件，不要用 Transformers 加载器。默认采用贪心解码；`<think>` 块会单独放在 `reasoning_content` 字段中返回。

**在聊天客户端中。** 在 Hermes 或任何兼容 OpenAI 的客户端中填写 `http://127.0.0.1:8000/v1`，把问题和表格（CSV 或从电子表格复制）放进同一条消息即可得到答案。文件中的 `demo` 项目认识剧院、学校、酒店和果园。

**使用显卡。** 在同一条命令前加上变量。Apple：`CMF_GPU=1 CMF_EMBRYO_RESIDENT=1`。Vulkan：`CMF_GPU=wgpu CMF_EMBRYO_RESIDENT=1`。NVIDIA CUDA：安装时加 `--features cuda`，再设置 `CMF_GPU=cuda CMF_EMBRYO_RESIDENT=1`。任何机器都可用 `CMF_GPU=0` 在 CPU 上运行。

### 教它你自己的表格

```bash
schema='{"project":"mine","topic":"bakery","a":"trays","b":"buns_per_tray","en":{"entity":"bakery","a":"trays","b":"buns per tray","mul":"buns"},"ru":{"entity":"пекарня","a":"противни","b":"булочки на одном противне","mul":"булочки"}}'
q='How many buns are there in all the bakeries together?'
csv=$'id,trays,buns_per_tray\nAnna,12,24\nBella,20,16\nCarlo,9,30'

# 1. 给出一个示例。此时不写入任何内容；请核对 op=sum、column=mul、answer=878。
cortiq agent embryo.cmf --project mine --topic bakery --preview "$schema" -p "$q" --table "$csv"
# 2. 确认后，方法写入新文件。
cortiq memory learn embryo.cmf --schema "$schema" -p "$q" --table "$csv" --confirm sum:mul:878 --out mine.cmf
# 3. 新进程、另一种语言、不同的行。
cortiq agent mine.cmf --project mine -p 'Сколько всего булочек во всех пекарнях?' \
  --table $'buns_per_tray,id,trays\n12,Dora,10\n36,Emil,6'   # 答案：336
```

文件约增大 300 字节。其中保存名称和方法，不保存表格或答案。可用方法：求和、最小、最大、哪一行最少、哪一行最多，对象为组数、每组数量或两者之积。`cortiq memory revoke` 可移除某个方法。文件内容未加密，请勿公开含有私人名称的副本。

**何时不作答。** 引擎总是计算整张表，因此带条件的问题（如“红色座位”“前两所学校”）会被拒绝。主题不认识的词会在回复中列出；若其余部分能读懂，回复还会给出对问题的理解，供你确认。

**“哪个量”技能（DTG-MA）。** “多少排”“每排多少座”“总共多少座”是三个不同的量。覆盖全部 16 层神经元的软掩码（245 KB）负责区分它们。掩码只在处理一个问题时生效，权重既不改变也不复制。在 80 个主题未用于训练的问题上：63 个正确，4 个错误，13 个未作答。

**精确卡片与工具。** `cortiq memory remember` 保存问题及其答案，`cortiq memory tool` 登记函数。工具调用只是建议，文件中的任何内容都不能执行命令。[命令说明](https://github.com/infosave2007/cmf/blob/master/docs/hf/embryo-340m/ONE.md)。

Embryo 是 Oleg Kirichenko 设计的 **alpha 版**模型。核心有 3.4 亿参数，每个 token 约激活 1.7 亿个，使用 381 亿个 token 从零训练；函数调用由单独训练的分支处理。它擅长结构化输出和工具选择，不擅长事实问答。

### 结果概览

在下文的作者对比实验中，Embryo 解决了 R 集的 **139/362** 个任务，SmolLM2-360M-Instruct 则为 **11/362**。这套测试采用了 Embryo 熟悉的工具格式，对它较有利。SmolLM2 在 IFEval 和知识测试中领先。在 8,192 个 token 时，两者每条序列的状态分别占 **20.1 MB 和 336 MB**，不是进程总内存。[校验发布文件](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/SHA256SUMS)。

![MetaTool 工具选择与拒绝：候选排序结果与论文中生成式模型得分的对照](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/benchmarks-v2_zh.png)

#### 能否选对工具，并在没有合适工具时拒绝？

在 [MetaTool Task 2](https://github.com/HowieHwong/MetaTool/tree/35e81bb7576826e980c80fed8f8c0a2b4a1e6fbb/dataset/tmp_dataset) 上，实验性的 **φ7 排序器**使用 Embryo Q8_2f 特征为每个候选工具分别打分。前两名的分差小于 0.020 时，系统拒绝选择。这个实验评估排序，不考查参数生成或工具执行。

| 系统 | S1 · 十选一 | S3 · 均不适用 |
|---|---:|---:|
| **Embryo-340M + φ7** | **401/995 · 40.30%** | **558/995 · 56.08%** |
| Qwen3-0.6B · 无约束 | 39.5% | 63.0% |
| Qwen3-0.6B · 有约束 | 48.2% | 44.0% |
| Granite-4.0-h-1b · 无约束 | 29.2% | 69.0% |
| Qwen3-1.7B · 无约束 | 45.2% | 73.8% |
| Qwen3-4B · 无约束 | 69.0% | 57.2% |

**论文数据仅作参考，不是排行榜。** 其余各行来自 Janghoon Lee 论文[表 3](https://arxiv.org/pdf/2612.17348#page=5)和[表 4](https://arxiv.org/pdf/2612.17348#page=7)中的 Shuffled 列。我们没有重新测试这些模型。论文中，每项任务使用 200 道题，模型参考示例生成答案。这里则对 995 道成对出现的问题进行候选排序。打乱顺序两次并不会使样本量翻倍。

- **同一问题，更换列表。** Embryo 在 **231/995** 对测试中两次都判断正确。在 S3 的 995 道题中，仍有 437 道题选了不适用的工具。
- **缩小候选范围。** 在 S2 中，判断是否拒绝之前，正确工具进入前三名的列表有 **1,443/1,800（80.17%）**。最终选择正确的仅有 **753/1,800（41.83%）**。这些列表对应 1,060 个不同的问题。

#### 重启之后，保存的卡片还有用吗？

在 **Hermes R97 实验**中，模型可以建议保存已经验证的调用。软件据此建立模板，由操作员审批读取、保存和启用。对于此前未见过的 20 个工具类别，每类先演示一次，再用四张新表和英俄两种语言的问题测试迁移能力。

| R97 · 相同的迁移问题 | 已解决 | 模型调用次数 |
|---|---:|---:|
| 不提供目标卡片 | 47/80 | 221 |
| 使用系统自己的记忆 | 47/80 | 151 |
| 使用根据规格说明生成的参考卡片 | 50/80 | 130 |

**减少的是调用次数，答对的问题并未增加。** 只有 14/20 个类别启用了卡片。80 道迁移题中，有 35 道是用系统自建的卡片解决的。操作员否决了八项提议。在人工监督下，另有 **40/40** 项对照测试通过，包括撤销权限和文本注入测试。这不能证明系统在无人监督时也能安全运行。Space 不运行该实验，也不安装常驻智能体。

[方法、置信区间与 R95 对照测试](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/BENCHMARKS.zh.md) · [汇总数据](https://huggingface.co/infosave/Embryo-340M-cmf/tree/main/benchmarks) · [校验脚本](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/verify.py)

#### 用 Python 核对记录

```bash
hf download infosave/Embryo-340M-cmf --include 'benchmarks/*' --local-dir embryo-check
python3 embryo-check/benchmarks/verify.py
```

该脚本重新计算上述计数和区间，不运行模型。早期关于选择“哪个量”的小型实验（两个 FCD 头，使用已保存的特征，64/80）见 [roles](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/roles/README.zh.md)。

### 选哪个文件

| 文件 | 用途 | 大小 | 新的表格问题 | BFCL v4 子集，% | RTX 3060 · M4 GPU · M4 CPU，token/秒 | 困惑度 |
|---|---|---|---|---|---|---|
| [**embryo-340m-alpha-tools-q8_2f.cmf**](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-q8_2f.cmf) | **使用模型**：电脑、服务器、手机 | 1,049 MB | **204 / 234** | 37.9 | **768 · 342 · 225** | 22.95 |
| [embryo-340m-alpha-tools-f16.cmf](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-f16.cmf) | 转换格式或研究全精度权重 | 1,998 MB | 200 / 234 | 38.0 | 638 · 199 · 177 | 22.89 |

两个文件是同一个模型，都包含上述全部功能；`hermes` 分支在 Q8 核心上训练，F16 文件中是同一分支转换为 F16。F16 大一倍、更慢，完成任务的能力并不更强。两个文件都需要 cortiq 0.9.60。

速度：`cortiq serve`，80 个 token，15 次请求的中位数（[全部设备与样本](https://github.com/infosave2007/cmf/blob/master/docs/hf/embryo-340m/ONE.md)）；Q8 文件在 RTX 3060 上通过 Vulkan 为 440 token/秒，在 i9-11900K 上为 137。M4：MacBook Air 15 英寸，24 GB。困惑度均在同一段 4,096 个 token 的英文技术文本上测得。BFCL 为作者对 1,298 次调用的评测，不是完整榜单。

### 服务器

```bash
CMF_EMBRYO_RESIDENT=1 cortiq serve embryo.cmf --port 8000   # 兼容 OpenAI 的 API
```

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "embryo", "temperature": 0, "max_tokens": 320,
  "messages": [{"role": "user", "content": "Write a Python function that reverses a string."}]}'
```

**函数调用。** 在标准的 `tools` 字段中提供函数。模型建议的调用在 `tool_calls` 中返回；将结果以 `tool` 角色的消息发回，模型就会写出回答。服务器不执行任何操作：函数名和参数须先由你的应用程序核对。`x_cortiq_route` 显示由哪个分支作答。

**Hermes Agent。** 把 Hermes Agent 指向同一个服务器：它的请求进入 `hermes` 分支，其他请求进入 `tools` 或核心。在 Hermes 对话的 300 个留出步骤中，它有 267 个调用与参考完全一致（旧文件：13），在 24 个录制步骤中为 20 个（旧文件：6）。它只提出调用，并不知道你想要哪种修改。在 160 个使用真实文件的新任务中，它独自完成 12 个，并在 90 个中写入了不需要的修改：请只给它只读工具，或亲自确认每一次写入。

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "embryo", "temperature": 0,
  "tools": [{"type": "function", "function": {"name": "set_volume", "description": "Set the speaker volume",
    "parameters": {"type": "object", "properties": {"volume": {"type": "integer"}}, "required": ["volume"]}}}],
  "messages": [{"role": "user", "content": "Set the volume to 70"}]}'
# → "tool_calls": [{"type": "function", "function": {"name": "set_volume", "arguments": "{\"volume\":70}"}}]
```

**引擎内置工具。** 在 `/v1/completions` 上设置 `"builtin_tools": true` 后，服务器会自行处理模型的 `calc` 与 `table` 调用，然后继续生成，最多四轮。引擎使用精确的有理数运算，可对粘贴内容的行列执行 `count`、`sum`、`min`、`max`、`mean`、`get`、`argmax`、`argmin` 和 `diff`。响应中的 `x_cortiq_tools` 列出每次调用及其结果。也可在命令行中运行同一工具：`cortiq tool table --args '{"op": "sum", "column": 1}' --input out.txt`。

API 端点：`/v1/chat/completions`、`/v1/completions`、`/v1/models` 和 `/healthz`。

### 输出示例

以下示例选自本模型的输出，采用贪心解码。为方便阅读，问题译成了中文，实际调用保留原文。宿主应用提供参考卡片，并处理 `lookup` 或 `terminal` 请求。Space 只显示建议的命令，不执行它们。示例中的 `NONE` 不保证模型在所有不适用的情形下都会拒绝。

![模型选择操作，引擎负责计算](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/tools_zh.png)

| 请求 | 处理过程 | 结果 |
|---|---|---|
| 粘贴 `wc -l *.log` 的输出。*boot.log 和 debug.log 一共有多少行？* | `table {"op": "sum", "column": 1, "rows": ["boot.log", "debug.log"]}` → 引擎： `611` | **611** |
| 给出 `df -h` 的输出。*/ 和 /var 共用了多少 GB？* | `table {"op": "sum", "column": "Used", "rows": ["/", "/var"]}` → `110` | **110** |
| 给出 `ls -l` 的输出。*有多少个文件大于 2692 字节？* | `table {"op": "count", "where": {"column": 5, "op": ">", "value": 2692}}` → `5` | **5** |
| *将 /tmp/work/a.txt 移到现有目录 /tmp/work/arch。* | `lookup "move a file into a directory"` → 从 `cp`、`mv` 等卡片中选择 `mv` | `terminal: mv /tmp/work/a.txt /tmp/work/arch` |
| *重启计算机。* 卡片库中没有对应卡片。 | `lookup "reboot the machine"` → `find`、`grep` 等卡片均不适用 | **NONE** |
| *可以播放 Käärijä 演唱的《Cha Cha Cha》吗？* 提供了 `play_song` 工具。 | 一次调用 | `play_song {"artist_name": "Käärijä", "song_name": "Cha Cha Cha"}` |
| *查找加州圣克拉拉县涉及 Google 的所有诉讼，以及同州圣马特奥县涉及 Facebook 的所有诉讼。* | 两次并行调用 | 分别为 Google、Santa Clara 和 Facebook、San Mateo 调用 `lawsuit_search`，均指定 `state: California` |
| *昨天湖人和凯尔特人的篮球比赛谁赢了？* 仅提供 `get_stock_data`。 | 没有适用的工具 | 用普通文本回答，不强行调用 |
| *返回包含巴黎的 city 和 country 字段的 JSON 对象。* | 对话 | `{"city": "Paris", "country": "France"}` |

在篮球比赛的例子中，文本回答只表明模型没有调用股票工具，并不意味着答案符合事实。

### 模型测量

以下为作者自己的评测，与前述 MetaTool 和 Hermes 实验分开，`benchmarks/verify.py` 不会重新计算这些表格。

#### 状态大小与吞吐量

![不同上下文长度下的内存占用与速度](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/memory_zh.png)

| 上下文长度，token | 512 | 2,048 | 8,192 | 32,768 | 131,072 |
|---|---|---|---|---|---|
| 解码，M4 GPU，token/秒 | 209.8 | 226.9 | 194.9 | 208.5 | 221.4 |
| 解码，M4 CPU，token/秒 | 139.2 | 115.2 | 114.6 | 130.3 | 87.8 |
| 预填充，M4 GPU，token/秒 | 1,643 | 1,722 | 1,064 | 968 | 935 |
| 每条序列的状态 | 20.1 MB | 20.1 MB | 20.1 MB | 20.1 MB | 20.1 MB |
| 整个进程的峰值内存，M4 GPU | 1,792.9 MB | 1,793.0 MB | 1,793.0 MB | 1,793.2 MB | 1,799.3 MB |

在 MacBook Air 15 英寸（Apple M4、24 GB、无风扇）上用 cortiq 0.9.27 对 F16 文件运行 `cortiq bench --ctx N --tokens 128 --ignore-eos`。**20.1 MB 是单条序列的状态大小，不是进程总内存。** 在最长 131,072 个 token 的测试范围内，状态大小保持不变。这不表示模型能可靠地记住每个 token。此次运行中，整个进程的峰值内存增加了 6.4 MB。

#### 基座模型与 alpha 版

![基座模型与 alpha 版的评测结果](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/quality_zh.png)

| 测试 · 贪心解码（未标明次数时为百分比） | 基座 | Alpha |
|---|---|---|
| IFEval，提示级严格评分 | 7.95 | **26.99** |
| IFEval，指令级严格评分 | 11.51 | **40.41** |
| BFCL v4，1,298 次调用 | 25.65 | **37.90** |
| BFCL v4，简单真实请求（live simple） | 12.79 | **26.74** |
| BFCL v4，无适用工具（irrelevance） | 2.08 | **75.00** |
| BFCL v4，简单 Python 调用 | **47.50** | 44.50 |
| R 集 · 362 个使用卡片与引擎工具的智能体任务 | 123/362 | **139/362** |
| R 集，关于命令输出的问题（table） | 40/40 | 39/40 |

基座模型在 375 亿个 token 上完成预训练。Alpha 版又进行了继续预训练、指令与工具训练和强化学习，并增加了独立的工具分支。alpha 一列为 2026 年 12 月 21 日发布的 Q8 文件，使用服务器路由，cortiq 0.9.60，RTX 3060，BFCL 通过标准 `tools` 字段。命令输出问题（39/40）只是 R 集的一部分，不代表所有智能体任务的成绩。

一些训练对话采用了与 IFEval 相同类型的指令。在 541 条译成俄语的提示上，作者测得提示级严格得分为 23.8%。俄语 MGSM 的 250/250 指 `<think>` 块使用了俄语，**不是**答对的题数。

#### 作者对比测试：SmolLM2-360M-Instruct

|  | Embryo-340M alpha | SmolLM2-360M-Instruct |
|---|---|---|
| 参数 | 3.4 亿（激活 1.7 亿） | 3.62 亿 |
| 预训练文本，token | 381 亿 | 4 万亿 |
| 此项对比的上下文范围 | 512–8,192 | 512–8,192 |
| 8,192 token 时每条序列的内存 | 20.1 MB | 336 MB |
| 整个进程，512 → 8,192 token | 1.12 → 1.12 GB | 0.34 → 2.52 GB |
| 512 token 时解码，token/秒 | 321 | 146 |
| 8,192 token 时解码，token/秒 | 293 | 93 |
| BFCL v4，1,298 次调用 | 37.9 | 12.6 |
| BFCL v4，简单 Python | 44.5 | 1.8 |
| BFCL v4，简单真实请求（live simple） | 26.7 | 0.4 |
| R 集，362 个带卡片与引擎工具的智能体任务 | 139 | 11 |
| IFEval，提示级与指令级严格 | 33.7 | 38.5 |
| ARC-Easy，acc_norm | 38.6 | 49.1 |
| ARC-Challenge，acc_norm | 24.2 | 34.0 |
| MMLU，acc_norm | 26.8 | 32.0 |
| HellaSwag，acc_norm | 31.9 | 56.7 |

这是**作者在同一套环境中的测量**，不是公开排行榜得分。速度与内存：cortiq 0.9.27、Q8_2f、M4 GPU，三次取中位数。BFCL、R 集和 IFEval：Embryo 为已发布的 Q8 文件；SmolLM2 在 BFCL 中为 Q8_2f，另两项为 F16，提示与判定器相同（IFEval 使用 Google 的判定器）。知识测试：两者均为 F16，采用完形填空评分（acc_norm）。这里的 IFEval 行综合了提示级和指令级严格得分，并非仅提示级准确率。

测试格式会影响结果：R 集使用了 Embryo 训练时接触过的智能体协议。SmolLM2 在 IFEval 和知识测试中表现更好。

### 模型结构

![一个 token 在网络中的处理路径](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/architecture_zh.png)

16 层，隐藏维度 768，词表含 32,768 个 token（自有 BPE）。

- **12 个门控 delta 混合层**（4 个头 × 128）：每层有固定的 4 × 128 × 128 状态，按照 delta 规则逐个 token 更新，每层占 0.27 MB。
- **4 个有界锚点层**（第 3、7、11、15 层）：对环形缓冲区内最近 2,048 个 token 和 4 个固定锚点 token 做精确注意力计算。8 个注意力头共享 2 个 KV 头，使用窗口内的相对位置。每层占 4.2 MB。在测试范围内，连同混合层，每条序列共占 20.1 MB。
- **每层都有混合专家。** 使用一个共享专家，再从 4 个候选专家中选择一个。共振路由选择使 token 在专家子空间（秩为 16）内重构误差最小的专家，不需要可学习的门控。
- **聚类输出头。** 将词表分为 128 个簇。
- **任务路由器。** `tools` 分支单独保存了全部 16 层的混合层投影、FFN 和专家副本，在冻结核心的情况下训练，与核心一同存放。路由器（第 7 层后的 φ）读取系统消息和请求，与校准时得到的工具请求及通用请求子空间进行比较，再选择分支。无法识别的请求默认交给核心。所选分支接着路由器的计算继续处理，不必从头开始。
- **第二分支与现成回答。** `hermes` 是第二份同样的副本，以同样方式在 Hermes Agent 对话上训练。路由器还保存了七种语言、五个主题（它是谁、谁创造了它、专利、它能做什么、问候）的现成回答：由最小重构误差选出，不生成任何 token 直接返回。

| 方法 | 在本模型中的作用 | 美国专利申请号 |
|---|---|---|
| 共振路由 | 根据专家子空间中的重构误差为每个 token 在每一层选择专家，不使用可学习的门控 | 19/452,440 |
| 统一执行 | 一个 CMF 文件包含权重、分词器、聊天模板、路由器描述和默认采样参数。引擎在生成过程中执行 `calc` 和 `table` | 19/731,402 |
| 恒定内存的流式注意力 | 用门控 delta 混合层和有界锚点层实现固定大小的循环状态和滑动注意力窗口 | 19/738,763 |

### 训练过程

我们使用自有训练器 cortiq-embryo 从零开始训练。先在 375 亿个 token 上预训练，再用 5.6 亿个 token 继续预训练，内容包括新的英文网页文本、FineWeb-2 俄文网页文本、FineMath，以及公开数据集中的俄英推理和工具使用对话。接着进行全参数指令与工具训练，使用带参考卡片的智能体对话、函数调用、引擎的 `calc` 和 `table` 以及指令遵循任务。随后对通过判定器验证的模型自身回答进行一轮强化学习。训练独立工具分支时冻结核心，使用同一批工具对话，并补充列表中缺少所需工具的配对样本。`hermes` 分支：由我们的生成器制作的 6,906 个 Hermes Agent 对话步骤，每个工具结果都由 Hermes 自己的函数在真实文件夹上返回；在冻结核心的情况下从 `tools` 分支继续训练。

预训练数据包括 FineWeb-edu、Cosmopedia v2、俄文文本、代码和技术文档、OpenThoughts3 推理轨迹及命令行资料（man 手册、tldr-pages、Stack Exchange）。部分工具对话由教师模型 Qwen3.8-27B（Apache-2.0）协助编写。权重由我们自行训练。评测中的参考卡片来自 tldr-pages（CC BY 4.0）。命令行资料的许可证见 [LICENSES.tsv](https://github.com/infosave2007/cmf/blob/master/scripts/hermes-core/LICENSES.tsv)。

### 局限性

这不是通用或自主运行的助手。在原始智能体测试中，修复失败命令的成功次数为 **1/19**，连续执行两条命令的成功次数为 **1/27**。两种语言的 MGSM 准确率都只有 **1–3%**。GPQA 和 MMLU-Pro 的成绩接近随机猜测。即使格式正确，命令、数字和解释也可能出错。

接入智能体时，应设置工具白名单，验证参数与卡片内容，并要求对会改变系统状态的操作进行审批。不要将未经验证的模型输出直接送入命令行解释器。模型文件不包含实验室中的审批服务。

表格记忆最适合常规问法。对于独立作者随意撰写的问题，它多数选择不作答，但没有给出错误答案。适用于由分组和整数构成的三列表格。自信的理解仍可能有误，请核对运算和列。

### 署名与许可

Apache-2.0。已向美国专利商标局（USPTO）提交的专利申请：19/452,440（2026 年 1 月 19 日）、19/731,402（2026 年 7 月 6 日）、19/738,763（2026 年 7 月 13 日）。申请名称及专利许可条款见 [PATENTS.md](https://github.com/infosave2007/cmf/blob/master/PATENTS.md)。
