---
license: apache-2.0
language: [en, ru]
pipeline_tag: text-generation
tags: [cmf, cortiq, embryo, small-model, function-calling, tool-use, constant-memory, o1-attention, resonance-routing, task-router]
---

# Embryo-340M · CMF

**[English](#english)　·　[Русский](#русский)　·　[简体中文](#中文)**

## English

### ONE · Run from one model file

[**Download ONE · 676 MB**](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-one-q8_2f.cmf) · [Setup, tests and format](https://github.com/infosave2007/cmf/blob/48a1ad8f9639540fbf254bcf177cacd5ffa752ef/docs/hf/embryo-340m/ONE.md)

**One model download after building Cortiq.** ONE contains the existing Tools Q8 weights, tokenizer, router, 22 reference cards, a sample tool schema, the agent prompt, three live checks and both FCD heads with their test inputs. No Python, separate model assets or network at runtime. This is a new package, not retraining.

**Use the pinned preview build below** (recent stable Rust/Cargo, a C/C++ toolchain, curl and tar; shell example for macOS/Linux, fresh directory). The released Cortiq 0.9.39 can verify the file but does **not** provide ONE commands. Compare the SHA-256 before use.

SHA-256: `b361131639ba97fdee52812f05f8373ac279b81a5fd5613533364383b8b34e37`

```bash
curl -fL -o cortiq-src.tar.gz https://github.com/infosave2007/cmf/archive/a1955a31544587d75766a13317d6bd76905ac32a.tar.gz
tar -xzf cortiq-src.tar.gz
cd cmf-a1955a31544587d75766a13317d6bd76905ac32a
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 cargo build --locked --release -p cortiq-cli
export PATH="$PWD/target/release:$PATH"
curl -fL -o ONE.cmf https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-one-q8_2f.cmf
shasum -a 256 ONE.cmf
CMF_GPU=0 cortiq selftest ONE.cmf
cortiq run ONE.cmf -p 'Embryo guide'
cortiq memory remember ONE.cmf --key 'Atlas backup' --answer 'Friday' --out personal.cmf
cortiq run personal.cmf -p 'Atlas backup?'
CMF_BUILTIN_HELP=0 CMF_SERVE_SLOTS=1 cortiq serve ONE.cmf --host 127.0.0.1 --port 8000
```

**Try it.** `cortiq run ONE.cmf` starts chat; the terminal keeps up to seven completed pairs. `cortiq agent ONE.cmf -p '…'` uses the model to propose steps on supplied data. Only local calculations and reference lookups can run, never shell commands. `/weather Paris` demonstrates a proposal, not a weather service. For Hermes use Chat Completions at `http://127.0.0.1:8000/v1`, send history and start with tools disabled.

**What is stored?** Personal copies use explicit, exact question aliases, not semantic learning. Use a new output name each time. The file and command line contain plaintext: keep personal copies private. The FCD replay uses saved features (64/80), not live routing. The R97 laboratory agent is separate. The Space and older commands below still use the original Tools Q8.

**Acceleration.** For generation, put the settings before the same server command. Apple Metal: `CMF_GPU=1 CMF_EMBRYO_RESIDENT=1`. Linux Vulkan: `CMF_GPU=wgpu CMF_EMBRYO_RESIDENT=1`. NVIDIA CUDA: rebuild with `--features cuda` and use `CMF_GPU=cuda CMF_EMBRYO_RESIDENT=1`. Check the active device in the log. CPU fallback: `CMF_GPU=0`.

**Measured decode** · [method and samples](https://github.com/infosave2007/cmf/blob/48a1ad8f9639540fbf254bcf177cacd5ffa752ef/docs/hf/embryo-340m/ONE.md). RTX 3060: **776 tok/s CUDA**, 445 Vulkan. M4: 312 Metal, 240 CPU. i9-11900K: 149 CPU (7 threads). Medians of five warm 80-token streams, not time to first token. No card hits.

**Original files and online demo**

[**Try the live model**](https://huggingface.co/spaces/infosave/embryo-340m) · [Benchmarks](https://infosave-embryo-340m.hf.space/?lang=en#measured) · [Try the role head](https://infosave-embryo-340m.hf.space/?lang=en#roles) · [Data and methods](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/BENCHMARKS.md)

Try the live demo: change four line counts and ask for the total of two files. The model picks the rows and the operation. The **cortiq** runtime adds the numbers. You can inspect the call before trusting the result.

**The Space uses [Tools Q8 · 672 MB](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-q8_2f.cmf).** The four original files are unchanged. The previous release added a small, optional [FCD role head](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/roles/README.md) and [checkable benchmark results](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/BENCHMARKS.md), not a new language model.

| What you can try | What to look for |
|---|---|
| **Live · Tools Q8** | Inspect the proposed function and its JSON arguments. A proposed terminal command is text, not permission to run it. |
| **Offline · two FCD files** | With a topic already supplied, identify which quantity a question asks for. Reproduce the **64/80** correct selections with Python alone. |
| **Lab · verified cards** | On 80 new tables, the R97 system needed **151 instead of 221** model calls. It solved **47/80** either way. This is a separate Hermes experiment, not a feature of the hosted checkpoint. |

Embryo is an **alpha** designed by Oleg Kirichenko. Its core has 340M parameters, about 170M active per token, trained from scratch on 38.1B tokens. The Tools files also store a separately trained path for function calls. The strengths are structured output and tool selection in a narrow setting, not factual chat or autonomous operation.

**Try a failure, too.** On a local macOS CPU the Space checkpoint passed [23/24 numeric variations](https://huggingface.co/spaces/infosave/embryo-340m/blob/86f2cf7c2f02a71a12e37b2d05c6d3ba48e2fa11/probe_results.json). We changed only the numbers in three fixed English questions, eight times each. Both the executed table call and the final answer had to match. The miss used `bug.log` instead of `debug.log`. Open it from Benchmarks to try again. This is not an accuracy estimate on new questions.

### Results at a glance

In the author’s comparison below, Embryo solved **137/362** Set R tasks vs **11/362** for SmolLM2-360M-Instruct. This protocol favors Embryo’s tool format. SmolLM2 led on IFEval and knowledge. At 8,192 tokens the measured state per sequence was **20.1 MB vs 336 MB**, not total RAM. [Check the release files](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/SHA256SUMS).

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

#### Reproduce the role test with Python alone

Does “flashes **per lamp**” mean the number of lamps, the rate, or their product? The [R96 pack](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/roles/README.md) addresses just that choice, with the topic given. Two small classification heads (`unit17-0.fcd` and `unit18-0.fcd`) score four classes: group count, amount per group, product or other. The scorer sums their scores. It accepts a **frozen 864-dimensional Q12 feature vector**, not a text prompt. The encoder is not in this pack. The inputs come from the 20 R97 synthetic families and use the correct topic’s glossary.

```bash
hf download infosave/Embryo-340M-cmf --include 'roles/*' 'benchmarks/*' --local-dir embryo-check
python3 embryo-check/roles/roles.py
python3 embryo-check/benchmarks/verify.py
```

The [scorer](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/roles/roles.py) uses the Python 3.9+ standard library. **64/80** field selections are correct: **32/40 RU** and **32/40 EN**. On the subset selected by the original topic gate, **51/65** are correct. The individual heads scored 62/80 and 65/80; the pair did not beat the stronger single head here. These are not end-to-end tool calls. The second script checks aggregate counts and intervals, not model inference. Neither command needs the CMF weights.

### CMF files

| File | Size | BFCL v4 subset, % | M4 GPU, tok/s | M4 CPU, tok/s | Perplexity |
|---|---|---|---|---|---|
| [embryo-340m-one-q8_2f.cmf](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-one-q8_2f.cmf) | 676 MB | — | — | — | — |
| [embryo-340m-alpha-tools-q8_2f.cmf](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-q8_2f.cmf) | 672 MB | 37.7 | 323 | 225 | 22.95 |
| [embryo-340m-alpha-tools-f16.cmf](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-f16.cmf) | 1,322 MB | **37.8** | 245 | 174 | 22.89 |
| [embryo-340m-alpha-q8_2f.cmf](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-q8_2f.cmf) | 348 MB | 33.1 | 324 | 192 | 22.95 |
| [embryo-340m-alpha-f16.cmf](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-f16.cmf) | 685 MB | 34.4 | 234 | 137 | 22.89 |

Choose a `tools` file for the core, tool path and router (cortiq 0.9.39 or newer). For the core alone, choose one of the two smaller files. Q8 is about half the size of the corresponding F16 file.

**Original measurements, not a new speed test.** Short-prompt decode on earlier weights of the same shape: MacBook Air 15″ (M4, 24 GB), GPU with `CMF_EMBRYO_RESIDENT=1`, CPU with `CMF_GPU=0`. Median of three runs with a 45-second pause before each. Tools used cortiq 0.9.39, core-only files 0.9.27. Perplexity uses the same 4,096 tokens of English technical text throughout. BFCL here is the author’s 1,298-call evaluation, not the full leaderboard.

### Original Tools Q8 · without ONE

Install the Hugging Face CLI (`hf`) and Rust’s Cargo first. The CMF file includes its tokenizer and chat template; use cortiq rather than a Transformers loader.

```bash
cargo install cortiq-cli --version 0.9.39 --features gpu
hf download infosave/Embryo-340M-cmf embryo-340m-alpha-tools-q8_2f.cmf --local-dir .
CMF_EMBRYO_RESIDENT=1 cortiq run embryo-340m-alpha-tools-q8_2f.cmf -p "Return a JSON object with the fields city and country for Paris."
```

Tools Q8 SHA-256: `7dd42a572539e1fb2ca6be3708088972d3f6c3a8a93e06a2f3b7c85a10f06af1`.

The default is greedy decoding. The model supports English and Russian. Its Russian answers tend to be shorter and less reliable. If present, a `<think>` block is returned separately by the server as `reasoning_content`.

### Server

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

### Example outputs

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

### Original model measurements

These tables are from the author’s original evaluation, separate from the MetaTool, R96 and Hermes experiments above. They are not recomputed by `benchmarks/verify.py`.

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

### How it is built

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

### Training

From scratch with our own trainer (cortiq-embryo): 37.5 billion tokens of pre-training, then 0.56 billion tokens of continued pre-training (fresh English web text, Russian web text from FineWeb-2, FineMath, Russian and English reasoning and tool-use dialogues from open datasets), then full-model instruction and tool training on agent dialogues with reference cards, function calls, the engine's `calc` and `table` and instruction-following tasks, then one round of reinforcement on the model's own answers verified by checkers. The tools task: the same tool dialogues plus pairs where the needed tool is missing from the list, trained with the core frozen.

Pre-training data: FineWeb-edu, Cosmopedia v2, Russian text, code and technical documentation, OpenThoughts3 reasoning traces, and command-line material (man pages, tldr-pages, Stack Exchange). Part of the tool dialogues was written with a teacher model (Qwen3.8-27B, Apache-2.0); the weights are our own. Reference cards in the measured runs come from tldr-pages (CC BY 4.0). Licences of the command-line sources: [LICENSES.tsv](https://github.com/infosave2007/cmf/blob/master/scripts/hermes-core/LICENSES.tsv).

### Limits

This is not a general-purpose or autonomous assistant. The original agent tests found **1/19** successful command repairs and **1/27** successful two-command chains. MGSM accuracy was only **1–3%** in either language; GPQA and MMLU-Pro were near chance. Commands, numbers and explanations may be wrong even when well formatted.

For an agent integration, allowlist tools, validate arguments and card contents, and require approval for side effects. Do not send untrusted model output directly to a shell. The checkpoint alone does not implement the lab’s memory service, approvals or revocation.

### Attribution and license

Apache-2.0. U.S. patent applications filed with the USPTO: No. 19/452,440 (January 19, 2026), No. 19/731,402 (July 6, 2026), No. 19/738,763 (July 13, 2026). Titles and the patent grant: [PATENTS.md](https://github.com/infosave2007/cmf/blob/master/PATENTS.md).

---

## Русский

[English](#english) · **[Русский](#русский)** · [简体中文](#中文)

### ONE · Запуск из одного файла модели

[**Скачать ONE · 676 МБ**](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-one-q8_2f.cmf) · [Установка, тесты и формат](https://github.com/infosave2007/cmf/blob/48a1ad8f9639540fbf254bcf177cacd5ffa752ef/docs/hf/embryo-340m/ONE.md)

**После сборки Cortiq нужен один файл модели.** В ONE входят исходные веса Tools Q8, токенизатор, маршрутизатор, 22 справочные карточки, пример схемы инструмента, инструкция агента, три живых теста и обе головы FCD с тестовыми данными. При запуске не нужны Python, дополнительные файлы модели или интернет. Это новая упаковка, а не переобучение.

**Нужна именно предварительная сборка по указанной ниже ревизии** (свежий стабильный Rust/Cargo, компилятор C/C++, curl и tar; команды для пустой папки в macOS/Linux). Выпущенный Cortiq 0.9.39 проверяет целостность файла, но **не поддерживает команды ONE**. Перед запуском сверьте SHA-256.

SHA-256: `b361131639ba97fdee52812f05f8373ac279b81a5fd5613533364383b8b34e37`

```bash
curl -fL -o cortiq-src.tar.gz https://github.com/infosave2007/cmf/archive/a1955a31544587d75766a13317d6bd76905ac32a.tar.gz
tar -xzf cortiq-src.tar.gz
cd cmf-a1955a31544587d75766a13317d6bd76905ac32a
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 cargo build --locked --release -p cortiq-cli
export PATH="$PWD/target/release:$PATH"
curl -fL -o ONE.cmf https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-one-q8_2f.cmf
shasum -a 256 ONE.cmf
CMF_GPU=0 cortiq selftest ONE.cmf
cortiq run ONE.cmf -p 'Справка Эмбрио'
cortiq memory remember ONE.cmf --key 'Когда бэкап Atlas' --answer 'Каждую пятницу' --out personal.cmf
cortiq run personal.cmf -p 'Когда бэкап Atlas?'
CMF_BUILTIN_HELP=0 CMF_SERVE_SLOTS=1 cortiq serve ONE.cmf --host 127.0.0.1 --port 8000
```

**Попробуйте.** `cortiq run ONE.cmf` открывает чат с историей до семи завершённых пар реплик. В `cortiq agent ONE.cmf -p '…'` модель выбирает действия по переданным данным. Доступны локальные вычисления и поиск по справочнику, но не выполнение команд ОС. `/weather Paris` показывает предложение вызова, не прогноз погоды. В Hermes укажите Chat Completions, `http://127.0.0.1:8000/v1`, передавайте историю и начните с отключёнными инструментами.

**Что сохраняется?** Личные карточки создаются явно и ищутся по точным вариантам вопроса, без смыслового дообучения. Каждый раз задавайте новое имя файла. В файле и командной строке открытый текст: не публикуйте личную копию. Проверка FCD идёт на сохранённых признаках (64/80), а не на новых репликах. Лабораторный агент R97 остаётся отдельным. Space и старые команды ниже используют исходный Tools Q8.

**Ускорение.** Добавьте переменные перед той же командой сервера. Apple Metal: `CMF_GPU=1 CMF_EMBRYO_RESIDENT=1`. Vulkan в Linux: `CMF_GPU=wgpu CMF_EMBRYO_RESIDENT=1`. Для NVIDIA пересоберите с `--features cuda`, затем укажите `CMF_GPU=cuda CMF_EMBRYO_RESIDENT=1`. Проверьте активное устройство в журнале. Режим CPU: `CMF_GPU=0`.

**Скорость генерации** · [методика и замеры](https://github.com/infosave2007/cmf/blob/48a1ad8f9639540fbf254bcf177cacd5ffa752ef/docs/hf/embryo-340m/ONE.md). RTX 3060: **776 ток/с CUDA**, 445 Vulkan. M4: 312 Metal, 240 CPU. i9-11900K: 149 CPU (7 потоков). Медианы пяти запросов по 80 токенов после прогрева, не время до первого токена. Без ответов из карточек.

**Исходные файлы и онлайн-демо**

[**Попробовать модель**](https://infosave-embryo-340m.hf.space/?lang=ru) · [Сравнить результаты](https://infosave-embryo-340m.hf.space/?lang=ru#measured) · [Проверить выбор поля](https://infosave-embryo-340m.hf.space/?lang=ru#roles) · [Данные и методика](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/BENCHMARKS.ru.md)

В демо измените количество строк в четырёх файлах и попросите посчитать сумму для двух из них. Модель выберет нужные строки таблицы и операцию. Числа сложит движок **cortiq**. Прежде чем доверять ответу, посмотрите, какие аргументы модель передала инструменту.

**В Space используется [Tools Q8 · 672 МБ](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-q8_2f.cmf).** Четыре исходных файла CMF не менялись. В прошлом выпуске — отдельный [модуль выбора поля FCD](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/roles/README.ru.md) и [результаты тестов, которые можно проверить](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/BENCHMARKS.ru.md). Сама языковая модель не менялась.

| Что попробовать | На что обратить внимание |
|---|---|
| **В браузере · Tools Q8** | Проверьте предложенную функцию и её аргументы в формате JSON. Предложение команды для терминала не даёт разрешения её выполнять. |
| **Локально · два файла FCD** | При заданной теме определить, о какой величине идёт речь. Для проверки результата **64/80** достаточно Python. |
| **В лаборатории · проверенные карточки** | На 80 новых таблицах системе R97 потребовалось **151 обращение к модели вместо 221**. В обоих режимах решено **47/80** задач. Это отдельный эксперимент с Hermes, а не функция модели в Space. |

Embryo — **альфа-версия** модели Олега Кириченко. В ядре 340 млн параметров, на токен активны около 170 млн. Ядро обучено с нуля на 38,1 млрд токенов. Файлы Tools содержат также отдельно обученную ветку для вызова функций. Сильные стороны — структурированные ответы и выбор инструмента в узких задачах. Для ответов на вопросы о фактах и автономной работы модель подходит хуже.

**Можно повторить и ошибку.** На локальном CPU под macOS версия из Space прошла [23 из 24 проверок](https://huggingface.co/spaces/infosave/embryo-340m/blob/86f2cf7c2f02a71a12e37b2d05c6d3ba48e2fa11/probe_results.json). В трёх фиксированных английских вопросах по восемь раз меняли только числа. Проверяли и фактический вызов инструмента, и ответ. В одном случае модель указала `bug.log` вместо `debug.log`. Этот пример можно открыть на вкладке «Бенчмарки». Результат не показывает точность на новых вопросах.

### Коротко о результатах

В сравнении автора на наборе R Embryo решила **137/362** задачи, а SmolLM2-360M-Instruct — **11/362**. Протокол даёт преимущество Embryo: ей знаком этот формат инструментов. В IFEval и тестах знаний впереди SmolLM2. При 8 192 токенах состояние одной последовательности занимало **20,1 МБ против 336 МБ**. Это не полная память процесса. [Сверить контрольные суммы файлов](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/SHA256SUMS).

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

#### Как проверить выбор поля с помощью Python

«Число вспышек **на одну лампу**» — это количество ламп, число вспышек каждой лампы или их произведение? [Модуль R96](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/roles/README.ru.md) решает только эту задачу, когда тема уже известна. Две небольшие классификационные головы (`unit17-0.fcd` и `unit18-0.fcd`) оценивают четыре класса: число групп, величина на группу, произведение и «другое». Программа складывает их оценки. На вход поступает **заранее вычисленный вектор из 864 признаков Q12**, а не текст запроса. Кодировщик в комплект не входит. Векторы подготовлены на 20 синтетических семействах R97 со словарём заведомо правильной темы.

```bash
hf download infosave/Embryo-340M-cmf --include 'roles/*' 'benchmarks/*' --local-dir embryo-check
python3 embryo-check/roles/roles.py
python3 embryo-check/benchmarks/verify.py
```

[Программа оценки](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/roles/roles.py) использует только стандартную библиотеку Python 3.9+. Поле выбрано верно в **64/80** случаях: **32/40 на русском** и **32/40 на английском**. Для примеров, прошедших исходный фильтр тем, результат — **51/65**. По отдельности головы набрали 62/80 и 65/80: вместе они не превзошли лучшую из них. Это не число успешно выполненных вызовов. Второй скрипт проверяет сводные показатели и интервалы, а не запускает модель. Для обоих скриптов веса CMF не нужны.

### Файлы CMF

| Файл | Размер | Поднабор BFCL v4, % | M4 GPU, ток/с | M4 CPU, ток/с | Перплексия |
|---|---|---|---|---|---|
| [embryo-340m-one-q8_2f.cmf](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-one-q8_2f.cmf) | 676 МБ | — | — | — | — |
| [embryo-340m-alpha-tools-q8_2f.cmf](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-q8_2f.cmf) | 672 МБ | 37,7 | 323 | 225 | 22,95 |
| [embryo-340m-alpha-tools-f16.cmf](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-f16.cmf) | 1 322 МБ | **37,8** | 245 | 174 | 22,89 |
| [embryo-340m-alpha-q8_2f.cmf](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-q8_2f.cmf) | 348 МБ | 33,1 | 324 | 192 | 22,95 |
| [embryo-340m-alpha-f16.cmf](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-f16.cmf) | 685 МБ | 34,4 | 234 | 137 | 22,89 |

Если нужны ядро, ветка инструментов и маршрутизатор, выберите файл с `tools` в имени (cortiq 0.9.39 или новее). Для работы только с ядром подойдёт один из двух файлов без `tools`. Файл Q8 примерно вдвое меньше соответствующего F16.

**Исходные измерения, а не новый тест скорости.** Скорость генерации на коротком запросе измерена на прежних весах той же формы. MacBook Air 15″ (M4, 24 ГБ): для GPU задано `CMF_EMBRYO_RESIDENT=1`, для CPU — `CMF_GPU=0`. Указана медиана трёх запусков с паузой 45 секунд перед каждым. Для Tools использован cortiq 0.9.39, для файлов только с ядром — 0.9.27. Перплексия во всех случаях измерялась на одних и тех же 4 096 токенах английского технического текста. BFCL здесь — авторский тест на 1 298 вызовах, а не полный рейтинг.

### Исходный Tools Q8 · без ONE

Сначала установите клиент Hugging Face (`hf`) и Cargo для Rust. Токенизатор и шаблон чата уже в файле CMF. Запускайте модель через cortiq, а не через загрузчик Transformers.

```bash
cargo install cortiq-cli --version 0.9.39 --features gpu
hf download infosave/Embryo-340M-cmf embryo-340m-alpha-tools-q8_2f.cmf --local-dir .
CMF_EMBRYO_RESIDENT=1 cortiq run embryo-340m-alpha-tools-q8_2f.cmf -p "Return a JSON object with the fields city and country for Paris."
```

SHA-256 файла Tools Q8: `7dd42a572539e1fb2ca6be3708088972d3f6c3a8a93e06a2f3b7c85a10f06af1`.

По умолчанию используется жадное декодирование. Модель поддерживает английский и русский языки. На русском ответы обычно короче и менее надёжны. Если в ответе есть блок `<think>`, сервер возвращает его отдельно в поле `reasoning_content`.

### Сервер

```bash
CMF_EMBRYO_RESIDENT=1 cortiq serve embryo-340m-alpha-tools-q8_2f.cmf --port 8000   # API, совместимый с OpenAI
```

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "embryo", "temperature": 0, "max_tokens": 320,
  "messages": [{"role": "user", "content": "Write a Python function that reverses a string."}]}'
```

**Вызов функций.** В системном сообщении опишите каждый инструмент отдельной строкой, как в примере ниже. Поле `x_cortiq_route` показывает, какая ветка ответила, а `tool_calls` — предложенные вызовы. До выполнения приложение должно проверить имя функции и её аргументы.

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "embryo", "temperature": 0,
  "messages": [
    {"role": "system", "content": "You have access to the following tools. To call a tool, reply with a JSON object inside <tool_call></tool_call> tags: {\"name\": <tool name>, \"arguments\": <arguments object>}.\nIf none of the provided tools can solve the user'"'"'s request, reply directly in plain text without calling a tool.\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"set_volume\", \"description\": \"Set the speaker volume\", \"parameters\": {\"type\": \"object\", \"properties\": {\"volume\": {\"type\": \"integer\"}}, \"required\": [\"volume\"]}}}\n</tools>"},
    {"role": "user", "content": "Set the volume to 70"}]}'
# → "tool_calls": [{"type": "function", "function": {"name": "set_volume", "arguments": "{\"volume\":70}"}}]
```

**Инструменты движка.** Если передать `"builtin_tools": true` в `/v1/completions`, сервер сам выполняет вызовы `calc` и `table` и продолжает генерацию. Ограничение — четыре раунда. Движок считает в точных рациональных числах. Операции над столбцами и строками вставленного вывода: `count`, `sum`, `min`, `max`, `mean`, `get`, `argmax`, `argmin` и `diff`. Поле `x_cortiq_tools` содержит все вызовы и результаты. Та же операция из командной строки: `cortiq tool table --args '{"op": "sum", "column": 1}' --input out.txt`.

Адреса API: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/healthz`.

### Примеры ответов

Ниже — избранные ответы из исходного теста Tools Q8 с жадным декодированием. Запросы переведены с английского для удобства, фактические вызовы оставлены без перевода. Внешнее приложение предоставляет справочные карточки и обрабатывает запросы `lookup` и `terminal`. В Space команды оболочки только показываются и не выполняются. Пример ответа `NONE` не гарантирует, что модель всегда откажется при отсутствии подходящей карточки.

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

### Исходные измерения модели

В таблицах — результаты первоначальной оценки автора. Это отдельные измерения, не связанные с экспериментами MetaTool, R96 и Hermes выше. Скрипт `benchmarks/verify.py` их не пересчитывает.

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
| IFEval, строгая оценка всего запроса | 7,95 | **24,77** |
| IFEval, строгая оценка отдельных инструкций | 11,51 | **38,61** |
| BFCL v4, 1 298 вызовов | 25,65 | **37,75** |
| BFCL v4, простые запросы к реальным API (live simple) | 12,79 | **27,91** |
| BFCL v4, ни один инструмент не подходит (irrelevance) | 2,08 | **73,75** |
| BFCL v4, простые вызовы Python | **47,50** | 43,75 |
| Набор R · 362 агентские задачи с карточками и инструментами движка | 123/362 | **137/362** |
| Набор R, вопросы по выводу команд (table) | 40 из 40 | 39 из 40 |

Базовая модель прошла предобучение на 37,5 млрд токенов. Для альфа-версии предобучение продолжили, затем обучили модель следовать инструкциям и вызывать инструменты, провели обучение с подкреплением и добавили отдельную ветку инструментов. Здесь приведены результаты альфа-версии F16 с серверной маршрутизацией, **не** Q8 из Space. Вопросы по выводу команд (39/40) — лишь часть набора R.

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
| BFCL v4, 1298 вызовов | 37,8 | 12,6 |
| BFCL v4, простой Python | 43,8 | 1,8 |
| BFCL v4, простые запросы к реальным API (live simple) | 27,9 | 0,4 |
| Набор R, 362 агентские задачи с карточками и инструментами движка | 137 | 11 |
| IFEval, строгая оценка запросов и инструкций | 31,7 | 38,5 |
| ARC-Easy, acc_norm | 38,6 | 49,1 |
| ARC-Challenge, acc_norm | 24,2 | 34,0 |
| MMLU, acc_norm | 26,8 | 32,0 |
| HellaSwag, acc_norm | 31,9 | 56,7 |

Это **результаты автора при заданных условиях**, а не баллы из опубликованного рейтинга. Скорость и память: cortiq 0.9.27, Q8_2f, GPU M4, медиана трёх запусков. В BFCL для Embryo F16 и SmolLM2 Q8_2f использованы один формат запроса и одна процедура проверки. Для набора R, IFEval и тестов знаний обе модели запускались в F16 в одной среде оценки. Использованы проверка Google для IFEval и задания с пропусками (acc_norm) для тестов знаний. Здесь в строке IFEval объединены строгие оценки всего запроса и отдельных инструкций, а не только запроса.

Формат имеет значение: набор R проверяет тот протокол работы агента, которому обучали Embryo. В IFEval и тестах знаний результат SmolLM2 выше.

### Устройство модели

![Путь одного токена через сеть](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/architecture_ru.png)

16 слоёв, размер скрытого состояния 768, словарь из 32 768 токенов (собственный BPE).

- **12 миксеров с управляемым дельта-правилом** (4 головы × 128). На каждом слое хранится состояние размером 4 × 128 × 128, которое обновляется по дельта-правилу с каждым токеном. На слой приходится 0,27 МБ.
- **4 якорных слоя с ограниченным окном** (слои 3, 7, 11, 15). Точное внимание по кольцевому буферу последних 2 048 токенов и 4 опорным токенам. На 8 голов внимания приходятся 2 KV-головы, позиции внутри окна относительные. На слой приходится 4,2 МБ. Вместе с миксерами — 20,1 МБ на последовательность в измеренном диапазоне.
- **Смесь экспертов на каждом слое.** Один общий эксперт и один из 4 специализированных. Выбор по резонансу: берётся подпространство эксперта (ранг 16), в котором ошибка реконструкции токена минимальна. Отдельного обучаемого механизма выбора нет.
- **Кластеризованная выходная голова.** Словарь разбит на 128 кластеров.
- **Маршрутизация задач.** Для ветки `tools` отдельно скопированы проекции миксеров, блоки FFN и эксперты всех 16 слоёв. Ветка обучена при замороженном ядре и хранится рядом с ним. Маршрутизатор (φ после слоя 7) сопоставляет системное сообщение и запрос с подпространствами инструментальных и общих запросов, на которых он откалиброван. Нераспознанный запрос уходит в ядро. Выбранная ветка продолжает вычисления маршрутизатора, не начиная их заново.

| Метод | Применение в модели | Патентная заявка США |
|---|---|---|
| Резонансная маршрутизация | Для каждого токена на каждом слое эксперт выбирается по ошибке реконструкции в его подпространстве без обучаемого селектора | № 19/452,440 |
| Единое исполнение | В одном файле CMF хранятся веса, токенизатор, шаблон чата, дескрипторы маршрутизатора и параметры генерации по умолчанию. Движок выполняет `calc` и `table` в ходе генерации | № 19/731,402 |
| Потоковое внимание с постоянным расходом памяти | Миксеры с дельта-правилом и ограниченные якоря: рекуррентное состояние фиксированного размера и скользящее окно внимания | № 19/738,763 |

### Обучение

Модель обучалась с нуля в собственной системе cortiq-embryo. Предобучение — 37,5 млрд токенов, затем ещё 0,56 млрд токенов на свежих английских веб-текстах, русском корпусе FineWeb-2, FineMath и открытых русских и английских диалогах с рассуждениями и вызовами инструментов. Затем все веса обучали на диалогах агента со справочными карточками, вызовами функций, операциями `calc` и `table` движка и задачами на выполнение инструкций. Следом прошёл один раунд обучения с подкреплением на собственных ответах модели, прошедших проверку. Для отдельной ветки инструментов ядро заморозили, а к тем же диалогам добавили пары, где нужного инструмента нет в списке.

Данные предобучения: FineWeb-edu, Cosmopedia v2, русские тексты, код и техническая документация, примеры рассуждений OpenThoughts3 и материалы по командной строке (страницы man, tldr-pages, Stack Exchange). Часть диалогов с инструментами составлена с помощью модели-учителя Qwen3.8-27B (Apache-2.0). Веса собственные. Справочные карточки в измерениях взяты из tldr-pages (CC BY 4.0). Лицензии источников по командной строке: [LICENSES.tsv](https://github.com/infosave2007/cmf/blob/master/scripts/hermes-core/LICENSES.tsv).

### Ограничения

Это не универсальный и не автономный помощник. В исходных агентских тестах модель исправила команду в **1 из 19** случаев и составила цепочку из двух команд в **1 из 27**. В MGSM точность составила всего **1–3 %** на каждом языке. В GPQA и MMLU-Pro результат близок к случайному выбору. Даже правильно оформленные команды, числа и объяснения могут быть ошибочными.

При интеграции с агентом задайте список разрешённых инструментов, проверяйте аргументы и содержимое карточек, требуйте подтверждения действий, меняющих состояние системы. Не передавайте непроверенный ответ модели напрямую в командную оболочку. Служба памяти, подтверждения и отзыв доступа из лабораторного эксперимента не входят в файл модели.

### Авторство и лицензия

Apache-2.0. Заявки на патенты США, поданные в USPTO: № 19/452,440 (19 января 2026 г.), № 19/731,402 (6 июля 2026 г.), № 19/738,763 (13 июля 2026 г.). Названия и условия патентной лицензии: [PATENTS.md](https://github.com/infosave2007/cmf/blob/master/PATENTS.md).

---

## 中文

[English](#english) · [Русский](#русский) · **[简体中文](#中文)**

### ONE · 使用单个模型文件运行

[**下载 ONE · 676 MB**](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-one-q8_2f.cmf) · [安装、测试与格式](https://github.com/infosave2007/cmf/blob/48a1ad8f9639540fbf254bcf177cacd5ffa752ef/docs/hf/embryo-340m/ONE.md)

**编译 Cortiq 后只需下载一个模型文件。** ONE 包含原有 Tools Q8 权重、分词器、路由器、22 张参考卡片、一个工具接口示例、智能体提示词、三项真实推理测试，以及两个 FCD 头和测试输入。运行时无需 Python、额外模型文件或网络。这是重新封装，不是重新训练。

**请使用下面指定提交的预览版**（新版稳定 Rust/Cargo、C/C++ 编译器、curl 和 tar；在 macOS/Linux 空目录中运行）。已发行的 Cortiq 0.9.39 可验证文件，但**不支持 ONE 命令**。使用前请核对 SHA-256。

SHA-256: `b361131639ba97fdee52812f05f8373ac279b81a5fd5613533364383b8b34e37`

```bash
curl -fL -o cortiq-src.tar.gz https://github.com/infosave2007/cmf/archive/a1955a31544587d75766a13317d6bd76905ac32a.tar.gz
tar -xzf cortiq-src.tar.gz
cd cmf-a1955a31544587d75766a13317d6bd76905ac32a
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 cargo build --locked --release -p cortiq-cli
export PATH="$PWD/target/release:$PATH"
curl -fL -o ONE.cmf https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-one-q8_2f.cmf
shasum -a 256 ONE.cmf
CMF_GPU=0 cortiq selftest ONE.cmf
cortiq run ONE.cmf -p 'Embryo 指南'
cortiq memory remember ONE.cmf --key 'Atlas 备份日期' --answer '每周五' --out personal.cmf
cortiq run personal.cmf -p 'Atlas 备份日期?'
CMF_BUILTIN_HELP=0 CMF_SERVE_SLOTS=1 cortiq serve ONE.cmf --host 127.0.0.1 --port 8000
```

**开始使用。** `cortiq run ONE.cmf` 打开终端对话，最多保留七轮完整问答。`cortiq agent ONE.cmf -p '…'` 让模型根据输入选择操作。仅支持本地计算和参考卡片查找，不执行系统命令。`/weather Paris` 只展示调用建议，不查询天气。Hermes 可使用 Chat Completions 地址 `http://127.0.0.1:8000/v1`，请传入对话历史并先禁用工具。

**保存什么？** 个人卡片由用户明确添加，按问题别名精确匹配，不进行语义学习。每次请使用新文件名。文件和命令行均为明文，请勿公开私人副本。FCD 用已保存的特征复测（64/80），不参与新输入的实时路由。R97 是独立的实验室智能体。Space 和下方旧版命令仍使用原始 Tools Q8。

**加速。** 在同一条服务器命令前设置变量。Apple Metal：`CMF_GPU=1 CMF_EMBRYO_RESIDENT=1`。Linux Vulkan：`CMF_GPU=wgpu CMF_EMBRYO_RESIDENT=1`。NVIDIA CUDA：使用 `--features cuda` 重新编译，并设置 `CMF_GPU=cuda CMF_EMBRYO_RESIDENT=1`。请在日志中核对实际设备。CPU：`CMF_GPU=0`。

**解码速度** · [方法与样本](https://github.com/infosave2007/cmf/blob/48a1ad8f9639540fbf254bcf177cacd5ffa752ef/docs/hf/embryo-340m/ONE.md)。RTX 3060：**CUDA 776 词元/秒**，Vulkan 445。M4：Metal 312，CPU 240。i9-11900K：CPU 149（7 线程）。预热后五次 80 词元流式请求的中位数，不是首词元延迟，不含卡片命中。

**原始文件与在线演示**

[**在线试用**](https://infosave-embryo-340m.hf.space/?lang=zh) · [比较评测结果](https://infosave-embryo-340m.hf.space/?lang=zh#measured) · [测试字段选择](https://infosave-embryo-340m.hf.space/?lang=zh#roles) · [方法与数据](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/BENCHMARKS.zh.md)

试试在线演示：修改四个文件各自的行数，再问其中两个文件一共有多少行。模型选择表格中的行和运算方式，由 **cortiq** 引擎完成加法。查看调用参数，就能判断模型是否选对了数据。

**Space 使用 [Tools Q8 · 672 MB](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-q8_2f.cmf)。** 原有四个 CMF 文件均未改动。上一版新增的是可选的 [FCD 字段选择模块](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/roles/README.zh.md)和[可核查的评测结果](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/BENCHMARKS.zh.md)，并非新的语言模型。

| 可以尝试什么 | 看点 |
|---|---|
| **在线 · Tools Q8** | 查看模型建议调用的函数及其 JSON 参数。生成一条终端命令并不代表获得了执行许可。 |
| **离线 · 两个 FCD 文件** | 给定主题后，判断问题指的是哪个量。仅用 Python 即可复现 **64/80** 的正确选择。 |
| **实验室 · 已验证的卡片** | 在 80 张新表上，R97 系统将模型调用次数从 **221 次减至 151 次**，两种情况下均解决 **47/80** 个问题。这是独立的 Hermes 实验，并非在线模型文件的内置功能。 |

Embryo 是 Oleg Kirichenko 设计的 **alpha 版**模型。核心有 3.4 亿参数，每个 token 约激活 1.7 亿个参数，使用 381 亿个 token 从零开始训练。Tools 文件还包含一个单独训练的函数调用分支。该模型擅长生成结构化输出和在特定范围内选择工具，不擅长事实问答或自主操作。

**也可以复现失败案例。** Space 使用的模型在本地 macOS CPU 上通过了 [24 组数字中的 23 组](https://huggingface.co/spaces/infosave/embryo-340m/blob/86f2cf7c2f02a71a12e37b2d05c6d3ba48e2fa11/probe_results.json)。三个固定英文问题各改动八次数值，只在实际的表格工具调用与最终答案均正确时才算通过。唯一一次错误把 `debug.log` 写成了 `bug.log`，可在评测页打开并重试。这不是对新问题准确率的估计。

### 结果概览

在下文的作者对比实验中，Embryo 解决了 R 集的 **137/362** 个任务，SmolLM2-360M-Instruct 则为 **11/362**。这套测试采用了 Embryo 熟悉的工具格式，对它较有利。SmolLM2 在 IFEval 和知识测试中领先。在 8,192 个 token 时，两者每条序列的状态分别占 **20.1 MB 和 336 MB**，不是进程总内存。[校验发布文件](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/SHA256SUMS)。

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

#### 只用 Python 复现字段选择测试

“**每盏灯**的闪烁次数”指的是灯的数量、每盏灯的闪烁次数，还是两者的乘积？[R96 模块](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/roles/README.zh.md)只负责在已知主题时做出这个选择。两个小型分类头（`unit17-0.fcd` 和 `unit18-0.fcd`）分别对四类打分：组数、每组的量、乘积或其他。评分程序将两组得分相加。输入必须是**预先计算的 864 维 Q12 特征向量**，不能直接输入文本。包内不含编码器。输入来自 R97 的 20 类合成案例，构造特征时使用了正确主题的词汇表。

```bash
hf download infosave/Embryo-340M-cmf --include 'roles/*' 'benchmarks/*' --local-dir embryo-check
python3 embryo-check/roles/roles.py
python3 embryo-check/benchmarks/verify.py
```

[评分程序](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/roles/roles.py)只使用 Python 3.9+ 标准库。字段选择正确 **64/80**，其中**俄语 32/40**、**英语 32/40**。在原主题筛选器放行的样本中，正确 **51/65**。两个分类头单独得分为 62/80 和 65/80；在这里，合并后没有超过较好的那个。这些不是端到端工具调用的成功次数。第二个脚本校验汇总计数和区间，不重跑模型推理。两个脚本都不需要 CMF 权重。

### CMF 文件

| 文件 | 大小 | BFCL v4 子集，% | M4 GPU，token/秒 | M4 CPU，token/秒 | 困惑度 |
|---|---|---|---|---|---|
| [embryo-340m-one-q8_2f.cmf](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-one-q8_2f.cmf) | 676 MB | — | — | — | — |
| [embryo-340m-alpha-tools-q8_2f.cmf](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-q8_2f.cmf) | 672 MB | 37.7 | 323 | 225 | 22.95 |
| [embryo-340m-alpha-tools-f16.cmf](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-f16.cmf) | 1,322 MB | **37.8** | 245 | 174 | 22.89 |
| [embryo-340m-alpha-q8_2f.cmf](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-q8_2f.cmf) | 348 MB | 33.1 | 324 | 192 | 22.95 |
| [embryo-340m-alpha-f16.cmf](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-f16.cmf) | 685 MB | 34.4 | 234 | 137 | 22.89 |

如果需要核心、工具分支和路由器，请选择文件名中带 `tools` 的版本（cortiq 0.9.39 或更新版本）。如果只需要核心，可选不带 `tools` 的两个文件之一。Q8 的体积约为相应 F16 文件的一半。

**这是原始测量数据，并非本次重新测速。** 在形状相同的早期权重上测试短提示的解码速度。设备为 MacBook Air 15 英寸（M4，24 GB），GPU 设置 `CMF_EMBRYO_RESIDENT=1`，CPU 设置 `CMF_GPU=0`。每次运行前暂停 45 秒，取三次的中位数。Tools 使用 cortiq 0.9.39，仅含核心的文件使用 0.9.27。困惑度均在同一段 4,096 个 token 的英文技术文本上测量。这里的 BFCL 是作者对 1,298 次调用的评测，不是完整榜单。

### 原始 Tools Q8 · 不含 ONE

请先安装 Hugging Face 命令行工具（`hf`）和 Rust 的 Cargo。CMF 文件内含分词器和聊天模板，请用 cortiq 加载，不要用 Transformers 加载器。

```bash
cargo install cortiq-cli --version 0.9.39 --features gpu
hf download infosave/Embryo-340M-cmf embryo-340m-alpha-tools-q8_2f.cmf --local-dir .
CMF_EMBRYO_RESIDENT=1 cortiq run embryo-340m-alpha-tools-q8_2f.cmf -p "Return a JSON object with the fields city and country for Paris."
```

Tools Q8 的 SHA-256：`7dd42a572539e1fb2ca6be3708088972d3f6c3a8a93e06a2f3b7c85a10f06af1`。

默认采用贪心解码。模型支持英语和俄语，俄语回答通常较短，可靠性也较低。如果输出中包含 `<think>` 块，服务器会将其单独放到 `reasoning_content` 字段中返回。

### 服务器

```bash
CMF_EMBRYO_RESIDENT=1 cortiq serve embryo-340m-alpha-tools-q8_2f.cmf --port 8000   # 兼容 OpenAI 的 API
```

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "embryo", "temperature": 0, "max_tokens": 320,
  "messages": [{"role": "user", "content": "Write a Python function that reverses a string."}]}'
```

**函数调用。** 如下所示，在系统消息中每行描述一个工具。通过 `x_cortiq_route` 查看由哪个分支作答，`tool_calls` 列出建议的调用。应用程序必须在执行前验证函数名称和参数。

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "embryo", "temperature": 0,
  "messages": [
    {"role": "system", "content": "You have access to the following tools. To call a tool, reply with a JSON object inside <tool_call></tool_call> tags: {\"name\": <tool name>, \"arguments\": <arguments object>}.\nIf none of the provided tools can solve the user'"'"'s request, reply directly in plain text without calling a tool.\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"set_volume\", \"description\": \"Set the speaker volume\", \"parameters\": {\"type\": \"object\", \"properties\": {\"volume\": {\"type\": \"integer\"}}, \"required\": [\"volume\"]}}}\n</tools>"},
    {"role": "user", "content": "Set the volume to 70"}]}'
# → "tool_calls": [{"type": "function", "function": {"name": "set_volume", "arguments": "{\"volume\":70}"}}]
```

**引擎内置工具。** 在 `/v1/completions` 上设置 `"builtin_tools": true` 后，服务器会自行处理模型的 `calc` 与 `table` 调用，然后继续生成，最多四轮。引擎使用精确的有理数运算，可对粘贴内容的行列执行 `count`、`sum`、`min`、`max`、`mean`、`get`、`argmax`、`argmin` 和 `diff`。响应中的 `x_cortiq_tools` 列出每次调用及其结果。也可在命令行中运行同一工具：`cortiq tool table --args '{"op": "sum", "column": 1}' --input out.txt`。

API 端点：`/v1/chat/completions`、`/v1/completions`、`/v1/models` 和 `/healthz`。

### 输出示例

以下示例选自 Tools Q8 原始评测，采用贪心解码。为方便阅读，问题译成了中文，实际调用保留原文。宿主应用提供参考卡片，并处理 `lookup` 或 `terminal` 请求。Space 只显示建议的命令，不执行它们。示例中的 `NONE` 不保证模型在所有不适用的情形下都会拒绝。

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

### 模型原始测量

以下各表来自作者的原始评测，与前述 MetaTool、R96 和 Hermes 实验分开。`benchmarks/verify.py` 不会重新计算这些表格。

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
| IFEval，提示级严格评分 | 7.95 | **24.77** |
| IFEval，指令级严格评分 | 11.51 | **38.61** |
| BFCL v4，1,298 次调用 | 25.65 | **37.75** |
| BFCL v4，简单真实请求（live simple） | 12.79 | **27.91** |
| BFCL v4，无适用工具（irrelevance） | 2.08 | **73.75** |
| BFCL v4，简单 Python 调用 | **47.50** | 43.75 |
| R 集 · 362 个使用卡片与引擎工具的智能体任务 | 123/362 | **137/362** |
| R 集，关于命令输出的问题（table） | 40/40 | 39/40 |

基座模型在 375 亿个 token 上完成预训练。Alpha 版又进行了继续预训练、指令与工具训练和强化学习，并增加了独立的工具分支。这里的 alpha 结果使用 F16 与服务器路由，**不是** Space 中的 Q8。命令输出问题（39/40）只是 R 集的一部分，不代表所有智能体任务的成绩。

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
| BFCL v4，1,298 次调用 | 37.8 | 12.6 |
| BFCL v4，简单 Python | 43.8 | 1.8 |
| BFCL v4，简单真实请求（live simple） | 27.9 | 0.4 |
| R 集，362 个带卡片与引擎工具的智能体任务 | 137 | 11 |
| IFEval，提示级与指令级严格 | 31.7 | 38.5 |
| ARC-Easy，acc_norm | 38.6 | 49.1 |
| ARC-Challenge，acc_norm | 24.2 | 34.0 |
| MMLU，acc_norm | 26.8 | 32.0 |
| HellaSwag，acc_norm | 31.9 | 56.7 |

这是**作者在同一套环境中的测量**，不是公开排行榜得分。速度与内存：cortiq 0.9.27、Q8_2f、M4 GPU，三次取中位数。BFCL 对 Embryo F16 和 SmolLM2 Q8_2f 使用相同的提示格式与判定器。R 集、IFEval 和知识测试都在同一评测框架中使用 F16。IFEval 使用 Google 的判定器，知识测试使用完形填空评分（acc_norm）。这里的 IFEval 行综合了提示级和指令级严格得分，并非仅提示级准确率。

测试格式会影响结果：R 集使用了 Embryo 训练时接触过的智能体协议。SmolLM2 在 IFEval 和知识测试中表现更好。

### 模型结构

![一个 token 在网络中的处理路径](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/assets/architecture_zh.png)

16 层，隐藏维度 768，词表含 32,768 个 token（自有 BPE）。

- **12 个门控 delta 混合层**（4 个头 × 128）：每层有固定的 4 × 128 × 128 状态，按照 delta 规则逐个 token 更新，每层占 0.27 MB。
- **4 个有界锚点层**（第 3、7、11、15 层）：对环形缓冲区内最近 2,048 个 token 和 4 个固定锚点 token 做精确注意力计算。8 个注意力头共享 2 个 KV 头，使用窗口内的相对位置。每层占 4.2 MB。在测试范围内，连同混合层，每条序列共占 20.1 MB。
- **每层都有混合专家。** 使用一个共享专家，再从 4 个候选专家中选择一个。共振路由选择使 token 在专家子空间（秩为 16）内重构误差最小的专家，不需要可学习的门控。
- **聚类输出头。** 将词表分为 128 个簇。
- **任务路由器。** `tools` 分支单独保存了全部 16 层的混合层投影、FFN 和专家副本，在冻结核心的情况下训练，与核心一同存放。路由器（第 7 层后的 φ）读取系统消息和请求，与校准时得到的工具请求及通用请求子空间进行比较，再选择分支。无法识别的请求默认交给核心。所选分支接着路由器的计算继续处理，不必从头开始。

| 方法 | 在本模型中的作用 | 美国专利申请号 |
|---|---|---|
| 共振路由 | 根据专家子空间中的重构误差为每个 token 在每一层选择专家，不使用可学习的门控 | 19/452,440 |
| 统一执行 | 一个 CMF 文件包含权重、分词器、聊天模板、路由器描述和默认采样参数。引擎在生成过程中执行 `calc` 和 `table` | 19/731,402 |
| 恒定内存的流式注意力 | 用门控 delta 混合层和有界锚点层实现固定大小的循环状态和滑动注意力窗口 | 19/738,763 |

### 训练过程

我们使用自有训练器 cortiq-embryo 从零开始训练。先在 375 亿个 token 上预训练，再用 5.6 亿个 token 继续预训练，内容包括新的英文网页文本、FineWeb-2 俄文网页文本、FineMath，以及公开数据集中的俄英推理和工具使用对话。接着进行全参数指令与工具训练，使用带参考卡片的智能体对话、函数调用、引擎的 `calc` 和 `table` 以及指令遵循任务。随后对通过判定器验证的模型自身回答进行一轮强化学习。训练独立工具分支时冻结核心，使用同一批工具对话，并补充列表中缺少所需工具的配对样本。

预训练数据包括 FineWeb-edu、Cosmopedia v2、俄文文本、代码和技术文档、OpenThoughts3 推理轨迹及命令行资料（man 手册、tldr-pages、Stack Exchange）。部分工具对话由教师模型 Qwen3.8-27B（Apache-2.0）协助编写。权重由我们自行训练。评测中的参考卡片来自 tldr-pages（CC BY 4.0）。命令行资料的许可证见 [LICENSES.tsv](https://github.com/infosave2007/cmf/blob/master/scripts/hermes-core/LICENSES.tsv)。

### 局限性

这不是通用或自主运行的助手。在原始智能体测试中，修复失败命令的成功次数为 **1/19**，连续执行两条命令的成功次数为 **1/27**。两种语言的 MGSM 准确率都只有 **1–3%**。GPQA 和 MMLU-Pro 的成绩接近随机猜测。即使格式正确，命令、数字和解释也可能出错。

接入智能体时，应设置工具白名单，验证参数与卡片内容，并要求对会改变系统状态的操作进行审批。不要将未经验证的模型输出直接送入命令行解释器。模型文件本身不包含实验室中的记忆服务、审批或撤销机制。

### 署名与许可

Apache-2.0。已向美国专利商标局（USPTO）提交的专利申请：19/452,440（2026 年 1 月 19 日）、19/731,402（2026 年 7 月 6 日）、19/738,763（2026 年 7 月 13 日）。申请名称及专利许可条款见 [PATENTS.md](https://github.com/infosave2007/cmf/blob/master/PATENTS.md)。
