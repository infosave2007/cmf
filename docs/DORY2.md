# Nemotron-Labs Dory 2.0 on cortiq

*Languages: **English** · [Русский](DORY2.ru.md) · [中文](DORY2.zh.md)*

[Dory 2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) is NVIDIA's looped hybrid: 14 input
layers, a shared block of 24 that runs one to four times over the same weights, and 14 output layers. A layer is a
recurrent mixer (Gated DeltaProduct, 23 of them), attention without positions (6) or a feed-forward layer (23). It reasons in
`<think>` and calls tools. Files: [infosave/Nemotron-Labs-Dory2.0-4B-cmf](https://huggingface.co/infosave/Nemotron-Labs-Dory2.0-4B-cmf). [Dory 1.0](DORY.md) is a
different network with a page of its own.

## Run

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

| file | weights | size | wikitext-2 ppl | GSM8K, of 60 | use |
|---|---|---:|---:|---:|---|
| `dory2-turbo.cmf` | 4-bit GPTQ, 8-bit head | 2.36 GB | 15.15 | 53 | the weights of `q4tp`, made for long prompts; **default** |
| `dory2-q4tp.cmf` | 4-bit GPTQ, 8-bit head | 2.36 GB | 15.16 | 54 | every row of a conversation exact, two loops for a prompt too |
| `dory2-q8_2f.cmf` | 8-bit | 4.09 GB | 14.76 | 52 | closest to the original |

Perplexity: twelve 512-token windows of wikitext-2 test; the original weights in f16 score 14.72 on them.

## Server

```bash
CMF_GPU=cuda CMF_MAX_SEQ=131072 cortiq serve dory2-turbo.cmf --port 8080 --host 127.0.0.1   # NVIDIA, CUDA
CMF_MAX_SEQ=131072 cortiq serve dory2-turbo.cmf --port 8080 --host 127.0.0.1                # Vulkan, DX12, Metal
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "dory2",
  "messages": [{"role": "user", "content": "Write a Rust function that reverses a list."}],
  "max_tokens": 512,
  "enable_thinking": false,
  "stream": true
}'
```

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

- `CMF_MAX_SEQ` is a request's context, 32 768 tokens by default. A longer prompt gets HTTP 400 with the code
  `context_length_exceeded`.
- `CMF_SERVE_SLOTS=N` answers N requests at once. Each has its caches on the card, and the rows of all of them go through the
  model in common passes. The default is one for every four processor threads, four at most.
- `"enable_thinking": false` asks for a direct answer. Without a `temperature` the model's own sampling applies.
- A turn that continues the conversation reads only what is new, past the seal of a long prompt too: the end of every turn
  is marked, and the marks hold the recurrent states and the sealed rows.
- The endpoints are those of every model: [SERVER.md](SERVER.md).

## Modes

| option | meaning |
|---|---|
| `--loops N` | how many times the shared block runs, 1 to 4; the files run it twice |
| `--kv-cache per_loop\|last_loop` | one cache per loop, or one for all of them: 36 or 24 KB a token at two loops |
| `CMF_DORY_O1=m,w,sink,seal` | a far field of `m` landmarks past `seal` rows, the last `w` and the first `sink` rows exact |
| `CMF_DORY_O1=off` | a turbo file with every row exact |
| `CMF_DORY_EXACT=FILE:rows` | the weights of the choice of exact rows, and how many |
| `CMF_DORY_TAIL=N` | a prompt in one loop, its last `N` rows in all of them; 0: all rows in all loops |
| `CMF_DORY_DRAFTS=N` | the most guessed rows a pass takes along, 3 by default, up to 7 on a text that repeats itself; 0: none |
| `CMF_DORY_CUDA=0` | the processor under `CMF_GPU=cuda` |

## What the turbo file does

**A far field.** Past 8 192 rows the attention layers keep the first 4 and the last 3 584 exact, and sum up the others in 32
landmarks per head. On CUDA the rows leave the card as the prompt is read, so its memory stays at 3.7 GB from 16 000 to
64 000 tokens. On Vulkan and Metal they leave it once the prompt is read.

**Exact rows.** The rows the far field would lose are scored by what the layers do with them, and the top 2 048 stay exact.
A code hidden in 40 000 characters and asked for in the next turn: 14 of 14 direct answers, 13 of 14 with reasoning; the
standard file with reasoning gives 13 of 14 too.

**A prompt in one loop**, its last 256 rows in two. Dory 1.0's router, one pass or two for each token, does not carry over:
Dory 2.0's tables depend on the loop count, so the state after the first of two passes cannot be read out.

## Numbers

Stand: NVIDIA RTX 3060 (12 GB), CUDA, `cortiq bench --core` after a prompt of that length.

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

Stand: the same card, Vulkan.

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

Stand: MacBook Air M4 (24 GB), Metal.

| prompt, tokens | | `turbo` | `q4tp` | `q8_2f` |
|---:|---|---:|---:|---:|
| 1 000 | answer, tok/s | **26.9** | 26.3 | 17.3 |
| | first token | **3.2 s** | 4.3 s | 4.7 s |
| 4 000 | answer, tok/s | **26.7** | 26.6 | — |
| | first token | **12.5 s** | 18.3 s | — |

Several sampled answers at once on the RTX 3060, tok/s for all together, 1 / 4 / 8 requests: `turbo` 82 / 223 / 310 on CUDA
and 74 / 140 / 180 on Vulkan, `q8_2f` 54 / 154 / 215 and 53 / 124 / 170.

## Conversion

```bash
hf download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --local-dir bf16
cortiq convert --model bf16 --quant f16 --output dory2-f16.cmf
cortiq convert --model bf16 --quant q8_2f --output dory2-q8_2f.cmf
cortiq quantize-gptq dory2-f16.cmf --codec q4tp --calib-model dory2-q8_2f.cmf \
    --calib wiki_train.txt=0.6 --calib data_chat.txt=0.25 --calib data_code.txt=0.15 \
    --tokens 32768 --window 2048 --lambda 0.01 --output dory2-q4tp.cmf
```

The loop conditioning depends on the pass and the loop count alone, so the packer computes it once and stores the tables: 92 M
parameters less in the file, the same arithmetic.

The turbo file:

```bash
python3 scripts/dory/router/dory2_rows.py prompts tokenizer.json wiki_train.txt prompts.json
python3 scripts/dory/router/dory2_rows.py fit cortiq dory2-q4tp.cmf prompts.json keep.bin
```

```bash
cortiq dory-turbo dory2-q4tp.cmf dory2-turbo.cmf --o1 32,3584,4,8192 \
    --exact-weights keep.bin --exact-rows 2048 --full-tail 256
```

## Parity

Against the host path on the same file: mean KL 4e-7 to 5e-3 on CUDA and Vulkan (24 steps of four texts at 1, 2 and 4 loops),
up to 2.2e-3 on Metal (two loops). The log of the work is `scripts/dory/JOURNAL_DORY2_2026-12-24.md`.

## License

Weights: [OpenMDW-1.1](https://openmdw.ai/license/1-1/). The far field is the subject of U.S. patent application
No. 19/738,763; see [PATENTS.md](../PATENTS.md).
