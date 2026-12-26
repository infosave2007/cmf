# Tencent Hy4-flash and Hy4.1-flash on cortiq

*Languages: **English** · [Русский](HY4.ru.md) · [中文](HY4.zh.md)*

[Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) has 220 B parameters, 12 B of them active in a token. Each of its 41
sparse feed-forward layers picks 16 of 512 experts, 30 attention layers see the last 512 positions, 12 choose 2,048 positions out
of the whole context by an index, and four layers read tables of word pairs and triples (Engram, 64 B parameters). The file
carries the model's own five-layer drafter (DFly2.1) and its vision tower.
Files: [infosave/Hy4.1-flash-cmf](https://huggingface.co/infosave/Hy4.1-flash-cmf). The files of
[Hy4-flash](https://huggingface.co/infosave/Hy4-flash-cmf) run by the same code.

## Run

```bash
cargo install cortiq-cli --features cuda
hf download infosave/Hy4.1-flash-cmf hy4.1-flash-q4tp.cmf --local-dir .
CMF_GPU=cuda cortiq run hy4.1-flash-q4tp.cmf --prompt "Write a Rust function that reverses a list." --no-think
CMF_GPU=cuda cortiq run hy4.1-flash-q4tp.cmf --prompt "What does the chart say?" --image chart.png
```

Vulkan, DX12 or Metal: `cargo install cortiq-cli` and the same commands without `CMF_GPU=cuda`.

| file | size | experts |
|---|---:|---|
| [`hy4.1-flash-q4tp.cmf`](https://huggingface.co/infosave/Hy4.1-flash-cmf/resolve/main/hy4.1-flash-q4tp.cmf) | 151.4 GB | 4 bits |
| [`hy4.1-flash-q2tp.cmf`](https://huggingface.co/infosave/Hy4.1-flash-cmf/resolve/main/hy4.1-flash-q2tp.cmf) | 123.3 GB | 2 bits, their output matrix 4 |

**Memory.** The file is mapped, not loaded. The card holds the attention and as many experts as fit; the others stay in host memory
and cross the bus when they are picked. The Engram tables (63 GB) are read from the page cache: a token needs 128 small reads of
them, so after the first answer the engine reads the tables into free memory in the background. On a host without 64 GB to spare
they stay on the disk, which should be an NVMe one.

## Server

```bash
CMF_GPU=cuda cortiq serve hy4.1-flash-q4tp.cmf --port 8080 --host 127.0.0.1   # NVIDIA, CUDA
cortiq serve hy4.1-flash-q4tp.cmf --port 8080 --host 127.0.0.1                # Vulkan, DX12, Metal
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "hy4.1-flash",
  "messages": [{"role": "user", "content": "Write a Rust function that reverses a list."}],
  "max_tokens": 512,
  "enable_thinking": false,
  "stream": true
}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")

# chat; the reasoning comes apart from the answer, as `reasoning_content`
r = client.chat.completions.create(
    model="hy4.1-flash",
    messages=[{"role": "user", "content": "Why is the sky blue? Three sentences."}],
)
print(r.choices[0].message.content)

# the Responses API, as coding agents use it
r = client.responses.create(model="hy4.1-flash", input="List the files a Rust crate needs.")
print(r.output_text)
```

- The model reasons by default. `"enable_thinking": false` (or `"reasoning_effort": "no_think"`) asks for a direct answer.
  A reasoning that would eat the whole budget is closed early, a quarter of `max_tokens` (4,096 at most) is kept for the answer.
- Tool calls and pictures (`image_url`, a data URL or a link) work on every endpoint; [SERVER.md](SERVER.md) lists them.
- `CMF_MAX_SEQ` is a request's context, 32,768 tokens by default, 1,048,576 at most. A longer prompt gets HTTP 400 with the code
  `context_length_exceeded`.
- `CMF_SERVE_SLOTS=N` answers N requests at once, four by default. On CUDA their next tokens and drafts go through the model in
  common passes, up to 16 rows each. Without this setting the server takes as many of the four as the card has room for beside
  the weights and says so at the start: at the default context a conversation keeps 2.7 GB on CUDA, about 7 GB on Vulkan.
- When the card fails in the middle of an answer, the request ends with an error.
- On CUDA `q2tp` needs a card of 12 GB, `q4tp` one of 16: on less a layer's experts have no room and the processor takes over.
- Vulkan needs a card of 16 GB or more: the attention, the caches of one conversation and a layer's experts on their way take 14 GB.

## Options

| option | meaning |
|---|---|
| `CMF_GPU_VRAM_MB=N` | how much of the card the process may take (Vulkan: how much its weights may) |
| `CMF_HY4_SPEC=0` | no drafts |
| `CMF_HY4_DRAFTS=N` | the most guessed tokens a check takes along |
| `CMF_HY4_DFLY=0\|1` | the file's drafter off or on; by itself it is on where a fifth of the experts has room on the card (`q2tp` from 24 GB, `q4tp` from 32), CUDA only |
| `CMF_HY4_SHARED=0` | CUDA: conversations take turns instead of common passes |
| `CMF_HY4_WGPU_STAGE=0` | Vulkan, DX12: a prompt reads the experts of system memory in place instead of a layer's copied to the card whole |
| `CMF_HY4_ENGRAM_WARM=0` | the Engram tables are not read into memory ahead |
| `CMF_HY4_PROMPT_CHUNK=N` | rows of a prompt a pass takes: 2,048 on CUDA from 32 GB on, else 512 |

## Numbers

Measured on an RTX PRO 6000 Blackwell (96 GB) with 176 GB of system memory; smaller cards by a limit on its memory.

CUDA:

| card, GB | `q4tp`, tok/s | `q4tp`, without drafts | `q4tp`, first word | `q4tp`, card memory used, GB | `q2tp`, tok/s | `q2tp`, without drafts | `q2tp`, first word | `q2tp`, card memory used, GB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 96 | **125** | 67.1 | 0.70 s | 86.5 | **155** | 85.4 | 0.70 s | 60.1 |
| 48 | **54.6** | 38.4 | 1.8 s | 43.2 | **75.0** | 51.1 | 1.2 s | 47.2 |
| 24 | **24.2** | 23.9 | 4.7 s | 23.2 | **39.8** | 34.5 | 3.7 s | 23.7 |
| 16 | **17.5** | 17.5 | 4.9 s | 15.2 | **27.1** | 27.2 | 4.0 s | 15.6 |
| 12 | – | – | – | – | **21.2** | 21.6 | 4.1 s | 11.6 |

1,084 tokens in, up to 256 out, one conversation, greedy, the Engram tables in memory; the first word includes reading the prompt. Long prompts on 96 GB: 25,196 tokens in 17.0 s with `q4tp`. The 96 GB row, the conversations below and the table by kind of text are from cortiq 0.9.72 (without drafts 0.9.71), the other figures from 0.9.69. By kind of text:

| `q4tp`, 96 GB | sampled at 0.9, tok/s | without drafts |
|---|---:|---:|
| a story | **72.0** | 69.9 |
| Russian prose | **75.8** | 69.8 |
| Chinese prose | **66.4** | 70.3 |
| a calculation | **145** | 70.5 |
| new code | **118** | 70.1 |
| code to print again with a change | **214** | 67.6 |
| a summary of a long text | **112** | 56.4 |

Vulkan:

| card, GB | `q4tp`, tok/s | `q4tp`, first word | `q4tp`, card memory used, GB | `q2tp`, tok/s | `q2tp`, first word | `q2tp`, card memory used, GB |
|---:|---:|---:|---:|---:|---:|---:|
| 96 | **35.8** | 1.9 s | 86.3 | **39.0** | 1.4 s | 60.5 |
| 48 | **29.3** | 7.1 s | 46.1 | **36.5** | 5.0 s | 46.1 |
| 24 | **19.3** | 7.1 s | 23.3 | **27.7** | 5.0 s | 23.4 |
| 16 | **11.2** | 7.1 s | 15.6 | **21.9** | 5.0 s | 15.8 |

The same prompt and answer length, greedy, no drafts. The memory column is the whole card's use.

On 96 GB through CUDA one, two, three and four conversations get 114, 140, 161, 159 tok/s together with `q4tp` and 133, 151, 170, 166 with `q2tp`, sampled at 0.9. On Vulkan `q2tp` gives 45, 46, 45, 43. A long prompt goes on in shorter pieces while another conversation waits for room on the card. A finished conversation keeps its caches there for its next turn until a long prompt has more use for the room; then its next turn is read from the start.

| | the original weights | `q4tp` | `q2tp` |
|---|---:|---:|---:|
| HumanEval, solved of 164 | – | **150** | **153** |
| WikiText-2 | 25.14 | 24.43 | 14.79 |
| chat, code answers | 7.85 | 7.52 | 5.60 |
| chat, prose answers | 28.73 | 29.36 | 23.01 |
| Rust source | 3.50 | 3.53 | 3.97 |
| Chinese | 13.52 | 13.45 | 15.30 |

HumanEval: no reasoning, greedy, up to 1,024 tokens an answer, through CUDA. The other rows are perplexities over 2,048 tokens: the closer to the original weights, the better, not the lower.

## Conversion

```bash
cortiq convert --model Hy4.1-flash --output hy4.1-flash-q4tp.cmf --quant q4tp
```

The source is the released bf16 checkpoint (440 GB), read shard by shard. `q4tp`: experts in 4 bits, the rest in 8. `q2tp`: the
experts' gate and up projections in 2 bits, their down projection and the rest in 4. The Engram tables stay as the model reads them,
in FP8 with a scale a row.

## Parity

The vision tower gives the reference's rows (least cosine 0.99996). The stack was compared with the uncompressed weights run
through the reference's math layer by layer.

**A low perplexity on raw English text does not mean a right port here.** The model has a learned sink in every attention layer.
Without the sinks of its sliding layers the uncompressed model scores 6.9 on 1,024 tokens of WikiText-2, with them, as Tencent's
own code has them, 18.1. HumanEval says the opposite: `q2tp` solves 153 of 164 with them and 143 without. cortiq before 0.9.69 lost
them on CUDA from position 576 of a conversation on; Vulkan always had them. It also kept two matrices of the sparse layers' index
in 8 bits on CUDA, so past 2,048 positions it chose other positions than the model does; they are used as the file has them now.
`tests/hy4_card.rs` holds a small random model on a card against the processor.

## License

The weights are Tencent's, under the [Tencent Hy License](https://huggingface.co/infosave/Hy4.1-flash-cmf/blob/main/LICENSE).
