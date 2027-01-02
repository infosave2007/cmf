# The CUDA backend

*Languages: **English** · [Русский](CUDA.ru.md) · [中文](CUDA.zh.md)*

cortiq runs on GPUs through wgpu (Vulkan, DX12, Metal) and through its own Metal path. On an NVIDIA card
there is a third way, a native CUDA backend. It is experimental and off by default: a build feature turns
it on and an environment variable selects it.

From v0.9.85, the Linux x86-64 release also ships `cortiq-x86_64-unknown-linux-gnu-cuda.tar.gz`.
It includes the CUDA feature. Select it with `CMF_GPU=cuda`; the driver and toolkit libraries below are still required.

```bash
cargo install cortiq-cli --features cuda      # or, in a checkout: cargo build --release -p cortiq-cli --features cuda
CMF_GPU=cuda cortiq run spark-x2.6-4b-q4tp-turbo.cmf --prompt "..." --greedy --no-think
CMF_GPU=cuda cortiq bench spark-x2.6-4b-q4tp-turbo.cmf --ctx 4000 --tokens 60 --core
cortiq gpu        # says whether the card and the libraries are there
```

The build needs no CUDA toolkit: nothing is linked. At run time the backend opens the driver's `libcuda`
and two toolkit libraries, `libnvrtc` (it compiles the kernels) and `libcublas`, version 12 or 13. If one of
them is missing, `CMF_GPU=cuda` runs on the CPU and says why (`cortiq gpu`, or `RUST_LOG=warn`).

## The server

`cortiq serve` runs on this backend as on any other: an OpenAI-compatible HTTP API with a web dashboard on
the same port.

```bash
CMF_GPU=cuda CMF_MAX_SEQ=131072 cortiq serve spark-x2.6-4b-q4tp-turbo.cmf --port 8080 --host 127.0.0.1
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "spark",
  "messages": [{"role": "user", "content": "Explain how a hash map works."}],
  "max_tokens": 256,
  "temperature": 0,
  "enable_thinking": false,
  "stream": true
}'
```

| endpoint | what it does |
|---|---|
| `POST /v1/chat/completions` | a chat turn; `stream: true` sends the answer as it is decoded and ends with `data: [DONE]` |
| `POST /v1/responses` | OpenAI's Responses API for agents: functions, streaming, conversations kept by the server ([example](SERVER.md#agents-the-responses-api)) |
| `POST /v1/completions` | the continuation of a `prompt` |
| `GET /v1/models` | the served model |
| `GET /healthz` | 200 while the server is up |
| `GET /health` | the state: model, device, uptime, requests running now |
| `GET /` | the web interface: chat, request monitor, settings for an app ([SERVER.md](SERVER.md)) |
| `GET /v1/cortiq/status` | the engine's state |

- `model` is required in a request and may be any name: one file is served.
- The default `--host` is `0.0.0.0`, every interface, and the server checks no keys; `--host 127.0.0.1`
  keeps it local.
- `CMF_MAX_SEQ` is the context cap of every request, 32 768 by default.
- A request that continues the previous one reads only what is new: the K/V rows of the shared beginning
  stay on the card (20 new tokens in 42 ms with 87 cached). Past the seal of a turbo file a new turn reads
  the conversation again.
- `CMF_SERVE_SLOTS=N` keeps N conversations at once, each with its own rows on the card: one for every four
  CPU cores by default, four at most. Their requests take turns on the card. Two at once gave the same
  texts as one after the other, at 38 and 64 tok/s where one alone decodes at 117.
- After each request the server prints what it took, as llama-server does. A document of 20 283 tokens on
  an A40, read, sealed and answered:

```
prompt eval time =    8334.96 ms / 20283 tokens (    0.41 ms per token,  2433.49 tokens per second)
       eval time =     710.31 ms /    63 tokens (   11.27 ms per token,    88.69 tokens per second)
      total time =    9045.26 ms / 20347 tokens
```

`scripts/cuda/pod/serve_turbo_check.sh` runs all of this against a card.

## What runs on it

Dense stacks with full or sliding-window attention, the Spark-X2.x class: weights in q4tp, q8_2f, f16 or f32,
RMS norms, rotary positions per layer, Spark's head-wise output gate, SiLU or GELU FFNs. For those the
backend serves the two graph contracts the wgpu backend serves:

- **decode**: every layer and the head on the card, the hidden row resident, one read-back a token;
- **the prompt**: chunks of 1024 rows through every layer, K/V rows left in the mirrors decode reads;
- **the far field** of a turbo file: a prompt past the file's seal is read whole with exact attention and
  sealed once after it; from there a token reads the far-field state the card keeps, and its cost and the
  card's memory stop growing with the text. On the hybrid arm (below) the prompt itself stays within the
  seal's memory. `CMF_O1=off` keeps exact attention at any length.

A text model's f16 file (the converter's `f16` profile, Llama class) runs on this arm as it lies in the
file: decode reads the halves, the prompt's f16 GEMM takes them as its operand (`exact` widens them on the
card), and `cortiq loglik`'s device scorer reads its logits off the same arm. SmolLM2-360M-Instruct f16 on
an RTX 3060, a 512-token prompt: 12 700–13 400 tok/s and decode 241–243 tok/s, against the CPU path's ~730
and 40 on the same machine. Its 400-request ARC/MMLU/HellaSwag pilot scores in 6.7 s (the host's scorer:
145 s) within 0.034 of the host's log-probabilities, no answer changed; `CMF_CUDA_PREC=exact`: 15 s, within
4e-5.

Hybrids of the Qwen3.5 family (`qwen3_5`: GDN mixers and gated full attention with Q/K norms, dense FFNs,
an MTP block; Qwen3.8-27B) run on a second arm of the backend with drafts and their verify on the card,
see [Hybrids](#hybrids-the-qwen35-family). The Fast Code stack (`qwen4_exp`) has its own path
(`gpu_cuda/qwen4.rs`), and so does DeepSeek-V4.1-Flash (`gpu_cuda/hyb/dsv41.rs`, see
[DeepSeek-V4.1-Flash](#deepseek-v41-flash-on-a-card-smaller-than-the-file)). Nemotron Labs Dory (`dory`, a looped nGPT) runs on the hybrid arm's kernels, its
turbo files included, see [Dory](#dory-the-looped-ngpt). Dory 2.0 (`dory2`, a looped hybrid of Gated DeltaProduct and
attention) runs there too, several conversations in common passes: [DORY2.md](DORY2.md). Tencent Hy4-flash and Hy4.1-flash (`hy_v4_flash`) do as well: [HY4.md](HY4.md). Muse Glimmer 1.5 30B (`muse_glimmer`: sandwich norms, an
output gate, three sliding layers to a full one) runs there too, its DFlash-2 drafter beside the file. Anything else (other MoE stacks, sandwich norms, output gates other than these) is
declined before any state changes, and the model runs on the CPU path; `CMF_CUDA_DEBUG=1` prints the
reason.

## How it works

The Rust side is [cudarc](https://crates.io/crates/cudarc): the driver API for the context, memory, module
loading and kernel launches. NVRTC and cuBLAS come from the CUDA toolkit on the machine, 12 or 13, found by the same
build (`gpu_cuda/libs.rs`): on the loader's path, else in the folder `CUDA_PATH` or `CUDA_HOME` names, else in
`/usr/local/cuda`. The driver must be of the toolkit's major version or newer. The kernels are CUDA C in
`crates/cortiq-engine/src/gpu_cuda/`, compiled on first use for the card's architecture; the decode
attention is compiled for the model's head geometry.

**Decode** keeps the weights in their codec and reads each matrix once a token. One kernel, `mv_multi`,
takes several matrices against one input row in a launch (q, k, v and the head gate; gate and up). A warp
owns a row of the matrix; the input row is staged in shared memory once per block with the RMS norm and a
q8_2f column field folded in. The staged row is stored element-major with an odd stride, so the 32 lanes
of a warp read 32 different banks. A q4tp row's 32 scales sit in the lanes' registers and a group's scale
is a warp shuffle. Attention is three small kernels over the K/V mirror: scores with a warp per key row,
read once for the four query heads of a KV group; the exponentials and value sums per block; the sum over
blocks with the head gate.

**The prompt** expands each weight to a dense f16 plane once per chunk and multiplies with cuBLAS on the
tensor cores: f16 operands, f32 accumulation and f32 output. Attention is two batched GEMMs per layer
(scores and values, the four KV groups in one call) around a causal softmax, in runs of rows that keep
the score matrix near 384 MB.

**The far field** (`nystrom.rs`) keeps, for a sealed layer, the rows it reads exactly — the first rows,
the rows chosen to stay exact, the ring of the last 1800 — in a buffer laid out as a K/V mirror, and each
head's far sums over 32 landmarks: 18 MB a layer. A token adds two launches to the three of exact
attention: the ring row it replaces goes into the far sums, and the far part of the row's attention comes
out as one more block of the partial sums the near rows' kernels leave, under one shift with them. For
the seal the prompt's K/V rows and one query row in eight come off the card, and the host chooses the 248
exact rows among all the rows of the prompt. The dense arm reads the whole prompt before the seal.

The hybrid arm reads a long prompt the way the wgpu path does, so the card's memory stays at the seal's:

1. The first rows go exact, as many as the card holds beside the weights (8 192; 4 096 on a 16 GB card
   under the 27B).
2. The seal: the host builds each group's landmarks, sinks and window from the rows by index, and the card
   sums the far rows into each head's accumulators (`hy_far_insert_n`, 8 192 rows a tile). Before, the host
   replayed every row; at 32 000 tokens that took 7.3 s on 7 cores.
3. The rest of the prompt goes in chunks of 1 024 rows on the GEMMs. A chunk's rows sit after the far
   field's near rows. The near part of their attention is an exact layer's two batched GEMMs, the far part
   comes from the landmarks a row at a time (`hy_far_rows`), and a softmax takes both (`hy_softmax_hf`).
   The chunk's rows then move into the window, and the rows they push out go into the far sums. Each
   chunk's rows go to the host.
4. Before the prompt's last 512 rows the far field is built again over all the rows, the exact rows
   chosen among all of them. The last rows read it.

`CMF_O1_WHOLE=1` reads the whole prompt first on either arm and on the wgpu path, so the two can be
compared row for row.

## Precision

Decode is f32 in every mode. For the prompt, `CMF_CUDA_PREC` chooses:

| value | weight GEMMs | attention GEMMs |
|---|---|---|
| `fast` (default) | f16 operands, f32 accumulation | TF32 |
| `tf32` | TF32 | TF32 |
| `exact` | f32 | f32 |

`fast` is the class of the wgpu path's matrix-unit kernels. The FFN's middle, `act(gate) · up`, goes to
f16 divided by 16 and the GEMM multiplies it back, so a half holds magnitudes up to a million.

## Numbers

NVIDIA A40 (46 GB), driver 595.91, CUDA 12.8 libraries; a container with 7.65 CPUs of a Xeon Gold 6342.
`cortiq bench --core`, 60 tokens after a prompt of that length, medians of three runs, the two paths
taking turns. Vulkan is cortiq 0.8.66 with `CMF_O1=off` (exact attention, what the CUDA path runs).

| file | prompt, tokens | prompt, tok/s (Vulkan) | prompt, tok/s (**CUDA**) | first token, s (Vulkan) | first token, s (**CUDA**) | decode, tok/s (Vulkan) | decode, tok/s (**CUDA**) | peak VRAM, GB (Vulkan) | peak VRAM, GB (**CUDA**) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| q4tp | 1 000 | 3177 | **6132** | 0.31 | **0.16** | 82.9 | **116.9** | 3.6 | **3.5** |
| q4tp | 4 000 | 3789 | **6096** | 1.06 | **0.66** | 80.2 | **111.5** | 4.5 | **3.9** |
| q4tp | 16 000 | 2949 | **4808** | 5.43 | **3.33** | 54.3 | **92.7** | 5.5 | **4.9** |
| q8_2f | 1 000 | 513 | **5926** | 1.95 | **0.17** | 63.5 | **82.7** | 5.2 | **5.2** |
| q8_2f | 4 000 | 528 | **5927** | 7.58 | **0.67** | 60.1 | **80.0** | 6.1 | **5.6** |
| q8_2f | 16 000 | 507 | **4732** | 31.53 | **3.38** | 45.3 | **69.4** | 7.1 | **6.6** |

With `CMF_CUDA_PREC=exact` the q4tp prompt runs at 1807 / 1788 / 1587 tok/s at the three lengths; decode
is the same code in every mode. A 1 000-token prompt is one chunk, read in 0.16–0.3 s on either path, so
its tok/s moves more between runs than the others (CUDA 4524–6165, Vulkan 3132–3784).

### Past the seal

The 4-bit turbo file at 16 000 to 64 000 tokens: the far field over Vulkan (sealed at 8 192 rows), the far
field on CUDA (the prompt read whole, one seal) and CUDA with exact attention (`CMF_O1=off`), taking turns.
Medians of three runs of 60 tokens, then one run of 500 tokens a path for the long decode and the memory
the card holds while it decodes.

| prompt, tokens | path | prompt, tok/s | first token, s | decode, tok/s | decode over 500 tokens, tok/s | peak VRAM, GB | VRAM while decoding, GB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 000 | Vulkan, far field | 1001 | 15.99 | 83.6 | 85.2 | 4.6 | 4.2 |
| 16 000 | **CUDA, far field** | **2622** | **6.10** | 95.1 | **103.0** | 4.9 | **3.9** |
| 16 000 | CUDA, exact attention | 4828 | 3.31 | 92.6 | 92.1 | 4.9 | 4.9 |
| 32 000 | Vulkan, far field | 1030 | 31.07 | 83.8 | 87.0 | 4.6 | 4.2 |
| 32 000 | **CUDA, far field** | **2161** | **14.81** | 91.1 | **102.5** | 6.0 | **3.9** |
| 32 000 | CUDA, exact attention | 3533 | 9.06 | 74.7 | 74.8 | 6.0 | 6.0 |
| 64 000 | Vulkan, far field | 1061 | 60.29 | 86.0 | 85.9 | 4.5 | 4.2 |
| 64 000 | **CUDA, far field** | **1511** | **42.35** | 84.9 | **100.7** | 8.2 | **3.9** |
| 64 000 | CUDA, exact attention | 2149 | 29.79 | 53.5 | 53.4 | 8.2 | 8.2 |

The first token after the seal moves the far-field state onto the card and frees the prompt's rows, so a
60-token decode reads lower than a long one. The 8-bit file's far field on CUDA: 2535 tok/s, first token in
6.31 s and 68.5 tok/s at 16 000 tokens; 2113 tok/s, 15.15 s and 68.4 tok/s at 32 000.

Where the far field's first token goes at 32 000 tokens (14.8 s): the prompt's chunks 9.0 s, the queries
off the card 0.7, the K/V rows off the card 1.1, their way into the host's cache 1.0, the choice of the
exact rows 0.3, the seal 2.7 s. The seal takes layers two at a time on the pod's 7.65 CPUs; one at a
time it is 4.1 s (`CMF_O1_SEAL_PAR`).

## Agreement

The reference is the host with float activations (`CMF_GPU=0 CMF_SDOT=0`). Four prompts, 96 decoded tokens
each, every path forced along the same ids, the largest logit difference to the reference:

| file | path | top-1 as the reference | first token | later tokens |
|---|---|---:|---:|---:|
| q4tp | CUDA, `exact` | 384/384 | 0.0001 | 0.0002 |
| q4tp | **CUDA** | 384/384 | 0.020 | 0.016 |
| q4tp | Vulkan | 384/384 | 0.020 | 0.017 |
| q8_2f | CUDA, `exact` | 384/384 | 0.0001 | 0.0002 |
| q8_2f | **CUDA** | 384/384 | 0.019 | 0.023 |
| q8_2f | Vulkan | 384/384 | 0.014 | 0.015 |

Free greedy runs with exact attention on six prompts of 20 to 20 255 tokens (`CMF_O1=off` for the longest),
96 tokens each: CUDA and Vulkan give the same 576 ids for each file. A chat of three turns and two server requests that share a prefix (its K/V rows reused)
give the same text on both. The Vulkan rows are 0.8.67's: its first token after a prompt takes the
token graph's head, where cortiq 0.8.66 used the hybrid head for a q8_2f file (0.29 at the first token).

The far field has three checks. Its token kernels against `NystromState::step_group` on random states,
144 rows through a whole turn of the ring: 3.5e-5 at values up to 2.3 (a unit test on the card). From one
and the same seal of a 20 255-token prompt, the decode on the card against the decode on the host with
float activations, 96 tokens: the same top-1 at every step, logits within 0.0002 (q4tp) and 0.0004 (q8_2f).
Against the wgpu path taken the same way, both prompts read in f32: 96/96 and 0.025 (q4tp), 95/96 and 0.50
(q8_2f). At the default precisions the two paths' far fields part ways sooner, and so do two precisions of
one path: on that prompt the wgpu path's default and its f32 prompt differ by 0.04 in the mean logit
(q4tp) and by 0.65 (q8_2f), the CUDA path's the same. The seal amplifies the prompt's rounding; exact
attention does not. Facts planted in 60 000, 120 000 and 240 000 characters of Wikipedia text are answered
8 times of 8 with the far field on CUDA (`scripts/cuda/pod/chain_cuda_passkey.sh`).

## Hybrids: the Qwen3.5 family

A stack of GDN mixers and gated full attention with Q/K norms (`qwen3_5`, Qwen3.8-27B among them) runs on
its own arm, `gpu_cuda/hyb.rs` and `hyb.cu`, behind the same two graph contracts. The pipeline's draft
rounds, prompt lookup and the server run on it unchanged.

```bash
CMF_GPU=cuda cortiq run qwen38-27b-q4tp.cmf --prompt "..." --greedy --no-think
CMF_GPU=cuda cortiq serve qwen38-27b-q4tp.cmf --port 8080 --host 127.0.0.1
```

**Decode and verify** use one tensor-core kernel: `mma.sync` m16n8k16 with bf16 operands and f32 sums.
- At load the card repacks each q4tp matrix, so a lane loads its eight bytes of a 16-row tile at once.
- An input row reaches the kernel as two bf16 planes, about 17 significant bits, written by the kernel
  that produced the row.
- Up to sixteen rows cost about one: eight rows 1.05× a single row on a 3090, sixteen about 1.6×.
- A row's arithmetic does not depend on how many rows share the launch. A verify window therefore gives
  the plain token's bits, and the text with drafts is the text without them.
- Gate and up are one matrix whose tiles hold eight rows of each. The kernel's epilogue writes
  silu(gate) · up for the down projection.

**GDN and attention.**
- A GDN layer is two launches: the conv, its ring, the L2 norms and the gates in one, the delta rule in
  the other.
- In the delta rule a thread owns a column of the 3 MB state, so a warp reads 32 consecutive floats; the
  verify's copy of the state for a step back is written by the same launch.
- Attention reads f16 K/V mirrors.
- A token or a verify window is one CUDA graph, replayed with a record of its positions.
- A one-row call over a long matrix set takes one tile a block (gate/up 801 against 745 GB/s); the
  arithmetic does not depend on it.

**Drafts.**
- A round's MTP drafts are one CUDA graph: each step gathers its token's embedding row on the card (the
  first 65 536 rows of the embedding, repacked), runs the block and the shortlist head and takes the
  argmax there. One upload, one launch, the ids back.
- The verify picks each row's argmax on the card with the host's tie rule, so the logits stay there.
- A round that lands two tokens or more speculates without timing plain tokens first: a round costs
  about 1.25 plain tokens on this arm.
- Prompt lookup continues a draft that repeats an earlier stretch of the text. Its window is 8 rows, and
  16 after a lookup round whose drafts all held.
- After a partial accept, every GDN state goes back to the window's start and replays the accepted rows:
  two launches for all layers.

**The prompt** expands the repacked weights to f16 for cuBLAS, in chunks of 1024 rows. Attention runs on
the f16 K/V; the GDN glue runs in f32 kernels.

**Load.** Each kernel's PTX is cached on disk (`~/.cache/cortiq/cuda`, `CMF_CUDA_CACHE`), and the repack
runs on the card. The 27B file's plan builds in under 4 s.

**A chat's next turn.** A Qwen3.5 template renders a past answer without its think block, so the next
turn never extends the cached ids. The recurrent states cannot be rewound either. Instead, while it reads
a prompt, the card copies the GDN states at the prompt's last `<|im_start|>` (the assistant header), about
150 MB for the 27B file. A turn that starts with the ids before it goes back there and reads only what
follows. The attention rows before that point are prompt rows no decode wrote, so the copy stays exact
after any draft round. The draft head's rows before that point stay too. `CMF_KV_REUSE=0` reads every
turn from the start.

Three turns over a 10 KB file (`scripts/q27cuda/serve_chat.sh`), each turn carrying the model's own
answers:

| turn | prompt, tokens | read again | **from the snapshot** |
|---:|---:|---:|---:|
| 2 | 4 048 | 4 048 in 4.13 s | **338 in 0.50 s** |
| 3 | 4 119 | 4 119 in 4.29 s | **78 in 0.24 s** |

The texts of all three turns are the same both ways, and so is the decode rate (99 against 97 tok/s on
turn 2).

### Numbers on an RTX 3090

Qwen3.8-27B q4tp on an RTX 3090 (24 GB), driver 595.91, CUDA 12.8 libraries, a container with 6.8 CPUs.
`cortiq run --greedy --no-think`, 512 tokens; the Vulkan column is the wgpu path on the same card and
build. Eight chat prompts, then a copy task (60 lines of a 14 KB document reproduced) and an edit task (a
rename in a 10 KB file).

| prompt | Vulkan, drafts | **CUDA, drafts** |
|---|---:|---:|
| chat0: an LRU cache module | 53.6 | **118.5** |
| chat1: an SSD's FTL | 53.4 | **104.0** |
| chat2: an article in Danish | 40.8 | **72.7** |
| chat3: a refactor | 62.9 | **141.5** |
| chat4: trains | 65.5 | **138.6** |
| chat5: a JSON schema | 73.9 | **167.5** |
| chat6: a blog post | 48.0 | **89.0** |
| chat7: a summary | 63.3 | **125.9** |
| **chat, mean** | 57.7 | **119.7** |
| copy0 | 74.8 | **201.0** |
| edit0 | 71.6 | **220.1** |

- Without drafts (`CMF_GRAPH_SPEC=0`): 49.1 tok/s on CUDA, 40.8 on Vulkan.
- The text with drafts equals the text without them on every prompt checked (chat0, chat3, copy0, edit0).
  On Vulkan it differs on chat0, whose verify is int8.
- Prompt: 983 tok/s at 4 000 tokens (Vulkan 560), 929 at 16 000, 819 at 32 000.
- First token of chat0, the load included: 2.5 s.
- Through `cortiq serve`, four greedy requests with and without thinking: 86–173 tok/s against 48.9–49.1
  without drafts, the same texts (`scripts/q27cuda/serve_ab.sh`).
- The turbo file: facts planted in 60 000 characters of Wikipedia text are answered 8 times of 8. The first
  token comes in 21–23 s, against 52–58 s over Vulkan.

**Drafts over the far field.** Past a turbo file's seal a verify window's rows sit right after the near
rows (the sinks, the rows kept exact, the window), so a row reads its window's earlier rows as near ones and
the far field as it stood before the window (`hy_far_prep_b`, one body with the one-row kernel). The state
moves over the accepted rows only (`o1_spec_commit`): each takes the ring's next slot, and once the ring is
full the row it replaces goes into the far sums first. The ring's evicted row is folded in by a warp per
(head, landmark), the far part by 256 threads a head: past the seal a token costs 21.9 ms of kernels against
23.6 before, and 21.5 for the standard file at 1 000 tokens. `CMF_O1_SPEC=0` decodes past the seal without
drafts.

Past the seal on the RTX 3090 the turbo file decodes at 118–128 tok/s in `cortiq bench --core` and at 80.3 tok/s
on a real summary of 100 000 characters (42 % of the drafts kept, 45.2 without them; facts in 100 000
characters 8 of 8). The draft head reads the prompt's last 512 rows, warmed after the seal as over the wgpu
path's far field.

### Turbo on a 16 GB card

Qwen3.8-27B Turbo on an RTX 2000 Ada (16 GB, 15.6 GB usable), release build, `cortiq bench --core`: 60 tokens
after a prompt of that length (the bench's text repeats, so most drafts hold). The turbo file over Vulkan on
the same card and build, and the standard file on CUDA. Memory is in GB of 1024 MiB, the peak of the whole
run.

| prompt, tokens | first token, s (**CUDA**) | first token, s (Vulkan) | decode, tok/s (**CUDA**) | CUDA without drafts | decode, tok/s (Vulkan) | peak VRAM, GB (**CUDA** / Vulkan) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 000 | **2.55** | 3.58 | **87.3** | 13.9 | 27.9 | 14.6 / 14.1 |
| 4 000 | **9.71** | 14.88 | **86.9** | 13.6 | 26.7 | 14.9 / 14.3 |
| 16 000 | **43.2** | 70.4 | **94.4** | 13.8 | 25.4 | 15.0 / 14.8 |
| 32 000 | **86.2** | 135.6 | **93.5** | 13.8 | 26.7 | 15.0 / 14.8 |
| 64 000 | **174.6** | 277.9 | **93.8** | 13.8 | 26.5 | 15.0 / 14.8 |

- The standard file on CUDA: 2.56 s and 9.59 s to the first token at 1 000 and 4 000 tokens, then it runs
  out of the card's memory at 16 000.
- Real answers, up to 400 tokens: a summary of 30 000 characters of Wikipedia, first token 21.8 s on CUDA
  and 39.4 s over Vulkan, then 23.7 and 17.5 tok/s. A summary of 100 000 characters: 69.8 s and 114.3 s, then
  31.5 and 21.3 tok/s. Without drafts CUDA decodes at 13.7–13.8 tok/s and writes the same text. Vulkan
  writes the same text at 30 000 characters and differs by one word at 100 000.
- Facts planted in 60 000 and 100 000 characters: 8 of 8 each.
- A chat whose first turn is 40 000 characters, then two questions in one process: each turn reads the
  conversation again (26–28 s on CUDA, 40–49 s over Vulkan).
- Where a 1 000-row prompt chunk's 2.2 s go (`CMF_CUDA_PROF=1`): GEMMs 1.35 s (about 40 TFLOPS, the card's
  limit), the weights expanded to f16 0.33 s, the GDN scan 0.25 s, attention 0.15 s. A 32 000-token prompt
  spends 3.5 s building the far field again before its last rows: 0.5 s choosing the exact rows on the host,
  0.8 s putting the rows into the caches, 1.3 s summing the far rows on the card.

What keeps the 27B under 16 GB on CUDA:

- One allocation per repacked matrix, and one per plan for all of them: the card rounds each allocation up to
  2 MiB, which cost 0.95 GB on 64 layers.
- One allocation per GDN layer's state, and small constants in shared 8 MiB blocks.
- A prompt chunk's weight expands to f16 in 64 MiB bands, not whole: the gate/up pair of a layer is 356 MB.
- The decode attention's scratch is sized by the keys a call reads, not by the context cap: 181 MB → 30 MB.

### DFlash 2 beside the file

The published DFlash 2 drafter (`z-lab/Qwen3.8-27B-DFlash2`) drafts a round of seven tokens in one pass. It
has five layers, and its context is the trunk's rows after layers 5, 19, 33, 47 and 61. On this arm the
block runs on the card:
- the four-bit matrices go through the same tensor-core matvec;
- fc, the kernel projections and the selector run in f16 on cuBLAS;
- the row convolutions, the head norms and the attention over the context have kernels of their own.

The trunk's graphs copy the tapped rows out on their way, and the drafter's context is made from them on
the card.

```bash
hf download z-lab/Qwen3.8-27B-DFlash2 --local-dir dflash2
cortiq convert --model dflash2 --output qwen38-27b-q4tp.cmf --dflash-sidecar --quant q4tp   # writes qwen38-27b-q4tp.dflash.cmf
CMF_GPU=cuda CMF_DFLASH=1 cortiq run qwen38-27b-q4tp.cmf --prompt "..." --greedy --no-think
```

Each round goes to the drafter that lands more tokens at this card's prices. A block costs about 0.19 of a
plain token, and a verify of eight rows 1.24.
- A router in the sidecar's header reads the trunk's row at the tip. It is fitted on logged rounds at those
  prices (`cortiq dflash-route-fit … --prices`).
- Without a router, the drafters' measured holds decide.
- A copy stays with the MTP chain: a tail that repeats eight tokens or more, or lookups that keep landing.
  So does text from the high part of the vocabulary.

The ten prompts on the RTX 3090, release build, tok/s:

| prompt | MTP chain | **DFlash + router** |
|---|---:|---:|
| chat0 | 121.2 | **125.8** |
| chat1 | 102.1 | **103.4** |
| chat2 | 72.8 | **69.9** |
| chat3 | 141.5 | **152.9** |
| chat4 | 138.8 | **156.5** |
| chat5 | 167.0 | **188.2** |
| chat6 | 93.7 | **97.1** |
| chat7 | 124.7 | **133.0** |
| **chat, mean** | 120.2 | **128.4** |
| copy0 | 198.9 | **183.5** |
| edit0 | 220.3 | **197.6** |

- The texts are the same as without drafts, and so are four server requests and a three-turn chat.
- The block is built once the first prompt has been read (0.9 s), so the first token comes 0.5 s later.
- A copy or an edit loses 8–10 %. The block's first round makes the prompt's context once: 100 ms on the
  card, and more in host copies of the tapped rows.
- A trunk without an MTP head ([Arete-27B Turbo](https://huggingface.co/infosave/Arete-27B-Turbo-cmf)) drafts
  every round with the block: 49.2 → 102.1 tok/s on chat0, the same text. The sidecars of Qwen3.8-27B, Arete-27B
  Turbo and OrcaCyber-Nano-1.0 Turbo, with routers at these prices, are on Hugging Face beside the files.

## Dory: the looped nGPT

Nemotron Labs Dory has an input block, a recurrent block that runs several times over the same weights and
an output block; a sub-layer is attention or a SwiGLU MLP, and every row lives on the unit sphere. It runs
on the hybrid arm's kernels (`gpu_cuda/hyb/dory.rs`, `dory.cu`), q4tp files only.

```bash
CMF_GPU=cuda cortiq run dory-turbo.cmf --prompt "..." --no-think
CMF_GPU=cuda CMF_MAX_SEQ=131072 cortiq serve dory-turbo.cmf --port 8080 --host 127.0.0.1
# in another shell, once it listens
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "dory", "messages": [{"role": "user", "content": "Hello"}], "enable_thinking": false, "stream": true}'
```

The server's endpoints and settings are in [The server](#the-server) and in
[docs/DORY.md](DORY.md#server); `"enable_thinking": false` asks Dory for a direct answer.

- **A token**: every matrix through the arm's tensor-core matvec, eight warps a tile and a tile a block
  (Dory's matrices are 2560 to 7168 columns wide). Gate and up are one pair with their scales in the q4tp
  ladders, so the matvec's epilogue writes silu(g) · u. Between the matvecs: the rotation with the unit
  heads and the query scale, one pass over the keys (flash decoding, each block under its own maximum), the
  gate, the nGPT residual with the row in registers. K and V are f16: a sliding layer's in a ring of its
  window and a turn's rewind, a full layer's at their position. Each stage of a token is one CUDA graph.
- **The router** of a turbo file decides after the first pass: the card runs the input block and that
  pass, the host scores the state (10 KB), and the card runs the output block, or the second pass first.
- **A prompt** goes by GEMMs, 512 rows at a time: each weight expanded to f16 once a chunk, a full layer's
  attention as two batched GEMMs around a masked softmax (128 query rows a pass, `CMF_DORY_ATT_ROWS`), a
  sliding layer's the same over its window unwrapped from the ring. On a turbo file these rows take one
  pass. The last ((n − 1) mod 64) + 1 rows take every pass on the tensor-core path, as the wgpu path's last
  chunk does.
- **The seal** of a turbo file: the full layers' rows come to the host and leave the card, the rows the far
  field would lose are chosen and kept exact (`pick_exact_rows`), and the far fields go up as the arm's. The
  host builds each KV head's landmarks, sinks and window from the rows by index (`seal_gathered_rows`), the
  card sums the far rows (`hy_far_insert_n`). Past it a token reads its exact rows (sinks, the chosen ones,
  the window) and 32 landmarks a head.
- **A long turbo prompt** stays within a fixed ceiling, as on the wgpu path and the hybrid arm:
  1. The first 8 192 rows go exact (fewer on a card without room for them; `CMF_O1_PREFIX_MAX` by hand), then
     seal. Their rows open an archive on the host (RAM, or files under `CMF_O1_SPILL`).
  2. The rest goes in chunks of 512 rows on the GEMMs. A full layer's rows sit after the far field's near
     rows: the near part of their attention is an exact layer's batched GEMMs, the far part comes from the
     landmarks a row at a time (`hy_far_rows`), and a softmax takes both (`hy_softmax_hf`, `hy_attn_out_f`).
     The chunk then moves into the window, and the rows it pushes out go into the far sums. Each chunk's rows
     go to the archive.
  3. Before the prompt's last 512 rows the far field is built again over all the rows, the exact rows chosen
     among all of them. The last rows read it: the last ((n − 1) mod 64) + 1 take every pass, up to 16 at a
     time after the near rows, as a verify window does on the hybrid arm.

  A prompt that ends within 512 rows of the prefix is read exact and sealed at its end.

### Dory on an RTX 3090

Release build, the same card and build for both columns; Vulkan is the wgpu path.

| | CUDA | Vulkan |
|---|---:|---:|
| `dory-turbo`, 12 real prompts of 200 tokens, tok/s | **201.4** | 120.9 |
| `dory-q4tp-v2`, the same, tok/s | **159.6** | 86.9 |

`cortiq bench --core`, 60 tokens after a prompt of that length:

| prompt, tokens | first token, s (CUDA) | first token, s (Vulkan) | decode, tok/s (CUDA) | decode, tok/s (Vulkan) |
|---:|---:|---:|---:|---:|
| `dory-turbo` 1 000 | **0.26** | 1.09 | **231.9** | 110.1 |
| 4 000 | **0.78** | 4.90 | **215.2** | 88.0 |
| 16 000 | **6.11** | 39.05 | **212.7** | 84.1 |
| 32 000 | **13.64** | 78.42 | **216.0** | 85.2 |
| 64 000 | **32.95** | 162.58 | **214.1** | 91.6 |
| `dory-q4tp-v2` 1 000 | **0.36** | 1.66 | **156.9** | 72.1 |
| 4 000 | **1.17** | 7.64 | **146.0** | 58.3 |
| 16 000 | **5.38** | 60.07 | **127.9** | 33.3 |
| 32 000 | **12.82** | 197.27 | **111.3** | 21.4 |

- The greedy texts of the 12 prompts are the CUDA path's own in a second run, and the wgpu path's on two
  files of 128 tokens; the prompt's last logits agree with Vulkan's within a KL of 4e-6 to 7e-4.
- Facts planted in 60 000 characters of Wikipedia (a pass key, an access code, a password, a room number):
  8 of 8, first token 5.7–6.4 s, decode 163–172 tok/s past the seal.
- The far field holds 257 MB of K/V past the seal (Vulkan 502 MB). In 0.8.70 and 0.8.71 the card's peak
  grew while a long prompt was read, `dory-turbo` 3.7 GB at 1 000 tokens, 5.2 at 16 000, 7.7 at 64 000 (Vulkan
  2.9, 3.6, 3.6): the prompt was read whole before the seal. It stays flat now, see
  [Dory on a 16 GB card](#dory-on-a-16-gb-card).
- Facts in 100 000 characters: 8 of 8 as well, first token 9.9–10.5 s. Wikitext-2 perplexity, 12 windows of
  512 tokens read by `cortiq ppl`: 13.689 against Vulkan's 13.683 (`dory-turbo`), 13.696 against 13.696
  (`dory-q4tp-v2`).

### Dory on a 16 GB card

`dory-turbo` on an RTX 2000 Ada (16 GB), release builds: this one, 0.8.71 (the prompt read whole, then
sealed) and the wgpu path (Vulkan) on the same card, taking turns. `cortiq bench --core`, 60 tokens after a
prompt of that length; the peak is the card's over the whole run, in GB of 1024 MiB
(`scripts/dory_cuda/ceiling.sh`).

| prompt, tokens | first token, s (**CUDA**) | 0.8.71 | Vulkan | decode, tok/s (**CUDA**) | 0.8.71 | Vulkan | peak, GB (**CUDA**) | 0.8.71 | Vulkan |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 000 | **0.51** | 0.51 | 1.84 | **84.0** | 84.0 | 63.9 | **3.44** | 3.49 | 2.92 |
| 4 000 | **1.72** | 1.73 | 8.52 | **79.0** | 79.0 | 56.0 | **3.49** | 3.66 | 2.93 |
| 16 000 | **8.84** | 10.80 | 70.5 | **80.7** | 80.3 | 55.9 | **3.80** | 4.99 | 3.52 |
| 32 000 | **17.07** | 25.21 | 149.0 | **80.2** | 80.1 | 56.1 | **3.80** | 5.72 | 3.52 |
| 64 000 | **33.41** | 69.14 | 306.0 | **80.2** | 80.3 | 53.9 | **3.80** | 7.47 | 3.52 |

- From 16 000 tokens on the card holds 3.80 GB whatever the prompt's length: the peak is the exact prefix's
  last chunk, with the nine full layers' 8 192 rows on the card (288 MiB of K/V and 144 MiB of queries) and the
  attention's score buffers. The rows leave the card before the far fields go up. Past the prefix a 512-row
  chunk costs the same at any position, so the first token at 64 000 tokens comes in half 0.8.71's time.
- 12 real prompts of 200 tokens: 75.5 tok/s on CUDA, 58.9 over Vulkan, 99.1 % of the text the same as
  Vulkan's, as in 0.8.71 (a short prompt takes the same path as before). Wikitext-2 perplexity, 12 windows of
  512 tokens: 13.689 (Vulkan 13.683), as before.
- Facts planted in 60 000 and 100 000 characters: 8 of 8 each, first token 8.5–9.5 s and 13.1–13.7 s (0.8.71
  9.9–11.4 and 17.2–18.1 s). A summary of 100 000 characters (about 25 000 tokens): first token 14.2 s, 19.5 in
  0.8.71, 115.5 over Vulkan, then 80 tok/s.
- Past the prefix the prompt is read through the far field, as the wgpu path reads it, where 0.8.71 read
  every row exact. A long answer is therefore closer to Vulkan's: on that summary the two share their first 221
  characters and go on nearly word for word, while 0.8.71 shares 76 and words the summary its own way.
- The host holds the archive while the prompt is read, 92 KB a row: at 64 000 tokens the process peaks at
  8.0 GB of RAM, against 21.1 GB in 0.8.71. With `CMF_O1_SPILL=DIR` the rows wait in files (5.45 GB, removed
  once the far field is built again) and the process keeps 1.25 GB of its own memory beside the mapped file;
  the first token and the text are the same.
- `cortiq serve` with a document of 60 000 characters (15 277 tokens): read in 8.3–9.4 s and answered at
  79 tok/s, the card at 3.77 GB at most over the server's whole run. Over Vulkan: 66.4 s, 55 tok/s, 4.34 GB,
  and an answer that begins the same (`scripts/dory_cuda/serve_check.sh`; a follow-up turn, a tool call, a
  streamed answer and two slots at once too).

## Sub-1-bit files: the NVG converter and trainer

The NVG path — `convert --quant blr --blr-method nvg`, `nvg-bench`, `nvg-train` — runs whole on the card under
`CMF_GPU=cuda`, with no Vulkan adapter: the calibration forward and its Grams, the encoder (whitening, latents,
the gauge rotation, the closed-form metric, the discrete knots) and the trainer (teacher top-k, forward, the
reverse sweep through GDN mixers and gated attention, Adam on the metric, the sign latents). Files, snapshots and
saved training states are those of the wgpu path: a state saved by one backend resumes on the other. How it is
built and how it agrees with the wgpu path: [BLR_NVG.md §8](BLR_NVG.md#8-on-cuda-cmf_gpucuda).

```bash
CMF_GPU=cuda cortiq convert --model <hf dir> --quant blr --bpw 0.55 --blr-method nvg --calib calib.txt --output m.cmf
CMF_GPU=cuda cortiq nvg-train m.cmf --teacher teacher.cmf --calib text.txt --tokens 1048576 --window 512 --batch 8 \
    --lr 1e-3 --topk 64 --train-signs --sign-opt fact-mom --output m-trained.cmf
```

One RTX PRO 6000 Blackwell (96 GB); the wgpu column is the same card through Vulkan:

| | wgpu | CUDA |
|---|---:|---:|
| Qwen3.5-0.8B at 1.0 bpw: whole conversion | 492 s | 64 s |
| calibration of a layer / encode of a layer | 2.6 s / 17.3 s | 0.45 s / 1.5–1.7 s |
| training step, 8 × 512 tokens, metric and signs | 0.69 s | 0.28 s |
| 1 M tokens of training, whole run | 227 s | 97 s |
| Qwen3.8-27B at 0.55 bpw: teacher top-64 pass | 2.7k tok/s | 5.0k tok/s |
| training step, 8 × 512 tokens, metric and signs | 5.48 s | 2.97 s |
| 1 M tokens: 256 steps and their teacher pass | 29.5 min | 16.2 min |
| encode of a layer (three tensors in flight) | 103–107 s | 28–30 s |

The held-out KL after the 0.8B's training is 1.4440 on CUDA and 1.4490 on wgpu; a conversion repeated on CUDA
gives the same bytes.

## Inkling on a card smaller than the file

The 15.1 GB Inkling-2-Mini file takes about 14 GB of a card on CUDA. On a smaller one the build keeps the dense
part, the head and the drafter on the card and places the routed experts by how often a token reads them: the 12
loop layers (6–17) run three times a token, so their experts stay on the card first, and the layers before and
after the loop go to mapped host memory, which the same kernels read over the bus. The last layer the card reaches
keeps part of its experts. The hybrid arm spills in build order; here that would push loop layers out before the
first layers. Past the weights the card keeps the K/V of every application, the row planes the build takes after
them and a GiB for cuBLAS and the call graphs. The log says where everything went:

```
inkling2_loop on CUDA: 9.3 GB of weights on the card beside 0.87 GB of K/V and 2.06 GB kept for the calls,
4.9 GB of routed experts (layers 3-5, 18-23) in mapped host memory, read over the bus; 81 % of a token's
expert reads stay on the card
```

RTX 3060 (12 GB, PCIe 4.0 x16, limited to 120 W), Core i9-11900K, 64 GB, driver 580.178, CUDA 12.4 libraries,
`CMF_MAX_SEQ=16384`, `cortiq bench --core --ignore-eos --ctx 4096 --tokens 8000`:

| | |
|---|---:|
| prompt, 4 096 tokens | 1175 tok/s (3.5 s) |
| decode, 8 000 tokens | 63.3 tok/s |
| peak card memory | 11.2 GiB of 12 |
| pinned host memory | 4.9 GB |
| the same file on the host's CPU (`CMF_GPU=0`) | 7.2 tok/s |

The same placement serves any card: `CMF_GPU_VRAM_MB` places as a smaller card would, `CMF_MAX_SEQ` sizes the
K/V, `CMF_HYB_RESERVE_MB` names the room kept past the K/V instead of the planes and the GiB, `CMF_INKLING_ROWS`
reads a prompt in fewer rows a call (more room for experts). A spill past three quarters of the host's room
(`MemAvailable`, or a container's limit) is declined and the host runs the sequence, as is any spill under
`CMF_HYB_HOST_EXPERTS=0`.

## Qwen4-35B-A3B on a Blackwell card

Three things make this model faster on compute capability 12.0 (RTX 50, RTX PRO Blackwell): experts stored as NVFP4 and
multiplied by the FP4 tensor cores, a DFlash 2 drafter beside the file, and prompt kernels that keep their state on the
tensor cores. The `q4tp` file gets the last two as well, and it is the one to take for any other device.

```bash
cortiq convert --model Qwen/Qwen4-35B-A3B --quant nvfp4 --output qwen4-35b-a3b-nvfp4.cmf
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir dflash2
cortiq convert --model dflash2 --quant q8_2f --output qwen4-35b-a3b-nvfp4.cmf --dflash-sidecar
CMF_GPU=cuda cortiq serve qwen4-35b-a3b-nvfp4.cmf --port 8080 --host 127.0.0.1
```

The server's endpoints and settings are in [The server](#the-server).

- **`--quant nvfp4`** stores the routed and shared experts as NVFP4 and everything else as the `q4tp` profile does. A
  draft-head file (`.mtp.cmf`) beside it has to be `nvfp4` too.
- **The drafter** `<model>.dflash.cmf` is loaded when it lies beside the file. It drafts a block a round; greedy requests
  accept by argmax, sampled ones draw at every row of the window, so they draft too. `CMF_DFLASH_PICK=mtp` keeps the MTP
  head, `CMF_DFLASH=0` leaves the drafter out.
- **A prompt** reads its experts on the FP4 cores with the inputs rounded to NVFP4 in two terms, its sparse attention over
  the blocks that eight neighbouring queries keep together, and the gated delta rule 16 tokens a step with the state held
  in the accumulators of the tensor cores.

RTX PRO 6000 Blackwell Server Edition, `cortiq serve`, one request at a time, greedy, 1 024 new tokens, tok/s:

| | 0.9.44, `q4tp` | `q4tp` | `nvfp4` |
|---|---:|---:|---:|
| decode, thinking on: conversation | 302 | 384 | 337 |
| decode, thinking on: JSON | 414 | 717 | 618 |
| decode, thinking on: prose | 265 | 285 | 263 |
| decode, thinking off: conversation | 183 | 329 | 331 |
| decode, thinking off: JSON | 183 | 592 | 573 |
| decode, thinking off: prose | 183 | 269 | 261 |
| prompt of 16 700 tokens | 9 645 | 17 107 | 17 281 |
| prompt of 33 400 tokens | 8 159 | 16 927 | 17 335 |
| peak card memory, GB | 25.6 | 25.9 | 27.1 |

0.9.44 drafts with the MTP head, and with thinking off it does not draft on CUDA at all: that was a defect, so the rows with
thinking on are the ones that compare the kernels and the drafters. With the MTP head the `q4tp` file now decodes them at 340,
458 and 301 tok/s; without any draft both files decode at 208, against 187 in 0.9.44. At temperature 0.7 and top-p 0.95
the three texts run at 257, 389 and 217 tok/s against 170 in 0.9.44. Greedy text can differ between drafters: the rows of
a window are not rounded exactly as a single row is.

Perplexity over windows of 16 384 tokens (6 a text), lower is better:

| | 0.9.44, `q4tp` | `q4tp` | `nvfp4` |
|---|---:|---:|---:|
| wikitext-2 | 6.825 | 6.818 | 6.787 |
| source code | 2.961 | 2.960 | 2.947 |

The idea of NVFP4 experts and the block-union attention come from NInfer (Apache-2.0) and Basalt (MIT). No other Blackwell
card was measured here.

The kernels a prompt and a window run on are shared with older cards. NVIDIA L4 (24 GB), the same `q4tp` file, MTP head:

| | 0.9.44 | now |
|---|---:|---:|
| decode, thinking on: conversation / JSON / prose, tok/s | 89 / 123 / 80 | 90 / 117 / 76 |
| decode, thinking off, tok/s | 56 / 56 / 56 | 88 / 120 / 78 |
| decode without drafts, tok/s | 56 | 57 |
| prompt of 16 700 tokens, tok/s | 1 741 | 2 480 |
| prompt of 33 400 tokens, tok/s | 1 438 | 2 458 |
| peak card memory, GB | 23.5 | 23.5 |
| perplexity, 4 windows of 16 384 tokens, text / code | 5.787 / 3.233 | 5.793 / 3.231 |

A round of drafts takes 22 ms in both versions; the rates with thinking differ because the replies do.
With the DFlash 2 drafter the L4 decodes the three texts at 88, 152 and 73 tok/s, thinking off, and holds 1.5 GB less.

### Qwen4-35B-A3B on a 16 GB card

The `nvfp4` file holds 16.9 GiB of experts. On a card that cannot hold them all, the routing profile beside the file
(`<file>.profile`) picks the hottest experts for an arena on the card, and the rest wait in page-locked RAM. A window's
misses come in before their layer runs.

- **The arena makes room for the attention caches.** It sits in a range of virtual memory (the CUDA VMM API) mapped in
  chunks of 32 MiB. A pass whose caches would not fit takes the arena's last slots, and a sequence that starts again at
  position 0 gives them back. `CMF_QWEN_ELASTIC=0` keeps the arena at its size from the start.
- **Decode windows run on the tensor cores inside CUDA graphs.** On compute capability 12, full decode windows—including
  PLE embeddings, QSA attention, head projection, DFlash drafting, and batched settle—are captured in CUDA graphs
  with fused router/units kernels and PDL prefetches across the GDN path. Three tensor-core families drive decode:
  - `CMF_QWEN_MV_TC`: the q8_2f matvecs in TF32/FP16;
  - `CMF_QWEN_EXP_TC`: the NVFP4 experts in BF16/FP16 with fast NVFP4 dequant and FP16 activations;
  - `CMF_QWEN_HC_TC`: the hyper-connection mix in TF32.

  They are on by default for Qwen4-35B-A3B on compute capability 12. `=0` turns one off; `=1` turns it on for other
  cards and models. `CMF_QWEN_EXP_TC_TILES=<gate/up>,<down>` sets the experts' row tiles (default `1,4`).
- **A prompt** on a 16 GB card defaults to layer-major prefill in 2 048-token chunks with lean scratch buffers,
  page-locked host expert registration, and overlapped expert transfers across both prompt and decode. It reads
  16 700 tokens at 13 532 tok/s and 33 400 tokens at 14 355 tok/s without shrinking the decode arena.
- `CMF_CUDA_CARD_MB=<n>` makes the engine plan for a card of n MiB. The numbers below were taken that way, on a larger
  card whose other memory another process held.
- `CMF_QWEN_ZERO_COPY=1 CMF_QWEN_ZC_SWAPS=1` keeps every window on the card as a CUDA graph. A miss is read in place
  over PCIe, and the hottest misses swap into the arena between windows on two side streams. Once the arena has
  settled a window takes 6.0 ms, as with every expert on the card. After a change of topic each miss read in place
  costs 0.2–0.3 ms, so this stays off.

RTX PRO 6000 Blackwell Server Edition, `cortiq serve`, one request at a time, greedy, thinking off, 1 024 new tokens,
tok/s:

| | 16 GB, 0.9.46 | 16 GB, now | whole card, 0.9.46 | whole card, now |
|---|---:|---:|---:|---:|
| conversation | 259 | 435 | 320 | 480 |
| JSON | 467 | 1 009 | 553 | 1 130 |
| prose | 231 | 339 | 253 | 371 |
| prompt of 16 700 tokens | 4 800 | 13 532 | 16 500 | 19 847 |
| prompt of 33 400 tokens | — | 14 355 | — | 19 675 |

The 16 GB card is the same card limited to 16 303 MiB; the engine's peak there was 15.7 GB (`16 070 MiB`, with
cold-arena first-pass decode at 413, 996 and 329 tok/s), and 24.0 GB decode-only on the whole card (25.3 GiB at 32K
context). With the three tensor-core switches at `=0` the baseline whole card decodes at 330, 572 and 260 tok/s.
Perplexity through 8-row windows (`CMF_QWEN_CUDA_CHUNK=8`, 4 windows of 1 024 tokens): 5.452 on text and 5.671 on code
(against 5.434 and 5.670 without tensor cores). Chunks of 4 096 tokens give 5.432 on text and 5.671 on code.

### Qwen4-35B-A3B `q4tp` on a 12 GB card

The `q4tp` file has 15.7 GiB of experts, and a 12 GB card holds a little less than half of them beside the rest of the model. The others
stay in page-locked RAM (28 GB with the n-gram table; without that much the engine pins what fits). While a window of drafts is
computed, the experts a layer misses are shared between the bus and the processor's cores so that both end together: the ones asked for
most lately come over the bus and stay on the card, the cores compute the others. While a prompt is read, what the answer will need stays
on the card.

`cortiq serve`, one request at a time, greedy, thinking off, 256 new tokens, the draft head and the DFlash 2 drafter beside the file:

| tok/s | V100, 12 GB of it, 0.9.74 | now | RTX 3060, 0.9.74 | now |
|---|---:|---:|---:|---:|
| code | 117 | **172** | 99 | **144** |
| JSON | 152 | **183** | 109 | **152** |
| prose | 102 | **108** | 67 | **87** |
| Russian | 92 | **95** | 55 | **79** |
| an answer after 1 778 tokens | 68 | **129** | 71 | **111** |
| an answer after 7 349 tokens | 62 | **104** | 61 | **94** |
| reading 1 778 tokens | 719 | **960** | 1 479 | **1 684** |
| reading 7 349 tokens | 933 | **1 005** | 1 958 | **1 973** |

The V100 sits on PCIe 3.0 x8 with four threads of a Xeon E5-2690 v4 (AVX2) taking part, the RTX 3060 on PCIe 4.0 x16 with a Core
i9-11900K (AVX-512 VNNI); its 0.9.74 needed `CMF_QWEN_MV_F16_TC=0` to answer at all (compute capability 8.0 to 8.9, fixed since). At
temperature 0.7 the RTX 3060 gives 144, 146, 81 and 77 tok/s on the first four. `CMF_QWEN_CUDA_CHUNK=4096` reads the 7 349 tokens in 5.2 s instead of 7.3 on the V100; its larger buffers take
326 of the card's 4 819 experts, and the answer after them comes at 86 tok/s instead of 98–104.

### Qwen4-35B-A3B `q8_2f` on a 24 GB card

The 8-bit file has 30.1 GiB of experts. A 24 GB card takes about 6 200 of the 10 240, the others wait in page-locked memory of the
engine's own (14 GB), each in one of the two places and never in both. The experts a layer misses are copied up inside the pass by the card itself,
once each, and the pass goes on with them in their slots; between passes the experts used least go back down. No pass waits for the processor.
Where the expert that gives up its slot has no copy in the RAM, the card swaps the two in one go: the bus carries both ways at once.

- It is on by itself for 8-bit experts where the RAM holds them with 4 GB to spare; `CMF_QWEN_TIER=1` takes the other codecs too, `=0` turns it off (missed experts
  are then computed on the processor or read from the file's pages).
- `CMF_QWEN_TIER_HALF=<passes>` (10): an expert's use counts for half after so many passes. `CMF_QWEN_TIER_TRADE=0` turns the swaps off.
- `CMF_QWEN_TIER_CHECK=<file>`: when the file appears, the next pass compares every expert on the card and in the RAM with the model file.

`cortiq serve` on an RTX PRO 4000 Blackwell (24 GB, PCIe 3.0 x16) in a virtual machine with 10 processor threads (AVX2) and 31 GB of RAM;
Agent-Venus-35BA3B `q8_2f` (56.5 GB), the draft head and the DFlash 2 drafter beside the file, the model's own sampling, 256 new tokens, room for four conversations (`CMF_SERVE_SLOTS=4`), one asked at a time:

| tok/s | 0.9.76 | now |
|---|---:|---:|
| code | 12.7 | **127.7** |
| JSON | 17.2 | **147.2** |
| prose | 13.7 | **98.4** |
| Russian | 11.6 | **110.1** |
| reading 1 778 tokens | 114 | **1 620** |
| reading 7 349 tokens | 129 | **3 249** |
| first word of a short question | 3.3–6.2 s | **0.4 s** |
| first request after the start | 240 s | **30 s** |

0.9.82 against 0.9.81 on the same machine, answers of 500 tokens, harmonic mean of the four kinds: 129 → **144** tok/s. Prompts of 700 tokens and
256 tokens out, reading included: two requests at once 127 → **139**, four 180 → **193**.

### Several requests at once with Qwen4-35B-A3B

`cortiq serve` answers up to eight conversations at once from one copy of the model: the next tokens of all of them come out of one common
pass, and long prompts that arrive together are read together. It works the same way when the model is cut over several cards.

- `CMF_SERVE_SLOTS=N` sets the number of conversations (one for every four processor threads by default, four at most without it). One request
  alone runs as before.
- `--gpus N` keeps a whole copy of the model on each of N cards; every copy answers several conversations (`CMF_SLOTS_PER_GPU`), and a request
  goes to the card with the fewest.

The RTX PRO 4000 above, Agent-Venus-35BA3B `q4tp` (every expert on the card), 3 036–3 440 tokens in, 256 out, no draft head; all answer
tokens over the time of the whole group, reading included, median of three:

| tok/s together | 0.9.76 | now | now, cut in two |
|---|---:|---:|---:|
| 1 request | 87.3 | **102.0** | 95.6 |
| 2 requests | 89.9 | **141.1** | 140.9 |
| 4 requests | 92.5 | **182.8** | 176.6 |

"Cut in two" is one card standing for two of 11.4 GB (`CMF_CUDA_TWICE=1 CMF_CUDA_DEVICES=0,0`), not two real cards. With the draft head and
short questions (154–185 tokens in) four requests get 292.3 tok/s together where 0.9.76 gave 171.0.

### Qwen4-35B-A3B on an A100

One A100-SXM4-40GB (12 processor threads, 83 GB of RAM) under `cortiq serve`, Agent-Venus-35BA3B (`q2tp`: Qwen4-35B-A3B), room for four conversations,
the model's own sampling. "One request" has the draft head and the DFlash 2 drafter (`CMF_DFLASH_ANY_TRUNK=1`), 83–1 778 tokens in, the harmonic mean of code,
JSON, prose, Russian and a retelling; the last three columns have no drafts (`CMF_QWEN_MTP=0`), about 3 100 tokens in, 256 out, all answer tokens over the
time of the whole group, reading included. 0.9.77 → now, tok/s:

| file | one request, 0.9.77 | now | 1 request, no drafts | 2 at once | 4 at once |
|---|---:|---:|---:|---:|---:|
| `q4tp` | 189.3 | **280.3** | 104.9 → **146.9** | 106.5 → **226.9** | 106.8 → **316.5** |
| `q2tp` | 184.0 | **235.8** | 103.3 → **143.4** | 102.5 → **224.7** | 103.5 → **310.8** |
| `nvfp4` | 185.1 | **267.2** | 99.4 → **142.5** | 102.4 → **218.3** | 103.0 → **288.5** |
| `q8_2f` | 191.7 | **254.4** | 90.9 → **127.4** | 98.8 → **198.7** | 101.1 → **284.9** |

- The kernels of a decode step ask for a block's weights before they prepare its inputs (`CMF_QWEN_ASK`), and a prompt's experts are unpacked in fewer instructions.
- A step's recorded graph starts in three pieces: a card waits for the whole of a graph before its first launch.
- The card draws the likeliest few out of the 248 320 tokens and groups a prompt's rows by expert; the processor did both.
- The 8-bit experts lie in the arena, not as separate matrices (`CMF_QWEN_TUBE_ARENA=0`: as before).
- With the drafters on, `q4tp`, exactly 3 393 tokens in and 256 out: 167.5 / 220.6 / 298.9 tok/s for 1 / 2 / 4 requests at once; without them 144.7 / 226.6 / 310.4, and 0.9.77
  without them 106.9 / 106.8 / 106.7. Common passes draft only where it pays (`CMF_QWEN_TALKS_PACE`): four JSON tables at once give 488 tok/s together, four Python modules 460.
- Perplexity through windows of eight rows, 10 230 tokens: `q4tp` 13.311 → 13.294, `nvfp4` 13.265 → 13.318 (rounding; weights and formats are the same).

### Qwen4-35B-A3B on two RTX 4090

Two RTX 4090 of 24 GB (AMD EPYC 7543, 25 of its cores), `cortiq serve qwen4-35b-a3b-q4tp.cmf --gpus 2`: a whole copy of the model on each card, up to
four conversations a copy, the n-gram table once in RAM (11.4 GB). With the DFlash 2 drafter (`CMF_DFLASH_ANY_TRUNK=1`), the model's own sampling with
repetition penalty 1.1, about 3 393 tokens in, 256 out; all answer tokens over the time of the whole group, reading included:

| tok/s together | 0.9.79, cut over both cards | 0.9.80, a copy a card | first word |
|---|---:|---:|---:|
| 1 request | 164 | **198** | 0.28 s |
| 2 requests | 201 | **391** | 0.28–0.32 s |
| 4 requests | 270 | **529** | 0.28–0.6 s |

- `--gpus N` weighs only what goes to a card: the n-gram table stays in RAM, so a 31.4 GB `q4tp` file is a copy a card on 24 GB cards and not a cut.
- The drafts of the conversations of a common pass are made in one pass of the drafter (`CMF_QWEN_DFLASH_JOINT=0`: one after another).
- The repetition and presence penalties are put on the rows by the card, which then sends the likeliest few tokens; whole rows of 1 MB came down before.
- The tensor-core kernels of a decode step are on by default on RTX 40 too. Loss token by token over 40 920 tokens with `CMF_QWEN_MV_TC` on and off:
  +0.0006 ± 0.0012, no difference to be seen.
- A prompt's rows go to the card ahead of it on 24 GB cards as well, and its experts read their weights 64 bytes at a time: 3 393 tokens in 0.28 s.

### Qwen4-35B-A3B with images

Qwen4-35B-A3B reads pictures through its vision encoder, a 27-block ViT of 0.45 B parameters kept in a file of its own
beside the model:

```bash
python3 tools/qwen4_mtp_fetch.py --repo Qwen/Qwen4-35B-A3B --prefix model.visual. --out qwen4-vision
cortiq convert --model qwen4-vision --output qwen4-35b-a3b.vision.cmf --vision-sidecar
CMF_GPU=cuda cortiq run qwen4-35b-a3b-nvfp4.cmf --image photo.jpg --no-think --prompt "What is in this picture?"
```

- **The file** is found beside the model as `<model>.vision.cmf`, `<model>.vis.cmf` or by the family name:
  `qwen4-35b-a3b.vision.cmf` serves `qwen4-35b-a3b-nvfp4.cmf` and `qwen4-35b-a3b-q4tp.cmf`. `CMF_QWEN_VISION=PATH` names
  another one, `CMF_QWEN_VISION=` turns pictures off.
- **A picture** is resized as Qwen's processor does it, to sides that are multiples of 32 and at most
  `CMF_QWEN_IMAGE_MAX_PIXELS` pixels (1 048 576 by default, 1 024 image tokens; `--image-max-pixels` for one run).
- **Positions.** The image tokens turn by interleaved MRoPE (sections 11/11/10): a table of every prompt position's
  (t, h, w) stays on the card beside the CUDA graphs, and the attention and QSA index kernels read it. The text after a
  picture goes on from its plain index.
- **Memory.** On a card the expert arena fills, the arena gives the tower its room for the moment and takes it back with
  the prompt. On a card with room left the tower stays for the next picture.
- Pictures run on the CUDA path and on the CPU (`CMF_GPU=0`); a Vulkan or Metal run refuses them.
- `cortiq serve` takes OpenAI `image_url` parts: a `data:` URL, an `http(s)://` link or a local path.

The tower's rows match transformers' Qwen3-VL vision model in f32 on the same patches (cosine 1.000000, relative error
1.7e-4), and the positions match transformers' `get_rope_index` token for token. RTX PRO 6000 Blackwell Server Edition,
the `nvfp4` file, greedy, thinking off; the 16 GB column is the same card limited to 16 303 MiB:

| | whole card | 16 GB |
|---|---:|---:|
| tower, a 640×480 picture (300 image tokens), s | 0.07 | 0.14 |
| tower, a 1600×1200 picture (1152×864, 972 image tokens), s | 0.25 | 0.32 |
| `cortiq serve` request, 640×480 picture, 36-token answer, s | 0.19 | 0.40 |
| `cortiq serve` request, 1600×1200 picture, 49-token answer, s | 0.48 | 0.79 |
| decode of 512 tokens after the 1600×1200 picture, tok/s | 452 | 396 |
| decode of 512 tokens after a text prompt asking the same, tok/s | 408 | 386 |
| peak card memory, MiB | — | 16 064 |

The first picture a process reads loads the tower from its file (1.7 s), and the first request of any kind puts the
model on the card (3.4 s here).

## Qwen4-35B-A3B with a loop adapter

[Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) is an adapter that lets the
model's middle layers (12–27 of 40) run two or three times for every token. `cortiq convert --loop-sidecar` writes
it as `<model>.loop.cmf`; beside the model file it is loaded with it, and `--loops N` sets the pass count (1 is the
plain model, without the flag the adapter's own count).

```bash
cortiq convert --model ckpt_best.safetensors --output qwen4-35b-a3b-q4tp.cmf --loop-sidecar
CMF_GPU=cuda cortiq run qwen4-35b-a3b-q4tp.cmf --loops 2 --prompt "..."
CMF_GPU=cuda cortiq serve qwen4-35b-a3b-q4tp.cmf --loops 2 --port 8080 --host 127.0.0.1
```

The server's endpoints and settings are in [The server](#the-server); the pass count is fixed when it starts.

The card walks the passes itself. After layer 11 it keeps the state as the anchor and runs layers 12–27; for each
further pass it applies the adapter's entry (the anchor moved towards the previous pass's exit, with a rank-128
correction) and its mixers in front of layers 15, 19, 23 and 27, in f32 kernels (`q4_loop_entry`, `q4_loop_mix`);
layers 28–39 follow once. Every pass has its own attention cache and DeltaNet state on the card (`--kv-cache
per_loop`, as the adapter was trained), a prompt chunk runs all passes for its rows, and a decode step is replayed
as a CUDA graph as at one pass. The draft head's rounds run under the loop: the window that verifies the drafts is
a looped pass, and a row it rejects is taken back in every pass's state (`CMF_QWEN_LOOP_MTP=0` turns the rounds
off). `--kv-cache last_loop` keeps one state set and reaches the same loss at two passes, but then a prompt is read
token by token and no draft round runs. A stack cut over several cards through layers 12–27 runs on the host path.

On an NVIDIA L4 with the `q4tp` file a second pass lowers the negative log-likelihood of the model's own
reasoning (156 texts, 73 939 tokens) by 5.9 %, from 0.272 to 0.256; the adapter's PyTorch code on the bf16 weights
gives 5.7 % on the same texts, and a third pass adds nothing. `cortiq serve`, a writing task after N tokens of
code, 256 tokens, greedy, the mean of two runs:

| prompt, tokens | 117 | 1 467 | 5 288 | 17 232 |
|---|---:|---:|---:|---:|
| 2 passes: first token, s | 0.18 | 1.03 | 3.71 | 13.8 |
| 1 pass: first token, s | 0.13 | 0.74 | 2.64 | 9.8 |
| 2 passes: decode, tok/s | 84 | 78 | 68 | 63 |
| 1 pass: decode, tok/s | 109 | 103 | 89 | 81 |

Peak card memory is 21.3 GB at either pass count; without the draft head two passes decode at 34–43 tok/s.

A build without CUDA walks the passes on a wgpu card (Vulkan, Metal, DX12) the same way: a state slot for every
pass of a looped layer, the adapter's hooks in WGSL kernels, the draft head's rounds under the loop, and the prompt
in frames or, on a card that cannot hold every expert, streamed layer by layer (`CMF_QWEN_STREAM=0` reads it in
frames of eight rows instead). There the passes need the `per_loop` cache; `last_loop` runs on the host path. On
the same L4 through Vulkan, `q4tp`: two passes decode at 43–53 tok/s against 52–74 at one and read a 5 288-token
prompt in 12.0 s against 8.4 s; the first 16 of the texts above lose 11.1 % of their negative log-likelihood at
two passes (11.5 % on CUDA).

`cortiq loglik` and the perplexity path score the family's stacks on the card in prompt chunks: a kernel takes each
row's target log-probability and argmax from the head's logits (`q4_score`), so the logits never leave the card.
The 156 texts above (110 872 tokens) take 112 s at one pass and 136 s at two on the L4, against 50 tokens a
second one step at a time (`CMF_NLL_SERIAL=1`).

## DeepSeek-V4.1-Flash on a card smaller than the file

DeepSeek-V4.1-Flash (`deepseek_v41`: 40 layers, 384 routed experts and a shared one, 6 of them a token, sparse
attention with a compressor and an indexer, four hyper-connection streams, Engram n-gram tables at layers 1 and 14,
a three-stage DSpark drafter) runs on the card from the first layer to the head. The card keeps the attention, the
routers, the shared experts and the caches. The routed experts are split three ways: the card's slots past what one
call needs pin experts for good, a RAM tier of page-locked host memory holds the
others (packed once at load, a miss is one DMA copy), and what neither holds is read from the file.
The pinned experts and the tier's are the hottest first by the routing profile beside the file (`<file>.profile`,
the layout Qwen4's `CMF_QWEN_PROFILE` reads; `CMF_DSV41_PROFILE` names another); without one every layer gets an
even share. `CMF_DSV41_PIN=0` makes every slot a cache of the last picks. Under `CMF_GPU=wgpu` (Vulkan) the same stack
runs as one device pipeline.

```bash
CMF_GPU=cuda cortiq serve dsv41-1214-code-q2tp.cmf --port 18080 --host 127.0.0.1
```

The build says where everything went:

```
deepseek_v41 on CUDA: the drafter left out, its 7.7 GB hold experts instead (CMF_DSV41_SPEC=N or auto loads it)
deepseek_v41 on CUDA: 99.7 GB of experts through 7296 card slots of 13.0 MB (95.2 GB), 6896 of them pinned (hottest first by the routing profile); host memory tier of 813 experts
deepseek_v41 on CUDA: 40 layers of 192 experts, 98.8 GB on the card, 0.13 GB of caches for 32768 positions, prompt calls of 512 rows, built in 10.9 s
```

- **Engram** rows, 48 a token, are read on the host from the mapped file and go with the call. A table may hold
  E4M3 bytes as DeepSeek ships it, or E2M1 nibbles under the same E8M0 scales times 64: half the bytes (104 GB
  instead of 203 for both tables), a row's cosine to the source 0.994.
- **Drafts**: the file's DSpark stages (7.7 GB) draft on a card that holds every expert; a token's call verifies
  them. A card that streams experts leaves them out unless `CMF_DSV41_SPEC` asks for them: the rows of a round pick more
  experts than one token does, and the misses grow faster than the tokens (60.7 tok/s without against 20.5 with on
  the RTX PRO 6000 below). `CMF_DSV41_SPEC=N` pins N drafts a call, `auto` lets the timed rounds pick (52.8 tok/s against 63.7 without
  drafts with the 192-expert cut), `0` leaves the drafter out.
- **The speed is where the experts lie.** A token picks 240 experts, 6 in each of the 40 layers. A pick the card
  holds costs nothing extra; one in the RAM tier is a copy over the bus; one in neither is a read of the file. On
  ordinary text the router spreads its picks: the speed follows how much of the experts the card and the RAM hold,
  not the card alone. `cortiq bench` feeds a synthetic prompt that keeps the picks together; its decode is a ceiling,
  not the speed of a conversation.

Measured with greedy decoding, 256 tokens of a coding answer (`cortiq run`), CUDA unless noted:

| File | Card, host RAM | Decode | Start |
|---|---|---:|---:|
| code-q2tp, 192 experts a layer | RTX PRO 6000 96 GB, 176 GB | 63.7–65.6 tok/s | 10 s |
| the same, the server over ten short tasks | | 15–51 tok/s | |
| the same, drafts by the timed rounds (`CMF_DSV41_SPEC=auto`) | | 52.8 tok/s | 12 s |
| code-q4tp, 128 experts a layer | RTX PRO 6000 96 GB, 176 GB | 60.7 tok/s | 9 s |
| the same, `CMF_DSV41_PIN=0` | | 11.5 tok/s | 1204 s |
| the same, the drafter loaded | | 20.5 tok/s | 11 s |
| the same, Vulkan | | 38.2 tok/s | 8 s |
| code-q4tp | A100 40 GB, 83 GB | 1.3 tok/s (0.6 with `PIN=0`) | 255 s |
| q2tp-v2, 128 experts a layer, with its profile | A100 40 GB, 83 GB | 8.8 tok/s (6.7 without) | 131 s |

On the RTX PRO 6000 every expert sits on the card or in the tier, and the profile changes nothing (63.7 against
65.6 tok/s without); on the A100 it puts 57 % of the routing on the card instead of 31 %. A short request starts
with experts the last one did not use, so the server's speed over different tasks is lower than one long answer's.
Perplexity (8 windows of 512): wiki.test.raw 12.96 / 22.95 / 29.36 and code 4.25 / 5.06 / 5.16 for the 192-expert
q2tp-v2, the 128-expert q4tp and the 128-expert q2tp-v2 cuts; the 192-expert cut keeps 87 % of the router's weight
on code, the 128-expert ones 74 %.

## Several cards

A stack that does not fit one card is cut by layers over the cards the process is given. A card holds its
layers' weights, their K/V rows and recurrent state; the token's state passes from card to card.

```bash
CMF_GPU=cuda CMF_CUDA_DEVICES=all cortiq serve edge0-145b.cmf            # a 110 GB file over four 32 GB cards
CMF_GPU=cuda CMF_CUDA_DEVICES=0,1,3 cortiq run model.cmf --prompt "..."   # these cards, in this order
CMF_GPU=cuda cortiq run model.cmf --gpus 2 --prompt "..."                  # a cut over two cards whatever the size
```

- `CMF_CUDA_DEVICES` lists the cards by ordinal, `all` takes every card the driver shows; without it the
  backend uses one card. `CUDA_DEVICE_ORDER=PCI_BUS_ID` makes the ordinals those of `nvidia-smi`.
- The Fast Code stack (Qwen3.8-Flash-Next, Edge0) lies over every listed card. The other stacks take as many
  of the listed cards as their weights need (the file's bytes times 1.2 against a card's memory less 3 GiB);
  `CMF_CUDA_SPREAD=all|N` or `--gpus N` say the number outright.
- The cut is in even runs of layers; `CMF_CUDA_SPLIT=12,24,36` names the first layer of the second, third and
  fourth card.
- The Fast Code stack hands its state over by a peer copy (NVLink where the cards have it, PCIe peer-to-peer
  otherwise) and reads a prompt as a pipeline: the prompt goes in parts, every card works on a part of its own,
  and the host makes the next part's rows meanwhile. The other stacks pass a token's rows through the host.
- Cards of compute capability 7.0 and 7.5 (Tesla V100, T4, RTX 20) run the dense arm and the Fast Code stack;
  the hybrid arm needs 8.0 or later, and a hybrid file runs on the host under `CMF_GPU=cuda` there.
- `CMF_QWEN_HOST_FALLBACK=0` stops the process when the cards refuse the Fast Code stack instead of running
  it on the host: for a file meant for the cards alone.

### Edge0-145B on four Tesla V100

4x Tesla V100-SXM2 32 GB (compute capability 7.0, PCIe 3.0 x8 behind a switch, NVLink between the cards), Xeon
E5-2690 v4, 184 GB, driver 580.178, CUDA 12.4 libraries. The file is 110 GB: 48 layers, twelve a card, each of
its 24 576 experts on a card (19.1-22.3 GiB a card with the longest prompt below), the 51.8 GB n-gram table pinned in host memory. `cortiq
serve`, greedy, no thinking, a fresh code context in every request:

| prompt, tokens | prompt, tok/s | decode, tok/s |
|---:|---:|---:|
| 1 737 | 1247 | 78 |
| 6 282 | 2026 | 76 |
| 24 047 | 2613 | 71 |
| 51 198 | 2950 | 65 |
| 102 163 | 2833 | 62 |

A program task of 2 151 prompt tokens and 5 067 answer tokens decodes at 80 tok/s. The draft head drafts three
tokens a round there; where its drafts stand less often, as in prose after a long context, a round drafts fewer
(`CMF_QWEN_DRAFT_KEEP`).

On compute capability 7.0 (V100) the backend builds its own form of several Fast Code kernels, pipelines the cards
by events and runs the draft chain on the card; other cards keep the general kernels and the host draft chain, except
for Qwen4-35B-A3B, whose draft chain runs on the card on Ampere and later when the experts leave room for the table.

An 8-bit (`q8_2f`) Qwen4-35B-A3B file keeps its experts on the card whole, in their own 8-bit form: 30.1 GiB,
taken when the card has that room and 8 GiB more for the rest of the stack (on a smaller card
a part of them waits in RAM, see "Qwen4-35B-A3B `q8_2f` on a 24 GB card"). On an RTX PRO 6000 (96 GB) `cortiq run` decodes at 127–131 tok/s where
the CPU path gave 8.5, and at 208 tok/s with the draft head beside the file; the first request reads the experts
from the disk.

### DeepSeek-V4.1-Flash on four Tesla V100

The same server (4x V100-SXM2 32 GB, NVLink between the cards, PCIe 3.0 x8, a 14-core Xeon E5-2690 v4 without
AVX-512, 184 GB DDR4-2400) runs the full 400.5 GB `q4tp` file of DeepSeek-V4.1-Flash-1214. Its 290 GB of experts do not
fit the 128 GB of the cards, so they are spread over four tiers:

- the first card runs the whole stack. Its slots pin the hottest experts by the routing profile (`919` pinned with
  `CMF_DSV41_CALL_SLOTS=256`), while each call keeps that layer's most picked experts in the call slots;
- the other three cards hold the next hottest for good (`5 449` pinned across cards 1–3, weighted across cards by
  `CMF_DSV41_DEAL`), taking `6 368` GPU experts in all (81.58 % of the routing profile): a decode row's input goes
  over NVLink, and their rows come back into the first card's buffer;
- the host's cores compute the picks no card holds (`CMF_DSV41_HOST=1`, strictly float `q4tp` under
  `CMF_DSV41_HOST_EXACT=1`) from a page-locked RAM tier (`CMF_DSV41_RAM_GB=128`, `CMF_DSV41_RAM_RAW=1` keeping raw file
  bytes for `6 948` RAM experts — `13 316` GPU+RAM experts total, covering 99.23 % of the routing profile), else from
  the file;
- a prompt call's experts that no card holds and that have at most `CMF_DSV41_HOST_ROWS` (64) rows run on the host
  through its batched kernels; an expert card's run on that card.

On compute capability 7.0 DeepSeek-V4.1's kernels run their bf16 paths in software, decode rows bypass the emulated
tensor-core mma through `CMF_HYB_VDOT` / `CMF_HYB_VRAW`, host-input transfers overlap compute on a copy stream, and exact
FP32 AVX2/FMA3 host kernels (`CMF_DSV41_HOST_AVX2`, `CMF_DSV41_HOST_FMA`) saturate 36.0 GB/s on the 14-core Xeon
(`0.512 ms` per dispatched batch vs `1.405 ms` scalar, `7/7` parity tests pass).

```bash
CMF_GPU=cuda CMF_CUDA_DEVICES=0,1,2,3 CMF_DSV41_HOST=1 CMF_DSV41_RAM_RAW=1 CMF_DSV41_RAM_GB=128 \
  CMF_DSV41_CALL_SLOTS=256 CMF_DSV41_DEAL=0.4 CMF_DSV41_UNIQUE=1 CMF_DSV41_HOT=2 \
  CMF_DSV41_TAIL_WARM_GB=14 CMF_DSV41_SPEC=auto cortiq serve dsv41-1214-q4tp.cmf --port 18080 --host 127.0.0.1
```

Measured on the full 400.5 GB `dsv41-1214-q4tp.cmf` (greedy 256 tokens, strictly float `q4tp`, `HOST_EXACT=1`, `SDOT=0`):

| Configuration | Decode | GPU / RAM experts |
|---|---:|---|
| Baseline (`4x V100` multi-card + host tier) | 4.2 tok/s | 5 840 / 4 000 |
| `+ HOST_AVX2 + UNIQUE=1` | 8.2 tok/s | 5 840 / 4 000 |
| `+ RAM_RAW=1 + RAM_GB=105 + CALL_SLOTS=256 + DEAL=0.4` | 11.0 tok/s | 6 368 / 5 699 |
| `+ HOST_FMA + RAM_GB=128 + CALL_SLOTS=256 + DEAL=0.4 + UNIQUE=1 + HOT=2` | 12.7 tok/s (13.6 warm) | 6 368 / 6 948 |
| `+ DSpark CMF_DSV41_SPEC=auto` | 13.8 tok/s | 5 936 / 6 948 |
| `+ file-order load + OS tail map` | 16.4 tok/s | 5 936 / 6 948 |
| `+ evict loaded pages + CMF_DSV41_TAIL_WARM_GB=14 (DISK_PREFAULT=0)` | 19.2 tok/s (TTFT 298.3 s) | 5 936 / 6 900 |
| `+ CMF_DSV41_TAIL_WARM_GB=14 + CMF_DSV41_DISK_PREFAULT=1` | 19.5 tok/s (21.6–23.3 warm chunks) | 5 936 / 6 948 |

### Pictures for Muse Glimmer

The vision encoder of Muse Glimmer 1.5 30B (50 blocks) lives in one file for every quant, `muse-glimmer-1.5-30b.vision.cmf`
(3.9 GB, f16), found beside the model (`CMF_MUSE_VISION` names another path, `0` leaves it out). It needs
`config.json`, `processor_config.json`, the index and the shard with `model.vision_*` of the release.

```bash
cortiq convert --model Muse-Glimmer-1.5-30B --vision-sidecar --output muse-glimmer-1.5-30b.vision.cmf
CMF_GPU=cuda cortiq run muse-glimmer-1.5-30b-q2tp.cmf --image photo.jpg --prompt "What is in this picture?"
CMF_GPU=cuda cortiq serve muse-glimmer-1.5-30b-q2tp.cmf --port 8080
```

- A picture is resized as the release's processor does it (Lanczos, sides of whole 28-pixel cells) to at most 4 096
  tokens; `CMF_MUSE_IMAGE_MAX_PIXELS` or `--image-max-pixels` lowers that. Any number of pictures, in any turn;
  `cortiq serve` takes OpenAI `image_url` parts: a `data:` URL, an `http(s)://` link or a local path.
- The encoder runs on CUDA and on Vulkan: through NVIDIA's matrix units where the card has them, in plain arithmetic
  elsewhere. `CMF_MUSE_VISION_GPU=0` leaves it to the processor.
- It stays on the card when the model, its drafter and the encoder leave 2 GB of it free; else its blocks pass through
  two 74 MB slots for each picture (`CMF_MUSE_VISION_KEEP=0|1` decides it). The rows of the last pictures are kept in
  memory, so a chat encodes a picture once.
- On an NVIDIA L4 the encoder takes 0.06 s for a picture of 187 tokens, 0.31 s for 726 and 2.3 s for 4 028 when it stays on
  the card; through the slots 0.42, 0.46 and 2.5 s.

### Muse Glimmer on a 12 GB card

The q2tp file (12.4 GB) with its drafter (1.8 GB) and the q4tp file (15.8 GB) run on an RTX 3060 with 12 GB: the gate and up
matrices that do not fit take turns in two slots on the card, copied from page-locked memory while the layer before them
is computed. The drafter stays on the card. Nothing has to be switched on.

Greedy answers of 200 tokens, tok/s, drafts included; the same text in each row of a file whatever the switches.

| tok/s, RTX 3060 12 GB | q2tp | `CMF_HYB_INT=1` | and `CMF_SPEC_TREE=8` | q4tp | `CMF_HYB_INT=1` | and `CMF_SPEC_TREE=8` |
|---|---:|---:|---:|---:|---:|---:|
| code | 37.8 | 55.6 | **56.0** | 15.3 | **20.0** | 20.0 |
| prose | 27.7 | 38.9 | **40.2** | 10.6 | 13.4 | **15.0** |
| JSON | 51.8 | 77.3 | **78.5** | 23.1 | **32.3** | 29.2 |
| an explanation | 33.4 | 47.9 | **49.3** | 12.2 | 15.4 | **17.9** |

Longer answers (Python: three tasks of 2 048 tokens pooled; an LRU cache; a story of 1 024 tokens, the median of three), and
the same files on an RTX PRO 4000 Blackwell with 24 GB, where everything stays on the card:

| tok/s, long answers | Python | LRU cache | story |
|---|---:|---:|---:|
| RTX 3060, q2tp | 40.1 | 50.0 | 26.3 |
| RTX 3060, q2tp, `CMF_HYB_INT=1` | **65.8** | **84.6** | 37.8 |
| RTX 3060, q2tp, and `CMF_SPEC_TREE=8` | 65.2 | 80.1 | **41.7** |
| RTX PRO 4000, q2tp | 86.6 | 107.1 | 53.5 |
| RTX PRO 4000, q2tp, `CMF_HYB_INT=1` | 103.5 | **128.5** | 59.2 |
| RTX PRO 4000, q2tp, and `CMF_SPEC_TREE=8` | **104.0** | 127.3 | **66.7** |
| RTX PRO 4000, q4tp | 79.9 | 103.2 | 43.3 |
| RTX PRO 4000, q4tp, both switches | **90.7** | **113.4** | **50.7** |

A chain of drafts does not change the text: 1 200 tokens of q2tp with `CMF_HYB_INT=1` are the same without the drafter and with chains of 3, 7 and 15.
A tree sums its rows in another order, so a long answer can part from it where two words are almost equally likely.

- `CMF_HYB_INT=1`: the matrices of a decode step in integers on the tensor cores (`mma` with 8-bit inputs) instead of 16-bit
  floats. The inputs are rounded to 15 bits per 32 columns, so the last digits of the logits differ from the default's.
  q4tp files that take turns also give 30 % of each such pair to the processor (AVX-512 VNNI, 12 threads or more;
  `CMF_HYB_HOST_PART=P` sets the share).
- `CMF_SPEC_TREE=8`: the drafter's likeliest continuations as a tree of up to so many verify rows, not one chain. It helps
  prose and explanations, where the first guess is often wrong.
- A long prompt is read in chunks of 1 024 rows while the output head and the drafter are not on the card yet:
  10 366 tokens of q2tp take 30.7 s to the first token on the RTX 3060, loading included, and
  28 877 tokens 88.7 s.
- A chat's next turn reads only what is new: the card goes back to the end of the last question, whose rows it still has.
  Under a conversation of 11 700 tokens the second question is answered in 2.8 s instead of 37 on the RTX 3060 and in 2.0
  instead of 13 on the RTX PRO 4000, with the same text. An answer of 2 968 tokens before it does not change that: only
  the answer is read again. `CMF_KV_ROLLBACK=0` reads the whole conversation each turn.

**Turbo O(1) for the plain file.** `--o1 turbo` (or `CMF_O1=turbo`, `turbo:ROWS`) gives the 13 full-attention layers the far
field once a prompt has 8 192 rows or more; a shorter one stays exact. No other file is needed. The prompt itself is read
exactly, then sealed. Exact stay the window of 1 800 rows, 4 096 rows chosen by a fit for this model, and a
quarter of the text (2 048 to 24 576 rows; 2 048 on a card short of memory) around the places the prompt's last 192 rows attend to, the question mostly ([SnapKV](https://arxiv.org/abs/2404.14469)'s
observation); 32 landmarks stand for the rest. The context may then pass 32 768 tokens.

```bash
CMF_GPU=cuda cortiq run muse-glimmer-1.5-30b-q2tp.cmf --o1 turbo --prompt-file book.txt
CMF_GPU=cuda cortiq serve muse-glimmer-1.5-30b-q2tp.cmf --o1 turbo --port 8080
```

- RTX 3060, q2tp, `CMF_HYB_INT=1`: at 60 626 tokens 26.3 tok/s against 20.4 exact (first token 213 s and 210 s); at 28 877
  tokens exact is ahead, 27.5 against 25.
- Eight facts planted in 30 000, 90 000 and 400 000 characters (118 000 tokens), two texts each: all found, exact and Turbo.
- Questions of two steps (the room of the person who keeps the blue folder, the two halves far apart) in 118 000 tokens: 8 of 8.
- Wording is kept where the question points: asked what the text around a sentence in the middle of 29 000 tokens is about,
  Turbo tells it as the plain file does. What neither the question nor the fit names is known to it in outline only.
- An overview of the whole text needs many exact rows. Asked for a summary of 124 000 tokens of documentation, `q4tp` with 2 048 of them described the first parts
  only and made one up; with a quarter of the text it names every part and the figures checked are right (44 tok/s, 31 exact). `q2tp` then mixed up one line
  of a table, `q8_2f` two scores of seven and one comparison; the three plain files made no such slip.
- A chat's next turn does not read the conversation again: the card puts the full rows aside (up to 2 GB, where that much is
  free) and seals them anew for the new question. The host keeps them as well where it has the memory (3 GB for 118 000 tokens,
  with as much again left free), so only the new rows leave the card. On an A100 the next answer's first word comes after 2 s
  over 39 000 tokens and 4.3 s over 118 000, where reading again takes 25 and 111 (0.4 over 29 000 with the plain file). The turn that
  passes the seal reads the conversation once from its start. On a card short of memory each turn past 8 192 rows reads from the start.
- So Turbo is for questions about long texts, from about 50 000 tokens: after 34 000 and 42 000 both ways write at about one speed (50.5 and 47.2 tok/s against 46.6 and 48.8).

**The Turbo file.** [Muse-Glimmer-1.5-30B-Turbo-cmf](https://huggingface.co/infosave/Muse-Glimmer-1.5-30B-Turbo-cmf) holds the same weights under a header that does
this without a flag from 32 768 tokens, on CUDA, from cortiq 0.9.79; a shorter prompt is as fast exactly. A100 40 GB, `q4tp`, greedy, with the drafter, 300 tokens after a text of that length:

| text, tokens | first token, s (plain) | first token, s (Turbo) | tok/s (plain) | tok/s (Turbo) |
|---:|---:|---:|---:|---:|
| 10 092 | 10.1 | 10.2 | 58.8 | **58.6** |
| 29 201 | 21.0 | 21.1 | 54.8 | **54.2** |
| 66 544 | 50.9 | 52.6 | 40.8 | **46.6** |
| 124 286 | 118.8 | 121.8 | 31.4 | **39.3** |

A prompt longer than the context is refused before it is read: 400 `context_length_exceeded` from `cortiq serve`.

### NemoChonk on four Tesla V100

NemoChonk (`mistral_large5`: Flash 422B-A24B and Nano 95B-A7B) runs on the processor, on CUDA and on Vulkan. Its experts
are spread over the cards of `CMF_CUDA_DEVICES`; those that do not fit go through a cache of the last picks, and the
host's cores compute the ones it misses. Images and drafts live in two files beside the model, `.vision.cmf` and
`.mtp.cmf`, and are found by name.

```bash
export CMF_NC_HF_REPO=mistralai/NemoChonk-Flash-422B-A24B-Preview   # shards that are not on the disk are read by byte range
cortiq convert --model NemoChonk-Flash --quant q4tp --output nemochonk-q4tp.cmf
cortiq convert --model NemoChonk-Flash --mtp-sidecar --output nemochonk-q4tp.mtp.cmf
cortiq convert --model NemoChonk-Flash --vision-sidecar --output nemochonk-q4tp.vision.cmf
CMF_GPU=cuda CMF_CUDA_DEVICES=0,1,2,3 cortiq serve nemochonk-q4tp.cmf --port 18080 --host 127.0.0.1
```

Decode of the full Flash `q4tp` file on the server above, 200 tokens (80 with the image), in tok/s:

| prompt | no drafts | drafts (MTP and prompt lookup) |
|---|---:|---:|
| prose, warm | 12.3 | 15.3 |
| prose | 8.8 | 11.4 |
| code edit | 9.4 | 12.3 |
| image | 4.6 | 8.9 |

With TinyLFU/2-hit expert cache admission (`CMF_NC_CACHE_POLICY=tinylfu`, default) and the Volta `m8n8k4` FP16 Tensor
Core kernel (`CMF_NC_WMMA=1`, default, with dynamic per-group FP16 `amax` scaling), 160-token greedy A/B on the same
4× V100 server (`K=1` under CPU Tier-3 overflow): Rust code `5.8 → 12.9` (TinyLFU) `→ 14.2 tok/s` (TinyLFU + WMMA,
`avg_ver` `127.1 → 117.4 ms`), prose `8.6 → 11.6 tok/s`, and `bench --ctx 128 --tokens 128 --core` `52.7 tok/s`
(`110/110 = 100%`).

Follow-up 4× V100 audit A/B (128 greedy tokens, `CMF_MAX_SEQ=65536`, `CMF_NC_CACHE_POLICY=tinylfu`, `sha256` identical
across every run):

- Exact AVX2+FMA CPU decode + zero-shot lookahead prefetch (cold cache, `K=1`, `M=16, min_layer=16`):
  `CPU_EXACT=0, PREFETCH=0` `7.3 tok/s` → `CPU_EXACT=0, PREFETCH=1` `8.0 tok/s` → `CPU_EXACT=1, PREFETCH=0`
  `11.6 tok/s` → `CPU_EXACT=1, PREFETCH=1` `12.4 tok/s` (+69.9%, all `sha256=30b26ab6d6996a65`).
- Warm-page-cache parity & routing profile (`CMF_NC_PROFILE` / `CMF_NC_PROFILE_SAVE`, `CMF_NC_DYNAMIC_SLOTS`, Rust LRU
  prompt, all `sha256=03d4b1f335fb1bf5`): cold `WMMA=1` `13.8 tok/s`, cold `WMMA=0` `13.8 tok/s`, warm profile +
  uniform slots `25.7 tok/s`, warm profile + `DYNAMIC_SLOTS=1` (`K=1`) **`28.3 tok/s`** (`K=2`: `23.8 tok/s`; `SPEC=0`:
  `26.6 tok/s`).
- Covered on CUDA by `cuda_q4tp_cache_wmma_prefetch_spec_parity` (`Q4TiledP` fixture exercising `ExpCache`, TinyLFU,
  async promoter, lookahead prefetch, Volta WMMA, `spec_verify`, and rollback).

Since then, on the same server, four fixed prompts (Russian and English prose, code, JSON) of 200 greedy tokens with
drafts, the third round, when the experts in use are in memory:

| | tok/s |
|---|---:|
| 0.9.54 | 16.8 |
| + the host's experts split between all threads, AVX2+FMA kernel | 20.0 |
| + no lookahead prefetch (`CMF_NC_PREFETCH=0`, now the default) | 24.8 |
| + slower forgetting in the expert cache (`CMF_NC_CACHE_AGE=160`, now the default) | 27.7 |
| + a saved routing profile | 30.2 |
| + two rows of an expert at a time on the host | 33.6 |
| + cache slots by use, four rows at a time | 37.5 |
| + a layer's experts chosen before its attention projection | 39.2 |
| + Volta's tensor cores for the 8-bit matrices and, rewritten, for the experts; shared experts on the cards beside the first | **48.2** |

Both of Volta's kernels take up to four rows as pairs of FP16 planes, 22 bits a number, so only the FP32 sums are
rounded. A layer's 40 MB matrix takes 62 us for two rows instead of 116, five experts 132 us instead of 265, and the
experts' rounding error against FP32 sums falls from 5e-5 to 1e-6. `CMF_NC_WMMA=0` turns the kernels off.

Four prompts the profile had never seen gave 38.1 tok/s in their third round. The first round after a start reads the
experts from the disk: 13–15 tok/s. The profile is worth keeping between starts: give `CMF_NC_PROFILE` and
`CMF_NC_PROFILE_SAVE` the same file.

- **Several conversations at once, on CUDA.** `CMF_SERVE_SLOTS` (8 at most) conversations share the passes: the next
  tokens of all of them come out of one round. Where the processor has a part of the experts, the round goes through the
  layers in two groups, and the cards work on one while the processor is at the experts of the other. On the four V100
  above (compact Flash `q4tp`, sampled answers of 300 tokens, all asked at the same moment) four conversations get
  91 tok/s together (82–99), two 84 (71–91), one 70 (55–87). The conversations share the window's memory. A prompt of up to
  1,024 tokens goes before the answers beside it, a longer one takes turns with them. On Vulkan one conversation is
  answered at a time, the other requests wait their turn.
- **The window is 16 384 positions.** The card's caches and the server's window are both this long; `CMF_NC_CTX` or
  `CMF_MAX_SEQ` changes both, and a longer one leaves less room for experts. An answer on a card ends there with
  `finish_reason: "length"`. A longer prompt is refused at once: HTTP 400, `context_length_exceeded`.

### NemoChonk on one 96 GB card, CUDA and Vulkan

The compact Flash `q4tp` file (194.6 GB) on an RTX PRO 6000 (96 GB) with an EPYC 9B45 (48 threads, 176 GB of memory). The
dense part, Mistral's draft layer and about 7 700 of the 18 432 experts are on the card; the memory holds the others, and
the processor computes them while the card computes its own. Greedy answers of 200 tokens, tok/s, once the experts are in
memory:

| | no draft layer | with it | with it, new questions asked for the first time |
|---|---:|---:|---:|
| CUDA | 46.8 | **80.6** | 63.6 |
| Vulkan (`CMF_GPU=wgpu`) | 39.8 | **62.9** | 54.1 |

- The draft layer (`<model>.mtp.cmf`, 6.2 GB) is found beside the model.
- A greedy answer can differ between runs, with drafts or without, after a long prompt above all: experts move between the
  card and the memory, and the card and the processor round differently. On CUDA the processor also computes the experts of
  prompt blocks with 8-bit activations. On Vulkan the
  answers repeat with `CMF_NC_PROMO_Q=0 CMF_NC_PROMO_PREFILL_Q=0 CMF_NC_SPEC=0` (no moves, no drafts), at about 42 tok/s.
- The number of drafts is not fixed: the layer goes on while its own chances are worth what a draft and a row of the check
  cost, and both costs are measured as it answers.
- Give a routing profile (`CMF_NC_PROFILE`, see above): with it the experts that are not on the card are read into memory
  once, in the background. Until that has ended, the first answers wait for the disk.

### GLM-5.4 on one 96 GB card, CUDA and Vulkan

GLM-5.4 (`glm_loop`: 754 B parameters, 78 layers, the middle 28 run twice, 256 routed experts a layer, 8 a token) runs on
the processor, on CUDA and on Vulkan. The dense part, the draft layer and the experts the routing profile calls the busiest
are on the card; the processor computes the others while the card computes its own. Ready files:
[infosave/GLM-5.4-cmf](https://huggingface.co/infosave/GLM-5.4-cmf).

The release is 780 GB, so it is packed a layer at a time: a part needs only the shards that hold it, and the finished file is
laid out from the parts' manifests.

```bash
# GLM-5.4/: config.json, model.safetensors.index.json, the tokenizer, the chat template; shards/: the shards of layer 3
cortiq glmloop-part --config GLM-5.4 --src shards --what 3 --kinds gu4,gu2 -o parts   # 0 ... 77, globals, mtp, vision
cortiq glmloop-join --config GLM-5.4 --parts parts --kinds common,gu4 --quant q4tp --write -o glm54-q4tp.cmf
cortiq glmloop-join --config GLM-5.4 --parts parts --kinds common,gu2 --quant q2tp --keep keep.json --write -o glm54-code-q2tp.cmf
```

`gu4` has the experts in `q4tp`; `gu2` is `q2tp-v2`: gate and up 2-bit, down 4-bit. `--keep` cuts the experts to those a JSON
file names for each layer: `{"3": [0, 5, ...], "mtp": [...]}`.

`cortiq serve` answers up to four conversations at a time (`--slots`). Each has its own caches on the card, taken from a pool
of positions they share (`CMF_GLM_POOL`), and the caches of the last ones that ended stay there for the next turn. The next
tokens of all of them go through the stack in one pass, and prompts that wait at the same moment are read in one pass, short
ones first. While a long prompt is read, the others go on between its layers, and on CUDA a new prompt of up to 512 tokens is
read there too: the first word of a short question asked while 12,000 to 17,000 tokens are being read comes after about half a
second. What holds the sum back is the processor: each conversation asks for experts of its own, and those that are not on the
card are computed from RAM.

On CUDA the bus does not wait for a layer to ask. While the processor computes the experts of one layer, the card runs the next
layer's router on the rows it has, and the likely experts are on their way before the layer begins. Of 987 steps of the coding
file this router names 62 % of the experts the next layer will miss, and 86 % of what it names is asked for; no training is
involved. An expert in passing is computed from the bytes of the file, without being laid out for the card first.

A prompt that does not fit into the context is refused at once (HTTP 400, `context_length_exceeded`), and a request the card
fails on ends with an error: the processor does not start such a conversation again.

`glm54-code-q2tp.cmf` (192 of 256 experts a layer, 207 GB), RTX PRO 6000 Blackwell 96 GB, 176 GB RAM, 48 threads, window 32,768 (Vulkan: 16,640), the model's own sampling:

| backend | new coding questions, tok/s | first word, s | prompts of 1,324 / 5,177 / 17,926 tokens, tok/s | 2 / 4 requests at once, tok/s together | experts on the card, of 14592 |
|---|---:|---:|---:|---:|---:|
| CUDA | 28.8 | 0.50 | 432 / 846 / 636 | 33.0 / 36.5 | 6485 |
| CUDA, `CMF_GLM_KEEP=card` | 41.5 | 0.35 | 485 / 875 / 642 | 52.8 / 61.0 | 6485 |
| Vulkan | 17.6 | 0.84 | 55 / 56 / — | 21.4 / 24.5 | 6302 |

The first picture after a start waits another 40–50 s (measured on this stand), while the vision part is loaded; after that the first word
of an answer about a 448×448 picture comes in 2.2 s on CUDA and 5.0 s on Vulkan.

### Ling-3.3-flash on one 96 GB card, CUDA and Vulkan

Ling-3.3-flash (`bailing_moe_v3_vl`: 560 B parameters, 25 B active, 72 layers) runs on the same stack as GLM-5.4: the same places for
experts on the card, the same common passes for several conversations, the same settings (`CMF_GLM_*`). Its own parts:

- 63 layers of delta attention. Their state is a matrix a head, some 283 MB a conversation, and does not grow with the text. A prompt
  goes through them in runs of rows with a carry between the runs, so it is read in passes like any other.
- 9 layers of latent attention with an index over blocks of four positions. Only these keep every position of the window.
- 512 routed experts a layer, chosen by groups: the best four groups of eight, then the best eight experts in them.

Ready files: [infosave/Ling-3.3-flash-cmf](https://huggingface.co/infosave/Ling-3.3-flash-cmf). The release is packed a layer at a time by the
same commands; it has no draft layer, so the join takes `--no-mtp`:

```bash
# Ling-3.3-flash/: config.json, model.safetensors.index.json, the tokenizer, the chat template; shards/: the shards of layer 4
cortiq glmloop-part --config Ling-3.3-flash --src shards --what 4 --kinds gu4 -o parts   # 0 ... 71, globals, vision
cortiq glmloop-join --config Ling-3.3-flash --parts parts --kinds common,gu4 --quant q4tp --no-mtp --write -o ling-3.3-flash-q4tp.cmf
```

`ling-3.3-flash-q2tp.cmf` (all 512 experts a layer, 205 GB), RTX PRO 6000 Blackwell 96 GB, 176 GB RAM, 48 threads, window 32,768, the model's own
sampling:

| backend | new coding questions, tok/s | first word, s | prompts of 1,488 / 5,746 / 19,474 tokens, tok/s | 2 / 4 requests at once, tok/s together | experts on the card, of 34816 |
|---|---:|---:|---:|---:|---:|
| CUDA | 59.3 | 0.32 | 819 / 1,826 / 1,915 | 87.1 / 115.1 | 15515 |
| Vulkan | 32.8 | 0.58 | 177 / 211 / 208 | 48.9 / 59.4 | 15318 |

The first picture after a start takes 3.3 s on CUDA and 6.1 s on Vulkan, later ones 0.6 and 1.5 s. HumanEval, greedy and without reasoning: 158 of 164. A prompt
of 20,000 tokens is read some nine times faster on CUDA; for agents take CUDA.

`ling-3.3-flash-q4tp.cmf` (296 GB) is larger than the card and this memory together: 22 % of its experts would stay on the disk, and every new subject would
wait for them (1.3 tok/s on a network disk of 0.3 GB/s). With less than about 256 GB of RAM beside the card, start it with `CMF_GLM_KEEP=fit`: the routers choose
among the experts that are on the card and in memory, here 26,504 of them with 94 % of the profile's picks, and ask the disk only for one they want much more.

| `q4tp`, CUDA, `CMF_GLM_KEEP=fit`, the same machine | |
|---|---:|
| new coding questions / other subjects, tok/s | 46.2 / 34.9 |
| first word, s | 0.49 / 0.67 |
| prompts of 1,488 / 5,746 / 19,474 tokens, tok/s, their experts in memory | 718 / 1,902 / 1,949 |
| the same, read for the first time | 307 / 881 / 1,235 |
| 2 / 4 requests at once, tok/s together | 66.0 / 83.4 |

HumanEval so, with 25,297 experts held: 157 of 164. The memory is full some 13 minutes after the start on that disk. On encyclopedic text the experts that
are left out show: perplexity over the same 1,022 tokens of Wikipedia is 4.48, and 3.56 for `q2tp` with all of its experts. On a machine like this one take
`q2tp`; `q4tp` is for more memory.

Do not use `CMF_GLM_KEEP=card` with this model. Cut to the 10,569 most used experts (61 % of the profile's picks), `q2tp` got 6 and `q4tp` 7 of 13
simple questions wrong; `q4tp` with `fit` and `q2tp` with all of them got none wrong.

### GLM-5.4 over several cards, and a file larger than cards and memory

With `CMF_CUDA_SPREAD=all` each card gets a run of the layers, cut so that the experts the profile calls the busiest find a
place on their own card. The stream goes from card to card directly (NVLink or the bus).

When the experts without a place on a card do not fit into the memory either (Linux), they have three homes, and each is in one
of them: the cards, a shelf in memory that the bus reads by itself, and the file on the disk.

- The shelf keeps the experts asked for most of late; an expert from the disk takes the place of the coldest one there. The reads
  go past the page cache, and those a step waits for go first.
- An expert on a card that has gone cold trades places with a warmer one of the shelf: the card lays it back out byte for byte
  as the file has it, so nothing is read again.
- The next layer's router names the likely experts one layer ahead, and their reads begin then.
- While a prompt is read, the experts of the layers it has passed leave the shelf first.

`glm54-q4tp.cmf` (395 GB) on four Tesla V100 SXM2 32 GB (bus x8 a card), Xeon E5-2690 v4, 184 GB RAM, one NVMe disk of 2.9 GB/s, window 32,768,
CUDA: 5,235 experts on the cards, 6,572 in memory, 7,600 on the disk alone. An answer of 256 tokens comes at 1.7 tok/s, its last
quarter at 2.0; the first word of a question of 38 tokens after 20 s. A token reads about 1 GB, so the disk sets the pace: every 100 experts
more in memory save some 4 % of it. A prompt asks for nearly every expert once, whatever its length: 368 tokens are read in 56 s,
1,246 in 73 s, 2,437 in 80 s.

```bash
CMF_GPU=cuda CMF_CUDA_DEVICES=0,1,2,3 CMF_CUDA_SPREAD=all CMF_NC_HOST_GB=129 CMF_GLM_GUESTS=16 cortiq serve glm54-q4tp.cmf
```

`glm54-code-q2tp.cmf` (207 GB, the 14,592 experts kept for code) has a place there without the disk: 8,629 experts on the cards, the others in
92 GB of the memory. Greedy answers with the file's own drafts, one conversation:

| | 0.9.74 | 0.9.75 |
|---|---|---|
| code, answers of 128 tokens | 5.7 tok/s | 8.3 tok/s |
| an article of 256 tokens, the first answer after the start | 3.7 tok/s | 7.0 tok/s |

A question of some 65 tokens is read in 2.3 to 2.6 s, the first one after the start in 70 s.

```bash
CMF_GPU=cuda CMF_CUDA_DEVICES=0,1,2,3 CMF_CUDA_SPREAD=all CMF_NC_HOST_GB=92 CMF_GLM_SHELF=1 CMF_GLM_GUESTS=16 CMF_HYB_RESERVE_MB=384 cortiq serve glm54-code-q2tp.cmf
```

## Options

| variable | meaning |
|---|---|
| `CMF_GPU=cuda` | select the backend (a build with `--features cuda`) |
| `CMF_CUDA_DEVICE=N` | the card's ordinal, 0 by default |
| `CMF_CUDA_DEVICES=0,1,..\|all` | the cards a stack may lie over, the first the primary one |
| `CMF_CUDA_SPREAD=all\|N` | how many of them a model takes, instead of as many as its weights need |
| `CMF_CUDA_SPLIT=a,b,..` | the first layer of the second, third, .. card, instead of even runs |
| `CMF_QWEN_PIPE=0` | the cards read a Fast Code prompt one after another, not as a pipeline (`CMF_QWEN_PIPE_ROWS=N`: tokens a part) |
| `CMF_QWEN_QSA_SPARSE=N` | the Fast Code attention scores a query's visible keys alone from N tokens of context on; 0: every key under a mask. Default 8 192 on a V100, 0 on other cards (not measured there) |
| `CMF_QWEN_DRAFT_KEEP=P` | a Fast Code round drafts the positions likely to stand with at least this chance; 0: always the head's depth. Default 0.4 on a V100, 0.3 for Qwen4-35B-A3B on other cards (measured on an L4), 0 otherwise (not measured) |
| `CMF_QWEN_MTP_DEVICE_DRAFT=0\|1` | the MTP head's draft chain on the host (0) or on the card (1: a V100, or Ampere and later when the experts leave room), which then holds the embedding table (a q8_2f one). Default: on the card on a V100 and for Qwen4-35B-A3B (measured on an L4), on the host otherwise |
| `CMF_LOGLIK_KEEP=0` | the device scorer of `cortiq loglik` (CUDA and wgpu, full-attention models) frees the K/V rows after every request; by default the next answer choice of one context runs only its own tokens over the rows the previous one left on the card (scores bit for bit those of a fresh run, 2.1–2.3× faster on ARC/MMLU) |
| `CMF_QWEN_LAT_MV2_I8=1`, `CMF_QWEN_MV_INT8=1` | int8 forms of the small matvecs (the first on a V100, the second on any card), off by default: up to 3 % more decode speed each on a V100, logits further from the f32 reference |
| `CMF_QWEN_HC_Q8`, `CMF_QWEN_Q2_DP4A`, `CMF_QWEN_CUDA_GRAPH` (`=0\|1`) | hyper-connections held as q8_2f; the q2tp gate/up kernel on int8 inputs with `__dp4a`; a step's launches replayed as CUDA graphs. On by default for Qwen4-35B-A3B (measured on an L4), off for the rest of the family |
| `CMF_QWEN_MV_TC`, `CMF_QWEN_EXP_TC`, `CMF_QWEN_HC_TC` (`=0\|1`), `CMF_QWEN_EXP_TC_TILES` | a decode window's q8_2f matvecs (TF32/FP16), NVFP4 experts (BF16/FP16) and hyper-connection mix (TF32) on the tensor cores; on by default for Qwen4-35B-A3B on Blackwell, the first and the third on an A100, on RTX 30 and on RTX 40 (compute capability 8.0, 8.6 and 8.9) too, the first on V100 cards. [Qwen4-35B-A3B on a 16 GB card](#qwen4-35b-a3b-on-a-16-gb-card) |
| `CMF_QWEN_VISION=PATH`, `CMF_QWEN_IMAGE_MAX_PIXELS=N`, `CMF_QWEN_VISION_KEEP=0\|1` | Qwen4-35B-A3B pictures: another vision file (empty: none), the largest picture after resizing (default 1 048 576), whether the tower stays on the card after a picture (default: when the arena did not give way and 4 GiB more are free). [Qwen4-35B-A3B with images](#qwen4-35b-a3b-with-images) |
| `CMF_QWEN_ELASTIC=0`, `CMF_CUDA_CARD_MB=<n>`, `CMF_QWEN_ZC_SWAPS=1` | the expert arena keeps its size; plan for a card of n MiB; zero copy with swaps between windows |
| `CMF_QWEN_HOLD_ALL=0` | the expert arena capped at the backbone's experts and filled by use, the route on the host at every layer, as before; by default it holds every expert of the backbone and the draft head when the card has the room |
| `CMF_QWEN_PROMPT_GROUPED=0` | a prompt chunk's experts through expanded planes and cuBLAS' batched GEMMs, as before; by default grouped f16 tensor-core GEMMs from the raw slots (sm_80 and later) |
| `CMF_QWEN_PROMPT_LEAVE=0`, `CMF_QWEN_PROMPT_OVERLAP=0` | Qwen4 and the Fast Code stack on a card that does not hold every expert, while a prompt is read: the experts of the layers a chunk is through with leave the card by their last use, not the least picked ones first; a chunk's experts are not computed while the missing ones are on their way |
| `CMF_QWEN_SHARE=0` | Qwen4 `q4tp` on a card that does not hold every expert: a layer's missing experts are not shared between the bus and the host's cores. All of them go to the cores (AVX-512 VNNI), or over the bus (AVX2). Shared, both ways end together by the times measured so far, so which experts the host computes changes from run to run, and a greedy answer may part from an earlier one; with AVX2 alone four threads take part, with 16-bit inputs (0.001 % off), once every expert is in page-locked memory. `CMF_QWEN_CPU_EXPERTS=0`: the bus alone everywhere; a set `CMF_QWEN_ADMIT` turns the sharing off too |
| `CMF_QWEN_HOST_FALLBACK=0` | a Fast Code stack the cards refuse stops the process instead of running on the host |
| `CMF_QWEN_LOOPS=N` (`--loops N`) | passes of layers 12–27 for a Qwen4-35B-A3B file with a loop sidecar beside it; 1: the plain model. Default: the sidecar's count |
| `CMF_QWEN_LOOP_KV=per_loop\|last_loop` (`--kv-cache`) | the state of those layers per pass (default, as the adapter was trained) or one set, which reads a prompt token by token and runs no draft round |
| `CMF_QWEN_LOOP_MTP=0` | no draft rounds under the loop |
| `CMF_QWEN_PDL=0\|1` | programmatic dependent launch for Qwen4-35B-A3B. Default: on from compute capability 12.0 |
| `CMF_QWEN_PROMPT_FP4=0\|1\|2` | a prompt chunk's NVFP4 experts with f16 inputs (0) or on the FP4 tensor cores with the inputs in one or two terms. Default 2 |
| `CMF_QWEN_QSA_UNION=0`, `CMF_QWEN_SCAN_TC=0`, `CMF_QWEN_SCAN_B=0`, `CMF_QWEN_HC_UF=0` | the prompt's dense attention; its delta rule in f32, or a token a step; its hyper-connection fold as a GEMM and a launch of its own |
| `CMF_QWEN_CUDA_CHUNK=N` | prompt rows a chunk for this model (`CMF_CUDA_BATCH` does not apply): 14336 with 72 GB or more, 8192 with 36 GB or more, 4096 below, 2048 under 26 GB with layer-major prompt (1024 without) |
| `CMF_QWEN_AHEAD=0`, `CMF_QWEN_QSA_AMPLE=0` | one card that holds every expert (24 GB for `q4tp`): a prompt chunk's rows made and sent when the chunk starts, not while the card runs the one before; with memory to spare besides: the attention caches grow with the context and do not take the size of the whole window at the start |
| `CMF_QWEN_LATE=0`, `CMF_QWEN_GROUP_DEV=0`, `CMF_QWEN_IDX2=0` | a prompt chunk's hyper state stored after each half of a layer; its experts grouped on the host; its index blocks chosen by a sort and not through a histogram |
| `CMF_QWEN_HEAD_SCAN=0\|1` | Qwen4-35B-A3B: a draft's word is looked for by a 2-bit scan of the vocabulary head, and the 64 best rows are counted again in full. The check of the drafts reads the whole head as before. Default 1 on Blackwell |
| `CMF_QWEN_DRAFT_DRAW=P` | a sampled Qwen4 round without a seed draws the DFlash block's drafts at P of the request's temperature and corrects for it in the check, so the answer keeps its distribution. Default 0.4; 0: always the likeliest draft |
| `CMF_QWEN_ROWS_TOP=0` | a sampled round brings whole rows of the vocabulary down, not the part above the cut and the row's sum. The card also puts the repetition and presence penalties on the rows. The distribution is the same |
| `CMF_QWEN_QSA_WIN=0`, `CMF_QWEN_QSA_LONG=0`, `CMF_QWEN_HC2=0`, `CMF_QWEN_EXP_ALL=0`, `CMF_QWEN_ROUTE2=0` | a decode window's attention a row at a time; past 2,051 positions outside the recorded graph; its hyper-connections, experts and routing in the launches of 0.9.73. The last three are on by default on Blackwell, `CMF_QWEN_HC2` and `CMF_QWEN_ROUTE2` on an A100, on RTX 30 and on RTX 40 (compute capability 8.0, 8.6 and 8.9) too |
| `CMF_QWEN_MV_LO` (`=0\|1`) | `CMF_QWEN_MV_TC`'s inputs as two TF32 numbers each, the rounded value and the rest of it: the error of a product falls from 3e-4 to 3e-6 in the same time. Default 1 on RTX 40 |
| `CMF_QWEN_ASK` (`=0\|1`) | kernels that ask for a block's weights before they prepare its inputs (the q8_2f matvecs, the experts of a decode window) and unpack the experts of a prompt chunk in fewer instructions; the answers are the same. Needs compute capability 8.0 or later; on by default for Qwen4-35B-A3B on an A100 and on RTX 40, `=1` turns it on elsewhere |
| `CMF_QWEN_GROUP_DEV=0` | a prompt chunk's rows grouped by expert on the host again. By default the card groups them when it holds every expert, for every quantization |
| `CMF_QWEN_DFLASH_KEEP=P` | a DFlash round keeps the drafts likely to stand with at least this chance, where the DFlash file drafts alone (see `CMF_DFLASH_PICK`). Default 0.4; on cards that do not hold every expert, unset, a round keeps as many as pay for their rows by the times measured so far |
| `CMF_DFLASH_PICK=auto\|dflash\|mtp` | Qwen4-35B-A3B, who drafts a round: `auto` takes, before each one, the DFlash block or the MTP head, whichever promises more tokens for its time. A block's round keeps as many drafts as are worth a row of the check on this machine, a head's round goes by `CMF_QWEN_DRAFT_KEEP`. The prices of both and how often the head's drafts have held are measured as it answers, so the same seed need not repeat an answer to the letter. Default `auto` on V100 cards or one Blackwell card that hold the whole file and on one RTX 30 card, else the DFlash file alone; `CMF_DFLASH=1` also means the DFlash file alone |
| `CMF_QWEN_MISS_SPLIT=0\|1` | Qwen4-35B-A3B over several cards that do not hold every expert: half of an absent expert crosses the bus of the neighbouring card and comes over between the cards. Only for experts pinned in RAM (`CMF_QWEN_CUDA_REG`) and cards that can copy to each other directly. Default 1 on V100 cards joined by NVLink |
| `CMF_QWEN_ROWS_AHEAD=0`, `CMF_QWEN_DRAW_POOL=1` | a sampled Qwen4 round fetches a row of the window only when it draws from it; draws on all the threads and not on one. The tokens are the same |
| `CMF_DFLASH=0`, `CMF_DFLASH_PICK=mtp` | Qwen4-35B-A3B without the DFlash file that lies beside it; the MTP head drafts instead. On an Apple M5 the file is taken too, on other cards without CUDA only with `CMF_DFLASH=1` |
| `CMF_NLL_SERIAL=1` | `cortiq loglik` and the perplexity path score a Fast Code stack one decode step at a time instead of in prompt chunks on the card |
| `CMF_DSV41_ROWS=N` | DeepSeek-V4.1 prompt rows a call: 512 by default on CUDA (at most 1024), 64 on wgpu (at most 256) |
| `CMF_NC_CTX=N` | NemoChonk's window, on the card and in the server: else `CMF_MAX_SEQ`, 16 384 by default |
| `CMF_NC_SPEC=0`, `CMF_NC_MTP=0` | NemoChonk (CUDA and Vulkan) without drafts; with prompt lookup only. `CMF_NC_MTP=<path>` names the draft file |
| `CMF_NC_MTP_K=N` | drafts a round from NemoChonk's MTP head, 1 to 7. By default the head goes on while its own chances are worth what a draft and a row of the check cost on this machine, both measured as it answers |
| `CMF_NC_MTP_MAX_K=N` | the most drafts a round when their number goes by the chances (default 5). A fixed `CMF_NC_MTP_K` (or a saved `draft_depth`) disables adaptation. For adaptive depth up to 3 leave both unset and set `CMF_NC_MTP_MAX_K=3`. Costs are measured separately for one and several conversations in a check, regardless of idle server slots. |
| `CMF_NC_MTP_CACHE_ONLY=0` | CUDA: NemoChonk's draft layer runs its experts for the rows it drafts nothing from, too (a prompt, the drafts that stood); by default it only fills its attention cache there |
| `CMF_NC_ROWS=N` | CUDA: rows of a prompt NemoChonk reads at a time, up to 2048: 512 on cards of 40 GB and more, else 128. Larger blocks take room from the experts on the cards |
| `CMF_NC_CPU_EXACT=0\|1` | exact AVX2+FMA float CPU decode for NemoChonk `q4tp` misses (default: on on x86_64 with AVX2+FMA) |
| `CMF_NC_SHORT_PANELS=0\|1` | CUDA, NemoChonk: when a host `q4tp` expert gets 2–7 prompt rows, AVX2+FMA shares the weight unpack across rows. Keeps the existing activation precision. On by default only on Volta (V100) |
| `CMF_NC_SPAN=N` | CUDA: rows of a long prompt NemoChonk takes through one layer before the next, up to 32768 (0: blocks of `CMF_NC_ROWS` through all layers). Every expert of a layer crosses the bus once a span at most: the most used ones go to cards 1–3, the processor computes the least used. By default 16384 over several cards under 40 GB, 0 elsewhere; `CMF_NC_ROWS` is 1024 then |
| `CMF_NC_SPAN_AHEAD=0`, `CMF_NC_SPAN_SEATS=N`, `CMF_NC_SPAN_WIDE=N`, `CMF_NC_SPAN_KEEP=0` | how a span runs: one block of the trunk at a time instead of two; experts on their way to a card at once (8); rows from which an expert is unpacked for whole products (4); brought experts never stay on the card |
| `CMF_NC_DMA=0` | the experts held in memory are not pinned for the bus. By default they are when prompts go in spans, up to 3/4 of the memory: of a larger store the most used experts, 3/4 of the memory of them |
| `CMF_NC_ELASTIC=0\|1` | whether the memory of a conversation's context (`CMF_MAX_SEQ`), of a long prompt and of pictures is taken from the experts' places on the cards as it is needed and given back afterwards, instead of being set aside at the start. By default on over several cards under 40 GB |
| `CMF_NC_CPU_THREADS=N` | host threads for NemoChonk's experts that are not on a card, beside the calling one: by default the number set for the whole program (`CMF_THREADS`, *Processor threads* on the settings page), without one half the machine's threads less one from 40 threads on, else at most 10 |
| `CMF_NC_HOST_GB=N` | GB of memory for NemoChonk's experts (CUDA and Vulkan, Linux): with a routing profile they are read once, in the background, and the disk rests after that. By default all that are on no card, when the file is larger than the page cache could hold and a fifth of the memory stays free, and beside them, as far as the memory goes, half of those on the cards with `heat`, less with `lfu`: only an expert with a copy in memory may leave its card for another; `0` turns it off |
| `CMF_NC_WGPU_HOST=0` | Vulkan: NemoChonk's experts that are not on the card are read into it, as up to 0.9.60; by default the host computes them |
| `CMF_NC_PROMO_Q=N`, `CMF_NC_PROMO_PREFILL_Q=N` | how many experts a step and a prompt block may move into NemoChonk's full cache: on CUDA waiting for a card at a time (3 with `CMF_NC_CACHE_POLICY=heat`, 8 and 48 with the others), on Vulkan in each layer (4 and 16) |
| `CMF_NC_PREFETCH=0\|1` | zero-shot lookahead expert prefetch for NemoChonk (default: off, the copies hold up the cards; with it `CMF_NC_PREFETCH_M=16`, `CMF_NC_PREFETCH_MIN_LAYER=16`) |
| `CMF_NC_CACHE_POLICY=heat\|lfu\|lru` | which experts NemoChonk's cards hold (CUDA). `heat`, the default over several cards under 40 GB: those used most of late, by a count that fades over `CMF_NC_HEAT_STEPS` steps (30) with a little of the long record in it; an expert takes a place when it is `CMF_NC_HEAT_MARGIN` times (1.3) as warm as the one there, `CMF_NC_HEAT_CAP` (8) a layer and step at most. `lfu`, the default elsewhere: whole counts, halved now and then; `lru`: the last used |
| `CMF_NC_CACHE_AGE=N` | whole counts (`lfu`) halved every N picks a slot: a smaller N follows a change of subject sooner and moves more experts (160 with `CMF_NC_CACHE_POLICY=lfu`) |
| `CMF_NC_SHARE_PLACES=0` | (with `heat`) every layer of NemoChonk keeps the places for experts it had at the start; by default they belong to all layers: after a step the experts it missed take the places of the coldest of all |
| `CMF_NC_TOPICS=0` | (with `heat`) NemoChonk's cards do not look ahead. By default the use past answers made of the experts is kept beside the profile (`<profile>.topics`, 1.4 MB, written with `CMF_NC_PROFILE_SAVE`, 96 answers at most), and the experts of those an answer resembles so far are brought to the cards before it asks for them, `CMF_NC_TOPICS_AHEAD` (8) a step at most |
| `CMF_NC_TOPICS_LINE=N` | such an expert waits while N others are on their way to a card (2; 12 up to 0.9.74) |
| `CMF_NC_LINE=0` | NemoChonk over several cards: one line for all of them under which an expert counts as cold and gives up its place. By default each card has its own, so that all ways to the cards are used |
| `CMF_NC_PIN=P` | the P % most used experts of each layer's cache stay on the cards for good, and their pages of the file go back to the system once they are there, so that the page cache holds the experts the host computes (needs a routing profile; default 0: off) |
| `CMF_NC_FULL_EXPERTS=1` | `cortiq convert` keeps NemoChonk's dead neurons. By default an expert is written without the neurons whose column of `w2` is zero, which makes the Flash files 15 % smaller; the answers do not change, and such a file needs this version or a newer one |
| `CMF_HOST_AVX512=0` | no AVX-512 kernels for the host's expert rows: AVX2 and FMA, as before (default: AVX-512 where the processor has it) |
| `CMF_NC_PDL=1` | NemoChonk's kernels start before the one ahead has ended and wait on the card (programmatic dependent launch, compute capability 9.0 and up; not measured yet, off by default) |
| `CMF_NC_PROFILE=<path>`, `CMF_NC_PROFILE_SAVE=<path>` | load/save NemoChonk's persistent routing profile to pre-warm VRAM cache slots (auto-loads `<model>.nc_profile`; `0` disables) |
| `CMF_NC_DYNAMIC_SLOTS=0\|1` | when a routing profile is loaded, a layer gets as many VRAM cache slots as it has among the most used experts of all layers (default: on; 0: the same number for every layer) |
| `CMF_NC_ROUTE_FIRST=0` | NemoChonk chooses a layer's experts after its attention projection, as before |
| `CMF_NC_PROJ_PEERS=0` | every card has its part of NemoChonk's mixer projection; by default, with three cards or more under 40 GB, the others do it while the first one chooses the experts |
| `CMF_NC_SPLIT_SHARED=0` | NemoChonk's shared experts stay on the first card; by default, with three cards or more, the others hold them, a part of the rows each |
| `CMF_NC_TALKS=N`, `CMF_NC_LANES=0` | CUDA: how many conversations NemoChonk answers at once (8 at most): 1 by default, `cortiq serve` sets it to its slots; every round in one pass instead of two groups |
| `CMF_NC_STAT=1` | prints where NemoChonk's decode steps spend their time, every 64 steps |
| `CMF_NC_KT=N` | times every kernel of every Nth draft round of NemoChonk; with `CMF_KT_LINE=1` a line for each launch: card, kernel, start and length in us |
| `CMF_GLM_CTX=N` | GLM-5.4's window, on the card (CUDA and Vulkan) and in the server: else `CMF_MAX_SEQ`, 32 768 by default. A longer one takes room from the experts |
| `CMF_GLM_PROFILE=<path>` | how often GLM-5.4's router picks each expert: lines of layer, expert and count, the layers with experts numbered from 0, the draft layer last. By default `<model>.profile` beside the file; the most used experts go to the card first |
| `CMF_GLM_SLOTS=N` | places for GLM-5.4's experts on the card: at most N, by default as many as fit |
| `CMF_GLM_MOVES=N` | GLM-5.4's experts on their way to the card at once: after a step those it missed take the places of colder ones. 12 by default on CUDA, 0 keeps the first placement |
| `CMF_QWEN_TALKS=N`, `CMF_QWEN_TALKS_GRAPH=0`, `CMF_QWEN_TALKS_FORK=0`, `CMF_QWEN_TALKS_PACE=0`, `CMF_QWEN_TALKS_LOG=1`, `CMF_QWEN_DFLASH_JOINT=0` | how many conversations Qwen4-35B-A3B answers at once (8 at most), each with its own state on the card; the next tokens of all of them come out of one common pass of up to 8 rows. 1 by default, `cortiq serve` sets it to its slots. `GRAPH=0`: the common passes are not recorded as CUDA graphs; `FORK=0`: a graph has no parallel branches; `LOG=1`: a line with the times of every 64 passes. `DFLASH_JOINT=0`: their drafts are made one conversation after another. `PACE=0`: common passes take drafts whenever they can; by default both ways are timed for each number of conversations, the faster one is kept, and the other is tried again now and then |
| `CMF_QWEN_TUBE_ARENA=0` | 8-bit experts of Qwen4-35B-A3B lie on the card as separate matrices. By default an A100 keeps them in the arena the other quantizations use, and so does any card that would have no room left for the states of the conversations; `=1`: every card |
| `CMF_QWEN_PROMPT_AHEAD=0` | Qwen4-35B-A3B on a card that does not hold every expert: a layer's experts come up only after its routes are known, not the likely ones before |
| `CMF_GLM_TALKS=N` | how many conversations GLM-5.4 answers at once (8 at most), each with its own caches on the card; the next token of every one of them comes out of one common pass. 1 by default, `cortiq serve` sets it to its slots |
| `CMF_GLM_POOL=N` | positions of all those conversations together: one window by default, so a prompt that does not fit beside those being answered waits for them. On Vulkan the caches are one buffer of 4 GB, 16,640 positions with the draft layer, which is also the longest window there. A larger pool takes room from the experts |
| `CMF_GLM_ROWS=N` | rows of a GLM-5.4 or Ling-3.3-flash prompt that go through a layer at once: on CUDA 16384 (the most there) where the card has 40 GB and more, else 8192; 256 on Vulkan (the most there). The experts without a place are brought in anew for every pass, so fewer rows read a prompt slower; 2048 give the experts some 100 places more |
| `CMF_GLM_GUESTS=N` | CUDA: places for the experts of GLM-5.4 and Ling-3.3-flash in passing, 64 to 256 by the card's size. Of the experts without a place a pass asks for, some come over the bus into these and are computed on the card, the others are computed by the processor meanwhile; the split follows the measured pace of both |
| `CMF_GLM_SHELF=0\|1` | CUDA, Linux: GLM-5.4's experts that are on no card lie on a shelf in memory and the others come from the disk (1: also when the memory could hold them all; 0: the page cache serves). By default when the memory cannot hold them. `CMF_NC_HOST_GB` sets its size, less when that would leave the machine under a seventh of its memory (26 GB at most), `CMF_SHELF_THREADS` (16) and `CMF_SHELF_BLOCK_KB` (1024) how the disk is read |
| `CMF_GLM_KEEP=card\|fit\|N` | CUDA: GLM-5.4's routers choose only among as many experts as have a place on the cards (`card`), among those with a place on the cards or on the shelf (`fit`), or among the N most used ones (`N`). With `fit` hardly anything comes from the disk, with `card` the processor has little left to compute. The file stays as it is. One of the others is still asked for when a router wants it by `CMF_GLM_KEEP_COST` hundredths of a score more than the next (30 by default, 10 with `card`; less: closer to the whole model and slower; 100: never). Who stays is decided by `CMF_GLM_PROFILE`: make the profile from texts of the work the machine is for, other subjects lose more. `glm54-code-q2tp.cmf` on the 96 GB card above with `card`: 42 tok/s for 29 on new coding questions, 61 for 37 with four at once, 158 of 164 HumanEval tasks for 153; the perplexity is 0.5 % higher on code, 6 % on raw source files and 20–40 % on agent transcripts and chat, so it is for coding. By default all experts take part |
| `CMF_GLM_SURE=N` | CUDA: while the processor computes a visit's experts, the bus brings those the next visit will most likely ask for: its router runs on this visit's rows, and a guess counts when such guesses were right in N percent of the cases, 60 by default, 70 when experts come from the disk, whose reads begin the same way. Above 100 nothing is brought ahead |
| `CMF_GLM_RAW=0` | CUDA, compute capability 8 and up: experts in passing are laid out for the card's matrix units first instead of being computed from the bytes of the file |
| `CMF_GLM_PDL=0` | CUDA, compute capability 9 and up: GLM-5.4's kernels do not start while the one before them ends |
| `CMF_GLM_DENSE=N` | CUDA: up to N positions a prompt's rows are scored against all keys, and what the index did not pick is masked; beyond that against the union of the picks of 128 rows. 12288 by default; 0: every row reads its own picks, as an answer's token does |
| `CMF_GLM_SCORES_MB=N` | CUDA: the size of a piece of those scores, 64 by default (what the card's cache holds) |
| `CMF_GLM_MANY=N` | rows of a prompt from which an expert is unpacked for whole matrix products: on CUDA 8 for GLM-5.4, 64 for the smaller experts of Ling-3.3-flash; 16 on Vulkan |
| `CMF_GLM_UNITS=0` | Vulkan: GLM-5.4's prompts without the card's matrix units |
| `CMF_GLM_PROF=N` | the time of GLM-5.4's kernels, of each prompt and of each Nth call of a few rows on CUDA, of every call with 1 on Vulkan; it slows the calls down |
| `CMF_Q2_HOST=8`, `CMF_Q2_HOST=0` | the host's `q2tp` rows with 8-bit inputs instead of 16-bit ones (0.3 % off instead of 0.001 %); by the general kernels instead of those made for them. AVX-512 and AVX2 |
| `CMF_Q4_HOST=0` | GLM-5.4's `q4tp` matrices on the host with exact inputs, by the general kernels, instead of 16-bit ones (0.001 % off) by those made for them (AVX2) |
| `CMF_GLM_DUO=0` | CUDA, compute capability 7: GLM-5.4's experts and its attention's output product for up to four rows by the general kernels instead of those that read all of a matrix row's groups at once; the same bits |
| `CMF_GLM_DRAFTS=N`, `CMF_GLM_SPEC=0` | N drafts a round from GLM-5.4's own draft layer; no drafts. By default the layer goes on while its chances are worth what a draft and a row of the check cost, both measured as it answers |
| `CMF_NEMOCHONK_VISION=<path>` | NemoChonk's image file when it does not lie beside the model; `0` turns images off |
| `CMF_NC_IMAGE_MAX_SIZE=N` | the longest side of an image in pixels, 1024 by default |
| `CMF_DSV41_CTX=N` | positions DeepSeek-V4.1's caches on the card are sized for, else `CMF_MAX_SEQ`, 32 768 by default |
| `CMF_DSV41_SPEC=N` | DeepSeek-V4.1 drafts a call pinned to N; 0: the drafter is not loaded. A card that streams experts loads the drafter only when asked: N, or `auto` for the count the timed rounds pick (its room holds experts otherwise; on an RTX PRO 6000 with the 192-expert cut 52.8 tok/s with it against 63.7 without). Unset: the count that lands the most tokens a millisecond (`CMF_DSV41_SPEC_STAT=1` prints the rounds) |
| `CMF_DSV41_PROFILE=<path>` | the routing profile DeepSeek-V4.1 pins and fills the RAM tier by, hottest first (the layout of `CMF_QWEN_PROFILE`); default `<file>.profile` beside the model, without one an even share of every layer |
| `CMF_DSV41_PIN=0` | a streaming card's slots all a cache of the last picks, the RAM tier sized for every expert; by default the slots a call does not need pin experts for good, the hottest first by the routing profile, and the tier holds the others, or the next hottest when it cannot hold them all (filled at load; a cache of the last picks walked over every layer by a prompt hits nothing) |
| `CMF_DSV41_STREAM=1` | DeepSeek-V4.1's routed experts through slots even when all of them fit the card |
| `CMF_DSV41_CARDS=0` | DeepSeek-V4.1 with several cards in `CMF_CUDA_DEVICES` and streamed experts: the cards past the first hold no experts. By default they hold the hottest after the first card's for good (`CMF_DSV41_CARD_RESERVE_MB`, 768 by default, left free on each) and run their picks there |
| `CMF_DSV41_HOST=1` | DeepSeek-V4.1 picks no card holds are computed on the host's cores (from the RAM tier, else the file) instead of copied into the first card's slots: on 4x V100 a pick costs ~0.9 ms there against ~3 ms over the bus |
| `CMF_DSV41_HOST_EXACT=0` | the host's decode picks through the int8 row kernels (activations quantized a row, large ones kept in float) instead of float ones: on a 14-core Xeon 0.56 against 1.46 ms a pick |
| `CMF_DSV41_HOST_THREADS=N` | the host's threads for those picks; default the host's threads less one, half of them on a host of 16 threads or more |
| `CMF_DSV41_SPREAD=0` | a DeepSeek-V4.1 call of several rows builds every pick into the first card's slots. By default an expert card's experts run on that card on the call's rows copied over; of the others, each layer's most picked (its share of the slots not pinned) and those past `CMF_DSV41_HOST_ROWS` rows (64) go into the first card's slots, which keep them for the answer, and the rest run on the host's cores |
| `CMF_DSV41_CALL_SLOTS=N` | the first card's DeepSeek-V4.1 slots that a call builds into and that cache each layer's most picked experts of the prompt; default enough for a whole call's picks of a layer, twice over; the others are pinned by the routing profile |
| `CMF_DSV41_DEAL=W` | deal profile-ranked experts across DeepSeek-V4.1 cards proportionally to their slot capacity raised to `W` (e.g. `0.4`) |
| `CMF_DSV41_RAM_GB=G` | the RAM tier of DeepSeek-V4.1's streamed experts at G GB; setting it explicitly overrides the default cap of half the host's free memory |
| `CMF_DSV41_RAM_RAW=1` | keep the host RAM tier in packed raw file bytes without expansion when `CMF_DSV41_HOST=1` (off by default) |
| `CMF_DSV41_TAIL_WARM_GB=G` | sequentially warm up to `G` GB of hottest remaining disk-only experts into OS page cache after RAM-tier load while keeping `MemAvailable >= 20 GiB` (`0` off by default) |
| `CMF_DSV41_EVICT_LOADED=0\|1` | advise OS page cache to drop clean file pages already copied into GPU VRAM or frozen RAM tier; default on when `TAIL_WARM_GB > 0` or `RAM_RAW=1` |
| `CMF_DSV41_DISK_PREFAULT=0\|1` | parallel `mincore` + `pread` + PTE touch for non-RAM cold disk experts before host matvec; on by default |
| `CMF_DSV41_HOST_AVX2=0`, `CMF_DSV41_HOST_FMA=0`, `CMF_DSV41_HOST_BATCH=0` | exact FP32 AVX2/FMA3 host `q4tp` dot kernels and two-phase batched gate/up then down dispatch; all on by default when supported by the CPU |
| `CMF_DSV41_UNIQUE=1` | deduplicate repeated host expert picks within a layer during a call (off by default) |
| `CMF_DSV41_HOT=N` | asynchronously promote host experts picked `N+` times in a conversation into unpinned GPU slots (`CMF_DSV41_HOT_RAM_ONLY=0` allows disk picks too; `CMF_DSV41_HOT_CARD0=1` enables card 0 promotions; `CMF_DSV41_REMOTE_LRU=K` reserves `K` dynamic slots per remote card, `0` by default) |
| `CMF_DSV41_KS=8\|16` | warps a tile of a decode row's expert launches; default 8 below compute capability 8.0, 16 from it |
| `CMF_DSV41_STREAM_KD=0`, `CMF_DSV41_COMPACT0=0`, `CMF_DSV41_VERIFY_VDOT=0\|1` | uniform-codec streamed expert dispatch, card-0 pick compaction for small rows, and VDOT path for multi-row verify calls |
| `CMF_DSV41_STATS=1` | where DeepSeek-V4.1's decode picks ran (first card, each expert card, the host), every 64 rows |
| `CMF_HYB_VDOT=0`, `CMF_HYB_VRAW=0` | below compute capability 8.0 a decode row's expert tiles go through the emulated mma (`VDOT=0`) or bypass the raw `q4tp` unpack path (`VRAW=0`); both on by default on sm_70/75 |
| `CMF_HYB_WMMA=0\|auto\|exact\|fast` | Volta's tensor cores for int8 and `q8_2f` tiles: `exact` takes a row as two FP16 planes (22 bits), `fast` as one (11 bits), `auto` is exact up to 4 rows and fast for 5 to 16, `0` is the emulated mma (default on compute capability 7.x: `exact`) |
| `CMF_DSV41_PDL=0\|1` | programmatic dependent launch for DeepSeek-V4.1. Default: on from compute capability 9.0 |
| `CMF_DSV41_PROF=1` | DeepSeek-V4.1's stage timers on the card, and its experts' hits and loads |
| `CMF_DSV41_CARD_TRACE=1` | what each DeepSeek-V4.1 call asks of the card, and why a call goes to the host |
| `CMF_DSV41_DEV=0` | DeepSeek-V4.1 under `CMF_GPU=wgpu` without the device pipeline: its layers one by one, as before |
| `CMF_HYB_RAM_TIER=0` | no RAM tier of page-locked experts: what the card does not hold comes from the page cache |
| `CMF_CUDA_PREC=fast\|tf32\|exact` | the prompt's precision, see above |
| `CMF_CUDA_BATCH=N` | prompt rows per chunk, 1024 by default |
| `CMF_GPU_VRAM_MB=N` | the weight budget instead of the card's memory less 2 GB |
| `CMF_HYB_HOST_EXPERTS=0` | no routed experts in mapped host memory: a stack past the card runs on the host |
| `CMF_HYB_RESERVE_MB=N` | the card's room kept past the weights (Inkling: past the K/V) |
| `CMF_INKLING_ROWS=N` | an Inkling prompt's rows a call: 1024 below 24 GB, 2048 at 24 GB, 4096 at 40 GB |
| `CMF_O1=off` | a turbo file with exact attention at any length |
| `CMF_CUDA_PROF=1` | stage timers of the prompt and of a token, with a wait after each stage |
| `CMF_CUDA_CACHE=DIR` | where compiled PTX is kept, `~/.cache/cortiq/cuda` by default |
| `CMF_GRAPH_SPEC=0` | a hybrid without drafts |
| `CMF_O1_SPEC=0` | a turbo file without drafts past the seal |
| `CMF_O1_CHUNKS=0` | the hybrid arm and Dory read a turbo prompt whole, then seal (0.8.70's way) |
| `CMF_O1_FAR_GPU=0` | a seal's far sums on the host |
| `CMF_O1_PREFIX_MAX=N` | the first `N` rows of a long prompt exact, instead of the choice for the card |
| `CMF_CUDA_MEM=1` | what the card holds after each plan, prompt chunk and 256th token |
| `CMF_HYB_WD_MB=N` | the band (MiB) a prompt chunk's weight expands into, 64 by default |
| `CMF_HYB_ATT_ROWS=N` | a prompt chunk's rows per attention GEMM pass, 128 by default |
| `CMF_HYB_KT=N` | kernel times of the hybrid's N-th token |
| `CMF_KV_REUSE=0` | every chat turn read from the start |
| `CMF_DFLASH=1` | the DFlash sidecar beside the file drafts the rounds it wins (`CMF_DFLASH_PICK=dflash\|mtp` pins one). Muse Glimmer takes it unasked when the card holds both files (on CUDA also when up to three eighths of the model must take turns); `CMF_DFLASH=0` leaves it out |
| `CMF_DFLASH_KEEP=P` | Muse Glimmer: a draft gets a verify row while the chance that it holds with all before it is at least `P` (0.25 on CUDA, 0.4 on Vulkan; 0 verifies the whole block) |
| `CMF_DFLASH_MOST=N` | Muse Glimmer: drafts a round may verify after one whose drafts all held, up to 15 (7 by default, 15 with `CMF_HYB_INT`) |
| `CMF_HYB_INT=N` | decode windows of `N` rows and more take the integer tensor-core kernels (`1`: every step; Ampere and later); off by default, the last digits of the logits differ |
| `CMF_SPEC_TREE=N` | the DFlash drafter's likeliest continuations as a tree of up to `N` verify rows (at most 16) instead of a chain; off by default |
| `CMF_HYB_HOST_PART=P` | the percent of a gate/up pair past the card that the processor computes (q4tp, AVX-512 VNNI); 30 beside `CMF_HYB_INT` with 12 threads or more, else 0 |
| `CMF_O1=turbo[:ROWS]` | the plain file with the far field for prompts of `ROWS` (8192) and more, as `--o1 turbo` |
| `CMF_O1_ASK=N` | Turbo of Muse Glimmer: up to `N` rows stay exact around the places the prompt's last rows attend to (a quarter of the prompt, 2048 to 24576; 2048 on a card short of memory; `0`: none) |
| `CMF_FAR_TURN=0` | a sealed conversation's full rows are not put aside on the card; its next turn reads it from the start |
| `CMF_O1_PULL=0` | a Turbo prompt's rows come to the host after it is read, not beside the reading |
| `CMF_KV_ROLLBACK=0` | a chat turn that parts from the last one reads the conversation from the start; by default a stack of full and sliding attention goes back to where the two part |
| `CMF_HYB_HEAD_TC=0\|1` | a `q8_2f` output head on the tensor cores: read once for all rows of a verify, and one copy on the card with the DFlash drafter instead of two (on for Muse Glimmer) |
| `CMF_HYB_NORM_SPREAD=0\|1` | a decode row's sandwich norm over several blocks (on for Muse Glimmer) |
| `CMF_BATCH_Q2=0\|1` | Vulkan: two-bit matrices of a prompt on the matrix units, of a verify read once for four rows (on for Muse Glimmer) |
| `CMF_BATCH_DEC=0\|1` | Vulkan: a verify's rows through the plain token's attention, side by side (on for Muse Glimmer) |
| `CMF_CUDA_DEBUG=1` | why a graph declined, and a decode / prompt summary at exit |
| `CMF_DORY_CUDA=0` | Dory on the CPU under `CMF_GPU=cuda` |
| `CMF_DORY_BIG=0` | a Dory prompt by the tensor-core matvec, 16 rows at a time |
| `CMF_DORY_KT=N`, `CMF_DORY_KT_AT=P` | kernel times of Dory's N-th token, of its prompt chunk at position P |
| `CMF_DORY_ATT_ROWS=N` | query rows of a Dory prompt chunk per attention GEMM pass, 128 by default (512: the 0.8.71 way) |
| `CMF_NVG_ENC=cuda\|wgpu` | the NVG encoder's backend apart from the engine's |
| `CMF_NVG_CALIB=engine` | the NVG conversion's calibration through the engine's capture hook |
| `CMF_NVG_CUDA_POOL_GB=N` | free device buffers the NVG encoder keeps, 24 GB by default |
| `CMF_NVG_GDN_HIST_GB=N` | the cap of the NVG trainer's GDN state history, 16 GB by default |
| `CMF_NVG_ACACHE_GB=N` | rank activations the NVG trainer keeps from a step's forward for its recompute, 7 GB by default, 0 for none |
| `CMF_NVG_GDN_REV=kernel` | the NVG trainer's GDN reverse sweep a position at a time instead of in chunks |
| `CMF_NVG_GDN_CHUNK=N` | positions a chunk of that sweep takes, 64 by default, at most 256 |
| `CMF_NVG_JOBS=N` | tensors of a layer in flight in the NVG conversion, 3 by default |
| `CMF_NVG_CUDA_LANES=0` | the NVG encoder's threads on the backend's one stream (no overlap on the card) |
| `CMF_NVG_CAND_THREADS=0` | a tensor's two candidates one after the other |
| `CMF_NVG_GV=device` | the NVG column search's flips in the device kernel instead of on the host |
| `CMF_NVG_GV_WS=N` | threads of the device kernel's block, 256 by default |
| `CMF_NVG_PROF=1`, `CMF_NVG_KT=N` | the NVG trainer's time per phase; the kernel times of its step N |

## Limits

- Five architecture classes are covered: dense Spark-class stacks (measured on an A40), Qwen3.5-family
  hybrids and Dory (measured on an RTX 3090), the Fast Code stack, and DeepSeek-V4.1-Flash (measured on an A100). Dory's q8_2f file runs on the CPU. Other MoE stacks and Gemma-style stacks run on
  the CPU under `CMF_GPU=cuda`, not on wgpu.
- The dense arm reads a turbo prompt whole: its K/V rows stay on the card until the seal (8.2 GB at 64 000
  tokens, 4.5 GB on the wgpu path). The hybrid arm's and Dory's prompts stay within the seal's memory. A new
  turn of a sealed conversation reads the conversation again, as on the wgpu path.
- Drafts run on the hybrid arm and on the Fast Code stack, not on the dense arm.
- The NVG trainer and converter cover the Qwen3.5 family (GDN mixers, gated attention), as on wgpu.
- The toolkit is CUDA 12 or 13. NVIDIA took cards before Turing (Volta, Pascal) out of 13: they need 12.
- Decode is bound by its own arithmetic, about 350 GB/s of weights on an A40 against 500 for a kernel
  that only loads them (`scripts/cuda/bench/mv_bench.cu`).

The run that produced these numbers: `scripts/cuda/` (pod scripts, prompts, kernel benchmarks).
