# More than one GPU

A `.cmf` file does not need to be told about your cards. One flag picks
between the two things people actually mean by "use both GPUs", and they
solve different problems:

```sh
cortiq serve model.cmf --gpus 2   # throughput — one full replica per card
cortiq run   model.cmf --gpus 2   # capacity  — the layer stack split across cards
cortiq bench model.cmf --gpus 2   # the same split, timed honestly
```

`cortiq gpu` lists the cards and their indices. `CMF_GPU_ADAPTER=<index
or name substring>` pins one card for a process that should only see
one.

## Which mode you want

**Replicas — `serve --gpus N`.** A whole copy of the model on each card,
N requests decoding at once. This is the mode that scales: nothing
crosses between cards, so N cards do N times the work as long as
requests arrive to fill them. Use it whenever the model fits on one
card, which is almost always the case for a quantized `.cmf`.

**Layer split — `run/bench --gpus N`.** Segment *i* pinned to card *i*
inside ONE process; only a hidden vector crosses each boundary and it
never leaves the address space. This exists for models bigger than one
card. On a model that already fits, it costs a few percent rather than
saving any — the handoff is real work and there was nothing to relieve.
`--peer-split N` moves the boundary off the halfway point.

The server picks for you and says so: it compares the file against the
per-card VRAM budget and prints which mode it took and why. `run` and
`bench` always split, because a single stream cannot use a replica.

**Across machines.** `--peer <addr>` speaks to a `cortiq worker` holding
the tail layers of the same file — the same split, one socket further
away. The two sides verify they hold the same weights by `dir_hash`
before a token moves. `--net-dtype f16` halves the bytes on the wire;
`f32` (the default) is bit-exact.

**The native CUDA backend** (`CMF_GPU=cuda`) cuts a stack over its cards itself: `CMF_CUDA_DEVICES` lists
them, a model takes as many as its weights need, and `--gpus N` asks for a number. A 110 GB file runs over four
32 GB cards that way. See [Several cards](CUDA.md#several-cards).

## Measured, 2×RTX 5090

Single-stream decode, one card against the split, 96 tokens:

| model | file | 1 GPU | split, 2 GPU |
|---|---|---|---|
| Bonsai 1.7B (q1) | 0.3 GB | 191.6 tok/s | 174.8 tok/s |
| Nanbeige 4.2 3B (q4t) | 2.2 GB | 77.4 tok/s | 71.8 tok/s |
| Qwen3.6 35B-A3B W2 (q2tp) | 12.0 GB | 129.6 tok/s | 118.9 tok/s |

Every one of them runs correctly on the split — same output, no
refusals — and every one of them is slower for a *single* stream, by 7
to 9%. That is the honest shape of a layer split: it buys room, not
speed. Reach for it when a model does not fit, and for nothing else.

Throughput with replicas, the mode that does scale — 8 concurrent
requests, aggregate:

| model | 1 GPU | replicas, 2 GPU |
|---|---|---|
| Qwen3.6 35B-A3B W2 | 115.3 tok/s | **218.5 tok/s** (1.9×) |

## Measured, 4×Tesla V100

4x Tesla V100-SXM2 32 GB, Xeon E5-2690 v4, PCIe 3.0 x8 a card behind a switch, driver 580.178. MiniCPM5-2B
q4tp.

Layer split over wgpu (Vulkan), `cortiq bench --ctx 2048 --tokens 100 --ignore-eos`, one stream; the text is
the same on one, two and four cards:

| cards | prompt, tok/s | decode, tok/s |
|---:|---:|---:|
| 1 | 1089 | 96 |
| 2 | 1035 | 96 |
| 4 | 561 | 57 |

Four cards take turns on a small model, so each is busy a fraction of the time and clocks down (720–1290 MHz
against 1530 MHz on one card during decode). The split is for models that need the room.

Replicas, `cortiq serve --gpus 4`, eight requests, four at once, aggregate; the answers are the same as with one
card:

| backend | 1 card | 4 cards |
|---|---:|---:|
| Vulkan (wgpu) | 85 tok/s | 364 tok/s |
| CUDA | 77 tok/s | 559 tok/s |

The layer split keeps the whole-token graph on every card: the prompt's batched pass is cut at the same layer
boundaries, and a layer's K/V rows and recurrent state stay on its card. `CMF_SPLIT_GRAPH=0` keeps the
per-layer path (much slower). `CMF_GPU_VIRTUAL_CARDS=N` runs a cut over N contexts of one card, to test it.

## Edge0 over wgpu (Vulkan)

A latent-expert Fast Code file (Edge0) lies over several cards on wgpu too: each card holds a run of layers with
their experts, the token's hidden rows pass from card to card through the host, and the cards work as a pipeline
(a prompt's frames overlap; in decode the next card's commands are encoded while the card before computes).

```bash
cortiq serve edge0-145b.cmf --gpus 4        # the file does not fit one card, so it is cut across them
cortiq run edge0-145b.cmf --gpus 4 --prompt "..."
```

Edge0-145B on 4×Tesla V100 32 GB (no cooperative matrix on this card), `cortiq serve --gpus 4`, greedy,
thinking off, a new code context in every request:

| prompt, tokens | prompt, tok/s | decode, tok/s |
|---:|---:|---:|
| 1 737 | 377 | 48 |
| 6 282 | 443 | 46 |
| 24 048 | 472 | 45 |

On a V100 the backend uses subgroup kernels of its own for a decode step, runs the draft chain on the card and
drafts over the first 65 536 token ids while the recent text stays inside them (`CMF_QWEN_LAT_SG`,
`CMF_QWEN_Q82T_SG`, `CMF_QWEN_MTP_DEVICE_DRAFT`, `CMF_QWEN_DRAFT_VOCAB`; `0` turns each off). Other cards keep the
general kernels.

The text is the same as on one card, where the experts that do not fit stay in system memory and decode runs at
5.4 tok/s. Full-width Fast Code files are cut over several cards on CUDA only. `CMF_QWEN_HOST_FALLBACK=0` stops
the process instead of running such a stack on the host when a card refuses it.

## Video

`cortiq animate` renders on one card and does not split: the DiT's
attention and both VAE decoders are already resident, and a second card
would only add a bus crossing. Two cards help video by rendering two
clips at once — run two processes, each pinned with
`CMF_GPU_ADAPTER=0` and `=1`.

## When a card is not used

- `cortiq gpu` shows nothing → no Vulkan/Metal/DX12 adapter. On RunPod
  images, four GLVND packages and `XDG_RUNTIME_DIR=/tmp` are usually
  what is missing.
- `--gpus 2` on a machine with one card is an error, not a silent
  downgrade.
- The engine keeps weights in VRAM up to `CMF_GPU_VRAM_MB` (default
  8192 on discrete cards) and makes layers resident in first-touch
  order — so a small budget behaves like `-ngl`: the first N layers on
  the card, the rest on the CPU. Raise it to hold a whole model.
