# Qwen3.8-27B Turbo on cortiq

*Languages: **English** · [Русский](QWEN38_TURBO.ru.md) · [中文](QWEN38_TURBO.zh.md)*

[The turbo file](https://huggingface.co/infosave/Qwen3.8-27B-Turbo-cmf) holds the 4-bit weights of
Qwen3.8-27B under a header that keeps device memory in place on long prompts. Prompts under 8192 tokens
run exact attention, as in the [standard file](https://huggingface.co/infosave/Qwen3.8-27B-cmf).

## Run

```bash
cargo install cortiq-cli
hf download infosave/Qwen3.8-27B-Turbo-cmf qwen38-27b-turbo.cmf --local-dir .
cortiq run qwen38-27b-turbo.cmf --prompt-file report.txt --greedy --no-think
cortiq run qwen38-27b-turbo.cmf --prompt-file report.txt --greedy --no-think --o1-spill /mnt/ssd/cortiq
CMF_GPU=cuda cortiq run qwen38-27b-turbo.cmf --prompt-file report.txt --greedy --no-think   # a build with --features cuda
```

| option | meaning |
|---|---|
| `--o1-spill DIR` | a long prompt's rows in files in `DIR`, also `CMF_O1_SPILL` |
| `--prompt-file FILE` | a prompt longer than a command line holds |
| `CMF_O1_PREFIX_MAX=N` | seal at `N` rows instead of the choice for the card |
| `CMF_O1=off` | the plain model, with exact attention at any length |
| `CMF_O1_SPEC=0` | no drafts over the far field |
| `CMF_O1_STAGES=0` | the far field's attention in one long thread per head |
| `CMF_WGPU_BLOCK_MB=N` | the block the Vulkan allocator shares among small buffers, 16 MiB by default |

## What happens to a long prompt

![A long prompt on a small card](https://huggingface.co/infosave/Qwen3.8-27B-Turbo-cmf/resolve/main/assets/ceiling_en.png)

1. The first rows are read exactly on the batch graph: 8192 of them, 4096 where the card's budget has no
   room for more (`o1_seal_for_card`).
2. Later chunks read a far field built over the rows so far. Their queries, keys and values leave the card
   through host-visible staging, for RAM or files (`O1Archive`).
3. Before the last 512 rows the exact rows are chosen among all the stored rows, and the far field is
   built anew from them, one layer at a time, so memory never holds two layers' rows.
4. The last rows and every decoded token read the sinks, the exact rows, the window of 1800 and 32 landmarks
   per head. The state has a fixed size.

The order in step 3 matters: a question carries what it found in the text on to the answer, so it has to
read the exact fact itself. Choosing after the question's rows finds the fact's rows and still answers 1
time in 8.

**Exact rows.** For each KV head of each full layer, two numbers per row: how far its key lies from the span
of the landmarks, and its value's norm. Each becomes a rank within the prompt, and a linear fit over the 128
ranks scores the row, with no word lists. Over planted facts, a fact's rows land in the top 0.22 % of a
prompt on average, and in the top 0.96 % at worst, on prompts the fit did not see.

**Short threads.** A workgroup stays on one SM of an NVIDIA card, so one 256-lane workgroup per head leaves
the card idle. `o1_stages` takes the arithmetic apart: near scores with a thread per key, landmark scores,
the largest score, the far part per head, the weights, the value sum in pieces, and the pieces added. A sealed
token went from 31.5 to 56 tok/s, and a verify of five rows from 57 to 41 ms.

**Drafts.** A verify chunk attends without moving the far field, and its keys and values wait on the card.
`o1_spec_commit` then moves the state over the accepted rows only. The draft head warms on the prompt's last
rows. Greedy text is identical with drafts and without.

**Device memory.** Weights of 33 to 64 MiB used to take a 64 MiB block each, so 12.6 GB of weights held 16.6 GB
of the card. Blocks of 16 MiB take this back for every model on Vulkan, at the same speed.

## Numbers

![Standard and turbo](https://huggingface.co/infosave/Qwen3.8-27B-Turbo-cmf/resolve/main/assets/compare_en.png)

RTX 5090, Vulkan, `cortiq bench --core`, 60 tokens after a prompt of that length.

| prompt, tokens | first token, s (standard) | first token, s (**turbo**) | decode, tok/s (standard) | decode, tok/s (**turbo**) | peak VRAM, GB (standard) | peak VRAM, GB (**turbo**) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 000 | 2.2 | **2.2** | 105 | **105** | 14.5 | **14.4** |
| 4 000 | 8.8 | **8.8** | 104 | **104** | 14.9 | **14.8** |
| 16 000 | 42 | **47** | 87 | **92** | 16.5 | **15.5** |
| 32 000 | 107 | **92** | 71 | **91** | 18.5 | **15.7** |
| 64 000 | 316 | **177** | 51 | **92** | 22.8 | **15.7** |

A real answer, 400 tokens of a summary, after 100 000 characters of Wikipedia: first token 76.7 → 72.1 s,
decode 50.9 → 60.4 tok/s. With the budget of a 16 GB card on the same 5090 (`CMF_GPU_VRAM_MB=15000`): 15.0 GB,
first token 176 s at 64 000, decode 92 tok/s.

A real 16 GB card, an RTX 2000 Ada, holds the file in 14.2 GB on a short prompt. `cortiq run --greedy --no-think`,
220 tokens of an answer:

| answer | without drafts, tok/s | with drafts, tok/s |
|---|---:|---:|
| an essay | 13.3 | **20.5** |
| an explanation in Russian | 13.4 | **21.0** |
| a Rust function with tests | 13.4 | **24.4** |
| quotes from the prompt | 13.1 | **25.1** |
| an edit of the prompt's code | 13.1 | **28.4** |

In a chat the depth of the draft chain settles on the card's own round times: of five turns in one process the
second to the fifth run at 29.8 tok/s.

Host memory while the prompt is read, without the mapped weights:

| prompt, tokens | RAM | with `--o1-spill`: RAM | with `--o1-spill`: disk |
|---:|---:|---:|---:|
| 16 000 | 4.4 GB | 2.2 GB | 4.7 GB |
| 32 000 | 7.0 GB | 2.2 GB | 8.7 GB |
| 64 000 | 13.2 GB | 3.0 GB | 18.7 GB |

On a disk with 4.5 GB/s write and 5.2 GB/s read the speed is the same as in RAM.

MacBook Air M4, 24 GB, Metal, at 16 000 tokens: 6.3 GB beside the mapped weights, first token 545 s, decode 4 tok/s.
[On a Mac](#on-a-mac) has the rest.

Facts planted in 100 000 characters: 12 of 12, 8 of them with a 15 GB budget and an SSD; in 230 000 characters, about 53 000
tokens, 6 of 6 on the same path. A far field without exact rows: 0 of 4. Perplexity on the rows past the seal, two windows of 16 384 tokens of Wikipedia: exact 4.76, far field 4.97.

## On a Mac

The machine is a MacBook Air M4 with 24 GB: no fan, so long runs slow down as it heats, and the base M4's memory
bus, 120 GB/s by Apple's figure. It reads the 13.6 GB of weights a token takes at 92 to 95 GB/s, the speed of that
bus: 6.4 tok/s without drafts. An M4 Pro's bus is rated at 273 GB/s and an M4 Max's at up to 546 GB/s; those
machines were not measured. Drafts move the rest, on by default over a q4tp file (`CMF_GRAPH_SPEC=0` turns them off;
cortiq 0.8.63 and earlier need `CMF_GRAPH_SPEC=1`), and the Neural Engine, a switch that is off by default.

**Drafts.** The draft head proposes tokens and one pass over the weights checks them, so a pass
gives more than one token. MacBook Air M4, greedy, 220 tokens, the same text with drafts and without:

| answer | without drafts, tok/s | with drafts, tok/s |
|---|---:|---:|
| an essay | 6.4 | **10.1** |
| an explanation in Russian | 6.4 | **10.7** |
| a Rust function with tests | 6.4 | **12.1** |
| quotes from the prompt | 6.4 | **15.0** |
| an edit of the prompt's code | 6.4 | **20.5** |

After a prompt of 3 600 tokens: 6.0 → 8.3 tok/s. Three things give it. A check of two or three rows runs on a batched
matvec that reads the weights as fast as one row does, 95.7 and 82.4 GB/s against 60 to 67 for the GEMM, and its
logits equal the plain path's to four decimal places. The chain's depth follows how often each of its drafts holds:
two drafts on most text, where a fixed seven gave an essay nothing. Where an answer repeats a stretch of the prompt or
of itself, the tokens that followed that stretch continue the chain up to seven drafts (`CMF_SPEC_LOOKUP=0` turns this
off). Past the seal they pay too: OrcaCyber-Nano-1.0 (a Qwen3.8-27B derivative, the same shapes), 16 000 tokens read
with the Neural Engine, decodes at 8.2 tok/s with drafts against a plain token's 5.8. That needs the Neural Engine's
surfaces released once the prompt is read: kept, they pushed the weight map out of a 24 GB Mac and decode fell to 6.4.

**The Neural Engine**, `CMF_ANE=1`. It reads a prompt's chunks beside the GPU: every layer's FFN, a GDN mixer's `z`
and an attention layer's `q`. First token at 3 600 tokens 73.9 → 28.3 s, the same text; at 10 000 tokens with
`--o1-spill` 217.6 → 113.5 s with a peak footprint of 3.4 GB. Decode stays on the GPU.

`scripts/dory/q27_spec_decode.sh` runs the table; `JOURNAL_Q27_MAC_DECODE_2026-11-06.md` and
`JOURNAL_Q27_ANE_2026-11-05.md` keep the logs.

## Building a turbo file

```bash
python3 scripts/dory/router/q27_feat.py cortiq qwen38-27b-q4tp.cmf tokenizer.json wiki_test.txt keep27.bin
cortiq far-turbo qwen38-27b-q4tp.cmf qwen38-27b-turbo.cmf --exact-weights keep27.bin
```

`scripts/dory/router/keep27.bin` holds the fit for Qwen3.8-27B. `--o1 m,w,sink`, `--seal` and `--exact-rows` set
the field; the window, sinks and exact rows have to fit 2052 keys. Other models with full-attention layers take the
same command with a fit of their own.

Muse Glimmer 1.5 30B needs no weights: the engine holds a fit for it, and `far-turbo` takes that one when
`--exact-weights` is absent.

```bash
cortiq far-turbo muse-glimmer-1.5-30b-q4tp.cmf muse-glimmer-1.5-30b-q4tp-turbo.cmf
```

The file then gets the header alone and no tensor, so the DFlash drafter of the plain file serves it too (a copy or a link
named after the turbo file). The header is for CUDA alone, where 4096 exact rows fit (`--exact-rows-cuda`)
and a quarter of the text more (2048 to 24576 rows) around the places the question looks at: with the 248 the other
backends hold, this fit found two planted facts of eight. On Vulkan, DX12, Metal and the processor, and in cortiq
before 0.9.79, the file runs as the plain one it holds. A prompt goes over to the far field from 32 768 tokens (`--seal`); a
shorter one an A100 answers faster exactly.

`scripts/dory/q27_final.sh` and `q27_quality.sh` run the tables above, `q27_figures.py` draws the figures, and
`JOURNAL_Q27_TURBO_2026-11-05.md` keeps the log of what was tried.

## What stays out

- The far field runs on Vulkan, DX12, Metal (`gpu_metal/o1c.rs`) and CUDA ([docs/CUDA.md](CUDA.md#turbo-on-a-16-gb-card): on a
  16 GB card the whole run stays at 15.0 GB, a 64 000-token prompt included). On the CPU the file runs as the standard one. It
  was measured on NVIDIA cards and an M4.
- Past the seal the text is approximate: what lies far back fades, apart from the rows kept exact. The fit saw planted
  facts, and other kinds of important text were not tested.
- Rows that arrive after a prompt ends stay in the window or go to the far field. A turn that diverges from a sealed
  conversation reads the whole prompt again.
- On Vulkan, drafts need greedy decoding without penalties.
- A generation that starts below the seal stays exact, and its memory grows with every token.

## License

Weights: [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). The far field is a subject of U.S. patent
application No. 19/738,763; see [PATENTS.md](../PATENTS.md).
