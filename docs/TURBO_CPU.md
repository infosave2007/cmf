# Turbo files on the CPU: a conversation in a fixed amount of memory

*Languages: **English** · [Русский](TURBO_CPU.ru.md) · [中文](TURBO_CPU.zh.md)*

A language model's K/V grows with every token, and on a small server it outgrows the model itself: a 7 000-token
prompt of SmolLM2-1.7B takes 2.7 GB of it. A file with the `o1_host` header keeps a fixed number of rows per layer on
the CPU instead, from the first token to the last. On a GPU the same file runs with the whole K/V.

The files: [SLM4ALL-v1](https://huggingface.co/infosave/SLM4ALL-v1-Turbo-cmf) (135M),
[SmolLM2-360M-Instruct](https://huggingface.co/infosave/SmolLM2-360M-Instruct-Turbo-cmf),
[SmolLM2-1.7B-Instruct](https://huggingface.co/infosave/SmolLM2-1.7B-Instruct-Turbo-cmf); speeds and memory are on
their pages.

## Run

```bash
cargo install cortiq-cli
CMF_GPU=0 cortiq run SmolLM2-1.7B-Instruct-Turbo-q4tp.cmf --prompt-file report.txt --greedy
CMF_GPU=0 cortiq serve SmolLM2-1.7B-Instruct-Turbo-q4tp.cmf --port 8080 --host 127.0.0.1
```

| variable | meaning |
|---|---|
| `CMF_O1_HOST=window,sinks,shared,own` | other sizes for this run, on any dense Llama-type file too (without shared rows, unless the file has their weights) |
| `CMF_O1_HOST=0` | the whole K/V |

## What a layer keeps

| rows | number | chosen by |
|---|---:|---|
| sinks | 4 | the first rows of the conversation |
| window | 512 | the newest rows |
| shared | 256 | a score of each row as it leaves the window, the same rows in every layer |
| own | 512 | the attention each K/V head paid to a row long after it was read |

- Nothing is sealed and no landmarks stand in for what is dropped: every row that is kept is exact. A short
  conversation, up to the 1 284 rows, is the plain model.
- **Shared rows** hold facts: a number, a code, a password. Their score is a linear fit of two numbers per layer and
  K/V head, how far the row's key lies from the span of 32 landmark keys and the norm of its value, both as ranks in the
  text. A chosen row brings the 16 rows before it and 2 after, the words that say what the number is.
- **Own rows** are what a head came back to. A head's attention to a row counts once the row is half a window old; the
  running mean decides who stays.
- The prompt is read 512 rows at a time, and the rows are chosen after each chunk and every 64 rows of an answer, so the peak is the same for a prompt of 2 000
  tokens and of 8 000.
- Keys and values are stored in f16. The next turn of a chat reads only its new tokens.

## Build one

```bash
python3 scripts/dory/router/host_feat.py cortiq model.cmf tokenizer.json wiki.txt rows.bin    # numpy, tokenizers
cortiq far-turbo model.cmf model-turbo.cmf --o1 none --cpu-rows 512,4,256,512 --cpu-weights rows.bin
```

`host_feat.py` plants facts in Wikipedia text, reads each row's features through the engine and fits the score by ridge
regression; no gradient and no change of the weights. The fits of the three models are in `scripts/smollm2`. `--o1 none`
leaves a GPU with the whole K/V; `--o1 32,1800,4` gives it a far field, as in the
[Qwen3.8-27B Turbo file](QWEN38_TURBO.md). `cortiq ppl FILE --windows 4 --window-len 6000 --window-score-from 2000`
scores the kept rows beside the whole K/V.

## Limits

- What was dropped is gone: a name or a sentence in the middle of a long text that no head came back to cannot be
  quoted later. The fit saw numbers, codes and passwords; names are found less surely.
- Dense models with grouped or plain attention; no MoE, no recurrent layers.
