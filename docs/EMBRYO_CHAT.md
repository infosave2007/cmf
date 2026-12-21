# Embryo chat model: how it is assembled

A sealed Embryo genome, knowledge records next to it, and a resonance router that picks the record. All steps are scripted in `scripts/embryo/`.

## Training (GPU)

```bash
# brief answers: every assistant turn cut to its first sentences, T256
uv run --with pyarrow python scripts/embryo/build_brief_mix.py --smol ... --oasst ... --q27 ... --ru ... --out mix.messages.jsonl
cortiq-embryo sft-prepare --input mix.messages.jsonl --tokenizer tok.json --format messages --group-field group --open-truncated --seq 256 \
  --train-out train.sft --dev-out dev.sft --final-out final.sft --manifest-out manifest.json
# one trainer at a time on a 24 GB Mac; 3/5 chat records + 2/5 raw windows, the base keeps learning
cortiq-embryo sft --ckpt in.ckpt --shard train.sft --val dev.sft --replay raw.u16 --raw-val rawval.u16 --out out.ckpt \
  --batch 40 --seq 256 --steps N --lr 3e-5 --dropless --allow-extended --sampler-skip S --replay-fifths 2 --skip-eval-before
```

Chat training wears out long-range recall. Healing brings it back without touching the rest of the network: only the anchors train, on raw windows with retrieval tasks, and every other tensor and all routing descriptors stay byte-identical.

```bash
cortiq-embryo birth --resume out.ckpt --train-only layers.3.attn,layers.7.attn --carry --carry-reset-every 16 --carry-eot 32760 --dropless \
  --retrieval-rate 3 --retrieval-dists 128,2048 --retrieval-pairs 4 --shard en.u16:0.6 ru.u16:0.2 code.u16:0.12 math.u16:0.08 \
  --val rawval.u16 --batch 8 --seq 1024 --steps M --lr 5e-5 --lr-restart --out healed.ckpt
```

## Assembly

`scripts/embryo/assemble_chat.sh <ckpt> <dir>` exports the sealed genome (`DTYPE`, q8_2f in the release) with the chat template and file sampling defaults (`--chat`, `--sampling`), builds the lookup records, computes φ on the GPU and fits the router. `scripts/embryo/eval_chat.sh <dir>` runs the gates.

## The router

`router.phi.pool = key_span`. The engine finds the table key in the message and pools the hidden states after the φ layer: φ = unit(unit(mean over the key tokens) + α·unit(mean over the rest of the message)). Every record is an isolated subspace (mean + top-k principal directions); the request goes to the record with the smallest reconstruction error if it beats the backbone subspace by the margin. Only records whose table holds the key are candidates, and a message without a key runs the backbone with no φ forward.

A message that names no key and is no follow-up is decided on the whole-message φ between two topologies (`router.keyless`): questions for a specific fact and ordinary chat. A question for a fact goes to the `dontknow` record with an honest answer, since the network has no facts of its own; talk, tasks and advice go to the network. A `--keyless` record answers with the card of its first entry.

A message without a key after a turn that named one (a follow-up) is decided on φ = unit(unit(key tokens of the earlier turn) + `followup_alpha`·unit(the message)) at `followup_margin`, on isolated topologies of its own (`router.followup`): follow-up questions about the record against unrelated messages with the same key in front of them. The first-turn topologies never saw this form: plain follow-ups passed 1–2 % of the time. For cards with fields only.

```bash
cortiq-embryo phi-pool --ckpt c.ckpt --cmf m.cmf --prompts skill.jsonl --layer 5 --alpha 0.5 --out s     # GPU batches
cortiq-embryo phi-pool --ckpt c.ckpt --cmf m.cmf --prompts general.jsonl --layer 5 --alpha 0.5 --out g
cortiq route-fit m.cmf --id herbs --skill-prompts s.prompts.jsonl --general-prompts g.prompts.jsonl --skill-phi s.phi.f32 --general-phi g.phi.f32 \
  --phi-layer 5 --rank 16 --max 0 --key-alpha 0.5 --margin 0.01 --target-fpr 0.001
# follow-ups: f32 rows of unit(unit(key) + 4·unit(message)), scripts/embryo/mk_followup.py
cortiq route-fit-followup m.cmf --skill-phi herbs=fu-herbs.f32 --general-phi fu-general.f32 --rank 32 --alpha 4 --margin 0
# keyless: whole-message φ (phi-pool --whole-message) of the two classes, scripts/embryo/mk_keyless.py
cortiq route-fit-keyless m.cmf --record dontknow --fact-phi kl-fact.phi.f32 --chat-phi kl-chat.phi.f32 --rank 32 --margin -0.06
```

The general set must hold prompts that name table keys in ordinary speech, capped per key: otherwise one frequent word fills the backbone subspace.

## Ready answers in any wording

`cortiq lookup-topics` adds answers that need no key: who the model is, who made it, what it can do. Each topic and language is one keyless record with its own topology, fitted on example questions. The message goes to the class with the smallest reconstruction error, and the record answers with its card word for word.

```bash
cortiq lookup-topics base.cmf --cards cards.json --prompts rows.jsonl --prefix about --out trial.cmf
cortiq route-eval trial.cmf --prompts-jsonl general.jsonl --expect backbone --include-quarantine --json > gate.json
cortiq lookup-topics base.cmf --cards cards.json --prompts rows.jsonl --prefix about --gate gate.json --out model.cmf
```

`cards.json` is `{"who": {"en": "I am …", "ru": "Я …"}}`. A row is `{"prompt": "who are you", "lang": "en", "topic": "who"}`, with `"system"` for a message behind a system turn. A topic without a card is the contrast: messages that only look alike (`who invented the telephone`) and stay with the network. Give messages to another role (`You are a pirate called Jack.`) a topic of their own, or the answers speak over that role.

Behind a system text, name that topic: `--roles role`. The question alone then picks the answer, and no answer is given when the whole request is nearest to the role class. Messages behind an ordinary system text (`Answer briefly.`) also need a topic without a card. Without this the system text, which is longer, decides instead of the question.

What the examples need: one language per phrase, and forms people really type (no punctuation, a greeting before the question). The first build waits in quarantine; a passed gate of the same build opens the records. An exchange answered this way is not shown to the network later.

## What a request to a skill asks for

A skill that calls functions can carry the kinds of its requests: show, add, done, talk and so on. Each kind is one isolated topology in the CMF, fitted on example phrases; no words are listed anywhere and nothing is trained.

```bash
cortiq request-kinds base.cmf --skill hermes --phrases phrases.jsonl --grants add,done,drop,edit,file,yes --rank 64 --target 0.01 --admit 0.064 --out trial.cmf
cortiq request-kind trial.cmf --skill hermes --messages messages.jsonl     # reads each message offline
cortiq serve trial.cmf --request-kinds                                     # off by default
```

A phrase is `{"prompt": "Cross the milk off", "kind": "done"}`. With `"fit_only": true` it helps to fit but is not measured: use this for phrases made by a program. Give every kind the same tasks and names, or the topic decides instead of the request.

With the option on, an answer of the skill carries `x_cortiq_route.request`: `{kind, grants, nearest, errors}`. `kind` is null when two kinds are too close. `grants` is true only for a change that is clear. It is a reading, not a permission: the program that writes must check the operation, the object and the version itself, and ask the person when in doubt.

`--admit` is the skill's own limit: a request farther from the skill is decided as if the skill were not in the file.

## File defaults for a small model

`sampling.loop_stop = 1`: the answer stops when its tail repeats itself (finish reason `loop`), and the returned text says the block once. `sampling.history_turns = 1`: the network sees only the last user turn, because a small model copies its earlier answers. The lookup records keep their conversation memory either way.

## Runtime

`cortiq run` and `cortiq serve` put an Embryo file on the resident GPU graph (`CMF_GPU=wgpu`, `CMF_EMBRYO_RESIDENT=1`, wgpu over Metal on a Mac) unless you chose a backend. `CMF_GPU=0` runs the CPU path; the greedy text is the same. An Embryo file keeps float activations on the CPU, because its router is fitted on the exact φ and the 8-bit activations of the other q8 models move φ by 4e-3 (`CMF_SDOT=1` turns them on: a 5× faster prefill, a different text). Both paths stay within 3e-5 of exact arithmetic.

On an NVIDIA card `CMF_GPU=cuda CMF_EMBRYO_RESIDENT=1` runs the resident graph on CUDA (an FFN intermediate of up to 2048, where wgpu takes 1024). The prompt goes in chunks of up to 32 positions there, also when it continues a cached conversation; the anchors of a chunk are one launch a kernel until the ring wraps. The chunks give the bits of the per-position walk (`CMF_EMBRYO_CHUNK=0`).

The C ABI (`crates/cortiq-ffi`, what the mobile app builds on) routes a chat turn with the same engine calls, and `cortiq_last_route` names the record that answered. φ stays on the CPU there whatever `cortiq_set_gpu` says: on a Xiaomi 12 Lite the per-op GPU path took 235 s to arbitrate its first walk, the CPU takes about 100 ms a question.

The matrices stay on the device in the form they have in the file, f16 or q8_2f (`gpu_wgpu/embryo_wide.wgsl` with `embryo_wide_f16.wgsl` or `embryo_wide_q8.wgsl`). A token is about 80 dispatches and a boundary between two costs more than most kernels (8 µs on an M4, 5 µs on an RTX 2000 Ada), and a GPU only fills up with many short threads. So a thread walks at most 128 values of a row and the next norm stage adds up the partial sums; the column field of a q8_2f matrix goes into its input vector once, in the stage that makes the vector, and the codes unpack as integers; an anchor rotates its query and keys by the absolute position, so the ring holds rotated keys and a score is a plain dot product; the value sum goes by blocks over the keys above e^-16 of the largest weight; the delta rule and its norm share one workgroup per head. The head reads only the clusters above a log probability of −9.21 (`CMF_EMBRYO_HEAD_GATE`; `-1e30` reads every row, and the rows of a skipped cluster come back as −1e30). `CMF_EMBRYO_WIDE=0` runs the f32 path.

`CMF_EMBRYO_RING` sets how the resident Metal graph keeps the anchor rings, read when the file loads: `f32` (the default), `f16`, `q8` (8-bit codes, one scale a row) or `q8k_q4v` (q8 keys, 4-bit values with one scale per 32). A ring of Embryo-340M (2 KV heads × 2048 positions × 128) takes 4.2 MB in f32, 2.1 MB in f16, 1.08 MB in q8 and 0.87 MB in q8k_q4v, so the fixed state of a sequence is 20.1, 11.8, 7.7 or 6.8 MB. Over 33 000 tokens of English docs an Embryo-340M checkpoint goes from a perplexity of 32.971 to 32.972 (f16), 32.984 (q8) and 32.985 (q8k_q4v). Decode does not change: 206–229 tok/s on an M4 at 2k, 16k and 32k tokens in every mode (medians of 5 interleaved runs), because a token reads 680 MB of matrices and 17 MB of rings. A key is rounded the way the graph stores it, rotated by its position. The CPU path rounds every row it inserts to the same values (its ring stays f32 in memory), so `CMF_GPU=0` gives the device's logits within 1e-5. The CUDA and wgpu graphs keep f32 rings.

## Built-in tools

With `builtin_tools: true` in a `/v1/completions` request, `cortiq serve` runs three tools itself when the model calls them; `cortiq tool <name> --args '{…}' [--input FILE]` runs one by hand (`--batch`: one call a line on stdin).

- `calc`: exact arithmetic over rationals.
- `table`: counts, sums and lookups over the last command output read as a table.
- `help`: with `command`, the command's usage lines and the options whose descriptions have the words of `find` (its man page, else `--help`). Without `command` it looks a command up by what the task needs: `find` is the task in a few words, and the eight commands whose help answers it best come back. The search weighs the name and its one-line description most, then the start of DESCRIPTION, then the whole page with its options (BM25F). On the 95 tasks of set R-help the task's own sentence puts the command in the first three for 63 (the NAME line alone: 34); the weights were chosen on 777 tldr examples of other commands (60 % in the first three).

The index of a search is the one the call gives (`--input`: a help corpus, one JSON object a line `{"name", "man", "help"}`, or lines as `man -k` prints them), else the file `CMF_HELP_INDEX` names, else this machine's man pages of the command sections (read once a process, in parallel; nothing runs but `man`). `CMF_BUILTIN_HELP=0` leaves `help` calls to the client, for a server on another machine than the one the commands run on.
