# Skills: a swarm of specialists in one file

*Languages: [Русский](SKILLS.ru.md) · [中文](SKILLS.zh.md)*

One `.cmf` file can carry a shared backbone plus any number of **skills** —
sets of replacement tensors grafted from real fine-tuned checkpoints. The
runtime reads a skill's tensors *in place of* the backbone's (never adds,
never assembles a second model), so switching specialists is free: same
mmap, same RAM, different weights at the same addresses. A prompt can be
routed to the right skill automatically — the file itself knows which of
its specialists fits, with no trained gate and no external router.

## Terms — the three words you need

- **Backbone (base model)** — an ordinary LLM converted to CMF
  (`cortiq convert`). It is the model's shared weights *without* skills;
  skills live in the same file next to it and replace some of its
  tensors when active.
- **Skill** — a set of replacement tensors ("in these layers take the
  specialist's FFN weights, everything else comes from the backbone")
  plus a ~4 KB routing descriptor that lets the file recognize "this
  prompt is mine".
- **Donor** — a *fine-tuned checkpoint of the very same backbone* (SFT
  or merged LoRA) a skill can be taken from ready-made. A donor is NOT
  a different model (a "coder", a "philosopher"): grafting from a
  continued-pretrain relative does not work, and that is measured below.

## Where a skill comes from: two paths

**Path 1 — a dataset, no donor: `cortiq skill bake`.** If all you have
is the backbone and domain text (a corpus, benchmark tasks), the engine
finds the relevant neurons itself. This is exactly the imatrix-style
"highlighting" intuition taken to its conclusion: run the corpus through
the model and watch which FFN neurons carry the task — except instead of
OR-ing the highlights the mask is *trained* (L1 regularization per
DTG-MA — USPTO application 19/452,464, [PATENTS.md](../PATENTS.md)), because the honest measurement shows untrained top-K
highlighting collapses quality (PPL 59 vs 11.9 — see below). The trained
mask drops noise neurons — the model first gets *better* on the domain —
then the last layers are polished against the exact teacher (FCD). No
second model is needed.

**Path 2 — a ready donor: `cortiq skill add`.** If someone already
fine-tuned your backbone (a text-to-SQL tune, a Russian SFT), no
training is needed at all: the "highlighting" was already done by the
donor's author — their fine-tune IS the training result. What remains is
extracting the changed part: each donor tensor is compared against the
backbone, tensors the tune never touched are dropped (`--min-delta`),
the changed ones are grafted into the file as a skill. Minutes on a
laptop, no GPU.

Both paths end the same way: the file gains a skill with an id, a name
and a routing descriptor; `skill list` shows it, `--quality` writes the
measured verdict into the registry.

### FAQ

**Is the backbone the weights including masks/skills?** No. The backbone
is the shared model weights. Skills and masks are separate directory
entries in the same file; when a skill is active the runtime reads its
tensors instead of the backbone's.

**How do you extract just the relevant weights from a donor without
training?** The training already happened — inside the donor. We do not
search for "skill neurons" in it; we take the *difference*: the tensors
the fine-tune changed (a reference decoder measures relative delta
against the backbone), and store only those. The threshold is
`--min-delta`.

**And if there is no donor?** Then path 1: dataset → `skill bake` →
trained mask + polish. That is precisely the "ran 50 benchmark tasks —
got an swe-skill" scenario: `--files` takes your texts, the engine does
the rest (a real step-by-step run log is below).

**Can skills be shared between people?** Yes. A skill is a set of
directory entries inside a `.cmf`; you can hand over the whole file with
its swarm, and moving a single skill between files of the same backbone
is a catalog operation (no weight recomputation). A skill-hub is exactly
where this design points.

Everything below is reproducible with three commands' worth of real
checkpoints from Hugging Face; the prompt and eval files live in
[`docs/skills-demo/`](skills-demo/). Measured on `cortiq` 0.3.4+ with
Qwen2.5-0.5B-Instruct (q8) as the backbone.

## The demo: one file, four personalities

```sh
# 1. A backbone
cortiq convert --model Qwen/Qwen2.5-0.5B-Instruct --quant q8 --output swarm.cmf

# 2. Three skills, grafted from real fine-tunes of that same base
cortiq skill add swarm.cmf --from vindows/qwen2.5-0.5b-text-to-sql-merged \
  --id sql --name "SQL assistant" --prompts docs/skills-demo/prompts-sql.txt

cortiq skill add swarm.cmf --from Vikhrmodels/Vikhr-Qwen-2.5-0.5b-Instruct \
  --id ru --name "Русский ассистент" --prompts docs/skills-demo/prompts-ru.txt \
  --quality docs/skills-demo/eval-ru.txt

cortiq skill add swarm.cmf --from ewre324/ewre324-Thinker-Qwen2.5-0.5B-Instruct-Reasoning \
  --id thinker --name "Step-by-step verifier" --prompts docs/skills-demo/prompts-think.txt
```

`skill list` shows what the file now carries:

```
3 skill(s):
  sql        SQL assistant            72 tensor(s), 314.3 MB, layers [0..23], routable
  ru         Русский ассистент        72 tensor(s), 314.3 MB, layers [0..23], routable
      quality: {"backbone":11.875,"overlaid":11.027,"metric":"ppl","file":"eval-ru.txt"}
  thinker    Step-by-step verifier    72 tensor(s), 314.3 MB, layers [0..23], routable
```

One 1.45 GB file instead of four separate 479 MB models (1.9 GB), one
mmap, and the switch between personalities costs nothing at load time —
skill tensors are ordinary directory entries the runtime points at
instead of the backbone's.

## What measurably improved

**Routing: 6/6 on prompts the router never saw.** The file routes fresh
prompts to the right specialist with a 3–5× error margin
(`E = ‖r−BBᵀr‖²/‖φ‖²`, lower is closer):

```
$ cortiq route swarm.cmf -p "Show me the SQL to find orders with no matching invoice."
  sql      E = 0.0016   ← winner
  thinker  E = 0.0073
  ru       E = 0.0112

$ cortiq route swarm.cmf -p "Расскажи, как приготовить сырники из творога."
  ru       E = 0.0050   ← winner
  thinker  E = 0.0168
  sql      E = 0.0204

$ cortiq route swarm.cmf -p "Verify step by step whether 91 is divisible by 7 and by 13."
  thinker  E = 0.0047   ← winner
  sql      E = 0.0165
  ru       E = 0.0190
```

**`ru`: −7.1% perplexity on Russian prose**, recorded in the file's own
registry at bake time (backbone 11.88 → overlaid 11.03 on a held-out
Russian text). Generation quality is visibly different — the backbone
produces circular list-points («Стоимость аренды обычно выше, чем
лизинг… Стоимость лизинга обычно ниже»), the skill writes coherent
structured prose.

**`thinker`: checks instead of asserting.** Ask *"Is 17077 a prime
number?"* — the backbone confidently invents a wrong factorization
(`17077 = 3 × 5699`, which is false: 17077 is prime); the skill starts a
systematic divisibility check. Same file, `--skill thinker`.

**`sql`: text-to-SQL structure.** The skill answers schema questions with
window functions and CTEs where the backbone writes flat joins.

A note on metrics, honestly: perplexity is the right gate for a skill
that shifts the *distribution* of a domain (like `ru` on Russian text).
For instruction-style SFT donors (`sql`, `thinker`) the win is in
*generation behavior*, not text likelihood — measure those with A/B
generations or task accuracy, and expect PPL on hand-written corpora to
be flat or even slightly worse. `--quality` records whatever you measure
into the registry; it never silently blesses a skill.

## Using the skills

```sh
cortiq run swarm.cmf -p "..."                      # routes automatically: the file picks its specialist
cortiq run swarm.cmf -p "..." --skill thinker      # pin one explicitly
cortiq run swarm.cmf -p "..." --skill none         # force the backbone
cortiq route swarm.cmf -p "..."                    # score all skills
cortiq explain swarm.cmf --prompt "..."            # routing + first-token distribution
cortiq run swarm.cmf -p "..." --blend auto         # soft superposition of the top-2
cortiq run swarm.cmf -p "..." --route-dynamic --trace   # per-token switching
```

`--blend auto` mixes the top-2 skills with softmax(−E/T) weights — a
Croatian math-check prompt lands between `ru` and `thinker` at ~50/50.
`--route-dynamic` switches the active skill *mid-stream* as the context
evolves; with `--trace` you watch it happen (a mixed Russian/SQL prompt
switched `thinker → sql` exactly as the generation entered the
`… WHERE o.id IS NULL` clause, then back to the backbone for the Russian
explanation). Switching thresholds are hysteresis-guarded; tune with
`CMF_ROUTE_EON` / `CMF_ROUTE_EOFF` (activation / abandonment E) if your
skills sit closer together than these defaults.

A real per-token trace with numbers (`--trace`, mixed prompt "Найди в
базе всех клиентов без заказов: напиши SQL-запрос и объясни его
по-русски", `CMF_ROUTE_EON=0.9 CMF_ROUTE_EOFF=1.0`):

```
  #  token        skill       E
  0  Вот          —           —       first tokens: router builds φ-EMA
  7  ,            —           0.857   E < EON(0.9) → switch on
  8  который      thinker     0.857   thinker active
 23  sql          thinker     0.662   E floor — the SQL block
 31  c            thinker     0.834   Russian explanation: E climbs…
 47  ет           thinker     0.865   …but E < EOFF(1.0) — hysteresis holds
```

Read the numbers as margins: between switch-on (0.857 vs the 0.9
threshold) and drop-out (0.865 vs 1.0) there is ~0.13 of slack — no
flapping. The defaults (EON 0.62 / EOFF 0.74) are conservative: this
swarm's E floor is 0.662, so an untuned file honestly stays on the
backbone. Raise the thresholds when your skills' φ statistics sit
further from live prompts than in this demo.

## Skills on an NVIDIA card (CUDA)

Every way of applying a skill above runs on the CUDA backend (`--features cuda`, `CMF_GPU=cuda`) without
handing the overlaid layers back to the host:

| | on the card |
|---|---|
| `--skill <id>` | the graphs read the skill's tensors in place of the backbone's, in the skill's own codec |
| `--blend` | the blend's f32 working tensors go to the card once as q8_2f int8 tiles |
| `--route-dynamic` | the graphs keep the router layer's row, so φ moves every token; a switch reads the context again under the new weights |

```sh
cortiq skill apply base.cmf code.skill.cmf --overlay -o base+code.cmf   # backbone and skill in one file
CMF_GPU=cuda cortiq bench base+code.cmf --skill code                     # speed with the skill
CMF_GPU=cuda cortiq serve base+code.cmf --skill code                     # every request runs the skill
```

`--overlay` writes the skill's tensors beside the base's as `skill.<id>.*`: without `--skill` the file is the
base, byte for byte in every base tensor; with it, the specialist. A physically defragmented skill (tensors of
another shape) cannot ride beside its base and is refused by name; apply it without `--overlay`.

### Baking on the card

`cortiq skill bake` runs on CUDA too (`CMF_GPU=cuda`). A Phase-A step of a Qwen3.5-class model is one resident
pass on the card: the ids go up, the per-row losses and the mask gradients come down. On an A40 a 0.8B step of
64 records × 128 tokens takes 0.2 s, a 4B step of 32 records 0.6 s (the Vulkan path with the GDN layers on the
host took 30–41 s for the 0.8B step).

What the method gave, measured on held-out data that never entered the bake (greedy answers through
`serve --skill` on the card):

| task | model | without the skill | with it |
|---|---|---:|---:|
| emotion of a short text, 6 labels, 2000 test texts | Qwen3.5-0.8B q4tp | 38.3 % | 64.1 % |
| same | Qwen3.5-4B q4tp | 55.7 % | 71.0 % |
| Cortiq-Coder answers, 40 test records | Qwen3.5-0.8B q4tp | answer PPL 2.728 | 2.685 |
| same | Qwen3.5-4B q4tp | answer PPL 1.908 | 1.867 |

These skills were baked with the older gradient (see below); on code the gain was small. The FCD correction
works on the last two layers with one or two steps; Adam's first step moves every weight by the learning
rate's full size, so keep it small (or use `--fcd-optim sgd` with the notebooks' 2e-4–5e-4): 3e-6 on the 0.8B (held-out answer-token accuracy 84.2 → 86.2 %; 1e-5 took it down to 73 %), 1e-6 on
the 4B (one step: 69.8 → 71.0 %; 3e-6 already hurt). The held-out PPL is not the label accuracy: 1500 mask steps
on the 4B lowered it 1.461 → 1.436 and took the accuracy from 69.8 to 68.5 %, so pick the mask by accuracy.

### The gradient through attention

`--through-attn` runs the mask gradient through every frozen attention branch, as autograd does in the
DTG-MA notebooks. Without it a later position (the answer) sends nothing back through what it read from an
earlier one (the prompt): the skill learns an answer's format, not what to copy into it. With a strong L1 most
gates end below 0.5 and still carry the function, so keep such a mask soft (`--tau 0.001`); the hard cut at
0.5 erased it. The patent-2 ODE task on Qwen3-0.6B (f16, 300 templated equations, greedy 32 tokens over a raw
prompt; 100 test equations with the training coefficients, 100 with coefficients never trained on):

| | training coefficients | new coefficients |
|---|---:|---:|
| the base model, chat template, 300 tokens | 61 % | 46 % |
| skill, hard mask at τ 0.5 | 3 % | 0 % |
| skill, soft mask | 49 % | 5 % |
| skill, soft mask, `--through-attn` | 84 % | 80 % |

On new coefficients the skill solves 80 of 80 equations of the four kinds whose coefficients vary in training,
and none of `y'' + k²y = 0`, which training showed with k = 1 only. Qwen3.5-0.8B (q8_2f, the skill served on an
RTX 3060 through its overlay) gets that one too:

| Qwen3.5-0.8B | training coefficients | new coefficients |
|---|---:|---:|
| the base model, chat template, 300 tokens | 66 % | 44 % |
| skill, soft mask, `--through-attn` | 84 % | 96 % |

On CUDA the resident step takes `--through-attn`: the 510-step bake runs in 67 s on Qwen3-0.6B and 183 s on
Qwen3.5-0.8B (RTX 3060), and the skill decodes at the base's speed. On a discrete Vulkan card (`CMF_GPU=1`) the
step is resident too: the same bake runs in 97 s and 127 s and reaches the same best held-out PPL.

```sh
cortiq skill bake model.cmf --files train.txt --held-files held.txt --held 16 --calib-chunks 127 --chunk 64 \
  --steps-a 510 --eval-every 34 --steps-b 0 --batch 4 --mask-init 2.0 --lr-a 0.1 --l1-init 0.56 --l1-step 0 \
  --tau 0.001 --through-attn --soft-fold --no-defrag --skip-runtime-gate --mask-name ode --output ode.cmf
```

### A skill on a mixture of experts

In Qwen4-35B-A3B the feed-forward part of a layer is 256 routed experts and a shared one, and a router picks a
few of them for every token. A skill there is one gain per neuron of every expert (512 neurons in each:
5 263 360 gains over the 40 layers, a 22 MB skill file). The router and every weight stay as they are; the bake
learns which neurons of which experts the task needs louder, quieter or closed. The step is resident on a CUDA
card that holds the file (`CMF_GPU=cuda`; an RTX PRO 6000 with 96 GB for the 8-bit one), the model's n-gram
table included:

```sh
export CMF_GPU=cuda CMF_BAKE_A_STRICT=0 CMF_BAKE_RES_BF16=1
cortiq skill bake qwen4-35b-a3b-q8_2f.cmf --files train.txt --held-files held.txt --held-tags held_tags.jsonl \
  --held 192 --calib-chunks 3000 --chunk 2048 --length-buckets --drop-oversize --batch 1 \
  --record-start $'<|im_start|>system\nReasoning effort is set to off.' \
  --answer-after '<think></think>' --answer-end '<|im_end|>' --checkpoint-accuracy \
  --steps-a 6000 --eval-every 500 --steps-b 0 --mask-init 4.0 --lr-a 0.02 --l1-init 0 --l1-step 0 \
  --tau 0.001 --through-attn --soft-fold --no-defrag --skip-runtime-gate --mask-name onec \
  --checkpoint-dir ckpt --output onec.skill.cmf
cortiq skill apply qwen4-35b-a3b-q8_2f.cmf onec.skill.cmf -o qwen4-35b-a3b-1c-q8_2f.cmf
```

Gains belong to the base they were baked on. Those of the 8-bit base give 93.8 % of whole answers on the `q4tp`
file and 57.6 % on the `q2tp` one, so the bake continues on each base from the 8-bit checkpoint (750 and 3 000
steps here), and the skill of that base is cut from its own checkpoint:

```sh
cortiq skill bake qwen4-35b-a3b-q4tp.cmf ... --steps-a 750 --eval-every 250 \
  --mask-from ckpt/phase-a-step-6000.json --checkpoint-dir ckpt-q4tp --output tmp.skill.cmf
cortiq skill export qwen4-35b-a3b-q4tp.cmf --base qwen4-35b-a3b-q4tp.cmf --id onec \
  --gains-from ckpt-q4tp/phase-a-step-750.json -o onec-q4tp.skill.cmf
cortiq skill apply qwen4-35b-a3b-q4tp.cmf onec-q4tp.skill.cmf -o qwen4-35b-a3b-1c-q4tp.cmf
```

`--mask-from` prints the loaded gains' score on this base as a `[loaded]` line before the first step.
`skill apply` folds an expert's gains without rounding its weights again: in a `q4tp` or `q2tp` file a neuron's
gain moves the scale ladder of its `up_proj` row and the weight codes stay byte for byte, in a `q8_2f` file it
goes into the column field of `down_proj`. The file then runs anywhere the base does, at the base's speed.

Measured with a skill of the 1C query language
([infosave/Qwen4-35B-A3B-1C-cmf](https://huggingface.co/infosave/Qwen4-35B-A3B-1C-cmf)): 192 held dialogs that
never entered the bake, an answer counted when every token of it is the model's first choice after the true
prefix, averaged over the task types; decode of `cortiq run` on the RTX PRO 6000, in brackets with the draft
head:

| file | whole answers, base | with the skill folded in | answer PPL | decode with the skill, tok/s |
|---|---:|---:|---:|---:|
| `q8_2f` | 27.62 % | 97.26 % | 3.67 → 1.01 | 127 (208) |
| `q4tp` | 28.81 % | 99.05 % | 3.79 → 1.01 | 197 (322) |
| `q2tp` | 19.05 % | 99.05 % | 4.59 → 1.02 | 195 (313) |

The MoE bake runs on CUDA only and has no FCD phase (`--steps-b` is ignored); `--mask-scope linear` is not built
for it. A file whose experts are stored transposed or in tubes (`hot-bake`) does not take a gains skill, and
`skill apply --overlay` refuses one by name: the gains live in the base's own tensors.

#### Long records

A record of the MoE bake can be a whole page: up to `CMF_BAKE_Q4_MAX_TOKENS` tokens (65 536), every token of it
in context, the answer span scored. Records that long are the usual case for code that is one file, such as a
three.js scene of 10–30 thousand tokens. The step keeps them on one card this way:

- **Experts in their file codes.** A layer's 257 experts stay on the card as the file stores them (`q8_2f` int8
  codes with their row and column scales, `q4tp` nibbles, `q2tp` crumbs with their group scales) and are decoded
  into one shared plane right before the layer uses them, bit for bit the values the host path reads. The 8-bit
  file's experts take 32 GB there instead of 65 GB as bf16.
- **The model's own sparse attention.** Past the index budget (2 048 tokens in Qwen4-35B-A3B) a full-attention
  layer reads the blocks its index picks for each token, chosen by the same kernels the runtime decodes with (ties
  go to the earlier block on the card and on the host), plus the tail of the last unfinished block. Scores and
  their gradient go through tiles of query rows, at most `CMF_BAKE_Q4_TILE_KB` of a score plane each.
- **Experts in bands.** The routed and shared experts run over `CMF_BAKE_Q4_BAND` tokens at a time; their gains'
  gradient adds up over the bands.
- **Layer inputs on the host.** When the per-layer saves of the backward pass would take more than
  `CMF_BAKE_Q4_SAVES_GB`, the step keeps only each layer's input, in pinned host memory, copied on a side stream
  while the next layer computes, and on the way back fetches the layer ahead and computes the layer again from
  it. A record that takes more memory than the card has is left out of the run with a line in the log.
- **Rows from the host on threads.** A record's token embeddings and n-gram table rows are read by
  `CMF_BAKE_Q4_GATHER_THREADS` threads at once, and the next record's table rows are asked from the disk while the
  card runs the current one. The table's rows are scattered over a ~25 GB mapping, so on a host whose page cache
  does not hold it, one reader costs ~4 ms a token: 70 s of an 87 s step at 18 thousand tokens.

Measured on an RTX PRO 6000 (96 GB) with the 8-bit base and the n-gram table's gains: a record of 32 582 tokens
takes 86.5 GB of the card at its peak and 34 s a step, one of 18 335 tokens 15.4 s; a held pass over 16 records
(288 thousand tokens) takes 86 s.

| knob | default | what it bounds |
|---|---:|---|
| `CMF_BAKE_Q4_MAX_TOKENS` | 65536 | the longest record a run takes |
| `CMF_BAKE_Q4_SAVES_GB` | 12 | per-layer saves on the card before layer inputs go to the host |
| `CMF_BAKE_Q4_BAND` | 8192 | tokens of one band of the experts |
| `CMF_BAKE_Q4_TILE_KB` | 524288 | one tile's attention score plane (512 MB) |
| `CMF_BAKE_Q4_GATHER_THREADS` | 32 | threads that read a record's embedding and n-gram rows |

A run over records of up to 32 768 tokens takes `--chunk 32768 --length-buckets --drop-oversize`: each record is
padded to its own length rounded up to 32 tokens, never cut. `CMF_BAKE_RES_PROF=1` prints where a step's time
goes (forward, attention, experts, the recompute, the backward) and how long the host took to gather the rows.

#### Gains on the n-gram table

Qwen4-35B-A3B adds an n-gram table to its hidden state in one layer: an embedding of the last tokens, projected by
`ple.key_proj` and `ple.value_proj`. Under `CMF_BAKE_Q4_PLE_GAINS=1` the bake also learns a gain for each channel
of that embedding (2 048 of them), next to the experts' gains, with the same mask rule and optimizer. A
checkpoint keeps them as `ple_logits` with their layer in `ple_layer`; `--mask-from` carries them to the next
base, `skill export --gains-from` and the bake's own output write them as gains of the two projections, and
`skill apply` folds them into those projections' column fields (both are `q8_2f` in every Qwen4 profile), the
weight codes left as they are. Without the variable a checkpoint's table gains are read and left out.

## Creating a skill: what actually matters

`cortiq skill add` grafts tensors from a **donor** checkpoint into the
backbone's container:

```sh
cortiq skill add <backbone.cmf> \
  --from <hf-repo-or-local-dir>   # donor, same architecture
  --id <id> [--name "..."]        # registry identity
  --layers all|A-B|i,j,k          # which layers (default all)
  --tensors ffn|attn|all          # which families (default ffn)
  --prompts file.txt              # 8+ example prompts → routing subspace
  --quality held-out.txt          # PPL gate, recorded in the registry
  --min-delta 0.02                # drop tensors the tune never touched
  --skill-quant vbit --mean-bits 6  # cheaper encoding for the overlay
  --output out.cmf                # default: rewrite in place
```

The donor's tensors are re-quantized with the backbone's own per-tensor
encoding, so a q8 backbone gets q8 skills; the graft is bit-faithful
(re-baking a skill from the backbone's *own* source checkpoint changes
PPL by exactly +0.0%).

**Pick donors that are fine-tunes of your backbone.** This is the one
rule that decides success. FFN tensors co-adapt with the attention
around them:

- **SFT / merged-LoRA on the same base — works.** All three demo donors
  are fine-tunes of Qwen2.5-0.5B-Instruct; their FFN grafts are coherent
  and behaviorally distinct.
- **Continued-pretrain relatives — do not work as partial grafts.** We
  measured it so you don't have to: grafting FFN (or even FFN+attention)
  from Qwen2.5-**Coder**-0.5B-Instruct — same shapes, same family, but a
  heavily continued-pretrained sibling — produced PPL 238 vs the
  backbone's 2.6. Its weights co-adapted with norms and embeddings the
  skill doesn't carry. If the donor diverged that far, you want a
  separate model file, not a skill.

**Routing prompts** (`--prompts`): 8 short prompts that *sound like the
skill's users*. The φ(x) statistics (mean + rank-2 PCA basis over the
mean-pooled hidden state at 2/3 depth) are fitted from them and stored in
the header — ~4 KB per skill, and the file routes itself from then on.
Skills that replace non-FFN tensors are excluded from *dynamic* routing
(static `--skill` still works) — the runtime warns when that happens.

## Resources: what you need, on what hardware

**Path 2 (`skill add`) is light.** No GPU at all:

| What | Cost |
|---|---|
| Donor download | one HF checkpoint (~1 GB bf16 for a 0.5B), cached in `~/.cache/cortiq/hf` |
| Time | minutes on a laptop: quantize the grafted tensors + rewrite the file |
| RAM | ~backbone size + one donor tensor (donor is mmap-streamed) |
| File growth | + the grafted tensors only: 314 MB per FFN-all-layers skill on a q8 0.5B (backbone stays byte-identical) |
| Runtime cost of a skill | zero when inactive; active skill = same speed as the backbone (identical shapes, identical kernels) |
| Routing cost | one prefill pass over the prompt up to the φ layer |

**Path 1 (`skill bake`) is CPU training.** The bake holds an f32 replica
of the model (4 bytes per parameter) plus optimizer state only for the
polished layers, so plain RAM sets the ceiling:

| Backbone | Bake RAM (estimate: 4 B/param + optimizer) | Time (M4, 240+120 steps) |
|---|---:|---:|
| 0.5B | ~3 GB | 8.8 min (measured) |
| 1–2B | ~6–10 GB | ~20–40 min |
| 4B | ~18 GB | ~1.5 h |
| 7–8B | ~35 GB | ~3 h |
| 27B | ~115 GB — a 128 GB+ Mac Studio, or the torch recipe on CUDA | overnight |

Corpus: 100–200 KB of domain text is enough (the real run above used 82
chunks of 256 tokens). For a "benchmark skill", collect the task
statements and reference solutions into text files and pass them to
`--files`.

## One command, no Python: `cortiq skill bake`

The whole DTG-MA recipe runs natively — mask training, FCD polish and
the defrag bake in a single command on the CPU (the training GEMMs ride
the same Accelerate path as prefill; attention is frozen, so the
backward walks only the FFN chain):

```sh
cortiq skill bake backbone.cmf \
  --files docs/CMF_V2_SPEC.ru.md README.ru.md docs/COMPARISON.ru.md \
  --output rutech-specialist.cmf
```

A real run, step by step — Qwen2.5-0.5B-Instruct (q8) on this
repository's own Russian docs, Apple M4, **8.8 minutes end to end**:

```
bake: 70 calib + 12 held chunks of 256 tokens | FCD last 4 layer(s)
baseline (full): 24.157
  [A] step  30: L1=0.015 pruned= 0% hard-PPL=23.648 (bottom 23.648@0%)
  [A] step  60: L1=0.020 pruned= 2% hard-PPL=21.110 (bottom 21.110@2%)   <- the denoising bottom
  [A] step  90: L1=0.025 pruned= 6% hard-PPL=22.778 (bottom 21.110@2%)
  [A] step 120: L1=0.030 pruned=10% hard-PPL=25.610 (bottom 21.110@2%)
  [A] step 180: L1=0.040 pruned=16% hard-PPL=49.659 (bottom 21.110@2%)   <- past the bottom quality collapses
[A] 314s: masked-PPL 21.110                                              <- the bottom checkpoint is restored
  [B] step  30: held-PPL 18.304
  [B] step  60: held-PPL 17.840
  [B] step  90: held-PPL 17.474
  [B] step 120: held-PPL 17.423                                          <- FCD keeps digging
=== bake: baseline 24.157 | mask 21.110 | mask+FCD 17.423 | pruned 2% -> SPECIALIST <= baseline
runtime gate (held-out, real engine): backbone 24.173 -> specialist 19.039 (-21.2%)
```

Three verdicts worth reading twice:

- The training replica and the real engine agree (baseline 24.157 vs
  24.173) — what the bake optimizes is what the runtime serves. The gap
  between 17.4 (the f32 replica) and 19.0 (the written file) is the q8
  re-quantization of the trained FFN — measured, not hidden.
- **Generalization**: on a Russian tech document that was never in the
  corpus (`PERFORMANCE_ROADMAP.ru.md`) the specialist scores 22.56 vs
  the backbone's 25.62 — **−12.0% on unseen text**.
- The denoising bottom landed at 2% here (backbone PPL 24 — not that
  weak on this domain), so the size win is small (479 → 472 MB); the
  quality win is the story. On a weak domain (backbone PPL 70) the same
  recipe prunes 11% and cuts PPL by a quarter — see the next section.

## Smaller than the original — and better: the DTG-MA bake

The strongest form of a skill doesn't ride next to the backbone — it
*replaces* it for one domain. The DTG-MA recipe (USPTO application
19/452,464 — legal context in [PATENTS.md](../PATENTS.md)) trains an
L1-regularized mask over the FFN neurons on your task corpus, rides the
*denoising bottom* (pruning noise neurons first IMPROVES the model
before it starts to hurt), polishes the last layers against the exact
teacher (FCD), and then `--defrag` bakes a standalone file where pruned
neurons are physically absent — neither stored nor computed
(claims 9/10 of application 19/452,464):

```sh
# native, one command (see the previous section):
cortiq skill bake backbone.cmf --files corpus1.txt corpus2.txt --output specialist.cmf

# or the original torch recipe (identical phases; useful on CUDA boxes):
python3 converter/make_skill_l1fcd.py --model <hf_snapshot_dir>   --id ru --files corpus1.txt corpus2.txt --out skill-ru
cortiq convert --model <hf_snapshot_dir> --defrag skill-ru   --quant q8_2f --output ru-specialist.cmf
```

Measured end-to-end through this repository's runtime on Qwen3.5-0.8B,
scored on a held-out Russian technical document the recipe never
trained on:

| | size | PPL (ru tech, held-out) | decode |
|---|---:|---:|---:|
| original checkpoint (bf16) | 1.6 GB | — | — |
| CMF q8_2f baseline | 733 MB | 13.97 | 86.0 tok/s |
| **ru-specialist (mask 11% + FCD, defragged)** | **705 MB** | **11.92 (−14.7%)** | **89.7 tok/s** |

Smaller than the original LLM by 2.3×, better on the domain, and faster
— from one bake. The recipe's own report on its in-domain held-out went
further still: masked bottom 70.5 → 54.2 PPL at 11% pruning, −38.7%
after FCD, −19.4% on an independent unseen tech corpus.

Two honest rules the measurements taught:

- **The bake shines where the backbone is weak.** Russian tech text
  (backbone PPL 70) responded with the full effect; the same recipe on
  a domain the backbone already handles well (code, PPL 8.7) made
  things *worse*. Check your backbone's PPL on the domain first.
- **The denoising bottom is real and narrow.** The mask's held-out PPL
  during training: 67.9 at 0% pruned → **54.2 at 11% (the bottom)** →
  77.1 at 18%. The recipe stops at the bottom automatically; don't push
  past it for size.

`cortiq skill add --sparse <keep>` offers a quick *training-free*
approximation of the mask (per-layer top-K by task activation mass) —
useful for probing, but measured honestly: with an 8-prompt calibration
it collapsed at keep 0.5 (PPL 59 vs 11.9). The trained mask is the real
method; the flag is a scout.

## Shrinking a skill on disk

A skill should cost what the fine-tune actually changed — untouched
neurons are not worth bytes. Two flags control that, both measured, both
gated by `--quality`:

**`--min-delta <x>` — don't store what the tune never touched.** Every
candidate tensor is compared against the backbone through the reference
decoder; tensors whose relative change is below the threshold are
dropped — the runtime reads the backbone entry there, which is exactly
what the donor holds anyway. The gate prints the full delta
distribution, so you see before you cut:

```
# the ru donor, measured:
delta gate ≥ 0.0000001: kept 72 / dropped 0 unchanged tensor(s) (−0.0 MB);
rel-delta min 0.0980 / median 0.2196 / max 0.3724
```

Calibrate the threshold against your backbone's *quantization noise
floor*: bake a self-graft (`--from` = the backbone's own source
checkpoint) with `--min-delta 0.0000001` and read the printed median —
that is pure quant error (measured median 0.92% for our q8 backbone; a
self-graft with `--min-delta 0.02` correctly drops all 72 tensors and
refuses to bake). Deltas at that level are noise, not signal. Our three
demo donors all sit above it everywhere (sql 0.9–2.6%, thinker
1.8–3.5%, ru 9.8–37%), so the gate rightly kept them whole — it pays
when the tune is localized (a LoRA merged into a few projections, a
tune that only touched deep layers), and it never lies: it measures
first.

**`--skill-quant <enc> [--mean-bits N]` — a cheaper encoding for the
overlay.** Per-tensor dtypes are native to CMF (spec §3), so a skill may
live in fewer bits than the backbone. Measured on the `ru` skill over
the q8 backbone (held-out Russian prose, backbone PPL 11.88):

| encoding | size | skill PPL | verdict |
|---|---:|---:|---|
| q8 (same as backbone) | 314 MB | 11.03 (−7.1%) | full quality |
| `--skill-quant vbit --mean-bits 6` | 257 MB (−18%) | 11.19 (−5.8%) | keeps most of the win |
| `--skill-quant vbit` (4.25 bits) | 184 MB (−41%) | 12.17 (+2.5%) | **worse than backbone** |
| `--skill-quant q4` | 176 MB (−44%) | 12.20 (+2.7%) | **worse than backbone** |

The lesson is the same one quantization always teaches, one level down:
the *fine-tune's signal* has to survive the extra noise. A 0.5B's SFT
delta (here 10–37% relative) survives ~6 bits and drowns at 4. Always
re-measure with `--quality` after shrinking — the number lands in the
registry either way, so the file carries its own verdict.

You can also restrict layers by hand (`--layers 12-23` halves the size);
same rule — measure whether the behavior you care about survives.

## A skill's passport — what to ship alongside

The registry already carries almost everything needed for honest
exchange; if you publish a skill (or prepare for a future skill-hub),
the minimal passport is:

| Field | Source | Why |
|---|---|---|
| `id`, `name` | `skill add --id/--name` | registry identity |
| provenance | donor repo+revision, or the bake corpus file list | reproducibility |
| donor license | the HF checkpoint's card | the right to redistribute delta weights |
| `quality` | `--quality held-out.txt` — written into the registry | the measured verdict: backbone → overlaid, on what |
| `--min-delta` threshold | the bake command | how many tensors were dropped as quant noise |
| encoding | `--skill-quant`/`--mean-bits` | readers see whether the signal survived compression |
| routing prompts | `--prompts file.txt` | the φ descriptor: how the file recognizes its prompts |

Everything except the license and provenance travels inside the file
(`skill list` shows it); state those two in the description next to it.
Moving a skill between files of the same backbone is a catalog
operation — no weight recomputation.

## A task over a frozen core (Embryo)

A DTG-MA bake replaces a few FFNs. A task goes further: it retrains every projection a token passes through, yet the
base loses nothing, because the router sends the task only the requests that need it and runs everything else on the
genome itself.

```bash
# 1. the task, trained from the genome's own checkpoint with the core frozen
cortiq-embryo sft --ckpt genome.ckpt --shard task-train.sft --val task-dev.sft \
  --train-only @proj --steps N --lr LR --out task.ckpt
# 2. packed over the genome: a proj_replace record + router v2 that reads the system turn
cortiq-embryo skill-bake --ckpt genome.ckpt --base genome.cmf --task-ckpt task.ckpt --id tools \
  --sft-train task-train.sft --sft-dev task-dev.sft --sft-final task-final.sft --sft-manifest task.manifest.json \
  --phi-prompts tools.prompts.jsonl --general-prompts general.prompts.jsonl \
  --phi-system-max 512 --phi-layer 7 --layers 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 --out routed.cmf
# 3. the gate: prompts the task must not take stay on the backbone; then the record goes live
cortiq route-eval routed.cmf --prompts-jsonl general.jsonl --expect backbone --include-quarantine --json > gate.json
cortiq skill-gate routed.cmf --id tools --gate gate.json --status active
cortiq serve routed.cmf --port 8000
```

- `@proj` is what a `proj_replace` record may carry: the GDN in/out projections, attention q/k/v/o, the shared FFN and
  the experts. Embeddings, norms, the convolution, the decay parameters and the head stay bit-identical; the trainer
  checks them before every save, and `skill-bake` refuses a checkpoint whose core moved.
- The file's backbone is the genome byte for byte, so its perplexity, knowledge and instruction following are the
  genome's. The record is the changed tensors in the genome's encoding: on a `q8_2f` genome the task's lane is its
  own `q8_2f` export byte for byte.
- The router reads the system turn (`--phi-system-max`): the tool list a client puts there decides the request.
  Class prompts and `route-eval` rows carry `"system"` for that. `serve` routes chat and completions requests. A system
  text longer than the limit is read from its `<tools>` block on, so an agent's own long text does not hide the list.
- Records for an agent: `sft-prepare --format messages --seq 4608` for Hermes Agent (its system turn is 3500–4100
  tokens). A record whose system turn does not fit is dropped and counted. The role `assistant_context` shows an
  earlier reply, a wrong call among them, and does not teach it.
- Long records with short answers: `--replay-fifths 1 --replay-targets 256`. The loss is the mean over all targets of a
  batch, and a window of plain text 4608 tokens long would outweigh four answers of some thirty tokens each.
- The same skill after more training: `replace_skill` (an example of `cortiq-core`) puts the new record in the place of the
  old one; the genome, the router and the other skills stay byte-identical.
- The record is written in quarantine. `skill-gate --status active` with a measured `route-eval` summary puts it live;
  then `serve` needs no flag.

Measured on Embryo-340M: the published alpha plus a "tools" task, on the card's harness (IFEval with Google's checker,
BFCL v4, Set R), RTX 3060. Every IFEval prompt and every Set R request stayed on the backbone; their texts are
alpha's byte for byte.

| Embryo-340M, card harness | alpha | alpha + task, routed |
|---|---|---|
| IFEval strict, prompt / instruction | 25.32 / 36.45 | 25.32 / 36.45 |
| BFCL v4 micro | 33.67 | 35.05 |
| BFCL live simple | 23.64 | 26.36 |
| BFCL irrelevance | 35.83 | 43.33 |
| BFCL simple Python | 51.50 | 51.50 |
| BFCL multiple | 30.5 | 32.5 |
| BFCL parallel | 11.5 | 6.0 |
| Set R, 362 agent tasks | 139 | 139 |
| Perplexity | 21.94 | 21.94 |

Speed: on the CUDA and Metal resident graph φ runs in the graph, stopped after its layer (`CMF_EMBRYO_PROBE=0`: the
host walk). On CUDA the chunk prefill runs the routed experts as GEMMs (`CMF_EMBRYO_CUDA_MOE_GEMM=0`) and the GDN
recurrence one warp per four value columns (`CMF_EMBRYO_CUDA_GDN_WARP=0`). Where the graph does not take φ (CPU, wgpu),
φ runs through the batched prefill (`CMF_PHI_BATCH=0`: one position at a time).

The lane that serves a request continues the router's probe. Every routed record lies above φ's layer, so the probe's
layers up to φ — their rows and state — go to the lane, which prefills only the layers above (`CMF_PROBE_REUSE=0`: the
lane prefills the whole stack). On the host the state is copied; on the resident graph the probe's device sequence
changes hands. The probe also keeps its walk of the system turn: the next request with the same system turn (an agent's
tool list, a fixed instruction) walks only the user turn; the resident graph keeps the turn's whole 64-row chunks
(`CMF_PROBE_HEAD=0`: off). Greedy replies stay the same token for token. A record that replaces layers below φ (the
`tools` record of Embryo-340M replaces all 16) still prefills the whole stack after the probe.

## How it works underneath

- Skill tensors are ordinary directory entries named
  `skill.{id}.{tensor}` — mmap'd like everything else, paged in on first
  touch. Storage scales as |backbone| + Σ|deltas| ([spec §9](CMF_V2_SPEC.md)).
- The runtime resolves every tensor through source indirection: backbone
  entry or `skill.{active}.{name}` — replacement, never addition; a full
  per-skill model is never assembled.
- Routing is recon-argmin over affine subspaces: no trained gate, no
  classifier — selection is a *property of the file*. `route`, `explain`,
  `--blend`, `--route-dynamic` all read the same 4 KB descriptors.
- The registry's `quality` field is the claim-16 honest contract: what
  was measured, on what, with what result. `skill list` shows it.

## Bake once, share the delta: standalone skill files

A baked specialist differs from its base in a few dozen tensors and a
mask catalog. Since 0.5.63 that difference travels as its own `.cmf`:

```bash
# You (once, on your GPU): bake, then cut the delta
cortiq skill bake base.cmf --files corpus/*.txt --steps-a 150 --steps-b 90 -o specialist.cmf
cortiq skill export specialist.cmf --base base.cmf --id gfx-html -o gfx.skill.cmf

# Anyone (seconds, no GPU): attach it to their own copy of the base
cortiq skill apply base.cmf gfx.skill.cmf -o specialist.cmf
```

Measured on the Nanbeige 4.2 graphics specialist: the 2.4 GB specialist
exports as a **557 MB** skill file, and `apply` reproduces it exactly
(held-out PPL identical to the last digit).

The skill file is bound to its base by **identity keys** in the
registry record: `base_dir_hash` is the hash of the base's tensor
directory — the exact bytes the delta was cut against — so `apply`
refuses a wrong or re-quantized base instead of silently producing a
chimera (`--force` exists for people who know better). A skill file
raises the `SKILL_FILE` feature bit: old readers refuse it loudly, and
the runtime refuses to *run* one — half a network is not a model — and
tells you to apply it instead.

For Looped Transformers the mask inside is per-visit (`LOOP_MASKS`):
the two passes of a loop carry independent masks, which is what makes
a looped backbone prunable at all (a shared mask costing ×32 PPL was
the measurement that forced the distinction).
