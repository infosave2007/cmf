[English](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/roles/README.md) · [Русский](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/roles/README.ru.md) · [简体中文](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/roles/README.zh.md)

# Embryo-340M · FCD quantity heads (R96 field)

Which quantity does a request mention? For a lighthouse, **lamps** (`a`),
**flashes per lamp** (`b`) and **flashes in total** (`mul`) can imply
different tool arguments even when the topic and operation stay the same.
These two small trained heads select a quantity. They do **not** compute
the answer, select the topic, authorize tools or run Hermes.

This is an optional numerical model, not a replacement for any .cmf weights.
The included demo runs real CPU inference from **saved features**, not from
text. It needs neither the base model nor a network connection. It cannot
encode a new prompt: the experimental feature pipeline is not bundled.

## Run locally

Use Python 3.9+ (standard library only), from this directory:

```sh
shasum -a 256 -c SHA256SUMS  # or: sha256sum -c SHA256SUMS
python3 roles.py
python3 -m unittest -v test_roles
```

```python
import roles

rows = roles.load_demo()  # score all 80 inputs before attaching display metadata
for r in rows:
    if r["predicted"] != r["expected"]:
        print(r["question"], r["expected"], "→", r["predicted"], r["seeds"])

# One row, without reading any answers:
with open("features.q12", "rb") as src:
    print(roles.score(src.read(1728)))
```

The scorer checks byte lengths and SHA-256 before using the released files.
The tests compare a digest of **all 240 decisions** (ensemble and each seed
for every example) with the original Rust scorer, not just the total correct.
This checks class decisions on this panel, not numerical identity on arbitrary inputs.

## What was measured

**Topic given, quantity only.** All 80 questions from the R97 synthetic
transfer split are included, in original evaluation order, mistakes included.
Each of 20 program families has two English and two Russian formulations.
For every row we used the **correct topic's bilingual glossary** with all
three candidate quantities when constructing its input. This is a
controlled diagnostic, not a test of topic discovery, tool execution or
unseen users. These related examples are not 80 independent tasks.

| Expected quantity | Correct / total |
| --- | ---: |
| `a` — group count | 16 / 24 |
| `b` — amount per group | 25 / 28 |
| `mul` — product within one entity | 23 / 28 |
| **Both languages** | **64 / 80 (80%)** |

English and Russian each score **32/40**. Seeds 17 and 18 score **62/80**
and **65/80** respectively, agreeing on **74/80**. The original two-head
ensemble is retained; it does not beat the better individual seed here.
Eight of 24 group-count requests were mistaken for totals. The fourth
class, `other`, was predicted twice but has no positive examples on this
split; this is not a refusal benchmark.

The separate upstream gate originally admitted 65 of these 80 topics.
On those 65 rows, 51 quantity decisions are correct. The other 15 rows
are included with the topic supplied for diagnosis; they were not live
calls to these heads in the original route. **Neither 64 nor 51 is a
count of completed tool calls.**

## Weights and inputs

- `unit17-0.fcd` and `unit18-0.fcd`: the original R96 field weights, **30,293
  bytes each**, seeds 17 and 18. Trained for 36 epochs on 900 synthetic
  questions. The field variant was selected on a separate 180-question
  development set (170 correct quantities), before R97.
- Each file: little-endian unsigned 64-bit JSON header length, UTF-8
  `cmf-embryo-fcd-v1` header, then 7,512 little-endian float32 values in
  row-major order: U (10×8), V (8×864), S (8×8×8), task vector t (8).
  The internal target name is `hermes.phi7.unit92`. For this standalone
  head the base matrix is zero. Contract the last axis of S with t and
  multiply U × result × V. Only zero-based rows 6–9 are used. In order:
  `a`, `b`, `mul`, `other`. Sum the two sets of logits before choosing
  the unique maximum. A tie returns `None`. Seed decisions are returned
  separately in order [17, 18].
- `features.q12`: 80 consecutive packets of 1,728 bytes, no header.
  Each contains 864 signed little-endian int16 values scaled by 4,096,
  with absolute values ≤20,480. Layout: bias (4,096), 768 pooled
  question/context features, 28 joint-score margins, 67 glossary overlap
  and word-order features. These are engineered inputs from frozen
  Embryo representations and glossary context, **not** generic embeddings.
  Matching the shape alone is not enough to supply meaningful new inputs.
- `examples.json`: one metadata object per packet, one-based `id`,
  `lang`, `question`, English `topic` and `quantities`, gold `expected`
  and historical gate flag `routed`. No predictions are stored in the
  fixtures. None of these metadata fields are read by `score(packet)`.
  `load_demo()` adds `predicted` and `seeds` after scoring.
