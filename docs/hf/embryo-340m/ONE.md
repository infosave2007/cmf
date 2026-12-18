# A portable CMF with exact cards and a local tool loop

For questions about tables see [Table memory · RU / EN / 中文](FIELD.md).

This is an opt-in extension of the CMF header, data only, not a new tensor
format. The public
[alpha file](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-q8_2f.cmf)
carries it: the Tools Q8 weights, 22 reference cards, a sample tool schema, the
agent prompt, live checks and the table memory with a ready `demo` project.
`embryo-340m-one-q8_2f.cmf` is the same file under its earlier name. No
model-side script, extraction, remote feature server or sidecar is needed. Use
Cortiq 0.9.51 or newer; older readers can still use the weights but won't see
the new commands. No key in a CMF grants permission to execute host code.

## Use

```sh
cargo install cortiq-cli --version 0.9.51 --features gpu
curl -fL -o ONE.cmf https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-alpha-tools-q8_2f.cmf
shasum -a 256 ONE.cmf
CMF_GPU=0 cortiq selftest ONE.cmf
cortiq run ONE.cmf -p 'Embryo guide'
cortiq run ONE.cmf
```

Expected SHA-256: `751967ca59b3d6ce533ccb9e8a05bfec1da23c21a03d6f3b16210a0debca8e6f`.
Check this before opening. The diagnostic checks integrity, not authenticity.
Use trusted files only. The CLI chat keeps the last seven complete pairs
within the context budget, not unfinished replies or proposed tool calls.
This is short-term context, not a persistent chat log. For the OpenAI chat
endpoint the client sends its history. Keep service on loopback:

```sh
CMF_BUILTIN_HELP=0 CMF_SERVE_SLOTS=1 cortiq serve ONE.cmf --host 127.0.0.1 --port 8000
```

Point an OpenAI-compatible chat client at `http://127.0.0.1:8000/v1`.
Use the model ID from `GET /v1/models`. Start with tools disabled, then
allow only functions implemented and validated by the client. Chat is not a
terminal. Chat cards require unpinned router v2, lookup mode `answer` (default)
and plain text in the final user message. A hit is identified by
`x_cortiq_route.target=portable_card` and `generated=false` in JSON or SSE.
Native routed lookup still takes precedence. `--lookup-mode off` disables
the shortcuts. They do not apply to raw completions or the Responses API.

## Personal copies

```sh
cortiq memory remember ONE.cmf --key 'Atlas backup' --key 'Когда бэкап Atlas' \
  --answer 'Friday / Пятница' --out personal.cmf
cortiq run personal.cmf -p 'Когда бэкап Atlas?'
cortiq memory tool personal.cmf --name library --argument title \
  --description 'Search a host library by title.' --out library.cmf
cortiq agent library.cmf -p '/library The Castle'
cortiq memory list library.cmf
```

The CLI action is explicit approval, not implicit learning from chat. Keys
are exact aliases, ignoring case, outer whitespace and trailing question,
exclamation or full stop punctuation. No semantic match or automatic
conflict resolution. **All readers of the file or server can access its
cards.** Never share a private copy, send it to a hub or store secrets in
command lines. Every update writes a new copy with one header and verifies it
before publishing it without overwriting an existing file. Allow space for
another full file. The file an update was made from still has the old content:
delete it if the information must go, do not edit the JSON in place.

`/name value` produces a proposal for a single string argument. To get an
OpenAI `tool_calls` proposal the client must include the matching function
and exact parameter schema printed by `memory list` in `tools`. No tool is
installed or run by registering a schema. A miss falls through to model
generation; a generated call is still untrusted. Reject unauthorized
names and invalid arguments on the client even if the model suggests them.

## Run real calculations

```sh
cortiq agent ONE.cmf -p 'Output of `wc -l *.log`:
  542 db.log
  391 debug.log
  272 mail.log
  220 boot.log
 1425 total

Question: How many lines do boot.log and debug.log have together?
Answer with a number.'
```

Check both the trace (one `table` sum over boot.log and debug.log) and
the answer (611). The command consumes supplied data. It never runs `wc`.
The first turn uses the original calibrated router and the embedded agent
frame. Later turns use the backbone. At most four rounds execute: only
`calc`, `table` or an exact built-in memory lookup for a `manual NAME`
card. Treat this namespace as public reference material. A terminal,
host help, unknown or malformed call is **not** dispatched. Inspect
`blocked` and `finish`; never execute a returned string. These are
guardrails in the local agent, not a general-purpose agent sandbox.

## Rebuild and test

The following inputs are for **authors only**, not end users. Use the
original Tools Q8 file (SHA-256
`7dd42a572539e1fb2ca6be3708088972d3f6c3a8a93e06a2f3b7c85a10f06af1`)
and the original four diagnostic assets. The system prompt and smoke tasks
in [one.json](one.json) come from the public Space's
[agent fixtures](https://huggingface.co/spaces/infosave/embryo-340m/blob/841b351abf3bf031d1a642d001c1c983f0210fb8/tests.json). Reference cards
are plain descriptions; there are no test-answer aliases.

```sh
hf download infosave/Embryo-340M-cmf --revision fadc5fdec4ea78d014a811175ec3938e5cbbb7ea \
  --include 'embryo-340m-alpha-tools-q8_2f.cmf' 'roles/*' --local-dir inputs
cortiq memory pack inputs/embryo-340m-alpha-tools-q8_2f.cmf \
  --data docs/hf/embryo-340m/one.json --roles inputs/roles --out built.cmf
cortiq verify built.cmf
cortiq genome-verify inputs/embryo-340m-alpha-tools-q8_2f.cmf built.cmf
CMF_GPU=0 cortiq selftest built.cmf
python3 scripts/portable_acceptance.py cortiq built.cmf
python3 scripts/portable_speed.py cortiq built.cmf
```

`genome-verify` must report `equal` and `all_entries_equal`. Its
`prefix_bytes_equal` is false: an edit replaces the old header instead of
leaving it in the file.

The table memory is added to this file with `cortiq memory install-field`, and
every `demo` method with one `cortiq memory learn`, see [FIELD.md](FIELD.md).

`CmfModel::update_header_append` stores a bounded declarative memory
description at `provenance.cortiq_portable_v1.memory` and optionally
a fixed reference set at `.roles` (base64). This experimental extension
is not a router class, a new skill record or a claim of standard CMF
support. No changes to the directory, payloads, genome, φ or Tools gate.
The header holds the tokenizer too, about 5 MB on this model; a further lesson
adds a few hundred bytes. The R96 replay verifies
four asset digests and all 240 decisions. It scores **64/80** with known
topic and stored features, not free text. It is kept as a fixed diagnostic; live
questions are read by the table memory. No R97 research agent or automatic long-term learning is included.
The three live checks are smoke tests, not a held-out benchmark.

## Performance check · 2026-12-18

The same weights in the [first one-file package](https://huggingface.co/infosave/Embryo-340M-cmf/commit/c7b0248e9ee2ce917cc68d97de353049d0950fc5),
Cortiq preview `a1955a31` (0.9.50 source with ONE). Release build with
LTO off, 16 codegen units and default features; add `--features cuda`
on the NVIDIA host. The active resident graph was checked in the logs.
The following numbers are **not** from the older model-card speed test.

| Hardware | Backend | Decode tok/s | Server to first token, ms | First visible text, ms | Complete stream, ms |
|---|---|---:|---:|---:|---:|
| RTX 3060 12 GB | CUDA | 775.65 | 10.96 | 56.21 | 120.78 |
| RTX 3060 12 GB | Vulkan | 445.03 | 54.98 | 146.69 | 259.52 |
| i9-11900K | CPU default | 115.85 | 36.87 | 297.67 | 746.11 |
| i9-11900K | CPU 4 threads | 149.27 | 43.31 | 269.47 | 605.44 |
| i9-11900K | CPU 7 threads | 149.04 | 36.64 | 257.48 | 594.15 |
| Apple M4 | CPU default | 239.60 | 47.49 | 201.51 | 405.25 |
| Apple M4 | Metal | 311.96 | 39.10 | 153.92 | 313.52 |

Warm loopback `/v1/chat/completions`, one slot, one client, temperature
zero. One warm-up then medians of five requests, each with a different
number prefixed to the same question, capped at 80 tokens. All five output
hashes matched across profiles **per request**. Not a correctness score.
The server columns come from `timings` (decode excludes the first token).
Client timings include streaming and buffering; first visible text is not
the first internal or reasoning token. The router may share work with
prefill. No card hits included. See [sample data](one-speed.json).
Reproduce the workload with the [probe](../../../scripts/portable_speed.py):

```sh
CMF_GPU=cuda CMF_EMBRYO_RESIDENT=1 python3 scripts/portable_speed.py cortiq ONE.cmf
CMF_GPU=wgpu CMF_EMBRYO_RESIDENT=1 python3 scripts/portable_speed.py cortiq ONE.cmf
CMF_GPU=1 CMF_EMBRYO_RESIDENT=1 python3 scripts/portable_speed.py cortiq ONE.cmf
CMF_GPU=0 CMF_THREADS=7 python3 scripts/portable_speed.py cortiq ONE.cmf
```

For interactive use, keep `cortiq serve` warm with the same environment.
On this i9, seven CPU threads had lower total latency than four despite
near-equal throughput. Do not extrapolate the thread count to the M4.

**Local tool loop, not chat throughput.** The initial implementation
rebuilt a pipeline for each smoke test and cleared it after each call.
The optimized CLI keeps a separate routing probe, reuses the matching
backbone prefix where valid, and lets the engine continue the exact prefix
after a tool result. No cache crosses a skill boundary. Whole-process
`selftest` times, including file checks and FCD replay:

| Device | Initial, s | Optimized, s | Method |
|---|---:|---:|---|
| RTX 3060 CUDA | 4.934 | 2.509 | one run each |
| RTX 3060 Vulkan | 14.679 | 8.205 | one run each |
| i9 CPU | 16.522 | 8.984 | one run each |
| M4 CPU | 7.861 | 4.408 | median of three |
| M4 Metal | 8.857 | 4.585 | median of three |

Four CPU threads on the i9 host for this separate test. All reports
matched SHA-256 `28a21a30e2cf45503e911307be2c1130dc4a77d87d8d4013bf563fc06519f213`.
These are local observations, not promised speedups.
The original Q8 and ONE both passed 23/24 numeric variations on M4 CPU
using the Space's `evaluate_probes.py` panel (seed 3402026); the identical
failure referred to `bug.log` rather than `debug.log`. Hermes testing
covered an isolated AIAgent provider exchange with a card and tools off,
not autonomous operation.
