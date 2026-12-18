# A portable CMF with exact cards and a local tool loop

This is a data-only, opt-in experiment, not a new tensor format. The public
[Embryo ONE file](https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-one-q8_2f.cmf)
is a Tools Q8 model with one additional CMF v2 header. No model-side script,
extraction, remote feature server or sidecar is needed. Use Cortiq built from
this revision; older readers can still use the original weights but won't see
the new commands. No key in a CMF grants permission to execute host code.

## Use

```sh
cargo build --locked --release -p cortiq-cli
export PATH="$PWD/target/release:$PATH"
curl -fL -o ONE.cmf https://huggingface.co/infosave/Embryo-340M-cmf/resolve/main/embryo-340m-one-q8_2f.cmf
shasum -a 256 ONE.cmf
CMF_GPU=0 cortiq selftest ONE.cmf
cortiq run ONE.cmf -p 'Embryo guide'
cortiq run ONE.cmf
```

Expected SHA-256: `b361131639ba97fdee52812f05f8373ac279b81a5fd5613533364383b8b34e37`.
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
command lines. Updates append a header to a new copy and verify it before
publishing it without overwriting an existing file. Allow space for another
full file. Old headers remain in the copy; to revoke information start again
from a clean ancestor, do not edit the JSON in place.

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
[agent fixtures](../../../spaces/embryo-340m/tests.json). Reference cards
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

`CmfModel::update_header_append` stores a bounded declarative memory
description at `provenance.cortiq_portable_v1.memory` and optionally
a fixed reference set at `.roles` (base64). This experimental extension
is not a router class, a new skill record or a claim of standard CMF
support. No changes to the directory, payloads, genome, φ or Tools gate.
One header append costs about 4 MB on this model. The R96 replay verifies
four asset digests and all 240 decisions. It scores **64/80** with known
topic and stored features, not free text. It is not connected to the live
router. No R97 research agent or automatic long-term learning is included.
The three live checks are smoke tests, not a held-out benchmark.
