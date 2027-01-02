# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.9.86] — 2027-01-02

### Performance
- Qwen4 on Apple silicon: when expert weights exceed unified memory, avoid reading
  unused expert slots that the next layer will overwrite. Preserve the cache entries
  needed by the prompt tail, the order of expert contributions and the MTP state.
- Speed up long prompts on Metal with a dedicated attention kernel for groups of
  eight 256-channel query heads, vectorized Q4TP loads and less padding work.
- Overlap uncached expert reads with resident expert computation during generation.
  Read adjacent gate and up weights together on macOS. No model conversion required.
- On an Apple M4 with 24 GiB and Qwen4-35B-A3B Obliterated Q4TP, a 2,204-token
  request with 128 output tokens took 23.13 s instead of 36.14 s **compared with
  the short-prompt optimization alone**. See the [two-stage measurements](docs/research/QWEN4_M4.ru.md)
  and [raw timings](docs/research/QWEN4_M4_LONG.csv) for baselines and limitations.

## [0.9.85] — 2027-01-02

### Performance
- Qwen4-35B-A3B on CUDA: batch prompt routing per layer and overlap pinned expert transfers
  with the mixer. On SM86 with Q4TP, reuse expanded linear-attention projections across
  chunks, fold the previous expert output into the next normalization, and visit adjacent
  output tiles together. Keep the original activation precision and the decode workspace.
- Hybrid Q4TP decoding reuses packed inputs across expert groups and shares the MTP draft
  scan. On a single NVIDIA L4 with room for both drafters, allow the engine to choose
  between MTP and DFlash. [Earlier streaming measurements](docs/research/QWEN4_HYBRID_CUDA.ru.md).
- Added single-stream benchmarks for long prompts, code, and exact answers. CUDA is
  optional: `cargo install cortiq-cli --version =0.9.85 --locked --features cuda`.

### Distribution
- Added `cortiq-x86_64-unknown-linux-gnu-cuda.tar.gz` for native CUDA on Linux x86-64.
  The standard archives are unchanged. See [runtime requirements](docs/CUDA.md).

## [0.9.84] — 2026-12-31

### Added
- The dashboard and API monitor show the current and maximum PCIe generation and lane count
  per GPU, including single-card hosts. On NVIDIA, RX/TX show sampled device-wide traffic
  when available. Apple silicon shows unified memory instead. [Reading the counters](docs/SERVER.md#pcie-link-and-traffic).
- MiniCPM-o 5.5: Metal via wgpu on Apple silicon can use a single recurrent state for media and
  single-token speech decisions. Short streamed Q4TP batches stage just the selected experts.
- `cortiq_chat_media` in the C library: inline JPEG/PNG and WAV inputs, text and optional
  24 kHz speech. iOS bounds the default Metal weight cache by app memory headroom and avoids
  copying the full CMF to the heap when mapping fails. [Apple notes](docs/MINICPM_O_55.md#apple-silicon).

### Fixed
- MiniCPM-o live calls: leave space for camera processing and context growth on CUDA cards
  that stream experts. Share CPU workers across the three audio stages by default and
  report speech synthesis stalls separately from microphone input delays. Keep the spoken text
  and conditioning states aligned after the last speech-start marker.

### Changed
- NemoChonk on V100: grouped Q4 expert jobs with 1, 2 or 4 token rows skip tail checks on complete tiles. For a single
  row the kernel also skips unused accumulations and warp reductions. On AVX2, two overlapping reads unpack eight Q4TP
  scale codes without reading past the end of a row. The AVX2/FMA path also reduces five or six independent outputs
  in two registers without changing the order of additions for any output. For single-input experts, AVX2/FMA
  with F16C decodes eight rows of scales at once. The shared V100 cache now waits for a second use before
  evicting a resident for an unpredicted miss when there is a topic forecast and no compatible free slot.

## [0.9.83] — 2026-12-30

### Added
- MiniCPM-o 5.5: convert the upstream checkpoint, then use text, images, video frames and audio
  together in one local turn. With the built-in Token2wav pack, `--speech-out` and non-streaming
  chat completions also return speech. The causal voice pack enables live microphone and
  optional camera input with interruption via the chat UI and `/v1/realtime`.
  See [setup and limits](docs/MINICPM_O_55.md).
- `cortiq run` and `cortiq serve` accept public single-file models via `hf://owner/repo[/model.cmf]`.
  The download is pinned to a Hub revision and checked against the published size and SHA-256 before use.

## [0.9.82] — 2026-12-29

### Changed
- Qwen4-35B-A3B `q8_2f` on a 24 GB card, RTX PRO 4000 (PCIe 3.0), answers of 500 tokens at the model's own sampling, harmonic mean of code, JSON, prose and Russian: 129 → **144** tok/s.
  Together, prompts of 700 tokens and 256 tokens out, reading included: two requests 127 → **139**, four 180 → **193**.
  - A missed expert may take the slot of one that has no copy in the RAM: the card swaps the two inside the pass, and the bus carries both ways at once
    (`CMF_QWEN_TIER_TRADE=0`: only slots whose expert has a copy). After a change of topic the same experts are no longer read over the bus pass after pass.
  - The arena forgets an expert's use twice as fast, half of it in 10 passes instead of 20 (`CMF_QWEN_TIER_HALF`).
  - The arena is put in order while the block drafter runs (`CMF_QWEN_TIER_EARLY=0`: before the pass), the copies ahead of need start after the pass, and
    the n-gram rows are read while the first layers run (`CMF_QWEN_PLE_LATE=0`: before them).

### Fixed
- Qwen4 on CUDA with a DFlash drafter, at a temperature and without a `seed`: likely tokens came more often than the model has them (of shares 0.5 and 0.3:
  0.62 and 0.17), and answers were less varied than asked for. Drafts are drawn there, and a round verified the likely ones only. How many it verifies is
  now decided before a draft is known (a test counts the tokens). Requests with a `seed`, greedy ones and the MTP head's drafts were right.

## [0.9.81] — 2026-12-29

### Added
- **TinyASR** ([infosave/TinyASR-cmf](https://huggingface.co/infosave/TinyASR-cmf)): Telegram's speech recognition for 75 languages, all 38 packs with voice
  activity and the detection of the language in one file of 1011 MB, or a pack a file. `cortiq transcribe` finds the language of every phrase by itself; `--language ru`
  names it, `--language ru,en,kk` gives a choice. `--beam`, `--json`, `--timestamps`, `--out x.srt`, `cortiq serve` with the page and `/v1/audio/transcriptions`.
  - Half an hour of speech, `--beam 1`: 2.1 s on a MacBook Air M4 (Metal, with a part of every batch on the processor), 4.6 s on its processor alone, 0.99 s on an
    RTX 3060 through CUDA, 1.10 s through Vulkan. The authors' runtime takes 9.0 s on the M4.
  - Mean error over 94 pairs of pack and language, 5 640 FLEURS clips: 16.23 % against 16.37 % of the original with a beam of 4, 16.79 against 16.78 with 1.
  - The language: the original's detector and the router of patent 1 over the same vector, a subspace a language, 55 µs for 73 languages. 93.4 % of 1 609
    YouTube clips (the detector alone 93.2), 94.4 % of the FLEURS test (88.0; 91.4 against 90.7 with a router that has heard YouTube only).
  - `cortiq convert --model <folder>` keeps the authors' 4-bit weights to the bit and codes every pack against its nearest relative: 26 % less than the
    gzipped packs.

## [0.9.80] — 2026-12-29

### Changed
- **Qwen4-35B-A3B on two 24 GB cards (CUDA).** `cortiq serve --gpus 2` puts a whole copy of the `q4tp` file on each card: the n-gram table, which stays in
  RAM, no longer counts as weights for a card. Two RTX 4090, DFlash 2 drafts, 3 393 tokens in and 256 out, one, two and four requests at once:
  **198 / 391 / 529** tok/s together against 164 / 201 / 270 with 0.9.79.
  - The drafts of all conversations of a common pass come out of one pass of the drafter (`CMF_QWEN_DFLASH_JOINT=0`: one after another).
  - The card puts the repetition and presence penalties on the rows and sends the likeliest tokens, not whole rows.
  - RTX 40 runs the matvecs, the hyper-connections and the routing of a decode step on the tensor-core kernels by default. The matvecs take each input as
    two TF32 numbers (`CMF_QWEN_MV_LO`): the error of a product falls from 3e-4 to 3e-6 in the same time.
  - A card of 24 GB makes a prompt chunk's rows ahead of it, and on RTX 40 the prompt's experts read their weights 64 bytes at a time.

### Fixed
- `cortiq serve` with thinking off and no tools puts "Answer directly and concisely..." into the system prompt. A model whose template says by itself that
  thinking is off (Qwen4) no longer gets it: with that line Qwen4-35B-A3B `q4tp` dated the French Revolution 1789 in 38 of 60 answers, without it in 60 of 60.

## [0.9.79] — 2026-12-29

### Added
- **Muse Glimmer 1.5 30B Turbo** ([infosave/Muse-Glimmer-1.5-30B-Turbo-cmf](https://huggingface.co/infosave/Muse-Glimmer-1.5-30B-Turbo-cmf)): the file's header
  turns on the O(1) far field from 32 768 tokens on CUDA, without a flag. A100 40 GB, `q4tp`, 300 tokens after a text of
  124 286: **39.3** tok/s against 31.4 of the plain file, first token 121.8 s against 118.8. The same holds for `--o1 turbo` on the plain file.
  - What the question looks at stays exact: a quarter of the text, 2 048 to 24 576 rows (2 048 on a card short of memory), around the places the
    prompt's last 192 rows attend to (`CMF_O1_ASK`), beside the 4 096 the fit chooses. Eight facts planted in 118 000 tokens, two such texts: each of the three files finds all 16; `q4tp` found 11 with the fit alone. A summary of 124 000 tokens
    names every part of the text; with 2 048 rows it saw the first ones only.
  - A chat's next turn reads only what is new: the card keeps the full rows of the sealed layers aside, up to 2 GB (`CMF_FAR_TURN`). The host
    keeps them too where it has the memory, so only the new rows leave the card. The next answer's first word comes after 2 s over 39 000 tokens and
    4.3 s over 118 000, where reading again takes 25 and 111.
  - The rows leave the card while the text is read (`CMF_O1_PULL`), so reading takes 2-4 % longer than with the plain file.
- `cortiq far-turbo` takes the engine's own weights for the exact rows where it has them (Muse Glimmer 1.5 30B) when `--exact-weights` is absent, and leaves
  them out of the file: the plain file's DFlash drafter fits the turbo file too. That header is for CUDA alone; every other backend, and cortiq before 0.9.79,
  runs the file as the plain one. `--exact-rows-cuda` names the exact rows on CUDA. With these weights a prompt is sealed from 32 768 tokens (`--seal`; 8 192 otherwise).

### Changed
- **Faster decode of dense models on CUDA.** The attention of a decode step sums its query heads in 16 exchanges of a warp instead of 80 and
  loads each score once, with the same sums to the bit; on an A100 a single row's weights are read without the prefetch. Muse Glimmer 1.5
  `q4tp` on an A100: 34.9 to 45.7 tok/s without drafts.

### Fixed
- Muse Glimmer on CUDA: a prompt longer than the context is refused before a token is read (`cortiq run` says so, `cortiq serve` answers 400
  `context_length_exceeded`). It was read up to the context on the card and from there on the processor.
- A turbo file reads a prompt with pictures exactly at any length; from its seal on such a request was refused.
- A stopped request ends the reading of its prompt at the next chunk, for every model on the batched graph. The card read it to its end, beside the next
  request.

## [0.9.78] — 2026-12-29

### Added
- Several requests at once with Qwen4-35B-A3B on CUDA (`qwen4_moe`: Qwen4-35B-A3B, Agent-Venus-35BA3B and their fine-tunes): `cortiq serve` answers up to
  eight conversations from one copy of the model, on one card or cut over several (`CMF_SERVE_SLOTS`, `CMF_QWEN_TALKS`). Their next tokens come out of one
  common pass, long prompts that arrive together are read together. 0.9.77 kept one slot and the others waited.
  - Common passes take drafts only where they pay: the engine times both ways for each number of conversations and keeps the faster one
    (`CMF_QWEN_TALKS_PACE=0`: drafts always).
  - With `--gpus N` every copy answers several conversations (`CMF_SLOTS_PER_GPU`), and a request goes to the least busy card.
  - Agent-Venus-35BA3B `q4tp`, no drafts, 256 tokens out, four requests, tok/s together, reading included: A100 40 GB, 3 393 tokens in, 106.7 → **310.4**,
    RTX PRO 4000 24 GB, about 3 100 tokens in, 92.5 → **182.8**.
- Qwen4-35B-A3B `q8_2f` on a 24 GB card: the experts the card has no room for wait in page-locked memory and are brought up inside the pass
  (`CMF_QWEN_TIER`), none is computed on the processor. RTX PRO 4000: code 12.7 → **127.7** tok/s, first word 3.3–6.2 s → **0.4 s**.

### Changed
- Qwen4-35B-A3B on an A100 (compute capability 8.0), one request with the draft heads, harmonic mean of five tasks, tok/s: `q4tp` 189.3 → **280.3**,
  `q2tp` 184.0 → **235.8**, `nvfp4` 185.1 → **267.2**, `q8_2f` 191.7 → **254.4**; without drafts `q4tp` 106.9 → **144.7**.
  - Kernels that ask for a block's weights before they prepare its inputs, and prompt experts unpacked in fewer instructions (`CMF_QWEN_ASK`, by default on
    8.0; `=1` turns them on for other cards from 8.0 on). The tensor-core switches measured on Blackwell are on by default there too.
  - 8-bit experts lie in the arena (`CMF_QWEN_TUBE_ARENA=0`: as separate matrices, as before).
- Qwen4-35B-A3B on every CUDA card: a step's recorded graph starts in pieces, so that the card does not wait for the whole of it; the card groups a prompt's
  rows by expert for every quantization (`CMF_QWEN_GROUP_DEV=0`: the processor); without drafts it also picks the likeliest tokens for a lone request.
- `CMF_QWEN_MTP=0` leaves the DFlash 2 drafter off the card as well.

### Fixed
- Qwen4-35B-A3B on a card that does not hold every expert: a prompt whose last chunk had eight tokens or fewer (2 049–2 056 tokens with the default chunk)
  was answered with scraps of the question.

## [0.9.77] — 2026-12-28

### Added
- **Fish Audio Drama 3** speech (`fishaudio/drama-3` → CMF, `#343`, [infosave/Drama-3-cmf](https://huggingface.co/infosave/Drama-3-cmf)):
  converter, 44.1 kHz Fish DAC audio codec (10 codebooks), CUDA, Vulkan (`wgpu`) and CPU runtime, CLI `tts` command, server media panel
  recipe, multi-speaker dialogues with expressive cues (`[whisper]`, `[laughs]`), and voice cloning from a reference recording.
  - On an NVIDIA A100-80GB (~1 minute of speech, where the authors' PyTorch reference runs at 39.7 frames/s; 21.5 frames = 1 s of speech):
    `q4tp` (20.9 GB) runs at **102.9 frames/s** on CUDA (56.3 s speech in 32.0 s, 22.7 GB VRAM) and **58.4** on Vulkan (54.0 s in 54.7 s);
    `q8_2f` (36.5 GB) runs at **88.7** on CUDA (62.7 s in 47.6 s, 38.0 GB VRAM) and **56.8** on Vulkan (65.6 s in 67.5 s).
  - Draws the main semantic token without a `top_k` limit (matching the authors' SGLang guidance, keeping `top_k=30` on the other 9
    codebooks), reducing whispered-line silent drop-outs from ~1 in 4 to 1 in 50.
  - Whisper large-v3 reads 11 lines across 5 languages with 0% CER (`q8_2f` checked on CUDA); voice clone cosine similarity is 0.95–0.98.
  - Model card added at `docs/hf/Drama-3-cmf.md`.

### Changed
- Vulkan (`wgpu`): prompt evaluation over `q8_2f` MoE experts with a shared expert runs in one GPU graph instead of falling back to the CPU
  (`67.5 s` vs `270 s` total on Drama 3 `q8_2f`; `#343`). Also benefits other `q8_2f` MoE files.
- NemoChonk (`mistral_large5`, CUDA): Volta/Turing Tensor Core DSA indexer scorer `nc_dsa_indexer_score_tc` (`sm_70`/`sm_75`,
  `ix_nh == 8`, `ix_hd == 128`; `CMF_NC_SCORE_TC=0` falls back to scalar FP32; `#342`). Shares coalesced `uint4` `ik_cache` loads across
  up to 4 query rows × 8 heads using `mma.sync.aligned.m8n8k4` with dynamic per-`(row, head)` FP16 scaling into FP32 accumulation and
  warp-shuffle reduction.
  - Tesla V100 microbenchmark (200K keys, median µs/layer): 297.0 → 127.0 (`n=1`, 2.34×), 519.2 → 122.9 (`n=2`, 4.22×),
    960.5 → 144.4 (`n=4` MTP, 6.65×), 1,961.0 → 264.2 (`n=8`, 7.42×).
  - Live 4× Tesla V100 end-to-end (`168,108`-token needle): exact needle retrieved, prefill `1,018.9 tok/s`, decode **`55.66 tok/s`**
    (short context `77.36 tok/s`).

## [0.9.76] — 2026-12-28

### Fixed
- Tool calls of Qwen's XML grammar (`<function=NAME><parameter=K>`, Qwen4 and its fine-tunes, Nanbeige): an argument takes the type its tool
  declares. Arrays, numbers, booleans and objects left as strings before, `"point": "[798, 710]"` instead of `"point": [798, 710]`, and
  programs that check the types refused the call.

### Changed
- `cortiq convert --quant nvfp4` encodes on all processor threads; the file is the same byte for byte.
- NemoChonk (`mistral_large5`, CUDA) selects its sparse attention's top-k positions at long context far faster, returning the exact same
  positions in the same order (`#339`, `#340`, contributed by @EricEngineering):
  - `nc_dsa_indexer_select` replaces the 32-pass bisection and count pass with a 4-pass byte-wise histogram in shared memory.
  - From 32,768 positions on (`CMF_NC_SEL_WIDE`, `0` keeps one block a row), new kernels (`nc_dsa_sel_hist`, `nc_dsa_sel_count`,
    `nc_dsa_sel_write`) split each row across up to 128 blocks. The `run_step` path passes the graph bucket grid (`dsa_key_grid`) and
    `scratch_est` accounts for `rows * SEL_WS * 4`.
  - Verified bitwise identical on Tesla V100 across 440 cases (10 score distributions, 2,049–262,144 positions, 1–8 rows, all variants).
    3-row V100 timing (`nc_dsa_indexer_select`, including per-launch Python/driver overhead): 20K 256.0 → 122.9 µs (one-block histogram),
    50K 1,374.7 → 119.8 µs, 100K 2,513.9 → 119.3 µs, 200K 4,996.1 → 119.8 µs, 262K 6,683.6 → 121.9 µs; in `#339` on four V100S, decode
    went from 16.9 to 40.9 tok/s at 200K tokens (one conversation) and from 30.9 to 57.4 tok/s in total (four at 76K each).

## [0.9.75] — 2026-12-27

### Changed
- GLM-5.4 on four Tesla V100 (`glm54-code-q2tp`, CUDA) answers faster. One conversation, greedy, the file's own drafts, 92 GB of the memory
  for the experts beside 8,629 of 14,592 on the cards:

  | | 0.9.74 | now |
  |---|---|---|
  | code, answers of 128 tokens | 5.7 tok/s | 8.3 tok/s |
  | an article of 256 tokens, the first answer after the start | 3.7 tok/s | 7.0 tok/s |

  - Experts the processor computes have AVX2 kernels of their own for `q2tp` and `q4tp`, as AVX-512 had. Their inputs are 16-bit: on AVX2 the
    `q2tp` ones were 8-bit before, the `q4tp` ones exact (now 0.001 % off). `CMF_Q2_HOST=8` / `0` and `CMF_Q4_HOST=0` go back.
  - A `q2tp` expert that went cold on a card trades places with a warmer one of the memory, as `q4tp` ones did.
  - How many drafts a round takes follows the price of a row between neighbouring rounds, not an average over the warming up.
  - Compute capability 7: kernels for up to four rows that read all groups of a matrix row at once (`CMF_GLM_DUO=0`: the general ones).
- Qwen4-35B-A3B on a card that does not hold every expert (CUDA):
  - While a prompt is read, the experts of the layers it has passed leave the card first, the least picked before the others, and those of
    the answer stay (`CMF_QWEN_PROMPT_LEAVE=0`). Experts on the card are computed while the missing ones are on their way
    (`CMF_QWEN_PROMPT_OVERLAP=0`).
  - Where the DFlash file drafts alone, a round keeps as many drafts as pay for their rows (a set `CMF_QWEN_DFLASH_KEEP` holds as before).
  - The experts a layer misses are shared between the bus and the processor so that both end together: the ones asked for lately come over the
    bus and stay on the card, the cores compute the others (`CMF_QWEN_SHARE=0`: as before). Which way an expert takes changes from run to run,
    so a greedy answer can part from an earlier one. On AVX2 the cores take 16-bit inputs, as on AVX-512.
  - A prompt goes through the layers one after the other with a draft head beside the file, too.
  - The gate and up kernels of `q4tp` experts take a third of the shared memory they took, so that more of their blocks run at a time.
  - RTX 30 (compute capability 8.6): the small matrices, the hyper-connections and the routing on the tensor cores, and the draft head and the
    DFlash drafter share the rounds, by default. Elsewhere on 8.x: `CMF_QWEN_MV_TC=1`, `CMF_QWEN_HC_TC=1`, `CMF_QWEN_HC2=1`,
    `CMF_QWEN_ROUTE2=1`, `CMF_DFLASH_PICK=auto`; not measured there.

  `qwen4-35b-a3b-q4tp` with both drafters beside it, answers of up to 256 tokens, thinking off, tok/s. The RTX 3060 has a Core i9-11900K beside
  it; its 0.9.74 ran with `CMF_QWEN_MV_F16_TC=0`, see below. The V100 was kept to 12 GB, with four threads of a Xeon E5-2690 v4:

  | | RTX 3060, 0.9.74 | now | V100, 0.9.74 | now |
  |---|---|---|---|---|
  | code | 99 | 144 | 117 | 172 |
  | JSON | 109 | 152 | 152 | 183 |
  | prose | 67 | 87 | 102 | 108 |
  | Russian | 55 | 79 | 92 | 95 |
  | an answer after 1,778 tokens | 71 | 111 | 68 | 129 |
  | an answer after 7,349 tokens | 61 | 94 | 62 | 104 |
  | reading 1,778 tokens | 1,479 | 1,684 | 719 | 960 |
  | reading 7,349 tokens | 1,958 | 1,973 | 933 | 1,005 |
- NemoChonk on four Tesla V100 answers faster: 72 tok/s where 0.9.74 gave 67 (the compact Flash `q4tp`, sampled answers of 300 tokens to
  questions the routing profile has not seen, one conversation).
  - Each card has a line of its own under which its experts count as cold (`CMF_NC_LINE=0`: one for all, as before). Under the common one
    nearly every place given up was the first card's, and the ways to the others lay idle.
  - Dropped drafts are taken back without a replay: every row of a check leaves its recurrent state behind.
  - Experts guessed from the topic wait while two others are on their way to a card (`CMF_NC_TOPICS_LINE=12`: as before).

### Fixed
- Qwen4-35B-A3B on CUDA wrote a first word and then only `!` on cards of compute capability 8.0 to 8.9 (RTX 30 and 40, A100, L4): the GDN
  layers' small matrices lay there in a form the kernels these cards run by default do not read. All releases from 0.9.47 to 0.9.74 have
  it; `CMF_QWEN_MV_F16_TC=0` helps there.
- Qwen4-35B-A3B with a loop adapter on a card that does not hold every expert: a later pass over a layer could give an expert the place of
  another one the same layer had just found there.

## [0.9.74] — 2026-12-27

### Added
- Qwen4-35B-A3B on CUDA takes a DMTP block drafter, `<model>.dmtp.cmf` beside the file, which starts from the MTP head's draft. Its
  output matches the PyTorch reference (worst cosine 0.9996); its speed with trained weights is not measured yet.

### Changed
- Qwen4-35B-A3B on one RTX PRO 6000 Blackwell answers and reads faster. Answers of up to 256 tokens (code, JSON, prose, Russian), the
  harmonic mean of their speeds, thinking off; long prompts in a window of 163,840 tokens:

  | | 0.9.73 | now |
  |---|---|---|
  | `nvfp4`, sampled (temperature 0.7, top-p 0.95) | 317.7 tok/s | 599.5 tok/s |
  | the same with the server's default repetition penalty | 311.0 tok/s | 557.2 tok/s |
  | `nvfp4`, greedy | 483.3 tok/s | 622.6 tok/s |
  | `q8_2f`, sampled | 291.4 tok/s | 483.0 tok/s |
  | `nvfp4`, sampled, 16 GB of the card free | 294.5 tok/s | 465.0 tok/s |
  | 27,200 tokens read | 20.0K tok/s | 27.4K tok/s |
  | code written after them | 338 tok/s | 746 tok/s |
  | 91,400 tokens read | 18.1K tok/s | 25.1K tok/s |

  - A round takes fewer and shorter launches; a draft's word is found by a 2-bit scan of the vocabulary head and the 64 best rows are
    counted again in full; the check of the drafts reads the whole head as before.
  - Prompts: expert kernels with one wait per 128 values, the next chunk's rows sent while the card runs the one before.
  - The order of rounding changed, so a greedy answer can part from 0.9.73's after some hundred characters. With ample memory the
    caches of the whole window are taken at the start (`CMF_QWEN_QSA_AMPLE=0`: they grow as before).
- Qwen4-35B-A3B on two Tesla V100 (`q8_2f`, CUDA) answers and reads faster. Answers of up to 256 tokens (code, JSON, prose, Russian), the
  harmonic mean of their speeds, two rounds of 0.9.72 and three of this one:

  | | 0.9.72 | now |
  |---|---|---|
  | 2 × 32 GB, sampled (temperature 0.7, top-p 0.95) | 124.5 tok/s | 178.4 tok/s |
  | 2 × 32 GB, greedy | 174.6 tok/s | 193.6 tok/s |
  | 2 × 32 GB, first word after 397 / 1,778 / 7,349 tokens | 309 / 780 / 2,134 ms | 209 / 543 / 1,687 ms |
  | 2 × 16 GB (32 GB cards kept to it), window 262,144, sampled | 112.0 tok/s | 144.5 tok/s |
  | the same, greedy | 148.7 tok/s | 156.6 tok/s |
  | the same, first word after 397 / 1,778 / 7,349 tokens | 528 / 1,064 / 2,703 ms | 290 / 675 / 2,002 ms |

  - Prompts: a tensor form of the GDN scan for compute capability 7.0, the experts' int8 dot products straight from the slots, layers in
    step over two cards (#333).
  - The DFlash block and the MTP head share the rounds where the cards hold the whole file: before each one, the drafter that promises
    more tokens for its time, and of a block as many drafts as pay for their rows (`CMF_DFLASH_PICK=auto`, the default on V100
    cards and on one Blackwell card).
    Prices are measured while it answers, so a seed need not repeat an answer to the letter; `CMF_DFLASH_PICK=dflash` does.
  - A sampled round's rows come down to the host while the card is still at the later ones, and are drawn from on one thread with vectors:
    0.3 ms a row. The tokens of a seed are the same (`CMF_QWEN_ROWS_AHEAD=0`, `CMF_QWEN_DRAW_POOL=1` go back).
  - Where the experts do not all fit, half of an absent one comes over the other card's bus and the NVLink between the cards: 330 us
    an expert and not 500 (`CMF_QWEN_MISS_SPLIT=0`: over its own card's bus alone).
  - The matrix kernels read weights as streaming loads, and the GDN's gate rows go along with the other planes of the layer.

### Fixed
- GLM-5.4 on CUDA over several cards given by `--gpus N` alone stopped at the first prompt with `CUDA_ERROR_INVALID_VALUE` (#334).
- Qwen4-35B-A3B on CUDA: the index scores read block keys past the end of an exactly sized cache.

## [0.9.73] — 2026-12-26

### Changed
- NemoChonk on CUDA shares a single token's off-card `q4tp` experts across CPU threads through the activation as well as
  both projections. On AVX2 the host packs inputs in registers and schedules rows in groups of four. The cards expand
  the row parameters of incoming experts, and the host selects cache victims without rescanning all their scores.
  On several cards under 40 GB the cache can keep compact experts at their natural slot sizes instead of rounding
  them up twice. AVX2 accumulates four independent results together without changing the order of their sums.
  On four Tesla V100 with `q4tp` one conversation went from 63.6 to 65.7 tok/s and two at once from 64.9 to 67.9 together (#331).
- The NemoChonk topic worker reuses similarities between unchanged topics when it merges two of them.

### Fixed
- NemoChonk on CUDA reports each round's expert choices with its own row count before the next prompt. Short prompt
  blocks no longer count as answer steps, and late predictions from the previous answer cannot overwrite the new ones.
- Hy4.1-flash on CUDA reads long prompts in long calls again after several conversations at once. Those that were over kept their caches
  on the card, 5.3 GB for three of them with `q4tp` on an RTX PRO 6000, and prompts went on in calls of 512 rows instead of 2,048. Now a
  long prompt takes that room when it is worth more than the next turn of the conversation it belonged to: 3,791 tokens are read in 2.4 s
  and 6,785 in 4.4 s, as before the others came.

## [0.9.72] — 2026-12-26

### Changed
- Hy4.1-flash on CUDA weighs its drafts by what a round without them takes now that such a round replays a recorded graph: that time is
  taken anew as the answer goes on, below and past 2,048 positions apart, the first draft of a check pays for leaving the graph, and the
  drafter is believed as far as its drafts have held in the conversation. On an RTX PRO 6000 with `q4tp`, sampled at 0.9: twenty
  questions of eight kinds 92.6 → 95.3 tok/s, prose 71.2 → 73.8, four conversations at once 125 → 157 together; with `q2tp`
  107.7 → 111.9, 85.7 → 89.0 and 129 → 158. Which drafts are accepted is decided as before.

### Fixed
- `cortiq-engine`'s package leaves out the test models of GLM-5.4 and Ling-3.3-flash, over crates.io's 10 MB with them.
- wgpu on Windows through DX12, by @vaskes (#328): the compute programs that FXC, the compiler wgpu uses there without `dxcompiler.dll`,
  refused are written so that it takes them; workgroup memory is no longer zeroed there, which had cost minutes of compiling; the two
  attention programs over its 32 KB of shared memory give way to their smaller twins. SeedVR2 measured on Windows 11 through the
  processor, Vulkan, DX12 and CUDA: `scripts/seedvr2/accept_wsa_report_windows.md`.

## [0.9.71] — 2026-12-26

### Added
- Ling-3.3-flash (`bailing_moe_v3_vl`, 560B, 25B active): 63 layers of delta attention, whose state does not grow with the text, 9 of
  latent attention with an index over blocks of four positions, 512 experts a layer chosen by groups, pictures. On the processor, CUDA
  and Vulkan, up to four conversations at a time, with its chat template, reasoning and tool calls in `cortiq serve`.
- `cortiq glmloop-part` and `cortiq glmloop-join` pack Ling-3.3-flash too, a layer at a time; `--no-mtp`: a file without a draft layer.
- SeedVR2 (3B and 7B), one-step super-resolution of pictures. `cortiq seedvr2-pack` packs the fp16 files of Comfy-Org/SeedVR2 into one
  `.cmf`, by default with the bytes of the source (`--quant`, `--vae-quant`: another codec for the matrices); `cortiq upscale` runs it on
  the processor, CUDA and Vulkan along the picture path of ComfyUI's `SeedVR2VideoUpscaler`: `--resolution`, `--max-resolution`,
  `--color lab|wavelet|none`, `--alpha original|model|none`, `--noise`, `--seed`, `--check`. `--scale` is 4 by default for SeedVR2. The web
  panel's studio offers its file under Upscale.
- On an RTX PRO 6000 a 2048x2048 picture of the 3B takes 2.8 s through CUDA and 2.7 s through Vulkan, 704x480 0.23 and 0.26 s; from the
  float32 PyTorch reference 66 to 78 dB PSNR through CUDA, 59 to 70 through Vulkan.
- SeedVR2 on small cards: transformer blocks without a place on the card pass through it, the picture stays the same; `--tile 1024` runs
  the autoencoder in the node's tiles. 2048x2048 of the 3B under a limit of 8 GB: 4.2 s through CUDA, 4.8 s through Vulkan;
  7680x4320 without a limit 23 and 22 s, whole 46 and 123.
- `cortiq upscale` says so when an option belongs to the other model, before the work when the result's format cannot hold the size, and
  when a result would be written over one of the run's own pictures.
- `CMF_SEEDVR2_CUDA=0`, `CMF_SEEDVR2_WGPU=0`: SeedVR2 on the processor; `CMF_SEEDVR2_FLASH=0`: the transformer's attention on CUDA in f32;
  `CMF_SEEDVR2_VAE_PREC=tf32`: a faster, less exact autoencoder on CUDA.

### Changed
- NemoChonk on CUDA: speed up expert selection, score MTP drafts in a batch, and estimate their cost from the
  conversations actually being checked. On Volta, grouped Q4 experts reuse each token's input planes, and a card gets only the
  experts it holds. The best token of a draft is searched for in tiles. Routing profile checkpoints are written in the background.
- CUDA, GLM-5.4 and Ling-3.3-flash: an expert without a place on the card is computed from the bytes of the file as they come over the
  bus, in a prompt as well as in a step, and is no longer laid out anew first; the router and the look ahead at the next one share a
  launch. Ling-3.3-flash's 2-bit file on a 96 GB card: a step 22 -> 16.5 ms.
- CUDA, the same models: a prompt goes 16,384 rows at a time on cards of 40 GB and more (`CMF_GLM_ROWS`, 8,192 before), with up to 256
  places for experts in passing (`CMF_GLM_GUESTS`, 64 before). Ling-3.3-flash reads 19,474 tokens at 1,924 tok/s for 1,458,
  GLM-5.4's coding file 17,923 at 649 for 577.
- CUDA: from how many rows of a prompt an expert goes to cuBLAS (`CMF_GLM_MANY`) follows the size of its matrices: 8 for GLM-5.4, 64
  for Ling-3.3-flash.
- CUDA, the same models: a prompt of up to 512 tokens no longer waits for the end of a long one's pass, it is read between two of its
  layers. The first word of a short question asked while 12,000 to 17,000 tokens are being read: up to 12.6 s -> about 0.5 s
  (GLM-5.4's coding file).
- CUDA, the same models: when a file's experts fit neither the cards nor the memory, the log names `CMF_GLM_KEEP=fit`. Ling-3.3-flash's
  4-bit file (296 GB) on a 96 GB card and 176 GB of memory: 1.3 tok/s with all its experts, 46 with `fit` on new coding questions.
- CUDA, Hy4.1-flash over several cards (`CMF_CUDA_SPREAD=all`): each card computes the experts it holds, their inputs go to it once a
  layer, and the arenas of all the cards are filled evenly. On four Tesla V100 `q4tp` writes code at 40.9 tok/s for 33.2 without drafts and
  67.0 with them, `q2tp` 42.9 and 47.8. The routing, the field-wise layers, the hyper-connections' norms and the pooling before the sparse
  attention's index have kernels of their own for one row.
- CUDA, Hy4.1-flash on one card gains from the same kernels, and up to 2,048 positions a step is recorded once as a CUDA graph and
  replayed. On an RTX PRO 6000 `q4tp` without drafts: 55.8 -> 69 tok/s, past 2,048 positions 52.6 -> 57.4. With drafts, sampled at 0.9:
  a story 55.7 -> 67.3, Russian prose 54.6 -> 67.2, new code 97 -> 106, code to print again with a change 194 -> 214.
- The web panel's studio: a job shows its stage, the time left, the model and the card it runs on; before the start, whether the job
  fits the free memory of the card and the machine. On several cards a job goes to the one with the most free memory
  (`CMF_MEDIA_CUDA_DEVICE`).

### Fixed
- The web panel's studio: a finished job stayed at "Starting", because the check of the shelf had replaced the check of the jobs (since
  0.9.66).
- Cancelling a studio job ends the programs it started as well, and what it had written in part is removed.
- Cards are matched to `nvidia-smi` by their bus address: with `CUDA_VISIBLE_DEVICES` or cards of different speed the panel showed one
  card's memory under another's name.

## [0.9.70] — 2026-12-25

### Added
- `CMF_GLM_KEEP=card`: GLM-5.4's routers on CUDA prefer the experts that have a place on the card, so that the processor has little
  left to compute. `glm54-code-q2tp.cmf` on a 96 GB card answers new coding questions at 38 tok/s for 28, four at once at 62 for 37.
  For coding: the perplexity is 0.5 % higher on code, and 20 to 40 % on agent transcripts and chat. Off by default.

### Fixed
- CUDA: the experts held in system memory are pinned for the bus up to 3/4 of the memory. A store a little larger than that was not
  pinned at all, and whether it was depended on how much memory was free at the start: GLM-5.4's coding file on a 96 GB card with
  176 GB of memory held 145 GB instead of 140 and lost it. Prompts were then read at half the speed, and the first word took twice as long.

## [0.9.69] — 2026-12-25

### Added
- Tencent Hy4.1-flash (`hy_v4_flash`, 220B, 12B active): text and pictures, on the processor, CUDA, Vulkan and Metal, in `q4tp` and
  `q2tp`. On CUDA the file's own five-layer drafter (DFly2.1) guesses tokens ahead. [docs/HY4.md](docs/HY4.md)
- Hy4-flash and Hy4.1-flash read a prompt many rows at a time (2,048 on CUDA from 32 GB of the card on, 512 on Vulkan) where they
  took a token at a time past 2,048 positions; the index of the sparse layers runs on the card on Vulkan too.
- `cortiq serve` on CUDA answers several Hy4-flash conversations in common passes (`CMF_HY4_SHARED=0`: by turns).
- `cortiq serve` counts how many Hy4-flash conversations the card has room for beside the weights, and says so.
- `cortiq serve` answers several NemoChonk conversations at a time on CUDA, as many as `CMF_SERVE_SLOTS` says, 8 at most: their
  next tokens and the prompts that wait together share passes. Where the processor computes a part of the experts, a round goes
  through the layers in two groups, and the cards work on one while the processor is at the other's experts (`CMF_NC_LANES=0`:
  in one pass). `CMF_NC_TALKS` sets how many. On Vulkan one conversation is answered at a time, as before.
- GLM-5.4 on CUDA over several cards (`CMF_CUDA_SPREAD=all`), and files larger than cards and memory together on Linux: the
  experts that fit nowhere come from the disk, and those on the cards and in memory follow the conversation. `glm54-q4tp.cmf`
  (395 GB) on four Tesla V100 32 GB with 184 GB of memory: 1.7 tok/s over an answer of 256 tokens, 2.0 in its last quarter; one
  NVMe disk sets the pace. `CMF_GLM_SHELF`, `CMF_NC_HOST_GB`. Several conversations at once work over several cards too.
- `CMF_GLM_KEEP=fit`: GLM-5.4 on CUDA uses the experts that fit on the cards and in memory, chosen by a profile of the texts the
  machine is for, and asks the disk only for one a router wants much more than the next (`CMF_GLM_KEEP_COST`). The file stays as
  it is. On the same four V100, with 60 % of the experts of `glm54-q4tp.cmf` kept for coding, CAD and Russian: 4.6 tok/s.
- `GET /props`, as llama-server has it: the context window, the number of slots, the chat template.
- `timings.queue_ms`: how long a request waited for a slot.

### Changed
- Hy4-flash's 4-bit weights take 2 % less of a CUDA card (their rung codes are packed): 1.7 GB of Hy4.1-flash's `q4tp`, which leaves
  room for a fourth conversation on 96 GB.
- Vulkan and Metal keep a window of Hy4-flash's 30 sliding layers instead of the whole conversation, about 4 MB a token less.
- The Engram tables are read into free memory in the background and stay there, and the experts are read in the file's order before
  they go on the card. On a host whose file cache was full the first prompt of 9,000 tokens took 100 to 260 s, now it takes 7.
  With experts in system memory the first long prompt waits 2 to 5 s instead of 14 to 22, and `q4tp` on 48 GB answers at 55 tok/s, 38 before.
- The file's drafter is on where a fifth of the experts has room on the card. Without it the text's own repeats are drafted by how often they have held and what a row costs there:
  at 12 GB a new text keeps its speed (21.2 tok/s against 21.6 without drafts, 17.3 before), one to copy gains (18.7 to 23.8).
- NemoChonk goes on with a conversation from where its last answer or prompt ended, and reads only what is new.
- NemoChonk with reasoning keeps a quarter of `max_tokens` (4,096 at most) for the answer, as GLM-5.4 does.
- With 64 requests waiting for a slot already (`CMF_SERVE_QUEUE`) the next one gets HTTP 429 with `Retry-After` and the code
  `server_busy` at once.
- GLM-5.4 on CUDA answers faster where the card does not hold all experts.
  RTX PRO 6000 with the coding file: one conversation 21.8 → 26.2 tok/s, two 25.1 → 31.5, three 25.6 → 31.0, four 26.6 → 36.1
  together; a prompt of 4,580 tokens 738 → 775 tok/s:
  - the bus brings the experts the next layer will most likely ask for while the processor computes those of this one; the next
    layer's own router names them, and 95 % of what is brought ahead is asked for (`CMF_GLM_SURE`);
  - experts in passing are computed from the bytes of the file instead of being laid out for the card first (`CMF_GLM_RAW=0`: as
    before);
  - the experts on the card follow the conversation. Before, the places that were to change were those of experts the host does
    not hold, which cannot leave, so that next to none did;
  - the processor's `q2tp` inputs are prepared six times faster, bit for bit the same;
  - kernels start while the one before them ends, on compute capability 9 and up (`CMF_GLM_PDL=0`: as before).

### Fixed
- Hy4-flash on CUDA lost the learned sinks of its sliding layers from position 576 of a conversation on, and its answers got
  worse: `q2tp` of Hy4.1-flash solves 143 problems of HumanEval's 164 without them and 153 with them.
- Hy4-flash on CUDA kept two f32 matrices of its sparse layers' index in 8 bits and chose other positions past 2,048 than the
  model does.
- Hy4-flash on Vulkan with experts in system memory read a prompt expert by expert over the bus: 1,084 tokens took 71 s with 24 GB
  of the card. A layer's experts now go to the card whole for a prompt (`CMF_HY4_WGPU_STAGE=0`: as before).
- Hy4-flash on Vulkan answered `!!!!` when the card had no room left for the output matrix: the processor computes it then. The
  placement of the layers now counts all of the model's matrices.
- Hy4-flash asked for the room of its caches after the Vulkan card had been set up, so a card of 24 GB took weights in their place.
- A second Hy4-flash model opened in the same process on Vulkan could be computed with the first one's index tables.
- Several Hy4-flash conversations at once on CUDA could run the card out of memory: a prompt left a conversation's caches up to
  6 GB large, and the one the card refused went on at the processor for minutes. The caches shrink after the prompt, every
  conversation says beforehand what it may come to hold, and a long prompt goes on in shorter calls while another waits for room.
  A call the card still has no room for is repeated with fewer rows.
- CUDA read a cold file's experts from the disk again for the second plan of a session, with all of them on the card already:
  the first answer of Hy4.1-flash's `q4tp` waited 4 minutes for it.
- A conversation the CUDA card refused left the caches it had begun there, and every later one was refused too.
- Hy4-flash's conversations each had a copy of the layers' small tables, and CUDA built its plan anew at every turn between them.
- Hy4-flash's reasoning and tool calls came out of `cortiq serve` as plain text: its tags carry a suffix the server did not know.
- `"enable_thinking": false` kept a model whose `<think>` is not one token from writing `<`, `>` and the word `think`.
- Clients that left in the middle of a long prompt could stop the request thread with a panic.
- NemoChonk on Vulkan did not notice the end of its context window and went on past its caches.
- A NemoChonk tool call with `[ARGS]` before its id as well as after it reached the client as text. It is a tool call now when
  it names a function the request offers.
- A short GLM-5.4 question that came while a long prompt was read could wait for the end of that prompt's part.
- A NemoChonk request the cards could not take was moved to the processor in the middle of an answer. It ends with an error now.
- The prompt of a client that has left ends between two layers on CUDA (GLM-5.4), not after the whole pass, which takes minutes
  when experts come from the disk.
- `CMF_NC_HOST_GB` no longer takes so much memory for GLM-5.4's experts that the machine stands still: a seventh of it, 26 GB at
  most, stays, and the log says so.
- A client that left while a long prompt was read made the request panic (`index out of bounds` in the shared batch graph) for
  the models with a layer stack of their own: seen on GLM-5.4, the same path was open for NemoChonk, Maxwell, Hy4, Inkling, Qwen4
  and DeepSeek-V4. The request now ends as cancelled. The other requests were not affected.
- GLM-5.4 with two to four conversations: a step that had waited for a pass to end went off alone, without the conversation that
  had just been in that pass, so that the conversations took turns instead of sharing passes. The wait now counts from the end of
  the last pass.
- GLM-5.4: a short question that came after a long one in the same slot kept the caches' room of the long one, so that a second
  conversation waited until the first was answered. It gives back what it does not need.

## [0.9.68] — 2026-12-24

### Added
- NVIDIA Nemotron Labs Dory 2.0 4B (`dory2`): the looped hybrid of Gated DeltaProduct and attention layers, one to four loops, on
  the processor, CUDA, Vulkan and Metal, in `q8_2f` and `q4tp`. `cortiq convert` packs the release and `quantize-gptq` makes the
  4-bit file; the loop conditioning is stored as tables, 92 M parameters less. [docs/DORY2.md](docs/DORY2.md)
- `cortiq serve` answers several Dory 2.0 conversations in common passes: on an RTX 3060 through CUDA the 4-bit file gives
  82 tok/s to one request and 310 to eight together. The end of every turn is marked, so the next one reads only what is new.
- `cortiq dory-turbo` takes a Dory 2.0 file: a far field with 2,048 chosen exact rows and a prompt read in one loop
  (`--full-tail`). On CUDA the card holds 3.7 GB from 16,000 to 64,000 tokens.

### Fixed
- The sealed decode of a Dory 1.0 turbo file on CUDA launched three kernels with fewer arguments than they take.

## [0.9.67] — 2026-12-24

### Added
- GLM-5.4 (`glm_loop`, 754B): the looped stack, latent attention with its index of 2,048 positions, 256 routed experts a layer,
  the draft layer, pictures and the chat template, on the processor, on CUDA and on Vulkan. The card holds the busiest experts by a
  routing profile (`<model>.profile`) and takes in those an answer turns to; the processor computes the others meanwhile.
- `cortiq glmloop-part` and `cortiq glmloop-join`: GLM-5.4's 780 GB release packed a layer at a time, from the shards that hold
  the layer, and one file laid out from the parts, with all experts or cut to the ones a list keeps (`--keep`).
- `cortiq serve` answers up to four GLM-5.4 conversations at a time (CUDA and Vulkan): each has its own caches on the card, their
  next tokens and the prompts that wait together share passes. `CMF_GLM_TALKS` and `CMF_GLM_POOL` set how many and how much. Two long
  prompts without room for both in the caches are read one after the other.
- GLM-5.4 on CUDA: the experts without a place on the card are shared between the processor and the bus, so that both end
  together; up to 12,288 positions the rows of a prompt are scored against all keys at once, beyond that against the union of
  their picks, and they go through the stack 8,192 at a time. `CMF_GLM_GUESTS`, `CMF_GLM_DENSE` and `CMF_GLM_SCORES_MB` set it.
- `/health` says how many requests wait for a slot.

### Changed
- A prompt that does not fit into the context of GLM-5.4 or NemoChonk on a card is refused at once: HTTP 400 with the code
  `context_length_exceeded`. The processor used to start on it, which could take all of the machine's memory.
- A stream sends a sign of life every 10 s while its request waits or its prompt is read.
- A client that leaves a streamed request ends it at once, not at its first token.
- GLM-5.4 with reasoning keeps a quarter of `max_tokens` (4,096 at most) for the answer.

### Fixed
- The context window saved on the settings page had no effect where the service sets `CMF_NC_CTX` or `CMF_DSV41_CTX`: the page now
  shows the window these give, and a restart from the page puts its own in their place.

## [0.9.66] — 2026-12-23

### Added
- **Download and install** beside each model in the chat of `cortiq serve` (*+* over the message): the server downloads the
  file itself and connects it without a restart, instead of showing a command for the terminal. Progress, speed and time left;
  stop and continue; it goes on after a lost connection, a closed page and a restart of the server; the room on the disk is
  checked before and the SHA-256 after. From this computer, or from others with `--allow-settings`. `HF_ENDPOINT` and
  `HTTPS_PROXY` are respected.
- **Delete** beside an installed model removes its file from the disk, after a question that names the file and its size.
- `GET /v1/cortiq/media/shelf`, `POST /v1/cortiq/media/shelf/{file}/install`, `.../stop`, `.../discard`, `.../remove`.

## [0.9.65] — 2026-12-23

### Added
- Pictures, 3D objects, speech, music, video, upscaling and transcripts in the chat of `cortiq serve`: a generator file
  beside the chat model (or named with `--media`) adds its mode over the message, with the options that file has. The page
  cuts an object out of its background for a 3D model and turns the result, plays clips, compares an upscaled picture with
  the one before, reads answers aloud and takes dictation from the microphone. A chat model that calls tools makes these
  things itself when it is asked (off at first under 2 billion parameters). Each job is a process of its own, one at a time,
  so a generator holds memory only while it works. The results stay for 7 days, with `--media-dir` for good.
- `cortiq serve` opens a generator alone on the same page: its mode and the few settings it has, without the model test,
  the auto-tune, the API monitor and the page for connecting an app.
- `GET /v1/cortiq/media`, `POST /v1/cortiq/media/jobs`, `GET /v1/cortiq/media/jobs/{id}`,
  `POST /v1/cortiq/media/jobs/{id}/cancel`, `GET /v1/cortiq/media/files/{id}/{name}`.
- `cortiq transcribe --out FILE` writes the transcript of a recording as `.txt`, `.srt` or `.vtt`, and the command takes LFM3-Audio.
- `cortiq ltx-video --out clip.avi` writes the picture and the sound into one file; `--image` takes PNG, JPEG and WebP of any
  shape, binary PPM only before.

### Fixed
- Reading speed of a model with a router: what the router's probe read of a prompt was counted as cached, so the model test and
  the monitor showed Embryo-340M reading at a few tokens a second (now 1,441 tok/s on a MacBook Air M4, 1,297 tokens).
- VoXtream3 without espeak-ng says so in one line with the command that installs it, in the chat too.

## [0.9.64] — 2026-12-23

### Changed
- NemoChonk larger than its cards, over several cards under 40 GB (CUDA): answers to new questions went from 41.5 to about 65 tok/s
  on four Tesla V100 (Flash 422B-A24B, q4tp-compact, context 524,288, 14 processor threads, sampling as the model's card has
  it), the first word from 1.2 to 0.7 s. Other cards keep the rules they had:
  - The cards hold the experts used most of late (`CMF_NC_CACHE_POLICY=heat`), not those used most since the start, and their
    places belong to all layers (`CMF_NC_SHARE_PLACES`).
  - More experts have a copy in memory beside the one on a card, so that they can leave it: half of them, as far as the
    memory goes.
  - What past answers used is kept beside the routing profile, and the experts of those an answer resembles come to the cards
    before it asks for them (`CMF_NC_TOPICS`, `CMF_NC_TOPICS_AHEAD`).
- Experts go to NemoChonk's cards in small pieces, as large as the bus takes in 5 µs (CUDA). A card's commands come over the same
  bus and waited behind copies of whole experts: about 12 ms of a step on four V100.
- NemoChonk reads long prompts layer by layer, thousands of tokens at a time, over several cards under 40 GB (CUDA): 9,331 tokens
  at about 1,100 tok/s, 100 before (`CMF_NC_SPAN`).
- The memory of a conversation's context is taken from the experts' places as the conversation grows and given back after it, over
  the same cards (`CMF_NC_ELASTIC`): with a context of 524,288 tokens they hold about 10,400 experts, 9,800 before.
- The choice of the likeliest tokens takes one pass over the vocabulary instead of a sort in every part of it; the result is the
  same.
- `cortiq ppl` reads the part of a window that is only context the way a prompt is read (NemoChonk).

### Fixed
- Pictures for NemoChonk larger than its cards went through the vision tower on the processor once the experts had filled the
  cards, and large ones always did: more than two minutes for 1024 x 768, 2.3 s now. The tower now takes its 3.4 GB from the experts' places
  (`CMF_NC_ELASTIC`), and its attention goes some heads at a time (CUDA).

## [0.9.63] — 2026-12-23

### Added
- Apple's FLiTo (image → 3D Gaussians): `cortiq sculpt-pack` packs the release (generator + LiTo tokenizer), DINOv2 ViT-L/14
  with registers and TRELLIS's sparse-structure decoder into one .cmf (`f16`, the reference's own weights, or `q8` = q8_2f);
  `cortiq sculpt` turns a cut-out picture into a .ply of about 570 000 Gaussians and can render views around it. Whole
  programs on the card for CUDA, Metal (Metal 4 tensor products on Apple9 and newer) and Vulkan (16×16 matrix units),
  operation by operation elsewhere. A picture takes 0.59 s on an RTX PRO 4000 Blackwell (CUDA), 1.77 s (CUDA) and 2.09 s
  (Vulkan) on an RTX 3060, 17.5 s on a MacBook Air M4. The generated latent is 1.8 % from the float32 reference, the
  release's own bfloat16 demo 12.4 %; `--check DIR` compares every stage with dumps of `scripts/flito/ref_run.py`.

### Changed
- NemoChonk larger than its cards starts faster (CUDA): the next layer's experts are read while the last one's go to the cards,
  and each is read once, not twice. Four V100, 113 GB of experts on them: 23 s, 110 before.
- NemoChonk's draft layer goes by its own chances on several cards too, as on one; before, one draft a round there.
- NemoChonk's draft layer leaves out its experts for the rows it drafts nothing from (CUDA): a prompt, the drafts that stood.
- NemoChonk reads a prompt in blocks of 128 tokens on cards under 40 GB (CUDA), 256 before: 13 % faster over 1500 tokens and
  6 % over 3300 on four V100, with room for more experts on the cards.

### Fixed
- The number of processor threads set on the settings page or with `CMF_THREADS` did not reach NemoChonk's experts that no card
  holds: they always took ten threads at most below 40 of the machine. The page now shows the threads that work there.
- Auto-tune measured a model larger than its cards while the start was still reading a part of it into memory, many times
  slower than it runs. It waits for the end of the reading now.
- Auto-tune no longer tries what cannot help: another number of answers at once where one of them holds the cards at a time, and
  Vulkan, which works with one card, for a model that fills several. Where a number of drafts was fixed, it tries the
  automatic one.
- The settings page called the settings the best after a search stopped before a second variant.

## [0.9.62] — 2026-12-22

### Changed
- Qwen4-35B-A3B on Apple GPUs answers about 13 % faster, Russian text 15–18 % (M5, q4tp, each question asked under the old
  and the new rules in turn, 256 tokens: code 48.5 → 54.4 tok/s, Russian prose 38.0 → 44.7, a file edit 57.7 → 65.2):
  - The draft head stops at the draft it no longer believes in, and the check takes the drafts that are likely to stand.
    Before, the number of drafts followed the average of the rounds before it (`CMF_QWEN_DRAFT_CHANCE=GO:KEEP`, 0.7:0.35).
  - Text outside the first 65 536 tokens of the vocabulary (Russian, Chinese, Arabic, …) drafts over the frequent tokens
    and those of its own writing system, not over the whole vocabulary: a draft of Russian text 1.8 ms, 4.9 before
    (`CMF_QWEN_DRAFT_LIST=0` turns it off).
  - Eight tokens of the context met again draft what followed them there, three at a time (`CMF_QWEN_SUFFIX`, `0:8:3`).
  - The rows of the n-gram table a step needs are read all at once, and the first token's while the head drafts.

## [0.9.61] — 2026-12-22

### Added
- Auto-tune on the settings page: the model is told the computer, its configuration and what can be changed, and suggests
  settings; the engine starts with each of them, measures it and checks an answer, over several rounds. The person's wishes are
  a field of their own. The best variant and the others worth a choice are shown at the end, and nothing is saved before it is
  taken. Also at `/v1/cortiq/tuning`.
- NemoChonk on Vulkan, DX12 and Metal with more experts than the card holds: the processor computes the experts that are not on
  the card, at the same time as the card computes its own, as on CUDA. Before, each of them was read and copied to the card
  first. A layer chooses its experts ahead of its mixer, so neither side waits for the other. Slots take the experts' own
  sizes, a routing profile fills them at the start, and the busy experts move to the card a few per step.
  `CMF_NC_WGPU_HOST=0`: the former way.
- NemoChonk on Vulkan, DX12 and Metal checks drafts taken from the text itself, several tokens in one pass, as on CUDA.
  `CMF_NC_SPEC=0`: off.
- NemoChonk on Vulkan, DX12 and Metal drafts with Mistral's own draft layer (`<model>.mtp.cmf` beside the file), as on CUDA.
- NemoChonk's draft layer goes on while its own chances are worth what a draft and a row of the check cost on this machine;
  both costs are measured as it answers. `CMF_NC_MTP_K=N`: always N drafts.
- NemoChonk whose file is larger than the memory left for it (CUDA and Vulkan, Linux, with a routing profile): the experts no
  card holds are read once, past the file cache, into the process's own memory, and no answer waits for the disk after that.
  `CMF_NC_HOST_GB=N` sets the size, `0` turns it off.
- Muse Glimmer 1.5 30B on a 12 GB card (CUDA): the gate and up matrices that do not fit take turns in two slots on the card, and
  the drafter stays beside them. RTX 3060, `q2tp`, 200 tokens: 28 to 52 tok/s, where 0.9.60 gave 2.3; `q4tp`: 11 to 23.
- `CMF_HYB_INT=1` (CUDA, off by default): the matrices of a decode step in integers on the tensor cores. `q2tp` on the RTX 3060:
  39 to 77 tok/s. The inputs are rounded to 15 bits per 32 columns, so the last digits of the logits differ. Beside it the
  processor computes 30 % of the `q4tp` pairs that take turns (AVX-512 VNNI; `CMF_HYB_HOST_PART=P`).
- `CMF_SPEC_TREE=N` (CUDA, off by default): the DFlash drafter's likeliest continuations as a tree of up to `N` verify rows.
- `CMF_DFLASH_MOST=N`: how many drafts a Muse Glimmer round may verify after one whose drafts all held.
- `--o1 turbo[:ROWS]` and `CMF_O1=turbo[:ROWS]`: the O(1) far field on a plain file, only for prompts of `ROWS` (8192) and more,
  with the exact rows chosen by a fit for Muse Glimmer 30B. At 60 626 tokens on the RTX 3060 26.3 tok/s against 20.4.
- Nemotron-H (Nemotron 3 Nano, Cascade-3) on CUDA, q4tp and q8_2f: in a build with `--features cuda`, `CMF_GPU=cuda` runs
  `run` and `serve` on an NVIDIA card through kernels of its own (`gpu_cuda/nemotron`) over the same weights (perplexity as
  on the processor: 4.374 for q4tp, 4.597 for q8_2f). The routed experts the card does not hold are computed on the
  processor while the card computes its own (Qwen4's split), and a share of them crosses the bus in the same step and runs on
  the card (`CMF_NEMO_BUS_RATIO`, 0: none). The held set follows the conversation (NemoChonk's TinyLFU cache: a miss used
  twice takes the place of a rarer expert, copied from the file's pages, which are pinned where they lie when that leaves a
  quarter of the RAM, 8 GB at least, free). A prompt goes in chunks of 1024 rows; its experts with two or more rows cross
  the bus once and run on the card, the next ones copied meanwhile. RTX 3060 12 GB, `serve` at contexts 0 / 1K / 4K / 15K:
  q4tp decode 76.9 / 78.5 / 71.5 / 65.0 tok/s (Vulkan 35.4 / 34.7 / 31.8 / 25.7), prompt 248 / 454 / 467 / 392 tok/s
  (Vulkan 96 / 154 / 159 / 144); q8_2f decode 37.7 / 38.4 / 35.9 / 34.3 tok/s (Vulkan 17.4 / 17.0 at the first two),
  prompt 134 / 394 / 462 / 386 tok/s (Vulkan 20 / 20). `CMF_NEMO_CUDA=0`: the wgpu frame instead; `CMF_NEMO_CACHE=0`: the
  held set stays as placed.
- Nemotron-H on wgpu: a card short of memory keeps part of the routed experts' layers in host memory the card reads
  (`CMF_NEMO_EXPERT_GB`); RTX 3060 `serve` decode 25.8 / 32.1 / 30.8 / 10.6 → 35.4 / 34.7 / 31.8 / 25.7 tok/s at the
  same contexts, prompt 51–75 → 96–159 tok/s.
- A routing profile beside a Nemotron-H file (`<model>.profile`, or `CMF_NEMO_PROFILE`) places each layer's most used
  experts on the card first; `CMF_NEMO_PROFILE_SAVE` writes one.

### Changed
- NemoChonk on the processor: half of the threads compute experts on machines with 40 threads or more, instead of 10 at most
  (`CMF_NC_CPU_THREADS=N`).
- NemoChonk on Vulkan, DX12 and Metal: matrices in `q4tp`, `q8_2f` and `f32` have a kernel for each codec on cards with
  subgroups of 32; the first two read the input once for four rows and a draft's weights once for up to four tokens.
- CUDA: a chat's next turn on a stack of full and sliding attention goes back to where the two conversations part instead of
  reading everything again. Under 11 700 tokens, Muse Glimmer on the RTX 3060: 2.8 s instead of 37, the same text.
  `CMF_KV_ROLLBACK=0`: the former way.
- Muse Glimmer on a card it does not fit whole: a prompt is read in chunks of 1 024 rows before the output head and the drafter
  come to the card, and a long prompt later in a chat takes them off it first.

### Fixed
- A restart from the web page went no further when a graphics driver fell over while the old process was ending, or when an
  update had replaced the program's file since the start.
- `q4tp` experts on processors with AVX-512: the inner loop called a function for every block of the weights. One core of an
  EPYC 9B45 went from 2.2 to 9.9–13.9 GB/s of weights, with the same bits in the result.
- NemoChonk on CUDA: an expert that moves to a card waits until the card has finished with the one whose place it takes, and a
  prompt no longer evicts experts it is using. Four V100 stopped with `CUDA_ERROR_ILLEGAL_ADDRESS` before (#293).
- After an error that CUDA does not recover from, the server answers 500 and exits with code 70, so that its supervisor starts
  it again; it used to hang with idle cards. `CMF_CUDA_EXIT_ON_FATAL=0`: stay (#293).
- Mistral's chat format (Tekken): control words inside messages, functions and their results stay text; an answer ends where
  the model starts a turn of somebody else; `developer` messages, earlier reasoning and `reasoning_effort` reach the model (#294),
  with a picture in the request too.
- Settings page: the memory limit is said to be per card and goes up to the largest one; an estimate shows whether the context
  and the slots fit (#295).

## [0.9.60] — 2026-12-21

### Added
- `cortiq lookup-topics`: ready answers for questions in any wording. One answer per topic and language, example questions,
  and messages that only look alike; the router picks the answer by the smallest reconstruction error, word for word and
  without a generated token. Everything is added to a copy of the file in one step; the weights do not move.
- `cortiq lookup-topics --roles`: behind a system text a ready answer is chosen on the question alone, and none is given when
  the system text makes the model somebody else. The file names those classes (`router.system_roles`).
- `CmfModel::append_skills`: several records in one append, all or none.
- `skills[].admit`: a request farther from a skill than this is decided as if the skill were not in the file.
- `cortiq request-kinds`: a skill can carry what its requests ask for (show, add, done, …), one isolated topology per kind in
  the CMF, with margins measured on held-out phrases. `serve --request-kinds` (off by default) reports the kind of the last
  message in `x_cortiq_route.request`; a doubtful message is of no known kind. `cortiq request-kind` reads messages.
- A function call names only a function of the request and only arguments of its schema, the required ones included, and
  closes every bracket with its pair (Embryo, server). The model writes freely; a token that would break this is drawn
  again. `CMF_CALL_GUARD=0`: off.
- `sft-prepare --format messages`: the role `assistant_context`, a reply that stays in the context and is not taught, so a
  wrong call can stand before its correction.
- `cortiq-embryo sft --replay-targets N`: only the last N tokens of a raw-text row are scored, so that long windows of
  plain text do not outweigh short answers. Without it, the whole row, as before.
- `replace_skill` (an example of `cortiq-core`): one skill of a file with the weights of a later training, everything else
  byte-identical.
- `graft_lane` (an example of `cortiq-engine`): a task lane from another codec of the same master trunk, its matrices decoded
  from the donor into the codec of the file's own lane of that kind; everything in the file stays byte-identical.
- Nemotron-H as a text model: `cortiq convert` packs NVIDIA's `NemotronHForCausalLM` checkpoints (Nemotron 3 Nano
  30B-A3B and models post-trained from it, such as Nemotron-Labs Cascade-3-30B-A3B) as `q8_2f` (every matrix in 8 bits)
  or `q4tp` (routed experts in 4 bits, the rest in 8). `run`, `serve`, `bench` and `loglik` run them on the card
  through wgpu (Vulkan, DX12, Metal) — the whole token in one fused pass, the prompt in batched passes — and on the
  processor without one. A card that holds only some of the routed experts computes the others on the processor and
  keeps the busy ones; the server holds one conversation and continues it from the tokens it has already read.
  `loglik` scores them by their own forward, a request at a time: the host trie walk cannot rewind a Mamba state.
- The web interface shows the running server's version beside its name on every page.
- Nemotron-H on Apple silicon runs on the GPU by default when the file fits Metal's working set: the routed experts
  are read in place from the file's mapping (no copy), the frame is built and made resident while the model loads, its
  kernels skip the workgroup-memory zeroing, and prompts go in passes of 512 positions through an expert kernel that
  keeps four rows in flight. MacBook Air M4 24 GB, Cascade-3 q4tp: decode 23–25 → 31–32 tok/s (`run`), 15.4 → 26.3
  tok/s (`serve`, short chat), a 467-token prompt 5.6–6.4 → 4.2 s, the same greedy text. Cards are unchanged.

### Changed
- Embryo goes back to the turn a request shares with the last one, the system text with its functions or the header of the
  last answer, instead of reading everything again when a function call comes back rendered in other words. On the host,
  Metal, Vulkan and CUDA, with the same answers. `CMF_TURN_MARKS=0`: off.
- The router reads a system text longer than `phi.system.max_tokens` from its functions on. An agent with a long text of its
  own before the list (Hermes Agent) never reached the `tools` skill.
- `sft-prepare --format messages` drops a record whose system turn does not fit `--seq` and says what length it needs. It cut
  the turn from the front, and the list of functions with it. `--cut-long-system`: as before.
- The C library reads the system text for its decision, and the generation goes on from what the decision has read.
- `cortiq-embryo sft --train-only` puts back only the frozen ranges after a step, not the whole model through the host:
  2.7 → 1.15 s a step on an RTX PRO 4000 (340M, 5 × 4608 tokens), with the same losses.

### Fixed
- Qwen4 on wgpu: the key-value cache grows by 8 192 positions above 16 384 instead of doubling, and a reset or a cleared
  cache brings a buffer larger than `CMF_QWEN_KV_SHRINK_CAP` (16 384, `0`: never) back to 4 096. On a 32 GB M5 one
  conversation past 65 536 tokens had doubled the cache to 131 072 and left every later request in swap, 25–33 → 0.5–1.6
  tok/s until a restart.
- A server with ready answers or tables in the file chose the skill without reading the system turn, so a request with
  functions could miss the `tools` skill.
- `skill-bake` refused held-out records as repeats of training ones when they only held the same runs of four tokens in
  another order.
- `sft-prepare --format messages` took two records with one last message and one answer for a repeat, although their
  functions or results differed. An unknown role is an error now.
- The network no longer reads an exchange that a ready answer has already settled (server and C library). A small model
  repeated that text instead of answering the next question.

## [0.9.59] — 2026-12-20

### Added
- NemoChonk without its dead neurons: `cortiq convert` leaves out the neurons of a routed expert whose column of `w2` is
  zero, 17 % of all in Flash, which makes the files 15 % smaller. Each expert has its own width, and the file carries
  the new required feature `NARROW_EXPERTS` (bit 16), so an older version refuses it. CUDA, Vulkan and the processor run
  such files. `CMF_NC_FULL_EXPERTS=1` keeps every neuron.

### Changed
- `cortiq serve`: a request that names no answer limit gets a quarter of the context, at most 32 768 tokens, instead of
  256. The client's `max_tokens`, the Settings page and the file's own limit come first, as before.
- Qwen4 on a Mac whose memory is smaller than the model: experts are read with `pread` past the file cache, which on an
  M4 with 24 GB took the first token from 70 to 20 s and the decode from 4.7 to 10 tok/s. `CMF_QWEN_IO=mmap` brings the
  former reading back.
- Qwen4 with more experts than the card holds: an expert seen once leaves the card before one seen twice or more that is
  still in use (`CMF_QWEN_LFU_EVICT=0`: only the least recently used one, as before).
- NemoChonk `q2tp-v2`: the host computes its experts in batches, like the `q4tp` ones.

### Documentation
- Running the server in the background, on macOS without `nohup`.

## [0.9.58] — 2026-12-20

### Fixed
- Reasoning modes: a chat template that refuses the client's `reasoning_effort` no longer ends the request with an error
  400 ("Unexpected reasoning effort medium"). An agent may send `none`, `minimal`, `low`, `medium`, `high`, `xhigh`,
  `max` or a word the model does not know: the nearest mode the template has is taken, and reasoning that is switched
  off stays off, whatever effort comes with it and after a tool's answer. Checked with the chat templates of all
  published models; DeepSeek-V4.1-Flash, which has no template, takes the same words.
- NemoChonk: an upload to the expert cache that fails halfway no longer leaves experts that both a card and the host
  compute.
- NemoChonk on CUDA: the picture encoder's weights, when they are not stored as f16, could be overwritten while the card
  still read them.

### Changed
- `q8_2f` and int8 models on Tesla V100 and other Volta cards: the 8-bit tiles run on the FP16 tensor cores, inputs in
  22 bits (`CMF_HYB_WMMA=exact`, the default; `auto` takes 5 to 16 rows in 11 bits and is faster with a drafter, `0` is
  the former path). A single row is unpacked directly, and the prompt's weights are expanded with whole-line writes on
  every card. NemoChonk keeps its own 8-bit kernels.
- NemoChonk: the host computes its experts with AVX-512 where the processor has it (`CMF_HOST_AVX512=0`: AVX2, the same
  results), and `q2tp` experts use all host threads and are uploaded in the background like the `q4tp` ones.

### Added
- `CMF_NC_PIN=P` for NemoChonk with more experts than the cards hold: the P % most used experts of each layer stay on
  the cards and leave the page cache, which keeps the experts the host computes (off by default).

## [0.9.57] — 2026-12-20

### Fixed
- CUDA: one build works with the CUDA toolkit 12 and 13. With 13 alone NVRTC and cuBLAS were not found under their new
  names, and the model ran on the CPU until the engine was rebuilt for that toolkit. They are now also looked for in the
  toolkit's own folder (`CUDA_PATH`, `CUDA_HOME`, `/usr/local/cuda`).
- CUDA: a toolkit newer than the driver within one major version, such as 13.2 on a driver of 13.0, no longer sends the
  model to the CPU: when the driver refuses the PTX, the kernels are compiled to the card's own code.

## [0.9.56] — 2026-12-20

### Added
- Muse Glimmer 1.5 30B reads pictures: `muse-glimmer-1.5-30b.vision.cmf`, the release's vision encoder (50 blocks, f16),
  serves every quant, is found beside the model (`CMF_MUSE_VISION` names another path) and is written by
  `cortiq convert --vision-sidecar`. `cortiq run --image` and `cortiq serve` (OpenAI `image_url` parts) take any number
  of pictures, up to 4 096 tokens each (`CMF_MUSE_IMAGE_MAX_PIXELS`). The encoder runs on CUDA and Vulkan; it stays on
  the card when there is room beside the model, else its blocks pass through two slots (`CMF_MUSE_VISION_KEEP=0|1`).
  On an NVIDIA L4 it takes 0.06 s for a picture of 187 tokens and 2.3 s for one of 4 028 on CUDA, 0.10 s and 2.7 s on
  Vulkan.
- Web chat: pictures for a model that sees, by the clip button, drag and drop or paste.
- Qwen4-35B-A3B through Metal: pictures from the `.vision.cmf` file, and the DFlash 2 drafter from the `.dflash.cmf` file
  beside the model (unasked on an M5, elsewhere through wgpu with `CMF_DFLASH=1`).

### Changed
- NemoChonk on several cards with experts in host memory: Flash `q4tp` on four Tesla V100 goes from 16.8 to 48.2 tok/s
  on four fixed prompts, and gives 38.1 on prompts its routing profile has never seen. The host's experts are split
  between all threads and computed four rows at a time with FMA; a layer's experts are chosen before its attention
  projection; lookahead prefetch is off by default (`CMF_NC_PREFETCH=1` turns it on); the expert cache forgets twenty
  times more slowly (`CMF_NC_CACHE_AGE`); with a routing profile the cache slots follow the layers' use
  (`CMF_NC_DYNAMIC_SLOTS`). `CMF_NC_STAT=1` prints where a step's time goes.
- NemoChonk on Volta cards: the 8-bit matrices run on the tensor cores too, the experts' tensor-core kernel is rewritten
  (twice as fast, and its input is no longer rounded to FP16), and the shared experts lie on the cards beside the first
  (`CMF_NC_SPLIT_SHARED=0`: on the first, as before). `CMF_NC_KT=N` with `CMF_KT_LINE=1` prints a step's kernels.
- Qwen4-35B-A3B on an Apple M5 (macOS 26, Metal 4): a prompt goes through the GPU's matrix units in one command buffer a
  chunk. With 10 GPU cores and `q4tp`, a prompt of 6 000 tokens is read at 540 to 610 tok/s (132 in 0.9.37).
  `CMF_QWEN_M4=0` turns it off, `CMF_QWEN_M4=1` asks for it on an M3 or M4, where it is not measured.

### Fixed
- `cortiq serve` takes requests of up to 64 MB on the chat, completions and Responses addresses; from 2 MB on, about two
  photos in a conversation, they were refused.
- `capabilities.vision` is true for LFM3-VL and SenseNova files too.

## [0.9.55] — 2026-12-19

### Changed
- Muse Glimmer on Vulkan: the rows of a draft round's verify go through the plain token's attention, side by side
  (`CMF_BATCH_DEC=0|1`), and the drafter takes a long prompt's last rows 512 at a time instead of 64.
- Muse Glimmer's drafter is sent to rest after six rounds slower than plain tokens, not three, and first for 16 tokens,
  not 32. On an L4 through Vulkan the two changes together take code after a prompt of 16 384 tokens from 12.0 to
  18.3 tok/s (q4tp) and from 13.0 to 16.8 (q2tp).

### Fixed
- Engine tests that failed on an NVIDIA card through Vulkan: a Qwen4 loop test and an 8-bit GEMM test held matrix units
  with f16 operands to an f32 bound, two verify kernels were asked for equal bits, and three `nvg_dev` tests ran beside
  others that switch `CMF_GPU`.

## [0.9.54] — 2026-12-19

### Added
- NemoChonk (`mistral_large5`, Flash 422B-A24B and Nano 95B-A7B): conversion to `q4tp`, `q2tp`, `mxfp4` and `q8_2f`, the
  engine on the processor, CUDA (one card or several) and Vulkan, images from a `.vision.cmf` file and drafts from a
  `.mtp.cmf` file beside the model, prompt-lookup drafts, TinyLFU expert cache admission, exact AVX2+FMA CPU decode
  (`CMF_NC_CPU_EXACT`), zero-shot lookahead prefetch (`CMF_NC_PREFETCH`, `M=16, min_layer=16`), persistent routing
  profile pre-warming (`CMF_NC_PROFILE` / `CMF_NC_PROFILE_SAVE`), entropy-weighted dynamic VRAM slots
  (`CMF_NC_DYNAMIC_SLOTS`), adaptive MTP depth (auto-clamped to `K=1` under CPU Tier-3 overflow), Volta `m8n8k4` FP16
  Tensor Core `spec_verify` (`nc_q4tp_wmma_8` with dynamic per-group FP16 `amax` scaling), and a `Q4TiledP` CUDA
  fixture test (`cuda_q4tp_cache_wmma_prefetch_spec_parity`). Full Flash `q4tp` on four Tesla V100: `5.0–5.8 → 14.2 tok/s`
  on code (LRU → TinyLFU + WMMA), `7.3 → 11.6` (`CPU_EXACT=1`) `→ 12.4 tok/s` (+`PREFETCH=1`), and `13.8` (cold)
  `→ 25.7` (warm profile, uniform slots) `→ 28.3 tok/s` (warm profile + `DYNAMIC_SLOTS=1`, `K=1`; byte-identical
  greedy output across `WMMA=1/0`, `SPEC=1/0`, `K=1/2`, and warm/cold profiles); `52.7 tok/s` on `bench --core`.
- Mistral's Tekken tokenizer (`tekken.json`); the server reads its `[THINK]` blocks as reasoning and its `[TOOL_CALLS]`
  as tool calls, streamed or not.
- The server's settings page: drafts by prompt lookup, draft depth, images on or off, the choice of cards.
- Muse Glimmer 1.5 30B (text): `cortiq convert` folds its normalized embedding, sandwich norms and output gate into the
  file, and the CPU, CUDA and Vulkan graphs run it. Its replies decode as `<think>` and `<tool_call>`, so `cortiq run`
  and `cortiq serve` give reasoning, text and tool calls apart. Its DFlash-2 drafter goes beside the file
  (`--dflash-sidecar`) and drafts without being asked to when the card holds both files whole (`CMF_DFLASH=0` leaves
  it out).
  A round verifies as many drafts as the drafter's own scores make worth a row (`CMF_DFLASH_KEEP`). On CUDA its `q8_2f`
  head runs on the tensor cores, read once for all rows of a verify (`CMF_HYB_HEAD_TC=0|1`). On Vulkan its two-bit gate
  and up run on the matrix units in a prompt, as the four-bit matrices do, and read their weights once for four rows of
  a verify (`CMF_BATCH_Q2=0|1`).
- A DFlash drafter on a trunk without a draft head also drafts sampled answers: every verified row is drawn by the plain
  sampler and a draft holds while the draw is it. `CMF_DFLASH_SAMPLE=0` keeps the plain path.
- `cortiq quantize-gptq --calib-chunk-layers N`: a pass goes on from the layer states the pass before left instead of
  running the model again from its embeddings, so every layer runs once whatever the number of passes
  (`CMF_GPTQ_STREAM=0`: as before). The files are the same.
- `cortiq quantize-gptq --codec q4tp --also-output q2tp=PATH`: the q2tp file of the same calibration, for the price of
  one more sweep of its gate and up projections.
- Qwen4-35B-A3B on CUDA: an 8-bit (`q8_2f`) file whose experts do not fit the card keeps them in a cache there instead of
  going to the host: on a Tesla V100 32 GB 2.3 → 74.0 tok/s, 101.4 with drafts (`CMF_QWEN_TUBE_ARENA=1` forces it). On
  Volta the `q8_2f` matrices of a verify run on the tensor cores (`CMF_QWEN_MV_TC=0|1`): four cards 120.1 → 150.7 tok/s
  with drafts.

### Changed
- CUDA cards before Ampere: the prefetch of `hyb` kernels is off by default, for every model.

### Fixed
- Chat templates that pass a bare `a if b else c` as a keyword argument (`namespace(name=id if id else '')`,
  Muse Glimmer) were refused whole and the prompt fell back to ChatML. minijinja 2.24 reads them.
- Logits read back from a GPU graph were soft-capped without the model's logit multiplier, and models with a multiplier
  alone (Granite) were sampled from unscaled logits there. Greedy answers of those models were not affected.
- `cortiq quantize-gptq` on a GPU: the calibration model's weights leave the card before the folds. Those of a 30B had
  filled 24 GB by the sixth pass, and the widest matrices were inverted on the host for minutes each.
- The same calibration with `--calib-chunk-layers`: the layers past the card's budget ran on the host although a pass
  holds only its own few. On an L4 (24 GB) the last 14 layers of a 30B take 9 s a window instead of 23 and more.
- Table memory: an unknown Russian word with "ё" was named twice in a refusal, the second time with "е".

## [0.9.53] — 2026-12-18

### Added
- `CmfModel::try_update_header_append`: a header edit that looks at the current header under the writers' lock and may
  refuse, without a byte written.

### Fixed
- Embryo on Metal and CUDA: with two pipelines of one file that both keep a probe's head (`Pipeline::set_probe_keep`), one
  could start from the head of the other and return its vector. 0.9.52 gave them one model on the card, and the kept head
  was told apart by the model only; now it belongs to the pipeline that made it. A server with one such file was not
  affected; a server that held two copies of the same weights (a file and its taught copy) with a router in each was.
- A pasted table: a row glued to a code fence (three backticks and `River,18,27` on one line) disappeared with the fence,
  and the rest of the table was added up. Only a fence alone on its line is skipped now; every other line reaches the
  engine, which refuses a damaged row.
- Two hosts that save the memory of one file at the same moment: both reported success and one edit was lost. The file is
  now compared and written under one lock, and the second host is told that the file has changed. Between processes this
  holds on Linux, Android, macOS and iOS; on Windows within one process.

## [0.9.52] — 2026-12-18

### Added
- The one-file memory behind the C ABI: `cortiq_chat` and `cortiq_chat_messages` answer from the file's cards and from
  the tables of an open project, and `cortiq_memory` lists, teaches, revokes and saves them, so that a phone app can use
  the file as `cortiq serve` does ([guide](crates/cortiq-ffi/README.md#memory)). The same calls for Rust:
  `cortiq_engine::chat_memory::ChatMemory`.
- The quantity skill runs on F16 weights too: a mapped F16 matrix takes one factor per column for the length of a question.

### Changed
- Embryo on Metal, Vulkan and CUDA keeps one copy of its weights per card, whatever the number of slots and probes, reads
  it straight from the mapped file and frees it with the last pipeline. Each pipeline had its own copy on the host and on
  the card, and it stayed there after `cortiq_free`. `cortiq serve` on an M4 after a chat and a tool request: 3.3 → 1.3 GB
  with the Q8 file, 5.8 → 1.9 GB with F16, the same answers.

### Fixed
- Table memory answered questions about properties the table does not hold: "Which hotel has the cheapest rooms?" returned
  the hotel with the fewest. A superlative or comparative of a property, the size of the counted things ("the largest
  apples") and a look-alike of a column ("pears" for "apples") are now refused as `unexplained_words`. A question that does
  not say what to count ("Which school is the largest?") gets the new `unnamed_quantity` with the table's columns.
- Table memory: a preview, a lesson and an answer now read the question through one check. `cortiq memory learn` stored a
  question with a condition the table cannot apply ("... if it rains"), and that very question was then refused.
- A confirmed lesson for a method the topic already has adds its new words to it, and the earlier words stay. Before, the
  refusal offered to confirm the unknown word, and the lesson failed with `method already exists`.
- `Book::open` refuses word vectors made before a topic was taught. It only noticed removed topics, so a new one was
  reported as `absent_topic`. `cortiq serve` was not affected: it reads the file once.
- A question too long for the quantity skill (128 tokens with the column names) is refused with `question_too_long`.
  Before, the skill was left out without a word; a question over 64 words ended in an error instead of an answer.

## [0.9.51] — 2026-12-18

### Added
- One-file Embryo (#269): an opt-in extension of the CMF header holds exact cards, client tool schemas, the agent
  prompt and live checks beside the unchanged weights. `cortiq memory pack/remember/tool/list`, `cortiq agent` and
  `cortiq selftest` work on that one file; a tool call is a proposal and never runs a command
  ([guide](docs/hf/embryo-340m/ONE.md)).
- Table memory (#269): show one question with its table and confirm the result, and the method is stored in a new copy
  of the file (`cortiq memory learn`). Later questions in English or Russian, with other rows and column order, find
  the method by the table's columns and the model's own activations, and the engine computes the answer
  ([guide](docs/hf/embryo-340m/FIELD.md)). On three panels with 78 taught methods: 204 of 234 new questions answered
  right, 30 refused, no wrong call; all 86 questions with an extra condition refused.
- A question with a word the file does not know is refused with that word and, when it could be read, with the operation
  and column (`words`, `reading`), so that a client can ask the user to confirm it.
- The DTG-MA quantity skill: a soft mask of 245 KB over the neurons of all 16 layers tells "how many groups", "how many
  per group" and "how many in all" apart. The weights are neither changed nor copied; the mask is on for one question.
  On the 80 published questions it answers 63 right and 4 wrong and refuses 13; the earlier heads alone gave 61 and 13.
- `cortiq serve` answers such questions over `/v1/chat/completions` when `CMF_FIELD_PROJECT` names a project of the
  file: as plain text for a message with a question and a pasted table (commas or tabs), or as a proposal of the single
  function `embryo_table`. `scripts/hermes_field.py`
  connects it to Hermes. The pasted table is also answered when the client offers its own functions, as an agent does
  with every message.

### Fixed
- Task router: functions offered in the standard `tools` field are now part of the system text a request is routed on, as
  the file's chat template writes them. Before, only a list typed into the system message reached the function-calling
  task; with `tools` the backbone answered (Embryo-340M: 34 of 34 sample requests now give the benchmark's own calls).

## [0.9.50] — 2026-12-17

### Added
- DeepSeek-V4.1-Flash reads pictures on CUDA (#266): the vision tower and aligner run on the card in bf16 (f16 on
  compute capability 7.0) with tiled flash attention and a chunked MLP; on cards of 24 GiB or less the weights stream
  through pinned buffers and leave the card after the picture. On an L4 held to 16 303 MiB a picture takes 0.59–0.63 s
  instead of 63.7 s on the CPU. `CMF_DSV41_VIT_CUDA=0` keeps the CPU encoder.
- [Embryo-340M Tool Lab](spaces/embryo-340m/README.md) (#268): editable table probes with separate tool and answer
  checks, a fixed-feature FCD field-selection replay, and [documented benchmarks](docs/hf/Embryo-340M-cmf.md).

### Performance
- DeepSeek-V4.1-Flash on cards of 24 GiB or less (#266): 64 call slots, wave prefill, the CPU host tier for decode
  misses and asynchronous q2tp hot promotion by default (`CMF_DSV41_HOST=1`, `CMF_DSV41_RAM_RAW=1`,
  `CMF_DSV41_HOST_EXACT=0`, `CMF_DSV41_HOT=2`, `CMF_DSV41_HOST_ROWS=8`; each variable still overrides). On an L4 held
  to 16 303 MiB with `dsv41-1214-code-q2tp.cmf`: 786–796 experts pinned instead of 418, a 41-token prompt 1.68 → 4.25
  tok/s, decode 2.23 → 3.93 tok/s. Opt-in zero copy: `CMF_DSV41_ZERO_COPY=1`. `CMF_CUDA_CARD_MB` caps the card size
  used for placement.
- q2tp on x86 CPUs (#266): AVX2 unpacks the 2-bit codes in registers and takes four rows per activation load; batched
  q2tp prompt products on the host. A 256-bit AVX-512 VNNI path is opt-in (`CMF_Q2TP_AVX512=1`): slower than AVX2 on
  a Cascade Lake Xeon.

### Fixed
- `cortiq serve` with a Qwen4 MoE file or layers split across several CUDA cards keeps one slot (#265): further slots
  could not fit a second copy of the experts and fell back to the CPU. A client that disconnects now cancels its
  prompt or decode at once.
- `cortiq serve` Responses API (#267): the stored responses and conversations are bounded by memory as well as by
  count, each kind within 128 MiB by default (`CMF_RESPONSES_STORE_MB`), oldest first. A picture sent as a `data:` URL
  was kept whole, and every response of a `previous_response_id` chain kept the chain's history again, so 1 024
  stored responses could hold gigabytes. The explanatory comments `openai.rs` lost when #264 moved the chat
  preparation into `prepare_chat` are back. `docs/SERVER.md` lists the Responses and Conversations endpoints
  (EN/RU/ZH).

## [0.9.49] — 2026-12-17

### Added
- `cortiq serve`: the OpenAI Responses and Conversations APIs (#264). `POST /v1/responses` runs on the same pipeline as
  `/v1/chat/completions` (chat template, tools, router and lookup, pictures): plain JSON, SSE streaming with ordered
  `sequence_number` events, `background: true` with `POST /v1/responses/{id}/cancel`, `previous_response_id` and
  `conversation` chaining, `instructions`, `tools` / `tool_choice` with `function_call` / `function_call_output`
  items, `text.format` (`json_object`, `json_schema`), `reasoning` and `input_image`. Also
  `POST /v1/responses/input_tokens`, `GET`/`DELETE /v1/responses/{id}`, `GET /v1/responses/{id}/input_items`, and
  `POST /v1/conversations`, `GET`/`DELETE /v1/conversations/{id}`, `GET /v1/conversations/{id}/items`. Stored
  responses and conversations live in memory, the newest 1 024 and 256 (`store: false` keeps a reply out).
  `/health` reports `capabilities.responses`; the web UI shows the `/v1/responses` address and a Responses API example
  (EN/RU/ZH).

## [0.9.48] — 2026-12-16

### Added
- Qwen4-35B-A3B reads pictures (#262): `qwen4-35b-a3b.vision.cmf`, the model's Qwen3-VL vision encoder (27 blocks, f16),
  is found beside the model (`CMF_QWEN_VISION` names another path) and is written by
  `cortiq convert --vision-sidecar`. `cortiq run --image` and `cortiq serve` (OpenAI `image_url` parts: `data:` URL,
  `http(s)://` link or a server path) take pictures on CUDA and on the CPU; a Vulkan/Metal run refuses them.
  Pictures are resized as Qwen's processor does it (`CMF_QWEN_IMAGE_MAX_PIXELS`, 1 048 576 by default) and placed with
  interleaved M-RoPE positions (a per-card position table read by the CUDA rope kernels, CUDA graphs stay on). On a
  card the experts fill, the encoder borrows about 2 GB of the expert arena and gives it back with the prompt
  (`CMF_QWEN_VISION_KEEP`). Checked against transformers in f32: encoder output cosine 1.000000, positions identical to
  `get_rope_index`. On an RTX PRO 6000: a 1600×1200 picture in 0.48 s (0.79 s held to 16 GB), decode after it as fast
  as after text.
- Qwen4-35B-A3B on several CUDA cards with DFlash 2 (#263): the drafter's taps travel between the cards
  (`CMF_QWEN_MULTI_DFLASH=0` keeps multi-card stacks on MTP); `CMF_DFLASH_ANY_TRUNK=1` lets a DFlash sidecar converted
  for another file of the same model draft for this one.
- Web UI (#263): the cards of a multi-GPU pipeline (architecture, layers, resident memory, P2P/NVLink, load,
  temperature, power), card choice in Settings, and `capabilities.vision` for Qwen4 with its vision encoder; EN/RU/ZH.
- DeepSeek-V4.1-Flash on compute capability 7.0 (`Tesla V100`) and across several CUDA cards: software bf16 paths,
  emulated/bypassed decode-row mma (`CMF_HYB_VDOT`, `CMF_HYB_VRAW`), peer expert cards with weighted dealing
  (`CMF_DSV41_DEAL`), prompt calls running experts where held (`CMF_DSV41_SPREAD`), per-pick telemetry
  (`CMF_DSV41_STATS`), exact FP32 AVX2/FMA3 host tier kernels (`CMF_DSV41_HOST`, `CMF_DSV41_HOST_AVX2`,
  `CMF_DSV41_HOST_FMA`, `CMF_DSV41_HOST_BATCH`) plus bitwise-ordered multi-row AVX2 for `HOST_FMA=0`, explicit
  `CMF_DSV41_RAM_GB` / `CMF_DSV41_RAM_RAW` / `CMF_DSV41_UNIQUE`, overlapped host-input DtoH transfer, async
  conversation promotion cache (`CMF_DSV41_HOT`, opt-in `CMF_DSV41_REMOTE_LRU`), file-order GPU/RAM loading with
  page-cache eviction (`CMF_DSV41_EVICT_LOADED`), sequential OS tail warming (`CMF_DSV41_TAIL_WARM_GB`), parallel
  cold-disk pre-faulting (`CMF_DSV41_DISK_PREFAULT`), and spike-resistant `DSpark` adaptive pricing.

### Performance
- Qwen4-35B-A3B `q8_2f` on Tesla V100 (compute capability 7.0, #263): the QSA decode kernels and full-step CUDA graphs
  run on Volta; layers whose experts are all 8-bit tubes keep routing on the card (`CMF_QWEN_TUBE_LEAN`, on by
  default on every card) through low-shared-memory `__dp4a` tube kernels (`CMF_QWEN_TUBE_DP4A`); `__dp4a`
  hyper-connection kernels and batched prompt tube expansion on Volta. On 4× Tesla V100-SXM2 32 GB (512 greedy
  tokens, 16K-token prompt; conversation / JSON / prose): plain decode 89.4 → 95.4 tok/s and prompt 4 841 → 5 783
  tok/s, MTP 133.6 / 161.9 / 124.7 → 141.4 / 175.8 / 143.4 tok/s, DFlash 2 145.6 / 269.8 / 131.3 tok/s; on 2 cards
  DFlash 2 151.6 / 290.6 / 139.9 tok/s. Perplexity unchanged (prose 5.367 vs 5.375, code 5.631 vs 5.649).
- DeepSeek-V4.1-Flash-1214 (full 400.5 GB `q4tp` float, `CMF_DSV41_HOST_EXACT=1`, `CMF_SDOT=0`, greedy 256 tokens) on
  4x Tesla V100-SXM2 32 GB + 14-core Xeon E5-2690 v4 (184 GB DDR4-2400): `4.2 tok/s` baseline → `8.2 tok/s` (AVX2 +
  `UNIQUE`) → `11.0 tok/s` (`RAM_RAW + RAM_GB=105 + CALL_SLOTS=256 + DEAL=0.4`) → `12.7 tok/s` (`13.6` warm,
  `HOST_FMA + RAM_GB=128 + HOT=2`) → `13.8 tok/s` (`DSpark` `CMF_DSV41_SPEC=auto`) → `16.4 tok/s` (file-order load +
  tail map) → `19.2 tok/s` (`TTFT 298.3 s`, `TAIL_WARM_GB=14`, `DISK_PREFAULT=0`) → **`19.5 tok/s`** (`21.6–23.3` warm
  chunks, **4.64×**, with `CMF_DSV41_TAIL_WARM_GB=14` + `CMF_DSV41_DISK_PREFAULT=1`); on Xeon, exact FP32 `q4tp` host
  dispatch improves from `1.405 ms` to `0.512 ms` (`36.0 GB/s` DDR4 saturation).

## [0.9.47] — 2026-12-15

### Added
- Qwen4-35B-A3B CUDA decode, DFlash, and 16 GB prompt/DMA optimizations, on by default (measured on Blackwell; the FP16
  tensor-core kernels from compute capability 8.0): full-step CUDA
  graph capture (including PLE, QSA, head, DFlash drafting, and batched settle), FP16 tensor-core matvecs and
  FP16-activation NVFP4 experts with fast dequant, fused router/units kernels, and GDN PDL prefetches; plus layer-major
  2 048-token prompt prefill, lean scratch, host expert registration, and overlapped prompt/decode transfers on 16 GB
  cards. On an RTX PRO 6000 (zero tuning flags): whole-card decode reaches 480, 1 130 and 371 tok/s (up from 387, 648
  and 276) with 16.7K/33.4K prompts at 19 847 / 19 675 tok/s; under `CMF_CUDA_CARD_MB=16303`, warm decode reaches
  435, 1 009 and 339 tok/s (413, 996 and 329 cold, up from 316, 558 and 247) with 16.7K/33.4K prompts at
  13 532 / 14 355 tok/s (up from 5 607) and 15.7 GB peak (`16 070 MiB`, 0 OOM). Perplexity (4×1 024 windows):
  5.452 / 5.671 (`CHUNK=8`) and 5.432 / 5.671 (`CHUNK=4096`).
- Qwen4-35B-A3B on a 16 GB CUDA card. The expert arena sits in virtual memory and gives slots to the attention caches
  as they grow (`CMF_QWEN_ELASTIC=0` keeps it whole). The routing profile beside the file chooses the experts the arena
  starts with. `CMF_CUDA_CARD_MB` plans for a smaller card than the one present. An RTX PRO 6000 held to 16 GB decodes
  the three test texts at 316, 558 and 247 tok/s, up from 259, 467 and 231, and reads a 16 700-token prompt at 5 607
  tok/s, up from 4 800.
- Decode windows on the tensor cores: q8_2f matvecs in TF32 (`CMF_QWEN_MV_TC`), NVFP4 experts in BF16
  (`CMF_QWEN_EXP_TC`, `CMF_QWEN_EXP_TC_TILES`) and the hyper-connection mix in TF32 (`CMF_QWEN_HC_TC`). They are on by
  default for Qwen4-35B-A3B on Blackwell. With every expert on the card: 387, 648 and 276 tok/s instead of 330, 572 and
  260. Perplexity through 8-row windows: 5.448 against 5.434 on text, 5.655 against 5.670 on code.
- `CMF_QWEN_ZERO_COPY=1 CMF_QWEN_ZC_SWAPS=1` (off by default): the windows stay on the card as CUDA graphs, misses are
  read in place, and the hottest misses swap into the arena between windows on side streams.

## [0.9.46] — 2026-12-15

### Added
- DeepSeek-V4.1-Flash on CUDA: every layer and the head on the card. What the card cannot hold of the routed experts
  streams through slots of one expert each, a RAM tier of page-locked host memory and the file behind them. The
  file's DSpark stages draft tokens when the card has room for them. Under `CMF_GPU=wgpu` (Vulkan) the same stack runs
  as one device pipeline, drafts included. `CMF_DSV41_ROWS`, `CMF_DSV41_CTX`, `CMF_DSV41_SPEC`, `CMF_DSV41_PROF` and
  `CMF_DSV41_CARD_TRACE` are in `docs/CUDA.md`.
- DeepSeek-V4.1 Engram tables as E2M1 nibbles under their E8M0 scales: 104 GB instead of 203 for the two tables, a
  row's cosine to the source 0.994. The loader tells the two layouts apart by the row width.
- DeepSeek-V4.1 on a streaming card pins experts in the slots a call does not need, the hottest first by the routing
  profile beside the file (`<file>.profile`, the layout of Qwen4's `CMF_QWEN_PROFILE`; `CMF_DSV41_PROFILE` names
  another), and the RAM tier holds the next ones; without a profile every layer gets an even share. An RTX PRO 6000
  runs the 128-expert cut at 60.7 tok/s instead of 11.5 and starts in 9 s instead of 1204; an A100 40 GB with 83 GB
  RAM runs a 128-expert q2tp-v2 cut at 8.8 tok/s, 6.7 without the profile (`CMF_DSV41_PIN=0`: the slots a cache of
  the last picks, as before). Such a card leaves the DSpark drafter out unless asked (`CMF_DSV41_SPEC=N`, or `auto`
  for the count the timed rounds pick): with the 192-expert cut 63.7 tok/s without it, 52.8 with it.
- `cortiq quantize-moe --calib` takes a `.u32` file of token ids as they are.
- `cortiq serve`, the page `/test`: a test of the model on this computer. Writing speed on three texts, reading speed on
  texts of 1 000 to 64 000 tokens with a fact to find, ten tasks with known answers, the wait in everyday jobs; a picture
  of the result, a report to copy, the last ten runs.
- The page `/settings`: instructions, thinking, sampling and the reply limit change at once; the context window, answers
  at a time, device, device memory, drafts, compact memory, threads, skill and the model itself change with a restart the
  server makes by itself, on the same address. Values that do not work give way to the ones before. They are kept for
  each model; flags and `CMF_*` variables work as before and are stronger. `--no-saved` starts without them,
  `--allow-settings` lets other computers change them.
- The chat takes text files, shows how much of the context the talk takes and saves it to a file.
- `GET`/`POST /v1/cortiq/settings`, `POST /v1/cortiq/restart`.

### Fixed
- DeepSeek-V4.1-Flash-1214's chat encoding: a control token spelled inside a caller's text is ordinary text, as in
  the 1214 reference; an assistant's own grounding marks and real images stay control tokens.
- `moe-defrag` cuts DeepSeek-V4.1's routing bias for image rows (`expert_bias_vl`) together with the experts.

## [0.9.45] — 2026-12-14

### Added
- `--quant nvfp4` (dtype 22): the experts of a mixture as NVIDIA NVFP4, the rest as the `q4tp` profile. On compute
  capability 12.0 the CUDA backend multiplies them by the FP4 tensor cores straight from the file's bytes.
- A DFlash 2 drafter for Qwen4-35B-A3B on CUDA: `<model>.dflash.cmf` beside the file is loaded and drafts a block a round
  (`CMF_DFLASH_PICK=mtp` keeps the MTP head).
- Sampled requests draft on the CUDA card too: the sampler draws at each row of the window.
- `cortiq serve` ends its start with one framed block: the addresses to open in a browser and the settings to enter in
  ZCode, Cline, Open WebUI or another OpenAI-compatible program (base URL, API format, key, Model ID, context window,
  recommended reply limit). Every value is the running server's. Speech, embedding and decision servers print their own.
- A new web interface in English, Russian and Chinese, light and dark, for a wide window and a phone; it loads nothing
  from other sites. Pages: overview (speed of the last answers, requests, device memory), chat (streamed, reasoning
  apart, Markdown and code), `/api-monitor` (the last 200 requests: client, result, tokens, speed, errors; never their
  texts), `/connect` (settings with Copy buttons, a check of the connection, examples).
- `GET /health` (state as JSON), `GET /v1/cortiq/overview`, `GET /v1/cortiq/requests`.
- An unknown address answers 404 with the likely one: a base URL without `/v1` is told so.
- [docs/SERVER.md](docs/SERVER.md) in English, Russian and Chinese.

### Performance
- Qwen4-35B-A3B on an RTX PRO 6000 Blackwell against 0.9.44, the same `q4tp` file and prompts, greedy, `cortiq serve`:
  a chat with thinking 302 → 384 tok/s in conversation, 414 → 717 on JSON, 265 → 285 on prose with the DFlash 2 drafter
  (340, 458 and 301 with the MTP head, which 0.9.44 drafts with); a prompt of 33 400 tokens 8 159 → 16 927 tok/s, and
  17 335 with the `nvfp4` file. Perplexity on windows of 16 384 tokens stays where it was. Tables in `docs/CUDA.md`.
  - A prompt's sparse attention runs over the blocks that eight queries keep together, its gated delta rule on tensor cores
    16 tokens a step, its hyper-connections fold in the launch that makes them.
  - Kernels ask for their weights before they wait for the one ahead (programmatic dependent launch, on by default from
    compute capability 12.0).
- The same file on an L4: a prompt of 33 400 tokens 1 438 → 2 458 tok/s; decode with the MTP head
  89 → 90, 123 → 117 and 80 → 76 tok/s on the three texts (a round takes 22 ms in both, the replies differ), without
  drafts 56 in both. Memory and perplexity stay where they were.

### Changed
- `GET /v1/models` names the model by its file and adds its context window and the recommended reply limit. The server
  still accepts any model name.

### Fixed
- A greedy chat with thinking off drafts on CUDA again. It bars the reasoning fences, and barred tokens kept the drafts off:
  0.9.44 decodes it at 56 tok/s on an L4 and at 183 on an RTX PRO 6000 Blackwell, now at 78–120 and at 269–592.
- A reply cut at `max_tokens` finishes with `"finish_reason": "length"`, the API's word, instead of `"max_tokens"`.

## [0.9.44] — 2026-12-13

### Performance
- Qwen4-35B-A3B (q2tp, 26 GB) on a phone whose RAM holds a sixth of the file. iPhone 16 in the app, 6 threads, against
  0.9.43: 2.9 instead of 1.0 tok/s, and the first token of a 38-token question after 9 s instead of 37. A prompt of 519
  tokens takes 46 s, one of 1 054 tokens 101 s.
  - The host reads a prompt layer by layer, 256 tokens at a time (`CMF_QWEN_HOST_CHUNK`; 1 = token by token), so a
    layer's weights and the experts the tokens share come off the disk once a chunk.
  - Where the file is larger than the RAM, the routed experts are asked for before they are computed, by threads of
    their own (`moe_read`; `CMF_MOE_READ=0` leaves it to the page faults).
  - The half-precision matrices (hyper-connections, router) stay in the mapping when no device is in use: 1.4 GB less
    memory, and a kernel that takes a tenth of the time.
- 2-bit weights (q2tp) on ARM: four groups of 32 a step and four prompt columns a pass. A prompt's products take the
  integer path of the decode; they went through a scalar loop before.
- The experts of a prompt chunk are handed to the threads one at a time.
- The same model on Android (Snapdragon 778G, 8 GB, 4 threads, in the app): 2 tok/s instead of 0.28, and the first
  token of a 37-token question after 7.5 s instead of 102-129.
  - What every token reads (mixers, routers, hyper-connections, the head) moves to memory of the process's own, up to a
    quarter of the RAM (`CMF_MOE_KEEP`, MB; 0 = none). Linux drops the pages of a file that were read longest ago, and
    read all 2.4 GB of them again for each token.
  - While a layer computes its experts, the disk reads the ones the next layer is likely to pick (`CMF_MOE_GUESS=0`
    turns it off; off on iOS, where it gained nothing). Three in four are right.
  - The rows of the n-gram tables are named to the kernel before the first layer runs.
- Turbo files on phones and ARM servers. The same phone, in the app, against 0.9.43; the first token of a 4 096-token
  prompt, and the speed of the answer after it:

  | file | first token, s | answer, tok/s |
  |---|---|---|
  | SLM4ALL-v1 q4tp | 19.7 → 14.6 | 58 → 78 |
  | SLM4ALL-v1 q8_2f | 16.8 → 14.5 | 53 → 63 |
  | SmolLM2-360M q4tp | 35.0 → 24.0 | 30 → 40 |

  iPhone 16, 6 threads: SLM4ALL-v1 q8_2f at 4 096 tokens 5.5 → 3.7 s and 172 → 222 tok/s, SmolLM2-360M q4tp at 1 024
  tokens 2.4 → 1.7 s and 94 → 121 tok/s.

  - The kept rows are read in half precision where the core counts in it (`FEAT_FP16`), instead of widened to f32 first;
    `CMF_O1_HALF=0` keeps f32. The loss over 2 047 tokens of a book is the same to 0.001 (2.979 against 2.978).
  - The heads of a K/V group read its rows together. Each head went over them alone, and a token waited for memory.
  - 4-bit weights (q4tp): four groups of 32 a step for one column, two rows by four columns for a prompt, the scales of
    eight rows at a time. One A78 core: 4.7 → 9.8 G weights/s for a token, 18.9 → 32 for a prompt.
  - SiLU and the split of the activations to eight bits are vector loops.

### Removed
- `CMF_Q4TP_V1`, the earlier ARM kernel of q4tp prompts.

## [0.9.43] — 2026-12-13

### Performance
- Prompts on ARM without Accelerate (phones, ARM servers). On a Snapdragon 778G in the Android app, 4 threads, against
  0.9.42: the first token of a 1 024-token prompt after 27 s instead of 57 s (SmolLM2-1.7B q4tp), 7.2 instead of 12.2
  (360M q4tp), 3.2 instead of 5.2 (SLM4ALL-v1 q8_2f). The products of the weights hold the same bits, and the
  greedy answers of the six models compared are the same text.
  - The columns of a prompt chunk are taken in panels that stay in the first cache (`arm_panel`), for q4tp, q8 and the
    float activations of Embryo; two q4tp rows are unpacked once for four columns.
  - The attention of a chunk packs both sides into strips for an 8×12 kernel, 256 terms of the sum at a time.
- Decode on big.LITTLE chips: one worker fewer than there are big cores, since the calling thread computes too. The fifth
  thread had no big core. Snapdragon 778G: SLM4ALL-v1 q8_2f 34 → 58 tok/s, SmolLM2-360M q4tp 24.8 → 36.1.

### Changed
- `CMF_REPACK` is off by default on Android as everywhere else. The second copy of q8 weights made decode slower there
  (SmolLM2-1.7B q8_2f 5.5 tok/s in 4.0 GB, 7.1 tok/s in 2.3 GB without it). `CMF_REPACK=1` brings it back.

## [0.9.42] — 2026-12-13

### Added
- Turbo files for the CPU: a conversation in a fixed amount of memory (`docs/TURBO_CPU.md`). A file with the `o1_host`
  header keeps 1 284 exact rows per layer, in f16, from the first token on: the first rows, a window, rows all layers
  share (the facts, chosen by a fitted score, with the words before them) and rows each K/V head came back to. Files of
  SLM4ALL-v1, SmolLM2-360M-Instruct and SmolLM2-1.7B-Instruct are on Hugging Face; on a GPU they run with the whole K/V.
  - `cortiq far-turbo --cpu-rows window,sinks,shared,own --cpu-weights FILE` writes the header and `--o1 none` leaves a
    GPU with the whole K/V; `scripts/dory/router/host_feat.py` fits the weights. `CMF_O1_HOST=window,sinks,shared,own`
    tries other sizes on any file, `0` is the whole K/V.
  - `cortiq ppl` scores the kept rows beside the whole K/V. The next turn of a chat reads only its new tokens.

### Fixed
- `cortiq bench --core` warms the kernels and the card's clock for prompts of one chunk too, as it did for longer ones: an
  A100 showed 100 ms to the first token of 1 024 tokens and 33 ms of 2 048.
- `cortiq quantize-gptq`: the value projection (`self_attn.v_proj`) is calibrated by the attention each position receives.
  The first token of a window is one sample of 2 048 and takes a large share of every head; unweighted, GPTQ moved the
  rounding error onto it. SLM4ALL-v1 with only V in 4 bits: perplexity 19.99 → 15.94, plain rounding 16.20, q8_2f 15.96;
  the whole q4tp file 24.77 → 19.05. `CMF_GPTQ_VALUE_MASS=0` keeps the old Hessian. A Hessian cache written before
  still holds it. Models calibrated in the wgpu trainer's forward (the Qwen3.5 layout) are not weighed yet.

### Performance
- Small dense Llama models on Metal, measured with SLM4ALL-v1 (135M, SmolLM2-135M's shape) q8_2f on an Apple M4 against
  0.9.41: the first token of a 7 000-token prompt after 1.6 s instead of 8.1 s, of 2 048 tokens after 0.29 s instead of
  1.5 s; decode 261 tok/s instead of 135 at 7 000 tokens, 429 instead of 268 at 512.
  - A q8_2f prompt with a SiLU FFN runs on the GPU. It was read on the CPU (`CMF_METAL_Q82_CHUNK=0` keeps that).
  - The attention of a prompt chunk and of a token keeps its softmax and sums in the registers of one simdgroup a head
    (`gpu_metal/attend_stream.rs`, head widths 32 to 128; `CMF_METAL_ATT_STREAM=0`).
  - A q8_2f token's q|k|v, gate|up|SiLU|down and head are fused passes with the RMSNorm folded into their column field
    (`gpu_metal/q8_fuse.rs`; `CMF_METAL_Q8FUSE=0`, `CMF_METAL_NORMFOLD=0`).
  - Llama stacks up to 1 024 wide keep their K/V in f16 on the card (`CMF_METAL_KV_F16=0` keeps f32) and commit a command
    buffer every 8 layers (`CMF_METAL_CB`).
- Prompts of models with 64- and 128-wide heads over Vulkan on NVIDIA. SLM4ALL-v1 q8_2f on an A100: the first token of a
  2 048-token prompt after 74 ms instead of 662 ms, of 7 000 tokens after 0.30 s instead of 4.7 s.
  - The attention of a whole chunk is one dispatch on the matrix units, for any head group up to eight and for f16 and f32
    caches (`gpu_wgpu/pf_narrow.rs`; `CMF_PF_NARROW=0` keeps the old arms).
  - Every matrix of a q8_2f chunk of 256 rows or more goes to the matrix units; those of fewer than 1 024 rows did not.
  - Such a model reads 1 024 prompt rows a chunk, 512 if its hidden size is over 1 024; it was 128. MiniCPM5-2B q8_2f:
    the first token of 4 096 tokens after 1.4 s instead of 4.5 s.
- A decoded token of a narrow model on CUDA takes 212 launches instead of 481 (SLM4ALL-v1 q8_2f): a matrix's column field,
  the sums of the attention and the RMSNorm after a matrix ride in the launch before them. Matrices and attention outputs
  up to 1 024 wide; `CMF_CUDA_FOLD=0` keeps the launches, `1` folds at any width.
- CPU on Apple silicon: attention-sized matrices of a prompt go to the matrix unit when the batch is long enough, and
  f16 files go there at all. SLM4ALL-v1 reads 512 tokens at 2 436 tok/s instead of 1 734 (q8_2f), 2 851 instead of 1 745
  (q4tp), 2 915 instead of 882 (f16).
- CPU on Apple silicon: a decoded token leaves half of the efficiency cores out of its short jobs: 205 → 329 tok/s on
  SLM4ALL-v1 with other programs running, a 2B model unchanged. `CMF_DECODE_THREADS` sets the number.
- d1 and the LFM3-VL vision tower on Metal: the matrix products go through Metal 4's `matmul2d` (`gpu_metal/tensor_mm.rs`),
  the call that reaches the matrix units in the GPU cores of the M5. On from the M3 and macOS 26;
  `CMF_METAL_TENSOR=0` keeps the simdgroup kernels, which older devices and systems use as before.
  - Measured on an Apple M4, which has no such units: a 640×360 picture with four questions took 875–905 ms and takes
    801–809 ms for q8_2f, 912–929 → 834–838 ms for q4tp, of it the tower 149 → 120 ms. No M5 has been measured yet.
  - Operands are f16 with f32 sums; a row of activations past 2^14 is scaled by a power of two. q8_2f codes and f16
    weights are read from the mapped file, q4tp weights are written out in f16 a GEMM at a time.
  - The FFN's SiLU gate is computed into the operand of the down projection instead of a pass of its own.

## [0.9.41] — 2026-12-12

### Performance
- Ideogram 4.6: the text encoder runs on the GPU (CUDA, wgpu, Metal) instead of the CPU. An image from a detailed JSON
  caption on an RTX PRO 6000 went from 14–15 s to 7.4–7.9 s through CUDA and from 20–21 s to 13.0–13.8 s through Vulkan;
  with 8 CPU cores, from 25.5 s to 8.1 s and from 31.8 s to 14.3 s. `CMF_IDEOGRAM_TE_GPU=0` keeps the encoder on the CPU.
  - `gpu::te_chain` returns the hidden states after the layers it is asked for (`TeChain::taps`) and, with
    `any_codec`, takes projections in any mix of q4tp, q8_2f, q8_row, f16 and bf16, streamed layer by layer.
- Ideogram 4.6 on Metal: the DiT blocks read q8_2f, q8_row and f16 as well as q4tp, so the published files no longer
  fall back to the CPU. A 1024² block takes 1.0 s on an M4 instead of 2.4 s.
- The LFM3-VL vision tower (LFM3-VL, LFM3-Omni, d1) runs on the device in one pass: one upload of the patches, the
  patch embedding, every layer and the projector on the card, one readback of the text rows
  (`gpu::lfm3_vis_encode`; Metal, wgpu, CUDA). Before, only the attention went to the device, one layer at a time.
  - The f16 weights are read as stored: bound in place from the mapped file on Metal, uploaded once on wgpu and
    CUDA. They are no longer widened to f32 in RAM for every request.
  - Every product takes f32 activations. On d1-2B no value of a text row moves by more than 5e-5 of the row's
    largest against the f32 host tower at 880 patches, 2e-4 at 4320, on all three backends.
  - wgpu and CUDA read 16 keys at a time for 32 queries in the tower's attention. The wgpu tower on an Apple M4 spent
    375 ms in the one-query kernel and spends 25 ms in this one.
  - `CMF_LFM3_VL_DEVICE=0` keeps the tower on the host, where a shape outside the kernels also lands.
- d1 keeps the token groups of its number grids between requests (`D1::shared`). Two `box` questions encoded the
  numbers 0–999 again on every request, ~420 ms on an M4.
- d1's text pass (the masked forward over the whole prompt) on Metal, wgpu and CUDA:
  - wgpu on NVIDIA runs its long GEMMs on the matrix units: f16 operands under the panel's own scale, f32 sums.
    580 rows of d1-2B on an A100: 200 → 51 ms for q8_2f, 147 → 43 ms for q4tp. `CMF_D1_COOP=0` keeps the f32 tiles.
  - Metal and wgpu read 16 keys at a time for 64 and 32 queries in the attention, with the set mask, the causal
    window and the key groups of the model. Head widths other than 64 and 128 keep the one-query kernel.
  - The q8_2f GEMM on Metal takes exact weights and f32 activations.
  - The short convolution computes every position at once; it walked them one after another. On the A100 17 → 2 ms
    over Vulkan, and the whole text pass on CUDA 53 → 44 ms.
- d1-2B through `cortiq serve`, one 640×360 picture, two `choice` and two `box` questions (580 tokens), median of 30
  requests after warm-up, before and after this release:
  - Apple M4 (Metal): q8_2f 1692 → 867 ms, q4tp 1617 → 895 ms. The tower takes 302 → 143 ms of it.
  - NVIDIA A100: CUDA 92 ms for both files, the tower 33 ms; Vulkan 154 ms for both files, the tower 58 ms. With the
    tower on that machine's CPU (12 threads) it alone takes 3.4 s.
  - The answers carry the labels of `CMF_D1_DEVICE=0` on both pictures tried.

### Added
- `CMF_D1_PROF=1`: time of d1's text pass by class of operation (attention, convolution, GEMM, norms, query and key
  rotation) on Metal and wgpu, on stderr. Each class goes to the device on its own, so the pass is slower under it.
- `CMF_LFM3_VL_PROF=1`: wall time of the picture path's stages (weights, decode, resize, tower, text pass) on stderr.

## [0.9.40] — 2026-12-12

### Added
- Ideogram 4.6 dev (`docs/IDEOGRAM46.md`): text to image and editing with reference images, one `.cmf` per pipeline.
  - `cortiq imagine-pack <Ideogram-4.6-dev dir>` packs the DiT (block projections `--quant`, default q8_2f), the
    Qwen3-VL-8B language model (`--te-quant`, default q8_2f; the vision tower is not packed) and the Flux2 VAE. The
    q/k rows are reordered into the pair layout of the engine's RoPE kernels, the encoder's `quant_conv` is folded
    into its `conv_out`, and the reference's f32 rotary table is stored.
  - `cortiq imagine` runs it on the CPU, with the DiT blocks on CUDA (q8_2f/q8_row/q4tp/f16 in any mix, rows
    resident for the whole stack, weights that do not fit streamed), wgpu (q4tp/q4t, or q8_2f/q8_row/f16 in any mix,
    rows resident from the first block to the last) or Metal (q4tp). The schedule, the 13-tap text features, the
    reference latents, PIL-exact bicubic resizing and the snapback of edits follow the reference pipeline
    (`--no-snapback` turns snapback off).
  - The text encoder keeps layer 6's `down_proj` at the source dtype by default (`--te-keep`): it writes the
    ~13 000-sized activation channels that a q8 product smears.
  - An f16 DiT stays mapped (`QTensor::from_model_f16_mapped`) instead of an f32 copy: 26 GB of RAM instead of 60.
  - Optional Hive screening of prompts, references and outputs, as in the reference script
    (`HIVE_TEXT_MODERATION_KEY` / `HIVE_VISUAL_MODERATION_KEY`). Nothing is sent without a key.
- wgpu DiT blocks on q8_2f, q8_row and f16 weights (`gpu_wgpu/dit_w.rs`): on matrix units through Z-Image's tiled
  GEMM (`zi_mm`; q8 unpacked on the card into a scratch f16 plane) and, for 256-wide heads, the prompt graph's flash
  kernel without its causal mask; elsewhere a tiled f32 GEMM. Ideogram 4.6 f16 at 1024² on an RTX PRO 6000:
  12.7 s an image through Vulkan, 7.0 s through CUDA.
- `gpu::dit_blocks`: a stack of DiT blocks with the rows resident on CUDA (`lumina_blocks`).

### Fixed
- CUDA one-block DiT path: a weight stays on the card only while a 768 MB reserve stays free (`keep_if_room`);
  before, a model larger than the card pinned every weight and fell to the CPU at the block that ran out of memory.

## [0.9.39] — 2026-12-09

### Added
- Embryo task router: a task trained over the genome's frozen core, served beside the genome in one file.
  - `cortiq-embryo sft --train-only @proj` trains only what a `proj_replace` record may carry (token mixer
    projections, the shared FFN, the experts). The frozen ranges are restored every step and bit-checked before a
    save.
  - `cortiq-embryo skill-bake --task-ckpt T` writes the changed tensors as a `proj_replace` record over the genome.
    It refuses a checkpoint whose core moved. On a `q8_2f` genome the record keeps each trunk tensor's dtype: the
    skill lane is the task's own `q8_2f` export byte for byte, and the backbone stays the genome byte for byte.
  - Router v2 reads the system turn (`router.phi.system`, packer `--phi-system-max N`): a tool list in the system
    message routes the request. `serve` routes `/v1/chat/completions` and `/v1/completions` (system + user) on it.
- `route-eval` reads a row's `"system"`, so a gate measures what the server routes on. `skill-gate --status active`
  with that summary makes the record auto-routable without `--route-include-quarantine`.

### Performance
Embryo-340M on an RTX 3060 (CUDA resident graph):
- The router φ runs in the CUDA graph: the chunk prefill stops after the φ layer (`CMF_EMBRYO_PROBE=0`: the host
  walk). A routed BFCL request went from 1.2–2.7 s to 86 ms.
- The chunk prefill runs the routed experts as GEMMs (`CMF_EMBRYO_CUDA_MOE_GEMM=0`: per-row matvecs): a 64-row
  chunk 28.9 → 11.4 ms.
- The chunk GDN recurrence runs one warp per four value columns, the state in registers
  (`CMF_EMBRYO_CUDA_GDN_WARP=0`: one block per head): 1.56 → 0.11 ms a layer; greedy texts and routes unchanged.
- Where the CUDA graph does not take the router φ (CPU, Metal, wgpu), φ runs through the batched prefill
  (`CMF_PHI_BATCH=0`: one position at a time). The φ probe of a routed BFCL request: 1.70 → 0.47 s on two x86 cores,
  0.9 → 0.35 s on an Apple M4 (Metal), 1.2 → 0.4 s on wgpu over Metal; the same decisions, φ within 4e-7 of the host
  walk. On Metal φ now runs in the resident graph, as on CUDA.

The routed lane continues the router's φ probe (`CMF_PROBE_REUSE=0`: off):
- Every routed record lies above φ's layer, so the probe's layers up to φ go to the lane with their rows and state.
  The lane prefills only the layers above. On the host the state is copied; on the CUDA and Metal resident graph the
  probe's device sequence changes hands, no copy.
- Time to the first token of IFEval requests (the backbone lane of tk4): two x86 cores (the Space) 0.48 → 0.32 s,
  RTX 3060 22 → 20 ms, Apple M4 (Metal) 0.17 → 0.12 s. alpha without a router: 0.32 s, 15 ms, 0.11 s.
- Greedy replies are the same token for token (30 BFCL and 30 IFEval requests, 64 tokens, on all three).
- The `tools` record of Embryo-340M replaces all 16 layers, so its lane still prefills the whole stack after the probe.

The φ probe keeps its walk of the system turn (`CMF_PROBE_HEAD=0`: off):
- The next request with the same system turn (an agent's tool list, a fixed instruction) walks only the user turn.
  On the resident graph the kept head is its whole 64-row chunks, so the rounding matches a walk from position 0.
- An agent's requests (one BFCL tool list, 21 questions): two x86 cores 1.40 → 0.97 s, RTX 3060 50 → 38 ms,
  Apple M4 0.45 → 0.33 s. IFEval requests (a fixed 34-token system turn): two x86 cores 0.32 → 0.25 s, under alpha's
  time; on the resident graph that turn is shorter than a chunk and stays as is.
- Greedy replies are the same token for token (an agent, BFCL and IFEval, 30 each, on all three).

## [0.9.38] — 2026-12-08

### Added
- VoXtream3 ([herimor/voxtream3](https://huggingface.co/herimor/voxtream3)): streaming multilingual text-to-speech
  with voice cloning, on the CPU with no Python.
  - `cortiq voxtream-pack DIR --mimi … --speaker … --output voxtream3-q8_2f.cmf` packs the model, its Mimi codec and
    the ReDimNet2-B3 speaker encoder into one file (`--quant q8_2f` by default, `bf16`).
  - `cortiq tts voxtream3-q8_2f.cmf "text" --lang ru --ref-audio voice.wav --out out.wav` clones the voice of a
    3–20 s recording in any language. `--voice-file v.json` with `--ref-audio` saves the encoded voice (Mimi codes
    and the speaker embedding, under 40 KB); without it, loads it and skips the recording. `--speed` sets the
    target pace in syllables a second (2–6).
  - The text front end is the release's: English with its normalizer (numbers, times, currency, abbreviations) and
    espeak-ng `en-us`, the other espeak-ng languages with its multilingual normalizer. espeak-ng is opened at run
    time (`CMF_ESPEAK_LIB`, `CMF_ESPEAK_DATA`, else the system library). Not ported yet: Arabic, Chinese, Hebrew,
    Japanese, Mongolian, Maltese, Thai and Cantonese (front ends of their own), and RUAccent stress in Russian
    (Russian takes espeak-ng's stress, the release's fallback).
  - Projections keep f32 activations against 8-bit weights. Teacher-forced along a PyTorch float32 run, the acoustic
    codes match on 95.9 / 92.3 % of the steps (English / Russian), against 92.4 / 89.6 % for the release's PyTorch
    bf16 path on CUDA (RTX 3060) and 87.7 / 86.3 % with 8-bit activations.

### Performance
VoXtream3 on a CPU, one sentence (4.3–4.7 s of speech), the model loaded. Google Colab CPU (AMD EPYC 7B12, Zen 2,
4 cores, AVX2), 4 threads: 1.01× real time from the text and the recording, 1.68× with `--voice-file`; the release's
llama.cpp GGUF q8_0 path 0.53×, its PyTorch float32 path 0.14×. One thread: 0.41× / 0.65× against 0.35×.
- On x86, batches of 16 rows and more (prefill, the phoneme encoder, the Mimi encoder) run as q8 GEMM with f32
  activations (`CMF_VX_GEMM=0` turns it off): prefill 0.55 → 0.18 s, phonemes 0.41 → 0.14 s on an i9-11900K.
- Mimi and ReDimNet convolutions, norms and the RVQ search run on the thread pool (the output is unchanged).
- After the first audible frame the Mimi decoder takes 8 frames at a time (`CMF_VX_DECODE_CHUNK`).
- `CMF_VX_PROF=1` prints the time of each stage.

## [0.9.37] — 2026-12-08

### Added
- Qwen4 MoE drafts for sampled requests too. A request with a temperature, or with penalties, used to decode
  without the MTP head. Now each row of the verify window is drawn with the plain sampler, and a draft holds while
  the draw equals it (the scheme of llama.cpp's `common_sampler_sample_and_accept_n`). Every emitted token is a draw
  of the plain sampler from the main model's row, so the output has the same distribution as without drafts.
  Penalties see the drafts accepted earlier in the round. The draw at the row that ends the round is the next token.
  `CMF_QWEN_MTP_SAMPLE=0` keeps sampled requests on the plain path. This runs on wgpu only; CUDA rounds still
  accept by argmax, so sampled requests there decode plainly as before.
  Measured on a MacBook Pro M5 (32 GB) with Qwen4-35B-A3B-OBLITERATED q4tp, `cortiq serve`, temperature 0.7,
  top-p 0.8, top-k 20, two drafts a round: code 35 → 52 tok/s, prose 35 → 45 tok/s.
- Skill bake on the Apple GPU (#239):
  - The resident bake step, the f32t pair and the FFN backward chain run on the M-series GPU through wgpu/Metal.
    `CMF_BAKE_GPU=discrete` opts out.
  - Frozen weights go to the card once, and the host f32 copy is dropped (`CMF_BAKE_FROZEN=0` keeps it).
  - `gemm_nt_coop8` / `gemm_nn_coop8` run on 8×8 f32 simdgroup matrices; `CMF_BAKE_COOP8=0` keeps the f32t pair.
    A MiniCPM5-2B step on an M4 went from 910 to 705 ms.
  - With `--held-tags`, the held perplexity is printed per tag. `CMF_BAKE_BEST_TAG=<tag>` ranks the steps by that
    tag alone.

### Performance
Qwen4-35B-A3B on Apple silicon (wgpu over Metal). Measured on a MacBook Pro M5 (10-core GPU, 32 GB) with
Qwen4-35B-A3B-OBLITERATED q4tp:
- **Backend and memory.**
  - A `qwen4_moe` file now picks wgpu by default on macOS. The native Metal default had kept its MoE on the host:
    decode 8.3 → 23.6 tok/s.
  - The Apple GPU budget is now seven eighths of Metal's working set, up from three quarters. When the whole stack
    fits, the workspace carve-out is dropped, so all 10 408 expert slots stay resident: 23.6 → 33.0 tok/s.
  - Apple GPUs count as 32-lane subgroups (`CMF_QWEN_SG_APPLE=0` turns this off). This enables the
    register-resident GDN scans and the q4tp subgroup matvecs.
- **Prompt: 68 → ~135 tok/s.** Three new kernels:
  - the experts on scalar segment GEMMs (`q4g_sm_gu` / `q4g_sm_dn`, `CMF_QWEN_SM=0`);
  - q8_2f GEMMs on 8×8 simdgroup matrices (`q82_mm_c8`, the layout of llama.cpp's `kernel_mul_mm`, `CMF_QWEN_C8=0`);
  - the hyper-connection pairs on the same matrices.
- **MTP verify window.** Each q8_2f weight is read once for all tokens of the window (`q4t_q82_mvn*`). The window
  also uses `hc3_upfold4qz` and the register-resident GDN scan (`CMF_QWEN_GDN_SCAN1`). Two drafts a round decode
  code at 52–54 tok/s (greedy, `cortiq run`).
- **q4tp trunk** (a file from `requant --quant q4tp-dense`):
  - `q4tp_mvn*` reads a q4tp weight once for a whole window (`CMF_QWEN_Q4MVN=0`) and also runs single tokens
    (`CMF_QWEN_Q4MV1=0`). `in_proj_qkv` dropped from 88 to 65 µs. A window and a single token now give bit-identical
    rows, so the output with drafts equals the output without them.
  - Where `q4tp_mvn` is off, `CMF_QWEN_BK64` sends 2048-wide q4tp rows in a window to the batch kernel.
  - Decode 38 → 42 tok/s; with two drafts a round, code 51 → 59 tok/s.

## [0.9.36] — 2026-12-07

### Added
- `CMF_EMBRYO_RING=f32|f16|q8|q8k_q4v`, read when the file loads, sets how the resident Metal graph of an Embryo
  model keeps its bounded anchor rings: as codes and scales (q8: one scale a row; q4 values: one scale per 32)
  instead of f32. On Embryo-340M the sequence state goes from 20.1 MB to 11.8 / 7.7 / 6.8 MB, with perplexity
  32.971 → 32.972 / 32.984 / 32.985 and the same decode speed. The CPU rounds every inserted row to the same
  values; CUDA and wgpu keep f32 rings. The default stays f32.

### Performance
- OmniVoice on a CPU without a GPU: on a 4-core AVX2 Xeon one sentence (4.5 s of speech) took 105.9 s (0.043× real
  time) and now takes 45.2 s (0.100×); a 34-second text in three pieces went from 1268.9 s to 553.5 s.
  - The Higgs decoder's convolutions run as matrix products (im2col tiles) instead of a scalar loop: 17.1 s → 1.1 s.
  - The masked forward computes the RoPE angles once a layer and spreads the norms over the pool. When the groups
    are contiguous runs, attention is block-diagonal: each head and group is its own small attention, and the
    masked half of the scores is never computed.
  - On x86 without AVX-512 VNNI, the step's 8-bit projections keep f32 activations, in a new AVX2 kernel (16 weight
    rows dequantized into an L1 panel, a 6×16 output tile in registers) at about 80 % of a core's FMA peak.
    `CMF_X86_SGEMM=0` keeps the int8 kernels; `CMF_CONV_GEMM=0` keeps the decoder's loop.
  - The guided scores of all masked cells are computed over the pool, with the same draws.

### Changed
- OmniVoice on a CPU is closer to the float32 reference: at the first step the top-1 agreement of the conditional
  logits went from 92.4 % to 95.8 % (en) and from 93.4 % to 96.3 % (ru), because the activations are no longer
  rounded to 8 bits. The audio tokens therefore differ from 0.9.35's CPU output.

## [0.9.35] — 2026-12-06

### Added
- The Qwen4-35B-A3B skill bake takes long records: up to `CMF_BAKE_Q4_MAX_TOKENS` tokens (65 536) a record, all of
  it in context, where it stopped at the attention index's budget (2 048) before. The experts stay on the card in
  their file codes (`q8_2f`, `q4tp`, `q2tp`, decoded a layer at a time into one plane, bit for bit the host's
  values: 32 GB instead of 65 GB for the 8-bit file); full-attention layers past the budget read the blocks the
  model's own index picks, with the runtime's kernels, in tiles of query rows (`CMF_BAKE_Q4_TILE_KB`); the experts
  run in bands of tokens (`CMF_BAKE_Q4_BAND`); and when the backward pass's saves would pass
  `CMF_BAKE_Q4_SAVES_GB` only the layer inputs are kept, in pinned host memory copied on a side stream, and each
  layer is computed again on the way back. Tests check the decoded planes against the host bit for bit, a record
  past the budget against the runtime, the host-memory way against the saved one and the gradient against finite
  differences.
- `CMF_BAKE_Q4_PLE_GAINS=1`: the Qwen4 bake also learns a gain per channel of the n-gram table's embedding
  (2 048), kept in a checkpoint as `ple_logits` / `ple_layer`, carried by `--mask-from`, written by the bake and by
  `skill export --gains-from`, and folded by `skill apply` into the column fields of `ple.key_proj` and
  `ple.value_proj` without rounding their codes again.

### Performance
- The Qwen4 bake gathers a record's token embeddings and n-gram table rows on `CMF_BAKE_Q4_GATHER_THREADS` threads
  (32) and asks the disk for the next record's table rows while the card runs the current one. Read by one thread,
  the table's scattered rows cost ~4 ms a token on a host whose page cache does not hold the ~25 GB table: a step
  of 18 335 tokens on an RTX PRO 6000 went from 87.3 s to 15.4 s (the card's own time), a held pass over 16
  records (288 thousand tokens) from 367 s to 86 s.

### Fixed
- The host's sparse attention picks the earlier block when two index scores tie (blocks whose index heads all score
  below zero score 0), as the card does; before, a tie could select a different block on the host.
- `QTensor::dev_form` declines a model under the Prism contract, whose matrices live in a rotated basis only the
  descriptor-aware host path undoes.

## [0.9.34] — 2026-12-06

### Fixed
- `cortiq loglik` on a Qwen4-35B-A3B file: the default `--scorer auto` took the device batch graph, which holds no
  layer of a Qwen4 stack, and the run ended in a panic (an index into an empty layer list) before the first request.
  The device scorer now declines such a stack by name, and `auto` takes the stack's own forward on the card
  (`--scorer full`: prompt chunks, the scores read off the head on the card) instead of the host trie walk.

## [0.9.33] — 2026-12-06

### Added
- `cortiq skill bake` for a mixture of experts: on a Qwen4-35B-A3B file (`qwen4_moe`) under `CMF_GPU=cuda` a skill
  is one gain per neuron of every expert (the 256 routed experts and the shared one of each of the 40 layers,
  512 neurons each: 5 263 360 gains, a 22 MB skill file), with the router and every weight left as they are. The
  step is resident on the card: the model's own layers and its n-gram table, the answer-span loss and the gains'
  gradients (the step's gradient is checked against finite differences, the card against the host path, in the
  tests). `--held-tags` gives the held accuracy per task type, `--mask-from <checkpoint>` continues the gains of
  another base and prints their score on this one as a `[loaded]` line before the first step;
  `CMF_BAKE_Q4_PLE_OFF=1` leaves the n-gram table out of a pass, to measure what it gives a task. Measured with a
  skill of the 1C query language on an RTX PRO 6000, 192 held dialogs that never entered the bake, whole answers
  reproduced token for token: 27.6 → 99.2 % on the 8-bit base (token accuracy 77.7 → 99.8 %, answer PPL 3.67 →
  1.01). Gains belong to the base they were baked on: the 8-bit ones give 93.8 % on the `q4tp` file and 57.6 % on
  the `q2tp` one, and 750 and 3 000 more steps on those bases bring both to 99.0 % (from 28.8 % and 19.0 % without
  the skill). See `docs/SKILLS.md`.
- `cortiq skill export --gains-from <checkpoint>` and `cortiq skill apply` take such gains. `skill apply` folds an
  expert's gains without rounding its weights a second time: in a `q4tp` or `q2tp` file a neuron's gain moves the
  scale ladder of its `up_proj` row (the weight codes stay byte for byte; a closed neuron's row becomes zero), in a
  `q8_2f` file it goes into the column field of `down_proj`. Encoding `down_proj × gain` in four bits again cost
  the same skill 1.1 points of whole answers on the `q4tp` file and 2.7 on the `q2tp` one; the new fold stays
  within two answers of 147 of the gains applied on the fly. `skill apply --overlay` refuses a skill with expert gains by name: they
  live in the base's own tensors.
- `cortiq skill apply --values-from <CMF>` folds a gains skill of a dense model from another quantization of it
  (the 8-bit file the skill was baked on) into the base: each gained matrix is `gains × those values`, encoded once
  in the base's own codec.
- CUDA, Qwen4-35B-A3B: the experts of an 8-bit (`q8_2f`) file run on the card. They are held there whole in their
  own 8-bit form (30.1 GiB) when the card has that room and 8 GiB more for the rest of the stack; before, such a
  file ran on the CPU path under `CMF_GPU=cuda`. On an RTX PRO 6000 the decode goes from 8.5 to 127–131 tok/s, and
  to 208 tok/s with the draft head beside the file. A card without the room keeps the CPU path. See `docs/CUDA.md`.

## [0.9.32] — 2026-12-06

### Fixed
- wgpu, Qwen4-35B-A3B with a loop adapter: on a card with little room beside the weights (a budget where the 2 GiB
  workspace already gives way to the smallest expert arena), the memory of the loop's extra state slots was taken out
  of that arena, which was left without a slot: the card refused the looped stack and the run went on along the CPU
  path, where the stock model ran on the card. The workspace now gives way after the loop's own bytes, so a looped
  stack gets the same smallest arena. Reproduced with `CMF_GPU_VRAM_MB=3072` on the tests' stack; they pass at 2048,
  2560 and 3072 MB and without the limit, and at the small budgets the looped prompt is streamed there.

## [0.9.31] — 2026-12-05

### Added
- Qwen4-35B-A3B with a loop adapter ([Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)):
  `cortiq convert --loop-sidecar` writes the adapter's checkpoint as `<model>.loop.cmf` (54 MB, f32; one file serves
  every quantization of the model), and with it beside the model the middle layers (12–27 of 40) run `--loops N`
  times for every token (`CMF_QWEN_LOOPS`; 1 is the plain model, without the flag the adapter's own count), with the
  adapter's entry and mixers between the passes. `--kv-cache per_loop|last_loop` (`CMF_QWEN_LOOP_KV`) keeps those
  layers' state per pass, as the adapter was trained, or one set. The CPU path is the reference, and a CUDA card
  walks the passes itself: a state set per pass, the adapter in f32 kernels, prompt chunks, the decode step as a
  graph and the draft head's rounds under the loop (`CMF_QWEN_LOOP_MTP=0` turns them off). A wgpu card (Vulkan,
  Metal, DX12) walks them too: a state slot for every pass of a looped layer, the hooks in WGSL kernels, the draft
  rounds, and the prompt streamed layer by layer on a card that cannot hold every expert (`CMF_QWEN_STREAM=0` reads
  it in frames of eight rows); `last_loop` runs on the CPU path there. On an NVIDIA L4 with the
  `q4tp` file a second pass lowers the negative log-likelihood of the model's own reasoning (156 texts, 73 939
  tokens) by 5.9 %, where the adapter's PyTorch code on the bf16 weights gives 5.7 %; `cortiq serve` decodes at
  63–84 tok/s at two passes against 81–109 at one, in the same 21.3 GB; through Vulkan on the same card at 43–53
  against 52–74. See `docs/CUDA.md`.
- CUDA, Qwen4 family: `cortiq loglik` and the perplexity path score a stack on the card in prompt chunks. A kernel
  takes each row's target log-probability and argmax from the head's logits, so the logits never leave the card:
  110 872 tokens of Qwen4-35B-A3B `q4tp` in 112 s on an L4, where one decode step at a time gives 50 tokens a second
  (`CMF_NLL_SERIAL=1` keeps that path).
- `cortiq loglik --split ids`: the context and the continuation are token ids already (decimals separated by
  spaces), for scoring a sampled completion, whose text does not always encode back to its own tokens.
- `cortiq loglik`, device scorer (CUDA, wgpu; stacks of plain full-attention layers): a sequence's K/V rows stay on
  the card after a request, and when the next request holds the whole kept context (the next answer choice of one
  question) only its scored window runs. 2 400 of 2 400 scores are bit-identical to a fresh run and a pilot is
  2.1–2.3× faster (SmolLM2-360M, MMLU 2k: 844 → 360 s). Any other request starts from position 0;
  `CMF_LOGLIK_KEEP=0` frees the rows after every request.
- `cortiq-embryo loglik`: a scoring instance without gradients or optimizer moments, `--cmf FILE` for the weights
  and tokenizer of an Embryo export, `--tokens N` (default 4096) for the positions of one forward, so long buckets
  fit the card.
- Built-in tool `help`, beside `calc` and `table` (`cortiq serve` with `builtin_tools`, `cortiq tool help`). With
  `command` it reads the command's man page (else `--help`, `-h`, `/?`) as usage lines and options and answers with
  the options whose description has the words of `find`; without one it returns the eight commands whose help best
  matches the task (BM25F over the name line, the start of the description and the whole page). The index is the
  call's `--input`, else the file `CMF_HELP_INDEX` names, else this machine's man pages; `CMF_BUILTIN_HELP=0` leaves
  `help` calls to the client. On 95 tasks the task's own sentence puts the right command in the first three for 63.
- CUDA: a text model's f16 file (the converter's `f16` profile, Llama class, e.g. SmolLM2-360M-Instruct) runs on
  the dense arm's graphs instead of the CPU. The text loader keeps its f16 matrices mapped under `CMF_GPU=cuda`
  too, and they reach the card as graph kind 16: decode reads the halves as they lie, the prompt's f16 GEMM takes
  them as its operand, and the dense arm now takes a verify tail (final norm and head over every row), so
  `cortiq loglik`'s device scorer runs such files on the card. SmolLM2-360M-Instruct f16 on an RTX 3060: prompt
  12 700–13 400 tok/s and decode 241–243 tok/s, where it ran on the CPU at ~140 and 22; its 400-request pilot
  scores in 6.7 s against the host's 145 s, within 0.034 of the host's log-probabilities (4e-5 under
  `CMF_CUDA_PREC=exact`).

### Changed
- Embryo trainer: `--shard` files are mapped, not read, so a mix larger than the machine's memory trains (37 GB of
  shards on a 31 GB machine, where reading them whole was stopped by the OOM killer). Same tokens, windows and
  losses, 21.8–22.0k tok/s; `CMF_SHARD_READ=1` reads the files into memory as before.

### Fixed
- Qwen4-35B-A3B: its tokenizer marks `<think>` and `</think>` special, so the decoded reply lost them and the
  server filed the whole reply, the answer included, under the reasoning with an empty `content`. Both markers now
  decode as text in every vocabulary, as Qwen3's do.
- Qwen4 family: a step back to an earlier position (the continuation tree that `cortiq loglik` and `cortiq choice
  --scorer shared` walk) reset the state without the tokens before that position, and the next attention layer read
  rows that were not there: a panic on the CPU path, an erased history on a CUDA card. The tokens up to the
  position are kept through the reset and replayed.

## [0.9.30] — 2026-12-04

### Fixed
- CUDA, Qwen4 family on Ampere and later: 0.9.29 put the MTP draft chain's embedding table on the card, and the
  chain with it, for every model of the family whose card had room for it after the experts, not only for
  Qwen4-35B-A3B as documented. Unset `CMF_QWEN_MTP_DEVICE_DRAFT` now means the card for Qwen4-35B-A3B and the host
  for the rest (0.9.28's chain); `=1` asks for the card on any of them.

## [0.9.29] — 2026-12-04

### Added
- Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B`, `model_type` `qwen4_moe`): the text model is the Qwen4 architecture that
  Qwen3.8-Flash-Next brought (hyper-connections, QSA sparse attention, Gated DeltaNet, the n-gram PLE table, routed
  and shared experts), so `cortiq convert` reads it as that family and the runtime runs it unchanged on the CPU,
  Vulkan/wgpu, Metal through wgpu and CUDA. Missing config keys take upstream's defaults; the tokenizer, its config
  and the chat template come from the checkpoint's `tokenizer-compat/` folder when the root has no `tokenizer.json`;
  `--mtp-sidecar` and `tools/qwen4_mtp_fetch.py --repo` write its draft head beside the model.
- CUDA, Qwen4 family: `CMF_QWEN_TEACHER_DUMP=<dir>` writes every row of a prompt pass and of plain decode steps
  (draft verify windows excluded) for training a draft head against the quantized model that actually runs: its
  token, position and the row before it, the final hyper-connection state (bf16) and the top `CMF_QWEN_TEACHER_TOPK`
  (64) logits with the log-sum-exp over the whole vocabulary, ranked on the card. `meta.json` counts the rows and
  any non-finite values. Off, it costs one branch a pass.

### Changed
- wgpu, Qwen4 family, a card that cannot hold every expert: after the prompt the expert arena stays as the prompt
  left it unless expert packs are configured or `CMF_QWEN_SELF_PACK=1` (CUDA's default since the packs came). The
  refill from the prompt's own routing dropped every resident expert a short prompt did not use, and the next
  request read them back: Qwen4-35B-A3B on a 24 GB M4, a 116-token prompt's first token 27 s before, 3.8 s now.
- Qwen4-35B-A3B with its MTP draft head: a round drafts only as deep as its drafts have been paying
  (`CMF_QWEN_DRAFT_KEEP`: 0.3 on CUDA, 0.4 on Vulkan/wgpu by default for this model; other models keep the head's
  full depth off the V100), and on Vulkan/wgpu the draft chain runs on the card with a 65 536-id draft vocabulary
  (`CMF_QWEN_MTP_DEVICE_DRAFT`, `CMF_QWEN_DRAFT_VOCAB`; the V100 had both already). The head's drafts stand less
  often than Qwen3.8-Flash-Next's (the first about 60–70 % of the time), so its third draft never paid. Such a
  head's first round starts from that measured acceptance by position instead of from full trust, and every eighth
  round tries one draft deeper than the depth in force. On an L4, q2tp, greedy 192 tokens, prose / code review: CUDA
  75.8 / 78.1 tok/s (57.4 / 56.3 without the head; on the build before, 60.6 / 63.9 with three drafts a round
  against 51.8 / 50.3 without); Vulkan with the chain on the card and one draft 57.6 / 59.9 (43.4 / 47.2 with three
  on the host, 50.6 / 50.0 without). Vulkan's text is the same as without the head.
- CUDA, Qwen4 family: the hyper-connection mix kernels run in one wave of the card's resident blocks with the next
  round of weights in flight (`CMF_QWEN_HC_WAVE`), the route takes a warp a token with no barrier
  (`CMF_QWEN_ROUTE_WARP`; off by default on a V100, whose route kernel is its own), and the routers and the GDN
  layers' a/b rows stay f16 on the card when the file stores them f16 (`CMF_QWEN_F16_SMALL`). The output is the
  same bits. Qwen4-35B-A3B q2tp on an L4, greedy 192 tokens, prose / code review: 57.4 / 56.3 tok/s without the
  draft head (55.8 / 54.8 with the three off), 75.8 / 78.1 with it (74.3 / 75.7).
- CUDA, Qwen4 family, decode: the arena holds every routed expert of the backbone and the MTP head's when the card
  has the room, and a backbone held whole routes on the card with no admission, so each layer of a step or verify
  window takes the lean path (`CMF_QWEN_HOLD_ALL`, `CMF_QWEN_WHOLE_ROUTE`); the plain head's vocabulary matvec and
  the n-gram key/value projections run on the small path's kernels (`CMF_QWEN_HEAD_MVB`, `CMF_QWEN_PLE_MVB`); a
  step's host rows and logits go through page-locked staging (`CMF_QWEN_UP_PIN`); a q4tp trunk projection stays
  q4tp on the card instead of becoming an f16 plane (`CMF_QWEN_Q4_TRUNK`). For Qwen4-35B-A3B only, where each was
  measured on an L4, the hyper-connection projections are held as q8_2f (`CMF_QWEN_HC_Q8`), the q2tp gate/up
  kernel runs on int8 inputs with `__dp4a` (`CMF_QWEN_Q2_DP4A`), and a step's launches between two attention
  mixers replay as CUDA graphs (`CMF_QWEN_CUDA_GRAPH`); KL against bf16 on a short prompt 0.457 with all of them,
  0.452 before. On an L4, q2tp, 64 tokens without a prompt or the draft head: 46.2 tok/s before, 53.3 with the
  arena and kernel changes, 60.2 with the three Qwen4-35B-A3B switches.
- CUDA, Qwen4 family, prompts on sm_80 and later: a chunk's routed and shared experts run as grouped f16
  tensor-core GEMMs straight from their raw slots, with f32 sums (`CMF_QWEN_PROMPT_GROUPED`); there is no dense
  copy of each sub-batch's weights. Qwen4-35B-A3B q2tp on an L4 in `cortiq serve`: a 4 096-token prompt at 2 147
  tok/s, 954 before; 16 384 tokens at 1 804 tok/s.
- wgpu, Qwen4 family: q4tp dense matrices run on the card (one-row and verify-window batch kernels;
  `CMF_QWEN_Q4TP`, `CMF_QWEN_Q4TP_BATCH`) instead of sending the token to the host; on 32-lane subgroups a
  one-token q8_2f step fuses its projections into one launch (`CMF_QWEN_FUSE_MV`, Apple GPUs included unless
  `CMF_QWEN_SG_APPLE=0`) and greedy decode takes its argmax on the card (`CMF_QWEN_DEV_ARGMAX`). The q8_2f
  hyper-connections (`CMF_QWEN_HC_Q8`) are on by default for Qwen4-35B-A3B.
- An expert-routing profile given with `CMF_QWEN_PROFILE` warms the arena and is then dropped unless
  `CMF_QWEN_PROFILE_SAVE` names a file to save the run's routing to: a live profile kept every layer copying its
  cold lists and MoE inputs back to the host and every prompt chunk waiting for that readback.

### Fixed
- Chat templates with an `off` step on their reasoning-effort scale (Qwen4's) get `off` for `enable_thinking: false`
  / `--no-think`; they got `low`, which the Qwen4 template rejects, and the turn fell back to plain ChatML without
  the effort line.
- wgpu, Qwen4 family: on a card below 24 GiB the 2–4 GiB carve-out under the expert arena gives way to the smallest
  arena the device path runs with, the streamed prompt's included. On an 8 GB card the shared experts had no room
  and the model ran on the host at 2–3 tok/s.
- CUDA and Vulkan/wgpu (Metal through wgpu included), Qwen4 family with the MTP draft head: the head's attention
  cache gets an entry at every position, the main model's final state of that row paired with the next token's
  embedding, as the reference drafter's pass over the target's tokens writes it (after each prompt chunk, decode
  step and settled verify window: one batched pass of the head's input projections and its key, value and
  index-key rows; on wgpu plain decode steps are staged and filled in batches). Only the draft cells wrote it before: the
  prompt's positions stayed zero keys inside the head's softmax, and accepted positions kept the chained draft
  states. The main model's output is unchanged; `CMF_QWEN_MTP_FILL=0` turns the fill off.

## [0.9.28] — 2026-12-04

### Fixed
- A q8 prompt on an x86 CPU (and on ARM Linux) under exact float activations — the default of an Embryo or Flint
  file, and `CMF_SDOT=0` — ran its batched GEMM as a scalar loop: Embryo-340M q8_2f read a prompt at 8.4 tok/s on
  an i9-11900K core while the token path read 91. Every cell is now the token path's vector dot (bit-identical to
  it), with four tokens sharing one widening of the weight row on AVX2: 136 tok/s on one core, 236 on two.
- A two-core machine, such as a free Hugging Face CPU Space, ran a model on one core: the default pool of
  cores − 1 workers came to 1, which meant serial. The default is now one worker next to the caller, and
  `cortiq serve` with one slot keeps it (it set the count by hand). Embryo-340M q8_2f decode on two i9-11900K
  cores: 74 → 116 tok/s. An explicit `CMF_THREADS=1` still means serial.
- An f16 file of a text model ran every matrix through the scalar f32 reference kernel: the loader expanded f16
  to an f32 copy for every architecture but Embryo, and the Metal graphs had no f16 kind, so the file never took
  them. The text loader now keeps an f16 file's matrices mapped when no CUDA or wgpu graph runs (the CPU, Apple
  Metal), the CPU reads them with its f16 SIMD kernels, and the Metal token and prompt graphs read the half rows
  straight from the file (`f16_matvec_r4`, and `f16_mul_mm` with f32 tiles). SmolLM2-360M-Instruct f16 on an M4,
  best runs: CPU decode 39 → 79 tok/s, a 512-token prompt 110 → 330; GPU decode 40 → 100, the prompt 111 →
  2,733. Peak memory of a CPU run 1.78 GB → 0.13 GB; perplexity unchanged (8.827 over 1,024 tokens on the old
  path, the new CPU and the GPU). On two i9-11900K cores: decode 9.3 → 39.7 tok/s, a 256-token prompt 31 → 269,
  2.39 GB → 0.79 GB of resident memory. CUDA and wgpu runs, quantized files and the speech, image and video stacks keep
  the f32 copy (Flint 1.1's f16 router has no graph kind there). `CMF_F16_MMAP=0` keeps it everywhere,
  `CMF_METAL_F16=0` keeps f16 off the Metal graphs.

### Changed
- `cortiq loglik` on the device scorer (CUDA, wgpu): consecutive requests with one context and one-token
  continuations — the answer letters of a multiple-choice question — share one forward, every letter read off the
  same logits row (`Pipeline::score_ids_device_alts`). The scores are the ones a forward per request gives (1 140
  MMLU requests: largest logprob difference 0, the same greedy flags); Aion-1.0-Instruct q8_2f on an L4 scored them
  in 19.8 s instead of 113.5 s. `CMF_LOGLIK_GROUP=0` forwards each request.

## [0.9.27] — 2026-12-03

### Added
- The resident Embryo graph on CUDA takes an FFN intermediate of up to 2048 (1024 before, and on wgpu): the 340M
  (hidden 768, FFN 1536, f16) runs on the card. `CMF_EMBRYO_PROFILE=2` prints the time of each kernel.
- Recursive Flint 1.1 (`RecursiveSI/flint-v1.1`), a new post-training of the same base with the same architecture
  and tensor catalogue: `cortiq convert --model RecursiveSI/flint-v1.1` reads the reviewed commit (db1fdc0f) instead
  of the moving `main`, as `RecursiveSI/flint` now reads 2a247be0, and records the release (`source_model`,
  `source_revision`) and the upstream sampling settings in the file.

### Fixed
- `cortiq repair-flint` and `cortiq flint-hybrid` knew only the first Flint release and would have stamped a Flint 1.1
  file as `RecursiveSI/flint` at revision 2a247be0. They now keep the release the file records; a file written by a
  Flint-aware converter that records neither a known repo id nor a known revision is refused instead of labelled.
- `cortiq convert --quant q2tp` of a Flint repo put the shared expert's `gate_proj`/`up_proj` on q2tp (the converter's
  q2tp rule for MoE gate/up has covered shared experts since August), unlike the released Flint q2tp profile, which
  keeps the shared expert on q4tp: `repair-flint` refused such a file. A Flint shared expert now stays on q4tp.
- CUDA: Flint's 35 sliding-window layers kept every K/V row of the history on the card, though no query reads past
  their 513 positions (71 % of the K/V). They now keep their window, as Aion's do. On an L4, `flint-v1.1-q2tp`
  after a 32 768-token prompt decodes at 58.5 tok/s instead of 38.7 (17.1 GB of the card instead of 19.6), and a
  65 536-token prompt, which ran out of card memory and sent the whole run to the CPU, runs on the card (prefill
  652 tok/s, decode 41.7). Logits are bit-identical.

### Changed
- CUDA: a mixture-of-experts plan whose weights spill a little past the card's reserve (an eighth of the card, up to
  3 GiB) keeps every weight on the card when the context `CMF_MAX_SEQ` names, or 8192 positions with none named,
  still fits beside them (the calls' GiB, the K/V mirrors, a prompt chunk's scores); before, the routed experts past
  the reserve were read over the bus on every token. `flint-v1.1-q4tp` on an L4 (0.8 GB had spilled) decodes at
  90–93 tok/s instead of 38 (Vulkan: 60–63), 85.0 after a 4096-token prompt instead of 36, 80.9 after 8192
  instead of 37. A longer `CMF_MAX_SEQ` keeps the reserve and spills the experts (after 16 384 tokens: 65.7 instead
  of 35); `CMF_HYB_WEIGHTS_FIRST=0` turns the rule off. Logits are bit-identical.
- Vulkan: a mixture of experts on the mixed q2tp profile (q2tp gate/up, q4tp down) read a prompt 32 positions a chunk,
  and the expert-grouped prefill re-read every routed expert each chunk; q4tp experts take 256. The mixed profile now
  takes 512, and its grouped gate/up builds each 2-bit weight from a float's bits instead of converting an integer
  (on an L4 5.12 → 4.22 ms a layer, outputs bit for bit the same). `flint-v1.1-q2tp` on an L4 reads a 4 096-token
  prompt at 979 tok/s instead of 246 (`q4tp`: 878), and 16 384 tokens at 826 instead of 239; the card holds
  0.9 GB more at 16 384. Against a PyTorch forward on the file's own weights, top-1 stays 32/32 and the mean KL
  0.008. `CMF_MOEG_Q2=0` keeps the per-row loop and 32 positions.
- Embryo (`cortiq_embryo`): faster CUDA kernels (decode graph replay, tensor-core prompt chunks;
  `CMF_EMBRYO_CUDA_GRAPH=0` and `CMF_EMBRYO_CUDA_TC=0` turn them off) and Vulkan kernels; a native Metal resident graph,
  now the default on Apple silicon instead of wgpu (`CMF_EMBRYO_METAL_SG=0` keeps the plain prompt kernel); f16
  weights kept memory-mapped on the CPU with AVX-512 / AVX2+F16C and NEON kernels (`CMF_F16_MMAP=0` turns it off);
  `CMF_EMBRYO_CUDA_F16=1` packs f32 overlaid skills as f16 for the device. Embryo-340M on an RTX 3060: decode 295 →
  607 tok/s on CUDA, 44 → 385 on Vulkan; on an M4 the Metal graph reads a prompt 8.1× as fast as wgpu.
- The resident Embryo graph on CUDA reads a prompt in chunks of up to 32 positions in one launch a kernel (the norms,
  projections, routing, FFN, and the anchors until their ring wraps; the recurrent kernels walk the positions inside the
  launch), also when the prompt continues a cached conversation. Logits are bit-identical to the per-position walk
  (`CMF_EMBRYO_CHUNK=0`). On an L4, prompts of 2325 tokens: Embryo-56M (q8_2f) 1366 -> 5578 tok/s (continuation 1482 ->
  7490), the greedy texts those of the previous build, decode 992 tok/s both ways; the 340M 1320 tok/s, decode 247
  (the previous build refuses its FFN and ran op by op at 21 and 18).

## [0.9.26] — 2026-12-02

### Fixed
- `cortiq serve` of a GigaAM-v4 file: a client that hung up before the answer released the one-at-a-time gate while
  its transcription was still running, and the next request started a second one on the same worker pool: workers
  panicked or crashed, and a server that survived never answered again. The running job now holds the gate until it
  ends, and the next request waits for it (issue #212).
- A panic in a pool worker reaches the caller as a panic once the rest of the job has ended, and the pool takes the
  next job (on a server: an error answer). Before, the dead worker never finished its share and the caller waited
  forever.
- The engine builds again on targets that are neither x86-64 nor aarch64 (32-bit Android): the Kandinsky ImageSR host attention
  called a vectorized softmax that only those two have. 0.9.25 has no armv7 Android library for that reason.

## [0.9.25] — 2026-12-02

### Added
- Kandinsky ImageSR 2.0, one-step image super-resolution (×1, ×2, ×4), on CUDA, Vulkan, Metal and the CPU: `cortiq upscale`
  and `cortiq upscale-pack` (the pruned Kandinsky-ImageSR-2.0-Prune-2.7B and the official release with baked modulation). The
  transformer, FLUX.1's encoder and decoder and the configurations are one file; a picture of any size goes through 1024 px
  tiles blended with Hanning windows, several pictures run with one load. Files:
  [infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf](https://huggingface.co/infosave/Kandinsky-ImageSR-2.0-Prune-2.7B-cmf).
- FLUX.1's VAE encoder (`vae::VaeEncoder`) on the same device chains as the decoder: CUDA, Vulkan, Metal, and the host.

### Changed
- The FLUX-class VAE on CUDA (Z-Image, Lumina-Image 2.0, MOSS-Image's decoder too) runs channels-last with a tensor-core
  convolution kernel that gathers its taps itself, instead of im2col and cuBLAS products; its weights stay on the card and its
  convolution inputs are f16. Cards without tensor cores of compute capability 8.0 keep a product path.
- The FLUX-class VAE on Vulkan converts its input on the card and, when a tiled upscale runs it again and again, keeps its
  buffers and its recorded program between the calls.
- The host FLUX VAE runs its 3×3 convolutions as Winograd F(4×4, 3×3), uses the thread pool off macOS (its products were on one
  thread), and spreads its norms, SiLU, residuals and layout changes over the cores. The Kandinsky ImageSR transformer runs its
  eight-bit products as int8 × int8 on x86 CPUs with AVX-512 VNNI (`CMF_KSR_INT8=0` keeps the float products).

## [0.9.24] — 2026-12-02

### Added
- Embryo trainer on a 12 GB card: `cortiq-embryo birth --accum K` runs each step as K micro-batches of
  `batch / K` rows and one AdamW step, with the batch's dynamics (the gradient summed in place and weighted by
  valid targets, a carry set per micro-batch, router descriptors and subspace covariances pooled over the step).
  `CMF_CUDA_LANES=N` puts the routed experts' GEMMs on N side CUDA streams; `CMF_CUDA_BAND_SPLIT=1` splits the
  anchor's banded GEMMs over each KV group's band; `CMF_CUDA_DYN_TAIL=0` skips clearing expert rows past their
  count (all three keep the bits). RTX 3060 12 GB: the 340M at B8 × T1024 did not fit, B1 ran 4 950 tok/s;
  B1 × 8 accumulated with bf16 GEMMs and 4 lanes runs 7 940 tok/s. The 56M: 25 500 → 36 400 tok/s.
  See [docs/EMBRYO_TRAINER_12GB.md](docs/EMBRYO_TRAINER_12GB.md).

### Changed
- Inkling-2-Mini and TML-d24-varloop in a conversation (`cortiq serve`, `cortiq run`), on CUDA, Vulkan, Metal and the
  CPU: a prompt that repeats an earlier one reads only what is new. Before, every turn read the whole prompt again:
  Inkling's windows and convolution rings could not go back over an answer the client sends back reworded or without
  its reasoning. The sequence now keeps marks (the end of a long tool list, of the system prompt, of the last prompt
  and of the one before the last user turn), each the window rows and rings as they stood there in host memory (at
  most 164 MB; 328 MB over Vulkan), and continues from the last one the new prompt shares. A short unrelated request
  in between (a chat's title) sets the conversation aside instead of ending it. The step after a tool call, an agent's
  prompt of 18 690 tokens: MacBook Air M4 172 s → 1.35 s, NVIDIA L4 over CUDA 9.28 s → 0.33 s; 4 578 tokens on the L4
  over Vulkan: 34.0 s → 1.18 s. A new chat with the same tools and system prompt starts in 0.75 s on the M4. Text
  after going back, or after being set aside, is byte for byte the first run's (greedy; CUDA with and without drafts).
  `CMF_KV_REUSE=0` reads every turn from the start.

### Fixed
- Inkling's tool calls in a streamed answer (`stream: true`) lost their arguments (`"arguments": "{}"`, which Hermes
  reports as `expected string, got NoneType`): the stream carries the model's own `args` key, which the parser did not
  read. Whole answers were right.
- Embryo trainer (CUDA and Vulkan): `moe_center` read an expert's row count from the wrong buffer, so the
  subspace refresh every 200 steps took up to 63 stale rows an expert into its covariance. Metal was right.

## [0.9.23] — 2026-12-01

### Added
- `cortiq genesis`: metric genesis in Rust (the port of `tools/quant/metric_refit.py`). It trains the f16 fields a
  q4tp / q2tp file stores — every row's `lo` and `step` and the RMSNorm gains — under KL to a float teacher's
  top-64 tokens, codes frozen; the file keeps its size and format. Dense full-attention llama-family models, CPU.
  MiniCPM5-2B q2tp, 32 steps on a MacBook: perplexity 28.431 → 23.955; on the channel-scale recipe 26.426 → 23.214.
  See [docs/GENESIS.md](docs/GENESIS.md).

### Changed
- GigaAM on an x86 CPU with AVX-512 VNNI ([#206](https://github.com/infosave2007/cmf/issues/206)): the encoder's
  eight-bit products run as int8 × int8 (`vpdpbusd`). The weights keep their codes, repacked once into blocks of 16
  rows; every frame is quantized on the fly to unsigned 8 bits with its own scale and zero point, the column field
  folded in first. Xeon (Cascade Lake, 12 threads), RNN-T q8_2f: products of a 4 s clip 189 → 39 ms, of 300 s
  7.7 → 1.7 s; the whole request 0.24 → 0.10 s and 12.2 → 5.6 s. Word error rate against the float path, same
  clips (Golos Farfield 1 916, Russian LibriSpeech 1 352): RNN-T 4.93 → 4.89 and 4.29 → 4.30, CTC 5.29 → 5.18 and
  4.64 → 4.76. `CMF_GIGAAM_INT8=0` keeps the float path; other CPUs are unchanged.
- GigaAM host attention: the softmax's maximum and sum run in eight lanes, so a row's exponentials vectorize (they
  were scalar). 300 s on the same Xeon: attention 1.77 → 1.12 s.

### Fixed
- `cortiq` runs its command on a thread with a 64 MB stack; the main thread only starts it and waits. An
  unoptimized build's command dispatch took about 8 MB of stack, the whole main-thread limit: on macOS one more
  command overflowed it and every call of the debug binary aborted. Exit codes, error text and panic messages are
  unchanged.

## [0.9.22] — 2026-11-30

### Added
- CUDA, several cards. A stack that does not fit one card is cut by layers over the cards of `CMF_CUDA_DEVICES`
  (`all`: every card the driver shows): a card holds its layers' weights, their K/V rows and recurrent state.
  The Fast Code stack (Qwen3.8-Flash-Next, Edge0) lies over every listed card and hands its state over by a peer
  copy (NVLink or PCIe peer-to-peer); the other stacks take as many cards as their weights need
  (`CMF_CUDA_SPREAD=all|N`, `--gpus N`) and pass a token's rows through the host. `CMF_CUDA_SPLIT=a,b,..` names
  the cut. Edge0-145B (a 110 GB file) on four Tesla V100 32 GB: every expert on a card, a prompt read at
  1247 / 2026 / 2613 / 2950 / 2833 tok/s at 1.7 / 6.3 / 24 / 51 / 102 thousand tokens, 62 to 78 tok/s decoded after those prompts (80 on a program task).
- CUDA on Volta and Turing (compute capability 7.0 and 7.5): the dense arm and the Fast Code stack run there,
  the latent experts of a prompt on the m8n8k4 tensor-core shape; a hybrid file runs on the host on such a card.
- Fast Code on several CUDA cards, a prompt as a pipeline: it goes in parts, every card works on a part of its
  own, the host makes the next part's rows meanwhile (`CMF_QWEN_PIPE=0` runs the cards in turn,
  `CMF_QWEN_PIPE_ROWS` names the part).
- Fast Code on CUDA, long contexts: past a threshold the attention layers score the keys a query sees (its
  512 kept blocks and its own) instead of every key under a mask (`CMF_QWEN_QSA_SPARSE`). Against the dense pass
  the outputs agree to 1e-4 (`CMF_QWEN_QSA_AB=1`). On by default from 8 192 tokens on a V100 (compute capability
  7.0), where it was measured.
- Fast Code on CUDA: a round drafts as deep as its drafts have been standing (`CMF_QWEN_DRAFT_KEEP`, 0.4 by
  default on a V100; the head's full depth elsewhere, as before).
- Fast Code on a V100, a faster decode: its own build of the CUDA kernels (a fused preparation of the gated
  delta layers, sixteen-row latent expert kernels, shorter routing and indexer kernels), the cards pipelined by
  events instead of a host wait between them, and the draft chain on the card (the embedding table lies there;
  `CMF_QWEN_MTP_DEVICE_DRAFT=0` keeps the host chain). Every other card compiles the kernels it had and keeps the
  host chain. On four V100 the server decodes Edge0 at 78 / 76 / 71 / 65 / 62 tok/s after prompts of 1.7 / 6.3 /
  24 / 51 / 102 thousand tokens against 66 / 61 / 55 / 51 / 46 with the kernels before, and over Vulkan at 48 / 46 /
  45 against 36 / 36 / 32. Teacher-forced against an f32 reference the logits are 0.0002-0.0004 nats a step away (KL, the earlier
  kernels 0.0001-0.0003). Two int8 forms of the small matvecs are there and off: `CMF_QWEN_LAT_MV2_I8=1`,
  `CMF_QWEN_MV_INT8=1` (up to 3 % more decode speed each, two to three times that distance).
- `CMF_QWEN_HOST_FALLBACK=0`: a Fast Code stack the cards refuse stops the process instead of running on the host
  (CUDA and wgpu).
- wgpu (Vulkan): a latent-expert Fast Code file (Edge0) is cut over several cards (`--gpus N`), a run of layers on
  each, the hidden rows through the host, the cards working as a pipeline. Edge0-145B on four Tesla V100: a prompt
  read at 377 / 443 / 472 tok/s at 1.7 / 6.3 / 24 thousand tokens, 45 to 48 tok/s decoded; the same text on one
  card, which holds part of the experts in system memory and decodes at 5.4 tok/s.
- wgpu on a V100: subgroup kernels for a decode step's latent experts and shared projections
  (`CMF_QWEN_LAT_SG`, `CMF_QWEN_Q82T_SG`: `1` tries them on another 32-lane card), the draft chain on the card and
  a draft vocabulary of the first 65 536 ids while the recent text stays inside it (`CMF_QWEN_DRAFT_VOCAB`). Other
  cards run as before.
- wgpu, a stack cut over several cards (`--gpus N`): a layer's mirror calls go to its card and the prompt's
  batched graph is cut at the same boundaries, so a span's whole-token graph runs on its own card.
  `CMF_GPU_VIRTUAL_CARDS=N` exercises a cut on a machine with one card.
  On four Tesla V100 (MiniCPM5-2B q4tp) the text is the same on one, two and four cards, and two cards decode at
  95.8 tok/s where the layer path gave 10.
- Server: `reasoning_effort: "none"` in a request turns reasoning off, as `enable_thinking: false` does.

### Fixed
- wgpu, the Fast Code stack: the second turn of a chat panicked in `cortiq serve` (the reuse of what was already
  read walked per-layer caches this stack does not have). A turn now continues where the stack stands, and reads
  from the start otherwise.
- Fast Code: a drafted stop token is no longer fed to the model by a verify window, so the turn after a stopped
  answer reuses what was already read instead of reading it from the start (wgpu).
- wgpu, several cards in one process: pipelines cached once for the whole process were handed to another card's
  context (a `--gpus N` run panicked with "Cannot get non-existent resource"); they are per card now. `cortiq
  serve --gpus 4` on four Tesla V100: 364 tok/s over eight requests against 85 with one card, the same answers.
- CUDA, the Fast Code stack over several cards in `cortiq serve`: a server slot's thread is pinned to a device,
  and a helper asked half-way through another card's build switched the thread back to that device, so the rest
  of the build's buffers went to the first card until it was out of memory, and the model ran on the host.

## [0.9.21] — 2026-11-27

### Added
- GigaAM-v4 (ai-sage/GigaAM-v4), speech recognition for Russian and English: `cortiq convert` packs the `rnnt`
  and `ctc` revisions (`--quant q8_2f | q4tp | f16`; both recognition heads, the mel filter bank and the
  voice-activity network in one file), `cortiq transcribe` gives the formatted or the plain transcript
  (`--head e2e | raw | both`), word times (`--timestamps`), JSON (`--json`), and cuts a recording over 30 s by voice
  activity as the reference package does; `cortiq serve` on such a file answers `POST /v1/audio/transcriptions`
  in the OpenAI shape (multipart or JSON in; `json`, `text`, `verbose_json`, `srt`, `vtt` out). The encoder runs
  resident on CUDA, Vulkan and Metal (`gpu::gigaam_encode`), with the convolutional front end and the
  voice-activity network on the card too on CUDA and Vulkan; the host path multiplies the int8 weights a
  cache-sized tile at a time through a float GEMM (Accelerate on macOS), and a short batch straight from the
  int8 rows on AVX2. NVIDIA L4: half an hour of speech in 2.73 s through CUDA (660x real time) and 4.64 s
  through Vulkan; MacBook Air M4: 10.6 s through Metal, 16.7 s on the CPU. Against the authors' PyTorch code on
  13 262 clips of Golos and Russian LibriSpeech the 8-bit file has the same word error rate, and the
  half-precision weights give 13 261 identical transcripts.
- `cortiq loglik --scorer device`: every request on the CUDA or wgpu (Vulkan) batch graph. The context runs as prompt
  chunks, the continuation rows in 16-row verify windows whose final norm and lm_head run on the card, so only those
  rows' logits come back. `--scorer auto` (the new default) takes it where the backend and the model admit it and
  keeps the host trie walk otherwise; before, loglik refused the token graph and a Qwen3.5/3.8 model scored on the
  CPU even with `CMF_GPU=cuda`. BotPsy-0.8B q8_2f (qwen3_5), 150 requests with 2.5k-character contexts, RTX PRO 6000:
  host 289 s, CUDA 31.5 s, Vulkan 43.6 s. Against the exact host path (`CMF_SDOT=0`) CUDA and Vulkan are within
  0.0001 nat per token; the default host walk (int8 activations) is off by up to 3.6 nat on a short low-probability
  span.

## [0.9.20] — 2026-11-25

### Fixed
- wgpu, a stack the weight budget splits (an 8 GB Radeon RX Vega 56 under SenseNova-Loop-9B q4tp, reported
  from Windows): every speculative round drafted its tokens and then had its verify refused (the whole stack
  does not fit), so `--greedy` paid for drafts it could never check and reported "0 of 54 accepted". A verify
  the budget refuses now turns the drafts off for the model, its drafts leave the count, and later prompts no
  longer warm the head. Out of device memory outside an error scope (a long conversation in `cortiq serve`)
  ended the process through wgpu's default handler; it now turns the GPU path off, ends that request with an
  error and leaves the server running on the CPU. A split stack's K/V mirrors grow 1024 positions at a time
  instead of to the next power of two, so they hold at most a block of unused room.
- The engine's lib tests no longer switch each other's GPU backend. The backend is re-read from `CMF_GPU` on
  every op, and on macOS `CMF_GPU=1` selects Metal while `CMF_GPU=wgpu` selects wgpu; the Metal and wgpu
  tests set it with no lock, so a Metal test running beside a MiMo bank test took wgpu away between the
  bank's readiness check and the bank (`hybrid_bank_epoch_advances_at_dynamic_boundary`, "bank unavailable",
  three master runs in a row on macos-latest). Every test that writes `CMF_GPU` — 16 Metal tests, 67 wgpu
  tests, the four MTP tests that turn the GPU off — now holds one re-entrant guard (`gpu::test_gpu_env`) for
  its whole body and gets the previous value back at the end; the bank tests hold it without writing
  (`gpu::test_gpu_env_hold`), and a refused bank now panics with the placement's reason.

## [0.9.19] — 2026-11-24

### Added
- `skill bake --mask-scope linear`: the DTG-MA mask on the output rows of every projection — the GDN
  in-projections and out_proj, q/k/v/o, gate, up and down — as the DTG-MA notebooks' DTGMALinear places it,
  instead of on the FFN neurons (`ffn`, the default). The CUDA resident step scales each projection's output
  by its gates and returns their gradient (the pre-gain output of o/out_proj and down is kept, the
  in-projections' is the recomputed one divided back; the token sums run in a fixed order); the gates train
  with the notebooks' AdamW and sparsity term (`--lin-l1`, λ times the mean over projections of their mean
  gate) under `--through-attn`, the FFN neuron gates stay open. `skill export --gains-from` writes a
  checkpoint as one f32 gain per output row (`.skillrowgain`), `skill apply` scales the base's rows and
  re-encodes them in each tensor's codec. Qwen3.5-0.8B (399 936 gates over 186 projections, 1.704 MB), RTX
  3060, 750 steps of 8 records, the 2000 dair-ai/emotion test texts through `serve` with the overlay: one-word
  answer 89.2 → 90.6 %, JSON answer 90.6 → 91.3 % against the FFN-neuron mask (LoRA r=16 on every linear
  layer, 43 MB: 91.6 / 92.0 %); 0.18–0.34 s a step. With every gate at 1 the step reproduces the base.

### Changed
- `skill bake` on CUDA, faster resident step (Qwen3.5-0.8B, `--mask-scope linear`, 32 JSON records a step,
  RTX 3060: 1247 → 855 ms): the output masks ride in row-scaled weight copies made once a step instead of
  scaling every projection's output and gradient (`bk_scale_rows`); the GDN forward runs on the NVG
  trainer's kernel (`nt_gdn_fwd`, a state column over four threads in registers, 4.1 against 4.9 ms a layer);
  the GDN chunk products of the backward take TF32 when Phase A is off strict f32 (`CMF_BAKE_A_STRICT=0`;
  the NVG trainer keeps f32); `--length-buckets` pads a record to its length rounded up to 32 tokens
  instead of a quarter-chunk bucket (87-token records went to 128). `CMF_BAKE_KT=<n>` times every kernel
  of the n-th training step.
- `skill export --gains-from CKPT.json`: a soft-folded skill (`skill bake --soft-fold --no-defrag`) stored as
  its per-neuron gains — one f32 per FFN neuron of each changed `down_proj`, σ(logit) from the bake's
  checkpoint, 0 for a closed neuron — instead of the folded tensors. The export rebuilds each changed down_proj
  from the base and the gains (dequantize, scale the columns, re-encode in the layer's codec) and stores it as
  gains only when the bytes equal the specialist's; any other changed tensor (a layer FCD trained) is stored
  whole. `skill apply`, full or `--overlay`, rebuilds the gains the same way.
  The Qwen3.5-0.8B market skills (`scripts/market-skill`): 0.378 MB instead of 88.4 MB, 24 of 24 `down_proj`
  byte-identical, `apply --overlay` in 0.41 s, and the served predictions on the 480 held records identical
  to the folded skill's (max |Δp| = 0).
- `CMF_BAKE_RES_BF16=1`: the CUDA resident Phase-A step takes its weight products (the projections, the FFN
  and their transposes) on bf16 operands with f32 accumulation — the precision torch's bf16 autocast trains a
  LoRA in, at twice TF32's tensor rate on a GeForce card; the frozen weights get a bf16 copy on the card
  beside the f32 ones, the activations are rounded on the way in, the attention products, the head and the
  GDN gates stay as they were. Default off: Phase A keeps strict f32. Qwen3.5-0.8B market skill (`range`,
  8 records of ~250 tokens a step, `--through-attn`), RTX 3060: 1.02 → 0.57 s a step (TF32 0.73), the
  750-step bake 1043 → 622 s; the mask gradient off the f32 one by 3–10 % (worst layer), the best held
  accuracy 68.75 % against 68.54 %. A LoRA r=16 on every linear layer with the same records and loss takes
  0.62 s a step in torch.

### Fixed
- `skill bake` on CUDA no longer drops to the layer path for the rest of a bake when the resident step runs out
  of card memory: the held evaluation's batch left its scratch and per-layer saves on the card, the next
  training step's allocation failed (batch 64 on a 12 GB RTX 3060), and every later step ran ~10× slower on
  the host path. The step now frees its scratch and saves — the frozen weights stay — and runs again on the
  card; the layer path takes over only when that fails too.
- The CUDA engine's lib tests compile again: `nvgt`'s GDN-core test called the bake's host entry
  `bake_gdn_bwd`, a name the NVG device operator of the bake now shadows inside `nvgt`.
- The NVG trainer's per-position GDN reverse kernel (`CMF_NVG_GDN_REV=kernel`, the reference of the chunked
  sweep) launches on an RTX 3060: a launch bound keeps its registers within a block of 512 threads, where the
  sm_86 build had failed with `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES`.

## [0.9.18] — 2026-11-24

### Added
- `skill bake --through-attn`: Phase A's mask gradient also runs through every frozen attention (and GDN)
  branch — o_proj, the output gate, the attention core, RoPE, the q/k norms and the projections, input
  gradient only — as the DTG-MA notebooks' autograd does. Without it a frozen branch was skipped and the
  mask saw no path from a prompt position to a later target, so a skill learned the answer's format but
  not what to copy into it. The patent-2 ODE task (300 templated equations, 510 steps of 4×64 tokens, mask
  lr 0.1, init 2.0, L1 0.56, soft mask), greedy 32 tokens over a raw prompt, 100 test equations with the
  training coefficients and 100 with coefficients never trained on, served on the card through the skill's
  overlay (q8_2f):

  | model | base, chat template, 300 tokens | skill, old gradient | skill, `--through-attn` |
  |---|---:|---:|---:|
  | Qwen3-0.6B | 65 % / 53 % | 49 % / 5 % (f16, M4) | 84 % / 75 % |
  | Qwen3.5-0.8B | 66 % / 44 % | — | 84 % / 96 % |

  The 0.8B's skill solves `y'' + k²y = 0` for k = 2 and 3 (20 of 20), which training showed with k = 1
  only. The CUDA resident step takes it: the forward keeps each layer's input, the backward recomputes the
  branch from it (P, the GDN streams) and runs it back on the card (`bk_attn_prep_bwd`, `bk_gate_bwd`; the
  GDN BPTT kernels). RTX 3060: a step of 4×64 tokens 0.1 s on Qwen3-0.6B (the layer path 0.6 s, an M4
  1.1 s), 0.3 s on Qwen3.5-0.8B (0.7 s), the same held-out PPL as the layer path (1.344, 1.273) and the
  whole 510-step bake in 67 s / 183 s; the skill decodes at the base's speed (261 / 247 tok/s).
- `skill bake --fcd-optim sgd`: Phase B with plain SGD under the same global-norm clip, the notebooks' FCD
  (lr 2e-4–5e-4). Adam's first step moves every trained weight by about `--lr-b`; clipped SGD moves all of
  them together by at most `--lr-b` in L2, so the notebooks' rate means a far smaller step than the same
  number under Adam.
- `skill bake` on a discrete Vulkan card: the whole Phase-A step resident on the card (`gpu_wgpu::bake_res`),
  the twin of the CUDA step — the ids go up; every layer (full attention or GDN, the masked FFN, both norms),
  the final norm and the scored rows' cross-entropy run there, and with a gradient the backward down to each
  layer's mask (through each frozen branch under `--through-attn`); the losses, their argmax and the mask
  gradients come down. RTX 3060, a step of 4 × 64 tokens, the layer path → the resident step:

  | | old gradient | `--through-attn` |
  |---|---:|---:|
  | Qwen3-0.6B (f16) | 0.90 → 0.21 s | 1.23 → 0.31 s |
  | Qwen3.5-0.8B (q8_2f) | 1.32 → 0.22 s | 1.66 → 0.32 s |

  The held-out PPL after 34 steps is the layer path's (1.555 / 1.554, 1.344, 1.431, 1.273); the whole 510-step
  bake with `--through-attn` takes 160 s and 167 s (CUDA 67 s and 183 s) and reaches CUDA's best held-out PPL
  (1.224, 1.201). The f32 tile GEMMs
  split a long K when their output is too small to fill the card (a 256 × 1024 product is 64 tiles; the head's
  backward summed 248k vocabulary columns in one thread) — also the closer sum: against f64 at K = 65 536 a
  relative error of 4.8e-7 against 4.5e-6. The cross-entropy takes the target's own terms from the other
  columns' sum, so a near-certain target keeps its digits. The backward reads the attention planes and GDN
  inputs the forward kept per layer, within `CMF_BAKE_RES_SAVE_MB` (default 1024), and recomputes them past it.
  `CMF_BAKE_RESIDENT=0` runs the layer path, `CMF_BAKE_SPLITK=0` keeps K whole; `CMF_BAKE_RES_CHECK=1` checks
  every resident step (CUDA or Vulkan) against the layer path on the same batch — the loss and each layer's
  mask gradient — and `CMF_BAKE_RES_PROF=1` prints the Vulkan step's sections. Unified memory keeps the layer
  path.
- `skill bake` on Vulkan: faster kernels under both the resident step and the layer path. The attention core
  (forward, both backward kernels) and the q/k norm + RoPE run on 32-wide subgroups where the device has them —
  a subgroup takes one key or query at a time with its lanes on vec4s of the head, so a dot product reads a row
  whole and closes with `subgroupAdd`, where a lane of the scalar kernels walked a strided row alone (same
  bindings and results, closer to f64; the scalar kernels stay for other devices and `CMF_BAKE_ATTN_SG=0`).
  The f32 tile GEMMs give each thread neighbouring vec4s of the tiles (owning 8 consecutive columns put two
  lanes of a quarter-warp on one bank), the backward's NN product reads x and w as vec4s, and both build
  without naga's bounds checks, as the trainer's kernels do (`CMF_BAKE_CHECKED=1` restores them). RTX 3060,
  4 × 64 tokens, 16:8 heads of 128 unless noted:

  | kernel | before | after |
  |---|---:|---:|
  | attention forward | 0.54 ms | 0.17 ms |
  | attention backward, q / kv | 1.67 / 0.89 ms | 0.31 / 0.17 ms |
  | the same at 2 × 512 tokens | 62 / 28 ms | 7.4 / 3.8 ms |
  | q/k norm + RoPE, forward / backward | 0.28 / 0.37 ms | 0.05 / 0.06 ms |
  | NT GEMM, the LM head (252 × 1024 × 151 936) | 4.5 TFLOPS | 5.6 TFLOPS |
  | NN GEMM, 1024 × 1024 × 4096 | 4.1 TFLOPS | 6.0 TFLOPS |

  A Phase-A step of the resident path: Qwen3-0.6B 0.21 → 0.15 s (0.31 → 0.19 s with `--through-attn`),
  Qwen3.5-0.8B 0.22 → 0.17 s (0.32 → 0.25 s), the same held-out PPL; the whole 510-step bake with
  `--through-attn` 160 → 97 s and 167 → 127 s (CUDA 67 s and 183 s), the same best held-out PPL (1.224, 1.201).
  `scripts/kbench` times a bake kernel on a
  card and checks it against f64 or another kernel without rebuilding the engine (it reads the shaders from
  `gpu_wgpu.rs` by name).
- `skill bake` on Vulkan: the GDN layers of a Qwen3.5-class model run the NVG trainer's f32 operator on the card
  (the backward replays it) instead of the host's f64 recurrence — the layer path's step with `--through-attn`
  5.3 → 1.7 s on Qwen3.5-0.8B, the same held-out PPL as CPU and CUDA.

- `skill bake --focus-tokens` (the exact classifier) on the resident step: the head is the class rows only and
  each target its class, the layer path's class-row softmax; it ran the layer path before (RTX 3060, Qwen3.5-0.8B,
  8 records of ~240 tokens: 5.35 s a step). The resident step against the layer path (`CMF_BAKE_RES_CHECK=1`): the
  loss to 1e-5, the mask gradient to 2.5e-5.
- `skill bake` on CUDA: a GDN layer's backward runs the NVG trainer's operator (the states at chunk starts, the
  reverse sweep as batched products over chunks) instead of the bake's per-position BPTT, which kept every state
  of every position — 1.55 s of a 2.1 s step at 8 × ~280 tokens; the step 2.14 → 1.01 s. The states at chunk
  starts are f16, so the mask gradient moves by 2.5e-4 against the layer path; `CMF_BAKE_GDN_NVG=0` keeps the
  per-position kernel. `CMF_BAKE_RES_PROF=1` prints the CUDA step's sections too.
- `serve`: `cortiq.class_tokens` scores through generation's own prompt path (the batched prefill, the device
  graphs; `Pipeline::prompt_next_logits`) instead of walking the prompt a position at a time — Qwen3.5-0.8B on
  CUDA, 231-token prompts: 1.4 → 23.6 requests/s, the same labels on 150 of 150 (probabilities within 0.024, the
  q8 codec's prefill against its decode path).

### Fixed
- wgpu, looped mHC stacks (SenseNova-Loop): on a card whose weight budget holds only part of the stack, the
  token and batch graphs run a device prefix and the host the rest; a cut inside an mHC range left the host's
  layers on stale streams while the live ones sat on the card — garbage after the first token, with drafts and
  without (reported on Windows). The host's layers now start from the card's streams, read back at the cut
  (the token's, or a prompt chunk's rows), and the prefix stays where the budget puts it. Apple M4 over wgpu,
  SenseNova-Loop-9B q4tp under a 4.2 / 5 GB budget (prefix 38 / 46 of 56 layers): the whole graph's answer.
- `skill bake --through-attn` on Vulkan: the wgpu `gemm_dx` wrote its product over dX where the contract (and the
  CPU and CUDA twins) is dX += dY·W, so a GDN layer's four projections kept only the last one's gradient
  (Qwen3.5-0.8B: held-out PPL 2.764 after 4 steps against 2.441 on CPU and CUDA).
- `skill bake` on Vulkan: the strict-f32 Phase A (the default) declined every wgpu chain — their GEMMs are the
  f16-staged coop kernels — and ran its products on the host, 7.7 s a step of Qwen3-0.6B on an RTX 3060 against
  0.7 s with `CMF_BAKE_A_STRICT=0`. A discrete card now takes plain-f32 tile kernels with the coop kernels'
  interface (`F32T_NT_SRC`, `F32T_NN_SRC`) there and on coop-less devices: 0.9 s a step with the strict
  phase's numbers (held-out PPL 1.555, as on the host), 1.2 s with `--through-attn` (11.0 s). Unified memory
  keeps its BLAS arm.

## [0.9.17] — 2026-11-23

### Added
- MiniMax-H3: H3-Tiny's few-step student (MeanFlow) packs and runs. `animate-pack --dit` takes the ComfyUI file's
  low-rank adaLN (`linear_2(linear_1(silu(temb)))`, rank 8), its dense final adaLN and both time embedders; the
  runtime evaluates `temb(t, r) = emb_t(t) + emb_r(r − t)` for every modulation row, a row now being a `(t, r)` clock —
  the target rows' endpoint is the next point of `linspace(1, 0, steps + 1)` on the video shift, condition rows keep
  `r = t` — on the host, so CUDA, Vulkan and Metal run it unchanged. `animate --steps` defaults to the file's own count
  (6 for the student, 4 for the Turbo files). `animate --ref <ppm>` (repeatable) is ref2va: each picture enters the
  prompt as `<Picture i>: ` and a vision block and the DiT as a reference latent at its own aspect. RTX 3060 (12 GB),
  CUDA: `h3tiny-17b-fewstep-clipproj4b-q4tp.cmf` (13.0 GB) renders 512×288 × 39 frames with sound in 24 s at 4 steps,
  where the Turbo small file takes 408 s (its DiT does not fit the card).

### Fixed
- MiniMax-H3 `animate`: `max_tokens` cut the prompt INCLUDING the picture blocks ahead of it, so two references on a
  768×448 canvas (672 vision rows) left a span past the sequence and the encoder panicked (`qwen3te.rs:661`); the cap
  now applies to the prompt's text after the pictures.

## [0.9.16] — 2026-11-22

### Added
- CUDA, Inkling (`inkling2_loop`) on a card smaller than the file: the dense part, the head and the drafter stay on
  the card and the routed experts are placed by how often a token reads them — the loop layers (applied `passes`
  times a token) first — with the rest in mapped host memory, read by the same kernels over the bus
  (`place_experts`). Past the weights the card keeps the K/V of every application, the row planes the build takes
  after them and a GiB for cuBLAS and the call graphs. `CMF_GPU_VRAM_MB`, `CMF_HYB_RESERVE_MB`, `CMF_MAX_SEQ`,
  `CMF_INKLING_ROWS` and `CMF_HYB_HOST_EXPERTS=0` steer it; a card that holds the whole stack builds as before.
  RTX 3060 (12 GB): Inkling-2-Mini decodes at 63.3 tok/s and reads a 4 096-token prompt at 1175 tok/s with 4.9 GB of
  experts in host memory, where the build used to decline the card (7.2 tok/s on the host's CPU).
- Metal, Inkling (`inkling2_loop`): DSpark speculative decoding, on by default when decoding greedily
  (`CMF_INKLING_SPEC=0` turns it off). The drafter runs on the GPU (`ink_ds_*`, its 8-row block on the simdgroup
  matrices, `ink_q8mm8`); a verify of up to 8 rows goes through the decode kernels a row (the experts a (row, pick):
  on the M4 their unpacking is the limit, and reading a shared expert once for its rows measured slower), the
  projections and O through the narrow GEMM (`q4tp_mul_mm_n8`), the head read once, the picks on the GPU; the
  convolutions keep their input rows and roll back to the accepted prefix. A round verifies the drafts that pay by
  their probabilities, calibrated online by how often they held, at the step prices it measures, and rounds that
  lose to plain decoding send it to plain steps for 8–16 tokens. MacBook Air M4, 384 tokens: code 24.6 → 28.8
  tok/s, JSON 24.8 → 33.2, a short story 24.8 → 23.7.
- `CMF_INKLING_DRAFT_TABLE=RANKING:N`: the drafter scores N tokens only (a ranking file's first, the Markov head's
  unigram prior after them); `cargo run --example ink_tokfreq` writes a ranking from a corpus under the file's own
  tokenizer. M4, 32 768 tokens: a draft 13 → 8 ms; code 29.3, JSON 34.8, story 24.7 tok/s.

### Fixed
- Inkling: a DSpark round whose verify, rollback or row logits failed on the card handed the sequence to the host
  without its caches, and the next token read past a one-row cache and panicked (`inkling.rs:791`). Every path off
  the card now replays the sequence's tokens on the host (`card_dropped`), and the host replays them itself when its
  caches miss positions the tokens have (`host_catch_up`).

## [0.9.15] — 2026-11-22

### Changed
- CUDA, Inkling (`inkling2_loop`) decode: the small kernels fused and every load issued before its sums —
  `ink_mix2` (a block mix in one exchange, its states in registers, the norm in its epilogue), three message gates a
  launch (`ink_gate_down3` / `ink_gate_out3`), the norms a launch (`ink_rms3`), the attention merge with its output
  gate, the experts' mixture inside the post (`ink_post_mx`), q, k and v in one matvec over three input planes, the
  router and the expert pick in one launch (`hy_moe_route1`: the last block picks by a parallel rank; a verify's
  rows sum their router as a decode row, `hy_moe_router4`, so rolled-back drafts still give plain decoding's text
  byte for byte), the attention tile four keys in flight; the matvecs find their job by one ballot, read their
  ladders into registers, prefetch a fixed set's weights before the dependent-launch wait, take 32 warps a tile on a
  matrix narrower than the card, and read one group ahead on sm_120. 3-D launches carry programmatic dependent
  launch too. RTX PRO 6000 Blackwell: decode 127.3 → 220.1 tok/s; WikiText-2 perplexity unchanged (9.060 at
  12 × 512). `CMF_INKLING_FUSE=0` restores the stage-a-launch kernels.
- CUDA, Inkling prompt: attention as a flash kernel on the tensor cores (`ink_attn_flash`: no stored scores, the
  relative bias of a 16 × 64 tile from one band product with the bf16-split table, a running softmax, the sink at
  the end); prompt calls of 4096 rows on 40 GB cards and more (2048 at 24 GB, else 1024); the routed experts
  grouped in parallel (`hy_moe_group2`), read in place through the places' row map, the group's scale folded into
  the f16 weights once (no per-tile unpacking) and their B tiles by `ldmatrix`; the dense weights kept as f16
  between calls while free memory allows (`CMF_INKLING_WF16_MB`); the message gates without the normed copy of
  their inputs, F and G in one GEMM; the norms and the output gate straight to f16. RTX PRO 6000: a 2 048-token
  prompt 7 843 → 13 997 tok/s, 16 384 6 434 → 13 537, 32 768 4 002 → 12 171; perplexity unchanged (4 × 2048 6.159,
  1 × 16384 5.368). `CMF_INKLING_FLASH=0` brings back the cuBLAS attention.
- DSpark's depth policy times plain decoding itself instead of scaling its price from a verify's with the L4's
  ratios (on the RTX PRO 6000 a story drafted at 197 against plain decoding's 215 tok/s).
- Metal, Inkling: a decode call's stages fused — the five attention projections in one q4tp launch (`ink_mvq`, the
  backend matvec's arithmetic), the sinks and per-token taps in one (`ink_fmv3`), qr with kv, the output gate in the
  attention, the block mixes with their norms, the three message gates in two launches; a prompt call's attention as
  a flash kernel on the simdgroup matrices (`ink_attn_fl`), whose perplexity is the CPU's (2 × 1024: 7.340 against
  the CPU's 7.340; the old kernel 7.364). MacBook Air M4: decode 24.0 → 25.3 tok/s with the same greedy text, a
  2 048-token prompt 136.6 → 152.1 tok/s. `CMF_INKLING_FUSE=0` / `CMF_INKLING_FLASH=0` restore the old launches.

## [0.9.14] — 2026-11-22

### Changed
- Metal, Inkling decode: the routed experts with every lane busy (`ink_moe_gu8`: halves of 16 lanes on four rows,
  `ink_moe_dn8`: a pick a quarter of 8 lanes; the old kernels left a third of the lanes idle on gate/up and almost
  half on down), the block mixes and message gates through one exchange (bit for bit the same), the router and the
  small f32 matvecs on float4 loads. MacBook Air M4: 21.9 → 23.9 tok/s, the same greedy text. `CMF_INKLING_DEC8=0`
  restores the old kernels; `CMF_INKLING_SKIP=attn,gates,proj,o,moe` leaves stages out to measure them.
- CUDA, Inkling: programmatic dependent launch on sm_90+ (Hopper, Blackwell): every `ink_` and `hy_` kernel opens
  with `griddepcontrol.wait` / `launch_dependents` (no-ops without the launch attribute), the arm's launches carry the
  attribute. RTX PRO 6000 Blackwell: decode 122.7 → 127.6 tok/s, a 2 048-token prompt 7 354 → 7 751 tok/s, the same
  greedy text. `CMF_INKLING_PDL=0|1` forces it.

## [0.9.13] — 2026-11-22

### Added
- thinkingmachines/TML-d24-varloop-research (`inkling2_loop` with `loop_config.is_varloop`) converts natively, and
  `--loops N` (`CMF_INKLING_PASSES=N`) runs the looped layers 1 to 5 times (the file's 3 by default; a warning on a
  file not trained for it). Published 4-bit file, WikiText-2 perplexity at 1 / 3 / 5 passes: 9.930 / 9.239 / 9.218
  (the release's layers in f32: 9.784 / 9.134 / 9.118); NVIDIA L4 decode 98.5 / 50.6 / 34.7 tok/s.
- DSpark speculative decoding for `inkling2_loop` on CUDA: the converter packs the release's drafter
  (`mtp.safetensors`: three dense layers and the Markov head, its head folds made at conversion) as `mtp.*`; the
  engine taps applications 5, 23, 41 and the final normed state in every target call, runs the block and the head on
  the card, verifies the anchor and the drafts in one call (each row's pick on the card) and rolls the convolution
  rings back to the kept prefix. Each round's drafts follow measured tokens per millisecond (plain decoding is one of
  the depths); `CMF_INKLING_SPEC=0` turns it off, `=N` pins N. Checked against an f32 PyTorch drafter
  (`scripts/varloop/dspark_ref.py`): same drafts. L4, greedy: code 50.6 → 78.2 tok/s, JSON 50.5 → 68.7, prose ±3 %.

### Changed
- CUDA, Inkling prompt path: message gates as f32 cuBLAS GEMMs, attention as batched cuBLAS GEMMs around a masked
  softmax, routed experts through tensor-core kernels (`ink_moe_mma2`: 64 rows a job, rows staged through a cp.async
  pipeline). A 512-row call on an L4 1000 → 319 ms; a 2 048 / 8 192 / 32 768-token prompt 4.02 / 18.75 / 113 s →
  1.38 / 5.97 / 32.0 s.
- wgpu, Inkling decode: the routed experts four rows a workgroup (`ink_moe_gu4` / `ink_moe_dn4`), the block mixes and
  message gates through one reduction tree, the router and small f32 matvecs on vec4 loads. Vulkan on an L4:
  19.0 → 35.7 tok/s (after a 2 048-token prompt 16.6 → 27.9), the experts 28.8 → 8.1 ms a token. A prompt's 4-bit
  dense matrices and its routed experts (grouped by expert, `ink_moe_coop`) on the cooperative-matrix units where the
  device has them (`CMF_INKLING_COOP=0|dense|moe`): a 2 048 / 8 192 / 16 384-token prompt 18.1 / 82.5 / 189 s →
  12.9 / 60.7 / 149 s, perplexity 9.237 / 7.576 (CUDA 9.239 / 7.580). `CMF_INKLING_PROF=1` times each kernel by GPU
  timestamps.
- Metal, Inkling prompt: message gates as three f32 GEMMs on the simdgroup matrices. M4, a 2 048 / 8 192-token prompt
  18.3 / 83.9 → 15.3 / 74.2 s.

## [0.9.12] — 2026-11-21

### Added
- maxwell-model/Maxwell-V1-Flash (`maxwell_moe`, 35B mixture of experts, 3B active a token) converts natively
  (`cortiq convert`, profiles `q8_2f` and `q4tp`) and runs on its own stack: four residual streams with
  manifold-constrained hyper-connections (the DeepSeek-V4 form, a Sinkhorn mix of 20 rounds, a learned closing
  fold), GQA with a per-head q/k RMSNorm, a dense FFN in three layers and 42 routed ones (sigmoid router, a
  selection bias, 12 of 256 experts and an ungated shared expert), and the model's block-sparse attention: a query
  attends to the first 1024 positions, to its block of 128 and the seven before it, and to 16 blocks each layer's
  indexer picks for each KV group by the block's best token score; below 4096 positions that is every position.
  On the CUDA hybrid the indexer and the block choice run on the card (`hy_route_*`, the routed blocks a bit set
  the attention kernels read); the wgpu graphs take the stack while its attention is dense, and past 4096
  positions the sequence continues on the host. The embedding is stored f16 and read a row a token from the
  file's mapping (the frequent tokens' rows have a maximum of 15 RMS, which an 8-bit row loses 3.5 % of), the
  file carries the release's sampling (temperature 0.6, top-p 0.95, top-k 20) and `cortiq serve` gives the model
  one slot. The checkpoint's multi-token-prediction layer is converted too (`mtp.0.*`; `CMF_MAXWELL_BASE=<file>`
  adds it to an existing file of the model, nothing else re-encoded): with `CMF_MAXWELL_SPEC=1` the CUDA decode
  drafts with it — every stack call is the chosen token and the layer's draft of the next, a taken draft's row is
  on the card already and only its head runs. The text is the same with and without it; on an L4 72–75 % of the
  drafts are taken and decode goes from 65.5 to 67.2 tok/s (a pass reads the head 2.75 times), so it is off
  by default. Perplexity of the q8_2f file against Transformers bf16 on the same windows:
  WikiText-2 33.071 (32.804), Rust 7.048 (7.049), Python 7.160 (7.026), and over 2 × 6144 tokens of WikiText-2,
  past the dense range, 20.675 (20.755); the q4tp profile (experts rounded without calibration, the rest
  q8_2f): 32.380, 7.192, 7.554, 20.947. The published 4-bit file (every matrix but the head GPTQ-calibrated, see
  below): 31.782, 7.215, 7.513, 20.610. On an NVIDIA L4 (24 GB, CUDA) it decodes at 66 tok/s with every weight on
  the card (a 2048-token prompt in 2.0 s, a 30 000-token one in 68 s and 34 tok/s after it), the 8-bit file at
  38 tok/s after a 2048-token prompt with its experts streamed; over Vulkan the 4-bit file at 40 tok/s.
  The same card runs Qwen3.6-35B-A3B q4tp (40 layers, 8 experts a token, no hyper-connections) at 92 tok/s.
- `cortiq quantize-moe` takes Maxwell: the routed FFNs' input rows and each token's experts are tapped on the
  CUDA prompt path (`gpu::moe_tap_begin`; 65 536 tokens in 258 s on an L4, a capture-only run with
  `CMF_GPU=cuda CMF_MOE_HOST=1`), the experts' full-precision weights come from the checkpoint
  (`block_sparse_moe.experts.E.{w1,w3,w2}`), the encode runs on the device as for the other families; the
  dense layers have no experts and are left alone. With a prior of 2048 pseudo-rows (`CMF_MOE_PRIOR=2048`; an
  expert sees one token in twenty, some a few hundred rows) the 4-bit file's perplexity goes from 32.400 /
  7.421 / 7.489 / 21.352 (WikiText-2 / Rust / Python / WikiText-2 over 6144-token windows, experts rounded) to
  31.782 / 7.215 / 7.513 / 20.610; without the prior to 32.316 / 7.205 / 7.620 / 21.567.
- wgpu: Maxwell's block-sparse attention on the card (`gpu_wgpu::broute`, the CUDA arm's `hy_route_*` and the
  host's `maxwell::route_blocks` its specification): the indexer's projections, norms and rotation, an index-key
  mirror a layer, the candidate blocks' scores, every (row, KV group)'s block list, and the attention over the
  listed blocks in parts (64 positions for a token, 256 for a prompt chunk, a KV group's heads together), merged a
  head a row. A routed layer keeps its own f16 rows (keys and values of the KV groups and the index key, 104 KB a
  position over 45 layers, as on CUDA) and runs its whole attention in these kernels, the dense range included.
  On an NVIDIA L4 over Vulkan the 4-bit file's WikiText-2 perplexity is 31.754 over 512-token windows and 20.662 over
  6144-token windows (CUDA 31.782 / 20.610), a 24 GB card holds 17 088 positions beside the weights (past them the
  sequence continues on the host, with a warning), and a 16 384-token prompt runs on the card. Its K/V mirrors grow
  in steps of 1024 positions (`gpu::wgpu_kv_step`) and are sized for the whole prompt at its first chunk; a
  prompt's chunk rows follow the card memory left (`maxwell::wgpu_chunk_rows`).
- A model may ask the wgpu backend for card room beyond its default reserve before the device is set up
  (`gpu::wgpu_reserve_at_least`) and name the weights its graphs need on the card whole
  (`gpu::wgpu_keep_at_least`): the reserve does not take the weight budget below them while the default budget
  holds them. Maxwell asks for the rows of its dense range and for its weights. On a 24 GB card the 4-bit file's
  weights stay on the card (19.3 GB) and a sequence leaves it for the host, with one warning, past the positions
  the rest of the card holds (the wgpu graphs keep a key and a value a head of every position, 1.4 MB a position
  here: about 2 200), where an allocation used to fail (a panic in wgpu at a 3072-token prompt).

### Changed
- CUDA hybrid arm: a stack that keeps every position on the card (Maxwell's block route: 101 KB a token over 45
  layers) holds its context's rows in the plan's reserve beside the expert slots: the rows of `CMF_MAX_SEQ`, or
  with none named the rows that fit beside weights that stay on the card whole (4096 at least, 32 768 at most;
  else the cap's rows with the experts streamed). Its mirrors counted by themselves, the rest of its reserve is
  a GiB and a prompt chunk's scores (512 rows × heads × 4 B a position) instead of the plain eighth of the card;
  a model may keep room for weights that go on the card after its stack (`gpu::plan_extra_reserve`: Maxwell's
  MTP layer when drafting is on). At the plain eighth of the card a 24 GB card filled with
  Maxwell's 4-bit experts sent a 6144-token window to the host; with the cap's 32 768 rows always reserved it
  streamed the experts of a file that fits (44.6 tok/s against 55.5 resident). A block-routed stack streams a
  spill past 1/32 of its experts instead of 1/8 (read over the bus after 24 576 positions: 23.2 tok/s, streamed
  31.0).
- CUDA hybrid arm, the block route: a row that attends to its whole past makes no index query, and a call of
  such rows records neither the candidates' scores nor the choice (the attention reads no bit set); the
  candidates' scores read a key once for every KV group instead of once a group. Perplexity and text unchanged
  bit for bit.
- CUDA hybrid arm: the DeepSeek-V4 form of the hyper-connections (GLM-5.3, Maxwell) computes its Sinkhorn mix a
  thread a cell instead of on one thread: 52 → 15 µs a sub-layer on an L4, the operations in the same order.
- `GraphMhcDsv4::rms_eps` below zero adds the epsilon to the RMS itself (`1 / (rms + eps)`, Maxwell's router) on
  CUDA and wgpu; a learned closing fold is admitted over the DeepSeek-V4 form as over the identity one.

### Fixed
- wgpu on Apple silicon (`CMF_GPU=wgpu`): the weight budget is three quarters of Metal's recommended working set
  instead of unlimited (a 20.5 GB Maxwell file was planned whole onto a 24 GB M4's shared memory), and a stack past
  it streams its routed experts through slots fed from the file's mapping (no system-memory banks or RAM tier on
  shared memory; a miss's pages are faulted in on the fill threads, 4.0 → 1.7 ms an expert). `gpu::vram_budget`
  reports wgpu's budget while it runs on macOS. Maxwell's 4-bit file on a MacBook Air M4 over wgpu: WikiText-2
  perplexity 28.057 against 28.066 on the CPU (two 512-token windows), 9 tok/s decode against 14–16 on the CPU,
  which stays the default there. `CMF_STREAM_STATS=1` prints the stream's waits, gaps and submits.
- wgpu on Apple silicon: `CMF_WGPU_NOCOPY=1` reads a MoE layer's routed experts in place from the file's mapping
  (`gpu_wgpu::nocopy`: one no-copy Metal buffer a layer, the gate/up/down planes bound at their offsets, an expert the
  file's stride on) — no stream and no wait for the picks. Off by default: Metal keeps a command buffer's buffers
  resident whole, and on a 24 GB M4 the 17.7 GB of Maxwell's banks did not stay in memory beside the system (each
  token re-read them from the disk).
- wgpu batch graph: the expert-grouped MoE prompt kernels made their bucket, entry and slot-row buffers anew for
  every layer of a call and kept them to its submit (Maxwell: 106 KB a row a layer, 2.2 GB for a 512-row chunk); one
  set now serves every layer and call (`moeg_bufs`). Same perplexity.
- Maxwell over wgpu: `cortiq ppl` scored a window's rows with a matmat of the head, which uploaded a second copy of
  it beside the graph's and ran a 24 GB card out of memory at the second window; the rows go through the graph's own
  head now.
- wgpu token graph: a stack with its own runtime (Hy4-flash, GLM-5.3, Maxwell) takes no device prefix, and the
  graph ran one anyway when the layers passed the weight budget: the caller read the boundary hidden as the
  whole stack's and stale logits as the token's (a 6 GB budget under Maxwell's 4-bit file on an M4 wrote empty
  tokens at "31 tok/s"). The graph declines now and the host runs the token.
- CUDA: Dory's prompt arm launched `hy_softmax_h` with 9 of the kernel's 11 arguments (its window and sink
  pointer read past the argument array); it passes all of them now.

## [0.9.11] — 2026-11-21

### Added
- thinkingmachines/Inkling-2-Mini (`inkling2_loop`) converts natively: the release's NVFP4 (layers 0–19) and MXFP8
  (20–23) experts are decoded and stored as q4tp, q8_2f or byte for byte (`--quant nvfp4`). Its own stack on the
  host, CUDA, Metal and wgpu: 24 layers, layers 6–17 three passes (48 applications, each with its own keys, values
  and convolution rings), a learned relative bias over 1 024 distances instead of RoPE (log-scaled queries on the 4
  full layers past 8 192 positions), per-token sinks, sigmoid output gates, short convolutions on keys, values and
  both residual branches, block attention residuals, message gates between passes, 128 σ-routed experts with a
  softcapped SwiGLU, a logit softcap. Perplexity of the published 4-bit file (q4tp experts, GPTQ dense trunk, 8-bit
  head) against the release's layers in f32 (transformers PR #51050) on the same windows: WikiText-2 9.057 (8.944),
  2 × 4096 tokens 7.383 (7.310), Rust 3.148 (3.124), Python 2.861 (2.851); Vulkan 9.057 / 7.377, Metal 9.055 / 7.380.
  Text only: the vision tower and the MTP drafter are not converted.
- Inkling's chat format: the thinking-effort line (`--reasoning-effort`, the server's `reasoning_effort`;
  `--no-think` and `enable_thinking: false` give effort `none`), its thinking and JSON tool-call parts decoded as
  `<think>` / `<tool_call>` for the CLI stream and the server (`reasoning_content`, `tool_calls`). `serve` runs it
  with one slot.
- `cortiq requant --quant q4tp-dense --calib FILE…`: GPTQ of a file's dense trunk through the host stack (a looped
  model's projections take one Hessian over all their passes). Inkling-2-Mini's trunk: 15.00 → 14.69 GB, CUDA decode
  41.6 → 47.1 tok/s, perplexity +0.3 %.
- CUDA, Inkling: a prompt path (calls of up to 512 rows, `CMF_INKLING_ROWS`: the weights expanded to f16 through
  cuBLAS, the routed experts grouped by expert as the hybrid prompt path's), decode attention split over 256-key tiles,
  the arm's buffers carved from shared slabs. NVIDIA L4: decode 51.7 tok/s; a 2 048 / 8 192 / 32 768-token prompt in
  3.82 / 18.2 / 111 s (12.9 / 54 / — s at 16 rows a call), decode after it 48.5 / 45.9 / 39.1 (38.0 / 32.3 / —);
  peak card memory 21.0 → 15.1 GB (the driver rounded each of the 6144 expert matrices up to an even megabyte).
- Metal and wgpu, Inkling: prompt calls of 256 / 128 rows with the routed experts grouped by expert as GEMMs (Metal:
  the backend's `q4tp_mul_mm` over gathered rows; wgpu: a tiled WGSL GEMM), Metal's dense matrices through
  `q4tp_mul_mm`. Apple M4: a 512-token prompt in 3.70 s (15.5 s before, on the file with an 8-bit trunk), decode
  21.5 tok/s; Vulkan on an L4: a 2 048-token prompt in 17.9 s (64 s), decode 18.7. `CMF_INKLING_MOE=pick|loop|gemm`
  picks the expert kernels.
- NVG on CUDA: `convert --quant blr --blr-method nvg`, `nvg-bench` and `nvg-train` (with `--mask-keep`) run whole
  on the card under `CMF_GPU=cuda` (a build with the `cuda` feature), with no Vulkan adapter — the calibration
  forward and its Grams, the encoder (cuBLAS products, a blocked Cholesky, the eigensolver, the output-side knots
  as kernels) and the trainer. Files, snapshots and training states are those of the wgpu path; a state saved by
  one backend resumes on the other. On one RTX PRO 6000 Blackwell against wgpu on the same card: Qwen3.5-0.8B at
  1.0 bpw converts in 64 s (492 s), a layer's calibration 0.45 s (2.6 s), its encode 1.5–1.7 s (17 s); a training
  step of 8 × 512 tokens with signs 0.28 s (0.69 s), 1 M tokens in 97 s (227 s), held-out KL 1.4440 (1.4490).
  Qwen3.8-27B at 0.55 bpw: 2.97 s a step (5.48 s), 1 M tokens with their teacher pass in 16.2 min (29.5), the
  teacher pass 5.0k tok/s (2.7k), a layer's encode 28–30 s (103–107 s). The trainer keeps h and g
  in the f16 sign planes, so a layer input is staged once and the scales' gradients are row sums of the sign
  gradients; the GDN recurrence runs forward in 512-thread blocks and backward as batched products over chunks of
  64 positions (a layer's reverse sweep 7.0 ms where a per-position kernel takes 12.7); the rank activations of a
  step's forward serve its recompute (`CMF_NVG_ACACHE_GB`). The encoder's job threads queue on streams of their
  own, and a tensor's two candidates are built on two threads. A conversion repeated on CUDA gives the same bytes.
  `docs/BLR_NVG.md` §8, `docs/CUDA.md`.
- `convert --blr-channel-scale ALPHA` (device encoder): SFq's input channel scale for NVG, off by default. On the
  0.8B at 1.0 bpw it makes the untrained file better at every seed — the KL to the teacher 3–4 % lower, WikiText-2
  perplexity about 15 % (730 → 608 at 1.0) — and the reference training erases the difference. What does survive
  the training is a gentler fit: `--blr-rho 0.1` on four times the calibration rows ends 2 % lower in held-out KL
  at three training seeds (−1.6 … −2.5 %), reaching the unchanged file's final KL at about step 195 of 256.
  Defaults unchanged; not repeated on the 27B. `docs/BLR_NVG.md` §8.6.
- SFq inside NVG at 0.55 bpw (device encoder, both backends, all off by default): `CMF_NVG_CD=passes` — SFq's code
  refinement for NVG's input-side signs, exact coordinate descent over the columns of `diag(g)·S_V` (each column
  solved by the input-side search's own column solver against the exact residual of every other column and path,
  its change sent to all of them by one device GEMM per 128 columns; the error never rises), `CMF_NVG_CD_RIDGE`
  for SFq's ridge in its Gram; `CMF_NVG_CS_DAMP=orig|only` for `--blr-channel-scale` — the scaled encoder with the
  original basis's damping, or no change of basis and only the scaled basis's damping, a ridge of its own per
  input. In NVG an input scale is absorbed exactly by g, so SFq's scale has no group step to even out: the tensors'
  errors stay the same and the scale's gain lives in that damping. Qwen3.5-0.8B at 0.55 bpw, untrained: held-out
  KL to the teacher 4.324 → 4.166 with `--blr-channel-scale 0.75` (WikiText-2 / C4 perplexity 1770 / 2150 →
  1528 / 1695), 4.187 with the per-input ridge alone at α 1.0, 4.377 / 4.348 with the refinement without / with the
  ridge; after 1 M tokens of training all within 2.5 % of each other. Qwen3.8-27B at 0.55 bpw, converted whole on
  CUDA from the bf16 checkpoint: untrained KL 3.463 → 3.427 with `--blr-channel-scale 0.75` (WikiText-2 / C4
  152.1 / 418.1 → 146.8 / 404.2), 3.451 with the per-input ridge. `docs/BLR_NVG.md` §8.6,
  `docs/Q2TP_SCALE_REFINE.md`.

### Changed
- NVG device encoder, both backends: the flips of the input-side column search run on the host thread that encodes
  the tensor, the feedback between column blocks stays a device GEMM. The search is sequential twice over, so a
  device runs it as one block on one multiprocessor — about a microsecond a flip at any rank, 38 s of the 51 a
  Qwen3.8-27B `down_proj` took on CUDA — while a host core passes over the r candidates in vector registers.
  Qwen3.8-27B, a layer's encode: on CUDA 90–96 → 38–40 s with one tensor in flight and 28–30 s with three (with
  the encoder's own streams and candidate threads), on wgpu 149 → 103–107 s. Qwen3.5-0.8B on CUDA: `down_proj`'s
  search 1.57 → 0.48 s; on wgpu a layer's encode 17.8 → 14.2 s. The same search with its
  sums in another order: files differ in the fourth digit of a tensor's error, and after the reference training
  four conversions end at KL 1.4622 and 1.4546 (device kernel), 1.4669 and 1.4595 (host flips).
  `CMF_NVG_GV=device` keeps the kernel (x86-64 hosts without AVX2 + FMA use it too). `docs/BLR_NVG.md` §4.1.
- `nvg-train --sign-lr`: the help says what a trained file takes (about a quarter of `auto`; at the full rate the
  guard halves it twice on its own).

### Fixed
- Tokenizer: BPE `ignore_merges` (o200k-style vocabularies) — a word that is a vocabulary entry is that entry; before,
  Inkling's tokenizer split 29 extra tokens out of WikiText-2 test.
- `bench` timed an Inkling prompt a token at a time (`forward_ids`); it now takes the route generation takes.
- CUDA GPTQ (`gpu_cuda/gptq.rs`): the Cholesky's upload by `cublasSetMatrix` is followed by a wait on the legacy
  stream before work queued on the backend's stream reads the block (from pageable memory the call returns before
  its copy lands; the same order gave the NVG encoder an occasional "Gram not SPD").
- `nvg-bench --layer L --gram-cache PREFIX` notes the layer beside the cached Grams and refuses a prefix captured
  for another layer; before, the second layer was encoded on the first one's inputs without a word.

## [0.9.10] — 2026-11-21

### Fixed
- Far field beside exact rows (the Turbo files that keep rows exact): the skeleton's pseudo-inverse takes a ridge
  of 1e-4 there (1e-6 before, and still 1e-6 where no row is kept exact). A query that reads an exact row lies
  off the landmarks' span, and at 1e-6 its far mass came out with either sign and any size; where it was large
  it drowned the row. Aion-1.0-Instruct Turbo on CUDA answered one planted-fact prompt of 24 with a loop of two
  characters, and which prompt it was moved with the rule the landmark means followed. Now 12/12 at about 13 000
  tokens and 12/12 at about 27 000 (11/12 and 12/12 before; Transformers bf16 12/12 and 11/12), the same at ridges
  of 1e-5 and 1e-3. `CMF_O1_RIDGE=1e-6` gives the skeleton as it was. Reading in chunks over Vulkan is unchanged
  (9/12 and 7/12).

## [0.9.9] — 2026-11-20

### Added
- microsoft/Aion-1.0-Instruct-2.3B (`aion_instruct`) converts natively: GQA with per-head q/k RMSNorm, 21 sliding
  layers (window 2048) on plain RoPE and 7 full layers on YaRN ×16, keyed by layer type as Mellum's
  `rope_parameters`. Perplexity of the q8_2f file against Transformers bf16 on the same windows: WikiText-2 14.251
  (14.239), 4 × 4096 tokens 9.469 (9.464), Rust 7.661 (7.657), Python 7.263 (7.264).
- Chat templates may call `strftime_now(fmt)` (transformers' clock helper: Aion, Llama 3.x); before, such a
  template failed to render and the prompt fell back to ChatML.

### Changed
- CUDA hybrid arm: Aion's sliding-window layers keep only their window on the card, as Hy4-flash's gated layers
  do (other sliding stacks keep the whole history until measured). Aion-2.3B q4tp on a Colab L4: card memory at a 16k / 30k
  prompt 4.33 / 6.15 → 2.98 / 3.63 GB, decode after it 73.0 / 52.6 → 94.8 / 79.0 tok/s; q8_2f at 16k 56.3 → 68.8;
  perplexity over 4 × 4096 tokens unchanged (9.469). `CMF_HY4_MIRROR_WIN=0` keeps the whole history.
- wgpu batch prompt: a file whose dense FFN is 8-bit reads its q8_2f matrices from 1024 rows on the matrix units
  (4096 before; four-bit files keep 4096, `CMF_Q82_COOP_ROWS` overrides). Aion-2.3B q8_2f on an L4: first token of
  2k / 8k / 16k 4.73 / 20.8 / 43.3 → 1.25 / 6.39 / 15.5 s, perplexity unchanged (14.251).
- Aion: YaRN's attention amplitude folds into the q/k norms of its 7 full layers (the 21 window layers have none
  of their own); every other sliding stack keeps the scale in the rotation, as before. Perplexity unchanged (4 × 4096 tokens 9.469 on CUDA and Vulkan); the Turbo far field
  reads the facts of 13k-token prompts 4/4 on Vulkan (3/4 before).
- Far-field landmarks come from the rows past a seal's sinks and the rows it keeps exact (those never enter the far
  field, yet the segment means held them all in the first segment: 248 kept rows of 816 made its landmark an outlier
  and the kernel matrix ill-conditioned). Aion Turbo at 27k tokens: one planted-fact prompt answered with garbled
  text from 216 kept rows on, and with 248 rows in 6 of 8 one-word shifts of the prompt; now every one right, and
  planted facts on CUDA 4/4 at 13k and 4/4 at 27k (3/4 before, bf16 3/4). Every Turbo file with exact rows seals
  this way now (Dory's too); `CMF_O1_LM_ALL=1` keeps the old means. `CMF_O1_SEAL_DIAG=1` prints a seal's magnitudes.
- Aion's sliding layers keep only the rows their window reads on the host (as Spark-X2.5's and LFM3's), and its
  Metal K/V mirrors are f16. MacBook Air M4, q4tp at 16 384 tokens: K/V 3.77 → 1.62 GB, decode 33.0 → 42.2 tok/s,
  first token 56 → 44 s; the Turbo file 2.95 → 0.83 GB, 44.7 tok/s. Perplexity unchanged.
- wgpu decode of Aion: its 7 full-attention layers take the uniform arms (the flash-decoding attend) over the
  mirrors the prompt's per-layer-geometry arm filled, beside the sliding layers' rings; the prompt keeps the
  geometry arm (its matrix-unit tile takes 128-wide heads). L4 Vulkan, q4tp, decode after 8k / 16k / 30k tokens
  66.5 / 53.4 / 40.1 → 73.4 / 64.0 / 53.1 tok/s; q8_2f at 16k 44.3 → 52.1; prompt times, perplexity and a
  three-turn served chat unchanged. `CMF_MIXED_GEOM=0` turns it off.
- `quantize-gptq` and `quantize-moe` leave past the NVIDIA driver's exit handlers when the process held both a
  Vulkan device and a CUDA context: a run that had written its file ended in glibc's "corrupted size vs.
  prev_size" (a double free under libnvidia-glcore), rc 134.
- A far-field prompt chunk (the prefix read for a seal, the sealed chunks before the tail) is never left a few rows
  long: such a chunk took the CUDA hybrid arm's 16-row small path, which captures neither the seal's queries nor
  the archive's rows. Aion Turbo, a 26 626-row prompt on CUDA: "O(1) prefix: 0 query values" → an answer.
- `quantize-gptq` / `quantize-moe` on a CUDA build: a Hessian fold at least 1024 wide runs its O(n³) algebra (two
  Cholesky factors and the inverse, f64) on cuBLAS — host 256² diagonal blocks, `dtrsm` panels, `dsyrk` updates.
  Aion's q4tp with channel scale and code refinement (28 folds 8192 wide): 1919 → 628 s on a Colab L4;
  `CMF_GPTQ_CUDA=0` keeps the host fold.

## [0.9.8] — 2026-11-20

### Added
- `cortiq requant --quant q4tp-dense`: a file's dense trunk (its q8_2f matrices: attention, indexer query, latent
  projections, shared experts, a dense FFN) at q4tp; the head, the embeddings, the router, the routed experts and
  Engram stay. Hy4-flash Fast Code: half the dense bytes a token, HumanEval 92.7 % (93.3 %), perplexity on
  fresh code 9.63 (8.97), Rust 4.43 (4.22). Published beside the 8-bit file as `hy4-flash-fast-code-q4.cmf`.

### Changed
- CUDA hybrid decode (one row): the mHC logits and routing, the norms and the MLA latent norm take 1024 threads a
  block (the norms sum their warps' partials in f64 once, by one thread); the routed experts of a decode row are
  chosen by one bitonic sort of the router's keys (512 threads) instead of top-k warp-wide argmax rounds, the same
  order (`CMF_HYB_ROW1K=0`, `CMF_HYB_SELECT512=0` restore the old launches). Hy4-flash Fast Code on an RTX PRO
  6000, the 8-bit file on 0.9.7 → the q4tp-dense file on 0.9.8: whole card 49.8 → 67.4 tok/s, within 24 GB 32.0 → 50,
  16 GB 26.2 → 39.8, 12 GB on the host → 32.6.

## [0.9.7] — 2026-11-20

### Added
- Hy4-flash cuts with absent experts: `CMF_DEFRAG_ABSENT=1 cortiq moe-defrag --keep N` leaves the dropped experts
  out of the file while the router and its selection bias stay whole and the kept experts keep their numbers. The
  engine treats an expert the file lacks as absent: the router still chooses its 16 of all 512 with the full
  model's weights, and a pick of an absent expert adds nothing (no renormalization over the rest). On the CUDA
  hybrid an absent expert is an empty job: `hy_moe_select` gives it no slot and `hy_moe_topk` moves its pick onto a
  present one with weight 0 (the selection bias buffer carries a weight factor per expert); other backends run
  such a file on the host. Hy4-flash's experts do not stand in for each other, so this beats a plain cut: 256 of
  512 experts a layer kept by their energy Σ (weight · ‖output‖)² on code, perplexity on fresh code 8.97 (the full
  model 8.42, a plain cut of the same experts 9.75), HumanEval 93.3 % (93.9 %); an RTX PRO 6000 within 24 / 16 GB
  decodes 30.6 / 26.2 tok/s (the full model 11.9 / 8.9 on the same host). Published as
  `infosave/Hy4-flash-Fast-Code-cmf`.
- Hy4-flash research switches: `CMF_HY4_KEEP=FILE` masks the routed experts to a kept list (a plain cut's
  selection on the full file), `CMF_HY4_ABSENT=FILE` makes the others absent, `CMF_HY4_ALIAS=FILE` serves an
  expert from another's tensors; the routing capture scores every token (`CMF_HY4_CAP_NLL=1`, `nll.f32`) and can
  skip the latent rows (`CMF_HY4_CAP_NOX=1`).
- `cortiq hy4-alias`: resonance substitutes for a cut's dropped experts (the kept expert that reconstructs a
  dropped one's output best on its own inputs), `--probe` (a routed FFN's output error of dropping experts against
  keeping half of every expert's neurons), `--ghost` (least-squares linear stand-ins for the dropped experts) and
  `--dump` (a layer's experts decoded to f16 for offline studies).
- `moe-defrag`: Hy4-flash's selection bias is cut with the router, a cut that keeps one count in every layer writes
  it into the architecture, and `CMF_DEFRAG_PUNCH=1` (Linux) releases the dropped experts from the source first so
  a disk that cannot hold both holds them.
- Embryo CUDA trainer on an A100: 16-column WY chains, opt-in TF32 cuBLAS for the anchor and small batched GEMMs.

### Fixed
- wgpu: top-16 routing over 256 experts takes the wide select.

## [0.9.6] — 2026-11-19

### Added
- Tencent Hy4-flash (`hy_v4_flash`, 220B parameters, 12B active): the converter reads the FP8 release (e4m3
  with 128×128 block scales, decoded exactly) with optional bf16 shards on top (`CMF_HY4_BF16`), and writes
  `q4tp` (the routed experts 4-bit, the rest 8-bit, the Engram tables as the release ships them) or `q2tp` (the
  routed experts' gate/up 2-bit, the rest 4-bit). The engine runs the whole stack: four hyper-connection streams (iHC), gated MLA with
  learned sinks and a sandwich norm, 30 sliding-window and 12 sparse layers (dense to 2048 positions, then the
  compressed indexer: groups of four, 511 groups and the own), the latent MoE (top 16 of 512 experts on a
  1536-wide latent, a shared expert on the stream) and Engram (bigram and trigram hash tables on four layers).
  The CUDA hybrid runs decode and prompts on the card, the indexer included, with the experts streamed from a
  RAM tier. `q4tp` on an A40: WikiText-2, the first 4096 tokens, perplexity 29.99 against Transformers' 29.75
  (bf16) and 30.23 (float32).
- `cortiq hy4-sfq`: SFq (docs/Q2TP_SCALE_REFINE.md) for Hy4-flash's routed experts. `--capture-only` runs the
  calibration text through the card's prompt graph and keeps every routed FFN's latent rows and router picks;
  the encode puts a channel scale on the latent (gate/up columns divided, `latent_down` rows multiplied) and runs
  quantize-moe's GPTQ per expert with the code refinement, in place (`CMF_HY4_SFQ_DRY=1` measures on held-out
  rows or windows instead, `CMF_HY4_SFQ_RTN=1` writes the converter's rounding back). Measured on the q2tp file
  (98 304 calibration tokens): the experts' output error on unseen documents falls 4× (layer 1: 0.091 → 0.021),
  Rust perplexity 4.62 → 4.31, but WikiText-2 rises 33.2 → 42.6 and Chinese 36.4 → 41.4; the published q2tp
  keeps the converter's rounding.
- Perplexity of a Hy4-flash file on the card's prompt graph (`hy4::nll`: the rows in long calls, the final norm
  and the head on the host; `CMF_HY4_NLL_BATCH=0` keeps the token path).
- Hy4-flash on Vulkan / DX12 / Metal (wgpu): the token graph runs its stack — Engram on the four streams
  (`mhc::encode_engram4`), the identity hyper-connections (8 router logits) and the head's closing fold, MLA with
  the layer's own query heads, RoPE table, window and sinks and the element-wise output gate, the latent experts
  (the expert banks `latent` wide, `latent_down` before and `latent_up` after them), the FFN output norm before the
  merge; the prompt goes in chunks of 16 rows through the batch graph (`CMF_HY4_WGPU_BATCH=0`: a token at a time).
  The sparse layers' indexer has no wgpu arm yet: past 2048 positions the call declines to the host. Greedy text on
  an A40 = the CUDA text up to a near tie.
- The converter's `q2tp` (v2) and `q4tp` encoders on CUDA (`gpu_cuda::tp_encode`, a thread a row, every f32 / f64
  operation rounded on its own: the host's bytes). `hy4-sfq`'s rounding rewrite (`CMF_HY4_SFQ_RTN=1`) uses them and
  checks each layer's first expert against the host before writing: a 512-expert Hy4-flash layer 220–300 s → 23 s
  on an A40 beside 7.65 CPUs (`CMF_TP_CUDA=0`: the host). quantize-moe's q2tp GPTQ places its row ladders there too
  (`gpu_cuda::tp_place_q2`, checked against the host on a matrix's first and last rows).
- quantize-moe's GPTQ sweep on CUDA (`gpu_cuda::gptq_sweep`): a 32-column group a launch, a thread a row (the wgpu
  sweep's rung choice and in-group feedback), the trail update on cuBLAS in plain f32; the fold operator crosses
  once an expert (gate and up share it), and q4tp's starting ladder is the CUDA encoder's. The experts' error on
  held-out rows is the wgpu sweep's (Hy4-flash layer 1: 0.02263 both); `hy4-sfq` a layer on an A40 145 → 110 s
  (dry run), 52 s on an RTX PRO 6000. The code refinement's level and step planes are unpacked and packed on the
  worker's threads.

### Fixed
- `--no-think` (and `enable_thinking: false`) gave every template `reasoning_effort = low`, GLM-5's direct-answer
  budget; Hy4-flash's template accepts only `no_think` / `high` / `max` and raised, so the prompt fell back to
  ChatML. A template that names `no_think` now gets it.
- wgpu, Hy4-flash: a prompt chunk of 32 rows or more (16 top-k picks a row reach the 512 experts) copied the
  layer's system-memory latent bank to the staging bank and left the decode after it emitting "!!!!"; latent banks
  are read in place (chunks of 17–256 rows give the 16-row text). `CMF_HY4_WGPU_ROWS` stays 16 by default: on a
  card filled by the expert caches the larger chunks' buffers do not fit.
- wgpu expert cache: a cache the card refused was asked for again on every call (~20 ms a layer each time, on
  Hy4-flash over a whole A40); a refusal is now remembered and the layer reads its bank in place.

### Changed
- CUDA hybrid, streamed experts: `MADV_WILLNEED` over the file pages of an expert is no longer asked when the RAM
  tier holds it (its pages are never read). On a pod whose page cache cannot hold the file the advice started
  the reads in the call: Hy4-flash's routed FFN on a 16-row prompt chunk spent 23 of its 26 ms there; now 4 ms.
- CUDA hybrid: a long prompt over streamed latent-expert layers goes a layer at a time (`CMF_HY4_LAYER_MAJOR=0`:
  the whole stack a chunk at a time); the rows and the iHC streams wait on the card between layers, so a layer's
  experts cross the bus once a call.
- CUDA hybrid, latent experts on the small path: each slot takes only the rows routed to it (`hy_moe_compact`,
  `CMF_HY4_MOE_COMPACT=0` off) instead of all 16 rows of the call; the same arithmetic and sum order, the same
  numbers. Gate/up and down of a 16-row chunk: 1.6 ms a layer.
- quantize-moe: the SFq code refinement as an option of the expert encode, and two of its host parts on the
  card when CUDA is up: the row-square GEMM (debias products, the refinement's seed) on cuBLAS in plain f32 and
  the greedy moves a block a row (`gpu_cuda::gptq_refine_rows`, the host's codes bit for bit;
  `CMF_GPTQ_CUDA=0` keeps the host).
- CUDA: `CMF_CUDA_PROF` names the call site of every card allocation of 32 MB or more.
- CUDA hybrid, Hy4-flash on a card under 32 GB: the plan keeps 2.75 GiB beside the expert slots (it kept an eighth of
  the card, 1.5 GiB on 12 GB): the process stayed ~1 GB past `CMF_GPU_VRAM_MB` (12 / 16 GB: 13.1 / 16.6 GB in use)
  and would not fit those cards. Now 11.8 / 15.8 GB for `q2tp`, 15.95 GB for `q4tp` on 16 GB; `q4tp`'s expert slots
  do not fit 12 GB (the prompt falls to the host). `cortiq run` prints the `CMF_CUDA_PROF` report.
- CUDA expert stream: the slot a miss takes comes from a lazy heap of (held, last use, index) — the same choice as
  the walk over every slot it replaces, in O(log n); a 96 GB card holds tens of thousands of slots
  (`CMF_STREAM_LRU=0` keeps the walk).

## [0.9.5] — 2026-11-18

### Added
- SenseNova-Loop-9B, the release of 2026-11-17 (`sensenova_loop`): its MTP head, which the release ships in
  `mtp.safetensors` outside the weight index, joins the conversion (a sharded checkpoint's sidecar is counted,
  listed and opened with the indexed shards: `mtp_sidecar_shard`), so the looped stack drafts tokens and checks
  them in one batch; `loop_gate.logits`, a constant the reference never reads, stays out. RTX A5000 through CUDA,
  q4tp, 256-token answers: code at 88.1 tok/s with drafts against 51.0 without, general questions 57.9 against
  49.8, the same greedy text.
- The far field on looped stacks whose visits keep their own rows: the device prompt route of a turbo file
  required every executed layer to be its own physical layer; it now asks for one cache per executed layer, so
  SenseNova-Loop's 14 full-attention visits read a long prompt on the batch graph, seal on the card and decode
  past it on CUDA and Vulkan. CUDA, RTX A5000, turbo against standard: 128 000 tokens in 8.3 GB of the card
  against 16.5, the first token in 140 s against 142, decode 49.9 tok/s against 30.5; 250 000 tokens in 8.3 GB,
  265 s, 50.4 tok/s; planted facts in 60 000 / 120 000 / 240 000 characters 4 of 4 each.

### Changed
- wgpu, mHC router (`mhc_route`): its nine sums were a private array indexed in the loop, which lived in local
  memory; they are scalars now, and four lanes' loads go out before their sums (the same sums in the same order,
  so the same numbers). The next layer's input norm after an mHC FFN is no longer computed when that layer
  routes and norms its own branch. RTX A5000 over Vulkan, SenseNova-Loop-9B q4tp: the router 103 µs to 30 µs a
  call (96 calls a token); decode at 1 000 / 16 000 / 128 000 tokens 33.2 / 31.3 / 19.3 to 47.2 / 41.0 / 23.5
  tok/s, the turbo file's 33 to 46 tok/s, the same text.
- wgpu, the far field's prompt: the query trace of the exact prefix keeps one row in eight on the card
  (`o1_qcap_stride`, as on CUDA), so does the archive of the sealed chunks, whose staging buffers are mapped with
  one wait; prefix chunks whose rows nobody reads are submitted while the next one is encoded and their queries
  leave the card every eight chunks (`CMF_O1_QCAP_DRAIN`); sealed chunks are deferred too, their archive rows
  read once the next chunk is on the card (`CMF_O1_ARCH_LAG=0`: each chunk waits). SenseNova-Loop-9B turbo over
  Vulkan, the first token at 16 000 / 128 000 / 250 000 tokens: 38.7 / 318.7 / 602.4 s to 28.4 / 212.5 / 406.2 s,
  the same text.
- wgpu, the draft head's warm-up over a prompt: its chunks are submitted without a wait each, as on CUDA
  (`CMF_MTP_WARM_DEFER=0`: wait). SenseNova-Loop-9B over Vulkan, a 13 185-token prompt: the first token with drafts
  40.5 s to 16.4-17.1 s, the same drafts accepted.

### Fixed
- Metal, looped mHC stacks (SenseNova-Loop): the rows graph planned the mHC layers as plain residual layers, so
  a prompt read through it skipped the streams. The rows graph now routes and merges the streams per row
  (`mhc_route`/`mhc_merge` take rows; `CMF_METAL_ROWS_MHC=0` leaves such prompts to the token graph), which also
  lets drafts be checked in one batch; the GDN states it seeds follow the loop's physical layer. MacBook Air M4,
  q4tp, a 1 829-token prompt: the first token in 21.9 s, the same answer as the token graph a row at a time
  (147.9 s); code at 14.4 tok/s with drafts against 9.5, the same text.
- `cortiq bench`: `CMF_BENCH_PAIR=0` skips the host pair micro-bench, which at 16 000 tokens on an M4 outlasted
  the measurement itself.
- YaRN on the device graphs: a uniform model with a YaRN cos/sin scale was declined by every fast graph arm
  ("scaled RoPE without per-layer geometry") and decoded op by op (SenseNova-Loop-9B applies YaRN, factor 2, at
  every length: 0.7 tok/s on an RTX A5000 through CUDA). Where the q/k norms run before RoPE, the scale now moves
  into the norms' rotary channels at load (`loader::fold_yarn_scale_into_qk_norms`; RoPE is linear, so the
  numbers are the same), and the graphs take the model. `CMF_YARN_FOLD=0` keeps the scale in the rotation.
- GPTQ calibration of looped stacks: a chunk's forward stopped at the executed layer whose index equals the
  chunk's last physical layer, so the loop's second visits gave no input to the Hessians and the layers after
  the loop got none (SenseNova-Loop-9B: layers 28–31 rounded). The forward now runs to the last visit of a layer
  of the chunk. SenseNova-Loop-9B q4tp, ppl on held-out chat text: 1.942, against 2.000 rounded and 1.848 for
  q8_2f.
- Image prompts on a file with an MTP head were refused ("embedded prompts require ... a generic MTP head");
  the head is set aside for such a request (its state is rebuilt from the next prompt), and a turbo file applies
  its length gate first.
- wgpu token graph, mHC: the router and merge bind groups and their parameter uniforms are token-invariant and
  now come from the graph's bind-group cache and a content-keyed uniform cache (SenseNova-Loop-9B: 17 167 to
  9 834 allocations a token, 248 to 56 fresh uniforms).

## [0.9.4] — 2026-11-17

### Added
- NPU lane for Android phones with a Hexagon DSP (Snapdragon, Hexagon v68 and newer): a prompt chunk's q4tp
  matrix products are split by rows between the CPU and the DSP. The DSP side is Cortiq's own module
  (`crates/cortiq-engine/npu/hvx`: a FastRPC interface, an integer-HVX kernel for an unsigned PD and its Android
  client, ~18 KB and ~12 KB), not a vendor runtime: q4tp codes are moved into a 32-rows-per-vector tiled layout
  as they are and multiplied with `vrmpy`, a group's scales becoming Q15 ratios of the row's largest (relative
  error 1e-6 against a double-precision reference). For a chunk the DSP splits a group's codes once and spends
  them on eight activation vectors on two HVX threads; the CPU kernel computes the other rows meanwhile under a
  thread-local row limit. The activation is the CPU kernel's own int8 split with float outliers, so the greedy
  text is the CPU's. Off unless asked for (`npu::set_enabled`, `CMF_NPU=1`); `npu::set_lib_dir` names where the
  DSP half lives. Each use is measured against the CPU in-process (alternating calls over the first 16
  matrices, normalised by matrix size) and kept only when it wins by 5%; the verdict is remembered beside the
  model (`cortiq-npu-probe.tsv`), and `npu::status()` reports it. The weights copied for the DSP take at most a
  fifth of the memory available when the first lane is built (512 MB cap). On a Snapdragon 778G (Hexagon V68),
  LFM3-1.7B q4tp: a 256-token prompt at 30.9 tokens/s against 22.7 on the CPU (35.6 within 640 MB), in an app
  a 296-token text at ~36 against ~23; botpsy-0.8B 60.4 -> 65.0; decode unchanged. The decode split (a gate/up
  pair's rows in one call) is there but off unless `CMF_NPU_DECODE=1`: a token is bound by DDR, which the CPU
  and the DSP share, and on that phone it does not pay. Building the module needs the Hexagon SDK
  (`npu/hvx/README.md`); nothing here is compiled by cargo.

## [0.9.3] — 2026-11-16

### Added
- Skills on the CUDA hybrid arm, every way the host applies them, on the card:
  - a pinned skill (`run/ppl --skill`) was already read by the plans through the skill's tensors; now measured
    against the float host: Qwen3.5-0.8B q4tp with a 96-tensor skill (BotPsy-0.8B FFN and full attention),
    64 greedy tokens on four prompts, top-1 64/64 and the same text, logits within 0.011; perplexity the
    CPU's to three digits with and without the skill (38.689 / 30.868);
  - a soft blend (`--blend`): its f32 working tensors go to the card once as q8_2f int8 tiles, encoded on the
    host's cores in parallel (before: every graph declined and the blend ran per op, 9.8 tok/s on that 0.8B;
    now 346 tok/s, the same text as the CPU's blend);
  - per-token routing (`--route-dynamic`): the token and batch graphs keep the router layer's row (the layer
    taps the DFlash drafter uses), so φ moves on the card; before, the graph ran the router's layer and φ never
    changed (the router never left the backbone, silently), and MTP drafts took the router away altogether.
    Same E values and switch points as the CPU, the prompt read batched (first token 0.3 s against the CPU's
    6.9 s on a 90-token prompt).
  - the skill's speed is the backbone's: A40, medians of three, 128 decode tokens without drafts and a
    4096-token prompt — Qwen3.5-0.8B 429 / 415 tok/s and 20 895 / 20 150 tok/s without / with the skill,
    Qwen3.5-4B (a 128-tensor skill from NeoHorse-1-4B) 159 / 157 and 5 950 / 5 950; the 4B's greedy text and
    logits match the float host with and without it (top-1 64/64, within 0.043).
- `cortiq skill bake` on CUDA (`CMF_GPU=cuda`): a Phase-A step of a Qwen3.5-class model runs whole on the card
  — embeddings, every layer (frozen GDN and gated full attention, the masked FFN, both norms), the loss over
  the scored rows on the full vocabulary and the FFN path's backward down to every layer's mask gradient —
  with the ids up and the per-row losses and mask gradients down. The GDN recurrence (conv, delta rule,
  BPTT), the exact attention core, the FFN chain and the LM-head cross-entropy have CUDA kernels of their own,
  checked against the f64 host operators (relative 1e-7 to 4e-7); the layer-by-layer path keeps them for
  Phase B and the through-attention backward. Qwen3.5-0.8B q4tp on an A40, 64 records of up to 128 tokens a
  step: 0.2 s a step against 30–41 s on 0.9.2 (Vulkan chains with the GDN layers in f64 on a 7-core host), a
  held-out pass of 400 records in seconds instead of 5 minutes, the same masked PPL and token accuracy as the
  host path (1.614 / 84.09 %). `CMF_BAKE_RESIDENT=0` keeps the layer-by-layer path.
- `cortiq skill apply --overlay`: a standalone skill file goes beside the base as `skill.<id>.*` instead of
  replacing its tensors, so one file serves the backbone and, under `--skill <id>`, the specialist. Masks the
  skill's record does not link stay out (a mask in the catalog is what a file without its default task falls
  back to: the base itself would serve masked, on the host's sparse FFN arm).
- `cortiq bench --skill <id>` and `cortiq serve --skill <id>` (every slot runs that skill).

### Fixed
- Dynamic skill routing: a switch mid-generation cleared the sequence and the next token was decoded against an
  empty cache (fluent nonsense after the switch, on every backend). The context so far is now read again under
  the new weights (the batch graph where generation takes it), and `ppl --route-dynamic` does the same.
- `skill bake` with `CMF_BAKE_SKIP_BASELINE=1` compared the result with the skipped (NaN) baseline and printed
  "did not beat baseline"; it now says the baseline was skipped.
- Server: the generic `<think>` dialect (LFM3, Qwen and every other family that opens its own block) now
  releases thinking as `reasoning_content` — streaming deltas and the non-streaming message field — in the
  shape DeepSeek made the convention for OpenAI-compatible servers. Previously only DeepSeek V4.1 and
  MiniMax M3 had protocol-level reasoning; the other families streamed `<think>...</think>` inline as
  user-visible text whenever thinking was on. DeepSeek V4.1's stream, which also carried its reasoning
  inline, now matches its non-streaming reply. Replies without thinking are byte-identical to before, and
  `enable_thinking=false` keeps stripping the prefilled empty block exactly as it did. A client that reads
  the inline block can keep it: `"reasoning_format": "none"` (llama.cpp's spelling) leaves the thinking in
  `content`, streamed or not.

## [0.9.2] — 2026-11-16

### Changed
- CUDA hybrid: the RAM tier and the host arenas take VMM host memory (`cuMemCreate` at a host location, copies
  by address) when a container's limit counts page-locked memory and not that (a 256 MB probe of each); the tier
  then holds every expert, as Vulkan's system-memory banks do, laid out at load. On an A40 (46 GB container),
  decode after a 512-token prompt and that prompt's first token: Ornith-122B q4tp within 12 / 16 / 24 / 32 GB
  and on the whole card 9.0–10.5 / 10.9 / 40.1 / 43.5 / 44.6 tokens/s and 1.8–3.4 s (0.9.0: 6.8 / 7.1 / 28.7 / –
  / 37.3 and about 10 s), perplexity the CPU's (3.049); MiMo-V2.6-Flash on the whole card 24.0 and 5.3 s (0.9.0:
  11.3); MiniMax-M3.1-Flash on the whole card 10.0 and 6.9 s (0.9.0: 1.0 and 363 s); both answer "2+2" as the
  CPU does. `CMF_HYB_PINNED_PROBE=0` keeps the page-locked tier.
- CUDA hybrid: the card's reserve beside a plan is an eighth of the card, 1–3 GiB (was 3 GiB;
  `CMF_HYB_RESERVE_MB` sets it). On an A40, runs interleaved with 3 GiB: Apex-35B q4tp within 8 GB 75–82
  tokens/s against 35.0 (2840 slots against 1627), 83.7 after a 4096-token prompt; Ornith-122B q4tp within
  12 GB 9.0 against 8.5.
- CUDA hybrid: a prompt chunk on the small path hands the rest of its rows to the prompt path, its streamed
  layers staged, once two of its 16-row pieces ran and the stream's count says most picks were built. On an A40
  within 24 GB with page-locked memory, the first token after a 512-token prompt: MiniMax-M3.1-Flash 64 s (the
  small path: 398 s), MiMo-V2.6-Flash 32 s (297 s).
- GLM-5.3 on CUDA: its prompt takes the prompt path up to the DSA top-k (the grouped experts' mixture into the
  mHC merge, the indexer's caches written on the way); a chunk where DSA selects still goes the small path. On
  an A40, decode after a 512-token prompt and its first token: GLM-5.3-Flash q2tp within 24 GB 8.8–9.7
  tokens/s and 5.4–6.0 s (0.9.0: 6.4 and 100 s), on the whole card 22.7 and 5.6 s (0.9.0: 17.1 and 38 s);
  perplexity the CPU's (2.715; with the selection cut to 64 positions 2.730), "2+2" answered as the CPU does.

### Fixed
- Vulkan on a phone driver: every process that answered once compiled the batch graph's kernels again. They are
  built at first use, after `init` wrote the pipeline cache, and the only later save was at the start of a second
  generation, which `cortiq run -p`, a bench or an app closed after one reply never reaches. A generation's end
  now saves the cache when the driver's blob differs from the file (a CPU generation does not bring the device
  up for it). On a Snapdragon 778G (Adreno 642L), lfm2.5-230m q4tp with the whole-token graph forced: the first
  token of a one-shot run in 6.9 s instead of 41.4 s once the cache holds them.
- Vulkan: the token graph compiled GLM's DSA kernels for every model, with no pipeline cache — it asked for the
  kernels before asking whether any layer has DSA. The layers are asked first and the DSA pipelines take the
  cache: on the same phone decode over 40 tokens at 10.4 tokens/s from the first run instead of 2.4.
- GLM-5.3 on CUDA: a prompt past 1536 tokens on a card the expert slots filled fell to the host (its DSA
  layers' K/V mirrors grew past the reserve; a 3072-token prompt on the whole A40 ran past an hour). A DSA
  layer's mirror stops at top-k rows: it is now sized to that at once and the plan's reserve holds it beside the
  slots (1.7 GB for GLM-5.3-Flash). That prompt's first token on the whole card 28.8 s, decode 20.3 tokens/s;
  within 24 GB 86 s and 9.6.
- The container-limit probes (CUDA page-locked and VMM host memory, Vulkan GPU-visible system memory) read the
  container's usage less its page cache: at the limit a charge evicts as much page cache, the usage did not
  grow, and the CUDA RAM tier took page-locked memory past the limit (Ornith-122B on the whole A40: killed).
- CUDA: the pair micro-benchmark is skipped while routed experts stream through card slots, as on Vulkan: the
  per-op path has no route for them.

## [0.9.1] — 2026-11-16

### Fixed
- Vulkan, latent-expert `qwen4_exp` files (Edge0-145B) with part of the expert banks in system memory: a prompt
  chunk went out as one submission for every layer, long enough for the driver to give up on the device
  (within 32 GB on an A40 the device was lost after ~17 s in the chunk past 2048 positions; amdgpu resets its
  ring after 10 s). Such a chunk now goes out four layers a submission (`CMF_QWEN_CHAIN` still overrides), and
  the 4.7K-token prompt runs through to decode.
- After a lost device the host fallback built its buffers on the dead device, panicked inside wgpu and hung the
  process; a failed frame readback now turns the GPU path off for the rest of the run, which goes on on the CPU.

## [0.9.0] — 2026-11-16

### Added
- MoE placement for any card size, CUDA hybrid arm: the dense matrices and the attention go to the card first;
  routed experts past it stream through card slots (least recently used giving way) when they are more than an
  eighth of the experts or past the host's room; a small spill stays in mapped host memory read over the bus,
  and a dense part past a small card goes there too. The slots are built from a page-locked RAM tier of raw
  experts (DMA, no page faults; a call's missing experts copied in on several host threads, their pages asked
  for at once with `MADV_WILLNEED`), which keeps each expert's card layout after its first build, so the next
  one is a single copy; the tier holds every expert when they fit three quarters of the host's room, filled and
  laid out at load, else half of it. A prompt chunk stages a streamed layer whole when the streamed experts are
  within twice the host's room or once the small path's chunks built most of their picks; each layer then keeps
  the experts of the chunk's last rows for the tokens after it. In a container whose limit page-locked memory
  falls outside (a 256 MB probe against its usage), the host's room is its available memory.
  `CMF_GPU_VRAM_MB` caps every placement decision, so a smaller card's runs on a bigger one as it would there.
  On an A40 (46 GB container, which counts page-locked memory), decode after a 512-token prompt and that
  prompt's first token: Ornith-1.5-122B q4tp within 12 / 16 / 24 GB and on the whole card 6.8 / 7.1 / 28.7 /
  37.3 tokens/s and 10 s (0.8.99: 3.4 / 4.4 / 31.2 / 15.4), perplexity the CPU's (3.049); Apex-35B q4tp within
  12 GB 88.7 tokens/s and 0.85 s (the tier filled as it goes: 75.4 and 4.65 s), on the whole card 107.8 and
  0.36 s, perplexity 4.186 against the CPU's 4.188; MiMo-V2.6-Flash (164 GB) and MiniMax-M3.1-Flash (157 GB) on
  the whole card 11.3 and 1.0 (their prompts on the small path: 46 and 363 s), their greedy texts the CPU's.
  Knobs: `CMF_HYB_STREAM=0`, `CMF_HYB_STREAM_SPILL=<n>`, `CMF_HYB_STREAM_STAGE=0|1`, `CMF_HYB_RAM_TIER=0`,
  `CMF_HYB_TIER_PACK=0`, `CMF_HYB_TIER_PREPACK=0`, `CMF_HYB_HOST_TIER=1`, `CMF_HYB_RAM_FILL_THREADS=<n>`,
  `CMF_HYB_PINNED_PROBE=0`.
- Vulkan: routed experts past the card live in GPU-visible system memory and the token graph keeps going instead
  of ending at a device prefix; the dense part of every layer and the head are placed first. When more than an
  eighth of the experts are past the card, the banks go to system memory and the card's room left after the
  layers that stay whole becomes LRU slots over them, kept by the token graph itself: after the select one
  workgroup maps the picks to slots and a copy kernel brings the misses in (an indirect dispatch: a token whose
  picks all hit copies nothing); nothing waits for the host. The prompt runs on the batch graph with the same
  placement (it refused any model past the card and went a position at a time), each system-memory bank copied
  whole to a staging bank on the card for a chunk of 512 positions. The banks' room is the host's RAM; in a
  container whose limit the driver's system memory falls outside (a 256 MB probe against its usage), the host's
  available memory. On an A40 (46 GB container), decode after a 512-token prompt and that prompt's first token:
  Ornith-122B q4tp on the whole card 31.9 tokens/s and 5.4 s (0.8.99: 4.3 tokens/s), within 12 / 16 / 24 GB
  10.6 / 12.6 / 30.6 and 5.5 s (the banks within the container's room: 7.4 / 7.8 / 8.7);
  MiMo-V2.6-Flash on the whole card 13.2 and 12.1 s (its own MoE bank: 1.9 and 189 s), within 24 GB 6.5;
  MiniMax-M3.1-Flash on the whole card 6.7 and 23.7 s, within 24 GB 4.8 and 24.7 s (CPU 0.65). Perplexity is the
  CPU's (Ornith q4tp 3.050 against 3.049); MiMo and MiniMax answer as the CPU does. Knobs:
  `CMF_WGPU_EXPERT_CACHE=0`, `CMF_WGPU_EXPERT_SPILL=<n>`, `CMF_WGPU_EXPERT_STAGE=0`, `CMF_SYS_EXPERTS=0`,
  `CMF_WGPU_EXPERT_OUT=fit` (the container's room).
- Vulkan: routed experts past the card AND past the host's memory stream through card slots: pools of slots
  (a group of layers each, every buffer within one binding) over a RAM tier of raw experts in GPU-visible
  system memory, the least recently used giving way in both. The token graph ends its submission after a
  streamed layer's select, the host brings the picks' missing experts into slots (a DMA copy from the tier, or
  the file into the tier first, on several threads) and the graph goes on; a prompt chunk stages each streamed
  layer whole and leaves the experts of its last rows in the slots, so decode starts warm. Such a file used to
  fall to the host for the layers past the room. Its perplexity is the CPU's (Ornith q4tp 3.050).
  `CMF_WGPU_EXPERT_STREAM=0`, `CMF_WGPU_EXPERT_TIER=0`, `CMF_WGPU_EXPERT_WARM=0`,
  `CMF_WGPU_EXPERT_FILL_THREADS=<n>`, `CMF_STREAM_STATS=1`.
- Vulkan: a mixed q2tp-v2 file's q2tp gate/up rides the grouped prompt path (`CMF_MOEG_Q2=0`: the per-row
  loop): Ornith-122B q2tp-v2 on an A40, the first token of a 512-token prompt in 3.5 s instead of 7.0 on the
  whole card and 5.2 instead of 8.7 within 32 GB (decode 25-29 tokens/s), perplexity 3.180 on both paths (CPU
  3.179).
- Vulkan: the MoE select takes 257-512 experts (two a thread of the workgroup, ties to the lower one), and
  routed experts with a SwiGLU clamp ride the expert kernels' limit word instead of being refused.
- CUDA hybrid arm: MLA with a low-rank query (q_a, its norm, q_b), SwiGLU-OAI (MiniMax M3: α 1.702, β 1, clamp 7)
  in dense and routed FFNs, and a V narrower than the head (MiMo: 128 of 192), widened with zeros and cut back
  before the output projection. wgpu's token and batch graphs take the low-rank query too.
- Vulkan: LFM's short convolutions on the batch graph (a thread a channel walks the chunk's rows over the conv
  ring), with their sandwich norms: an LFM3 prompt is read in chunks instead of a position at a time. LFM3-1.7B
  q4tp on an A40 reads a 4096-token prompt at 2013 tokens/s instead of 467 and decodes after it at 154 instead
  of 103; the greedy text over a long prompt is the CPU's.

### Changed
- OmniVoice: the codec's transposed convolutions run as one GEMM and an overlap-add (on the card when one is up)
  and its Snake activations over the thread pool: decoding 4.5 s of speech on an NVIDIA A40 takes 0.82 s instead
  of 1.85 on CUDA and 1.19 s instead of 2.04 on Vulkan (15.6 s of speech: 3.2 s instead of 6.5). The samples
  match the previous path within 3·10⁻⁵ on the CPU. The card's commands on CUDA: 4.5 s of speech in 3.4 s instead
  of 4.4, a 34 s text in 22 s instead of 32; Whisper still reads every sample as its text.

### Fixed
- Vulkan, Edge0-145B and other latent-expert `qwen4_exp` files: loading the expert banks held every layer's bytes
  twice, once in the queue's staging and once on the card, until the first frame. On a Radeon 8060S (121 GiB of
  unified memory) the load pushed the GTT to 90.6 GB and filled swap before settling at 59 GB. The upload now
  hands its writes to the GPU every 192 MiB, as the expert pool's prefill already did.
- Vulkan on an integrated GPU under Linux: with no `CMF_GPU_VRAM_MB` the weight budget was unlimited, so a model
  larger than the machine was all planned onto the "card" and only the allocator's refusals placed the rest
  (a Ryzen AI Max+ 395 needed the budget set by hand). It is now three quarters of what the GPU can address: its
  largest device-local heap (an APU's GTT) within the host's memory, or the host's memory when the driver reports
  only a small carve-out. `CMF_GPU_VRAM_MB` still overrides it; Android and macOS keep their own rules.
- GLM-5.3-Flash (`glm5_next`) files ran as a plain transformer and answered with noise: the release had no
  runtime for them. The `glm5_next` stack — four-stream mHC residuals, KDA recurrent mixers and NoPE MLA with
  the DSA indexer — is in: the published q2tp file answers the card's check ("What is 2+2?" → "4"). DSA's
  attention runs absorbed (kv_b through the query and the output instead of over every selected position; the
  CPU text is the expanded form's to the byte). On CUDA the whole stack runs on the card's graphs: the KDA and
  NoPE MLA mixers, DeepSeek-V4's four-stream mHC (its Sinkhorn on the card), the dense and routed FFNs with
  their SwiGLU clamp, the experts streamed through card slots; the prompt on the batch graph. Past 2048
  positions, where DSA stops attending to every position, the indexer runs on the card too: its pooled keys,
  the pool scores, the top-k selection and the attention over the selected latents (`CMF_GLM_GRAPH=0` keeps
  the host stack). On an A40 pod with 46 GB of memory for the 116 GB file, decode after a 512-token prompt:
  17.7 tokens/s (the host stack 1.9, the CPU 1.2), the prompt at 14 tokens/s; within 16 / 24 GB 4.1 / 5.7
  (1.1 / 1.3); after a 3072-token prompt 19.7. The perplexity is the CPU's (2.715 against 2.715). On Vulkan the
  same stack runs on the wgpu graphs (four-stream mHC kernels, the 288-expert select, DSA past 2048 positions on
  the token graph, the experts in system-memory banks under card slots): on the A40 pod 15.5 tokens/s and the
  first token of a 512-token prompt in 15 s, within 24 GB 9.8 tokens/s, perplexity 2.715; with the selection cut
  to 64 positions, so that DSA selects within a short text, 2.728 as on the CPU (CUDA 2.730).
- Vulkan: a model whose attention groups more than eight query heads on a K/V head (MiniMax-M3.1-Flash) kept an
  f16 K/V mirror no attention kernel takes, so both graphs declined it and its experts ran on the host: within
  24 GB on an A40 0.17 tokens/s and its first token in 1508 s, now 4.8 and 24.7 s. The mirror is f16 only for
  a geometry the flash-decode kernels serve.
- `cortiq bench` ran its untimed pair micro-benchmark per op with the routed experts on the card, which a model
  whose experts live past the card ran out of memory on (MiniMax-M3.1-Flash on a whole A40 under Vulkan); it is
  skipped for such a placement.

## [0.8.99] — 2026-11-15

### Added
- OmniVoice (k2-fsa), zero-shot text-to-speech in 600+ languages, native in the engine: `cortiq convert` packs
  the checkpoint and its Higgs audio tokenizer v2 into one file (the Qwen3 stack in q8_2f, the audio embeddings
  and heads in f16), and `cortiq tts FILE TEXT` speaks it — `--lang`, `--instruct` (voice design: "female, low
  pitch, british accent", "男，四川话"), `--ref-audio` with `--ref-text` (voice cloning), `--steps`, `--duration`,
  `--speed`; text over 30 s of speech goes in ~15 s pieces joined by short fades. The 32 unmasking passes run
  both ways over the row through d1's set forward (the conditional and the unconditional rows as two groups of
  one forward), the head as one device GEMM; the codec's decoder (RVQ, DAC) and encoder (HuBERT, the semantic
  and acoustic encoders, nearest codes) and the release's duration estimate and post-processing (pydub's silence
  trimming) are ported term for term. Against the float32 release the prompt and the post-processed length are
  identical, the first pass's log-probabilities within 0.011 on average, and Whisper transcribes our audio as the
  release's. On an NVIDIA A40, 4.5 s of speech take 4.4 s on CUDA and 10.6 s on Vulkan; a MacBook Air M4
  (Metal) 14.3 s.
- CUDA hybrid arm: Ripple's value residual (V reads `lerp(e0, normed, blend)`) and clamped SwiGLU, on the token
  and the prompt paths. Ripple-65B q4tp on an A40 decodes at 13.3 tokens/s instead of 0.6–0.9 (Vulkan 13.5) and
  reads a 4096-token prompt at 428 tokens/s instead of 9.4 (Vulkan 172); the greedy text is Vulkan's.
- CUDA hybrid arm: weights past the card go to mapped host memory, routed experts first, so a MoE larger than
  the card runs on it: a plan's arena takes the card's free memory less a reserve (`CMF_HYB_RESERVE_MB`, 3 GiB,
  plus the head when the plan has none), the rest is pinned and read over the bus (`CMF_HYB_HOST_EXPERTS=0`
  turns it off; a spill past the container's memory declines instead). On a 46 GB A40: Ornith-1.5-122B q2tp-v2
  (48 GB) decodes at 38.5–38.9 tokens/s instead of 1.5–2.4 (Vulkan 14.4) and reads a 4096-token prompt at 774
  tokens/s instead of 4.1; q4tp (64 GB, 23 GB of it pinned) 15.4–15.9 instead of 1.9–4.3 (Vulkan 4.5).

### Fixed
- Windows: models larger than the card on Vulkan ran entirely on the CPU (#151). The expert banks a card has no
  room for live in host-visible system memory that the kernels read over the bus, and that allocation was built
  for Linux only; on Windows the device path refused ("latent experts do not fit the card and system memory cannot
  hold them for it") and Edge0-145B on a 32 GB Intel Arc Pro B70 stayed on the CPU. The host-memory buffers now
  build on Windows too; `CMF_SYSMEM=0` turns them off.
- `cortiq serve` status and dashboard: the execution mode always read "CPU Only" and the GPU memory 0.0 GB off
  macOS, whatever ran. They now name the backend and the card (`Gpu { backend, device, budget_mb }`) and show the
  memory in use on it.
- Qwen3.8-Flash-Next / Edge0 on CUDA in a container with a cgroup v1 memory limit: the free-memory estimate read
  only cgroup v2, took the host's 426 GB for the container's 46.6 GiB, pinned the n-gram table past the limit and
  the OOM killer ended the run. It now reads v1 (`memory.limit_in_bytes` less RSS and unevictable pages) too:
  Edge0-120B on a 46 GB A40 decodes at 52–56 tokens/s (106 after a 4096-token prompt read at 2041 tokens/s),
  Edge0-145B at 18–20 (36 after the prompt at 1208).
- CUDA: the Gemma-4 / Ripple prompt path took 128-row chunks, tuned for wgpu, and the CUDA batch graph expands every
  weight once a chunk; it now takes the CUDA chunk (`CMF_CUDA_BATCH`, 1024). A 4096-token prompt on an A40:
  humanizer-12B (Gemma-4) 778 → 2095 tokens/s with the same greedy text, Ripple-65B 141 → 428.
- Vulkan: Edge0 (latent experts) panicked with wgpu's "Out of Memory" when a layer's expert bank did not fit the
  card after all: the allocation is now a refusal, and that layer and the later ones go to system memory.
  Edge0-120B on a 46 GB A40 decodes at 32.7 tokens/s on Vulkan.

## [0.8.98] — 2026-11-15

### Added
- CUDA: binary low-rank (`blr`, NVG) weights in the hybrid arm. Each one is repacked at load into binary tile
  matrices of the q1 kernels — a V' block per path (group scales ℓ) over `g ⊙ x`, then U' (group scales h) over
  the latents; a gate/up pair shares one interleaved U' — so both stages run on the tensor cores. Qwen3.8-27B-NVG
  on an RTX A5000 decodes at 55–58 tokens/s instead of 2.5 (Vulkan: 44) and reads a 4096-token prompt at 282
  tokens/s instead of timing out (Vulkan: 48); the batch graph builder takes `blr` on CUDA, whose hybrid arm runs
  such stacks the small path's 16 rows at a time.
- CUDA: d1's one-pass `set` forward on the card (`h3_lfm_set_forward`, the Metal port's kernels over the weights'
  f32 planes). A warm d1-2B question through `/v1/system_one` takes 40 ms on an RTX A5000 instead of 850 ms on the
  CPU (Vulkan: 65 ms); the first call pays the planes' upload (1.7 s).
- Kimi-Linear on the Vulkan / wgpu token and prompt graphs (it used to fall back to the CPU there). KDA layers
  run in WGSL (`gpu_wgpu/kimi.rs`): the short conv with SiLU and the q/k L2 norm, the low-rank decay and β
  and the output gate, the delta-rule scan over 128-wide state columns, the gated RMS norm; their state lives
  in the GDN maps, laid out as on CUDA. MLA layers take the full-attention arm with their own head geometry
  (192-wide keys, 128-wide values, no RoPE) behind a latent RMS norm kernel. q4_tiled experts are repacked on
  the device into a nibble plane and an f16 scale plane (`gpu_wgpu/moe_q4ts.rs`, `CMF_MOE_Q4TS=0` keeps the
  old layout) and run through the 4-row decode and the grouped prefill kernels; prompts of such models go in
  256-row chunks. Kimi-Linear-48B-A3B on an RTX A5000: decode 7.7 → 97 tok/s, a 4096-token prompt 4.3 → 507
  tok/s; the text equals the CUDA arm's byte for byte.

### Fixed
- MiniMax-Music-3 follows ComfyUI's `ar.py` where the port did not: the RVQ depth decoder runs as the CFG pair
  (each stream from its own branch's hidden) and samples every level from the guided logits, and the first
  sample's frame is fed back but not kept in the DiT's condition.
- MiniMax-Music-3 on CUDA: 10 s of song at 8 steps on an RTX A5000 in 115 s instead of 1126 s (Vulkan: 333 s).
  The AR runs as the CUDA token graph by default (`CMF_MUSIC3_GRAPH=0` opts out), which now reads the hidden state
  back alongside the logits — without it the depth decoder read the frame's input and songs ended a few frames
  in; the feed-forward half of the DiT runs on the card (`h3_music3_ffn`); the plane cache may grow into free VRAM
  for this pipeline, so the DiT's and the depth decoder's planes stay cached between steps.
- CUDA per-op products: a decode-narrow batch (under 8 rows) takes the dense plane only when it is cached or fits
  without evicting another, instead of rebuilding a whole stack's planes every token, and batches under 32 rows
  multiply in f32 instead of TF32. `CMF_CUDA_MM_VERIFY=1` checks device products against f32 rows of the weight.

## [0.8.97] — 2026-11-14

### Added
- FastH3 (FastVideo's 4-step MiniMax-H3 students, `FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree`):
  `animate-pack --dit-diffusers <transformer/>` packs a full MiniMax-H3 DiT in the diffusers layout — `to_q |
  to_k | to_v` stacked into the fused panel, the SwiGLU halves swapped back, `rope_inv_freq` recomputed, every
  block's full adaLN matrix folded into the curve form through one low-rank basis of the student's own time
  embedding (ranked by its spectrum) — with the trained VSA gates and the repository's few-step schedule and
  sparsity in `dit.config_json`; `--dit-from <cmf>` takes the DiT of another container by reference over an
  `--in` file's encoder and decoders. The runtime follows the student's own sigma schedule when the step
  count matches it.
- Video sparse attention (VSA) as FastVideo's VSA-H3 runs it: the packed sequence in tiles of 4×4×4 video
  tokens and 64-row chunks of the other streams, per head tile scores from the tile means of q and k, each
  video query tile attending its top-k video tiles (10 % at sparsity 0.9) and every non-video tile, non-video
  queries attending everything, and the trained gate on the compression branch (softmax over the tile scores
  times the tile means of v). The CUDA chain runs it on the card (`gpu_cuda/h3_vsa.cu`: tile means, scores, a
  radix top-k select, the flash kernel over a query tile's key-tile list, the compression branch, the gather
  back to row order with the gate); the Vulkan / wgpu chain runs the same kernels in WGSL
  (`gpu_wgpu/h3_vsa.rs`) and the Metal chain in MSL (`gpu_metal/h3_vsa.metal`, `CMF_H3_METAL_VSA=0` turns it off;
  on an M4 within 0.55 % of the host reference at sparsity 0, 512×288×39 denoised in 129 s against 775 s
  on the host). `CMF_VSA=0` forces dense attention, `CMF_VSA_SPARSITY` overrides the packed sparsity,
  `CMF_VSA_GATE=0` drops the compression branch (a diagnostic).
- Qwen3-TTS 12 Hz (`Qwen3TTSForConditionalGeneration`, the CustomVoice models) runs natively: `convert` takes
  the HF snapshot (the talker as a Qwen3 stack, its text embedding, text projection, code predictor and the
  speech tokenizer's decoder as `qtts.*`, a `tokenizer.json` built from `vocab.json` + `merges.txt`), and
  `cortiq tts <file> "text" --lang ru --speaker serena` speaks: the talker and the code predictor (a second
  pipeline over the same file) on the engine's backends, the decoder (RVQ, a sliding-window transformer,
  ConvNeXt upsampling, a SnakeBeta vocoder) on the host with its big products on the device. Greedy codes
  match `qwen_tts` 0.1.1 frame for frame; the decoder on its codes is within 9.3e-4 of its waveform. An
  M4 speaks 1.7–1.9× faster than real time, an RTX A5000 1.2× (q4tp).
- Haru (higurashi-ai/Haru-4B, full-duplex spoken dialogue at 7.5 Hz): `convert` takes the checkpoint (the
  Qwen3.5 language model, its audio projectors, the MeanFlow head and the VibeVoice codec as `haru.*`), and
  `cortiq duplex <file> user.wav reply.wav --reference voice.wav` plays a recording to the model frame by frame,
  as in a live call, and writes its answer: the three streams summed into one position, the text token and
  the next latent from each final-normed state (DRY, PAD / EOP in float32, one MeanFlow step), the causal
  codec over the whole recording and the whole reply.
- `CmfModel::open_view`: a file opened again under other tensor names and another architecture (its own uid),
  so a stack inside a file can run as a pipeline of its own.
- CUDA: the hybrid arm's gate/up pair takes the exact erf GELU (Spark-X2.5), and a stack whose call-wide
  rotary table is narrower than its rotary width takes its first attention layer's own rotation as the
  call's: Spark-X2.5-4B decodes at 116 tokens/s instead of 94 (q4mix) and 101 instead of 85 (q8_2f) on an
  RTX A5000.

### Fixed
- CUDA: a short convolution (LFM2/LFM3) and an f32 head-wise output gate now run on the hybrid arm's prompt
  path, and the batched prompt graph takes the short-conv layers and the sandwich norms on CUDA, so such a
  stack reads a long prompt in one batch: LFM3-1.7B on an RTX A5000 reads 4096 tokens at 9 300–10 200
  tokens/s instead of 247.
- CUDA: KDA and MLA layers (Kimi Linear) run on the hybrid arm's prompt path — q | k | v, the latent and
  kv_b as GEMMs, the KDA delta rule over any chunk 16 rows a pass — instead of 16-row chunks through the
  small path: Kimi-Linear-48B-A3B reads 4096 tokens at 2 210–2 255 tokens/s instead of 378 (first token
  1.8 s instead of 10.8) on an RTX A5000.
- CUDA: routed experts in q8_2f run on the hybrid arm (the tile kernel applies the column field itself)
  instead of the CPU: Unlimited-OCR-2 q8_2f reads a page in 7.4 s instead of 33–58 s.

## [0.8.96] — 2026-11-14

### Added
- The resident Embryo graph on CUDA (`gpu_cuda/embryo.rs`, `embryo.cu`): the wide token path of
  `gpu_wgpu/embryo_wide.wgsl` (GDN mixers, bounded anchors with their sinks, the resonance router, the
  hierarchical head with its cluster gate) over the same packed model, q8_2f or f16, recurrent state and rings
  on the card for the whole sequence; `CMF_EMBRYO_RESIDENT=1` with `CMF_GPU=cuda`, the chunked prefill
  included. Embryo-56M, which ran op by op on CUDA at 390-410 tok/s, decodes at 884-957 tok/s against the
  Vulkan resident graph's 661-720 and the CPU's 424-443 on an RTX A5000 (fast build); the greedy text
  identical to the CPU's.
- The Embryo trainer on CUDA (`cortiq-embryo --features cuda`): the Vulkan backend's operation recording with
  a CUDA device layer (`src/cuda_dev.rs`), its WGSL kernels translated to CUDA C at start (`src/wgsl_cuda.rs`,
  one source for both backends) and compiled by NVRTC, the PTX kept on disk. Every backend and `vulkan_*` suite
  passes on it. On an RTX A5000, B8×T1024: an Embryo-0 step 339 ms against Vulkan's 708 (24 100 against 11 600
  tok/s), a GDN genome's 350 against 511, the first step 0.36 against 2.4 s; the losses of the first six steps
  equal Vulkan's (Embryo-0) or within 0.003 (GDN). cuBLAS for the plain GEMMs is opt-in (`CMF_CUDA_CUBLAS=1`):
  no faster here, and it gives up the bit identity of a GEMM's loop and table forms.
- q2tp weights and Prism's activation boundary on the CUDA hybrid arm. q2tp tiles (job kinds 1 and 9) carry a
  lane's 16 two-bit codes a 32-column group beside q4tp's ladder and rung codes (rung 0 a zero group), the
  registers built exactly as bf16 (the mid-rise 2c - 3 with the half in the scale, or the affine correction's
  c - 1); `hy_repack2`, and `hy_expand_q2r` for the prompt path. A Prism file's forward matrices read their
  input through `hy_prism_p` (the planes in place) or `hy_prism_h` (f16 rows): every 1024-block of a row as
  FWHT(x * signs) / 32 cast to f16, the host's butterflies in their order, at every input site of the token
  graph and the prompt path (the GDN gates keep the untouched rows); a stack whose matrices are not all in
  the forward basis declines. Ternary-Bonsai-2-27B (q2tp affine, prism_hadamard_qwen35), which ran op by op
  on CUDA at 0.44 tok/s, runs the whole token graph: RTX A5000, fast build, CUDA against Vulkan on the same
  card, decode 26.1 against 24.5 tok/s, a 4096-token prompt 740 against 117 tok/s (first token 5.5 against
  34.9 s); the greedy text identical to the CPU's.
- A routed FFN with q2tp gate/up experts beside q4tp down ones (the `gu_q2` profile) on the CUDA hybrid arm,
  each expert loaded by its file codec: Qwen3.6-35B-A3B-Escha-W2, which ran op by op at 9 tok/s, decodes at
  131.4 tok/s against Vulkan's 99.0 on an RTX A5000 (fast build), a 4096-token prompt 3109 against 177 tok/s
  (first token 1.3 against 23.2 s); the greedy text identical to Vulkan's.

- Learned attention sinks and a rotary width of a layer's own on the CUDA hybrid arm. A sink logit joins the
  softmax's max and denominator with no value row (`hy_values` on the token graph, `hy_softmax_h` on the
  prompt path); each extra rotation table keeps its layer's own width (a NoPE layer's is empty), the layer's
  rotary pairs and table offset passed to `hy_qk`. flint (q2tp; global NoPE layers, sliding RoPE layers of
  513 with sinks), which ran op by op on CUDA at 4.4 tok/s, decodes at 125.2 tok/s against Vulkan's 72.3 on an
  RTX A5000 (fast build), a 4096-token prompt 3322 against 149 tok/s (first token 1.23 against 27.5 s) and
  109.9 against 72.1 tok/s after it; the greedy text identical to the CPU's on both.

- q4_tiled weights on the CUDA hybrid arm (job kind 10): a lane's 16 nibbles a 32-column group (8 bytes, as q4tp's
  tiles) and a (row, group)'s f16 scale (`hy_repack4t`, `hy_expand_q4gr`), matrices, gate/up pairs, heads and
  routed experts (`q4tp: false`). KAT-Coder-V2.5 (every matrix q4_tiled), which ran op by op on CUDA at 3.3 tok/s,
  decodes at 135.3 tok/s against Vulkan's 56.5 on an RTX A5000 (fast build), a 4096-token prompt 3320 against
  90 tok/s (first token 1.23 against 45.5 s); the greedy text identical to Vulkan's.

- Gemma-4 on the CUDA hybrid arm: a layer's own head geometry (the global layers' one KV head of 512 beside the
  sliding layers' eight of 256: their attention kernels a module of their own, the K/V mirror's rows, the
  buffers at the widest layer), the scale-less V norm before the mirror (`hy_qk`), GeGLU (tanh GELU) in the
  gate/up pair's epilogue and on the prompt path, and the sandwich norms and layer scale on the prompt path.
  humanizer-12B, which ran op by op on CUDA at 5.1 tok/s, decodes at 48.0 tok/s against Vulkan's 42.1 on an RTX
  A5000 (fast build), a 4096-token prompt 779 against 597 tok/s (first token 5.3 against 6.9 s); the greedy text
  identical to the CPU's on both.

- A Looped Transformer's mid-stack norms on the CUDA hybrid arm (the final norm on the stream after each
  loop's last layer, `loop_norm_at`), which now takes such stacks from the dense arm; `CMF_CUDA_HYB_ALL=1` sends
  every stack to the hybrid arm. Nanbeige4.2-3B (q4_tiled, 22 layers run twice), which ran op by op on CUDA at
  5.2 tok/s, decodes at 68.5 tok/s against Vulkan's 61.7 on an RTX A5000 (fast build); its greedy text
  identical to the CPU's.

- q8_2f gate/up pairs (two column fields: a tile's up rows read the input under their own, job kind 15) on
  the CUDA hybrid arm, and a launch's input rows put under its jobs' column fields once a call
  (`hy_field_planes`) instead of once a tile (one row, 34816 x 5120: one field 312 -> 282 us, a pair's two
  404 -> 275). MiniCPM5-2B q8_2f, whose pairs sent it to the dense arm, decodes at 141-144 tok/s against 89-100
  and Vulkan's 133-139 on an RTX A5000; its greedy text the CPU's up to a near tie at token 17 (24.224 against
  24.211), as Vulkan's.

- SenseNova-Loop's mHC streams on the CUDA hybrid arm: the residual as up to four streams around both sub-layers,
  the router's logits a block each (`hy_mhc_logits`), its sigmoids and log-domain Sinkhorn mix (`hy_mhc_route`,
  which writes the sub-layer's input rows), the merge after it (`hy_mhc_merge`), the streams' entry and mean
  (`hy_mhc_enter`, `hy_mhc_leave`); a sub-layer's product goes apart from the stream. SenseNova-Loop-9B, which ran
  op by op on CUDA at 4.4 tok/s, decodes at 48.9 tok/s against Vulkan's 35.5 on an RTX A5000 (fast build); the
  greedy text identical to the CPU's. The prompt path runs the streams too (a chunk's streams, coefficients and
  logits of its own, `mhc_in` / `mhc_out`): a 4096-token prompt at 1393 tok/s against 464 on the small path's
  16-row chunks and Vulkan's 1335 (first token 2.94 s), a 450-token prompt's greedy text identical to the CPU's.

- Unlimited-OCR's DASH attention on the CUDA hybrid arm (`hy_dash_route`, `hy_dash_close`, `hy_dash_attend`): the
  rows rotated by their own angles and appended to the f16 mirror (`hy_qk` over the call's table), the router a
  row (index rows, entmax-1.5 over the best 16 candidate blocks, the read set and its log priors), a closing
  block's summary key, and the attend over the read set and the local window, on the token graph and the prompt
  path; the host's candidate lists go up a call at a time. Unlimited-OCR-2 on an RTX A5000, one page: decode
  327.9 tok/s against 50.8 before and Vulkan's 210.4, first token after the page's rows 1.1 s against 21.1 (Vulkan
  2.5); the text the CPU's but for a box coordinate off by one, as Vulkan's.
- Kimi-Linear on the CUDA hybrid arm: the graph contract carries Kimi Delta Attention (`GraphAttn::Kda`) and
  Multi-head Latent Attention (`GraphAttn::Mla`; the wgpu graphs decline them at their entry). KDA rides a GDN
  layer's state and front (the conv, SiLU and q / k norms over the q | k | v channels), its low-rank decay, β and
  output gate are f32 products, `hy_kda_gates` the per-channel decay, `hy_kda_scan4` the delta rule with it, the
  sigmoid-gated norm `hy_gdn_out32`'s; MLA's latent norm, kv_b and the heads' `[k_rope | k_nope]` keys and padded
  values feed the hybrid attention at heads 192 wide (`hy_mla_*`; the mirror rows of heads that are no multiple of
  256 load two halves at a time), cut back to v wide for the output product. Kimi-Linear-48B-A3B on an RTX A5000:
  decode 164 tok/s against 8.8 op by op (Vulkan 8.1), a 4096-token prompt 378 tok/s (first token 10.8 s) and
  136 tok/s after it against Vulkan's 4.3 and 2.6; the batched prefill bit for bit the per-position one, the text
  the CPU's up to a near tie at token 39 (26.678 against 26.620).
- Vision towers on CUDA (`gpu::vit_encode`, `gpu::sam_encode`, `gpu_cuda/vit.rs`): the pre-norm ViT blocks of a
  CLIP-class tower and SAM's blocks (windowed attention with decomposed relative positions, the global blocks'
  bias in the softmax) and neck with the activations on the card, cuBLAS f32 products; they ran on the host
  before. Unlimited-OCR-2 on an RTX A5000, a one-page run end to end: 8.4 s against 66.7 (Vulkan 16.5), a tile's
  SAM 0.11-0.15 s and CLIP 0.015-0.03 s; the text the same as with the host's towers.
- `quantize-gptq --codec q2tp`: two steps that cost no bits ([docs](docs/Q2TP_SCALE_REFINE.md)). `--channel-scale
  ALPHA` (with `--channel-scale-qkv`) multiplies every input channel by `t_j = σ_j^α / rms_j^(1−α)` before the sweep
  and folds `t` into the RMSNorm gain in front (`post_attention_layernorm` for gate/up, `input_layernorm` for
  q/k/v): the same function in floating point, checked by `CMF_CHSCALE_FP=1`. `--refine ITERS --refine-ridge
  LAMBDA` (with `--refine-q4tp` for 4-bit tensors) moves single codes to the adjacent level after GPTQ where the
  ridge-regularized layer error falls. MiniCPM5-2B at `--channel-scale 0.75 --channel-scale-qkv --refine 256
  --refine-ridge 0.3`, the same 1.314 GB file and Hessians: WikiText-2 test 28.431 → 26.426 (−7.05 % ± 1.20),
  validation 28.337 → 26.384, documentation 69.2 → 60.4, Rust source 27.5 → 23.7; the native file on 12 windows
  26.106 → 23.898. `--channel-refit` (the closed-form input-channel gain of the NVG encoder) is measured to add
  nothing and stays off.
- `requant --quant tiled-q8_2f`: a q8_2f copy of a q4tp/q2tp file for scoring on the CPU, 7 times faster than the
  tiled prefill and 0.4–0.7 % higher in perplexity.

### Changed
- The CUDA hybrid arm's tensor-core matvec: a launch of its own for each codec (q4tp, int8, q1, ternary, q2tp,
  q4_tiled) whose loop carries none of the others' branches (the all-codec loop was some 540 instructions, and
  a q1 and a q4tp matrix of one shape ran equally long: instruction-bound, not bus-bound), a row's two bf16
  planes as two columns of one mma (two mma a group, not four, up to four rows), the q1 / ternary / q2tp
  tiles in shift-and-mask layouts, KS 16 under 4096 rows. One row on an RTX A5000, 34816 x 5120: q1 156 -> 80
  us, q4tp 173 -> 150. Decode, release build, before -> after: Bonsai-27B (q1) 35.1 -> 60.7-61.2 tok/s,
  Ternary-Bonsai-2-27B (q2tp) 26.3 -> 33.0-33.7, Bonsai-8B (q1t) 103-104 -> 138, LFM3-1.7B (q4tp) 174-235 ->
  229-251; the greedy texts unchanged (the CPU's).
- Every stack on CUDA tries the hybrid arm first (the dense arm after a decline; `CMF_CUDA_HYB_ALL=0` keeps plain
  attention stacks on the dense arm), a verify tail with it. RTX A5000, fast build, decode hybrid / dense / Vulkan:
  Granite-4.2-8B 91.9 / 65.9 / 78.0 tok/s (79.6 / 57.2 / 72.0 after a 4096-token prompt, read at 2396 / 2525 / 537
  tok/s), CherryPit-1.2-2B 173 / 140 / 125 (4096-token prompt 4588 / 5559 / 1002), MiniCPM5-2B 177-183 / 145-146 /
  138-142; the hybrid arm's greedy text identical to the dense arm's.
- Clover's block-preview weights no longer keep the hybrid arm's prompt path away while no block preview is
  active (Clover is causal by default): a 4096-token prompt 2947 against Vulkan's 571 tok/s (first token 1.39
  against 7.17 s), decode 121 against 91.5.

### Fixed
- A Looped Transformer's batched prefill (Nanbeige4.2) ran the loops back to back without the final norm between
  them, on both GPU backends: a prompt of more than a few tokens read as noise (the first step's top logit 2.4
  against the CPU's 45.4). The pipeline hands the batch graph its loop boundaries (`gpu::set_batch_loop_norm`):
  Vulkan norms the stream in the plain residual tail (a sandwich or mHC tail declines), CUDA on the hybrid arm's
  small and prompt paths (the dense arm declines). Nanbeige4.2-3B on an RTX A5000: a 4096-token prompt at 2517
  tok/s on CUDA (first token 1.63 s) and 255 on Vulkan, decode 103-105 and 62; a 450-token prompt's greedy text
  identical to the CPU's on both.
- Vulkan: the batch graph's row copies of a routed FFN (`cp`, `cpo`) were recorded while a merged compute pass
  was still open ("Encoder is locked by a previously created render/compute pass", a fatal validation error):
  every MoE prompt through the batch graph that reached them, Escha-W2's, flint's and KAT-Coder's, crashed. Both flush the
  pass first: Escha-W2 decodes at 99.0 tok/s, flint at 76.2 (its greedy text identical to the CPU's).

## [0.8.95] — 2026-11-13

### Added
- Edge0-145B and Edge0-120B (latent MoE on Qwen3.8-Flash-Next, Edge0's NVFP4 build) run from one CMF file each:
  `cortiq edge0-import` copies the routed experts bit for bit into the new `nvfp4` tensor type (dtype 22: E2M1
  codes, a UE4M3 scale per 16 values, an f32 scale per tensor) and takes the skeleton from a Qwen3.8-Flash-Next
  CMF. The whole token runs on the card on CUDA and on Vulkan. One RTX PRO 6000 96 GB, drafts on: Edge0-145B on
  CUDA reads a prompt at 3.6-5.3K tok/s and writes code at 162-175 tok/s (Vulkan 611-634 and 107-113);
  Edge0-120B 4.2-5.9K and 149-188 tok/s (Vulkan 721-757 and 108-122). HumanEval pass@1 94.5 % and 93.3 %.
- CUDA: a latent model's prompt chunks run their experts as grouped GEMMs straight from the NVFP4 slots (codes
  and scales decoded in registers into exact f16 for the tensor cores, no dense copy of the weights), and the
  GDN scan splits a state column over eight lanes.
- CUDA: a card that does not hold every latent expert keeps the hottest by a routing profile (`<model>.profile`
  beside the file, or `CMF_QWEN_PROFILE`) and leaves the rest in the mapped file: a decode step computes those
  on the host's cores (an AVX-512 VNNI NVFP4 kernel) while the card runs its own, a prompt chunk carries them up
  in batches. The same RTX PRO 6000 limited to 32 / 24 / 16 / 12 GB: Edge0-145B writes code at 102-110 / 78-81 /
  50 / 34-36 tok/s, Edge0-120B at 130-145 / 100-118 / 71-73 / 40-42. `CMF_QWEN_LAT_PROFILE_SAVE=<path>` records
  a profile.
- Vulkan: the expert banks of the layers a card has no room for stay in host-visible system memory and the
  kernels read them over the bus (Linux). Edge0-145B within 24 GB: 35 tok/s of code, 25 tok/s of prompt.

## [0.8.94] — 2026-11-13

### Added
- q1t (ternary) weights on the CUDA hybrid arm (job kind 2): a q1t matrix or gate/up pair without outlier rows
  is tiled once on the card (`hy_repack1t`) into a lane's 16 two-bit codes (value + 1) a 32-column group,
  built into bf16x2 registers exactly (128 + c, one fma takes 129 off), a (row, group)'s f16 scale the group's
  factor; the prompt path expands them to f16 by bands (`hy_expand_q1tr`) and a q1t head takes the
  tensor-core kernels. A q1t matrix with outlier rows still declines. Bonsai-8B, which ran op by op on CUDA at
  1.3 tok/s, runs the whole token graph. RTX A5000, release build, CUDA against Vulkan on the same card (the
  greedy texts identical to the CPU's): decode 100.4-100.7 against 8.3 tok/s, a 3072-token prompt 2117 against
  36 tok/s (first token 1.45 against 74.9 s) and 92.1 against 7.0 tok/s after it.

## [0.8.93] — 2026-11-13

### Added
- q1 weights on the CUDA hybrid arm (job kind 3): a q1 matrix or gate/up pair is tiled once on the card
  (`hy_repack1`) into a lane's 16 sign bits a 32-column group, its register pairs built as bf16 +-1 from two
  bits, a (row, group)'s f16 scale the group's factor; the prompt path expands the tiles to f16 by bands
  (`hy_expand_q1r`), and a q1 vocabulary head (Bonsai's tied embedding) takes the tensor-core kernels. Bonsai,
  which declined on its q1 gate/up pairs and ran op by op on CUDA at 1.7-25 tok/s, runs the whole token graph.
  RTX A5000, release build, CUDA against Vulkan on the same card (the greedy texts identical to the CPU's):
  Bonsai-1.7B 270.2-276.6 against 180.5-184.7 tok/s, a 4096-token prompt 10229 against 338 tok/s (first token
  0.40 against 12.1 s); Bonsai-27B 35.3-35.6 against 26.3-26.9, the 4096-token prompt 932 against 32 tok/s
  (4.4 against 127.8 s). At one row the q1 decode is bound by the tensor cores' eight-row tile, not the bus
  (Bonsai-27B 27 ms a token over 5.1 GB): a CUDA-core matvec for that case is the next lever.

## [0.8.92] — 2026-11-13

### Added
- A routed MoE model's long prompt takes the CUDA hybrid arm's prompt path, where it ran the small path 16 rows
  at a time (every expert over all 16 rows, the attention row by row). The chunk's routed FFN is grouped by
  expert: the router and the shared gate as f32 GEMMs, every row's top k on the card (`hy_moe_topk`, the
  arithmetic of the small path's selection), the (row, pick) entries sorted by expert in one block
  (`hy_moe_group`, ballots, entry order kept) with a gate/up and a down job for every 32 rows of an expert
  (their row count in the job's `nr`), the picked rows laid out as input planes (`hy_moe_gather`), two
  tensor-core launches over every expert's q4tp or int8 tiles (`hy_mmp_4_2_8`; `CMF_HYB_MOE_RMAX=64` takes
  `hy_mmp_8_1_8`), and the weighted mixture with the shared expert (`hy_moe_gcombine`). The prompt path also
  takes a sliding window (keys left of a row's window weigh nothing, a row block's keys start where its first
  row's window does) and a local layer's rotation table. `CMF_HYB_MOE_BIG=0` keeps the small-path chunks.
  RTX A5000, release build, a 4096-token prompt, CUDA against Vulkan on the same card (the greedy texts
  identical): Mellum2.1-12B-A2.5B 3746 against 693 tok/s (first token 1.09 against 5.91 s), Ornith-1.5-35B
  3058 against 1101 (1.34 / 3.72 s), Apex-35B 2974 against 441 (1.38 / 9.28 s), Qwen3.6-35B-A3B 2905 against
  890 (1.41 / 4.60 s), Hy-MT2-30B-A3B 2385 against 343 (1.72 / 11.96 s); before, the small-path chunks read
  such a prompt at 160-430 tok/s.

### Fixed
- A CUDA K/V mirror sized to a prompt's rows exactly took the answer's second token to grow: every layer's
  rows reallocated, the stream synced and every token graph recorded again, inside the first tokens of a
  reply (64 tokens after a 4096-token prompt measured 109 tok/s on Mellum2.1 where the card spent 6.4 ms a
  token). The first size now has room for an eighth more rows (256 at least): 151.5 tok/s, Vulkan 121.4.

## [0.8.91] — 2026-11-13

### Added
- The CUDA hybrid arm reads int8 weights inside the layers. A q8_2f or q8_row matrix is tiled once on the card
  (`hy_repack8`) into int8 tiles in the tensor-core kernel's register layout, 16 bytes a lane a group (job
  kind 5): `hy_mmp_*` turns a byte pair into its bf16x2 register exactly (2^23 + u, one subtraction), takes the
  row scale as a group's factor and folds the column field into the input fragments, so the product is the
  int8 weight's own; the prompt path expands the tiles to f16 by bands (`hy_expand_i8r`). A routed MoE layer
  without a shared expert, and up to two extra rotation tables (a YaRN table's amplitude folded in), no longer
  decline. Mellum2.1-12B-A2.5B-Thinking (q8_2f attention) and Apex-35B-V1.0 `q4tp-v2` (q8_2f attention and
  linear-attention projections), which declined on "codec kind 7" and ran op by op on CUDA, now run the whole
  token graph. RTX A5000, release build, 64 tokens, CUDA against Vulkan on the same card: Mellum2.1 166.4-167.4
  against 136.3-138.5 tok/s (147.4-148.6 against 126.7 at a 4k depth; the greedy text identical to Vulkan's),
  Apex-35B 120.3-121.1 against 89.6-92.4 (121.2-121.3 against 98.2 at 4k). On Apex the greedy text parts from
  the CPU's at the first token, a near tie: the CPU and Vulkan round the input of a q8_2f product to int8, this
  kernel keeps it at ~17 bits (perplexity over 512 tokens 10.550 against 10.540 / 10.541; Mellum2.1 5.567
  against 5.568). A 4k-token prompt still reads faster on Vulkan (796 / 738 against 426 / 357 tok/s).

### Fixed
- CUDA uploads landed late: `cuMemcpyHtoD` from pageable memory returns once the data is staged, its DMA
  still running on the legacy stream, which the backend's non-blocking stream does not wait for — a kernel
  launched right after a large upload read its last few percent as they were before (zeros in the tail of a
  9 MB int8 matrix). Every upload now goes through `htod`, which waits for that DMA.

## [0.8.90] — 2026-11-13

### Added
- The LFM family on the CUDA hybrid arm, which declined it and ran it per op at 21-32 tok/s: LFM2's gated
  short convolution (`hy_sconv`: the fused B | C | x projection, the depthwise causal conv over a per-layer ring
  kept as a recurrent state, the C gate, the out projection), the head-wise output gate of the attention
  (`hy_head_gate` over a matvec of the normed row, as Spark-X2.5 and LFM3 carry it), a sliding window on the
  attention's exact mirror (word 7 of the layer's call record; `hy_scores` gives the keys left of it no
  weight), a second rotation table for the local layers, and a per-layer geometry equal to the call-wide one
  taken as it. A prompt over such a stack runs the small path 16 rows at a time with direct launches. RTX
  A5000, release build, 64 tokens, CUDA against Vulkan on the same card: LFM3-1.7B 274.3-282.4 against
  262.9-267.1 tok/s (the greedy text identical to the CPU's), LFM3-VL-2B 278.4-280.1 against 263.0-273.3,
  d1-2B 245.0-283.7 against 261.2-263.2 (both texts identical to the CPU's and Vulkan's), LFM2.5-2.6B
  245.8-246.9 against 128.7-204.8 (the text identical to Vulkan's).

## [0.8.89] — 2026-11-13

### Added
- The CUDA hybrid arm takes a vocabulary head in a codec its tensor-core kernels do not read (a q8_2f
  `lm_head`, or the tied q8_2f embedding): the dense arm's matrix and `mv_multi`, a launch a row with the
  final norm folded into the staging. MiniCPM-V-4.7-1B and MiniCPM-OCR-1.0, which declined on their head and
  ran per op (38.7 and 56.1 tok/s), now run the whole token on the card. RTX A5000, release build, 64 tokens:
  MiniCPM-V-4.7-1B 280.6-330.6 tok/s (Vulkan on the same card 117.6-174.7), MiniCPM-OCR-1.0 276.9-321.4
  (Vulkan 125.1-153.6), the greedy text identical to Vulkan's.
- The hybrid arm accepts Gemma's sandwich norms (the mixer's and the FFN's outputs RMS-normed before their
  residual adds, `hy_norm_add`) and the layer scalar (`hy_scale`); such a stack's long prompt runs through the
  small path 16 rows at a time. The models that carry them still decline on another part: LFM3 and d1 on
  their short-convolution mixer, Gemma-4 (humanizer) on its per-layer attention geometry.
- The arm's decline messages name the tensor of a codec it has no kernel for, and mHC streams, sandwich norms
  and a layer scale apart.

## [0.8.88] — 2026-11-13

### Added
- Routed MoE FFNs on the CUDA hybrid arm (`gpu_cuda/hyb.rs`, `hyb.cu`): the Qwen3.5/3.6-MoE class (Qwen3.6-35B-A3B,
  Ornith-1.5-35B-A3B, Apex-35B, KAT-Coder-V2.5) and HunYuan hy_v3 (Hy-MT2-30B-A3B), which the arm declined and ran
  per op at 3-13 tok/s. Inside the token graph: the router's logits and the shared expert's gate
  (`hy_moe_router`), every row's top k (softmax, or sigmoid scores with a selection bias, renormalized and
  scaled as the source does) and the union of the picks laid out as slots (`hy_moe_select`: the gate/up and
  down jobs of each slot's expert, written on the card from the layer's templates, so the layer is captured
  with the rest of the token), two tensor-core launches over every slot (a down job reads its own slot's
  planes through the new `xoff` of the job record), the shared expert as the layer's dense pair, and the
  mixture added in one kernel (`hy_moe_combine`). A prompt longer than the small path runs through it 16 rows
  at a time (`CMF_HYB_MOE_CHUNKS=0` keeps the per-op prompt path), two tiles a block past one row. RTX A5000,
  release build, 64 tokens, CUDA against Vulkan on the same card, the greedy text identical: Qwen3.6-35B-A3B
  142.6-145.2 against 104.6-105.2 tok/s (11.1 on CUDA before), Ornith-1.5-35B-A3B 143.7-145.8 against
  102.7-102.9 (9.3), Hy-MT2-30B-A3B 107-120 against 96.9-99.4 (6.0). Hy-MT2-30B-A3B at a 1024 / 4096-token
  prompt: CUDA prefills at 200 / 164 tok/s and decodes at 109 / 88, Vulkan 682 / 507 and 94 / 82. Apex-35B
  (q8_2f tensors), KAT-Coder-V2.5 (q4_tiled experts) and the q2tp experts of Escha-W2 still decline.

### Changed
- The tensor-core matvec of the hybrid arm finds its block's job by a binary search of the job table (a
  scan was a dependent load a job: a hundred and more in a MoE launch).

## [0.8.87] — 2026-11-13

### Fixed
- Granite-4.2-30B ([the files](https://huggingface.co/infosave/Granite-4.2-cmf)) on CUDA: its 32768-wide FFN row
  did not fit a block's shared memory, so the token and batch graphs declined and decode ran per op at 2.5
  tok/s. A row wider than the shared memory now goes through a split-K matvec (`mv_multi_ks`: a block a row
  block and a 4096-column chunk, staged in shared memory, the partial sums added by `mv_reduce_k`;
  `CMF_CUDA_DN_KC` sets the chunk). RTX A5000, release build, 64 tokens: 28.9 tok/s steady (Vulkan on the same
  card 28.6-28.9), the greedy text identical to Vulkan's.
- Hy-MT2-7B ([the files](https://huggingface.co/infosave/Hy-MT2-cmf)) on CUDA: the hybrid arm declined the
  HunYuan q/k norm after the rotation, and with it every Qwen2-class stack with projection biases. `hy_qk` now
  adds the biases before the norm and, under the late flag, rotates first and applies the norm's weight to the
  rotated dims. RTX A5000, release build: 116.7-117.8 tok/s steady (9.2 before; Vulkan on the same card 91.3-91.5),
  prefill 180-213 tok/s (Vulkan 100-139), the greedy text identical to Vulkan's. The decline messages of the arm now name the one cause
  (a geometry of its own, a head-wise gate, biases beside a gated query).

## [0.8.86] — 2026-11-13

### Added
- SAM3 ([the file](https://huggingface.co/infosave/SAM3-cmf), `cortiq segment`) on the GPU. CUDA: the 32-layer
  ViT trunk resident (`gpu_cuda/sam3.rs`, `sam3.cu`: LayerNorm, the q|k|v product, its bias and axial rotation
  into the flash planes with the 24 x 24 windows as groups, `h3_flash2` at head width 64, the erf-GELU MLP), the
  CLIP text tower resident, the neck's and mask decoder's convolutions and transposed convolutions (K-major
  im2col, TF32), the attention cores of the detector and the tracker (f32, every mask kind), the mask einsum,
  and the int8 products through the codec's dense plane on the card past the per-op probe
  (`QTensor::matmat_dev`: a detector touches each weight once a forward, so the probe never sampled the
  device). Vulkan (`gpu_wgpu/sam3.rs`): the trunk on `zi_mm`, `zi_dq8` and `vit_flash` with four kernels of its
  own (LayerNorm, the window-order q|k|v panel with the rotation, the raster-order residual, the erf GELU), and
  the DETR encoder's self-attention on the device flash path. The text tower's result is kept
  per prompt, so a video's frames share it. RTX A5000 with a Xeon Gold 6342 (96 threads), release build, one
  prompt: a 1008 x 1008 image 3.7 s on CUDA and 15.5 s on Vulkan, 46.2 s on the host (0.8.85: CUDA
  50.2 s, the same host path; Vulkan 78.2 s, slower than the host); an 8-frame video 3.5 s a frame on CUDA,
  18.6 s on Vulkan, 68.0 s on the host. Masks match the host's pixel for pixel, tracks
  within a pixel. `CMF_SAM3_CUDA=0` and `CMF_SAM3_WGPU=0` keep the host paths.
- The CUDA weight store reads the q8_row codec (int8 rows without the column field), which SAM3's detector
  and trunk use.

### Fixed
- On CUDA the per-op probe never sampled the device for an int8 product: `q8_resident_or_upload` had no CUDA
  arm and always answered "not resident". It now builds the dense plane (`h3_plane_ready`), and
  `q8_matmat_2f` runs on `h3_matmat`.

## [0.8.85] — 2026-11-13

### Added
- Kandinsky S2V ([the file](https://huggingface.co/infosave/Kandinsky-S2V-1.0-Pro-distill-cmf), `cortiq s2v`)
  runs on CUDA: the `gpu::s2v_prepare` stepper the Metal and Vulkan modules serve (`gpu_cuda/s2v.rs`, `s2v.cu`)
  and the HunyuanVideo VAE decoder (`gpu_cuda/s2v_vae.rs`, `s2v_vae.cu`). Per render the modulations of every
  step are computed once; per step the four prompt blocks run once and are kept, per speech chunk the four audio
  blocks and the clean rows; the sixty visual blocks run on the card with each row's modulation (memory and
  reference rows at t = 0, the noisy tail at t), attention over every row on `h3_flash`, the prompt
  cross-attention on TF32 products, the frame-aligned speech attention and the erf-GELU feed-forward, the
  weights in the H3 store. The VAE keeps an f16 channel-major stream: 3-D causal convolutions (any stride, so
  the encoder of the reference frame runs there too) as a K-major im2col with replicate padding and f16
  products, GroupNorm in three passes, the mid attention a query frame at a time. Before, `CMF_GPU=cuda` ran
  all of it on the host (a 256 x 256 render had not reached its first step in 11 minutes). RTX A5000, release
  build, one 5 s chunk at 512 x 512 (16 steps): 631.7 s, a step 36.9 s, VAE encode 1.3 s (20.9 s on the host)
  and decode 31.5 s, peak 22.9 GB; Vulkan on the same card 832.6 s, a step 50.6 s; frames 50.0-51.6 dB from
  Vulkan's.
  `CMF_S2V_CUDA=0` and `CMF_S2V_VAE_CUDA=0` keep the host paths; `CMF_S2V_CUDA_PROF=1` prints the seconds of
  each class of work per step and per VAE tile.

### Changed
- CUDA flash attention (`h3_flash2`, every resident image / video chain and the causal H3 path): the four
  warps of a block share each 32-key tile of K and V through shared memory, copied with asynchronous 16-byte
  copies into two stages while the warps work on the other, the chunks XOR-swizzled so a quarter-warp's loads
  hit eight bank groups. Same layouts and launch as `h3_flash`, which `CMF_H3_FLASH=1` keeps. RTX A5000,
  36736 rows, 16 planes: head width 128 347 -> 155 ms (31.8 -> 71.2 TFLOPS), 256 768 -> 331 ms, 64 98 -> 83 ms,
  causal 128 173 -> 91 ms, the same error against an f32 reference (`scripts/flash/pod/flash_bench.cu`).

## [0.8.84] — 2026-11-13

### Added
- Primal VAE ([the files](https://huggingface.co/infosave/primal_vae-cmf), `cortiq vae`) runs on CUDA: a
  `primal_vae::PvPlan` (encode or decode) whole on the card, as the Metal and Vulkan modules run it
  (`gpu_cuda/primal.rs`, `primal.cu`): one upload, the steps, one readback. A 3×3 convolution is an im2col with
  its dilation into f16 and an f16 product with the residual as its accumulator; the RMS norm with SiLU and pixel
  (un)shuffle are kernels of their own; the weights go up as f16 once per model. Before, `CMF_GPU=cuda` ran the
  forward on the host. RTX A5000, release build, `primal_vae_2x2`, 1024 x 1024 encode / decode: 0.25 s / 0.12 s
  (host 13.3 s / 12.9 s; Vulkan on the same card 0.70 s / 0.33 s), 512 x 512 0.13 s / 0.04 s, the round trip's PSNR the same as
  the host's and Vulkan's. `CMF_PRIMAL_VAE_CUDA=0` keeps the host steps.

## [0.8.83] — 2026-11-13

### Added
- Z-Image ([Turbo](https://huggingface.co/infosave/Z-Image-Turbo-cmf), [the base model](https://huggingface.co/infosave/Z-Image-cmf))
  runs on CUDA: the `gpu::zimage_prepare` / `zimage_step` contract the Metal and Vulkan modules serve
  (`gpu_cuda/zimage.rs`, `zimage.cu`), one DiT forward a step on the card — the embed with its pad rows, the two
  noise refiners over the image rows, the refined caption after them, the thirty layers over [image | caption],
  the final LayerNorm times the step's scale and its linear. A block is the Lumina Next-DiT block's arithmetic, so
  it runs on `lumina.rs::block_dev` (the Lumina block now also works on rows that stay on the card). The caption's
  context refiner and a CFG pair stay as before (host refiner, the two items stepped one by one). Before,
  `CMF_GPU=cuda` ran the transformer on the host (45 s a step at 512 x 512). RTX A5000, release build: Turbo
  (8 steps) 5.3 s at 512 x 512 and 12.1 s at 1024 x 1024 (Vulkan on the same card 6.3 s and 13.0 s); the
  base model (28 steps, CFG 4) 17.5 s and 62.4 s (Vulkan 19.2 s and 70.1 s). Turbo's CUDA picture is 51-53 dB
  from the Vulkan one (the base model's, through CFG, 28-38 dB) and the same twice. `CMF_ZIMAGE_CUDA=0` keeps the host path.

## [0.8.82] — 2026-11-13

### Added
- Qwen-Image-2.1 ([the file](https://huggingface.co/infosave/Qwen-Image-2.1-cmf),
  [Uncensored](https://huggingface.co/infosave/Qwen-Image-2.1-Uncensored-CMF)) runs on CUDA: the `gpu::qi21_*`
  contract the Metal and Vulkan modules serve (`gpu_cuda/qi21.rs`, `qi21.cu`). The prefill runs the prompt
  prefix through every block once with the block-causal mask (TF32 products around a softmax over each row's
  visible keys) and keeps each layer's keys and values on the card in the flash kernel's layouts of the whole
  sequence; a denoiser call writes its own keys and values after them and runs `h3_flash` over the lot. Blocks:
  LayerNorm times `1 + s`, q/k/v products, per-head q/k RMS norm with the interleaved rotation, `tanh`-gated
  residuals, the SwiGLU; the weights in the H3 store under `CMF_GPU_VRAM_MB`. Before, `CMF_GPU=cuda` ran the
  transformer on the host (65 s a step at 512 x 512). The VAE decoder runs as one chain too
  (`gpu_cuda::qi21_vae_decode`: RMS norm over channels, im2col convolutions with f16 products, the mid block's
  wide head on TF32 products, the DupUp shortcuts): 24.0 s -> 2.9 s at 1024 x 1024, 64.4 dB from the
  per-convolution decoder. RTX A5000, release build, 40 steps: 15.3 s at 512 x 512 and 53.0 s at
  1024 x 1024 (a step 1.15 s; Vulkan on the same card 22.7 s and 69.8 s, a step 1.49 s); the CUDA picture is
  45.8 dB from the Vulkan one at 1024 x 1024, and a seed gives the same picture twice. `CMF_QI21_CUDA=0` and
  `CMF_QI21_VAE_CUDA=0` keep the host transformer and the per-convolution decoder.

## [0.8.81] — 2026-11-13

### Added
- MOSS-Image ([SFT](https://huggingface.co/infosave/MOSS-Image-SFT-cmf),
  [Base](https://huggingface.co/infosave/MOSS-Image-Base-cmf)) runs every block of a DiT pass as one resident chain
  on CUDA, Vulkan and Metal (`gpu::moss_chain`): the RMS norm with its weight and the step's shift and scale, the
  q/k/v products, per-head q/k norm with the split-half rotation, attention over the joint [image | text] rows, the
  gated residuals, the fused up/gate product with its SiTU and the down product, the weights kept on the card in
  their codec. CUDA (`gpu_cuda/moss.rs`, `moss.cu`) and Metal (`gpu_metal/h3.rs::moss_chain`, on the H3 chain's
  kernels) take q4tp and q8_2f; Vulkan (`gpu_wgpu/ltx.rs::moss_chain`) reads q4tp in place on the 16x16 matrix
  units and expands an int8 tensor into an f16 plane (`zi_dq8`) right before its product.
  `CMF_MOSS_CHAIN=0` keeps the per-operation blocks.
  - RTX A5000, release build, SFT q4tp, 512 x 512, 8 steps, CFG 3: CUDA 10.1 s (per-operation 297.1 s; a DiT step
    36.2 -> 0.67 s), Vulkan 17.3 s (414.7 s; 49.3 -> 0.90 s). 1024 x 1024: CUDA 23.9 s, Vulkan 28.0 s; the
    card's 50-step recipe at 1024 x 1024 on CUDA 123.1 s. q8_2f at 512 x 512: CUDA 10.6 s, Vulkan 20.8 s.
  - MacBook Air M4 (Metal), 512 x 512, 8 steps: q4tp 123.7 -> 69.8 s, q8_2f 174.0 -> 72.6 s (a step 14.6 / 21.2 ->
    8.1 s).
  - The CUDA picture is 45.4 dB from the per-operation one, Metal's 41.7 dB; Vulkan is 33.7 dB from CUDA.
- CUDA: the FLUX-class VAE decoder (Lumina-Image 2.0, Z-Image, MOSS-Image's Flux2 decoder) as one resident chain
  (`gpu_cuda/flux_vae.rs`, `flux_vae.cu`): GroupNorm in three passes, every convolution an im2col with an f16
  product (the nearest x2 upsampling folded into the gather), the mid-block's wide attention head on TF32 products,
  residuals landing as the second product's accumulator. A 512 x 512 decode goes 2.5 s to 0.4 s for MOSS-Image
  and 3.1 s to 0.8 s for Lumina (69.7 and 71.0 dB from the per-operation decoder). `CMF_FLUX_VAE_CUDA=0` keeps
  the per-operation decoder.

### Changed
- Lumina-Image 2.0 decodes through the device VAE chain where the backend has one (`VaeDecoder::decode_fast`),
  as Z-Image and MOSS-Image already did. RTX A5000, release build, 30 steps, CFG 4: CUDA 18.4 s at 512 x 512
  (0.8.79: 40.5 s; the per-operation convolutions of 0.8.80 and the decode chain take the VAE from about 23 s to
  0.8 s) and 83.2 s at 1024 x 1024 (180.0 s); Vulkan 49.5 s and 205.4 s (55.4 s and 252.7 s; the decode 11.3 s ->
  0.6 s, 64.0 dB). On a MacBook Air M4 the decode goes 3.0 s to 1.4 s (68.2 dB).

### Fixed
- Vulkan: the resident FLUX-class VAE decoder declined MOSS-Image's Flux2 decoder without a word — its widths of
  384, 192 and 96 channels were outside the GroupNorm kernel (divisors of 256 or exactly 512) and the convolutions
  padded 192 and 96 to 128-wide tiles the resnets refused — so the picture was decoded one convolution at a time
  (MOSS-Image's at 1024 x 1024 in 29.1 s, now 0.7 s, 69.1 dB from it). GroupNorm now walks any width up to 512
  row by row, a width of whole 32s keeps its size with a 64- or 32-wide product tile, and a decline says once
  where the chain gave up.

## [0.8.80] — 2026-11-13

### Added
- Qwen-Image-Edit-2509 (`cortiq imagine --image`, [the file](https://huggingface.co/infosave/Qwen-Image-Edit-2509-cmf))
  runs every transformer block of a step as one resident chain over CUDA (`gpu_cuda/qwen_image.rs`,
  `qwen_image.cu`): each stream's LayerNorm with its shift and scale, the q/k/v products, per-head RMS norm of q and
  k with the interleaved rotation, joint attention over [text | image] on `h3_flash`, the gated residuals and the
  tanh-GELU MLPs, the weights kept on the card in their codec under `CMF_GPU_VRAM_MB`. The Qwen VAE's convolutions
  and its single 512-wide attention head run on the card too (`gpu_cuda::h3_vae_conv2d`; heads wider than the
  flash kernel take TF32 products around an f32 softmax). RTX A5000, release build, a 1024 x 1024 edit at 8 steps
  with CFG 4: 105.8 s (0.8.79: 464 s), 115.1 s within an 8 GB ceiling (peak 7.4 GB); the card's 40 steps in
  371.6 s. A seed gives the same picture twice. `CMF_QWEN_IMAGE_CUDA=0` keeps the per-operation path.

### Changed
- Qwen-Image-Edit over Vulkan runs its blocks on the H3 chain's parts (`gpu_wgpu/ltx.rs::qwen_chain`): the q4tp
  products read in place on the 16x16 matrix units into one joint [q | k | v] panel (text rows first), q/k norm and
  rotation in place on it, `vit_flash` over all rows, the gated residuals and MLPs between. A transformer pass
  takes 4.3 s at 1024 x 1024 (0.8.79: 21.5 s): the edit above in 148.1 s (0.8.79: 442.5 s), 30.5 dB from the
  CUDA picture. `CMF_QWEN_WGPU_H3=0` keeps the previous chain.
- The Qwen-Image resident chain is on by default under `CMF_GPU=cuda` (it needed a discrete Vulkan adapter with
  enough memory before).

## [0.8.79] — 2026-11-12

### Added
- Lumina-Image 2.0 (`cortiq imagine`, [the file](https://huggingface.co/infosave/Lumina-Image-2.0cmf)) runs a whole
  Next-DiT block on the card in one call over CUDA (`gpu_cuda/lumina.rs`, `lumina.cu`), as it already did over
  Vulkan and Metal: the sandwich RMS norms with the timestep scale, the q/k/v products, per-head q/k norm with the
  interleaved rotation, grouped-query attention per sequence on `h3_flash`, the gated post-normed residuals and
  the SwiGLU feed-forward, the weights kept on the card in their codec. RTX A5000, release build, 30 steps, CFG 4:
  512 x 512 in 40.5 s (0.8.78: 332.2 s), 1024 x 1024 in 180.0 s; over Vulkan on the same card 55.4 s and
  252.7 s. The picture is 62.6 dB from the per-operation CUDA render and 40.7 dB from the Vulkan one; a seed gives
  the same picture twice. `CMF_LUMINA_CUDA=0` keeps the per-operation path.

### Fixed
- CUDA: the per-operation attention (`gpu::dit_attention`) declined grouped-query heads, so Lumina's attention
  (24 query heads on 8 key heads) ran on the host under `CMF_GPU=cuda`. It now packs the key and value heads on
  their own and hands the group size to the flash kernel: the per-operation render goes 332.2 s to 210.1 s.

## [0.8.78] — 2026-11-12

### Changed
- Qwen3.8 Fast Code on CUDA ([the file](https://huggingface.co/infosave/Qwen3.8-Flash-Next-Fast-Code-cmf)) is
  faster on cards from 12 GB. The host's expert kernel (`qtensor/moe_fast.rs`, the experts the card does not hold)
  does half the arithmetic: a step reads 64 packed bytes (128 weights) and feeds the low and the high nibbles
  straight into two chained `vpdpbusd` against the even and the odd columns of a token, the `-8` of the unsigned
  nibbles folded into one sum per eight columns. The four stages of a call are one dispatch without a barrier:
  the cores take blocks of gate and up rows from one cursor, the core that ends an expert splits its gate rows and
  publishes it, and the down rows follow in the order the experts were published.
  - The host pool works on both NUMA nodes of a two-socket host: the lower rows of every expert matrix are read
    by the threads of one node, the upper rows by the other's, each from its own node's memory
    (`CMF_QWEN_CPU_NODES=1` keeps one node). The page placement adds about 14 s to the first start.
  - RTX 5090 held to the memory of a smaller card (`CMF_GPU_VRAM_MB`), host 2× EPYC 9554 with 31 CPUs and 62 GB
    for the container, one request at a time, the routing profile loaded, `CMF_QWEN_ROUTE_TAIL=0.05`,
    `CMF_QWEN_CUDA_REG=1 CMF_QWEN_CUDA_REG_ALL=1` (every expert pinned in RAM). The 3D aquarium spec, answered
    greedily to the end as a working page, the mean of two runs: 145.0 tok/s within 12 GB (was 104.9), 174.6
    within 16 GB (was 117.6), 206.7 within 24 GB (was 132.8), 94 / 91 / 97 % of the 2-bit Strata Coder on its own
    engine with its expert cache at 1 500 / 3 000 / 5 000 experts; 38 / 39 / 39 of the first 40 HumanEval tasks pass.
  - One expert a window moves into the card's arena by default (`CMF_QWEN_ADMIT`, was four): the copies ride the
    stream the window waits on. Four gave 128 / 142 / 177 tok/s on the aquarium within 12 / 16 / 24 GB.

### Added
- The load report of the CUDA path (`CMF_CUDA_DEBUG=1` or `CMF_QWEN_PROF`) says what the card holds before the
  experts, by kind: hyper-connections, GDN weights and state, QSA weights and attention cache, PLE, routers and
  shared experts, LM head, MTP head, prompt scratch, tables, and the driver's share.
- `CMF_QWEN_HEAD_HOST=1`: the MTP head keeps no experts of its own on the card; they take slots by use as the
  backbone's do, and the host computes the absent ones.
- `CMF_QWEN_PROF=2`: the host path's own clock, without waiting for the stream at every stage.
- `CMF_QWEN_CPU_BENCH=<calls>` times the host kernel alone on the model's own experts at load;
  `CMF_QWEN_CPU_CLAIM=<gate/up>:<down>` (blocks a core takes at a time, default 8:32) and `CMF_QWEN_CPU_PF`
  (prefetch distance, default off) are its knobs.
- `CMF_QWEN_STAGERS=<n>` copies the experts the windows keep missing on streams of their own (default 0: on the
  main stream, the same speed within the noise); `CMF_QWEN_WAIT=poll` polls the stream instead of waiting.

## [0.8.77] — 2026-11-12

### Added
- LTX-2.5 (`cortiq ltx-video`, [the file](https://huggingface.co/infosave/LTX-2.5-cmf)) runs its 48 audio-video
  blocks as one resident chain on CUDA and over Vulkan: both streams stay on the card from the first block to the
  last, the six attentions of a block (each stream's own and its prompt's, and both directions of the fusion,
  which read the streams as they were before it) included. Until now every projection and every head went to the
  device on its own. RTX A5000, release build, 384 x 256, 49 frames, eight steps, the prompt from the cache:
  - **CUDA** (`gpu_cuda/ltx.rs`, `ltx.cu`): 22.3 s for the clip and its soundtrack; 0.8.76 took 430.4 s for the
    picture alone. Denoising 8.6 s instead of 363.5 s, the video VAE 1.3 s instead of 62.9 s. With the prompt
    encoded: 57.4 s. 768 x 512: 37.4 s, and 38.8 s with `--two-stage`. Within `CMF_GPU_VRAM_MB=8000` 27.0 s at a
    peak of 7.4 GB, within 6000 27.2 s at 5.5 GB, the same clip.
  - **Vulkan** (`gpu_wgpu/ltx.rs`): 28.9 s. Denoising 12.1 s instead of 322.7 s (0.64 s a step once the weights
    are on the card), the video VAE 2.2 s instead of 105.6 s; with the prompt encoded 78.8 s, where 0.8.76 took
    474.7 s for the picture alone. 768 x 512: 47.5 s, 48.8 s with `--two-stage`. Within 8000 34.3 s at a peak of
    9.3 GB, within 6000 41.9 s at 7.2 GB, the same clip. The products read the q4tp tensors in place on the
    matrix units (`zi_mm`), attention is `vit_flash` for heads of 128 and 64.
  - The video VAE on the card: on CUDA im2col and cuBLAS (`ltx_vae_chain`), over Vulkan a new convolution mode
    of `zi_mm` (6: 3 x 3 x 3, zero padding in space, replicated frames in time). 87 dB from the host decoder.
  - One forward of the chain against the per-operation path: 0.26 % on CUDA, 0.30 % over Vulkan. A seed gives
    the same clip bit for bit on both, and the two agree to 39 dB.
  - `CMF_LTX_CHAIN=0` and `CMF_LTX_VAE_CHAIN=0` keep the per-operation paths, `CMF_LTX_WGPU=0` and
    `CMF_LTX_WGPU_VAE=0` the same over Vulkan only; `CMF_LTX_DUMP=<prefix>` writes each step's velocities.
- The LTX vocoder gathers its convolutions' columns on the device (`gpu::conv1d_gemm`) and runs its resampling
  filters, activations and transposed convolutions across the cores: the soundtrack of the clip above in 7 s
  instead of 23 s on CUDA, and in 3.8 s instead of 8.6 s on a MacBook Air M4.

### Fixed
- CUDA: the first call of a resident chain (MiniMax-H3, MiniMax-H3-Image, MiniMax-H3-Turbo, LTX-2.5) could read
  weights still in flight. They are copied from pageable memory on the default stream, which returns once the
  bytes are staged, and the chain's stream does not wait for it: two runs of one seed differed. The chain now
  waits for the copies to land.
- `cortiq ltx-video` pins the op arbitration (`CMF_GPU_PROBE=0` unless set), as `cortiq animate` does: a seed
  reproduces.
- `cortiq ltx-video` releases what the card holds of a stage when the stage ends (the prompt encoder, the
  transformer), and builds the transformer's timestep tables on the host when the chain runs.

## [0.8.76] — 2026-11-12

### Added
- MiniMax-H3-Turbo (`cortiq animate`, [the file](https://huggingface.co/infosave/MiniMax-H3-Turbo-cmf)) runs its
  video transformer as the resident chain of MiniMax-H3-Image on CUDA, Vulkan and Metal: the stream of a sampling
  step stays on the GPU from the first block to the last. Until now only the text refiner and the image model
  took that chain, and the video forward went block by block through the per-operation paths. RTX A5000, release
  build, 512 x 288, 39 frames, four steps:
  - **CUDA**: 19.5 s, was 165.1 s (denoising 7.7 s instead of 131.9 s). Within `CMF_GPU_VRAM_MB=8000` 21.1 s,
    within 4000 22.4 s at a peak of 3.8 GB.
  - **Vulkan**: 25.8 s, was 97.2 s on the per-operation path (denoising 10.3 s instead of 57.0 s, the video VAE
    5.8 s instead of 27.5 s). Within 8000 28.9 s, within 6000 35.3 s, the clip identical to the one without a
    ceiling; under 4000 the video VAE leaves the resident path (63.7 s).
  - **Metal**, MacBook Air M4, the `clipproj4b` file, 512 x 256: 157 s, was 183 s. The transformer's products run
    at 2.8 TFLOP/s of the M4's about 3.5.
  - Five seconds at 768 x 448 (124 frames): 94.4 s on CUDA, 111.6 s over Vulkan.
  - One forward against the host's f32 arithmetic: 0.3 % on CUDA, 1.2 % over Vulkan. `CMF_MMH3_CHAIN=0` keeps
    the per-operation path; `CMF_ANIM_DUMP=<prefix>` writes each sampling step's velocities.
- CUDA: the audio decoder's convolutions run on the card (`gpu_cuda::h3_conv1d`, kernel `cv_im2col1d`: the
  column matrix is gathered on the card and only the input crosses the bus), and `gpu::gemm_nt_f32` has a CUDA
  arm. The audio VAE of the clip above: 3.9 s instead of 25.8 s on the host.

### Fixed
- `cortiq animate` on Vulkan with a 24 GB card ended with `wgpu error: Out of Memory` after the prompt encoder
  (0.8.75): the encoder's resident chain kept its 12.7 GB of weights on the card and the video generator never
  declared a stage done. It now releases the card after the prompt encoder, after denoising and after the video
  VAE, as the image generator does.

## [0.8.75] — 2026-11-12

### Added
- MiniMax-H3-Image on Vulkan and Metal as resident chains ([docs/MINIMAX_H3_IMAGE.md](docs/MINIMAX_H3_IMAGE.md)):
  the image stays on the GPU from the transformer's first block to its last, as on CUDA.
  - **Vulkan** (`gpu_wgpu/h3.rs`, `h3_conv.rs`): the transformer, the prompt encoder, the VAE decoder and the
    reference pictures' VAE encoder. The products read the q4tp tensors directly on the 16 x 16 matrix units
    (`zi_mm` with `MmCfg::q4`; `q4h` for a `[gate | up]` projection under the SwiGLU epilogue), attention is
    `qi_flash` over the q/k/v panel (causal and grouped for the encoder, a variant for 64-wide heads and tile
    batches for the VAE), convolutions gather their taps inside the product (`MmCfg::conv` 4 and 5: reflect
    padding, stride 2). RTX A5000, release build, against the per-operation path it replaces: 1024 x 1024 in
    16.2 s (was 91.8), 2048 x 2048 in 33.7 s (was 260.1), an edit of a 1024 x 1024 picture in 30.6 s (was 164.5);
    CUDA on the same card takes 10.8, 24.8 and 25.4 s. 4096 x 4096: 142.3 s against 138.6 on CUDA. Pictures
    against CUDA: 45.9, 44.5, 43.8 and 40.3 dB.
  - **A memory ceiling on Vulkan**: `CMF_GPU_VRAM_MB` is the budget of the weights. The blocks that fit stay on
    the card, the rest pass through it every step in runs of at most 1 GB. 2048 x 2048 on the RTX A5000:
    32.8 s without one, 38.1 s under 8 GB, 41.6 s under 6 GB, 46.8 s under 4 GB; the pictures are identical to the
    one without a ceiling.
  - **Metal** (`gpu_metal/h3.rs`, `h3_msl.metal`): the transformer, the prompt encoder and the VAE decoder, on
    the Qwen-Image-2.1 GEMM with kernels of their own for the modulated RMS norm, the split-half rotation and
    grouped, causal and batched attention. MacBook Air M4 with 24 GB: 1024 x 1024 in 138.8 s (was 305.2), a step
    in 20.2 s (was 43.2); 2048 x 2048 in 565.8 s; an edit of a 1024 x 1024 picture in 431.6 s (was 516.8). The
    pictures are 47.2 and 43.7 dB from CUDA's.
  - The vision tower of an edit runs on the device on every GPU backend, its encoder layers resident between
    deepstack taps (`gpu::vit_encode` in runs of layers): 41.6 s to 2.9 s on Vulkan.
  - `CMF_H3_WGPU=0` and `CMF_H3_METAL=0` keep the per-operation paths.

### Changed
- The Vulkan chains of MiniMax-H3-Image upload their weights in 4 MB staging chunks (a scoped hint,
  `gpu_wgpu::UploadChunk`; `CMF_GPU_UPLOAD_CHUNK_MB` still overrides): 12.7 GB of the prompt encoder in 3.7 s
  instead of 9.8 s with the 64 MB default, 10.0 GB of the transformer in 3.3 s instead of 4.3 s.

## [0.8.74] — 2026-11-12

### Added
- Qwen3.8 Fast Code on CUDA for cards from 12 GB (`CMF_GPU=cuda`,
  [the file](https://huggingface.co/infosave/Qwen3.8-Flash-Next-Fast-Code-cmf)). The card holds the experts that
  fit. An expert a token routes to outside of them is computed by the host's cores instead of being copied to the
  card: a q4tp expert kernel on AVX-512 VNNI (`qtensor/moe_fast.rs`) runs the misses on a pool of threads while
  the card runs the held experts, and their rows join the card's rows before the weighted sum.
  - On by default where the host has AVX-512 VNNI and eight threads or more. `CMF_QWEN_CPU_EXPERTS=0` turns it
    off (every miss is then an admission to the card), `=1` forces it; `CMF_QWEN_CPU_EXPERT_THREADS` sets the
    pool, `CMF_QWEN_CPU_EXPERT_SPIN` how long a worker spins before it sleeps.
  - The experts a text keeps asking for move to the card between tokens, hottest first:
    `CMF_QWEN_ADMIT=<n>[:<heat>[:<decay>]]`, four admissions a window by default, `0` none.
  - The card buffers of an expert are pieces of 64 MiB slabs (`CMF_CUDA_SLAB=0` allocates each on its own): under
    a 12 GB ceiling the card holds 1357 experts instead of 1068.
  - `CMF_GPU_VRAM_MB` on this path is a measured budget of the whole process on the card;
    `CMF_QWEN_CUDA_GROW_MB` (default 1024) is what stays free for the context to grow into.
  - RTX 5090 held to the memory of a smaller card (`CMF_GPU_VRAM_MB`), host 2× EPYC 9554 with 31 CPUs and 62 GB
    for the container, one request at a time, `CMF_QWEN_ROUTE_TAIL=0.05`, `CMF_QWEN_CUDA_REG=1` (the experts outside the card
    pinned in RAM), the routing profile loaded. The 3D
    aquarium spec, answered greedily to the end as a working page: 104.9 tok/s within 12 GB, 117.6 within 16 GB,
    132.8 within 24 GB. Within 12 GB: 38 of the first 40 HumanEval tasks; logits against the host path 1.7e-3
    relative with the same argmax.
  - Known limit: on a card of 26 GB or more the default precision of the prompt path (TF32 products) moved the
    argmax in a 24-token check against the host (4.7e-2 relative); `CMF_QWEN_CUDA_LEAN=1` (1.7e-3, same argmax)
    or `CMF_CUDA_PREC=exact` (5.3e-6) keeps it.

## [0.8.73] — 2026-11-12

### Added
- MiniMax-H3-Image, text to image and image editing ([docs/MINIMAX_H3_IMAGE.md](docs/MINIMAX_H3_IMAGE.md),
  [the file](https://huggingface.co/infosave/MiniMax-H3-Image-cmf)). `cortiq imagine` runs a container of the
  arch `minimax-h3-image`: six steps on the model's sigma grid through its bank of per-step output heads, no
  guidance. `--image` (repeatable) makes the run an edit: each picture goes to the prompt encoder through the
  Qwen3-VL vision tower and to the transformer as a VAE latent. `--min-area` (default 4194304) generates a
  smaller size on a larger canvas and resizes it back, as the reference server does. `animate-pack --dit` reads
  the image checkpoint, `--image-vae` the image VAE, `--drop` leaves a carried component out.
  - CUDA: the transformer, the prompt encoder and the VAE run as chains on the card (`gpu_cuda/h3.rs`): weights
    in their codec, a dense f16 plane only for the product, cuBLAS products on the tensor cores, and an attention
    kernel that materializes nothing (`h3_flash.cu`: two `mma.sync` products with the online softmax between
    them, keys and values stored in the order the lanes read them).
  - A ceiling on the card's memory (`CMF_GPU_VRAM_MB`): the blocks that do not fit pass through the card every
    step. RTX 2000 Ada 16 GB, 2048×2048: 50.3 s without a ceiling at 12.7 GB of the card, 53.5 s under 8 GB,
    54.4 s under 6 GB, 60.2 s under 4 GB (3.7 GB used), the same picture (49.6 dB PSNR). 1024×1024 16.1 s,
    4096×4096 283.7 s, an edit at 2048×2048 with one 1024×1024 picture 80.8 s. Over Vulkan the pipeline uses the
    per-operation kernels of the MiniMax-H3 video path: 1024×1024 in 88.7 s on the same card.
  - Known limit: an edit of a densely detailed, high-contrast picture comes out over-processed at 2048×2048 and
    clean at 1024×1024; an 8-bit encoder, an 8-bit transformer and the per-operation f32 path give the same
    result, the cause is not found.

### Changed
- wgpu, the fused four-bit FFN of the MiniMax-H3 stacks: the second product runs on the matrix units by default
  (it was the scalar tile kernel unless `CMF_FFN_FC2_COOP=1`). RTX 2000 Ada 16 GB, MiniMax-H3-Image 1024×1024
  over Vulkan: 88.7 s and 10.99 s a step against 97.8 s and 12.47 s. `CMF_FFN_FC2_COOP=0` keeps the scalar
  kernel.

### Fixed
- `cortiq serve`: a client that hangs up in the middle of a request no longer breaks the server. A generation's
  `spawn_blocking` closure captured only the slot guard's pipeline and card (edition 2021 captures fields), so
  the handler dropped with the client freed the slot's permit while the pipeline was still locked, and the next
  request panicked in `PipelinePool::acquire` ("semaphore permit held but every slot is locked") and got its
  connection closed. The guard now has drop glue of its own, so a closure takes it whole: the next request waits
  for the slot and is served (Qwen3.8-27B Turbo on CUDA, two rounds of a 30 000-character request cut after 3 s:
  answered in 25 and 22 s, no panic).

## [0.8.72] — 2026-11-12

### Changed
- CUDA: Nemotron Labs Dory's turbo file keeps a fixed ceiling on the card, the prompt included, as the hybrid arm
  does since 0.8.71 ([docs/CUDA.md](docs/CUDA.md#dory-on-a-16-gb-card)). A long prompt's first 8 192 rows are read
  exact, then sealed, and their rows go to an archive on the host (RAM, or files under `CMF_O1_SPILL`). The rest goes
  in chunks of 512 rows on the GEMMs, a full layer's rows after the far field's near rows (`hy_far_rows`,
  `hy_softmax_hf`, `hy_attn_out_f`, committed into the window by `hy_far_insert_n`), each chunk's rows to the archive.
  Before the prompt's last 512 rows the far field is built again over all the rows with the exact rows chosen among
  all; the last ((n − 1) mod 64) + 1 rows take every pass over it on the tensor-core path, up to 16 at a time after
  the near rows. Every Dory seal builds its landmarks from the rows by index (`NystromState::seal_gathered_rows`)
  and sums the far rows on the card (`hyb::far_sums`).
  - `dory-turbo` on a 16 GB RTX 2000 Ada: 3.80 GB from 16 000 to 64 000 tokens, against 0.8.71's 4.99 / 5.72 /
    7.47 GB at 16 000 / 32 000 / 64 000 (Vulkan 3.52). First token at 16 000 / 32 000 / 64 000 tokens 8.84 / 17.07 /
    33.41 s against 10.80 / 25.21 / 69.14 s (Vulkan 70.5 / 149.0 / 306.0); decode 80 tok/s as before. Facts in 60 000 and 100 000 characters 8 of 8 each (first token 8.5–9.5 s
    and 13.1–13.7 s against 9.9–11.4 and 17.2–18.1); real prompts, perplexity and short prompts' texts as in 0.8.71.
    Past the prefix a long prompt is read as on the wgpu path, so long answers stay close to Vulkan's. Host RAM
    at 64 000 tokens 8.0 GB against 21.1; with `CMF_O1_SPILL` 1.25 GB of the process's own and 5.45 GB of files.
  - A prompt chunk's attention takes 128 query rows a GEMM pass (`CMF_DORY_ATT_ROWS`): 412 MiB less at the peak,
    the same first token.
- Docs: how to run Dory behind `cortiq serve` ([docs/DORY.md](docs/DORY.md#server), the CUDA guide's Dory section,
  the model page), checked by `scripts/dory_cuda/serve_check.sh`: a chat and its follow-up, a document of 60 000
  characters past the seal, a streamed answer, a completion, a tool call, two slots at once.

### Fixed
- CUDA Dory: a sequence whose build on the card failed (a card without room) stays on the host until the next
  sequence. Before, every call tried the build again, and one that came through on a later call would have run on
  rows the card never read.

## [0.8.71] — 2026-11-12

### Changed
- CUDA hybrids: a turbo file's prompt within the seal's memory, as on the wgpu path
  ([docs/CUDA.md](docs/CUDA.md#turbo-on-a-16-gb-card)). The first rows are read exact (as many as the card holds
  beside the weights), then sealed. The rest goes in chunks of 1 024 rows on the GEMMs: a chunk's rows sit after
  the far field's near rows, the near part of their attention is an exact layer's batched GEMMs, the far part
  comes from the landmarks (`hy_far_rows`, `hy_softmax_hf`, `hy_attn_out_f`), and the chunk then moves into the
  window and its evicted rows into the far sums (`hy_far_insert_n`). Before the prompt's last 512 rows the far
  field is built again over all the rows with the exact rows chosen among all. `CMF_O1_CHUNKS=0` reads the prompt
  whole first, as 0.8.70 did.
  - Qwen3.8-27B Turbo on a 16 GB RTX 2000 Ada: the whole run within 15.0 GB from 1 000 to 64 000 tokens (0.8.70
    did not fit the card). First token at 64 000 tokens 174.6 s against 277.9 over Vulkan; decode 93.8 tok/s in the
    bench against 26.5; a summary of 100 000 characters 69.8 s and 31.5 tok/s against 114.3 s and 21.3. Facts in
    60 000 and 100 000 characters: 8 of 8.
- CUDA turbo: a seal's far sums on the card (`hyb::far_sums`, 8 192 rows a tile). The host builds each group's
  landmarks, skeletons, sinks and window from the rows by index (`NystromState::seal_gathered`, the same state
  as the seal over ordered copies, bit for bit) and no longer replays every row; an archive's layers seal four at
  a time. 32 000 tokens on the 16 GB card: the far field built again in 3.5 s against 8.6 s with the host's replay
  on 48 CPUs (`CMF_O1_FAR_GPU=0` keeps the sums on the host).
- CUDA hybrids: less card memory beside the weights. One allocation per repacked matrix and one per plan for all
  of them (the card rounds each allocation up to 2 MiB: 0.95 GB on 64 layers), one per GDN layer's state, small
  constants in shared blocks; a prompt chunk's weight expands to f16 in 64 MiB bands; the decode attention's
  scratch sized by the keys a call reads instead of the context cap. `CMF_CUDA_MEM=1` reports what the card holds.
- CUDA Fast Code (`qwen4_exp`): a faster decode on the small path (#112). Expert kernels in the fast precision
  take int8 dot products (`__dp4a`), the down projection runs four lanes a row, the hyper-connection fold takes
  all four streams at once, the small norm, gate and conv kernels run in f32 instead of f64, the draft vocabulary
  is the first 65 536 ids, and the n-gram table is kept in the page cache. RTX 5090, a masked write task: a
  verify window 15.2 → 10.2 ms, a draft round 2.5 → 1.2 ms, a client 173–187 → 256–291 tok/s.


## [0.8.70] — 2026-11-12

### Added
- CUDA: Nemotron Labs Dory (`dory`, a looped nGPT) on the card, its turbo files included
  ([docs/CUDA.md](docs/CUDA.md#dory-the-looped-ngpt)). It runs on the hybrid arm's tensor-core matvec, with
  kernels of its own between the matvecs (`gpu_cuda/dory.cu`). Gate and up form one pair with their scales in the
  q4tp ladders, and decode attention takes one pass over the keys. A token's stages are CUDA graphs, and the
  router decides after the first pass. A prompt goes by GEMMs, 512 rows at a time, and its last rows take every
  pass, as on the wgpu path. The far field and its exact rows are built at the prompt's end.
  - RTX 3090 against Vulkan on the same card, 12 real prompts: 201.4 against 120.9 tok/s (turbo), 159.6 against
    86.9 (q4tp-v2).
  - A 64 000-token prompt: first token in 33.0 s against 162.6, then 214.1 tok/s against 91.6.
  - Facts in 100 000 characters: 8 of 8. The texts are the wgpu path's.
- CUDA hybrids: drafts over a turbo file's far field. A verify window's rows sit after the near rows, and the
  rows after them read them; the state moves over the accepted ones only (`o1_spec_commit`, a B-row far part
  `hy_far_prep_b`). The draft head reads the prompt's last 512 rows, warmed after a whole-prompt seal as over
  the wgpu path's far field (before it, the bench kept 0 of 20 drafts). Qwen3.8-27B Turbo, a summary of 100 000
  characters on an RTX 3090: 42.1 → 80.3 tok/s, the same text; `cortiq bench --core` past the seal 39 → 118–128.

### Changed
- CUDA hybrids: a sealed layer's far-field kernels. The ring's evicted row is folded in by a warp per (head,
  landmark) instead of four blocks, and the far part by 256 threads a head: a token past the seal 23.6 → 21.9 ms
  of kernels (Qwen3.8-27B Turbo without drafts 42.1 → 45.2 tok/s, Dory past the seal 184–191 → 212–216).
- CUDA turbo: a whole prompt's rows come off the card and go into the layers' caches on threads: the first token
  at 32 000 tokens 52.3 → 48.7 s.

## [0.8.69] — 2026-11-11

`cortiq-core` and `cortiq-engine` 0.8.68 reached crates.io from a publish stopped halfway; 0.8.69 is the release.

### Added
- CUDA: Qwen3.5-family hybrids on the card (`qwen3_5`: GDN mixers, gated attention with Q/K norms, an MTP block;
  Qwen3.8-27B), with drafts and their verify there too ([docs/CUDA.md](docs/CUDA.md#hybrids-the-qwen35-family)).
  - Decode and verify run through one tensor-core kernel (`mma.sync`, bf16 operands, f32 sums) over q4tp weights
    repacked on the card. Its arithmetic does not depend on the window, so the text with drafts is the text
    without them. A verify picks its rows' argmax on the card.
  - A token or a verify window is one CUDA graph. Gate and up are one matrix with SiLU in the epilogue. A GDN
    layer is two launches; its delta rule gives a thread a column of the state (a coalesced 3 MB a layer), and a
    partial accept goes back in two launches for all layers. K/V are f16.
  - A round's MTP drafts are one CUDA graph, the token embeddings gathered and the argmax taken on the card.
    Prompt lookup runs on CUDA in windows of 8 and 16 rows. Rounds that land two tokens speculate without timing
    plain ones first.
  - Kernels are cached as PTX on disk (`CMF_CUDA_CACHE`), and the repack runs on the card: the 27B plan builds in
    under 4 s.
  - A turbo file's far field runs on the arm too, without drafts past the seal.
  - Qwen3.8-27B q4tp on an RTX 3090, greedy, 512 tokens, against the Vulkan path on the same card:
    - chat with drafts 119.7 tok/s on average over eight prompts (57.7);
    - without drafts 49.1 (40.8);
    - a copy task 201.0 (74.8), an edit task 220.1 (71.6);
    - prompt 983 tok/s at 4 000 tokens (560).
- CUDA hybrids: a chat's next turn goes back to a GDN snapshot the card took at the last prompt's assistant header
  (its last `<|im_start|>`), instead of reading the conversation again. A Qwen3.5 template drops the think block
  from past answers, so a turn never extended the cached ids, and MTP models had prefix reuse off. The draft head
  keeps its rows before that point too. Three turns over a 10 KB file: turn 2 read 338 new tokens in 0.50 s
  instead of 4 048 in 4.13 s, turn 3 78 in 0.24 s instead of 4.29 s; the same texts. `CMF_KV_REUSE=0` reads every
  turn from the start.
- CUDA hybrids: the DFlash 2 drafter (`z-lab/Qwen3.8-27B-DFlash2`, a `.dflash.cmf` sidecar, `CMF_DFLASH=1`) on
  the card. Its block's four-bit matrices run on the arm's tensor-core matvec, and the rest in f16 on cuBLAS
  and in kernels of its own. Its context is made on the card from the trunk's tapped rows, which the graphs
  copy out on their way. Each round goes to the drafter that lands more at the card's prices, read off the
  sidecar's router when it has one (`cortiq dflash-route-fit --prices` now writes one). Copies and text from
  the high part of the vocabulary stay with the MTP chain. Qwen3.8-27B q4tp on an RTX 3090: chat 128.4 tok/s
  against the chain's 120.2, the same texts; a copy and an edit 8-10 % slower, the first token 0.5 s later.
- CUDA hybrids: DFlash 2 on a trunk without an MTP head (Arete-27B Turbo). Sidecars with a router fitted at an
  RTX 3090's prices are on Hugging Face beside
  [Qwen3.8-27B](https://huggingface.co/infosave/Qwen3.8-27B-cmf),
  [Arete-27B Turbo](https://huggingface.co/infosave/Arete-27B-Turbo-cmf) and
  [OrcaCyber-Nano-1.0 Turbo](https://huggingface.co/infosave/OrcaCyber-Nano-1.0-Turbo-cmf). Arete-27B Turbo on an
  RTX 3090: 49.0 → 70.3 tok/s on a short answer, 49.2 → 102.1 on code; OrcaCyber: 116.8 tok/s on code with
  DFlash, 111.4 with its MTP head; the same texts.
- CUDA: the Fast Code stack (`qwen4_exp`, Qwen3.8-Flash-Next) on the card: hyper-connection mixes, GDN, QSA, PLE
  and MoE, the experts read from an arena with a layer-order LRU. Speculation rounds roll the GDN state, the conv
  ring and the PLE history back exactly; drafts come from a copy cursor, copy frames and the file's MTP head. RTX
  5090, `fcaq256`: an edit that copies the prompt 497–548 tok/s (151 over Vulkan), a module written from scratch
  94–111, the same text with and without drafts (#107).

- CUDA, Fast Code stack: a masked route (`CMF_QWEN_SELF_PACK=1 CMF_QWEN_MASK=1`) refills the arena from the
  prompt's own routing and picks only among the experts it holds, so decoding uploads nothing: a module written
  from scratch 94–111 → 135–160 tok/s on an RTX 5090, HumanEval-164 148/164 against 151–153 unmasked. Decode
  steps and windows of a masked route build their expert units on the card (36.4 → 34.5 ms a verify window).
  q2tp experts and 8-bit tubes (`Qwen3.8-Flash-Next-hot-cmf`) read on the card, exact against the host path.
  The experts a refill chose are evicted last; a layer's n-gram rows are gathered when the pass reaches it.
  `CMF_QWEN_ROUND_LOG=1` times every round, `CMF_QWEN_NCU=<n>` times every launch of round n (#108).

### Fixed
- CUDA: DFlash on a trunk without an MTP head stopped after its first partial accept ("GDN state of layer 0 is at
  row 46, the call at 43"). The round now takes the GDN states back to the accepted row.
- `cortiq serve` no longer holds the first text of a reply until it has 100 characters (#107).
- `cortiq serve` with `enable_thinking: false` decoded without drafts. The `<think>` token it suppresses counted
  as a penalty in the draft gate. On CUDA a suppress list alone now keeps the drafts, verified on the suppressed
  rows: 44.8 → 82–151 tok/s for Qwen3.8-27B at the time, the same text.

## [0.8.67] — 2026-11-10

### Added
- A native CUDA backend for NVIDIA cards, experimental and off by default: build with `--features cuda`, select
  with `CMF_GPU=cuda` ([docs/CUDA.md](docs/CUDA.md)). It runs dense stacks with full or sliding-window attention
  (the Spark-X2.x class, q4tp / q8_2f / f32 weights): decode keeps the weights in their codec, the prompt expands
  them to f16 planes for cuBLAS on the tensor cores. `cudarc` for the driver API, kernels in CUDA C compiled by
  NVRTC on first use; nothing is linked, and a machine without the libraries falls back to the CPU. Spark-X2.6-4B
  q4tp on an A40 against the Vulkan path: prompt of 1 000 / 4 000 / 16 000 tokens 6132 / 6096 / 4808 tok/s
  (3177 / 3789 / 2949), decode 117 / 112 / 93 tok/s (83 / 80 / 54); logits within 0.02 of the host's with float
  activations, the same greedy ids as Vulkan on six prompts for both files. A turbo file's
  far field runs on it too: a prompt past the seal is read whole on the card and sealed once, and from there a
  token reads the far-field state the card keeps (two more kernels a layer; the near rows go through the exact
  attention's). A 64 000-token prompt: first token in 42.3 s, then 100.7 tok/s in 3.9 GB of the card, against
  60.3 s and 85.9 tok/s over Vulkan; the kernels against the host's from one seal, logits within 0.0004; facts
  planted in 240 000 characters found 8 times of 8. `CMF_O1_WHOLE=1` takes the wgpu path the same way. Other
  architectures are not ported: under `CMF_GPU=cuda` they run on the CPU. `cortiq gpu` reports the card.

### Changed
- The far field's seal takes a few layers at a time, each on its groups' threads (`CMF_O1_SEAL_PAR=N`; one after
  another on a Mac): 9 layers of 32 000 rows of Spark-X2.6-4B on 7.65 CPUs seal in 2.7 s instead of 4.1.

### Fixed
- wgpu: the first token after a prompt of a q8 / q8_2f file came from the hybrid head, whose CPU half works with
  integer activations, so its logits sat up to 0.30 off the host's with float activations (0.015 at the later
  tokens) and a near tie could go the other way. The first token now takes the token graph's head pass, as every
  later token does: 0.014 on Spark-X2.6-4B q8_2f, the same greedy ids as the CUDA path on six prompts, prompt time
  and memory unchanged. `CMF_HEAD_GRAPH=0` restores the old head.

## [0.8.66] — 2026-11-10

### Added
- The MNN-Pocket-0.3B family (taobao-mnn): the assistant, its base and SFT checkpoints, the DFlash2 draft and the
  decision model as CMF files (`infosave/MNN-Pocket-0.3B-cmf`). The q4tp file is rounded from the authors' INT4
  (QAT) weights; the files carry the authors' sampling and a loop stop.
- `cortiq decide-pointer MODEL --input request.json`: typed decisions (choice / noul / score) with a pointer-head
  decision model (MNN-Pocket-0.3B-Dec): the authors' request serializer, one causal pass over the state and each
  question's branch (the reference's branch mask), the float32 pointer head and calibrated temperature carried as
  `decision.pointer.*`. Dec-f16 picks the reference's answer on 49/49 questions, probabilities within 0.001.
- DFlash 2 sidecars from SpecForge configs (`is_causal` absent, `block_size` at the top level) and for tied bases.

### Changed
- Metal: the four-row q8_2f matvec decodes every plain dense plan (it was Spark-X2.5's alone; `CMF_Q8_R4=0` closes
  it), and the decode attend runs the split-K kernel in blocks of 16 / 32 / 64 from 2 to 1 536 positions
  (`CMF_GQA_SHORT=0` restores the per-head / per-key kernels). M4: MNN-Pocket-0.3B q8_2f 162 → 202 tok/s (the CPU
  154–161), q4tp 214 → 252; token time 0.81x on MiniCPM5-2B, 0.78x on Minico-M1; text unchanged.
- wgpu: the batch graph's q8_2f projections of 1–8 rows and the DFlash block's run the decode kernel batched
  (`q8_2f_matvec_bu`; each row the decode's to the bit, `CMF_Q82_UNR=0` keeps the old kernel): six rows of a 0.3B
  model's FFN 1.6–2x faster. The DFlash block runs on the device for hidden sizes that are multiples of 64 and
  four-bit projections narrower than 2 048 columns. The solo drafter's pay-off is judged on summed round time over
  summed tokens from its third round. MNN-Pocket-0.3B q8_2f + DFlash2 on an RTX 2000 Ada: Python 320 → 415 tok/s,
  text identical to plain decoding.
- The converter no longer writes a tied `lm_head.weight` that is a byte copy of the embedding (the embedding serves
  the head): MNN-Pocket-0.3B q8_2f 375 → 316 MB.

### Fixed
- Streaming output (`run`, `serve` SSE, the network split path) no longer prints U+FFFD where a byte-level token ends
  inside a character: the bytes wait for the token that completes it (44 of 192 MNN-Pocket answers, Chinese text
  and subscripts).

## [0.8.65] — 2026-11-10

### Added
- `cortiq moe-defrag --keep N` cuts a MoE to the N experts a layer that a routing profile (`CMF_QWEN_PROFILE_SAVE`)
  routes to most, writes the profile in the new numbering, and `--merge` appends the MTP sidecar, so the cut is one
  file. The cut records the checkpoint expert behind every kept slot (`provenance.moe_defrag.kept_ids`); `hot-bake
  --experts` reads a cut's slots from the bf16 checkpoint by those numbers (`--defrag-stats` rebuilds the list for
  older cuts). Qwen3.8-Flash-Next Fast Code (256 experts a layer by code and front-end routing): HumanEval 93.3 %,
  prompt 827–844 tok/s and generation 136–166 tok/s on an RTX PRO 6000.
- `cortiq import-gguf --template` maps a qwen4exp GGUF (Strata Coder) onto the tensors of an existing CMF, each
  tensor's reading chosen by cosine against the template; IQ2_S and IQ3_XXS are dequantized as gguf-py does.
- Expert packs for a Flash-Next-class MoE on a card that cannot hold every expert (`CMF_QWEN_PACKS=<dir>`): one
  routing profile per task, chosen per request by a patent-1 resonance router over the model's own routing of the
  prompt (`cortiq qwen-packs` fits it); after the prompt the arena is refilled with that task's experts in 10–40 ms.
  `CMF_QWEN_MASK=1` keeps decode inside the arena (opt-in; it costs answer quality).
- Qwen3.5 GDN hybrids on wgpu: f16 K/V mirrors (`CMF_GPU_KV16=0` keeps f32), q4tp prompt GEMMs and causal flash
  attention on the matrix units, position-parallel GDN conv and norm, a staged GDN scan, deferred chunk readback,
  flash-decoding with f16 twins. Qwen3.5-4B q4tp on an RTX A5000: prompt 800 → 2900–3260 tok/s at 1K and 607 → 3871
  at 16K, decode 116 → 128 and 87 → 111, level with llama.cpp's Vulkan backend.

### Changed
- qwen4 (Flash-Next) on wgpu: 256-token prompt frames with the experts, HC mixes, router and GDN gates on the matrix
  units; a decode token in four chains encoded while the card runs the previous one; radix top-k in the indexer and
  index blocks to 65 536 (exact attention to 262 144 positions). RTX PRO 6000: prompt 551 → 887 tok/s at 4K, generation
  with MTP 122 → 145.
- On a card that cannot hold every qwen4 expert the prompt streams layer by layer (`CMF_QWEN_STREAM=0` restores
  per-frame admission): each layer's experts are admitted once per 4096-token chunk (2048 below 11 GiB). The host tier
  of pinned memory the arena copies from by DMA is on by default there. Fast Code (q4tp, 41 GB whole) now runs on
  12–24 GB cards (it could not stream before); cards emulated on an RTX 5090, prompt at 4K / generation: 12 GB 240 /
  30–33 tok/s, 16 GB 389 / 48, 24 GB 768 / 65–72.
- A loaded routing profile (`CMF_QWEN_PROFILE`) no longer keeps every prompt frame reading its routing back; only
  `CMF_QWEN_PROFILE_SAVE` does. Resident prompt ×1.7–2.4.
- Prompt frames past 4096 expert winners sort them by counting; `CMF_QWEN_Q82COOP=1` runs the q8_2f prompt
  projections on the matrix units.
- `cortiq bench` warms the prompt with a different text of the same length right before the timed run (the old
  warmup left a reusable prefix and ran before the pair micro-bench).

### Fixed
- The converter writes no MTP header when the config declares MTP but the checkpoint ships no MTP tensors.
- f16 K/V mirror capacity rounds to 64: the 64-row tile was refused past 2048 positions.
- The embedded MTP head of qwen4 opens its own model handle (it shared the backbone's arena uid);
  `rollback_prefix_len` and `graph_gdn_layer_count` guard qwen4's empty generic layers (a panic in `run`/`serve`).
- qwen4 prompt frames run `n_experts + 1` expert segments: a frame whose winners took every expert of a cut plus the
  shared one would have skipped its last segment.

## [0.8.64] — 2026-11-09

### Added
- `cortiq serve` prints each request's speed as llama-server does (`prompt eval time`, `eval time`, `total time`,
  with the prompt tokens reused from the cached prefix) and returns llama-server's `timings` object: in a
  non-streamed response, and on the usage and finish chunks of a stream.
- A Spark-X2.6-4B Turbo file (`far-turbo` with `scripts/spark26/keep_spark26.bin`, exact-row weights fitted for
  its 9 full-attention layers). RTX 2000 Ada, Vulkan, 64 000 tokens: decode 56.2 tok/s against 18.5 and 4.2 GB
  of the card against 7.9.
- `cortiq ppl --window-score-from K` scores a window's predictions from position `K` on, the earlier ones
  being context only: with `--window-len 512 --window-stride 512 --window-score-from 256` the walk is that of
  `llama-perplexity -c 512`, so the two numbers compare.
- `cortiq import-gguf` reads IQ3_S (the 3.4-bit grid codebook inside imatrix IQ4_XS mixes), a port of ggml's
  `dequantize_row_iq3_s`, checked against gguf-py on a real block.

### Changed
- Spark-X2.6 on native Metal reads its prompt through the rows graph (exact GELU, the per-head `g_proj` gate,
  sliding windows, each layer's own RoPE table), and with `CMF_ANE=1` its FFNs go to the Neural Engine: a
  14 000-token prompt on a MacBook Air M4 in 34 s instead of 54.
- Metal KV mirrors hold f16 for Spark-X2.6 (`CMF_METAL_KV_F16=0` keeps f32) and grow by a quarter instead of to
  the next power of two; a token's attend takes a kernel with a thread per key from 64 positions (`CMF_GQA_KB=0`
  keeps the split-K one): decode after a 14 000-token prompt 24.4 tok/s → 30.8, the same text.
- A turbo file's prompt on Metal: the exact prefix on the chunk graph when the rows graph does not hold the
  model, and a sealed layer's near window as GEMMs for a chunk of 16 rows or more.
- A sealed layer's token on Metal runs four kernels instead of eleven (the near window and the far field in
  one pass each, a merge, the commit; `CMF_O1C_TOK=0` keeps the stages): Spark-X2.6-4B Turbo after a
  14 000-token prompt on an M4, 29.1 tok/s → 33.0, the same text.
- A dense q4tp layer's q, k and v projections, RoPE, the K/V append and the per-head output-gate dots go in one
  Metal dispatch, the gate applied inside the O projection (`CMF_METAL_QKVFUSE=0` keeps them apart).
- The wgpu batch graph takes the per-head output gate and exact GELU and copies a far field's query trace out of
  its per-layer-geometry arms, so a Spark-X2.6 turbo prompt rides it (16 000 tokens: 565 s → 117 s).
- A dense sliding-window stack's prompt goes through the wgpu batch graph with 512-row submits where the graph's
  whole-run attend is tiled (`CMF_DENSE_GRAPH_PREFILL=0` keeps the chunked host walk, `CMF_BATCH_K` the rows).
  The whole-run attend admits heads of 256 (Spark-X2.6) and takes a tile of 16 tokens against each 64-key block
  — a K/V row read once per tile instead of once per token (`gqa_attend_part_xt`, `CMF_ATTEND_XT=0` keeps the
  per-token kernel) — and on a card with cooperative matrices the tile runs on the matrix units with a group of
  blocks per workgroup and an online softmax (`gqa_attend_part_xc`, `CMF_ATTEND_XC=0` keeps the scalar tile).
  Spark-X2.6-4B q4tp on an RTX 2000 Ada over Vulkan, 16 000 tokens: 182 tok/s walked, 390 tok/s with the scalar
  tile, 582 with the matrix-unit tile, the same greedy text after 9 000 and 60 000 characters. A cooperative
  kernel's workgroup scalars are 16-byte `vec4<u32>`: a `u32` beside the tile arrays shifted every cooperative
  load and store by one element on NVIDIA (`tests/gpu_coop_probe.rs` keeps the probe that shows it).
- Where the cooperative GEMM is on (NVIDIA by default), a chunk of 128 rows or more runs its wide q4tp GEMMs
  through `zi_mm`, the 128×128×32 tensor-core tile of the image models: the weight dequantized once into an f16 plane, the chunk's
  activations cast to f16 under the device scale, the result scaled back at the store. 12.0 TFLOP/s on an RTX
  2000 Ada against 6.2 for the 64×64 in-kernel-dequant cooperative kernel (`CMF_BATCH_MM=coop`; `v2` its
  pipelined twin; `CMF_BATCH_COOP=0` the scalar tile GEMM at 3.1). Spark-X2.6-4B over Vulkan on that card: a
  4096-token prompt at 1020 tok/s (660 on the 64×64 kernel, 563 on the scalar tile), 16 000 tokens at 878
  (575), the same greedy text. Dequantizing into the plane and running the 64×64 f16 kernel stays opt-in
  (`CMF_BATCH_F16=1`; it lost to the in-kernel decoder). The 64×64 cooperative GEMMs walk their tiles in
  groups of eight batch tiles so a weight tile leaves VRAM once per group instead of once per batch tile.
  `tests/gpu_q4tp_mm_bench.rs` times every variant on the Spark shapes and holds each to the scalar GEMM's
  answer. The whole-run attend's partial buffers are allocated once per call instead of once per layer (36 ×
  65 MB in flight was an `Out of Memory` on a shared 16 GB card).
- The whole-run attend of a full-attention layer with heads of 256 reads its matrix-unit operands straight from
  f16 planes (`gqa_attend_part_xc2`): the chunk's queries and the cache's keys and values are cast once per
  layer, and each tile loads from storage without the staging copies and barriers of `gqa_attend_part_xc`
  (`CMF_ATTEND_XC2=0` keeps it). Spark-X2.6-4B q4tp over Vulkan on an RTX 2000 Ada: 4096 tokens 1012 → 1088
  tok/s, 16 000 tokens 871 → 901, 64 000 tokens 486 → 535, the same greedy text after 9 000 characters.
- A turbo file's far field is rebuilt with one thread per KV group (it was one group after another): Spark-X2.6-4B
  Turbo at 16 000 tokens, 6.5 s → 3.5 s of the prompt, 489 → 539 tok/s, the same greedy text after 60 000
  characters.
- x86-64 CPU prompts: the batched chunk attend runs on x86 too (an AVX2 micro-GEMM, `x86_gemm_rm`, and an AVX2
  softmax; a sliding window bounds the key range of the whole chunk; `CMF_CPU_ATTEND=0` keeps the per-position
  attend); a q4tp batch takes two weight rows against four columns with FMA (`CMF_Q4TP_FMA=0` keeps the vertical
  cell); the activation split and the FFN's activation combine (an exact GELU is one `erf` an element) run on the
  pool instead of the main thread; the activation panel is sized to half the core's L2; a plain dense stack with no
  GPU reads 128 rows a chunk instead of 48. Spark-X2.6-4B q4tp on 8 Zen 2 cores: a 1000-token prompt 16.7 → 31.6
  tok/s, 4000 tokens 11.9 → 30.1.
- x86-64 CPU decode: every vertical q4tp cell (the decode lanes, the fused gate/up lanes, the row-exact matmat
  cells) accumulates with FMA and takes the `8·Σx` term once per row through one shared function, so the matvec
  and the row-exact matmat still agree bit for bit; a grouped-query context of 512 rows or more attends split-K
  (KV group × 256 keys a job, each K and V row read once for all the group's heads, an online-softmax merge;
  `CMF_ATTEND_SPLITK=0` keeps one job a head).
- On native Metal the MTP drafts are on by default over a q4tp trunk, as on Vulkan (`CMF_GRAPH_SPEC=0` turns them
  off, `=1` asks for them over other trunks). The batched verify passed the exact-ID gate there: on a MacBook Air M4,
  Qwen3.8-27B Turbo and OrcaCyber-Nano-1.0 gave the same token ids with drafts and without on five prompts each,
  OrcaCyber at 9.0–14.6 tok/s against 6.1–6.3. (The default's eligibility asked for the wgpu token graph, which
  native Metal does not have; it now checks the block shape Metal's own draft step takes.)
- On a Mac the Neural Engine's surfaces (`CMF_ANE=1`: a layer's FFN and mixer weights in fp16, two sets, about
  1.5 GB on a 27B) go back once the prompt is read; decode never reads them, and beside a 14 GB weight map on a 24 GB
  MacBook Air they pushed weight pages out. OrcaCyber-Nano-1.0 after 16 000 tokens read with the Neural Engine, drafts
  on: decode 6.4 → 8.2 tok/s (page faults 3.6 M → 31 K, the same text); after 3 600 tokens 7.1–7.5 → 7.7.
  `CMF_ANE_KEEP=1` keeps them for a process that reads prompt after prompt.
- On Vulkan/DX12 with an NVIDIA card a q4tp prompt reads through the cooperative-matrix (tensor-core) GEMM by
  default (`CMF_BATCH_COOP=0` keeps the scalar tile; `=1` asks for it on other vendors), and a 128-row chunk takes
  the new `q4tp_mm_coop128_s` tile: eight subgroups over one weight tile, so each weight is unpacked once a chunk,
  one lane a row and eight k, with the activations read four floats a load (`CMF_COOP128=0` keeps the 64-row tile).
  OrcaCyber-Nano-1.0 q4tp (Qwen3.8-27B class) on an RTX 2000 Ada 16 GB, 2000-token prompt: 74.5 → 112 tok/s, the
  same greedy text; the 128-row tile's sums equal the 64-row kernel's bit for bit (test).

### Fixed
- On wgpu a dense model the batched graph declines read its prompt one position at a time (0.8.63): Spark-X2.6
  q4tp on an RTX 2000 Ada, 65 tok/s. It reads chunked on the host walk again (195 tok/s), as sliding-window
  stacks always do now.
- The speculation trial left the drafts after two empty rounds in a row and kept plain decode for 128 tokens. A good
  head meets such a pair now and then; at the start of a chat turn it sent the whole turn to plain decode
  (OrcaCyber-Nano-1.0 on an RTX 2000 Ada, the second of five turns: 13.3 tok/s against 23–26 with the drafts). The
  trial now needs three empty rounds, and a plain decision taken on fewer than five timed rounds is tried again after
  32 tokens. One-shot answers unchanged.
- `cortiq import-gguf` on a dense qwen35 GGUF with an MTP head (Qwen3.8-27B and its fine-tunes, e.g.
  OrcaCyber-Nano-1.0): llama.cpp counts the nextn block in `block_count`, and the importer made it a 65th trunk
  layer under the MoE arch name. The trunk is now `block_count − nextn_predict_layers`, the block lands under
  `model.mtp.*` with its 1+w norms undone like the trunk's, the header declares the head, and dense qwen35 is
  `qwen3_5`, as `cortiq convert` writes it.

## [0.8.63] — 2026-11-07

### Added
- CherryPit-1.2-2B (DRUPEs, a MiniCPM5-2B finetune) in CMF: `q8_2f`, a chat-calibrated GPTQ `q4tp` with the attention
  at eight bits, and a Turbo file with exact-row weights fitted for its 42 layers (`scripts/cherrypit/`). Cards
  `docs/hf/CherryPit-1.2-2B-cmf.md`, `docs/hf/CherryPit-1.2-2B-Turbo-cmf.md`.
- Minico-M1-1105 (Mincofficial, a fine-tune of LFM2.5-350M) in CMF:
  [three files](https://huggingface.co/infosave/Minico-M1-1105-cmf), `q8_2f`, `q4tp` and a turbo file with 248 rows
  kept exact (`scripts/minico/keep_minico.bin`, fitted with `scripts/dory/router/q27_feat.py`). MacBook Air M4,
  Metal: `q8_2f` 158 tok/s, `q4tp` 276; the turbo file after a 64 000-token prompt 106 tok/s against 38.6.
- `run --reasoning-effort LEVEL` and the server's `reasoning_effort` (or `chat_template_kwargs.reasoning_effort`)
  reach any chat template that reads `reasoning_effort`, as given. Before, only DeepSeek-V4.1 and MiniMax M3 took
  it. Minico-M1's dial is `off`, `low`, `medium`, `high`, `max`.
- `cortiq serve` returns LFM2's pythonic tool calls, `<|tool_call_start|>[name(k='v')]<|tool_call_end|>`, as
  `message.tool_calls`, streamed or not. Before, they came back as text.

### Changed
- On native Metal a pure-attention model (Llama, MiniCPM5 and the like) reads its prompt through the batched rows
  graph, as the GDN hybrids already did, instead of the host walk: CherryPit-1.2-2B on a MacBook Air M4, an
  8 192-token prompt in 31 s instead of 58 s (q4tp; q8_2f 34 s instead of 55), 2 048 tokens in 4.5 s instead of
  6.0 (q8_2f 5.5 s instead of 9.2); WikiText-2 ppl through the graph equal to the host's to three decimals.
  `CMF_METAL_PREFILL=0` keeps the host walk.
- On Vulkan/DX12 a fully resident pure-attention model reads its prompt through the batched graph, as MoE and GDN
  models already did, instead of the chunked host walk that paid a submit, a wait and a readback per projection
  and per attend. CherryPit-1.2-2B on an RTX 5090: 2 048 tokens in 1.2 s instead of 10.9 (q8_2f; q4tp 1.0 s
  instead of 10.5), 8 192 in 7.2 s instead of 49.6, and decode at that depth 68 → 91 tok/s; the same greedy text
  and WikiText-2 ppl. `CMF_DENSE_GRAPH_PREFILL=0` keeps the chunked walk.
- Decode attention on Vulkan/DX12 is a flash-decoding kernel (`gpu_wgpu/attend_fd.rs`) from 16 cached positions on: a
  workgroup of eight 32-lane subgroups takes a chunk of the KV group, a subgroup reads each K and V row whole and
  coalesced, scores every query head of the group with one `subgroupAdd` and keeps the online softmax in registers;
  the subgroups meet in workgroup memory and `gqa_attend_merge` joins the chunks as before. The old split kernel gave
  a model with two KV heads 32 workgroups at 4 096 positions and walked 256 V rows in a row. CherryPit-1.2-2B on an
  RTX 5090, decode tok/s old → new: q4tp 110 → 182 at 512 positions, 113 → 164 at 2 048, 106 → 147 at 4 096,
  92 → 117 at 8 192, 72 → 90 at 32 000; q8_2f 103 → 163, 102 → 142, 98 → 143, 91 → 110; chat answers 110 → 136–164
  (q4tp) and 101 → 135–150 (q8_2f) with the same greedy text. Needs 32-lane subgroups and heads of 64, 128 or 256;
  `CMF_ATTEND_FD=0` keeps the old kernels.
- A sealed (far-field) layer decodes on Vulkan/DX12 in two dispatches instead of the seven `o1_stages`
  (`gpu_wgpu/o1_fd.rs`): the near rows (sinks, then the ring of the window and the exact rows) through the same
  flash-decoding pass, then one workgroup a query head scores its landmarks, builds the far part as `o1s_far` does and
  writes (Σ near + Σ far) / (Σ near weights + far mass). CherryPit-1.2-2B Turbo on an RTX 5090, decode past the seal:
  56 → 108 tok/s at 16 000 tokens, 67 → 153 at 32 000. `CMF_O1_FD=0` keeps the stages.

### Fixed
- `cortiq serve` with `"enable_thinking": false` replaced a system prompt the chat template writes itself when the
  conversation has none: the direct-answer directive went in as the system message, so CherryPit-1.2-2B lost its
  identity prompt and answered "Who are you?" as "a MiniCPM series model". The directive is now left out for such
  templates (`Tokenizer::template_has_default_system`); `cortiq run --no-think` was not affected.
- The f32 GEMM on the CPU (f16/bf16 files, `force_f32` tensors) ran on one core whenever the chunk was shorter than 256
  positions, which every prefill chunk on a Mac is: it now splits the output rows across the pool, bit-identical. The
  f16 CherryPit-1.2-2B scores WikiText-2 (12 × 512 tokens) on an M4 at 785 % CPU instead of 100 %.
- `cortiq convert` on LFM2 configs written by Transformers 5, which state the tied head as `tie_embedding`: the file
  did not load ("Tensor not found: lm_head.weight").
- A turbo file kept no row exact where the prompt is read on the host (LFM2 on Metal, whose short convolutions the
  rows graph does not take). Each attention layer sealed itself at the end of the chunk that reached the boundary,
  before the pipeline chose the rows. And the rows past the first seal went into the far field unchosen: without
  the device route the host now keeps the prompt exact up to its last 512 rows and chooses among all of them, as the
  archive does on a card. Facts planted in 100 000 characters, Minico turbo: 4 of 8, the standard file 3 of 8, the
  far field without exact rows 0 of 8.

## [0.8.62] — 2026-11-07

### Added
- Qwen3.8-Flash-Next (`qwen4_exp`) on wgpu: an O(1) far field for the 12 attention layers, after the Dory pattern
  (`crates/cortiq-engine/src/qwen4_o1.rs`). A sequence runs exact up to the seal; there the layers' keys, values
  and a strided trace of their queries come to the host, `nystrom` builds a sink + window + landmark state per KV
  head, the states go up as the layers' O(1) states and the exact caches leave the card. Later frames pack their
  rows dense (`q4t_o1_pack`), run the engine's `o1_batch` kernels in place of the indexer and the sparse attention
  and pass through the sigmoid output gate (`q4t_o1_gate`); a verify window attends without committing and the host
  commits the accepted rows. The GDN layers and the experts do not change. Switched on by the far-turbo header
  (`cortiq far-turbo`, whose `--exact-weights` are now optional: without them no row is kept exact) or by
  `CMF_QWEN_O1=m,w,sink,seal`; `CMF_QWEN_O1=off` keeps a turbo file exact. RTX 5090, the q2tp-v2 file, a
  6 045-token prompt sealed at 4 096 rows: first token 113 → 105 s, decode 26.5 → 29.3 tok/s with the MTP head;
  WikiText-2 over 8 192 tokens: ppl 2.241 exact, 2.323 sealed at 4 096. On this model the far field is not a speed
  device: its attention is 12 layers × 2 KV heads × 256, exact attention over 16 000 rows is cheap, and
  `cortiq bench --core` exact against sealed at 8 192 reads 59.6 / 54.6 / 37.7 against 62.3 / 44.6 / 25.8 tok/s of
  decode at 1 000 / 4 000 / 16 000 rows, the first token at 16 000 94 against 127 s. The published Flash-Next files
  stay exact; the far field is there for the attention state that stops growing.
- Hot neurons in the routed experts of a MoE model. `cortiq hot-probe --experts MODEL TEXT STAT` records Σ(w·act)²
  per layer, expert and neuron on the host path; `cortiq hot-bake --experts COLD HF_SRC STAT OUT --frac f` zeroes
  the busiest neurons' gate and up rows in place in the q2tp/q4tp experts (rung 0, nibble 8) and writes one q8_2f
  tube per expert (`mlp.experts.{e}.{gate,up,down}_proj.tube1.weight`) from the bf16 checkpoint, read one layer at
  a time from a directory or the Hub; the shared expert, the experts' layout and the expert cache do not change.
  The host MoE paths add the tubes after the triple; the device keeps them resident in three banks per layer and two
  token-wide kernels (`q4t_tube_gu`, `q4t_tube_dn`) add every winner's tube to the frame's MoE output.
  `--pick top|err|random` ranks by the statistic, by the statistic times the row's two-bit error, or at random
  (the control); the tube's down columns are the cold file's own (GPTQ-compensated) unless `--bf16-down`.
  Measured on Flash-Next q2tp-v2 (GPTQ-calibrated): the busiest 5 % of every expert (32 of 640 neurons, 29–31 %
  of the energy over 8 192 tokens of code and text) move the code ppl only 4.438 → 4.425 for +6.7 GB — on a
  Hessian-calibrated two-bit file the hot rows are already the best-rendered ones.
- The grain the model routes at, whole at eight bits. `hot-bake --shared-q8` writes the shared expert as one q8_2f
  tube (`mlp.shared_expert.{gate,up,down}_proj.tube1.weight`) beside its own triple, whose gate and up rows go to
  zero, so the device arena keeps the triple's shape in its pinned slot and runs the tube with the route's σ
  (steps 722/723); `--whole-experts N` does the same for the N busiest experts of every layer (ranked by their
  summed statistic; `--pick random` is the control), the other experts untouched — the device packs a layer's
  tubes and a slot table sends the kernels to the right entry; the host paths add every tube after the triple.
  Flash-Next q2tp-v2: the shared expert alone 4.438 → 4.241 (+0.3 GB); with the 28 busiest of 512 experts a layer
  (43 % of the layers' Σ(w·act)²) 4.167 at 83.81 GB (+9 %), 83 % of the way to the 97 GB q4tp file (4.111); the 28
  experts alone 4.327, 28 random experts 4.388; WikiText-2 12 × 512: 6.062 → 5.782. The tube banks stay resident
  and are refused when the VRAM budget cannot hold them with 2 GB to spare; on the 32 GB card they come out of the
  expert cache (23.4 → 17.1 GB), and the hot file decodes at 27.8 / 29.9 tok/s against the 2-bit file's 59.6 / 54.6
  at 1 000 / 4 000 rows. [Qwen3.8-Flash-Next hot](https://huggingface.co/infosave/Qwen3.8-Flash-Next-hot-cmf) is
  the file; an older cortiq runs it without the tubes.

### Fixed
- The per-op GPU MoE block (`moe_ffn_gpu`, the path a model takes when its device graph is off) dropped the experts'
  tubes (`hot-bake --experts`) silently; it adds them after the block now, as the CPU paths do.
- `--no-think` closes the think block after a ChatML `<|im_start|>assistant` line as well (Ripple-65B's template
  takes no `enable_thinking`): the model answered after 14 000 tokens of thinking in 0.8.60.

## [0.8.61] — 2026-11-07

### Fixed
- The 0.8.60 binaries for Windows and Android did not build: the Vulkan SM-count query added in 0.8.60 (the grid cap
  of the NVIDIA decode kernels) imported `ash`, which the engine depends on under Linux alone. The query is now Linux
  only; Windows and Android keep the default grid cap. The crates of 0.8.60 are unaffected.

## [0.8.60] — 2026-11-07

### Added
- Ripple-65B Preview (ricursiveAI) runs on the engine: gated attention, a value residual from the first layer, sandwich
  norms, a clamp on the SwiGLU (`ffn_clamp` in the arch), 16 full and 64 sliding layers over a vocabulary of 100 352.
  `cortiq convert` reads the checkpoint; the turbo header (`cortiq far-turbo`) takes the file with 248 rows kept
  exact (`scripts/ripple/keep_ripple.bin`), and `cortiq hotmix` keeps the busiest 5 % of each layer's FFN neurons and
  the K and V projections at eight bits in a two-bit file. [The three files](https://huggingface.co/infosave/Ripple-65B-Preview-cmf)
  on an NVIDIA A40 (46 GB), q4tp turbo, 4 000 to 64 000 tokens: 12.0 to 11.8 tok/s at 35.3 to 36.6 GB; perplexity
  against the BF16 checkpoint's 6.940: q8_2f 6.974, q4tp 7.089, q2tp 7.432.
- A DFlash 2 sidecar for it (`cortiq convert --model DIR --output MODEL.cmf --dflash-sidecar --quant q4tp`), and the
  drafter's block as one device submission on wgpu (`gpu_wgpu/dflash_dev.rs`: norms, kernel projections, grouped
  convolutions, the int8 projections, a block attention over the context rows kept on the card, the head over the
  draft rows). A round of four drafts costs 85 ms against 32 for a plain token on an RTX PRO 6000 (the block 8 ms,
  the drafter's context 5, the verify of five rows 70; the host block took 87). Ripple-65B q4tp, 400 tokens of code:
  30.2 → 46.6 tok/s with `CMF_DFLASH=1` (84 % of the drafts kept); prose keeps a third and the pay-off monitor rests,
  30.5 → 28.8. The block runs its first eight rows (`CMF_DFLASH_DEV_ROWS=16` for the trained block: the same drafts
  at twice the price); `CMF_DFLASH_DEV=0` keeps the host block, `CMF_DFLASH_DEV_CHECK=1` runs both and compares,
  `CMF_DFLASH_DEV_TS=1` (with `CMF_GPU_TS=1`) prints the block's stages, `CMF_DFLASH_DEV_MM=coop|r` the GEMMs that
  measured slower. The pay-off monitor no longer samples a sequence's first round (it reads the prompt into the
  drafter), weighs a round at a tenth, and picks at most five drafts on its own (the verify of eight rows costs 108 ms
  against 70 for five). The text was the plain run's in every run but one: the int8 verify resolved a near-tie the
  other way at token 252 of a 384-token prose answer under a pinned depth of four; `CMF_VERIFY_I8=0` keeps the stream
  bit-exact at 29 tok/s on code. Off unless `CMF_DFLASH=1`.
- wgpu, q8_2f: a prompt chunk of 4 096 rows or more goes through the cooperative-matrix GEMM with an eight-bit tile
  loader (`q82_mm_coop_s`), f16 operands and f32 sums, the activation scale from the device. Ripple-65B q8_2f on an
  RTX PRO 6000, a 4 000-token prompt: 43 → 156 tok/s, perplexity 6.973 → 6.974. `CMF_Q82_COOP=0` keeps the scalar GEMM.
- wgpu, q8_2f decode: `q8_2f_matvec4k` splits a row block's columns across the workgroup's four sub-blocks and loads
  the activations once for four rows (down 177 → 163 µs a layer on the 65B). `CMF_Q82_MV4K=0` keeps the old kernel,
  `CMF_Q82_MV16=1` a sixteen-row one that measured worse.
- The card's own timestamps on the token graph: `CMF_GRAPH_TS_ALL=1` stamps every stage of every layer
  (`CMF_GPU_TS=2`), `CMF_GRAPH_DEVICE_SPAN=1` the whole token with two stamps, `CMF_GRAPH_PROF=1` the host's part.

### Changed
- wgpu decode on NVIDIA, all bit-exact against the previous build: the attention's key loop unrolled by eight and the
  value loop by four (49 → 29 µs a layer), the output projection through the warp-per-row kernel (37 → 31), rope and
  the K/V write fused on gated layers, the sandwich norms with shuffle trees and a second phase in waves of eight
  (30 + 25 → 26 + 17), the narrow-matrix grid capped at four workgroups a multiprocessor (the count read from
  `VK_NV_shader_sm_builtins`), the value-residual blend as one kernel, and a short first piece of the pipelined
  submission (`CMF_GRAPH_FIRST`). Ripple-65B q4tp on an RTX PRO 6000 at 4 000 tokens: 23.4 → 29.8 tok/s; q8_2f
  16.2 → 18.3; q2tp 27.8. Variants that measured worse stay as knobs with their numbers beside them: `CMF_MV_SPLIT`,
  `CMF_MV_SG_W`, `CMF_MV_SG_THIN=1`, `CMF_MV_SG_KS=1`.

## [0.8.59] — 2026-11-06

### Added
- A Mac's Neural Engine for a prompt's chunks, off by default (`CMF_ANE=1`): it takes every layer's FFN, a GDN mixer's
  `z` projection and an attention layer's `q`, the GPU takes the rest of the mixer, and the CPU decodes the next layer's
  weights for it. A chunk of 512 rows goes in two halves a layer apart. Qwen3.8-27B Turbo on a MacBook Air M4, first
  token at 3 600 tokens: 73.9 → 28.3 s, the same text; at 10 000 tokens with `--o1-spill` 217.6 → 113.5 s with a peak
  footprint of 3.4 GB. Against the GPU's numbers `z` and `q` differ by 4e-4 and an FFN by 1.4 %. `CMF_ANE_MIX=ffn|z|all`
  moves the split, `,int8` stages the mixer's weights as int8.
- With it, the model file is read ahead in blocks while the first chunk runs, and the weight arena is cut at tensors,
  so a command prepares what it reads: a cold file's first token 35.3 → 33.6 s. `CMF_METAL_PREFETCH`, `CMF_METAL_WINDOWS`
- `CMF_ANE_TRACE=1` prints every wait, ANE call and GPU command of a prompt on one clock, `CMF_VERIFY_CUT=1` runs each
  stage of the rows graph as its own command, `CMF_ANE_CHECK=1` prints how far the ANE's numbers are from the GPU's.
- Native Metal, drafts over q4tp weights (`CMF_GRAPH_SPEC=1`): a verify of two or three rows runs on a batched matvec
  (`q4tp_matvec_b2`, `_b3`) at 95.7 and 82.4 GB/s, where the narrow GEMM reads 60 to 67 at any batch, and its logits
  equal the plain path's to four decimal places. `CMF_METAL_MVS=0` for the GEMM.
- There the draft depth follows how often each draft of the chain holds, in place of a fixed seven, and where the
  answer repeats a stretch of the prompt or of itself the tokens that followed it continue the chain up to seven
  drafts. `CMF_GRAPH_SPEC_K=n` pins the depth, `CMF_SPEC_LOOKUP=0` turns the lookup off.
- Qwen3.8-27B Turbo on a MacBook Air M4, greedy, 6.4 tok/s without drafts, the same text with them: an essay 10.1,
  an explanation in Russian 10.7, a Rust function with tests 12.1, quotes from the prompt 15.0, an edit of the
  prompt's code 20.5 tok/s; after a prompt of 3 600 tokens 6.0 → 8.3. Seven drafts gave the essay 6.2.
- `CMF_METAL_CMD_TIMES=1` with `CMF_METAL_GPUPROF=1` prints a token-graph command's time in the kernel and on the GPU
  and what Metal holds for the process; the `batch_kernel_lab` test times a batched q4tp matvec from an MSL file
  against the engine's kernels on a model's own weights (`scripts/dory/q27_batch_lab.sh`).
- `cortiq mtp-heal` measures and trains a draft as the rounds use it. `--data A.tdata@TOKENS,B.tdata` takes several
  sets and packs their records into windows; `--trunk-cache DIR` keeps the trunk's pass on disk for the next run;
  `--stride N` starts a chain every N rows and lays its steps out as a round reads them; `--hard F` puts F of a
  target row's mass on the trunk's own token; `--codec` and `--also-output CODEC=PATH` write the trained block as
  q4tp, q8_2f or f16 from one training; `--epochs 0` measures, and with a codec re-encodes, with no training.
  It prints the share of held-out rows each chain step holds, per data set, the drafts a round keeps
  (h1 + h1·h2 + …), and with a stride longer than the chain the same for rounds taken in order, each starting
  after what the one before kept. The checkpoint written is the one that keeps the most drafts a round.
- `mtp-heal --dump DIR` writes the chain's output rows and top-4 per step with the tensors a draft reads, and
  `--taps DIR=L,L,…` the trunk's rows after the named layers, for draft models built outside the engine
  (`scripts/dory/q27_ext_draft.py` runs DFlash 2 and DSpark on them, `q27_res_head.py`, `q27_res_train.py` and
  `q27_res_gate.py` the resonance drafts).
- `CMF_GRAPH_SPEC_PIN=1` keeps speculative rounds on whatever they cost, so a count of how a draft holds includes
  the stretches the trial would decode plain (`scripts/dory/q27_spec_hold.sh`).
- A DFlash drafter beside a model, off by default (`CMF_DFLASH=1`): `cortiq convert --model DIR --output MODEL.cmf
  --dflash-sidecar` writes a published drafter (Qwen3.8-27B-DFlash2: five layers over five of the trunk's rows) as
  `MODEL.dflash.cmf`, and a plain greedy round on native Metal can take its seven drafts from one block in place of
  the MTP chain. Which drafter a round goes to is read off the trunk's row at the tip by a router fitted from logged
  rounds (`cortiq dflash-route-fit`, two rank-16 subspaces of such rows), and text copied from the prompt stays with
  the chain and its lookup. Qwen3.8-27B Turbo on a MacBook Air M4, the same text: a Rust function with tests
  11.7 → 13.3 tok/s, an essay 9.6 → 9.9, the others within the run's spread. `cortiq dflash-check` runs the block
  against the published drafter's numbers; `CMF_DFLASH_PICK=dflash|mtp` pins a drafter. On wgpu the chain keeps the
  rounds unless the block is pinned: RTX 2000 Ada, 141 ms a block against the chain's 11 ms of drafts.

### Changed
- Metal: attention over a prompt chunk's rows is three GEMMs per KV group in place of a loop over rows, and a GDN
  mixer's a and b projections are one dispatch. Qwen3.8-27B on the M4's GPU alone, 3 600 tokens: 87.0 → 73.9 s.
  `CMF_ATTN_GEMM=0` for the loop.
- wgpu: the MTP chain's draft depth follows what a round of each depth costs on the card, timed as the rounds run,
  in place of the share of drafts kept alone, and a plain token's time from a speculation trial is kept for the
  process's next requests. Qwen3.8-27B Turbo on an RTX 2000 Ada 16 GB, five chat turns of 200 tokens in one
  process, turns two to five: 26.5 → 29.8 tok/s; a first answer +2 %. On an RTX 5090: 68.3 → 72.8 and +2.7 %.
  `CMF_GRAPH_SPEC_K=n` pins the depth as before.
- Dory's turbo file keeps its ceiling while a long prompt is read. Past the first seal at 8192 rows a chunk's rows leave
  the device as the chunk ends, on Vulkan and Metal, and the far field is built anew from them before the prompt's last rows.
  `--o1-spill DIR` (`CMF_O1_SPILL`) keeps them in files, on the CPU too. RTX 5090 at 64 000 tokens: peak on the card 10.8 → 3.76 GB,
  host RAM 1.7 GB and 9.6 GB of disk with files, at the same speed. Metal reads a sealed prompt in chunks with `o1c`, and its seal for a
  file with exact rows moves from 32768 rows to 8192. On the CPU a sealed prompt keeps one row's queries in 8.

### Fixed
- Metal: the draft chain's input stage, the embedding and the input projection, is a command of its own. Joined with
  the draft block, which lies at the other end of a 13.6 GB weight buffer, the command waited 150 to 170 ms in the
  driver for 9 ms of work in the first rounds of an answer: a round of two drafts on Qwen3.8-27B 362 → 204 ms.
  `CMF_MTP_CHAIN_JOIN=1` joins them.

## [0.8.58] — 2026-11-05

### Added
- `cortiq far-turbo`: a file with the same weights that takes a far field on long prompts, with exact rows,
  and stays exact on short ones. On Qwen3.8-27B, RTX 5090, at 64 000 tokens: device memory 22.8 → 15.7 GB, first
  token 316 → 177 s, decode 51 → 92 tok/s, facts in 100 000 characters 12 of 12. It seals at 8192 rows, or at 4096
  where the card's budget has no room: 15.0 GB with the budget of a 16 GB card. `CMF_O1_PREFIX_MAX`
- A fixed ceiling for a long prompt: rows past the first seal leave the card as they are read, and the far field
  is built from them one layer at a time. `--o1-spill DIR` (`CMF_O1_SPILL`) keeps them in files: at 64 000 tokens
  3.0 GB of RAM and 18.7 GB of disk against 13.2 GB of RAM, at the same speed on a fast SSD.
- Draft tokens over a far field: a verify attends without moving it, and `o1_spec_commit` moves it over the
  accepted rows only. Greedy text is the same with drafts and without. `CMF_O1_SPEC=0`
- The far field's attention in short threads on Vulkan, for a sealed token (`o1s_*`: 31.5 → 56 tok/s) and for a chunk
  of rows (`o1c_*`: a verify of five rows 57 → 41 ms, a sealed prompt about 230 → 360 tok/s). `CMF_O1_STAGES=0`
- The far field for a chunk of rows on Metal (`gpu_metal/o1c.rs`), near window up to 2052 keys: a token, a verify and a
  prompt chunk take the same kernels, and the prompt's rows go the same way. MacBook Air M4 at 16 000 tokens: 6.3 GB beside
  the mapped weights. An M4 decodes the 27B at about 5 tok/s at any length, so there the gain is memory.
- `cortiq run --prompt-file`, for a prompt longer than a command line holds.

### Changed
- Vulkan: the allocator shares blocks of 16 MiB among small buffers, down from up to 64 MiB, where a 40 MiB tensor
  took a block of its own. Qwen3.8-27B: 12.6 GB of weights held 16.6 GB of the card, now 13 GB, at the same speed.
  `CMF_WGPU_BLOCK_MB`

## [0.8.57] — 2026-11-05

### Added
- Nemotron-Labs Dory 1.0 4B (`dory`), NVIDIA's looped normalized transformer: conversion, the host
  stack, a resident graph on Vulkan and on Metal, `q8_2f` and `q4tp` with GPTQ. `--loops N|auto`,
  `--kv-cache per_loop|last_loop`, `--full-window`, tool calls and reasoning in `serve`. Greedy text on
  the raw prompt is identical to the f32 reference, which matches vLLM on 64 of 64 tokens.
- `cortiq dory-turbo`: the same weights under a header that switches on a last-loop cache, a resonance
  router, a far field on the full layers, one pass over a prompt and exact rows. The router decides one
  pass or two from the state after the first one, with two PCA subspaces and no read-out. NVIDIA L4:
  49.6 → 60.7 tok/s on real prompts, 14.1 → 54.0 at 32 000 tokens of context, 53.0 at 64 000, device KV
  4.3 → 0.5 GB. MacBook Air M4: 25.7 → 32.9 and 14.8 → 29.3 at 16 000.
- Exact rows for a far field: the rows it would lose stay exact, chosen by a linear fit over ranks of
  key residuals and value norms, with no word lists, and the far field is built anew without them
  before a prompt's last rows. Facts in 100 000 characters: 8 of 8, against 1 of 8 without the order. `CMF_DORY_EXACT`, `CMF_DORY_EXACT_LOG`, `dory.exact.weights`.
- The far field's attention in short threads on Vulkan and Metal (`dory_os` … `dory_ogate`): a sealed
  token 25.0 → 35.7 tok/s on L4 at the same perplexity.
- `cortiq phi`: the frozen signal of a prompt per line.

## [0.8.56] — 2026-11-04

### Fixed
- C ABI: a chat turn on a file with lookup records now goes through the file's own router,
  the same engine calls as `cortiq serve`. `cortiq_chat` and `cortiq_chat_messages` went
  straight to the pipeline, so on a phone Embryo-56M's small network answered a question its
  `herbs` record holds, and made up the answer. A hit is the record's text word for word,
  delivered through the callback as one piece with nothing generated (the call returns 0),
  the `dontknow` topology refuses, and the earlier user turns of `cortiq_chat_messages` feed
  the follow-up decision. φ runs on a separate backbone pipeline, so the chat's KV prefix
  survives. Files without lookup records, `cortiq_complete` and generates over a peer are
  unchanged.
- C ABI: `cortiq_load` starts from the file's sampling recommendation, as `run` and `serve`
  do, and `cortiq_chat_messages` honours `sampling.history_turns`. Embryo's free chat on a
  phone ran without `loop_stop` and with the whole history in front of the network.

### Added
- `cortiq_last_route(handle)`: the decision of the last generate as JSON, the object
  `cortiq serve` returns as `x_cortiq_route`. `target` names the record and `lookup_hit` says
  the answer came from it.

## [0.8.55] — 2026-11-04

### Added
- Kandinsky S2V 1.0 Pro-distill (`kandinsky_s2v`): reference frame + speech track → avatar
  video. `cortiq s2v-pack` writes one .cmf from the Diffusers layout; `cortiq s2v` runs it;
  `cortiq s2v-check` compares each stage with reference dumps (`scripts/s2v/oracle.py`).
  The 21B DiT with FramePack memory and frame-aligned speech attention (`s2v.rs`), the
  Qwen2.5-Omni Thinker's text model and audio tower plus CLIP (`s2v_enc.rs`), the pi-Flow
  sampler and the chunk loop (`s2vgen.rs`), the HunyuanVideo causal VAE with its temporal
  tiling (`s2v_vae.rs`). The default prompt's conditions are stored in the file.
- wgpu: the whole denoiser step on the card (`gpu_wgpu/s2v.rs`). The container's quantized
  bytes stay resident and one block's f16 planes are expanded right before it runs, because
  21B parameters as planes are 42 GB. `zi_mm` takes a GELU epilogue, and 3×3×3 causal
  convs with the upsample or stride folded into the gather for the resident VAE
  (`gpu_wgpu/s2v_vae.rs`), which runs tensors past a storage binding in slabs of frames.
  An L40S takes 19.7 s a step at 512² (36736 tokens) against 19.5 s for Diffusers bf16,
  5.6 minutes for 5 s of video at 16.2 GB of VRAM. The final latents of q4tp have a
  cosine of 0.9996 with the reference on the same noise.
- Metal: the whole step on Apple GPUs (`gpu_metal/s2v.rs`). Weights stay in the file
  mapping with one transient view per block, because the driver counts a view's whole
  length against its working-set limit and two windows over the 24 GB file rewired at
  every switch. Visual self-attention has its own kernel (`s2v_flash`): f32 weights and
  one scale per query sampled from 16 key blocks, 1.8× the rate of `qi_flash`. A MacBook
  Air M4 takes 955–1047 s a step at 512², 4.45 hours for 5 s of video at 14.6 GB of
  unified memory, with a cosine of 0.9995 against the reference.

### Changed

- Embryo trainer on Vulkan: a 340M step at B8 T1024 goes from 1340 to 1003 ms on an RTX PRO 6000. Routing takes its residual from GEMM products instead of a long per-row reduction, the DLG dots run in their own pass, and the GEMM tile thresholds follow the chip. `CMF_VULKAN_OP_TS=1` now covers a whole step.

### Performance

- Tokenizing long chat-format text no longer takes quadratic time. `encode` searched the rest of the text for every added token at every match, so a text with tens of thousands of special tokens spent almost all its time there: `nvg-train` took 31 minutes to prepare about 22 MB of mixed text on the Qwen3.8-27B tokenizer, and takes 10 seconds now. Each token's next position is kept, and a token that never occurs is searched once. The output is unchanged.

## [0.8.54] — 2026-11-02

### Added
- Unlimited-OCR-2 (`unlimited-ocr`, `uocr.rs`): multi-page document parsing. The
  DeepEncoder (SAM ViT-B feeding CLIP-L), the MoE decoder and its DASH attention:
  a per-layer router scores 32-token blocks through a learned summary, restricts
  them to the query's page, takes entmax-1.5 over the best 16 and reads the best
  12 with a centered log-prior bias plus the last 128 tokens, at most 512 rows
  per query. Two-axis `page2d` rotary, the page-count guard, Pillow's fixed-point
  bicubic. On wgpu the router and attend ride the token graph and a 64-row batch
  graph chunk (`gpu_wgpu/uocr.rs`), SAM and CLIP stay resident (`vit::sam_encode`).
  An RTX PRO 4500 decodes at 320 tok/s against 20 in Transformers float32 and holds
  it over 24 pages; a tiled page's encoder takes 0.84 s. `q8_2f` matches float32
  on the first 300 greedy tokens of a page.
- MiniCPM-OCR-1.0 (`minicpm_ocr`, `minicpm_ocr.rs`): the SigLIP tower with nearest
  position buckets, the 2×2 merger, the slicing image processor and its prompt
  layout, on the resident ViT kernels. 254–267 tok/s against 35 in Transformers
  float32; `q8_2f` matches float32 on 300 greedy tokens of a page.
- `cortiq run --image` and `/v1/chat/completions` image parts for both models.
- Native Metal for both models. `gpu_metal/vit.rs` keeps a vision tower resident
  (SigLIP, CLIP-L, SAM's windows, global blocks and neck) on the encoders' GEMMs;
  `gpu_metal/uocr.rs` is the DASH router and attend on the token graph and the
  chunk prefill. On a 10-core M4, Unlimited-OCR decodes at 95–112 tok/s against 71
  on its CPU, a tiled page's encoder takes 3.5 s against 20 s, its prompt 1.4 s
  against 12.6 s; MiniCPM-OCR decodes at 73–102 tok/s with 0.5 s a view against 1.2 s.

### Changed
- A MoE shared expert wider than its routed bank rides the batch graph, and in
  q8_2f the token graph too; on Metal the token graph and the chunk prefill too.
- Metal's rows graph takes a q8_2f prompt chunk through the f32-tile GEMM instead
  of a matvec per position (MiniCPM-OCR q8_2f, 2511 rows: 19.4 s to 2.5 s).

### Fixed
- `vision_gemm_nt` on Metal refuses a k off the kernel's grid of 32. SigLIP's
  588-wide patch embedding read past each row, last row into unwritten memory.
- The decision server installs its signal listeners before it binds the port: a
  SIGTERM right after the first response could kill it without the ledger flush.

## [0.8.53] — 2026-11-02

### Added
- Embryo-56M runs as a chat model with its records: `router.phi.pool = key_span`
  (the reconstruction router measures φ over the tokens of the name the question
  is about plus the rest of the message), follow-up topologies of its own
  (`cortiq route-fit-followup`), a keyless record that refuses a factual question
  the file cannot answer (`lookup-build --keyless`, `cortiq route-fit-keyless`),
  `cortiq tail-trim` for the header copies that fits leave behind, and a serve
  warm-up. Build recipe and gates: `docs/EMBRYO_CHAT.md`, `scripts/embryo/`.
- The trainer exports q8_2f (`export --dtype q8_2f`), writes the served weights
  back as a checkpoint (`served-ckpt`), and `phi-pool --whole-message` makes the
  φ of follow-ups and of the keyless record.

### Changed
- Wide resident path for Embryo files on wgpu, f16 and q8_2f matrices in the
  form they have in the file. q8_2f on an Apple M4: 650 tok/s, 535 after a
  2000-token prompt, prefill 820. On an RTX 2000 Ada: 925 tok/s, 796, prefill
  1230. The f32 path gave 290 tok/s on the same M4. Logits stay within 4e-5 of
  the CPU, past the window too.
- An Embryo file keeps float activations on the CPU, next to Flint: its router is
  fitted on the exact φ, which the 8-bit activations move by 4e-3. `CMF_SDOT=1`
  turns them back on.
- The per-token confidence of the sampler no longer runs `exp` over the whole
  vocabulary: 130 µs a token at 32k entries, on every model.

### Fixed
- `cortiq-embryo` builds without a GPU feature on Linux and with `vulkan`.

## [0.8.52] — 2026-11-01

### Changed
- Block-diffusion models decode causally by default (`CMF_CLOVER_MODE=ar`):
  Clover-35B-A3B-Preview `q4tp-v2` on an RTX 5090 goes from 26 to 120 tok/s on
  prose and from 80–95 to 121 on code, a 16 GB budget from 5.6–14 to 53, the
  CPU from 0.7–1.3 to 11–14, with the release's response-only penalties, the
  stop and `</think>` ramps and cross-turn KV reuse. On an Apple M4 (24 GB)
  the prompt runs on the Metal executor (~170 tok/s against 57) and the rows
  on the CPU: 13–18 tok/s against 3.2 on prose and 6.5–9 on code.
  `CMF_CLOVER_MODE=denoise` keeps the release's LowConfidence generation.

### Added
- Self-speculative decoding for block-diffusion models on the wgpu graph
  (`CMF_CLOVER_MODE=draft`, the vendor's `draft-self`): a preview proposes a
  block, the causal path verifies it and the state rewinds to the accepted
  prefix; `CMF_CLOVER_DRAFT`, `CMF_CLOVER_ACCEPT`, `CMF_CLOVER_ACCEPT_RATIO`,
  `CMF_CLOVER_ACCEPT_DELTA`.

## [0.8.51] — 2026-10-31

### Added
- SenseNova-Loop-9B-Preview (`sensenova_loop`, `sensenova.rs`): the loop plan
  from the release config (layers 4–27 run twice, each pass with its own KV
  and GDN state, 56 layer executions from 32 layers), mHC with two residual
  streams inside the loop (sigmoid pre/post gates, a 20-step log-space
  Sinkhorn mix, float32 routers), interleaved MRoPE for image positions and
  the Qwen3-VL-style vision tower (`qwen3vis`, 5-D patch embedding). mHC runs
  in the wgpu token and batch graphs (`gpu_wgpu/mhc.rs`) and in the Metal
  token graph (`gpu_metal/mhc.rs`); MRoPE angle tables ride the wgpu batch
  graph. Greedy text and an image description match Transformers float32
  (q8_2f).
- Mage-VL-Cowork (`llava_onevision2`, `onevision2.rs`): the OneVision vision
  encoder (3-axis RoPE, LayerNorm with bias, exact GELU, the patch merger)
  over Qwen2-VL-processed screenshots, on Qwen3-4B. The encoder runs resident
  on wgpu (`gpu_wgpu/vit.rs`: LayerNorm, GEMMs, RoPE and attention in one
  submission per image) and on Metal through `gpu::vision_gemm_nt`; tower rows
  match Transformers float32 (cosine 1.000000 on the CPU). `cortiq run
  --image` and `/v1/chat/completions` image parts for both models.
- Primal VAE (`primal_vae.rs`, `cortiq vae --mode encode|decode|roundtrip`):
  the conv U-Net from its tensor shapes, executed as one device plan on wgpu
  and Metal (`gpu_wgpu/primal_vae.rs`, `gpu_metal/primal_vae.rs`) or on the
  host; `cortiq convert` packs the checkpoint (`primalvaepack.rs`). PSNR equals
  the PyTorch float32 reference; 1024×1024 encode / decode 0.40 / 0.29 s on an
  NVIDIA A40, 1.27 / 1.23 s on an Apple M4.
- Batched q8_2f GEMM in the wgpu batch graph (`q8_2f_mm_r2`) for mHC and
  embedded-prompt prefills.

### Fixed
- `import-gguf` on Spark-X2.5/2.6 GGUFs (llama.cpp arch `spark2_5`): the
  file imported and then failed to load with `self_attn.q_proj.weight not
  found` (#73). The fused `attn_qkv` is split into q/k/v and `attn_gate`
  becomes the head-wise `self_attn.g_proj` (kept f16). The header takes the
  sliding/full layer schedule, the 512-token window, both RoPE profiles and
  exact GELU from the GGUF, matching `cortiq convert`. The tokenizer keeps
  Spark's pre-tokenizer chain (digit runs of 1–3, CJK, words) instead of
  plain GPT-2 ByteLevel. A fused attention layout the importer does not know
  now fails at import instead of writing a file that cannot load. Checked on
  XHToken/Spark-X2.6-1.7B-GGUF Q8_0 → `--quant q4t`: correct answers in
  English and Chinese, 72 tok/s decode on an Apple M4.

## [0.8.50] — 2026-10-31

### Added
- d1 decision models (Liquid AI's System One on LFM3): `cortiq system-one`
  and `POST /v1/system_one` take a state (text, JSON or none), pictures, on
  d1-Omni audio clips, and named questions, and answer from one forward pass
  with no generated tokens (`d1.rs`, `d1_parse.rs`). The `set` packing of d1
  (a state read both ways by the full-attention layers, each question reading
  the state and itself; sliding layers and short convolutions causal), every
  question type — `noul`, `choice` (one or several), `score`, `text` /
  `number` / `date` read from the state with their spans, estimates on a
  grid, `box` / `boxes` — and the release's calibration, which the converter
  keeps in the file (`provenance.d1`). The whole pass, the vocabulary head
  over the answer slots included, runs in one device submission
  (`gpu_metal::lfm_set`, `gpu_wgpu::lfm_set`: the batch GEMMs, the short
  convolution walked over the positions, the set-mask attention with an
  online softmax, the per-head gate): on an NVIDIA A40 one question answers
  in ~45 ms (q4tp) where the per-op path took 143 ms, a 228-token request in
  ~100 ms (655); on an Apple M4 in 79 ms (185). Against Transformers float32
  every answer of the test battery (19 questions, a picture included) is the
  same; probabilities differ by at most 0.014 (q8_2f).
- LFM3-Audio and LFM3-Omni speech (`lfm3_audio.rs`, `lfm3_speech.rs`).
  Input: Liquid's log-mel features, the stride-8 convolutional downsampler,
  the 17-layer LFM2 encoder (attention causal within 32 tokens) and the
  projector, f32 on the host — the rows match Transformers to 4e-6 and the
  test transcripts word for word (`cortiq run --audio`, `input_audio` parts
  in `/v1/chat/completions`). Output: `cortiq run --speech-out FILE.wav`
  generates speech frames — the depth decoder reveals the 12 codebooks in
  three MaskGIT passes, the frame's codebook embeddings feed the next step —
  and LiquidCodec's decoder (FSQ codes, an eight-layer LFM3, inverse STFT)
  writes 24 kHz audio; `--speech-mode mixed` is Liquid's interleaved voice
  chat. With greedy codes in a fixed order an f16 file reproduces
  Transformers' frames exactly. The converter bundles the codec
  (`audio_tokenizer/model.safetensors`) into the file as `codec.*` and keeps
  the speech sampling the release recommends. LFM3-Omni takes pictures,
  video and speech in one prompt. `cortiq run --system` sets the system
  message (the speech tasks read it).
- The Metal token graph takes LFM2/LFM3 short-convolution layers
  (`sconv_step`, the ring in the host layout) and plain-weight sandwich
  norms: LFM3-1.7B on an M4 decodes 84 tok/s (q4tp, was 61) and reads a
  1k-token prompt at 560 tok/s (315); the decode-path perplexity equals the
  CPU's.

### Changed
- The host GEMM splits the output columns across the pool when a call has
  128 rows or fewer; such calls ran on one thread on Linux (a speech frame's
  depth decoder, a short clip's audio encoder).

## [0.8.49] — 2026-10-30

### Added
- Liquid AI LFM3 (`lfm3`, `Lfm3ForCausalLM`): LFM2's gated short convolution
  (now 7 taps wide) beside full and sliding-window (256) attention layers,
  RoPE per layer type, Q/K norms, a sigmoid output gate per head and sandwich
  norms. The converter maps the names onto the canonical layout — the four
  norms onto the loader's sandwich path, `self_attn.gate_proj` onto the
  per-head `g_proj` gate Spark-X2.5 already uses — and refuses a scaled RoPE
  profile, `use_sandwich_norm: false` and a conv bias. The full layers'
  partial rotary keeps the frequency progression of the whole head and zeroes
  the tail (`θ^(-2i/128)` for the first 32 of 64 frequencies, `rotate_half`
  pairing dims i and i+64), which is Gemma-4's proportional table:
  `global_partial_rotary_factor` now also applies without a `global_head_dim`,
  the head rotating whole with the zero-tail table. An f16 conversion of
  LFM3-1.7B matches Transformers float32 on the CPU over 4096 wikitext-2
  positions (perplexity 13.186 against 13.186, top-1 100 %, mean |ΔNLL|
  0.0000), and greedy chat continuations are text-identical. The wgpu
  whole-token graph takes the model.
- LFM3-VL (`lfm3_vl`): Liquid's vision encoder — a patchifier, then 14
  pre-norm layers alternating a gated depthwise 3×3 convolution over the
  frame's patch grid with bidirectional GQA (Q/K norms, axial RoPE) — and its
  LayerNorm + 2×2-merge + GELU projector on the LFM3 text model
  (`lfm3_vl.rs`). Images and video (`cortiq run --image/--video`, image and
  video parts in `/v1/chat/completions`) go through the processor's own
  preprocessing: `smart_resize` to multiples of 32, torchvision's uint8
  antialiased bicubic, 2 frames per vision step, video sampled at 2 fps under
  one all-frames pixel budget, `<T seconds>` before every step. The encoder
  and projector are stored 16-bit in every profile and run as exact f32
  operands of the host GEMM: through the device GEMMs a few rows of a
  4320-patch image drifted to a cosine of 0.97 against Transformers float32
  (q8_2f weights: 0.61), on the host every row stays above 0.9999. On PNG
  images and a 4-frame clip the patches match Transformers to 1.2e-7.
  [infosave/LFM3-VL-2B-cmf](https://huggingface.co/infosave/LFM3-VL-2B-cmf),
  card `docs/hf/LFM3-VL-2B-cmf.md`, reference scripts `scripts/lfm3/lfm3_vl_ref.py`,
  `lfm3_vl_video_ref.py`, `vl_cmp.py`.
- LFM3-1.7B and LFM3-1.7B-Base in CMF (`q8_2f`, `q4tp`) on Hugging Face:
  [infosave/LFM3-1.7B-cmf](https://huggingface.co/infosave/LFM3-1.7B-cmf),
  [infosave/LFM3-1.7B-Base-cmf](https://huggingface.co/infosave/LFM3-1.7B-Base-cmf),
  card sources `docs/hf/LFM3-1.7B-cmf.md`, `docs/hf/LFM3-1.7B-Base-cmf.md`.
  `scripts/lfm3/` holds the Transformers reference, the per-position
  comparison, chat parity, the tool-call test and the pod benchmarks. Against
  the bf16 checkpoint in float32 over the same wikitext-2 tokens: LFM3-1.7B
  q8_2f 13.14 (top-1 97.7 %), q4tp 15.15 (80.4 %), original 13.10; the Base
  q8_2f 9.556 (98.6 %), q4tp 9.984 (87.4 %), original 9.556. A40 (Vulkan):
  q8_2f decodes at 166 tok/s and reads a 4096-token prompt at 623 tok/s, q4tp
  231 and 574.

### Changed
- The wgpu decode graph admits sandwich norms with plain x̂·w weights (LFM3);
  Gemma-2/3's (1+w) norms and a layer scale stay Gemma-4's.
- A dense stack whose mixers are full attention or the short convolution
  (LFM2, LFM3) reads the prompt on a discrete card in 512-position chunks, as
  a plain dense stack already did, instead of 48: the host-driven chunk walk
  submits every GEMM separately and left the card idle. LFM3-1.7B on an A40, a
  4096-token prompt, three interleaved runs: q8_2f 150 → 618 tok/s, q4tp 427 →
  603 tok/s.
- LFM3's 5 sliding-window layers keep only the rows their 256-token window can
  still read (the trim Spark-X2.5 has had since 0.8.12): KV at 16k 739 → 410 MB;
  perplexity and greedy output on a 3.5k-token prompt identical with
  `CMF_SWA_TRIM=0`, speed unchanged.

### Fixed
- Chat templates now see `bos_token`, as under Transformers'
  `apply_chat_template`. LFM2, LFM2.5 and LFM3 templates open with
  `{{- bos_token -}}` while their tokenizers add no BOS of their own, so every
  chat prompt of those models was rendered without it (LFM3-1.7B: 21 ids
  against Transformers' 22, and a different first answer token). A tokenizer
  that prepends BOS itself still gets one.
- The CPU prompt path skipped the post-mixer norm of short-convolution layers
  (the batched arm; decode applied it). No LFM2 file carries one.

## [0.8.48] — 2026-10-30

### Changed
- MoE stacks with q4tp experts read the prompt on the wgpu batch graph in
  256-row chunks instead of 32. The expert-grouped GEMM reads every routed
  expert once per chunk, and 32 rows (256 entries over 256 experts) re-read
  nearly the whole expert set every 32 tokens. Apex-35B q4tp-v2 on an A40, MTP
  off: a 4096-token prompt 295 → 401 tok/s (64 rows: 357, 128: 385, 512: 396),
  16k 278 → 363; +1 GB of VRAM at 16k. Other MoE codecs keep 32, q8_2f keeps
  128; `CMF_BATCH_K` still overrides.
- Speculation is off by default on the wgpu graph when the MTP block cannot
  run on it — a MoE draft block, as in every Qwen3.5/3.6-MoE (`mtp_graph_ok`
  admits a dense one only). Such a block drafts, and warms its cache over the
  whole prompt, op by op on the host: Apex-35B greedy decoded 51.8 against
  65.6 tok/s plain and paid 2.5 ms per prompt position (a 4096-token prompt
  171 against 295 tok/s); the published Qwen3.6-35B-A3B 79.7 against 86.6.
  `CMF_GRAPH_SPEC=1` still opts in. Sampled generation was unaffected (it
  did not speculate).
- The decode token graph no longer re-walks every MoE expert on every token.
  The pipeline builds each layer's expert bank once — tensor indices, layout
  flags, activation — keyed by the layer and the identity of its expert
  weights (`CMF_GRAPH_MOE_BANK=0` rebuilds it per token); the graph memoizes
  the experts' payload bytes per (file, table) instead of hashing all 768
  indices of a layer into a fresh set, and skips the Prism walk over the
  experts for a file without a Prism contract. Host setup was ~2.3 ms of a
  14.6 ms token on a 40-layer, 256-expert stack (Xeon Gold 6342) while the
  GPU waited: Apex-35B q4tp-v2 decode 67.4 → 80.0 tok/s.

Together on Apex-35B-V1.0 (A40 48 GB, no env, against the 0.8.45 release
binary; 0.8.46 and 0.8.47 do not touch this path):
q4tp-v2 decode 52.9 → 80.3 tok/s, a 4096-token prompt 171.8 → 389.7 tok/s
(first token 23.9 → 10.5 s), decode at 4k 46.8 → 73.3; q8_2f decode 50.0 →
78.2, a 4096-token prompt 40.8 → 84.1. The published Qwen3.6-35B-A3B q4tp on
the same card: decode 78.8 → 101.5 tok/s, a 4096-token prompt 173.1 → 649.4
tok/s (first token 23.7 → 6.3 s). Greedy output on a 3.2k-token prompt is
byte-identical to the previous code for all three files and wikitext-2
perplexity is unchanged (25.833 / 25.724 / 5.586).

### Added
- Apex-35B-V1.0 (Apex Intelligence's agentic fine-tune of Qwen3.6-35B-A3B) in
  CMF: `q4tp-v2` (GPTQ experts, default), `q4tp` and `q8_2f` files on
  [Hugging Face](https://huggingface.co/infosave/Apex-35B-V1.0-cmf), card
  source `docs/hf/Apex-35B-V1.0-cmf.md`. `scripts/apex/` holds the pod
  scripts: conversion and GPTQ, the PyTorch reference perplexity, the
  per-position comparison, chat parity, a tool-call smoke test and the
  benchmarks. Against the bf16 checkpoint in PyTorch over the same tokens,
  held-out chat: q8_2f top-1 97.7 %, mean |ΔNLL| 0.070; q4tp-v2 95.2 %, 0.138.
- English and Chinese editions of the task-compression documentation: the
  `cortiq compress` guide (`docs/COMPRESS.md`, `docs/COMPRESS.zh.md`) and both
  research articles (`docs/research/TASK_COMPRESSION_ARTICLE.*`,
  `docs/research/QWEN38_27B_TASK_COMPRESSION.*`), with language switchers in
  all three editions. The Qwen3.8-27B → 14B article gains the 0.8.46 Mac
  speculation numbers, the re-scored quality gates on 16 distinct prompts and
  links to the published model's prompts and teacher dataset; the guide gains
  the `QUANT` argument and the 0.8.45 healing and MTP flags. The English and
  Chinese READMEs link the English and Chinese editions.
- English and Chinese editions of the last four Russian-only documents the
  READMEs link: MTP draft compaction (`docs/MTP_COMPACTION.*`), the
  quantization coverage matrix (`docs/QUANT_COVERAGE.*`), the phone network
  split (`docs/MOBILE_SPLIT.*`) and Cortiq Spectra (`docs/SPECTRA.*`), with
  language switchers in all three editions. The English and Chinese READMEs
  (and `docs/hf/FORMATS.md`) link the new editions without "in Russian" marks.
  Fixed in every edition: the wire protocol is version 7, not 5; the MTP plan
  check runs in `cortiq tube-bake`; two bold cells of the coverage matrix
  rendered as literal asterisks.

### Fixed
- `cortiq peers --help` describes discovery as it works: the seeker
  broadcasts a small query to UDP 9910, re-sent about every 900 ms while it
  waits, and each worker answers by unicast (`CMF_NET_BEACON=0` keeps a
  worker silent). It used to say that a worker announces itself every two
  seconds.
- `cortiq-spectra --help` is in English, and `--input-dir` is required: it
  used to default to a developer's local capture path. The three
  `docs/SPECTRA.*` editions say so.

## [0.8.47] — 2026-10-30

### Added
- NVIDIA Nemotron 3.5 Transcribe 30B-A4B. `cortiq convert` packs the NeMo
  checkpoint into one CMF (audio towers, Nemotron-H decoder, MTP layers, the
  word-timestamp head and both tokenizers; `--quant q8_2f | q4tp | q2tp`);
  `cortiq quantize-moe` GPTQ-encodes its relu² experts; `CMF_NEMO_BASE=<cmf>`
  repacks an existing file without quantizing again. `cortiq transcribe` runs
  the whole pipeline in Rust — log-mel, ASR encoder, Sortformer diarization
  with the offline speaker cache, decoder — with `--prompt`, `--timestamps`
  and `--stats`, several files per model load. Parity with Transformers: ASR
  encoder relative error 5e-7 – 7e-6, speaker activities identical, next-token
  argmax 96–100 %. WER 2.09 % (q8_2f) / 2.26 % (q4tp) on 73 LibriSpeech
  clips, q4tp 1.44 % on test-clean.
- Nemotron wgpu decode frame: the whole token in one pass of fused kernels
  (norms folded into the projections, residual adds into epilogues, router
  top-k into the expert kernel), the prompt 64 positions per pass, the audio
  towers on the device. Speculative decoding with the model's MTP layer
  (two-position verify pass, Mamba-state rollback): 96 % of drafts kept,
  output identical to greedy. RTX 3090, q4tp: a 29.4 s recording in 1.82 s
  (RTF 0.062). `CMF_NEMO_MTP=0` turns speculation off.
- Partial expert banks: when the routed experts do not fit the card, each MoE
  layer keeps its most used experts on the device and the CPU computes the
  rest from the mapped file; experts that keep being picked move onto the
  card (`CMF_NEMO_EXPERT_GB` sets the budget). The q8_2f file runs on a 24 GB
  card at RTF 0.19–0.25 (CPU only: 0.83).
- Word timestamps (`--timestamps`): the CTC timestamp head and the reference
  aligner (CTC forced alignment, speaker matching, diarization snapping); word
  times identical to Transformers.

## [0.8.46] — 2026-10-30

### Fixed
- Native Metal: the rows graph (speculative verify, batched prefill) takes
  q8_row / q8_2f projections. `compress` keeps the full-attention K/V of a
  q4tp file at q8_2f, and the graph declined such a file whole ("a layer
  failed preflight"), so a Mac never speculated on it. The b-row q8_2f GEMM
  runs the token graph's matvec reduction on every row (a test holds it to
  the matvec bit for bit). Qwen3.8-27B-Code-14B q4tp on an M4 Air 24 GB,
  greedy, 384 tokens: `CMF_GRAPH_SPEC=1 CMF_GRAPH_SPEC_K=2` decodes 15.6–17.4
  against 11.3–11.6 tok/s plain, 87 % of drafts accepted, the text identical
  to plain; the prompt now prefills on the graph too (first token 0.9–1.1 s
  against 3.7–4.1 s, warm page cache). On native Metal
  speculation still needs the explicit `CMF_GRAPH_SPEC=1`; the adaptive depth
  (k=7) keeps 13.2 tok/s at 46 % accepted, so pin `CMF_GRAPH_SPEC_K=2`.

## [0.8.45] — 2026-10-30

### Changed
- GPTQ calibration (`quantize-gptq`, `compress` S5) runs on the trainer's
  forward of the f16 input when the runtime is on wgpu: every linear's input
  Gram is folded per window into the same device accumulators, one forward a
  window. Through the runtime each prefill step paid a round trip per
  projection — Qwen3.8 14B on an RTX PRO 6000 took 10–20 s a 2048-token
  window at 6–9 % GPU; on Qwen3.5-0.8B the trainer takes 0.16 s a window
  against 1.0 s, with the same q4tp ppl (2.388 vs 2.387). A trainer pass that
  cannot run (memory, an unsupported model) falls back to the runtime hook;
  `CMF_GPTQ_CALIB=runtime` keeps it.
- `compress` S6 scores every test record on the device: the window is sized
  by the card (the attention's score blocks and the GDN tape's buffers must
  fit one storage binding — 4608 tokens for Qwen3.8's 24 heads), records are
  bucketed by length, and a longer record is scored on its first window
  (`CMF_COMPRESS_EVAL_LONG=runtime` scores it whole on the runtime). Records
  past 4096 tokens went to the runtime's ~200 tok/s: 63 % of the 27B's test
  tokens, 40+ min of S6, now 7 min.
- `compress` S1 writes the kept Grams on a second thread (155 GB on a 27B;
  written inline they left the device idle about half of S1), S3 reads them
  one layer ahead and writes the f16 fold and its q8_2f copy side by side.
- Trainer loads (illumination, teacher, heal student, GPTQ calibration)
  convert and transpose the weights over all threads
  (`quant::dequant_tensor_par`): a single loop spent minutes on a 27B.
  Bit-identical to the serial path (tests), and the 0.8B illumination and
  fold reproduce the reference run bit for bit. Device matrices upload their
  f64 sources the same way.

### Added
- `cortiq mtp-heal`: an MTP draft trained on its own compressed trunk. The
  trunk runs once on the trainer (its hidden rows and next-token top-k per
  window); the draft's block learns, as a one-layer model from its own input
  `eh_proj·[enorm(e); hnorm(h)]`, the trunk's distribution one position ahead
  (KL, best held-out checkpoint, written back into `model.mtp.*`). The round
  chains the draft — every step after the first reads the block's own
  output — so every step of the chain is trained (`--chain`, default 3; the
  later steps' inputs are rebuilt from the current weights every
  `--refresh` steps). Qwen3.8 27B → 14B on an RTX PRO 6000: the source's
  draft accepted 54 % on the compressed trunk and speculation did not pay
  (78 against 77 tok/s plain); trained 38 min, the chain's KL 1.20 → 0.44,
  87 % accepted at depth 2 and 89 against 77 tok/s (`CMF_GRAPH_SPEC_K=2`;
  the adaptive depth climbs to 3–5 and keeps 82). A ridge map of the draft's
  input onto the source's hidden rows and a least-squares refit of its
  read-out cut their errors and moved nothing (56/48, 48/52 %).
- `compress --mtp-heal auto|on|off` (default auto: a canonical draft and the
  device trainer): S5 runs that training on the finished file, initialised
  from the source's f16 draft (`--mtp-heal-epochs`, default 2).
- `cortiq dtgma-bake`: a task's skill baked into a model with DTG-MA
  (Patent 2) — soft gates on the FFN neurons of the deep layers, trained
  with the task's LM loss at a small constant L1 (the held-out best, no
  sparsity target) and folded into `down_proj`; the width is kept. The
  device mask trainer takes a gated tail (`--from-layer`) with the layers
  below run once and cached on the host (a 27B's full backward, f16 planes
  both ways, does not fit 96 GB) and scores the soft gates. Qwen3.8-27B,
  layers 32–63, 300 steps (25 min): held-out 0.279 → 0.266, test NLL 0.117
  → 0.110. Baked before `compress`, the gain does not survive the fold and
  the heal: 14B final 0.398 against 0.396 (Qwen3.5-0.8B: 0.649 against
  0.646).
- `compress --heal-patience N` (default 6): the device heal stops once the
  held-out loss has not improved for N evaluations. Qwen3.8 14B, CE, 2 epochs:
  the best checkpoint was the first epoch's last, the second (12 min on the
  pod) never beat it. The genesis schedule still runs every epoch.
- `compress --heal-val-windows N` (default 32, 0 = all): the device heal's
  held-out loss reads N evenly spread val windows. It only ranks the
  student's checkpoints on fixed windows; on Qwen3.8 14B the 31 checks over
  all 98 windows cost about a third of the heal. Qwen3.5-0.8B, 3 epochs: 4
  of its 11 val windows picked the same checkpoint (step 75) as all 11, and
  the final file scored the same test NLL (0.5001).
- `compress --mtp-keep F` (default off; `--mtp-records`): S5 calibrates the
  MTP draft through the finished model on the task's train records and
  compacts its FFN. On Qwen3.8 27B → 14B the draft accepts 54 % with or
  without it and the decode speed is the same, so it stays opt-in. S6
  reports the draft's acceptance, and `cortiq run` prints it under the speed
  line.
- `mtp-compact` runs the trunk as one prefill a chunk (on the device where
  there is one) instead of one position at a time on the host, and measures
  the draft FFN's inputs in batches without running the FFN arm: 100 against
  57 tok/s on the 14B (the draft's own row-by-row replay on the host is the
  rest); the kept channels match the host path's to 99.94 % (the device's
  arithmetic in the trunk reorders near-ties).

### Fixed
- `compress --heal-layers auto` sized the trained tail at 20 B a trained
  weight plus 6 GB of workspace and admitted 47 layers of a Qwen3.8 14B on an
  RTX PRO 6000, which ran out of memory; 36 layers peak at 96.6 GB there. It
  now takes 25 B and 13 GB, which admits those 36.
- `compress` S6 generates from distinct test prompts: with two teacher
  answers a prompt, its 16 greedy generations were 8 prompts counted twice
  (a looping prompt counted as 2/16).
- `compress` S6 frees each candidate's runtime weights before the next one:
  the device cache kept them after the pipeline was dropped, and with the
  27B source and its fold resident (41 GB) the healed model's scoring ran
  out of memory.

## [0.8.44] — 2026-10-29

### Fixed
- wgpu on the AMD / Intel GPUs of Intel Macs (Metal): naga's workgroup-memory
  zeroing, injected at the top of every kernel, cost 0.5–2 ms a dispatch there
  (an empty kernel takes 7 µs). Every pipeline now takes its compile options
  from one rule (`gpu_wgpu::pco`): Metal on a non-Apple GPU skips the zeroing,
  every other device keeps it; `CMF_WGPU_NOZERO=1|0` forces either way. The
  kernels write their workgroup arrays before reading them: the zeroed and the
  plain run write the same greedy text, the wgpu inference tests pass without
  it, and ppl matches the CPU. Spark-X2.6-4B q4tp on a Radeon Pro 560X
  (MacBook Pro 2019): decode 1.1 → 13.6 tok/s, prompt 10.9 → 19.2 tok/s.

### Changed
- AMD GPUs under Metal decode q4tp through wave64 matvecs (`gpu_wgpu::amd_mv`):
  masked-nibble dequant, shuffle reductions, no ladder table or barrier —
  sixteen rows a wave from 8192 rows, four below; the pair and fused gate+up
  kernels stand down there. Radeon Pro 560X: GPU time 64 → 55 ms a token,
  decode 13.9 → 15.9 tok/s (the i9 CPU of the same Mac: ~10). Not the CPU's
  add order (|Δ|/max ≈ 2e-6). `CMF_AMD_MV=0` keeps the previous kernels.

### Added
- `wgpu_q4tp_mv_variants` (ignored test): q4tp decode matvec candidates from
  a WGSL file against `q4tp_matvec16w` on device-local weights, per shape.

## [0.8.43] — 2026-10-29

### Changed
- Metal: dense q8_2f stacks with an exact-GELU FFN (Spark-X2.5/X2.6) prefill
  on the one-submission chunk graph — the graph refused every dense q8_2f
  layer, so the default Spark file walked its layers on the host. gate/up read
  their x·col staged, down's field scales the activation rows. Spark-X2.6-4B
  q8_2f on a Mac mini M4: 1000-token prompt ~115 → ~205 tok/s, 41 tokens
  ~92 → ~203 tok/s; `cortiq ppl` 10.717 → 10.716.
- Cross-turn KV reuse keeps the longest common prefix when a turn diverges
  from the cached history (a chat app re-renders the previous answer through
  the template, so the history never extended token for token and every turn
  re-prefilled the whole conversation). Exact for host-owned f32 full
  attention with no recurrent, O(1) or bounded state; sliding tails keep the
  rows a rollback to the turn's prompt still reads. `cortiq serve`, Spark
  q8_2f, a 2.3k-token history: turn 2 prefill 11.3 s → 0.58 s, output identical
  to a fresh prefill. `CMF_KV_ROLLBACK=0` keeps extension-only reuse.
- Spark prompts of 8–31 tokens take the Metal chunk graph (its floor was 32
  rows for every model; others keep 32, `CMF_CHUNK_MIN_B` overrides):
  0.85–1.3 s → 0.16–0.20 s.
- Spark decode attends through the GQA-shared split-K kernel from the second
  position in 32-position blocks (per-head kernel up to 64 positions, 128-row
  blocks past that before): GPU time per token 0.86× (short) / 0.88× (depth
  1000) on q4tp, 0.91× / 0.92× on q8_2f; greedy output unchanged.
  `CMF_GQA_BLKSZ` sets the block.
- Chunk attention P·V GEMM steps K by 32 with 16-byte loads (−27 % of that
  stage at depth 4k); the q4tp prefill GEMM loads its nibbles in one 8-byte
  read (0.86 → 0.89–0.93 of the q8 GEMM rate). Both bit-exact.

### Added
- In-process stage attribution for the Metal decode: `CMF_METAL_AB` letter `x`
  drops the `CMF_METAL_SKIP` stages in one arm (new letters `g`, `d` for the
  dense FFN), so a stage's cost is a pair ratio on a drifting machine; letter
  `k` A/Bs the small-block attend.
- Kernel benches (ignored tests, `tests/metal_q8f_bench.rs`): q8_2f and q4tp
  decode matvecs and the q8 GEMM per projection kind over every layer (built-in
  or MSL compiled at runtime), decode attend by depth, q8 vs q4tp GEMM rate.

### Documentation
- `docs/SPARK26_METAL.md`: the Spark-X2.6 Metal measurements, kept and
  rejected changes.

## [0.8.42] — 2026-10-29

### Changed
- `cortiq compress`: the S3 fold and the S1 refit curves run on the trainer's
  GPU (Vulkan, Metal) in f32 — Jacobi-equilibrated blocked Cholesky, block
  triangular solves as GEMMs, the read-out update solved for h right-hand
  sides instead of p, every error a trace. Same widths, ridges and errors as
  the f64 host fold on Qwen3.5-0.8B (all 24 layers; S3 21 s instead of 121 s);
  one Qwen3.8-27B layer (n 17408 → 4352) takes 12 s on a Mac mini M4 instead
  of ~11 min on its CPU. `CMF_FOLD_ON=host` keeps the host.
- The device illumination sizes its Gram accumulators by what the f16
  weights leave of the card (it took half the budget regardless — a 27B on
  96 GB would not have fit), and a capture split into passes resumes from the
  residual stream where the previous pass stopped: every layer runs once
  (Grams and curves bit-identical to one pass).
- The work directory is made absolute: stage records store paths, and a run
  sharing S0/S1 from another directory could not find them.

### Added
- `--keep-grams auto|on|off`: S1's Grams stay on disk whenever they take
  under half the free space (the fixed 16 GB cap made a 27B illuminate twice),
  so several targets fold from one illumination.
- `scripts/compress_q27_14b_pod.sh` (check / gate / heal / clean: fold-only
  points from one illumination, then heal and q4tp of the chosen one),
  `scripts/pod_setup_q27.sh`, `scripts/pack_q27_pod.sh` — Qwen3.8-27B → 14B
  for code on one RTX PRO 6000, dry-run end to end on Qwen3.5-0.8B.
- `nvg_dev::gather` (index-set sub-blocks with ridge and scalings),
  `nvg_dev::chol_blocked_inv` (the per-block inverses a blocked solve
  multiplies by), `nvg_train::capture_grams_range`.

### Documentation
- `docs/COMPRESS.ru.md`: the device fold and its timings, large-model
  illumination, `--keep-grams`, and the API-teacher tokenizer rule — a sibling
  of the same family is not enough (Qwen3.8-27B has 7 added tokens more than
  Qwen3.5-0.8B); a tokenizer carrier CMF stands in for a model not on the
  machine.

## [0.8.41] — 2026-10-29

### Added
- Block-diffusion models on Apple silicon: the denoising passes, the block
  commits and the prompt of a Clover request run on native Metal
  (`gpu_metal::clover`) instead of the CPU. A pass is one command buffer per
  layer with the block's expert coreset and every row's routing taken on the
  host between the router and the experts (the CPU path's own functions);
  every tensor but the routed experts is bound through no-copy views of the
  file mapping and the routed experts' views are kept in an LRU bounded in
  bytes (`CMF_CLOVER_METAL_CACHE_MB`, 6 GB), so a 19 GB file runs on a
  24 GB Mac without a second copy of the weights. New kernels: the GDN
  preview conv and mixer and the preview attend (`clover_msl.metal`); the
  commits reuse the rows graph's causal GDN kernels and write the states and
  K/V rows back to the host. Mac mini M4 (24 GB), q4tp-v2: a pass 0.3–0.5 s
  (CPU 1.13 s), prose 3.2 tok/s (0.8), code 6.5–9 tok/s (2.9), the prompt
  ~57 tok/s (19). `cortiq ppl` with `CMF_GPU=1` scores a Clover file through
  the same causal path (README text, 1024 tokens: 12.407 against the CPU's
  12.446). `CMF_CLOVER_METAL=0` keeps a request on the CPU,
  `CMF_CLOVER_METAL_PROF=1` books the device time per stage,
  `CMF_CLOVER_METAL_CHECK=1` compares a Metal prompt commit with the CPU's
  layer by layer.

### Changed
- The block coreset takes each row's top-k by selection instead of a full
  sort of the experts (the same set; the host routing of a Metal pass
  20 → 12 ms).

## [0.8.40] — 2026-10-29

### Added
- Block-diffusion language models (DiffuSpace Clover-35B-A3B-Preview,
  `clover_moe`): `cortiq convert` writes the Qwen3.6-MoE trunk plus a
  `block_diffusion` record (LowConfidence over 32-token blocks, threshold,
  mask id, the block expert coreset, and the vendor's response-only presence /
  frequency / repetition penalties and stop / `</think>` ramps), carried with
  the new required feature bit 15 `BLOCK_DIFFUSION`; older readers refuse the
  file. `run` and `serve` generate by denoising previews: bidirectional
  attention inside the block, the GDN preview operator (right conv taps and a
  block softmax with a history slot read from the clean state) and the MoE
  restricted to the block's expert coreset, each resolved block committed
  causally. On wgpu the prompt, every preview and every commit run as one
  batched-graph submission each — preview kernels, a two-phase coreset, the
  grouped expert kernels over a tile list (indirect dispatch), and the
  penalties and greedy pick on the device; a stack that does not fit runs its
  leading layers on the card and the rest on the host. `CMF_CLOVER_THRESHOLD`
  and `CMF_CLOVER_BLOCK` override the release's generate controls.
  `cortiq info` prints the record. RTX 5090: a 32-row pass in 34–36 ms
  (whole stack and head on the card, 18.8 GB); prose ~26 tok/s at the
  vendor's 0.95 threshold, code ~80–125 tok/s by threshold. Checked against
  the PyTorch release (`scripts/clover/`): identical prompt ids, first-pass
  top-1 agreement 30–32 of 32 rows per prompt.
- `quantize-moe` handles Qwen3.5/3.6-MoE stacks (Clover included): MoE input
  rows and router logits captured on the batched graph, experts GPTQ'd from
  the original safetensors. Clover q4tp-v2 (262k calibration tokens):
  wikitext-2 ppl 18.22 → 16.80 at the same size (q8_2f 15.86).

### Changed
- wgpu devices are created with `MemoryHints::MemoryUsage`: buffers above
  64 MiB get dedicated allocations of their own size instead of a 128–256 MiB
  block each (a 143 MiB packed expert plane stranded 113 MiB). A 35B-A3B q4tp
  stack takes 18.8 GB instead of 31.8 GB of an RTX 5090, at the same speed,
  and the packed-MoE graph budget no longer needs its 9/16 margin (kept for
  `CMF_WGPU_MEMORY=performance`): the published Qwen3.6-35B-A3B q4tp runs its
  whole token graph on a 32 GB card — decode 108.8 → 155.9 tok/s, prompt
  65.7 → 400.8 tok/s.
- The batched graph parks f32 router and gate weights in the constant-buffer
  cache instead of uploading them every call (8 ms of encode per call on a
  40-layer MoE).

## [0.8.39] — 2026-10-28

### Added
- `cortiq compress SOURCE DATA OUTPUT.cmf --ratio R` (or `--ffn F` / `--size N`)
  — task-specific compression by teacher data, as one resumable command
  (docs/COMPRESS.ru.md). Seven stages, each in its own process and cached in
  `OUTPUT.work/` under a key of its inputs: S0 source → f16 + q8_2f copies,
  the teacher's answers when DATA is a prompt list, a tokenizer check;
  S1 illumination — the Gram of every `down_proj` input on the teacher's
  answers (train and val apart) and the read-out error left after the refit
  for every width; S2 per-layer widths (uniform by default, 128-aligned) and
  the neurons, by illumination or `--select dtgma`; S3 the closed-form fold
  `W_down' = W_S + W_P·Πᵀ` with the ridge — and the refit itself — chosen on
  the val split; S4 healing against the uncompressed source on the teacher's
  generated tokens (`0.5·CE + 0.5·KL` by default); S5 the output codec — the
  source's own by default, GPTQ (q4tp/q2tp) on the same records only when a
  QUANT is given; S6 held-out (test) NLL, greedy generation (loops, length
  against the teacher, self-stops), quality gates, `report.md` and
  `provenance.compress`. `--plan-only` prints the plan.
- `cortiq compress SOURCE PROMPTS.jsonl OUTPUT --ratio R`: one command from a
  prompt list to a task-compressed model. The source (or `--teacher`) answers
  the prompts in S0 (cached, resumable, live token counter and an ETA per answer);
  `--ratio` is the output's size as a fraction of the source in the same
  codec; the output keeps the source's codec (quantization stays a separate
  step). Every stage prints its number, purpose, live counters and a
  remaining-time estimate; the report states the size against the source in
  the same codec. A short prompt list whose categories are too small for the
  stratified split now still gets val/test prompts.
- API teachers: `teacher-data generate openrouter:MODEL|openai:MODEL|api:MODEL
  PROMPTS OUT.tdata --tokenizer STUDENT.cmf` (and `compress --teacher …`) asks
  any OpenAI-compatible `/chat/completions` — OpenRouter, OpenAI, vLLM,
  SGLang, llama.cpp, Ollama, `cortiq serve` — instead of running a large
  teacher locally. `--api-base`, `--api-extra JSON`, `--api-concurrency`; the
  key comes from the environment only. Answers are cached as they arrive
  (a rerun requests only the missing ones), reasoning from
  `reasoning`/`reasoning_content`/`<think>` is placed before `</think>` as
  the student's template continues it, a reply cut inside its reasoning
  stays a truncated record without a closing tag or end token, a field the
  server refuses is dropped once with a message, a bad key or model stops
  the run at once. On OpenRouter the cheapest provider with 8/16-bit weights
  is the default (−30 % per token on Qwen3.8-27B; fp4 providers excluded);
  the provider of each answer is recorded. Qwen3.8-27B, 160 coding prompts,
  no reasoning, 32 in flight: 419k tokens in 2 min. Imported API answers cut
  by the token cap no longer get an end token.
- `compress --compare MODEL.cmf` (repeatable) scores other models on the same
  test records — another compression, a quant-only file, the same task with
  another teacher — as extra report rows; the gates stay on the output. An
  f16 output (the healed f16 file itself) is scored through its q8_2f copy:
  the f16 runtime path took 30+ minutes on the CPU for a 0.8B model.
- MoE models compress with the same command: S1 counts the router's choices
  on the task's answers, S2 picks the routing-mass cover that meets the size,
  S3 keeps only those experts (`moe-defrag`). LFM2.5-8B-A1B, 80 coding
  prompts: `--ratio 0.9` → 7.62B params, test NLL 0.280 → 0.289.
- `--select dtgma`: neuron selection by a DTG-MA mask (Patent 2) trained with
  the task's LM loss under L1 pressure, instead of the one-pass illumination
  ranking; the fold and the heal follow unchanged. On NVIDIA the gates live
  in the device trainer (a gate σ(m) between every SwiGLU and its
  `down_proj`, two fused kernels, the gate gradient by a column reduction,
  Adam on the logits on the host): 0.37 s/step instead of 16.7 s through
  `skillbake` on the host, the whole mask in ~3 min on Qwen3.5-0.8B. The L1
  pressure grows ×1.5 per evaluation until the target sparsity (a linear
  rise stalled at 15 %), the first held-out checkpoint at the target is
  kept. 0.8B at 75 % FFN: fold 0.339 vs 0.364 by illumination, healed 0.282
  vs 0.281; at `--ratio 0.9`: fold 0.372 vs 0.394, healed 0.310 vs 0.305;
  2B at 75 % FFN: fold 0.320 vs 0.320, healed 0.261 vs 0.255 — the
  illumination stays the default.
  `CMF_DTGMA_{LR,L1,L1_STEP,L1_GROW,EVAL,MAX_STEPS,INIT,SETTLE}` tune it.
- The device trainer (compress S1/S2/S4/S6, `nvg-train`, the NVG device
  encoder) runs on Apple Silicon: a wgpu Metal context of the trainer's own
  beside the runtime's native Metal (`CMF_TRAIN_GPU=0` keeps it off), the
  GEMM generator and the matrix-unit attention with 8×8 fragments (Apple's
  simdgroup matrices; Metal takes no scalar×matrix, so the output scale is
  applied after the store), the subgroup GDN and sign kernels enabled on
  Metal's 32-wide SIMD groups (wgpu reports 4..64 there). Qwen3.5-0.8B heal
  step on an M4: 47 s with the f32 fallbacks → 12.2 s (attention 23.5 → 2.9 s,
  GDN 5.5× faster, GEMM tile 64×64×32 at 3.0 TFLOPS instead of 1.7); every
  gradient check passes on Metal (mask, norm, dense heal), the GEMM, attention,
  GDN and sign kernels match their references. The NVG device encoder and
  the device GPTQ kernels (`nvg_dev`, `gptq_dev`) take the same context
  (their tests pass on Metal); `quantize-moe`, whose capture accumulates
  through the runtime's wgpu path, still needs `CMF_GPU=wgpu` on a Mac. On
  unified memory the heal depth is sized from 60 % of the host's memory (the
  runtime's 8 GB default trained 7 of the 0.8B's 24 layers). Qwen3.5-0.8B
  `compress --ffn 0.75 --heal-epochs 1` end to end on an M4: S1 154 s, S3 72 s,
  S4 7 s/step, test NLL source 0.1891 / fold 0.3642 (5090: 0.1891 / 0.3643).
- `nvg-train --mask-keep F`: DTG-MA on an NVG (binary low-rank) model — the
  gates trained with the run's distillation loss, the closed MLP neurons cut
  out of the binary low-rank tensors without re-encoding (rows of gate/up,
  columns of down), then the metric trained on what is left.
- Device heal: `--heal-loss mix=A|kd|ce` (default mix=0.5: 0.8B test NLL
  after the heal 0.281 vs 0.303 KD-only, 0.292 CE-only), `--heal-schedule
  flat|genesis` (the notebook's progressive unfreeze; flat stays default),
  `--heal-params ffn` by default, rate falling with the trained depth,
  frozen-prefix activations cached on the host for deep models.
- `compress` on NVIDIA (Vulkan matrix units) runs its heavy stages on the
  nvg-train kernels: S4 heals the tail layers' dense weights in full on the
  card (f32 masters + Adam, frozen prefix without a backward, weighted KL to
  the source's top-64 on the scored tokens) — 99 s instead of 6308 s on the
  CPU for Qwen3.5-0.8B; S1/S3 accumulate the `down_proj` input Grams on the
  card (13k tok/s instead of ~220 through the runtime hook); S6 scores the
  test NLL with the trainer's forward (matches the runtime within 2e-4,
  10 s instead of 230 s). `--heal-device auto|gpu|cpu`, `--heal-params all|ffn`,
  `--heal-window`, `--heal-topk`; `--heal-layers auto` sizes the trained tail
  to the device budget.
- `cortiq teacher-data generate`: reasoning models think by default and the
  `</think>` token splits each record exactly; an interrupted run is
  continued by the same command; a generation collapsing into repetition is
  stopped early (distinct 5-grams of the last 512 pieces < 5 %); `--shard I/N`.
- `cortiq teacher-data import CACHE OUT.tdata --tokenizer MODEL.cmf` turns a
  `[prompt, rendered ChatML]` cache (the DTG-MA notebooks') or JSONL
  `prompt`/`response` rows into teacher data; `teacher-data merge` joins shards.
- `.tdata` as a calibration corpus: `quantize-gptq --calib DATA.tdata[:split][=SHARE]`
  (windows inside records) and `fcd --corpus DATA.tdata` (loss on generated
  tokens, record-bounded windows, val split held out).
- FCD record streams (`fcd::FcdStream`, `run_polish_stream`): per-token loss
  weights, fixed windows inside records; the teacher's hidden states and the
  student's frozen prefix are computed once per window by the runtime (the
  teacher is never held as an f32 replica), each step runs and
  differentiates only the trainable tail.

### Changed
- Every runtime message is in English (`cortiq gpu`, the DeepSeek-V4/DSpark
  device paths, multi-GPU flags, memory pinning, profiling lines and the GPU
  parity tests printed partly in Russian).
- The host Gram accumulation of the GPTQ capture runs as Accelerate GEMMs on
  Apple/aarch64 (the register kernel used about one core of an M4).
- FCD: the vocabulary-wide CE/KL rows run on all cores; chunks with nothing
  scored are skipped.
- The compress fold scores each refit candidate through the dropped
  columns' Gram (`⟨G, Σ_PP − 2ΠᵀΣ_SP + ΠᵀΣ_SSΠ⟩`, no h×k product formed) and
  tries the ridges `0.03,0.1,0.3` (over 1130 folded layers 0.1 won 86 %,
  0.003 never); `CMF_FOLD_PROF=1` prints the per-layer timers.

## [0.8.38] — 2026-10-27

### Added
- `cortiq compact SOURCE.cmf PROMPTS.jsonl OUTPUT.cmf` is the short,
  reproducible MTP-draft compaction workflow. It uses `SOURCE.cmf` as its own
  teacher, creates or reuses the visible `OUTPUT.tdata` cache, physically
  compacts the supported dense MTP FFN, records a plan, and publishes only a
  verified runnable candidate.
- `cortiq mtp-compact` can materialize a missing finalized `.tdata` directory
  from `--teacher` and `--prompts` before compaction. Its tokenizer contract is
  checked before a long generation run, and an existing finalized dataset is
  reused rather than overwritten.
- The MTP compaction path records bounded-chunk calibration provenance and
  verifies source, draft, and staged output before no-clobber publication.
  The Russian guide [`docs/MTP_COMPACTION.ru.md`](docs/MTP_COMPACTION.ru.md)
  documents the short and audit-oriented forms, JSONL input, limits, and
  Metal/Vulkan validation procedure.

### Fixed
- Prompt-calibrated compaction now rejects a non-`.cmf` output or sidecar used
  as `MODEL` before it can start self-teacher data generation; the short form
  also rejects a sidecar output before spending rented-GPU time.
- Restored the declared Rust 1.88 build contract on Apple Silicon by avoiding
  an unstable NEON half-conversion intrinsic in the Metal upload helper.
- Restored the legacy external-MiMo `mtp-compact --output candidate.mtp.cmf`
  sidecar-only form. It intentionally publishes only the compact draft and
  plan; the preferred main-CMF output continues to publish a runnable paired
  candidate without changing the source model.
- WGPU MTP shortlist padding now marks unevaluated vocabulary rows as
  negative infinity rather than allowing them to win a draft shortlist.
  Fresh requests also reset draft-head escalation state.
- Speculation exits its timing trial after two consecutive rounds without an
  accepted draft, avoiding repeated losing MTP work while preserving the
  verifier-authoritative emitted token contract.

### Limits
- This release compacts only an existing supported dense MTP draft FFN. It
  does not fine-tune the trunk, MoE, or DSpark, and it makes no universal
  speed claim; validate exact token IDs and acceptance/throughput on the
  target Metal or Vulkan backend before deployment.

## [0.8.37] — 2026-10-26

### Added
- `cortiq teacher-data generate TEACHER.cmf PROMPTS.jsonl OUTPUT.tdata`
  creates a finalized, streaming v1 teacher-data set. It records prompt and
  answer-token boundaries, deterministic split/provenance metadata, a token
  index, and hashes for every finalized payload instead of holding the whole
  dataset in memory.
- `cortiq teacher-data inspect DATA.tdata [--verify] [--json]` reports and
  streams through the finalized records. `--verify` adds an explicit integrity
  pass after the inspection scan.
- `teacher-data generate --disable-mtp` provides an explicit plain-greedy
  control for calibration runs. It disables only speculative/MTP drafting;
  the selected model backend (including Metal) remains active, and the chosen
  mode is recorded in the dataset manifest.
- Added the Russian usage guide
  [`docs/TEACHER_DATA.ru.md`](docs/TEACHER_DATA.ru.md).

### Limits
- This is the text-only direct-answer v1 producer. It deliberately requires
  `--no-think`, refuses `--raw`, and does not yet provide top-k logits,
  resume/sharding, or model compression. No generation-speed claim is made.

## [0.8.36] — 2026-10-26

### Added
- `cortiq phonon-pack SOURCE --output MODEL.cmf` packages the official local
  `gradium/phonon-40m-multilingual` Q8 checkpoint as one integrity-checked
  CMF. It preserves the upstream Q8 GGUF payload, configuration, tokenizer,
  and default voice latent rather than claiming a new quantization.
- `cortiq tts MODEL.cmf TEXT --lang LANG --out FILE.wav` renders Phonon speech
  through Gradium's maintained `ptts` runtime. It exposes deterministic seed,
  flow temperature, CFG, duration conditioning, EOS threshold, and sentence
  chunk controls.

### Changed
- `cortiq-cli` now selects the matching `cortiq-engine` 0.8.36 exactly, so a
  crates.io install cannot resolve an older engine that lacks the `phonon`
  feature. Release binaries build that feature explicitly.

### Limits and licensing
- Phonon 40M Multilingual accepts only `en`, `fr`, `de`, `es`, and `pt`.
  Russian and automatic language detection are not supported by this model.
  `--voice-file` accepts a precomputed compatible voice latent; converting a
  recording into a voice is not provided.
- The Phonon model payload remains subject to the upstream CC-BY-NC-4.0 terms.
  The CMF bridge validates and materializes its raw assets for `ptts`; it is
  not a claim of a native reimplementation of the Phonon architecture.

## [0.8.31] — 2026-10-23

### Added
- Native, single-file **MOSS-Image-Base** CMF support: `imagine-pack` stores
  the source Qwen3.5 language path, MOSS DiT, Flux2 decode path, tokenizer,
  template, scheduler, and recipe in one verified artifact.  The runtime runs
  text, DiT, and VAE as separate residency stages rather than requiring an
  unpacked Diffusers directory.
- `cortiq imagine` now exposes the Base pipeline's documented source controls:
  raw JSON layouts via `--layout` / `--layout-file`, negative-branch
  `--uncond-skip-layers`, and standard SLG via `--slg-layers`, `--slg-scale`,
  `--slg-start`, and `--slg-stop`.  The layout text is validated as an object
  but is not reserialized before the stored MOSS template receives it.
- MOSS `imagine-pack --dit-keep` permits an explicit provenance-recorded
  q8_2f lift of selected `layers.N` blocks or DiT projections over a q4tp
  base.  It is a transparent mixed-precision option, not an unmeasured
  q4tp-v2 refit label.

### Fixed
- Native Metal Flux2 VAE admission now handles MOSS's compact 32-group
  192- and 96-channel GroupNorm tails and protects the padded 96-channel
  convolution tile.  The normal float4 path remains intact; new native-Metal
  parity tests cover both tails.  A q4tp MOSS 256×256 one-step smoke on Apple
  M4 now completes through native Metal DiT **and** VAE.

## [0.8.30] — 2026-10-22

### Added
- `cortiq repair-flint MODEL [--dry-run]` is an atomic, header-only migration
  for the original standalone Recursive Flint CMFs.  It validates the complete
  released catalogue (names, shapes and dtypes), preserves the tensor directory
  and payload bytes, and records the sliding-window/no-RoPE/sink/sigmoid-router
  execution contract that a compatible runtime needs.
- `cortiq flint-hybrid Q2_BASE Q4_SOURCE OUTPUT --layers 2,7-10` builds an
  explicitly selected, layer-aligned Flint q2tp/q4tp experiment without a
  dequantize/requantize round trip.  It validates both complete source
  catalogues, streams source payloads into a staged file, verifies it, syncs it,
  and atomically installs it without overwriting an existing output.  A mixed
  profile is supported only when every selected routed layer's gate/up pair is
  complete; it is deliberately not a blanket quality claim.

### Fixed
- WGPU graph admission now treats the mixed q2tp/q4tp routed-expert layout
  as a packed-MoE live set.  This keeps its conservative 9/16 VRAM assembly
  ceiling on 24 GiB Vulkan adapters instead of admitting a full logical graph
  that can exhaust driver staging memory; it changes placement only, not
  routing or numerical inference.
- Flint now follows its source router's selected-sigmoid normalization exactly:
  its denominator floor is `1e-20` rather than the `1e-6` rule used by other
  sigmoid-router families.  The same selector reaches the CPU and WGPU token
  graph paths.
- Native Metal now has a strict Flint selected-expert route for the released
  q2tp layout: host-side source-exact routing feeds bounded mmap-backed views
  for the six q2tp gate/up pairs, q4tp downs, and detached q4tp shared expert.
  Shape, admission, completion, and readback refusals fall back to CPU rather
  than changing a result; the learned-sink/no-RoPE attention profile remains
  active in the hybrid execution.
- Flint defaults to strict float activations when `CMF_SDOT` is unset, and
  propagates that scoped policy into persistent row-pool workers. This prevents
  the ordinary A8W8 fast path from changing a greedy continuation silently.
  `CMF_SDOT=1` remains an explicit experimental speed override; `=0` selects
  the same strict policy as the Flint default.
- The WGPU token/decode graph handles Flint's detached always-active shared
  SwiGLU expert and its layer-uniform q2tp/q4tp routed gate/up layouts.  A
  q2tp/q4tp hybrid therefore does not silently skip or CPU-fallback that shared
  contribution.
- GPU greedy multistep remains opt-in (`CMF_MULTISTEP`) and now declines when
  exactness instrumentation or non-greedy state is active, while checking
  cancellation inside a burst.  It is not enabled by default and is not
  speculative decoding.

## [0.8.29] — 2026-10-22

### Fixed
- **Recursive Flint's attention profile now runs.** Two traits had nowhere to
  live: the learned per-head attention sink (Flint spells it
  `self_attn.softmax_offset`; the engine already carried sink logits under
  two other spellings) and the full-attention layers that carry **no**
  positional encoding (RoPE applies only to the sliding-window layers). The
  sink is now loaded under Flint's spelling, and a layer without RoPE gets a
  zero rotary dim — the same geometry the attention kernel already reads.

### Added
- the arch records two Recursive Flint traits the runtime needs: the
  per-layer **no-RoPE** schedule (Flint's 14 full-attention layers carry no
  positional encoding) and the **learned per-head attention sink**
  (`self_attn.softmax_offset`). The weights, the MoE geometry (256 routed
  experts + the always-active shared expert), the per-layer sliding-window
  schedule and the top-k routing already convert through the generic path.

## [0.8.28] — 2026-10-22

### Fixed
- the NVIDIA Vulkan ICD fails to initialize in a compute-only container without
  the GLVND dispatch libraries (`libEGL.so.1` / `libGLX.so.0`): wgpu then
  reports **zero adapters** and the whole model runs on the CPU — measured
  0.6 tok/s against 8.7 tok/s for the same model and hardware once the
  dispatch libraries are installed (`apt-get install -y libegl1 libgl1 libglx0
  libgles2`). The CPU-fallback warning now says so.

### Changed
- the DSV4.1 expert prefetch quota now follows the link: 8 on a fast upload
  path (>= 10 GB/s), 1 otherwise. Measured on a 755B DeepSeek-V4.1-Flash on
  one RTX PRO 6000 (Vulkan): the prefill went 3.2 -> 11.8 tok/s, the decode
  8.7 -> 9.0.
- `--blr-plan`: a `keep` rule leaves a layer (or a tensor) exact at the
  model's non-blr codec instead of encoding it. The damage of a stack of
  layers *compounds* — measured on Qwen3-0.6B, quantizing all 28 layers at
  0.55 bpw gives 33 404 ppl, while quantizing only the twelve least damaging
  ones and keeping the rest at q8_2f gives 190 ppl at 27 % less size. The
  selection is measured, not guessed: one patch + one perplexity per layer.

### Fixed
- the NVG encoder ran on the CPU for every conversion on macOS
  (`--blr-device auto` excluded the platform): 63 s per tensor against ~9 s
  on the device (Metal via wgpu). The bench path already used the device
  there.
- `patch-tensor --dtype blr` stores a NVG-encoded BLR payload verbatim in a
  slot of another dtype (the campaign had to patch an encoder's payload into a
  q8_2f model to attribute the damage per tensor group; without it the tool
  refused the payload). The BLR code is produced by the NVG encoder, so it has
  no `Quant` counterpart — it is accepted verbatim with `--raw` only.

## [0.8.27] — 2026-10-21

### Fixed
- a test compared two recomputed RoPE frequency vectors with exact equality;
  the pipeline keeps them in f32 and the helper computes in f64, so the
  comparison was a 1-ULP coin flip (it failed on arm64). Now a tolerance.

### Added
- `nvg-bench`: `NVG_BENCH_CAPTURE_ALL=1` captures the input Grams of **every**
  layer in ONE forward pass (the capture hook filters by tensor name, so one
  pass over the stack collects them all). The per-layer capture costs a forward
  per layer — O(n²) over the stack; on a 24-layer model this is 5.5× less
  work, and the Grams are bit-identical to the per-layer ones (max relative
  difference 4.7e-07, the f32 accumulation order). The file names match the
  per-layer cache (`{prefix}{layer}.{lead}.{kind}.gram`), so a layer run
  reuses them.
- `nvg-bench`: `CMF_NVG_BENCH_DEVICE_CAPTURE=1` folds the Grams on the
  device. macOS was excluded from the device capture (`!cfg!(target_os =
  "macos")`), so the campaign's Grams were computed on the host; with the
  device the folding drops from 7.7 s to 0.1 s and the Gram is unchanged
  (max relative difference 2e-07).

## [0.8.26] - 2026-10-21

### Fixed
- `import-gguf`: the native importer reads ggml type **41** (`Q1_0`, upstream
  since April 2026) — the 1-bit format of the `Q1_0` models — and carries its
  weights into the `q1` base unchanged: the source's per-128 block scale
  becomes four per-32 groups with the same scale, so no weight moves (the body
  grows from 1.125 to 1.5 bits per weight — the `q1` base is per 32, the source
  per 128). A row that is not a multiple of 128 cannot be re-packed without
  changing a weight: the values are kept, the tensor goes to the requested
  profile, and the import says so.
- `import-gguf`: ggml type **42** is decoded as upstream's `Q2_0` (64-element
  blocks, the codes -1/0/+1/+2). The sparse-ternary format of the still-open
  upstream PR #22836 carried the same number and is now used only when the
  file's own data extent says so — before this, a real `Q2_0` file was
  silently mis-decoded as sparse ternary.

## [0.8.25] - 2026-10-20

### Added
- `--bpw` of the `blr` conversion accepts **any** value in `(0, 16)` — the
  budget is a design space, not a preset. The delivered budget is now
  *reported*: the rank moves in steps of 8, so the payload lands within one
  rank step below the request, and a request below the container's own floor
  (rank 8 plus the 16-bit row and column scales — 1.625 bpw for a 32×32
  tensor) is reported as unspendable instead of being silently overspent.
- `--blr-plan FILE`: a **bit-budget plan** — `layer <n> <bpw>` for a whole
  layer, `tensor <name> <bpw>` for one tensor (the tensor rule wins), the
  global `--bpw` for everything else. A malformed rule is an error, never a
  silent fallback: an ignored plan would spend the wrong bytes. The plan, the
  requested budget and the count of clipped tensors land in `provenance.blr`.
- `cortiq nvg-train --budget-plan FILE`: the plan is applied **before** the
  training — the planned layers are re-encoded (the teacher's weights as the
  encode target, the student's own input Grams as the calibration) and the
  sign training then optimizes the metric of the re-planned payloads. The
  budget of a pole layer no longer has to be extracted after the fact.
  `--budget-gram-cache DIR` reuses the cached Grams
  (`L{layer}.{lead}.{kind}.gram`), `--budget-rowweight` applies the per-head
  row gauge to the re-encoded tensors.
- `docs/BLR_NVG_BUDGET.md`: the measured budget study behind the above — the
  degradation law `Δnll ∝ B^−1.25` (R² = 0.834) on Qwen3.5-0.8B, the
  non-monotone damage, the sign-trained pole layer that a *plain* 1.5-bpw
  encode beats, the allocation by marginal value per byte (−300.7 ppl wiki and
  −343.9 c4 at the same bytes), the composition problem (the per-layer winners
  are not the best model), and the negative result that no local weight/Gram
  metric predicts the end-to-end damage (|r| ≤ 0.4 over 12 predictors).
- Native FP4: the `mxfp4` tensor dtype (id 21; OCP MX FP4 — E2M1 codes plus
  an E8M0 scale per 32 weights, 4.25 bits per weight). `convert --quant mxfp4`
  and `--tensor-quant PATTERN=mxfp4` quantize floats by the OCP rule;
  `convert --quant fp4` is a profile that writes DeepSeek-V4/V4.1 FP4 experts
  byte for byte (codes and scales are copied, no float round trip) and gives
  every other tensor the q4tp profile's choice. NVFP4 (ModelOpt) checkpoints
  decode to every profile. CPU kernels (exact and A8W8, mapped from the file),
  wgpu matvec and batched matvec, and the DeepSeek-V4.1 dynamic GPU expert
  bank on mxfp4 (S8/S16). Readers before 0.8.24 refuse such files
  (`UnknownDtype(21)`).
- `convert --exclude-tensors PATTERNS`: leave tensors out of every output
  (globs over the canonical names), checked against the source index before
  any shard is read and kept by `--resume`; recorded in the provenance.
  `--exclude-tensors 'model.mtp.*'` drops the DeepSeek-V4.1 MTP/DSpark stack,
  which the runtime does not execute (the 1017 `--quant fp4` file: 497.0 GB
  instead of 504.8 GB, under Hugging Face's 500 GB per-file limit).
- `quantize-moe` for DeepSeek-V4.1 (`--codec q4tp|q2tp`, routed and shared
  experts): MoE inputs captured from the V4.1 forward, expert weights decoded
  exactly from the FP4/FP8 checkpoint (streamed one layer at a time), output
  to a new file or `--in-place`. A capture can be saved and reused
  (`CMF_MOE_CAPTURE_DIR`, `CMF_MOE_CAPTURE_ONLY`); the V4.1 prior defaults to
  hidden when experts see fewer rows than that; route-weighted down Hessians
  (`CMF_MOE_ROUTE_W`); the q2tp debias product runs on the GPU in exact f32.
  Before a multi-hour run it checks the GPU, the slots against the codec, the
  free disk space, hole punching for in-place q2tp, and that `--output` is
  not the calibration file; shard downloads are retried for hours.
- DeepSeek-V4.1: `act_quant(o)` of the reference (FP8 E4M3 per 32 values
  before the grouped `wo_a`) behind `CMF_DSV41_O_FP8=1`, bit-identical to the
  reference on the CPU and on the GPU attention tail. Off by default: on the
  1017 weights it measured no gain.

### Changed
- DeepSeek-V4.1 router follows `Gate.forward` exactly: softplus as
  `log1p(exp(x))`, weights normalized by `sum + 1e-20` only for top-k > 1;
  `candidate_source_layer_id = -1` disables candidate pre-filtering (it used
  to fall back to layer 20); a `scoring_func` other than `sqrtsoftplus` is
  refused.
- DeepSeek-V4.1 prompt encoding follows the reference after its tool-result
  fix: images inside tool results keep prompt order, and a turn that holds
  only tool results keeps the calling turn's reasoning.
- DeepSeek-V4.1 GPU expert bank: 16 segments are chosen automatically when
  they hold more experts than 8 (and the adapter supports them), with a retry
  on 8 when the larger bank misses the memory budget;
  `CMF_DSV41_GLOBAL_SEGMENTS=8|16` still forces a family. The bank is capped
  at the model's experts.
- `convert` downloads from the Hub wait out rate limiting and server errors
  (429/5xx: pauses from 10 s up to 2 min, for up to `CMF_HF_BUSY_WAIT_MIN`,
  default 30 minutes), and read `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` when
  `--hf-token` is not given. An anonymous 2-hour streamed conversion used to
  end on a single 429 for its last shard.
- `nvg-bench --layer` accepts the encode target (`NVG_BENCH_W_FROM`), the
  per-head row gauge (`NVG_BENCH_ROWWEIGHT=invE`) and a payload dump
  (`NVG_BENCH_DUMP_DIR`); `NVG_BENCH_CAPTURE_ONLY=1` captures the Grams and
  stops (the capture is a CPU forward, so doing it up front keeps the device
  sweep free of CPU contention). The row gauge now covers the attention
  `q`/`k`/`v` in GQA models (the head count was read from the kv heads).

### Performance
- DeepSeek-V4.1 on a host whose RAM cannot hold the file: the routed experts are
  advised `MADV_WILLNEED` right after the route (the kernel reads them with large
  asynchronous requests instead of page by page) and the Engram tables
  `MADV_RANDOM` (a row lookup no longer pulls a 128 KiB window into the page
  cache). FP4 file, RTX PRO 6000, 188 GB RAM, one long-lived server, three
  different 256-token answers: 16 GB budget 1.96 → 2.71 tok/s and 96 GB budget
  2.58 → 3.61 tok/s, disk reads per token less than half. With every expert
  already cached (one prompt repeated) the advice costs about 7 % (7.2 → 6.7
  tok/s at 16 GB). `CMF_DSV41_WILLNEED=0` and `CMF_DSV41_ENGRAM_ADVISE=0` turn
  them off.

### Fixed
- `import-gguf`: the native importer reads ggml type **41** (`Q1_0`, upstream
  since April 2026) — the 1-bit format of the `Q1_0` models — and carries its
  weights into the `q1` base unchanged: the source's per-128 block scale
  becomes four per-32 groups with the same scale, so no weight moves (the body
  grows from 1.125 to 1.5 bits per weight — the `q1` base is per 32). A row
  that is not a multiple of 128 cannot be re-packed without changing a weight:
  the values are kept, the tensor goes to the requested profile, and the import
  says so.
- `import-gguf`: ggml type **42** is decoded as upstream's `Q2_0` (64-element
  blocks, the codes -1/0/+1/+2). The sparse-ternary format of the still-open
  upstream PR #22836 carried the same number and is now used only when the
  file's own data extent says so — before this, a real `Q2_0` file was
  silently mis-decoded as sparse ternary.
- the `mxfp4` CPU kernel: the A8W8 path now dispatches on `a8w8_enabled()` like every
  other SDOT kernel, so `CMF_SDOT=0` and the float-activation scopes keep the exact
  contract; and its `sdot` asm is compiled with the `neon,dotprod` target feature,
  which the iOS and Android targets need to build at all (0.8.24's FFI jobs failed
  on it: `error: instruction requires: dotprod`).
- `cortiq serve` with a DeepSeek-V4.1 file opens one slot: each slot built its
  own expert slot map over the single per-model GPU expert bank, so with
  several slots (the default on a multi-core host) one slot could compute with
  an expert another had just overwritten.

### Models
- DeepSeek-V4.1-Flash-1017 (no longer published):
  single-file `fp4` (497.0 GB, bit-exact routed experts), `q4tp` (498.8 GB)
  and `q2tp` CMF files.

## [0.8.23] - 2026-10-18

### Added
- `CMF_NVG_PROF=1`: an opt-in step profiler for `nvg-train` (GPU timestamps
  per phase and kernel family, host time inside submits; `=2` drains at each
  phase change). It costs nothing when unset.
- `CMF_TRAIN_CHECKED=1` builds the trainer's shader modules with naga's
  bounds checks and loop bounding (off by default since this release).

### Changed
- `nvg-train` tokenizes its training text with the added tokens recognized
  (`<|im_start|>`, `<think>`, …), so chat-format text trains the real special
  tokens; plain text tokenizes as before.

### Performance
- `nvg-train` on Qwen3.8-27B at 0.55 bpw with `--train-signs` (RTX PRO 6000,
  4096 tokens a step): 4.93 s/step, 831 tok/s (was 21.5 s/step, 190 tok/s;
  mean over the first 14 steps); Qwen3.5-0.8B at 1.0 bpw: about 0.67 s/step (was 4.12). The
  scheduling and buffer changes are bit-identical; the kernel rewrites (GDN
  recurrence, attention on the matrix units, column reductions) pass their
  host-reference tests. On the 27B the metric-only steps 1–10 match the
  0.8.21 losses within 1.5e-4 relative; once signs flip (8,357,769 against
  8,340,655 at the first sign step) the discrete updates amplify last-bit
  differences and the next losses differ by up to 1.5 %. Main
  changes:
  - GatedDeltaNet recurrence forward/backward: state in named registers,
    split by state columns over 32-wide subgroups, shorter live ranges
    (backward 122 → about 10 ms a call on the 27B);
  - column reductions of the blr backward (dh, dℓ, dg, norm gains) in two
    passes and fused with the op that reads the same operand (3.9 → 0.5 s
    a step);
  - causal GQA attention on the matrix units (1.8 → 0.04 s a step);
  - blr GEMMs read the sign bitmaps directly; one staging pass per
    activation for all paths; two-path outputs combined in one pass;
  - optimizer in two dispatches (all gradient norms, all Adam steps) instead
    of one blocking round trip per parameter; no mid-step loss drain;
  - head in 1024-row chunks with persistent buffers, embedding rows as f16
    through a persistent mapped buffer, one set of transient blr buffers for
    all roles (peak device memory on the 27B about 91 GB).

## [0.8.22] - 2026-10-18

### Fixed
- AMD RDNA1/RDNA2 GPUs (Navi 1x/2x, e.g. RX 6600M) on Windows: the process
  exited without an error while compiling the cooperative-matrix GEMM
  (#34). These cards have no matrix units, but recent drivers advertise
  `VK_KHR_cooperative_matrix`; cortiq now leaves cooperative matrices off on
  their device ids and logs it. `CMF_COOP=1` forces them on, `CMF_COOP=0`
  still turns them off everywhere.

## [0.8.21] - 2026-10-18

### Added
- `cortiq nvg-train --train-signs` also trains the signs of the `blr` paths
  (S_U, S_V), not only the metric. Each sign has an int16 straight-through
  latent; the latent gradients G_U and G_V are formed on the matrix units
  inside the reverse sweep and applied there, path by path. The best
  held-out snapshot's bits are exported.
  - `--sign-opt fact-mom` (the default, 4 bytes per sign: the latent plus a
    bf16 first moment, factored second moment), `ref` (12 bytes per sign,
    f32 latent and Adam over a smooth sign, for small models) and `fact`
    (2 bytes, no first moment; it diverged on the 0.8B at every rate tried).
  - `--sign-lr auto` = min(0.15·τ/√steps, 4e-3·τ); `--sign-tau`,
    `--sign-warm`, `--sign-b1/--sign-b2/--sign-eps/--sign-clamp/--sign-hyst`
    and rate guards that halve the sign rate (`--sign-max-step-flip`,
    `--sign-max-total-flip`, and a held-out KL above 1.05× its best at two
    consecutive evaluations).
  - `--topk-cache FILE` keeps the teacher top-k on disk, so a repeated or
    resumed run with the same teacher and data arguments skips the teacher
    pass (the teacher is freed before the student loads either way).
    `--sign-state DIR` saves a resumable
    state every `--sign-state-every` steps, `--resume DIR` continues from it
    (a resumed run is byte-identical to an uninterrupted one);
    `--sign-state-replace` keeps one state on disk instead of two.
- `blr` on the wgpu whole-token graph: decode runs `blr` tensors resident in
  the weight cache, two dispatches per group of up to three tensors of one
  input (q|k|v, qkv|z; gate|up apply the activation in stage U), with no
  limit on paths × rank. `CMF_BLR_GRAPH=0` restores the per-operation path,
  `CMF_BLR_LV=32|128|256|512` pins the stage-V lane set.

### Performance
- `blr` decode (RTX PRO 6000, `bench --core`): Qwen3.8-27B NVG 0.55 bpw
  73.7 tok/s (not measured on 0.8.20, where every FFN tensor exceeded the old
  kernel's paths × rank limit and ran on the CPU; about 1 tok/s expected);
  Qwen3.5-0.8B NVG 1.0 bpw 346.5 tok/s (q8_2f 352.8; 3.9 on the 0.8.20
  per-operation path, measured on a shared card). The 0.8B greedy text and
  perplexity are identical to the per-operation path.
- Sign training on Qwen3.5-0.8B at 1.0 bpw (same 1 M tokens, schedule and
  held-out windows as metric-only training; WikiText-2 and C4 at 512-token
  windows on the dense expansion):

  | training | held-out KL | WikiText-2 16×512 | WikiText-2 64×512 | C4 64×512 | signs flipped |
  |---|---:|---:|---:|---:|---:|
  | metric only | 2.005 | 135.84 | 134.54 | 182.03 | 0 |
  | metric + signs, `fact-mom` | 1.449 | 80.35 | 78.93 | 116.58 | 0.90 % |
  | metric + signs, `ref` | 1.445 | 80.27 | 79.07 | 116.84 | 0.89 % |

  A sign step costs 8.5 % over a metric-only step. The 0.8B greedy text is
  still not coherent at 1.0 bpw after 1 M tokens.
- Sign training on Qwen3.8-27B at 0.55 bpw, the same A/B (same untrained
  file, 1 M tokens, schedule, seed and held-out windows; q8_2f teacher;
  perplexities on the dense expansion, 512-token windows; one RTX PRO 6000,
  83 GB, 21.9 s per 4096-token step):

  | training | held-out KL | WikiText-2 12×512 | WikiText-2 64×512 | C4 64×512 | docs 32×512 | code 32×512 |
  |---|---:|---:|---:|---:|---:|---:|
  | q8_2f (teacher) | — | 8.48 | 8.37 | 12.51 | 7.97 | 4.11 |
  | metric only | 2.514 | 48.31 | 55.09 | 89.70 | 192.46 | 68.91 |
  | metric + signs, `fact-mom` | 1.663 | 31.86 | 35.90 | 60.88 | 148.18 | 30.11 |

  0.91 % of the 12.96 G signs change. Raw completions get some facts right
  but repeat; chat mode still collapses, so the file is not a working model.

## [0.8.20] - 2026-10-18

### Added
- `cortiq quantize-gptq --codec q2tp` GPTQ-rounds the converter's q2tp
  profile: gate/up are GPTQ'd into q2tp and every other linear into q4tp.
  A q4tp or q2tp `--tensor-quant` override stays GPTQ (an escort).
  - Two rung rules: `--q2tp-rule placed` (the default; the ladder sits at
    the H-weighted MSE-optimal group scales, with a full 31-rung search) and
    `cortiq` (the q4tp rule on the 4-level grid). `--q2tp-rule-tensor` sets
    the rule per tensor. `--act-order` is also available.
  - `--q2tp-debias on|off` (default `on`) removes each row's output
    shrinkage in the calibration metric at zero bits. `--q4tp-debias`
    (opt-in) does the same for q4tp tensors.
  - The output bytes do not depend on the thread count. Same layout, reader
    and kernels.
- Calibration for `quantize-gptq --codec q4tp|q2tp`:
  - `--calib` can be repeated as `PATH=SHARE` to mix corpora; `.jsonl`
    input is accepted.
  - Text is read in budgeted prefixes, not whole files.
  - Hessians are captured only for the linears GPTQ will quantize.
  - `--calib-chunk-layers N` bounds Hessian RAM by capturing N layers per
    pass.
  - The Hessian cache is read one group at a time.

- `cortiq dequant --dtype raw` writes a tensor's encoded payload verbatim and
  `cortiq patch-tensor --raw` stores an already encoded payload verbatim
  (length checked by the reader's own rule, hashes recomputed).
- `tools/quant/`: metric genesis (`metric_refit.py`: KL-to-teacher training of
  the f16 row fields and norm gains of a real CMF, codes untouched), escort
  (`escort.py`: per-tensor sensitivity water-filled into a bpw budget) and an
  exact perplexity evaluator (`ppl.py`), for the llama family and the
  `qwen3_5` hybrid, with layer streaming for 27B-class models on one GPU.
  MiniCPM5-2B q4tp, GPTQ-32k + H-metric refit: 19.56 → 19.13 after genesis
  (bf16 18.89).
- CMF dtype 20 `q1g`: 1-bit signs with one f16 scale per 128-weight group
  (1.125 bpw), sign and scale planes. `cortiq requant --quant q1g` repacks a
  `q1` file of a natively 128-grouped 1-bit model losslessly; a group whose
  four tile scales are not byte-identical refuses the run unless
  `--allow-tol`. `--quant q1` writes `q1` back exactly. Bonsai-1.7B: file
  334.2 → 253.8 MB, PPL 28.3705 on both (393 of 13.4 M groups take the mean
  of their four f16-rounded scales, −9.3e-8 nats/token). Kernels on CPU, wgpu
  and Metal return q1's f32 bit for bit on uniform scales; CPU decode is
  ~2× q1 on x86 (group-level reduction), GPU decode equal or better. The
  Metal kernels are checked on an M4 by `tools/metal_q1g_parity.swift`
  (their scale step is an explicit `fma`: fast math otherwise folds the
  pair's shared scale and drifts from q1 by rounding); the Metal host path
  has not been run on a Mac yet.

- GPTQ on the GPU in `cortiq quantize-gptq` (q4tp and q2tp): calibration
  through the batched prefill with the Hessians accumulated on the device
  (packed upper triangle in f32; the inputs that q/k/v, gate/up and the GDN
  projections share are deduplicated by content hash), the fold operator
  (equilibrated blocked Cholesky and triangular inverse) and the q4tp/q2tp
  column sweeps on the device. It is the default where a wgpu adapter is
  present outside macOS; `CMF_GPTQ_GPU=0` keeps the host path. The batched
  prefill runs the GatedDeltaNet recurrence as a chunked scan, bit-identical
  to the per-step recurrence (`CMF_GDN_SCAN=0` restores it).
- `cortiq quantize-moe CALIB.cmf --hf REPO --output OUT.cmf`: GPTQ for every
  expert of a Qwen3.8-Flash-Next-class MoE (`qwen4_exp`), gate/up into q2tp
  and down into q4tp, on the GPU. The calibration model (the q4tp file) runs
  its ordinary device frames and each layer frame copies its MoE input and
  router logits; the bf16 expert shards are fetched one layer at a time.
  Experts routed fewer tokens than their input width get a layer-wide prior
  in both input Hessians (`CMF_MOE_PRIOR`); the shared expert sees every
  token. `--patch-shared FILE` re-encodes only the shared experts of an
  existing output in place.
- CMF dtype 19 `blr`: a linear layer stored as one or two binary low-rank
  paths `diag(h)·S_U·diag(ℓ)·S_Vᵀ·diag(g)` (the factorization layout of
  LittleBit, Lee et al., NeurIPS 2025), with CPU and wgpu kernels that never
  materialize the weight. `cortiq convert --quant blr --bpw B` encodes it
  with `--blr-method nvg` (the NVG encoder: activation-whitened sign
  topology, closed-form metric, exact discrete sign refinement; on the GPU
  with `--blr-device gpu`) or `dual-svid` (LittleBit's data-free
  initializer, as a baseline). `cortiq nvg-bench` profiles one tensor.
  The NVG encoder runs on the GPU by default where a wgpu adapter exists
  (`--blr-device auto|cpu|gpu`; Qwen3.8-27B gate projection at 0.55 bpw:
  23.6 s against 2254 s for the f64 CPU encoder, same error). Its
  calibration is layer-streamed: each window keeps the hidden state after
  the layers already encoded, so a layer costs one pass of the layer below
  and one of itself; `CMF_NVG_RESUME=FILE` resumes an interrupted
  conversion from its work file.
- `cortiq requant --quant blr-q8_2f` expands every `blr` tensor to a dense
  q8_2f weight, so a `blr` model's perplexity runs on the dense paths.
- `cortiq nvg-train STUDENT --teacher T --calib …`: distillation of a `blr`
  model's metric (h, ℓ, g and the norm gains) against the teacher's top-k
  next-token distribution, entirely on the GPU (GatedDeltaNet forward with
  full BPTT, flash-style attention, matrix-unit GEMMs, layer checkpointing).
  The metric scales take Adam steps relative to their magnitude (ℓ carries
  the weight's amplitude, h and g sit near 1); the head is held in
  vocabulary slices so a 248k-entry head fits the 2 GiB storage-binding
  limit; uploads are flushed per layer so a 27B teacher loads.

### Fixed
- A GPU driver that crashes while compiling a shader (reported on an AMD
  Radeon RX 6600M under Windows, infosave2007/cmf#34) used to end the run
  without a message. `CMF_GPU_TRACE_PIPELINES=1` now names every startup
  pipeline before the driver compiles it, and the pipeline-cache line says
  how to find the shader and that `CMF_GPU=0` runs on the CPU.

### Changed
- The q2tp encoder (`convert --quant q2tp` and every other q2tp writer)
  now places each row ladder at the per-group MSE-optimal scale, searches
  all 31 rungs, and removes the resulting output shrinkage through the row
  `lo`. This needs no data and no extra bits, and the reader and kernels are
  unchanged. `CMF_Q2TP_ENCODER=v1` restores the previous encoder byte for
  byte.
- The GPTQ fold operator runs on several threads and gives bit-identical
  results. The Hessian groups in flight are capped by the RAM left
  (`CMF_GPTQ_MEM_GB` overrides), and a calibration pass whose Hessians
  cannot fit in RAM is refused with a `--calib-chunk-layers` that does.

- The q2tp/q4tp output debias in `quantize-gptq` and `quantize-moe` takes
  `H·w` for all rows from one f32 GEMM `W·H` instead of per-row f64 sums
  (1.5 T multiply-adds for a 27B down projection); the f64 form stays as the
  reference. `sgemm_public` on x86 runs matrixmultiply.
- The host RAM guard of `quantize-gptq` applies to host Hessians only; the
  default GPU calibration keeps them on the card.

### Performance
- MiniCPM5-2B, q2tp profile with head and embeddings q8_2f (1.31 GB),
  WikiText-2 test, 160 × 512 windows:

  | method | ppl |
  |---|---:|
  | bf16 reference | 18.89 |
  | `convert --quant q2tp`, before this release | 206.6 |
  | `convert --quant q2tp` (v2 encoder) | 89.5 |
  | `quantize-gptq --codec q2tp`, 32k tokens, cortiq rule | 37.7 |
  | the same, placed rule | 31.3 |
  | placed rule + debias (the defaults) | 27.8 |

- `--codec q4tp` on the same 32k calibration gives 19.62, against 20.23
  for the shipped 2048-token recipe.
- Details are in `ENGINEERING.md`.
- Qwen3.8-27B on one RTX PRO 6000, perplexity on the batched prefill path
  (WikiText-2 12×512 / 64×512, C4 64×512, docs 32×512, Rust source 32×512):

  | file | size | wiki12 | wiki64 | C4 | docs | code |
  |---|---:|---:|---:|---:|---:|---:|
  | q8_2f | 27.38 GB | 8.477 | 8.372 | 12.510 | 7.965 | 4.106 |
  | q4tp, converter | 14.27 GB | 8.794 | 8.707 | 13.026 | 8.285 | 4.213 |
  | q4tp, GPU GPTQ (65,536 tokens, 21 min) | 14.26 GB | 8.707 | 8.572 | 12.787 | 8.165 | 4.179 |
  | q2tp, converter (v2 encoder) | 11.42 GB | 12.137 | 12.460 | 16.635 | 11.643 | 5.519 |
  | q2tp, GPU GPTQ (131,072 tokens) | 11.41 GB | 9.574 | 9.506 | 14.057 | 9.573 | 4.627 |

- Qwen3.8-Flash-Next q2tp (`quantize-moe`, 262,144 tokens, 84 min on one
  RTX PRO 6000) against the converter's q2tp: Rust source 1,536 tokens
  4.438 vs 4.763, WikiText-2 12×512 6.063 vs 7.359, Rust source 32×512
  5.575 vs 5.426 (q4tp: 4.111, 5.428, 4.983).
- `blr` at 1.0 bpw on Qwen3.5-0.8B (WikiText-2 16×512, q8_2f 24.27): NVG
  656.4 (CPU encoder) / 672.5 (GPU encoder), dual-svid 2,719,570, all
  without training; after `nvg-train` on 1 M tokens 135.8. CPU and wgpu
  kernels give the same perplexity. The greedy text of that 0.8B file is
  still not coherent: `blr` decode in this release runs on per-operation
  device kernels and is slow (2–4 tok/s on the 0.8B).
- Qwen3.8-27B to `blr` at 0.55 bpw (NVG on the GPU, 32,768 calibration
  tokens): 4.89 GB file (0.547 bpw over the 24.1 B encoded weights, 0.626
  over all layer projections), 3.5 h on one RTX PRO 6000; WikiText-2
  12×512 perplexity 148.6 before training (q8_2f 8.48).

## [0.8.19] - 2026-10-15

### Added
- `cortiq compact --execution-order` writes a verified CMF with tensor payloads
  grouped in execution order (layer → expert → gate/up/down), so a bounded
  selected-view MoE pager has a compact physical layout to target. The normal
  compactor keeps its existing layout contract.
- `cortiq convert --dspark-sidecar` validates and writes the published
  MiniCPM-V 4.7 35B-A3B DSpark checkpoint as a separately hash-bound sidecar
  (`q4tp`, `q8_2f`, or f16). This release does not run that sidecar and makes
  no speculative-decoding speed claim.
- MiniCPM-V 4.7 35B-A3B `q4tp` has an opt-in exact Vulkan dynamic MoE-tail
  (`CMF_MINICPM_DYNAMIC_TAIL=1`, with `CMF_SDOT=0`): a bounded resident expert
  bank serves warm routed experts while cold routed experts complete on CPU.
  Router decisions, top-8 weights, and the shared expert are unchanged; an
  admission, slot-map, or GPU-frame failure falls back to the ordinary exact
  CPU MoE path.

### Changed
- The experimental native Metal selected-MoE path (`CMF_METAL_SPARSE_MOE=1`)
  now binds bounded page-rounded no-copy views for the selected q4tp expert
  matrices instead of a full-model mmap view. It remains opt-in and declines
  safely to the CPU path on an admission or completion failure.

### Performance
- On one RTX 4090/Vulkan host, the opt-in MiniCPM q4tp profile generated 512
  greedy tokens at 23.8, 24.3, and 23.8 tok/s (first token 18.1, 17.9, and
  17.9 s). A 16-token greedy gate matched text and all 16/16 argmaxes against
  the ordinary path; max |Δlogit| was 4.00543212890625e-05. These are scoped
  hardware measurements, not a general performance guarantee.

## [0.8.18] - 2026-10-14

### Added
- `cortiq convert --also-output QUANT=PATH` writes multiple independently
  quantized CMF files from one streamed checkpoint pass, avoiding a second
  source download and decode.

### Fixed
- MiniCPM-V 4.7 text-backbone conversion now reads the nested Qwen3.5
  decoder contract: zero-centered RMSNorm and renormalized top-k routing.
  It omits the unsupported vision merger with the vision tower instead of
  storing unread payloads, excludes the advertised-but-absent MTP head from
  the CMF header, and uses GPU-compatible mixed q4tp/q8_2f policies for the
  35B-A3B MoE and the 1B dense sibling.
- Wgpu now reserves graph headroom for q4tp-majority routed-MoE stacks, as
  it already does for q8_2f-majority files. Oversize models use a safe GPU
  layer prefix instead of exhausting 24 GB Vulkan/Metal devices during
  graph setup; dense q4tp models retain the full-budget path.
- Native Metal graph failures now include the underlying `MTLCommandBuffer`
  `NSError` code and description, so memory pressure and resource failures
  can be diagnosed without treating them as a silent fallback.
- Native Metal declines a whole-token MoE graph before it binds an mmap that
  already exceeds the device's recommended working set; generation takes the
  safe per-operation route instead of failing after partial graph admission.

## [0.8.17] - 2026-10-12

### Fixed
- `cortiq serve` with more than one slot (the default is a quarter of the
  cores, 1–4) corrupted concurrent requests on the GPU. Every op on a device
  shares the context's scratch buffers, and most ops released the scratch
  lock before they encoded, submitted and read back, or handed a pooled
  buffer to the next step of a keep chain. Two slots decoding at once
  computed on each other's operands. Spark-X2.5-4B on an RTX PRO 6000, 75 real prompts, 4 slots,
  4 concurrent clients: 59 of 75 completions were garbage, or the server
  panicked with `Buffer 'ca-stage' is still mapped` when the keep chains were
  off. Device ops now take a per-device, re-entrant op gate: 0 of 75 bad, every
  answer identical to the 1-slot run, and the 4 concurrent clients finish in
  54 s against 75 s sequential.
  On an RTX 2000 Ada (Vulkan), 8 overlapping Spark requests on 4 slots: 8/8
  corrupted in 0.8.16, 0/8 in 0.8.17. Greedy text is byte-identical and
  perplexity unchanged on Spark-X2.5-4B, MiniCPM5-2B, humanizer 12B and
  Qwen3.8-Flash-Next; decode speed within ±0.5 % (interleaved A/B on
  MiniCPM5-2B: 64.7 → 64.6 tok/s).

### Added
- `cortiq skill bake` bakes Spark-X2.5 (exact-erf GELU, sliding-window
  attention with local RoPE, the per-head output gate) and answer-span skills.
  The loss covers the assistant's answer only (`--record-start`,
  `--answer-after`, `--answer-end`; `--drop-oversize` leaves out records
  longer than the chunk).
- New `skill bake` flags:
  - `--soft-fold` folds σ(m) into `down_proj` (Patent 2, Soft-Fold);
  - `--no-defrag --mask-name` ships the mask as a task-mask catalog entry
    instead of cutting the FFN;
  - `--mask-from` starts from, or measures, a saved mask;
  - `--checkpoint-dir` writes the mask logits at every evaluation;
  - `--length-buckets` pads records to the smallest of four widths and
    batches equal lengths;
  - `--fcd-attn` makes Phase B also train the attention projections, the
    head gate and both norm gains.
- Held scores of answer-span bakes grade whole verdicts: a question counts
  only when every token of its JSON value is the argmax. `--held-tags <jsonl>`
  reports per-family verdict accuracy and gates checkpoints on its macro
  mean.
- New `skill bake` environment variables:
  - `CMF_BAKE_B_TAKE_LAST=1` ships the prescribed FCD steps as trained;
  - `CMF_BAKE_SKIP_BASELINE=1` skips the backbone pass when only a supplied
    mask is measured;
  - `CMF_BAKE_A_STRICT=0` runs Phase A on the tensor-core chains;
  - `CMF_BAKE_EVAL_TOKENS` bounds a held-out pass;
  - `CMF_BAKE_QDEBUG=N` prints gold against argmax tokens.

### Performance
- `skill bake` runs on the GPU: the Phase-A mask gradient and the attention
  backward run on the device, host norms and adds are pooled, and records
  are length-bucketed. A Spark-X2.5-4B answer-span step (batch 4, records of
  at most 2048 tokens) went from 27 s to 2.4 s on an RTX PRO 6000.

## [0.8.16] - 2026-10-11

### Added
- humanizer (`jialinyyzz/humanizer`, a Gemma-4 12B rewriting fine-tune,
  Apache-2.0) in CMF: text model only, the authors' completion prompt as the
  file's chat template (`run --prompt` and `/v1/chat/completions` build
  exactly `BOS + instruction + draft.strip() + "\n\n### Rewritten:\n\n"`,
  system and earlier turns ignored), and their sampling as file defaults.
- `cortiq convert --sampling temperature=…,top_p=…,top_k=…,min_p=…,repetition_penalty=…`
  records a model's recommended sampling in the header
  (`provenance.sampling`, shown by `cortiq info`); `run` and `serve` start
  from it, flags and request fields still override it.
- `cortiq serve`: `top_k` (0 or negative = off) and `min_p` request fields on
  `/v1/chat/completions` and `/v1/completions`, llama.cpp's
  `repeat_penalty` as an alias of `repetition_penalty`, `top_p`/`seed` on
  `/v1/completions`.
- `convert --sampling … ,max_tokens=N`: a file's default completion budget.
  `cortiq serve` takes the request's `max_completion_tokens`, else its
  `max_tokens`, else the file's, else 256 (a rewrite of a 950-token draft
  runs ~930 tokens; the humanizer files carry 2048).

### Performance
- Gemma-4 dense models run on the wgpu whole-token graph: per-layer head
  width (512-wide global layers over 256-wide sliding ones), the scale-less
  V norm, sandwich norms and the layer scalar. humanizer q8_2f on an RTX PRO
  4000: decode 7.2 → 31.7 tok/s (`bench --core`), logits against HF
  transformers (bf16) on 5,320 prompt positions: top-1 97.7 %, KL 2.1e-3.
  Gemma-2/3 keep the per-op path until measured the same way.
- tanh-GELU (`gelu_pytorch_tanh`) in the device FFN kernels: Gemma dense
  FFNs run on the card in decode and prefill instead of the host.
- Top-p without top-k samples from the head of the distribution instead of
  sorting the vocabulary every token (exact; ~40 ms a token at a 262k
  vocab), and from the 256 largest logits when the nucleus closes inside
  them (humanizer q8_2f sampled decode in `serve`: 21.8 → 24.7 tok/s;
  `CMF_NUCLEUS_SPARSE=0` keeps the dense chain). Gemma's final-logit
  soft-capping runs on the worker pool.
- Gemma-4 prompts ride the batched wgpu graph (128-row chunks): token-axis
  Q/K norm + RoPE with the V norm, ring KV append, a blocked causal attend
  (eight tokens a workgroup, sliding and 512-wide global layers), the
  sandwich norms and layer scalar, tanh-GELU, and a register-blocked q8_2f
  prompt GEMM (exact f32). humanizer on an RTX PRO 4000, 1000-token prompt,
  medians of three interleaved with the previous build: q8_2f 90.1 → 392.5
  tok/s (TTFT 10.8 → 2.55 s), q4tp-ffn 138.2 → 429.9 tok/s (TTFT 6.9 →
  2.3 s). Teacher-forced top-1 along the HF reference unchanged (EN 99.70 %,
  ZH 99.34 % on the rewrites); greedy rewrites identical. `CMF_G4_BATCH=0`
  keeps the chunked host prefill, `CMF_G4_MM=0` the eight-row q8_2f arm.
- Gemma-4 decode past 256 positions: a GQA-shared split attend (eight query
  heads a workgroup over 64-position chunks, 512-wide heads) instead of one
  workgroup per head re-reading the window; the sandwich residual is one
  dispatch (bit-identical). Decode at a 1000-token context: q8_2f 28.3 →
  32.0 tok/s, q4tp-ffn 36.4 → 42.8. `serve`, a 957-token draft rewritten end
  to end with the authors' sampling: q8_2f 48.7 → 36.4 s (TTFT 11.2 →
  2.4 s), q4tp-ffn 36.9 → 28.9 s (TTFT 7.5 → 2.2 s). `CMF_G4_DEC=0`,
  `CMF_G4_FUSE=0` roll back.
- First use of a model on wgpu no longer copies every uploaded tensor into
  a RAM tier that is off (`CMF_RAM_TIER_MB` unset): the copies were dropped
  unread and cost ~9 s on a 12 GB file. Staged uploads copy on up to eight
  threads with two chunks in flight (`CMF_GPU_UPLOAD_THREADS`). humanizer
  q8_2f one-shot `run`: first token 17.9 → 4.1 s.
- `cortiq serve` skips the per-token confidence softmax no endpoint reports
  (`CMF_SERVE_CONFIDENCE=1` keeps it).

- Metal runs Gemma-4 (the humanizer 12B) on the token graph and in the
  chunk prefill: 512-wide global layers, scale-less V norm, sandwich norms,
  the layer scalar and tanh-GELU (`gpu_metal/gemma4.rs`; `CMF_METAL_GEMMA4=0`
  and `CMF_METAL_GEMMA4_CHUNK=0` turn them off). Mac mini M4: q8_2f decode
  4.3 → 6.6 tok/s, q4tp-ffn 4.4 → 8.5; a 1000-token prompt 25–28 → 14–15 s
  to the first token. Perplexity equals the CPU (q8_2f 5.665, q4tp-ffn
  5.869); greedy text is identical to the strict CPU.

### Fixed
- `cortiq serve` no longer prints the first chat message (the user's text)
  to stderr on every request.
- `cortiq serve` `/v1/completions` prepends the tokenizer's BOS to a raw
  prompt, as `run --raw` and the chat template do. A Gemma prompt reached
  the model without `<bos>` (the humanizer's raw prompt: 437 ids instead of
  438, and a rewrite that differed from the chat endpoint's).

## [0.8.15] - 2026-10-10

### Added
- EmbeddingGemma 2 (`google/embeddinggemma-2`, Apache-2.0) in CMF. Text,
  images, video, audio and inputs that mix them share one 768-d space.
  - `cortiq convert` packs the text, vision and audio towers into one file:
    - `q8_2f`, 798 MB, the default;
    - `q4tp`, 647 MB: the text tower stays q8_2f, and the vision MLPs and
      audio feed-forward layers are 4-bit (`--tensor-quant` recipe on the
      model card);
    - `bf16`, 1.52 GB.
  - Matryoshka truncation to 768/512/256/128 with re-normalization.
  - The model's task prompts by name (search query, document with title,
    question answering, fact checking, code retrieval, classification,
    clustering, sentence similarity).
  - Images use the processor's resize and its 70–1120 soft-token budget.
    Video is sampled at 1 frame/s through ffmpeg. Audio is mono 16 kHz,
    resampled when needed, at 25 tokens/s.
  - `cortiq embed` for text, `--image`, `--video` and `--audio`.
  - `POST /v1/embeddings` in `cortiq serve`: OpenAI-compatible (`input`
    as a string or an array, `dimensions`, `encoding_format`), plus prompt
    names and media inputs. Concurrent requests are batched into one
    forward pass.
  - Cosine against the float32 reference:
    - `bf16`: 1.0000000 for every modality;
    - `q8_2f`: worst 0.99975 for text, images and audio, 0.99914 for video
      decoded by ffmpeg.
  - On Metal the text encoder and the vision layers run on the GPU. Mac
    mini M4, `q8_2f`:
    - 232 short texts/s;
    - 15 ms for one query;
    - 0.84 s for one image at 280 tokens;
    - a 30 s clip at 55× real time.
  - Elsewhere the GEMMs use the `matrixmultiply` crate (new dependency).
- The SentencePiece BPE tokenizer works on token ids: 66× faster, with
  identical ids.

### Changed
- Dense models on Vulkan: prompt ingest and decode kernels.
  - Changes:
    - 128-row prefill chunks (`CMF_BATCH_K`);
    - token-axis gated attention (`CMF_ATTN_BT`);
    - a register-blocked, pipelined q4tp GEMM (`CMF_Q4MM_R`);
    - warp-per-row q4tp decode matvecs (`CMF_MV_SG`);
    - a subgroup GDN step (`CMF_GDN_SG`).
  - Qwen3.8-27B on an RTX 3090, compared with 0.8.14:
    - prompt ingest 51 → 196 tok/s;
    - time to first token 19.6 → 5.1 s at 1000 tokens and 81 → 20.5 s at
      4000;
    - plain decode 31.4 → 36.9 tok/s;
    - speculative decode 55.9 → 60.3 tok/s.
  - Greedy text and perplexity are unchanged.
- Qwen3.8-Flash-Next device path on Vulkan:
  - Changes:
    - the cold experts of a prompt frame are admitted in one parallel batch
      (`CMF_QWEN_ADMIT_BATCH`), and the cold pass is sized to the frame
      (`CMF_QWEN_COLD_K`);
    - expert uploads go through the queue. `CMF_QWEN_STAGE_MB` now
      defaults to 0; `256` restores the pinned ring;
    - workgroup-argmax routing (`CMF_QWEN_ROUTE2`);
    - single-token f16 pairs (`CMF_QWEN_PAIR1`);
    - subgroup twins of the q8_2f matvec, the GDN step and the expert
      kernels (`CMF_QWEN_Q82SG`, `CMF_GDN_SG`, `CMF_QWEN_GU4W`,
      `CMF_QWEN_DN4S`). They keep the summation order.
  - RTX 3090, full card, compared with 0.8.14:
    - plain decode 46.9 → 49.4 tok/s;
    - speculative decode 33.9 → 40.3 tok/s;
    - prompt ingest at ~1000 tokens 40.7 → 56.3 tok/s;
    - time to first token 13.1 → 10.2 s at 1000 tokens and 28.4 → 22.5 s
      at 2000.
  - Greedy text is byte-identical, with and without speculation.
- Qwen3.8-Flash-Next expert admission on Vulkan, second pass:
  - a persistent pool of 16 admission threads reserves and fills a
    frame's cold experts in one pass;
  - an optional host-memory expert tier on Linux: system-memory buffers
    the card pulls by DMA, instead of CPU writes through the 256 MB BAR
    window. It is off by default. `CMF_QWEN_HTIER_MB=auto` or a size in
    MiB turns it on; it pins at most half of the memory the process can
    take.
  - RTX 3090, compared with the first pass:
    - plain decode at a 16 GB budget 30.0 → 34.6 tok/s, at 12 GB
      17.5 → 22.1 tok/s;
    - prompt ingest at ~1000 tokens on the full card 57.7 → 67.5 tok/s;
    - time to first token at 2000 tokens 25.3 → 20.8 s.
  - `CMF_QWEN_ADMIT_THREADS=0` restores the per-frame threads.
  - Greedy text is byte-identical, with the tier on and off.
- Mellum2.1 `q8_2f` file (8-bit experts) on the Vulkan token and batch
  graphs. Both took only 4-bit experts, so this file ran every op on its
  own, with attention on the host.
  - New `gpu_wgpu/moe_q82.rs`. Each expert's input is multiplied by that
    expert's own column field, as on the host.
    - Decode: warp-per-row gate/up with SiLU and a weighted down. The
      top-k selection is folded in, and an f32 router runs one warp a row.
    - Prefill: expert-grouped GEMMs of up to 16 entries a group, with
      128-row chunks for q8_2f MoE.
  - `CMF_MOE_Q82=0` restores the previous path.
  - RTX 3090:
    - decode 4.1 → 139.9 tok/s;
    - 4000-token prompt 547 tok/s, TTFT 7.3 s, decode at that depth
      132.5 tok/s.
  - Greedy text is byte-identical to the strict CPU. Perplexity at 2048
    tokens: wiki 7.183 (CPU 7.180), code 3.153 (3.146). The code gap
    starts at a routing near-tie. The q4tp graph route diverges at the
    same place.
  - Decode needs 32-lane subgroups (NVIDIA). Other GPUs keep the per-op
    decode with the grouped prefill.
- Mellum2.1 `q8_2f` file (8-bit experts) on the Metal graphs. The decode
  graph and the MoE chunk prefill took only 4-bit experts, so this file ran
  every op on its own, slower than the CPU.
  - New q8_2f expert kernels (`gpu_metal/moe_q8.rs`). Each job reads its
    own row scales and column field from the file.
  - The chunk attention of q8_2f MoE layers uses f32 tiles. With half
    tiles, perplexity drifted 0.36 %.
  - `CMF_METAL_MOE_Q8=0` restores the previous path.
  - Mac mini M4:
    - decode 10.7 → 35.6 tok/s;
    - 3000-token prompt 110 → 318 tok/s, TTFT 27.7 → 9.8 s.
  - Greedy text matches the strict CPU (one routing near-tie on a short
    chat prompt). Perplexity equals the CPU: wiki 7.180, code 3.146.
- Mellum2.1 12B-A2.5B Thinking runs on the GPU graphs.
  - 0.8.14 refused it on both graphs (scaled RoPE; a MoE without a shared
    expert), so every op ran on its own and attention ran on the CPU.
  - Vulkan, RTX 3090, `q4tp` file:
    - decode 150 tok/s, 4.0 in 0.8.14;
    - 4000-token prompt: 382 tok/s, TTFT 10.5 s (164 s).
  - Metal, M4:
    - decode 46.8 tok/s, 30.5 in 0.8.14;
    - 3000-token prompt: 413 tok/s, TTFT 7.3 s. 0.8.14 crashed at that
      length.
  - Greedy text matches the strict CPU, byte for byte on Vulkan and up to
    near-ties on Metal. Perplexity matches the CPU on both: 7.407.
- Vulkan, for the per-layer YaRN amplitude of the global layers:
  - row-blocked q4tp MoE kernels (`CMF_MOE_R4`);
  - the top-k selection folded into the expert pass (`CMF_MOE_FOLD`);
  - a subgroup gate/up kernel (`CMF_MOE_SG`), from a CUDA Rust experiment
    ported to WGSL;
  - expert-grouped prefill MoE (`CMF_MOEG`);
  - per-layer-geometry attention:
    - GQA-shared and staged-V (`CMF_ATTEND_XG`);
    - batched prefill (`CMF_ATTEND_XB`);
  - fused RoPE+append (`CMF_ROPE_KV`);
  - Q/K/V in one dispatch (`CMF_MV3`);
  - a warp-per-row q8_2f matvec (`CMF_Q82_SG`).

  Each switch set to `0` restores the previous path.
- Metal:
  - the YaRN amplitude in every rotation kernel (1.0 runs the original
    ops);
  - routed-only MoE on the decode graph;
  - MoE chunk prefill;
  - four-row q8_2f matvec, simdgroup top-k and a fused gate|up|SiLU expert
    pass for MoE plans (`CMF_METAL_MOEFAST`, `CMF_Q8_R4`).
- Release check against 0.8.14 (greedy text, byte for byte):
  - Vulkan, RTX 3090: Spark-X2.5 4B/1.7B q8_2f/q4mix, Qwen3.8-27B,
    Qwen3.8-Flash-Next (plain and MTP) and MiniCPM5 q8_2f/q4tp are
    identical. Mellum q4tp equals the strict CPU.
  - Metal, M4: Spark-X2.5, MiniCPM5, Granite-4.2-3B, Qwen3.5-4B and
    Nanbeige4.2 are identical.
  - The id-level tokenizer gives the same ids on every model's tokenizer.

### Fixed
- Metal per-op MoE block: every expert job read the last job's staged
  gate/up input. This was harmless for q4 experts and wrong for q8_2f ones,
  whose input carries the expert's column field. It was present in 0.8.14.
  - Mellum with 8-bit experts, wikitext ppl: 7.390 → 7.211, which equals
    the CPU.
- Metal MoE chunk prefill: the half-precision staging of the down GEMM
  overflowed on Mellum's activations (up to 2.8e5) and gave NaN
  perplexity. Large rows are now pre-scaled.
- macOS host prefill: parallel expert workers shared device buffers and
  raced, so the same prompt gave different logits run to run. They now run
  on the CPU.
- Metal chunk prefill: dense layers with a q8_2f FFN keep the host walk, as
  in 0.8.14.

## [0.8.14] - 2026-10-08

### Added
- Mellum2.1 12B-A2.5B Thinking CMF conversion support, preserving the
  upstream dual RoPE profiles (full-attention YaRN and local sliding RoPE),
  the three-sliding/one-full attention schedule, top-8 routing, and tokenizer
  and chat-template metadata. The release model card includes artifact
  provenance and measured CPU results; it does not claim unverified full-model
  GPU throughput or broad quality parity.
- A focused top-8 Q4TP MoE kernel correctness test for the Vulkan/wgpu and
  native Metal paths.

## [0.8.13] - 2026-10-05

### Changed
- Oracle PII redaction is off by default: `oracle.redact_pii` defaults to
  `false` (was `true`), so the state, instructions and criteria leave as
  asked and no question gets `pii_redacted`. Its secret-like pattern also
  rewrote tool names, slugs and chemical names: a Decision Index run sent
  10,225 questions to the oracle with such words replaced by `[REDACTED]`.
  `"oracle": {"redact_pii": true}` in `--decision-config` (or
  `--oracle-config` of `decision learn`) turns it back on, unchanged, and
  `cmf.allow_pii_egress` still skips it per request. `cortiq decide
  --oracle` has no configuration, so it sends the text as written
  (ORACLE.md "What leaves the machine").

### Fixed
- Single flight with the reasoning on: a follower waited one call's deadline
  plus `deadline_s` (120 s with the default deadlines), but the leader's
  reasoning call and the direct call after a failed one are each bounded by
  the call's deadline (180 s together). When the direct call came late, the
  follower got "single-flight wait timed out" while its leader still
  answered. It now waits for both calls
  (`2 · (deadline_s + reasoning_deadline_s)`).
- Oracle budget: a call OpenRouter refused before any model ran — HTTP
  400, 401, 402, 403, 404, 413, 422 or 429 without a cost, or a prompt over
  the model's context (`context_length`) — releases its reservation instead
  of being charged it. Each refusal used to cost its full reservation, so a
  burst of rate limits or over-long items could exhaust `budget_usd` with
  nothing billed. A timeout, a lost connection or a 5xx without a cost is
  still charged its reservation. `refused_cost` (oracle status, `cortiq
  decide --oracle`) now counts the released reservations and is no longer
  part of `spent`; a restarted server replays the ledger the same way (a
  `context_length` refusal used to count as possibly billed after a
  restart).
- Decision docs: the System One adapter answers
  `cmf-decision-<version>`, its own version, and refuses another (README and
  API.md named `cmf-decision-0.8.5`); both calls of a reasoning fallback
  count toward the stop rules, so a failed first call can reach
  `max_errors` (ORACLE.md said only the second one counted). The
  `token_chunk` doc line of the server's streaming module was attached to
  `tool_calls_chunk`.

## [0.8.12] - 2026-10-05

### Changed
- Vulkan prompt ingest for Spark-X2.5: 1.7-2x faster for q8_2f files and
  1.4-1.75x for q4mix files, from 1k to 16k tokens. The steps:
  - Each layer's chunk K/V goes into the decode graph's device KV mirror
    (a 1024-row ring on sliding layers), and the chunk attends against it.
    Before, every 512-token chunk re-uploaded each full layer's whole K/V
    prefix and each sliding layer's 1023-row window: about 22 GB over a
    16k-token 4B prompt.
  - Decode starts on a mirror that is already in sync. Before, the first
    decode token after a long prompt uploaded the host cache once more.
  - QKᵀ and P·V run on the matrix units, and tiles outside the causal or
    sliding band are skipped.
  - The int8 GEMMs take the 128×128 matrix-unit tile.
  - The head gate and the O projection stay on the card, and q|k|v share
    one operand upload.
  - RoPE runs across the pool.

  RTX 2000 Ada, `bench --core --ignore-eos`, medians of three runs
  interleaved with 0.8.10, prompt tok/s at 1000 / 16000 tokens (time to
  first token at 16000):

  | file | 0.8.10 | 0.8.12 |
  |---|---|---|
  | 4B q8_2f | 189 / 192 (84 s) | 377 / 361 (41 s) |
  | 4B q4mix | 191 / 156 (98 s) | 282 / 254 (59 s) |
  | 1.7B q8_2f | 535 / 415 (39 s) | 906 / 833 (18.5 s) |
  | 1.7B q4mix | 538 / 411 (39 s) | 772 / 718 (22.5 s) |

  Decode at depth 8000 is 5-11 % faster, probably because 0.8.10 paid the
  mirror upload in its first steps. Plain decode is unchanged.

  The matrix-unit attention computes in f16 (f32 accumulators). It moves
  logits by up to 0.25, about as far as the 0.8.10 GPU path is from the
  strict CPU. In 4 of about 60 compared generations a near-tie flips the
  greedy text. Wiki perplexity moves by at most 0.05 % (4B q8_2f 10.677
  → 10.672).

  Escape hatches:
  - `CMF_PREFILL_ATTN_COOP=0` keeps the f32 attention kernels and the
    0.8.10 output, byte for byte;
  - `CMF_PREFILL_MIRROR=0` keeps the upload path.

  A guard falls back to the f32 kernels when any |q|, |k| or |v| exceeds
  the f16 range. The new host-side shortcuts are taken on Spark-X2.5 only;
  the faster max|x| scan also serves other models' int8 and q4tp GEMMs,
  with the same result.
- Spark-X2.5's sliding layers keep only the tail their 512-token window can
  still read. The host cache stored every position on every layer; a
  sliding layer now drops its front once it holds more than 1024 rows and
  keeps 576..639 (the window, 64 rows of rollback slack, the cut on a 64-row
  grid). 27 of the 4B's 36 layers and 21 of the 1.7B's 28 are sliding, and
  the Metal KV mirrors follow the host rows, so they shrink too. Attends
  index rows relative to the newest one, so the output is unchanged:
  perplexity, greedy text (prompts up to 3k tokens, up to 1500 generated)
  and two-turn chats with KV reuse are identical with and without it on
  the CPU (strict), Metal (block and chunk graphs, the sandwich) and wgpu.
  `CMF_SWA_TRIM=0` keeps every row. Other windowed models (Gemma-3/4,
  Phi-3, Laguna, MiMo) and models with a speculation head are unchanged.
  M4, `bench --core --ignore-eos`, 64 tokens after the prompt, off → on:

  | model, path, prompt | KV+state | peak footprint | decode tok/s |
  |---|---|---|---|
  | 4B q8_2f, Metal, 6000 | 1788 → 670 MB | 5.3-5.9 → 2.7-2.9 GB | 15.3-15.5 → 17.2 |
  | 4B q4tp, Metal, 6000 | 1788 → 670 MB | 5.6-5.7 → 2.9 GB | 26.5-27.3 → 27.3-27.4 |
  | 1.7B q8_2f, Metal, 6000 | 695 → 261 MB | 3.0 → 1.9 GB | 34.9-37.3 → 38.1-38.6 |
  | 4B q8_2f, CPU, 6000 | 1788 → 670 MB | 2.2-2.3 → 1.5 GB | 9.4-12.0 → 8.6-11.7 |
  | 1.7B q8_2f, CPU, 6000 | 695 → 261 MB | 1.07 → 0.71 GB | 23.9 → 23.8 |
  | 4B q8_2f, Metal, 16384 | 4850 → 1354 MB | 15.7 → 5.4 GB | 0.6 → 13.7 |

  At 16k the untrimmed 4B reaches a 15.7 GB footprint (every layer's Metal
  mirror rounds up to 32768 rows) and decoded at 0.6 tok/s beside a desktop
  session on this 24 GB Mac; with the trim, 32k runs at 10.2 tok/s in a
  9.2 GB footprint (KV+state 2562 MB). Over 1500 generated tokens after 6000 (three trims,
  each followed by one mirror re-upload) decode is 16.7 → 16.8 tok/s.
  The CPU decode range is this shared machine's spread over three
  alternating pairs, not the trim's. Past `CMF_MAX_SEQ` the cache-wide
  eviction leaves the sliding tails alone (they bound themselves), so the
  output there is not the untrimmed one: 1.7B q8_2f, a 1088-token prompt
  under `CMF_MAX_SEQ=1088` (Metal; 1100 on wgpu), keeps continuing the text
  where the untrimmed run falls into one repeated line (Metal) or blank
  lines (wgpu).
- The KV wire carries a trimmed layer as a new record kind (`FullTail`:
  the absolute position of its first row, then the usual body). An
  untrimmed layer still travels as before; a peer without the kind refuses
  it as unknown.
- Metal KV mirrors are re-uploaded when the host cache's storage changed,
  not only its row count (`LayerKvCache::generation`): a trimmed tail
  returns to the same row counts. This also retires a mirror left over from
  a cleared sequence.

### Fixed
- Metal chunk prefill (q8_row, q4t and q4tp weights; q8_2f prefills per
  op and never reaches it): its scores scratch was cached once
  per context length and never freed, so a long prompt kept one buffer per
  chunk. It is now one grow-only buffer per shape. Spark-X2.5 4B q4tp,
  6000-token prompt: 12 buffers / 1249 MB → 2 / 326 MB; Metal allocation
  6010 → 5087 MB.

## [0.8.11] - 2026-10-04

### Changed
- Decision cache: exact first. An entry carries the sha256 of its
  question's whole input (the state as asked, canonical JSON; a state-less
  question's whole instructions, the lead-in line included) beside its scope
  (the contract, and the skill and option set), and a lookup hits on the same
  scope and input first. The text embedding no longer decides by default: it
  reads only the first 512 tokens and barely moves when a deciding detail
  changes (a note in a POP909 JSON score, a number in a CLadder question, an
  address in a PhishNChips e-mail), and at the old cos ≥ 0.97 a Decision Index
  run through the gateway answered ~60k of 282k questions with another row's
  oracle answer (index 58 -> 51.9; 57.78 with 0.9999). Near reuse is now
  opt-in: `cache.threshold` defaults to 1 (was 0.97), which turns it off;
  a value below 1 brings it back at that cosine (the key and its range are
  unchanged). Single flight follows the same rule: by default only a
  question with the same input waits for a call in flight; a near
  duplicate leads its own call and gets its own answer (ORACLE.md "How a
  question flows", API.md §3.2, §6).
- An entry logged before 0.8.11 has no digest: it answers at cos ≥
  `cache.legacy_cos` (new key, default 0.9999; or at `cache.threshold` with
  near reuse on). That is not exact — states that differ only past the
  encoder's 512 tokens, or state-less questions that differ only in the
  lead-in line, have cos 1 — so `cache.legacy_cos: 1` turns such entries
  off: they are not loaded and answer nothing, and an oracle pass on the
  same state directory then gives each question an entry with its digest
  (the records stay in `learn.log`, with the examples and contracts).
- `cortiq decide --oracle` uses the default cache: only the same text is a
  cache answer (it reused paraphrases at cos ≥ 0.97 before; there is no flag
  for near reuse), worded "its answer to the same text".

### Fixed
- Decisions API: a data skill takes a `subset` question only with evidence
  that the question is its task. Polar answers (yes, no, maybe, true,
  false) count for nothing as labels of a subset; three other labels are
  evidence by their ids, as before; fewer must each be specific — a
  compound id such as `card_arrival`, or a one-word id described by its
  own name or the skill's rubric criterion (not by a sentence that merely
  contains the word, nor `null`). `cmf.skill`, the skill's rubric
  instructions, its rubric criteria verbatim and its whole trained label
  set (the question it was built for, also after it learns a new label)
  take any subset; the route instructions only for a skill without a
  rubric, and `cortiq decide --labels` now names the skill its labels
  resolve to. Until now every binary question with `{yes, no}` options was
  a subset of an intent skill that has "yes" and "no" intents (the user
  affirms / denies): on a public decision benchmark suite 167,639 of its
  282,368 questions — aspect presence, tool and document relevance,
  sarcasm, answer selection, causal and forecast questions of nine tasks —
  were claimed this way, and those the gate accepted were answered by the
  intent classifier at 1–45 % accuracy instead of reaching the oracle. They
  are now untrained (the oracle answers them, or 422 without it; the reason
  names the refused subset) and learnable as auto-skills of their own
  contract. Exact matches (by ids or by descriptions), the intent
  benchmarks' rows and the documented banking examples are unchanged.
- The cache answers what it holds when the oracle may not be called: a key
  with `oracle_allowed: false`, `cmf.oracle: false` (the router's
  `allow_oracle: false`), `oracle.enabled: false`, the admin switch off, a
  stop rule (`max_errors`, HTTP 401-403, ...) or an exhausted budget no
  longer turn a cached answer into a refusal. A hit is `action: cache`,
  `decision_path: escalate→cache`, with no call, no egress and no cost; a
  miss is refused as before (the flag, 422 or 503), and a failed request
  names every untrained question, as 0.8.9 did — never which of them the
  shared cache held. The service asks the escalator through the new
  `Escalator::resolve_without_oracle` (the default refuses every question,
  as before) when `answers_without_oracle` says it can (the cascade: its
  cache is on and holds something; an empty cache keeps the 422 before any
  work). `cortiq decide --oracle` without a usable key answers from the
  state directory's cache too (read only: no `LOCK`, nothing written).
- A single-flight follower of the same question puts its answer in the
  cache and `learn.log` as an oracle answer is (a dedup with its leader's
  put). The ~242 questions a cache-only pass missed after an oracle pass
  had followed a near duplicate at cos ≥ 0.97; with exact single flight
  they lead their own calls and get entries of their own. A near
  duplicate's follower (near reuse on) stores nothing: the oracle never read
  its input.

### Compatibility
- `learn.log` gains no record kind: the input digest rides in the scope
  field of the `CachePut` / `CachePutP` records (`exact:<64 hex>|<scope>`).
  Records of 0.8.9 and older replay unchanged; a 0.8.9 binary on a 0.8.11
  state directory keeps the whole log and reads the new entries as a scope
  it never looks up (they never hit there).
- The state directory now holds the sha256 of every cached question's input
  as asked (before PII redaction): it confirms a known text exactly
  (ORACLE.md "What leaves the machine").
- `POST /v1/admin/oracle {"enabled": false}` and the stop rules stop calls,
  not cached answers: only `cache.enabled: false` (a restart) stops those.

## [0.8.10] - 2026-10-04

### Added
- Spark-X2.5 (`model_type: spark2_5`, XHToken/Spark-X2.5-1.7B and -4B):
  `cortiq convert` maps the checkpoint (`model.embedding` as the tied
  embedding, the fused `q_k_v_proj` split into q|k|v, `out_proj`, the
  nested full/sliding RoPE profiles, the 512-token sliding window), and the
  engine runs its three new parts: the exact erf GELU of the gated MLP
  (`Act::Gelu`), the head-wise sigmoid output gate `g_proj`, and the
  per-layer attention geometry (three sliding layers rotating all 256 dims
  at θ 1e4, then one full layer rotating 64 at θ 5e6). f16 perplexity equals
  transformers (10.500 at 1024 tokens), and the greedy text is identical.
- Vulkan: Spark runs on the whole-token graph — GELU arms of the fused
  gate|up and FFN kernels (the activation code rides in a free uniform word,
  SiLU paths unchanged), the g_proj matvec beside q|k|v, and the gate folded
  into the attend (`gqa_attend_x4g`). The builder now refuses an activation
  with no kernel arm by name instead of computing SiLU for it. RTX 2000 Ada,
  `bench --core`: 1.7B q8_2f 33 → 85.5 tok/s, 4B q8_2f 11.3 → 40.4, 4B q4tp
  11.5 → 59. `CMF_NLL_SERIAL=1` scores `ppl` through the decode path.
- Metal: Spark decodes on the block graph (per-layer RoPE tables and
  windows in the device attend, `head_gate_sigmoid`, `gelu_mul_pre` and the
  fused `q4tp_matvec_m_gu_gelu`) and prefills on the chunk graph
  (`causal_softmax_win`). Only Spark's shape of sliding model is admitted.
  M4: 1.7B q4tp 41 → 67 tok/s, 4B q4tp 15.9 → 29.6; text identical to the
  CPU.
- Server: Spark's tool calls (`<tool_call>NAME<arg_key>K</arg_key>
  <arg_value>V</arg_value></tool_call>`) become `tool_calls`; a value is a
  string where the tool's schema says string and parsed JSON otherwise, and
  the name must be one of the declared tools.
- `CMF_PPL_IDS_OUT=path` writes the token ids `ppl` scores; `CMF_PREFILL_PROF`
  also splits the batched prefill walk into attention and FFN time.

### Changed
- Vulkan prefill of dense models (every codec with a device GEMM, not only
  Spark):
  - the FFN keeps the gate and up panels on the card and folds the
    activation there (`ffn_act_keep`; q4t/q4tp keep their fused kernel). It
    used to read both b·inter panels home and fold them on one host thread;
  - a q8_2f projection takes the matrix-unit GEMM (`q8_matmat_2f`), not the
    scalar f32 one;
  - q|k|v come back in one readback;
  - the f32 GEMM walks the batch four positions per row. Every sum keeps
    its scalar order, so the output is bit-identical (Spark's 16-row
    `g_proj`: 17 → 2 ms a layer).

  1000-token prompt on an RTX 2000 Ada: Spark-X2.5-4B q8_2f 59 → 220
  tok/s, 1.7B q8_2f 127 → 548, Qwen3-0.6B q8_2f 360 → 755. Perplexity is
  unchanged, and greedy text is identical. `CMF_FFN_KEEP=0` and
  `CMF_QKV_KEEP=0` restore the old paths for A/B.
- Spark's sliding layers attend on the card past their window as well. The
  device softmax takes the window in its causal word, and the portable
  fallback honours it.

### Fixed
- Server: a chat template that opens the reasoning block in the prompt
  (Spark ends the generation prompt in `<think>`) used to return a reply
  holding only `</think>`; the opener is put back, so the reply reads
  `<think>…</think>answer` as for other thinking models.
- Server: `enable_thinking: false` no longer injects its "output only the
  final answer" system directive when the request offers tools — it talked
  the model out of calling them (Spark-X2.5-1.7B: 2 of 6 calls with it, 4 of
  6 without).

## [0.8.9] - 2026-10-03

### Changed
- Qwen3.8-Flash-Next q4tp files (gate/up in q4tp, not q2tp) take the
  row-blocked resident expert kernels too: `q4_gu_q4tp4` (four rows a
  workgroup over q4tp gate/up planes; the bindings, uniform, dispatch and
  output of `q4_gu_q2tp4`) with `q4_dn_q4tp4`, in the resident pass, the
  cold pass and the MTP head. Until now the blocked path required q2tp
  gate/up, so a q4tp file ran both projections on the one-row arena kernels,
  which re-read the whole 10 KB input per output row. RTX 5090: the gate/up
  dispatch 44 -> 15 us for one token and 320 -> 78 us for eight; GPU time a
  token 17.4-18.9 -> 13.6-15.0 ms; greedy text identical to the one-row
  kernels. `CMF_QWEN_EXPERT4=0` still keeps the one-row kernels. The ignored
  device test `expert4_q4tp_matches_one_row_kernels` checks the blocked chain
  against the one-row one and the host decode.

### Fixed
- The iOS FFI library builds again: the expert store's page-cache advice
  (`madvise`) is compiled only where the engine links `libc` (Linux, Android,
  macOS). 0.8.8's `cfg(unix)` also matched iOS, where the crate has no `libc`
  dependency, and the `aarch64-apple-ios` release job failed.

## [0.8.8] - 2026-10-03

### Added
- State-less requests: a decisions request whose `state` is empty (`""`,
  `{}`, `[]`, `null`) reads each question's `instructions` as its text (a
  string as is, an object or array as canonical JSON; the encoder runs once
  per distinct text) — the shape benchmark kits such as the Decision Index
  send (`state: {}`, the item in the instructions). Its auto-skill contract
  is `{type, input: "instructions", criteria}` (the instructions are data),
  so every item of a classification set under the same options is learned
  as one skill and then answered locally; the same criteria under a
  non-empty state are another contract. The cache and single flight use the
  instructions' φ under that contract; the instructions leave for the
  oracle PII-redacted like a state; each is limited to `limits.state_bytes`;
  state-less answers are never `certified`. The rubric of such a skill
  stores `instructions: null` and `input: "instructions"`
  (`Rubric::stateless`); `learn.log` records it with the unchanged contract
  record (the id tells it apart). Both `/v1/decisions` and `/v1/systemone`
  (API.md §3.1, §3.2, §3a; ORACLE.md "Auto-skills").
- Sightings gate: a state-less contract is registered and learned only from
  its `learning.auto_min_sightings`-th sighting (5), counted in an in-memory
  LRU of `learning.auto_sightings_cap` (100000) contracts, so one-off
  contracts (multiple-choice items whose descriptions change per question,
  WinoGrande twins) never reach `learn.log` nor take a registry slot: on the
  Decision Index suite's state-less rows 2 would register 756 contracts, 5
  registers 20. State-less contracts have their own cap
  `learning.auto_max_stateless_skills` (256), so stateful one-offs, which
  register at their first sighting against `auto_max_skills`, never crowd
  them out. `GET
  /v1/admin/learning` adds `auto_sightings`, `auto_registered` and
  `stateless` per auto-skill (API.md §6).
- Stateful sightings gate: `learning.auto_min_sightings_stateful` (1 = the
  first sighting, as before) registers a stateful contract only at that
  sighting when larger, counted in the same LRU, so a deployment can keep
  one-off stateful contracts (benchmark items, a rubric per question) out of
  `learn.log` and `auto_max_skills` (API.md §3.2, §6; ORACLE.md).
- Capacity errors: a request over a size limit (body, state, a state-less
  question's instructions, a description, the options, the questions) says
  `maximum context length` in its message with `details.capacity: true` —
  the marker the Decision Index `http` engine reads as an unsupported item;
  the status stays 400/413 on `/v1/decisions` and is 422 on `/v1/systemone`.
  An oracle refusal because the prompt exceeds its context is the failure
  `context_length`: an untrained question gets 422 `UNSUPPORTED_QUESTION`
  with the marker, and it does not count toward `oracle.max_errors`.
- `/v1/systemone`: an oracle or cache choice answer carries the one-hot
  distribution (`probabilities` over every option, the chosen one 1;
  `confidence: 1`) — Jev's schema requires one, and the Decision Index
  validator rejected every such answer (with the oracle probabilities below
  both surfaces carry the oracle's distribution). The model name `default` (the kit's `http` engine default) is
  accepted there like the Jev aliases (API.md §3a).
- Lead-in line: a state-less question whose instructions' first line ends
  with `:` and continue with text is read by the local model as that text
  alone (`"Classify the banking intent of this user request:\n<text>"` →
  `<text>`); the oracle still gets the instructions verbatim, contract keys
  and cache scopes are unchanged. On the published model the Decision Index
  BANKING77 rows go from macro-F1 0.854 to 0.933 (API.md §3.1).
- Matching by descriptions: a choice question whose option ids match no
  skill reaches a data skill when every description normalizes (trimmed,
  lowercase, `_`/`-`/whitespace runs as one space) to a distinct label of
  exactly one data skill — positional ids `option_N` with the label names as
  descriptions. Exact or subset as with ids, answered in the question's ids,
  `cmf.questions.<id>.by: "descriptions"`. One none option ("out of scope…",
  "none of…") makes the question decided over every label and answers a
  gate rejection locally with it (`decision_path: router:none_option`, never
  escalated, p = 1 − p_top): CLINC150+OOS macro-F1 0.929 on the published
  model with no threshold tuned. Oracle answers and feedback of such a
  question teach the option's label; auto-skills are never matched this way,
  and in a state-less request a data skill's descriptions outrank an
  auto-skill's contract (API.md §3.2, ORACLE.md).
- Oracle probabilities (`oracle.probabilities`, on): the oracle answers each
  question with a distribution (the ≤ 5 most likely choice ids, one value
  per score level, p(true) for a noul), normalized by the server (listed
  mass kept, renormalized above 1, the rest spread over the unlisted; the
  verdict is the argmax, a tie to the stated one). Oracle and cache answers
  carry `probabilities` and `confidence` = p(choice) on every endpoint; the
  cache and `learn.log` keep the distribution (`CachePutP`), and 0.8.7 cache
  records replay one-hot. `oracle.probability_tokens_per_question` (128,
  measured 57–87 for five ids) is added to `max_tokens` per question
  (API.md §3.3, §6; ORACLE.md "Probabilities"). The schema bounds each
  probability to [0, 1]; a malformed distribution beside a valid verdict
  (a percent, a null, an unknown or repeated id, too many levels) is dropped
  and the verdict kept one-hot — the paid call is not failed and does not
  count toward `max_errors`.
- Oracle reasoning: `oracle.reasoning` (`off` | `low` | `medium` | `high`)
  sends OpenRouter `reasoning: {effort, exclude: true}`, adds
  `oracle.reasoning_max_tokens` (4096) to each call's `max_tokens` and
  reservation and `oracle.reasoning_deadline_s` (60) to its deadline; the
  reasoning tokens (billed in `usage.cost`) are shown in the ledger and in
  `cmf.usage.oracle.reasoning_tokens` (ORACLE.md "Reasoning").
  A reasoning call cut by its token allowance or its deadline is asked
  once more without reasoning, so the question is still answered.
- `expert_store`: the host side of the qwen4 expert cache, behind the VRAM
  arena. Default: experts are copied straight out of the memory map (the
  page cache is the RAM tier; on the test host it held most of the file and
  beat every alternative). Opt-in, for hosts where they measure better: an
  explicit RAM tier sized from free memory with container limits taken into
  account (`CMF_QWEN_RAM_TIER_MB=auto|<MiB>`; it drops copies of experts the
  arena holds first and reloads evicted ones in the background),
  `CMF_QWEN_IO=pread|direct` (direct I/O falls back to page-residency checks
  where `RWF_NOWAIT` is unsupported, as on overlayfs), page-cache hints
  (`CMF_QWEN_CACHE_HINTS=1`) and read-ahead advice (`CMF_QWEN_WILLNEED=1`).
  `CMF_QWEN_STORE=0` bypasses it.
- The per-token profile line (`CMF_QWEN_PROF=1`) splits the frame loop into
  encode, finish, spin, post and PLE time and reports the store's counters.

### Changed
- Qwen3.8-Flash-Next on the RTX 5090 (32 GB, Vulkan, the q2tp file,
  120-token steady decode): 81.7 tok/s at the full card (0.8.7 on the same
  card: 49.0), 108.6 with speculative decoding (55.0), prefill 88-95 tok/s
  (57), 50.5 at `CMF_GPU_VRAM_MB=16000` (40.4), 31.4 at 12 GB (28.8). A
  single-token pass takes 10.4 ms of GPU time (14.6). Greedy text is
  byte-identical across the new and old kernels and across 2-7 drafts.
- Hyper-connection mixer (97 blocks a token) rewritten: two dispatches a
  block instead of three, subgroup reductions, 16-byte weight loads, the norm
  and the pending MoE inject fused in (`HC3_WGSL`; `CMF_QWEN_HC_V3=0` keeps
  the previous kernels). Devices without `Features::SUBGROUP` or with
  subgroups narrower than 32 keep the previous kernels.
- The qwen4 shader modules are created trusted (no runtime bounds checks)
  and their pipelines skip workgroup zero-initialisation after an audit of
  every workgroup array; `CMF_QWEN_CHECKED=1` restores both.
- wgpu indirect-call validation is off outside DX12: it put a validation
  dispatch, a pipeline switch and barriers in front of every indirect
  dispatch (the cold-expert passes). `WGPU_VALIDATION_INDIRECT_CALL=1`
  restores it; the 4 GiB `max_buffer_size` cap it implied is kept.
- The device path finishes the frame it encodes ahead into a command buffer
  while the card runs the current one, submits staged expert uploads in the
  frame's own queue submission and skips per-layer writes that repeat the
  previous frame's.
- The device-path expert arena no longer reserves the generic allocator's
  workspace (2-4 GiB it never used) at budgets of 24 GiB and up: about 1,700
  more experts on a 32 GB card (`CMF_QWEN_WORKSPACE_MB` overrides).
- PLE n-gram rows of a frame are read in parallel on the thread pool, and the
  n-gram table is advised random-access: on a host whose page cache cannot
  hold the file the serial row reads cost tens of milliseconds a token.
- The routing-profile arena prefill reads and uploads in parallel.
- Oracle egress redaction (`oracle.redact_pii`, unless `cmf.allow_pii_egress`)
  also covers every question's `instructions` and its criteria's
  descriptions, with the state's heuristic; the option ids, `true`/`false`
  and the score levels' positions are never touched, and `pii_redacted` is
  set when anything changed. Only the oracle request changes: the cache
  scope, the contract key and the learned examples use the question as
  asked (ORACLE.md "What leaves the machine").
- The semantic cache keeps an index of its entries per scope next to the
  ring, so a lookup and a put's dedup scan only the entries of the
  question's scope instead of all of them (up to `cache.cap`) under one lock;
  answers, ties, dedup and evictions are unchanged, and the replay of
  `learn.log` rebuilds the index.
- `GET /v1/models` lists `hugging_face_id: "infosave/cmf-decision"`, the
  published repository (the old `infosave/cortiq-decision` redirects to it).
- Oracle and cache answers on `/v1/decisions` add `probabilities` and
  `confidence` (choice, score) and `probability` (noul, next to the
  unchanged verdict) — an additive change; a verdict without a distribution
  is one-hot. `usage.output_tokens` counts their `probabilities` like a local
  answer's (it counted 1). On `/v1/systemone` a noul answer is p(true).
  The oracle request body asks for the distribution (`oracle.probabilities:
  false` sends the 0.8.7 body, byte for byte the v4 driver's).
  `cortiq decision learn --answers` finds a driver ledger line by the sha256
  of the body it sends or of that 0.8.7 body, so the v4 ledgers are still
  reused with the defaults.
- `/v1/decisions` no longer refuses an empty `state` (`""`, `{}`, `[]`) or a
  `null` one with 400: it is a state-less request. Requests with a non-empty
  state are read exactly as in 0.8.6 and 0.8.7.

### Fixed
- MTP with more than three drafts (`CMF_QWEN_MTP_K=4..7`): the readback stage
  is sized for the verify window's logits rows. It was a fixed 4 MiB, one
  row short at k = 4; v0.8.7 then turned the device path off and the host
  path read caches it had never filled.

### Compatibility
- A 0.8.7 (or 0.8.6) binary truncates a 0.8.8 `learn.log` at the first state-less
  contract record and refuses a generation whose auto-skill rubric carries
  `input`, and stops replaying at the first cache put that carries a
  distribution (`CachePutP`); never run an older binary on a newer state
  directory.


## [0.8.7] - 2026-10-03

### Added
- Qwen3.8-Flash-Next (`qwen4_exp`) runs the whole token on the card on the
  wgpu/Vulkan path: the four-stream hyper-connection state, the GDN recurrent
  state, the QSA key/value and indexer caches, the PLE history and every
  skeleton projection are resident, routing happens on the device, resident
  experts come from the global segmented arena and cold winners are admitted
  at once and computed on the card in the next frame. A frame carries up to
  eight tokens with one dispatch per stage (token-strided frame buffers;
  token-wide norm, f16 pair, up-fold, q8_2f matvec, inject, GDN norm and
  routing kernels; position-looped GDN conv and step with in-kernel
  snapshots; token-wide QSA over a per-frame token table), so prefill runs in
  chunks of eight (`CMF_QWEN_PREFILL_CHUNK`). RTX 4090, the 77 GB q2tp file,
  120-token steady decode: 41.9 tok/s at the full budget (0.8.5 host
  skeleton: 2.7), 27.2 at `CMF_GPU_VRAM_MB=16000`, 16.3 at 12 GB on a host
  whose memory cgroup cannot cache the file; prefill 47.9 tok/s.
  `CMF_QWEN_DEVICE=0` keeps the host path; `CMF_QWEN_DEVICE_CHECK=1` runs
  both and prints the logits' cosine and argmax (0.996–0.9995 over 160
  positions, argmax identical). Report: `docs/QWEN38_FLASH_NEXT_DEVICE.ru.md`.
- Expert arena warm start from a routing profile: `CMF_QWEN_PROFILE_SAVE=<path>`
  records (layer, expert) hits, `CMF_QWEN_PROFILE=<path>` prefills the arena
  at start. The HF model repository ships `flashnext.profile`.
- Multi-token prediction for Qwen3.8-Flash-Next: `tools/qwen4_mtp_fetch.py`
  pulls the 31 `mtp.*` tensors from the HF checkpoint with HTTP range
  requests, `cortiq convert … --mtp-sidecar` writes `<stem>.mtp.cmf` (1.08 GB
  for q2tp; `fc_embedding`/`fc_hidden` kept in q8_2f), and decode drafts
  `CMF_QWEN_MTP_K` (3) tokens a round, verifies them in one four-position
  frame and rolls the recurrent state back by snapshot. Greedy output equals
  plain decoding. The sidecar is picked up by name; `CMF_QWEN_MTP=0` turns it
  off. It pays where acceptance is high (code ~69 %, repetitive
  continuations ~89 %) and shares expert admissions across the window; on
  free text (~34 %) it is even with plain decoding.
- Resident expert kernels with four rows per workgroup (`q4_gu_q2tp4`,
  `q4_dn_q4tp4`; `CMF_QWEN_EXPERT4=0` keeps the arena's one-row kernels): the
  eight-token frame 187 → 34 ms, the single token 28 → 22 ms of card time.
- Expert uploads: the lazy prefetch uploads in parallel; a pinned staging ring
  (`CMF_QWEN_STAGE_MB`, 256 MB × 2; 0 = plain `write_buffer`) and
  `CMF_MMAP_POPULATE=1` (MAP_POPULATE at open) for hosts whose RAM holds the
  file. The per-token profile line (`CMF_QWEN_PROF=1`) reports the fills and
  their summed time next to the admission wall time, which says whether the
  uploads overlap.

## [0.8.6] - 2026-10-02

### Added
- Auto-skills: `cortiq serve` learns an untrained choice question (option
  ids no skill fits) from the oracle's answers into a skill of its own, for
  callers whose key has `learning_allowed`. The contract is the question —
  `instructions` and `criteria` with their descriptions, not the id set: the
  id is `auto-<sha12 of the canonical {type, instructions, criteria}>` with
  the criteria keys sorted, so the criteria in any order are one contract,
  while other instructions, a changed description or another option set are
  each another (the same `{yes, no}` under two questions are two skills;
  positional ids whose descriptions change per request never become one).
  An auto-skill is matched by its contract alone, never as a subset or
  superset; a client keeps its question stable to be learned. The rubric of
  the skill stores the first request's instructions and criteria verbatim
  (`rubric.instructions` may be any JSON value, `null` for a System One
  question). Once two labels have enough examples and the fitted
  skill agrees with the oracle on a held-out fifth of its rows, it is written
  as a generation and the contract is answered locally (`match: exact`,
  `skill: auto-…`, `certified: false`, a `p_top ≥ learning.auto_tau` floor);
  rare labels stay quarantined and keep teaching; later attempts refit the
  whole skill under a regression gate. `learn.log` gains a contract record;
  `GET /v1/admin/learning` lists `auto_skills`, `auto_contracts`,
  `auto_skipped` and attempts of kind `auto_start` / `auto_refit`;
  `GET /v1/skills` adds `auto`, `active_labels`, `quarantined_labels`,
  `examples`; `/healthz` adds `auto_skills`. Configuration:
  `learning.auto_skills`, `auto_min_rows`, `auto_k`, `auto_tau`,
  `auto_min_agreement`, `auto_min_coverage`, `auto_max_skills`,
  `auto_max_labels`, `auto_max_examples_per_label` (API.md §3.2, §6;
  ORACLE.md "Auto-skills").
- Auto-skills, after the stand run: the gate temperature an attempt records
  is floored at `learning.auto_temperature_min` (0.02; a clean held-out
  subset fits T at its lower bound, where every `p_top` is 1 and the
  `auto_tau` floor never bites; the evidence keeps the fitted `log_t`), and
  *exploration*: while a label of an auto-skill is quarantined, one text in
  `learning.auto_explore_every` (8, by a hash of φ_P; 0 = off) is escalated
  although the gate accepted it — the one exception to the rule that a
  gate-accepted question never reaches the oracle, auto-skills only — its
  oracle answer served (`action: oracle`/`cache`, flag `explore`) and
  learned, so the rare label collects examples until it activates (API.md
  §3.2, §6; ORACLE.md "Exploration").
- Decision format: a generation overlay may carry a skill the base file does
  not have — an *auto-skill* (reserved id prefix `auto-`, no build rows,
  `data.calibration.source: "learned"`, every row in `rows.learned`). The
  loader, `verify`, `info`, `materialize`, generation listing (`auto_skills`)
  and `OverlayBuilder::add_skill` handle it; a materialised file with an
  auto-skill reads with cortiq ≥ 0.8.6. `cortiq decision train`/`add-skill`
  refuse the reserved prefix. A served auto-skill without a contract record
  in `learn.log` (a materialised file on a fresh state directory, a lost
  `learn.log`) is registered from its own labels and rubric at start and
  after a rollback, so it keeps learning.

### Changed
- Matching: an auto-skill relates to a question only by contract equality
  (exact); its quarantined labels count as known within the contract (a
  quarantined option gets probability 0); when one data skill and auto-skills
  fit a question equally, the data skill answers. `/v1/route` without
  `taxonomy_id` and `cortiq decide` without `--skill` count data skills only,
  so a single-skill file keeps its implicit taxonomy after an auto-skill is
  learned; `decide --labels` names an auto-skill only with `--skill`.

### Compatibility
- A 0.8.5 binary refuses a generation that carries an auto-skill ("is not in
  the base file"); generations are local state and are never shipped. Never
  run an older binary on a 0.8.6 state directory.
- The skill id prefix `auto-` is now reserved: a decision file built by an
  older release with a *user* skill whose id starts with `auto-` (for example
  `cortiq decision train --skill auto-triage …`) no longer opens — `serve`,
  `verify`, `info`, `decide` and `learn` refuse it with "the 'auto-' id prefix
  is reserved for auto-skills". Rebuild that skill under another id. The id is
  the discriminator the learner relies on, so the file is not read leniently.

## [0.8.5] - 2026-10-01

### Added
- `cortiq serve <decision.cmf> --jev-compatible` exposes the opt-in TypeSafe
  System One request adapter at `POST /v1/systemone`. It accepts the System One
  default `jev-latest` and the historical `typesafe/jev-1.13` request aliases,
  and returns the local `cmf-decision-0.8.5` identity. This is wire-format
  compatibility only: Cortiq does not load, claim to be, or return Jev weights.
- In adapter mode, `GET /v1/models` returns System One model discovery data; the
  native decisions and router endpoints keep their existing contracts.


## [0.8.4] - 2026-09-30

### Performance
- Whisper CPU and GPU inference now use the shared Cortiq worker-pool policy
  instead of a Whisper-specific eight-thread cap, and honor `CMF_THREADS`.
  On one 10.435-second LibriSpeech sample (Xeon E5-2690 v4, RTX PRO 4000),
  7→27 workers reduced CLI wall time from 31.02→24.30 s (Turbo Q4T CPU),
  33.72→25.82 s (Turbo Q4TP CPU), 16.08→12.80 s (Turbo Q4T Vulkan), and
  13.27→11.93 s (Turbo Q4TP Vulkan). Single-sample timing, not a WER or
  corpus benchmark.

## [0.8.3] - 2026-09-30

### Added
- Native Whisper large-v3/large-v3-turbo CMF conversion and `cortiq transcribe`
  for WAV PCM/float on CPU, Metal and wgpu. The mixed q4tp profile keeps
  attention and the shared decoder token/output matrix in q8_2f while using
  q4tp for feed-forward weights. WER must be measured on target audio before
  deployment; this release does not bundle Whisper weights.

## [0.8.2] - 2026-09-29

### Added
- Qwen-Image-2.1 (`cortiq imagine`, `docs/QWEN_IMAGE_21.md`): text-to-image with
  native transparency (RGBA PNG) and generation from condition images
  (`--image`, repeatable), from one container packed by `cortiq imagine-pack
  <diffusers dir>` (DiT q4tp, Qwen3-VL-8B text encoder and vision tower q8_2f,
  VAE f16; `--dit-keep`, `--te-keep`, `--vis-quant`, `--vae-quant`,
  `--no-vision`). The prompt prefix (text and condition images) is encoded once
  and its keys/values are reused by every denoising step. With bf16 weights the
  engine matches the diffusers fp32 reference to 1e-5; the published container
  is [infosave/Image-2.1-cmf](https://huggingface.co/infosave/Image-2.1-cmf).
- Qwen-Image-2.1 on Metal: one resident chain per step, q4tp and q8 weights read
  in place from the mapping, a masked prefix pass for the block-causal prompt
  (Mac mini M4: 5.5 s a step at 512², 25–30 s at 1024²).
- Qwen-Image-2.1 on Vulkan: f16 weight planes, tensor-core GEMMs, masked prefix
  flash attention and a resident VAE decoder that decodes large frames in exact
  bands (RTX PRO 4000: 1024² in 48 s, a step 1.04 s, the VAE decode 0.5 s
  instead of 43 s; 2048² in 246 s). The per-conv wgpu VAE arms decline past the binding
  limit instead of failing validation.
- `cortiq info --tensors` prints each tensor's hash64, so two files can be
  compared tensor by tensor.

### Changed
- The q4tp/q2tp encoders use deterministic `log2`/`exp2`: the same source packs
  to the same bytes on aarch64 and x86_64 (the platform libm differed in the last
  bit and flipped near-tie scale choices in about half of the tensors).
- The Qwen-Image-2.1 packer records only the source directory's name in the
  provenance, not its local path (the Z-Image and Lumina packers are unchanged).
- Qwen3 prompt encoder (`qwen3te`, shared by Qwen-Image-2.1, Z-Image and
  MiniMax-H3): prompts of 256 tokens or more, with or without images, compute
  attention as per-head GEMMs (36 → 29 s for 1064 tokens on a 28-core host);
  their features differ from 0.8.1 at f32 rounding level. Shorter prompts keep
  the per-pair loop and its exact numbers.

### Fixed
- Tail appends retry a held file lock for up to 2 s before reporting another
  writer: a child forked by another thread keeps the previous append's lock
  until it execs, which failed back-to-back appends in parallel test runs.
- Vulkan device selection: a plain run took the driver's first adapter, so on a
  box with an RTX PRO 4000 and a GTX 1660 every model ran on the 1660. Adapters
  are now ranked (native backend, discrete, tensor cores, VRAM, f16); `cortiq gpu`
  lists that order, `CMF_GPU_ADAPTER=<n>` counts in it.

## [0.8.1] - 2026-09-28

### Breaking (CMF format)
- `required_features` renumbering for the Embryo bits: `BOUNDED_STATE` is now
  bit 12 and `GENOME` bit 13. Unreleased embryo-o1 builds wrote them on bits 7/8,
  which every released reader (0.6.9+) uses for `PRISM_HADAMARD`/`PRISM_AFFINE`;
  the released bits keep their meaning. A 0.8.1 reader refuses such a file as a
  Prism bit/metadata mismatch, and the message names the renumbering.
  `cortiq migrate-embryo-bits <file…>` (`--dry-run` to preview) moves the two
  bits in place: only envelope bytes 12..16 change, so appended records,
  segments and the lineage survive (a re-export drops them). Re-sign a file with
  a detached `.sig` afterwards. Bit 14 and above stay unassigned.
- New derived bits `SKILLS_V2` (9) and `ROUTER_V2` (10): a 0.8.0 reader refuses
  files that carry v2 skill records or a v2 routing policy. Files without them
  read as before. `open()` now also validates `linear_core.kind` and
  `phase_delta_layers`. See `docs/CMF_V2_SPEC.ru.md` §1.1 (EN/ZH specs updated).

### Added
- Embryo-O1 runtime: the `BoundedAttention` layer type with `arch.anchor_core`
  (swa_sink_v1 bounded anchor: ring + trained sink vectors, fixed-size
  per-layer state), the GDN mixer path, state wire v2 (`CMFS`), `KvPrefix`,
  chunked prefill, and resident graph kinds for bounded and GDN layers.
- CMF format v2 knowledge (`cortiq_core::knowledge`): frozen genome block with
  `trunk_hash`, `lineage` and data `segments`; `SkillRecord` v2 fields (`kind`,
  `bound`, `overrides`, `state_effect`, `status`, `gate`, `prompt_contract`,
  `origin`, `experts`, `lookup`); true tail append (`append_skill`) and
  header-only updates (`update_header_append`); routing policy v2 (`PhiSpec`);
  `validate_knowledge` at open.
- Skill-record kind `expert_append` (spec §9.5.1): new MoE experts appended over
  a frozen resonance-routed genome, per-layer expert indices computed by the
  reader, full open/writer validation, `GenomeInfo.moe_experts`,
  `SkillRecord.experts`. Resonance shells in the engine.
- Lookup records: explicit reference memory under the resonance router
  (engine `LookupTable`, `cortiq lookup-build`, `route-fit`, `lookup-policy`,
  key-first mode).
- Router v2 (`backbone_gated`, `calibrate_v2`, request routing) and tools:
  `route-eval`, `skill-gate`, `genome-verify`, `dump-logits`, `logits-compare`,
  `growth-eval`, `probe-choice` (incl. `--raw`), `probe-dialog`, `probe-recall`,
  `probe-utility --route/--lookup-mode`.
- `cortiq serve`: lookup prepass and routing lanes.
- `cortiq-embryo` trainer: `vulkan-train`, `vulkan-sft`, `grow`/`reshell`,
  skill-bake v2, `export --genome-id`. CI checks the `vulkan` feature.

### Fixed
- CPU worker pool: per-worker job tickets replace the shared descriptor, so an
  uninvited worker never reads or runs another dispatch (0.8.0 could run a job
  twice under mixed full/limited dispatches: SIGSEGV or a hang), and an
  oversubscribed pool (more workers than available CPUs) parks idle workers
  instead of spinning (a dispatch no longer costs whole scheduler quanta).
- `cortiq-embryo export` refuses to overwrite a genome file by content
  (`genome`/`lineage`/`segments` in the header), not only by the bit, so a
  pre-0.8.1 genome file cannot be truncated by a re-export.

## [0.8.0] - 2026-09-28

### Added
- Native Metal and Vulkan acceleration for CMF decisions: resident FP32 weights,
  one joint encoder + reconstruction submission, explicit device selection via
  `CORTIQ_DECISION_DEVICE`. CLI, decisions API and compatible router share the
  same path. GPU errors are reported instead of silently falling back to CPU.
- Vulkan decisions are included in the default `cortiq-cli` installation and
  release binaries. CPU remains the default runtime; existing CMF files, skills,
  calibration and CPU response fields remain compatible.
- Hardware parity tests for concurrent requests, unaligned dimensions, long and
  Unicode input, non-orthogonal bases and multiple skills; reproducible local
  CPU/GPU benchmark with paired and separate-stream protocols.

### Performance
- Apple M4: paired-request median 2.28–2.58 ms across three datasets, 14–26%
  below the same-host CPU baseline. Some tail latencies regress under desktop load.
- RTX PRO 4000 Blackwell: continuous-stream median 1.10–1.24 ms, 14–20× faster
  than the native CPU path on the same Xeon server. Sparse requests are slower
  as the GPU downclocks; the two schedules are reported separately.
- Winners and abstentions unchanged on all 10,554 test examples in every full
  run. No retraining, reduced precision or oracle used in these GPU measurements.

### Build and documentation
- Minimum supported Rust is 1.88, matching the dependency floor. CI checks it;
  workspace and release builds use the committed lockfile.
- Updated English/Russian model cards, primary GPU chart, Cargo installation,
  device selection, resource snapshots and reproducible benchmark evidence.
  See `docs/decision/hf/GPU.md`; existing Jev quality/cost results are unchanged.

## [0.7.9] - 2026-09-27

### Fixed
- Decision server: a `LOCK` left in the state directory by a server that
  was killed (SIGKILL after a stop timeout, an out-of-memory kill, a crash
  of the host) no longer refuses every restart. In a container the server
  is always pid 1, so `restart: unless-stopped` looped on "state directory
  … is locked by pid 1". The server (and every CLI command that takes the
  `LOCK`: `decide --oracle`, `decision keys import --usage`, `decision
  rollback`) now holds an advisory `flock(2)` on `LOCK` for as long as it
  runs, with `pid nonce` still in the file to name the holder; the kernel
  ends the lock with the process, so a `LOCK` no process holds is taken
  over, with a warning naming the pid it was left by. The lock of a running
  process is never broken, `--break-lock` included; `--break-lock` now
  matters only where the filesystem has no advisory locks (Windows, some
  network mounts), where the file alone keeps the 0.7.8 behaviour. Versions
  up to 0.7.8 only create the file: do not run one on the same state
  directory as a newer one at the same time.
- Decision server: an answer given before the request body was read (401
  or 429 after the headers alone, 413 from `Content-Length`, a wrong
  content type, a JSON 404 or 405) closed the connection with the body
  unread, and the kernel reset it; nginx, still sending a buffered body,
  failed its write with EPIPE and answered 502 instead of the JSON error.
  Connections now close lingering: the rest of the body is read and dropped
  (at most `limits.body_bytes`, 5 s between reads, 30 s in all) before the
  socket is closed.
- Decisions API: malformed JSON is 400 with "the body is not valid JSON:
  expected a string key at byte 97" (the prefix was said twice).

### Documentation
- `docs/decision/hf/API.md`: a content type other than `application/json`
  is 400 `INVALID_REQUEST` on the decisions API (415 on the router paths);
  `GET /v1/skills` lists `has_rubric` and `GET /v1/skills/{id}` gives the
  rubric; the `LOCK` taken over after a kill (also in `ORACLE.md` and the
  model card).

## [0.7.8] - 2026-09-27

### Added
- Typed decisions: the new crate `cortiq-decision` and a CMF profile marked
  by the DECISION feature bit. One file holds a native BERT encoder (the
  bge-small-en-v1.5 base with its MLP compressed by 75 % with Cortiq NVG, a
  WordPiece tokenizer of our own), the hashing contract and resonance skills:
  every label is an isolated affine subspace of `[φ_P ; 0.5·φ_H]`, the answer
  is the smallest reconstruction error, and a gate (T, θ, τ) is certified on
  calibration rows with a Clopper–Pearson bound. It runs on the host GEMM
  with no GPU and no new external crate; language-model commands refuse such
  a file.
- `cortiq decide FILE -p TEXT` (`--skill`, `--labels`, `--json`, `--round 2`)
  and a batch mode (`--input rows.jsonl`, `--bench` with p50/p95/p99 per
  stage). `cortiq decision init | train | add-skill | learn | info | verify |
  materialize | rollback | keys`: train a skill from JSONL `{text, label}`,
  add one to a file with every existing skill kept byte for byte, pre-train
  through the oracle on unlabelled texts, check hashes and the encoder golden.
- `cortiq serve FILE` on a decision file (127.0.0.1:8080 by default): the
  request/response shape of the Jev decisions API on OpenRouter (`POST
  /api/alpha/decisions`, `/v1/decisions`; Cortiq Decision is not listed on
  OpenRouter) with a `cmf` extension (skill, oracle consent, profile,
  explanation, rounding), skill matching (exact, subset, superset,
  untrained), `/v1/models`, `/v1/skills`, `/v1/usage`, `/v1/feedback` and an
  admin API; API keys stored as sha256 only (`keys.json` changed under
  `keys.json.lock` by the CLI and the server alike), cortiq-router's plans
  (keys expire after 30 days), minute rate windows, quotas and credit checked
  before each request and before each input of a router batch (a
  `/v1/decisions` request with more questions than the decision quota has
  left is refused, and an oracle call whose reservation does not fit in the
  credit left is not made), and a usage ledger. The open mode reaches the
  oracle and teaches the model with `auth.require: false` set explicitly; a
  loopback address alone gives neither, except that `serve --oracle MODEL`
  lets it reach the oracle (never teach). Prices are 0 by default; oracle
  costs pass through.
- The cortiq-router API (schema 1.1) on the same server with the router's
  keys, types and error envelope: `/v1/route`, `/v1/route:batch`,
  `/v1/feedback`, `/v1/taxonomies`, `/v1/usage`, `/v1/escalations`,
  `/v1/healthz`, `/v1/readyz`, `/metrics` and the admin keys API, with
  complexity, routing tiers, policy profiles and explanations;
  `x-cmf-extensions: 1` adds the decision-v4 fields. `cortiq decision keys
  import` takes the router's `api_keys` and `usage_counters` exports (or its
  `[[api_keys]]`), so existing keys keep working; `serve --shadow-of URL`
  (https, or plain http to a loopback address) answers router traffic from
  the old router, decides locally what it answered 200 (comparison slots of
  its own, apart from `limits.max_inflight`) and logs the agreement with a
  keyed HMAC of each text, never the text (`GET /v1/admin/shadow`).
- Oracle cascade, off by default: only questions the gate rejects, or that no
  skill covers, go to an OpenRouter model (`deepseek/deepseek-v4.1-flash` by
  default, `base_url` https or loopback http) after the consent checks, with
  a budget reserved before each call, stop rules, PII redaction (numbers
  also in spaced or dashed groups), a semantic cache and single flight scoped
  by the question's contract. Self-learning keeps examples as vectors, refits
  a label after 25 new ones, promotes it only if it is not worse on a
  holdout, re-certifies the gate and checks that no other label's parameters
  changed; cold start for new labels, feedback, and generations with
  rollback. Only keys with `learning_allowed` (none by default) teach the
  shared skills by feedback or by the oracle's answers to their own
  questions; an answer to the skill's own question (`/v1/route`) teaches
  whoever asked with a key or in the explicit open mode, never in the
  loopback open mode of `serve --oracle`.
- The oracle in two steps: `export OPENROUTER_API_KEY=…` and `cortiq serve
  FILE --oracle MODEL`. At start one public request without the key
  (`GET …/models/MODEL/endpoints`) sets the max price to twice the model's
  cheapest endpoint with structured outputs; a model OpenRouter does not
  list, one without structured outputs, one with only variable prices
  (without `--oracle-max-price`) or a given max price below every such
  endpoint is refused with the problem named (and 2–3 cheap models that
  fit); an unreachable listing falls back to $0.10/$0.50 per 1M with a
  warning. Companions: `--oracle-budget` (default $1.00),
  `--oracle-max-calls`, `--oracle-max-price IN,OUT`, `--oracle-key-env`
  (a variable's name; a key typed there is refused and never shown),
  `--oracle-base-url`, `--no-oracle-learning`; they override
  `--decision-config`. One startup line says `oracle: ready — …`,
  `oracle: NOT ready — <what to do>` or `oracle: off`; `GET
  /v1/admin/oracle` has `status` (`ready`, `no_key`, `bad_key`, `disabled`,
  `budget_exhausted` once something was spent, `budget_too_small` for a
  budget that cannot hold one call, with `min_call_usd`, `stopped:
  <reason>`, with `last_error`) and `max_price`, `/healthz` has
  `oracle_status` (`/v1/healthz` only under `cmf` with `x-cmf-extensions:
  1`). A trained question that abstains because the oracle is not ready gets
  the flag `no_key` or `bad_key` (beside `oracle_disabled`) when the key is
  missing or unusable and a one-line `cmf.hint` on the decisions API; router
  answers keep their shape and flags, and the hint is logged instead.
- Key hygiene, on every surface (`serve --oracle`, `decide --oracle`,
  `decision oracle check`, `decision learn`): the key read from its variable
  loses surrounding spaces, tabs, CR and LF (a `.env` file's) with a warning
  that says so; a value that still holds whitespace, a control byte or a byte
  outside ASCII, starts with `Bearer `, is a whole `.env` line (`NAME=…`)
  or starts or ends with a quote is `bad_key`, named by position and length
  among its raw bytes (the whitespace around it counted) and never sent.
  Transport and read errors
  are fixed codes (`transport_connect`, `transport_timeout`,
  `transport_bad_header`, `read_io`, …), never a library's text, which
  could hold the request's `Authorization` header; a `finish_reason` other
  than `stop` is one of `finish_length`, `finish_content_filter`,
  `finish_tool_calls`, `finish_error`, `finish_other`, never the upstream's
  text; every code shown comes from a closed set (with `http_NNN`), and a
  `stop_reason` or `last_error` read back from `oracle.state` outside it is
  `unknown_code` (still a stop) on every surface. A name an upstream
  answers (a response's `provider` and `model`, a listing's provider names
  and model ids) is kept only as it is — at most 64 bytes of
  `[A-Za-z0-9 ._:/()-]` — and is `[redacted]` otherwise, never filtered or
  cut; also when it holds `Bearer`, looks like a key or holds 8 bytes in a
  row of the configured key, or its letters and digits alone hold
  `bearer`, `skorv` or 8 in a row of the key's; the listings, fetched
  without the key, are checked against it too (its variable's value). A
  command-line usage error shows an argument that looks like a key only by
  its length (a key pasted as a stray argument or as `--flag=KEY`). A value
  looks like a key when it holds `sk-or-` anywhere or starts with `sk-`
  (any case), starts with `Bearer ` (any case), has leading or trailing
  whitespace, is 41 bytes or longer without a `/`, or holds 32 hexadecimal
  digits in a row; for a variable's name, an all-`[A-Z0-9_]` value starting
  with an upper-case letter or `_` is a name at any length unless it holds 32
  hexadecimal digits in a row, and any other is also refused as a random
  token at 16 bytes or more with letters and digits and no `_`. Such a
  value given as a model id, a variable's name or a numeric oracle flag
  (trimmed) is refused whatever its prefix, only its length shown; so is a
  model id without a `/`, a variable's name that is not 1–128 bytes of
  `[A-Za-z0-9_]` starting with a letter or `_`, a base URL holding `sk-or-`
  and a string a `--decision-config` gives where a number belongs. Out of
  scope: an upstream at the configured base URL that already received the
  key and deliberately echoes it in its own answers (Cortiq still copies
  none of its free text into another client's answer), and a key typed into
  an argument that is not about the key or the oracle (a file path,
  `--host`, a skill id). `budget_too_small` names the least budget that holds a
  call, rounded up to the micro-dollar: the smallest possible call's (one
  short question: the system prompt and schema are always sent) until the
  budget refuses a real one, then that call's reservation — also for a
  budget below the smallest call (0 included) and for a call the coarse
  permission check refused before a body was built; a server whose budget
  refused a real call with nothing spent reports `budget_too_small` instead
  of `ready` (and `budget_exhausted` once something was spent). With
  `max_calls` 0 the hint names the call limit (and the budget only when it
  is short too). An admin limit kept in `oracle.state` (`POST
  /v1/admin/oracle` `budget_usd` / `max_calls`) that refuses the next call
  is named — its value, the file, and the admin request that lifts it with a
  figure rounded up that the admin API takes (at most the configured
  budget) or `null` — by the startup line, the decisions-API hint and
  `decide`, instead of "restart with --oracle-budget", which cannot lift it.
- `cortiq decide FILE -p TEXT | --input ROWS --oracle MODEL`: the text is
  decided locally first, and only one the gate rejects (or whose labels no
  skill has) is sent, in one call with the server's reservation ledger,
  stop rules, PII redaction and key handling, under the state directory's
  `LOCK` (`<FILE>.state` or `--state DIR`); `--oracle-budget` and
  `--oracle-max-calls` cap each run, a stop holds for later runs until
  `--oracle-resume`, `--break-lock` removes a `LOCK` whose process is gone.
  A batch row keeps its local columns and adds `answer` (the oracle's or
  its cache's answer, else the local choice), `action` (`local`, `oracle`,
  `cache`, `abstain`), `source`, `oracle_cost_usd`, `flags` and, for a
  labelled row, `answer_correct`; `--json` of one text has the run's status,
  spend and budget in `cmf.oracle`. Without `--oracle` nothing changes; a
  missing key is worded for the command line (`OPENROUTER_API_KEY is not set
  (decide --oracle reads the key from the environment)`), also when labels
  no skill has could only be answered by the oracle. `cortiq decision
  oracle check [--model M] [--key-env VAR] [--base-url URL] [--max-price
  IN,OUT] [--test-call] [--json]`: the key, the account (`GET
  /auth/key`), the model's structured-output endpoints and prices
  (`--max-price` for a model listed only with variable pricing), and with
  `--test-call` one tiny call and its cost; exit code 0 only when ready; the
  key is never printed.
- The published model `infosave/cortiq-decision` (304520292 bytes): skills
  `banking77`, `clinc150` and `massive` trained on train ∪ dev, with K 32, 16
  and 24 chosen by cross-validation. It is 4520292 bytes over the
  300000000-byte size limit of the release plan; the overrun was accepted,
  since the file carries the train ∪ dev rows that exact self-learning
  refits from and the cross-validated K (the reproduction build, train only
  and K 16, is 259343088 bytes). The card, `API.md` and `ORACLE.md` are
  in `docs/decision/hf/`; `tools/decision_hf_bundle.sh` assembles the upload.
- A *Check your setup* block in the card, `API.md` and `ORACLE.md`:
  `cortiq decision oracle check` (free) and `--test-call` (one tiny call),
  what to do for each oracle status (`ready`, `no_key`, `bad_key`,
  `disabled`, `budget_too_small`, `budget_exhausted`, `stopped: <reason>`),
  and `cortiq decide … --oracle MODEL` for one text or a batch (the columns
  `answer`, `action`, `source`, `oracle_cost_usd`, `flags`; `--oracle-resume`
  after a fixed stop rule, `--break-lock` after a crash). Every command in
  these blocks was run as written against a local mock of the OpenRouter
  API (only the base URL pointed at it, a test key); `ORACLE.md` shows the
  recorded outputs.

### Changed
- `cortiq decision keys create` makes keys that may use the oracle
  (`oracle_allowed: true`, as imported router keys already were);
  `--oracle-allowed=false` opts out. Keys created through `POST
  /v1/admin/keys` keep the router's default.
- `publish.yml` publishes `cortiq-decision` between `cortiq-engine` and
  `cortiq-net`, before the crates that depend on it.
- The CMF reader refuses a file whose arch name starts with
  `cortiq-decision-` without the DECISION feature bit (0x800), or the bit
  without such a name; writers set the bit from the name.
- `cortiq serve --shadow-of` drops ureq's DEBUG/TRACE log lines (they print
  forwarded request headers) whatever `RUST_LOG` says; other commands keep
  them.

### Performance and limits
- Test sets against Jev 1.13's stored answers on the same rows (BANKING77 /
  CLINC150 / MASSIVE): all rows 93.34 / 96.18 / 86.15 % (Jev 85.58 / 96.76 /
  85.78 %; on CLINC150 Jev is ahead, p = 0.099); certified gate 97.24 /
  98.70 / 97.89 % correct at 90.62 / 92.11 / 54.30 % coverage; served with
  DeepSeek V4.1 Flash, the cache and self-learning 93.93 / 97.47 / 88.00 % at
  $3.01 / $3.53 / $8.48 per 1M decisions (every abstention to DeepSeek, no
  cache: 93.96 / 97.47 / 88.00 % at $3.09 / $3.56 / $8.52; Jev $183.69 /
  $271.61 / $110.86). The same gate rejected 864 of the 1000 out-of-scope
  CLINC150 queries.
- Text → decision on one Apple M4 thread: p50 3.92 / 3.79 / 3.00 ms.
- In one pass over the test sets the cache and self-learning together saved
  35 of 2003 oracle calls (1.75 %): 21 cache hits (1.05 %) and 14 questions
  answered locally after 16 promotions on MASSIVE (0.70 %); a label is
  refitted only after 25 examples. Pre-training on unlabelled dev texts was
  about neutral.
- The benchmarks are public and were reused; Jev got label names and two
  examples per label. The encoder is English, the gate is certified
  in-domain, and speed was measured on macOS arm64 only.
- Building needs Rust 1.88 or newer: the code uses `let` chains (stable
  since 1.88), as 0.7.7 already did; the manifests' `rust-version` still
  says 1.85.

## [0.7.7] - 2026-09-24

### Added
- Native MiMo-V2.6-Flash text conversion and inference: MXFP4-to-q4tp experts,
  q8_2f text backbone, mixed full/sliding attention, RoPE and learned sinks.
- Automatic resident/dynamic/hybrid MoE placement with a device expert bank,
  attention graphs and batched GPU speculative verification for the three-layer
  MTP companion. Greedy MTP preserves the accepted reference token sequences;
  nonzero-temperature generation remains on the ordinary sampling path.
- Two MiMo distributions sharing one backbone: text-only (backbone + MTP),
  and full (backbone + MTP + multimodal companion). The model card includes
  measured throughput, weight-budget VRAM results and checksum verification.
- Image, silent-video (frame directory/Y4M), and WAV input in the CLI and
  OpenAI-compatible server. Ordered media parts are retained, invalid media
  is rejected before streaming, and text-only requests do not map media towers.
- Native vision/audio processing, companion assembly, conversion validation,
  independent reference fixtures and real-model parity/media gate tools.

### Fixed
- Overlapping MTP requests keep row-exact batching active until the last scope
  exits, including nested calls and unwinding; no global flag can be left stuck
  or cleared while another verification is still using it.
- CPU-only placement now propagates through MoE worker tasks. The 128-token
  smoke PPL agrees at 3.647 on CPU, full GPU and repeated 24-GB-budget runs.
- MiMo GPU tower GEMM and attention preserve f32 operands instead of implicitly
  rounding them to fp16 cooperative matrices. All six exact-weight vision/video
  reference fixtures pass with default cooperative-kernel settings.
- Dynamic bank shutdown joins the filler before freeing device storage, and
  explicit graph-off diagnostics also disable singleton attention graphs.

### Performance and limits
- RTX PRO 6000 Blackwell 96 GB: default 128-token core benchmark median
  40.85 tok/s (32.20 / 41.40 / 40.85); a 64000-MiB weight budget measured
  44.48 tok/s median. Natural prompts vary; MTP is not always faster.
- Budget tests used one 96-GB GPU, not physical cards at every capacity.
  Temporary upload memory can exceed the configured weight budget.
- Full-model OCR, shape/chart and five ASR checks pass. Strict quantized-vision
  row-cosine and precise video timestamp acceptance remain open; this release
  does not claim complete multimodal quality qualification. Compressed audio,
  MP4 and interleaved video/audio are not supported.

## [0.7.6] - 2026-09-24

### Added
- The server turns MiniCPM5's tool calls into OpenAI `tool_calls`. The model
  writes `<function name="…"><param name="…">…</param></function>`, with
  several calls in a row, multi-line values and `<![CDATA[…]]>`. The parser
  follows SGLang's `minicpm5` parser. Each value takes the type declared in
  the tool's JSON schema: a string stays a string, anything else is read as
  JSON and then as a Python literal (`True`, `['a', 'b']`). A call to a
  tool the request did not declare stays text, and so does a call with an
  undeclared, repeated or missing required parameter. Hermes/Qwen
  `<tool_call>` calls work as before. With the published MiniCPM5-2B q4tp
  file on an M4, `tooleval` gets a structured call on the first turn in 6
  of 6 conversations and an answer from the tool result on the second turn
  in 6 of 6, streamed and not (0.7.5: 0 of 6; the call was left as XML in
  `content`).
- `quantize-gptq --codec q4tp`: GPTQ-rounded q4tp (act order, Hessian
  cache), and `--tensor-quant PATTERN=QUANT` on `convert` and
  `quantize-gptq` to keep chosen tensors at another codec. MiniCPM5-2B q4tp
  with the head and embeddings at q8_2f: wikitext-2 ppl 18.91 (bf16 17.81,
  plain q4tp 21.21), 1.57 GB.

### Changed
- Dense decode on Vulkan/DX12: short-context attention runs on the
  256-thread kernel, and k+v and gate+up+SiLU fuse for 2048-wide models.
  MiniCPM5-2B q4tp on an RTX 3090: 87 -> 118 tok/s.
- Prefill on a discrete card reads the prompt of a plain dense model in
  512-position chunks (was 48): 46 -> 190-200 tok/s at 8k context on an
  RTX 3090, greedy text identical. `CMF_PREFILL_CHUNK` still overrides.
- Dense q4tp decode on Metal: a masked-nibble matvec, a concurrent layer
  encoder and fused epilogues (14 -> 10 dispatches a layer). MiniCPM5-2B
  q4tp on an M4: 0.82x the time per token.
- CPU: attention runs heads (decode) and positions (prefill) in parallel,
  activation rounding no longer calls libm, and the worker pool stays on
  the NUMA node that holds the weights. MiniCPM5-2B q4tp prefill on an
  EPYC 7763: 15-19 -> 30-34 tok/s. `CMF_CPU_PROF=1` prints per-stage ms.

### Fixed
- Chat templates render the way transformers renders them.
  - `tojson` is Python's `json.dumps`. It takes `ensure_ascii` (default
    False), `indent`, `separators` and `sort_keys`, and it writes `", "` and
    `": "` separators, leaves `<>&'` unescaped and keeps keys in request
    order. minijinja's built-in wrote compact separators, sorted the keys
    and escaped `<` as `\u003c`. Every tool declaration reached Qwen-family
    models in a shape they were not trained on.
  - MiniCPM5's own template calls `tojson(ensure_ascii=False)`. That call
    was a render error, and every request with tools fell back to plain
    ChatML without the tools.
  - `{{ x }}` and `| string` print `True`, `False`, `None` and Python
    literals, as Python's `str()` does. A boolean argument in tool-call
    history used to render as `true`.
  - Checked against transformers 5.17 `apply_chat_template`, prompt ids
    identical: the original MiniCPM5 template 11/11 (was 5/11), Qwen3 8/8
    (was 5/8), Qwen3.8 8/8 (was 5/8), Hy-MT2 8/8 (was 8/8). The failures
    before were every case with tools or tool history.
- A request with `tools` whose chat template fails to render now gets HTTP
  400 with the template error. Before, the server answered from a ChatML
  prompt without the tools and said nothing.
- Tool-markup tokens that a vocabulary marks as special (`<function`,
  `</function>`, `<param`, `</param>`, `<tool_call>`, `</tool_call>`, as in
  MiniCPM5's original tokenizer) now stay in decoded text. Decoding used to
  drop them, which left calls impossible to parse. Other special tokens are
  still hidden.
- Streaming with tools: text after a held tool-call marker that turns out
  not to be a call is now sent at the end. Before, it was dropped. Markup
  inside `<think>` is not treated as a call.
- Cross-turn KV reuse on Vulkan/DX12 no longer corrupts the next turn. The
  whole-token graph decodes into a device K/V mirror and never wrote those
  rows back to the host cache, while the chunked prefill of a
  pure-attention model reads and appends to the host cache: a reused turn
  found the host cache ending at the previous prompt, attended without the
  model's own answer and wrote the new rows at the wrong index. MiniCPM5-2B
  on an RTX 3090 repeated its tool call instead of answering from the tool
  result (1 of 6 turns right, 6 of 6 with `CMF_KV_REUSE=0`). Before a
  reused turn the rows only the device holds are now copied back to the
  host (one readback per turn), and a recurrent state advanced on the
  device starts the turn fresh; reuse stays on by default. 6 of 6 on both
  MiniCPM5-2B files with no flags; Metal, CPU and models whose prefill runs
  through the graph are unchanged.

## [0.7.5] - 2026-09-24

### Added
- Z-Image on Apple silicon (Metal): the whole image runs on the device —
  the DiT as one resident chain per step reading the file's 8-bit weights
  straight from the mapping (no f16 copies: measured equal or slower on the
  M4 and 11.6 GB), a 64-query attention kernel with prefetch, the CFG pair
  as one batch-2 program, the context refiner, and the VAE decoder on the
  device (512²: 1.0 s, 1024²: 4.8 s). On an M4 the CPU's matrix unit
  (Accelerate) computes a fixed slice of every large GEMM beside the GPU,
  ordered by a shared event, which is bit-stable run to run
  (`CMF_ZI_CPU_FRAC=0` for GPU-only; other Apple chips run GPU-only until
  measured). Mac mini M4 (24 GB), no flags: Turbo 512² in 30 s (was 82 on
  the CPU path) and 1024² in 160 s (was 372); the base model 512² in
  232 s and 1024² in about 21 min; ~8 GB of memory. The chain's GEMMs run
  at 91–94 % of the M4's measured simdgroup-matrix peak (3.55 TFLOPS);
  attention is the remaining gap. One DiT step matches the CPU path to
  1e-3 and the fp32 oracle as closely as the CPU path does; whole images
  ≥ 45 dB against the CPU path on every case but one Turbo seed (32 dB,
  itself closer to fp32 than the CPU path's own image). diffusers bf16 on
  MPS takes 4.8 s per 512² forward on the same Mac (ours 3.6 s) and swaps
  at 1024².

- `CMF_ZI_ACC16` / `CMF_ZI_TILE16`: a flushed f16-accumulate arm of the
  Z-Image GEMM, measured and left off. It is 19–21 % slower per step on an
  RTX 3090 and 20–50× less precise per GEMM, because the tensor core
  rounds the f16 accumulator after every MMA.
- `CMF_ZIMAGE_TE_DEV`, `CMF_TE_TAPS`: device text-encoder projections with
  exact host fallback, and per-layer taps. They show that the 3–7 % the
  device text encoder used to cost came from its host int8-activation arm.
  Device projections with the exact fallback reach the exact encoder's
  numbers.

### Fixed
- Z-Image on Vulkan: in a CFG pair, the first item now matches its own
  single forward bit for bit. Before, it was 2.2e-4 off, because rows past
  the end of its attention segment took part in the flash kernel's
  workgroup-wide rescale decision. Turbo output is unchanged bit for bit.
  Base output changes by rounding only: 26.58 dB before and 26.64 dB after
  against diffusers bf16, base 1024² with 28 steps.
- The Qwen3 text encoder's exact mode keeps F32 projections (Z-Image's
  bf16 `layers.6.mlp.down_proj`) on the host f32 GEMM. With the device on,
  they had gone through the tf32-class cooperative GEMM, which moved the
  residual by 2.2e-4 from the massive-activation layer on (only with
  `CMF_ZIMAGE_TE_GPU=1` / `CMF_ZIMAGE_TE_DEV`; the default output is
  unchanged).

## [0.7.4] - 2026-09-24

### Added
- Z-Image text-to-image (Tongyi-MAI's Z-Image-Turbo and the Z-Image base
  model): `cortiq imagine <file.cmf> --prompt …` renders with the recipe
  stored in the file (Turbo: 1024², 8 steps, no CFG; base: 28 steps,
  guidance 4 with CFG, negative prompt) and exposes every option
  (`--width/--height`, `--steps`, `--cfg`, `--negative-prompt`,
  `--cfg-normalization`, `--cfg-truncation`, `--shift`, `--seed`,
  `--num-images`, `--max-sequence-length`, `--out`). `cortiq imagine-pack
  <diffusers dir>` packs the 6.15B DiT, the Qwen3-4B text encoder (layers
  0..34, `hidden_states[-2]`) and the Flux VAE into one file; the defaults
  are an 8-bit DiT and an 8-bit text encoder with `layers.6.mlp.down_proj`
  kept bf16 — measured: the 4-bit DiT loses 3–15 dB of image PSNR, the
  8-bit one is comparable to bf16 inference, and a 4-bit text encoder loses
  6–10 dB. A CPU-exact reference path (`CMF_GPU=0`) matches diffusers fp32
  to 5e-5 on the final latent (PNG 78 dB).
- On Vulkan (NVIDIA, 32-wide subgroups) the whole image runs on the
  device: a tensor-core f16 GEMM (`zi_mm`, 55–61 TFLOPS on an RTX 3090),
  flash attention without a score matrix (`zi_flash`, 51–54 TFLOPS), a
  resident chain that keeps the hidden state on the GPU for the whole
  step, CFG as one batch-2 forward, a resident VAE decoder (1024²:
  0.5 s instead of 40 s), a device q8→f16 plane build (0.8 s instead of
  10 s) overlapped with the CPU text encoder, and f16 range guards for the
  SwiGLU hidden, the attention input and the qkv panel. RTX 3090, no
  flags: Turbo 512² in 4.6 s and 1024² in 11.4 s per process (steps at
  0.255 / 1.04 s, the speed of diffusers bf16 on the same card, with
  14–15 GB of VRAM against 20–22), the base model 16.2 s and 60 s. The
  text encoder stays on the CPU with an exact AVX2 q8 kernel (0.6 s;
  3.3× more accurate than the int8-activation kernel). The device path
  matches the CPU path to 9e-4 per DiT step and ≥45 dB per image.
- Lumina-2 and every other model are untouched (their parity tests pass).

## [0.7.3] - 2026-09-23

### Changed
- Native Metal is now fast with no flags at all. Qwen3.8-27B q4tp on an
  M4 (24 GB), the 0.7.2 and 0.7.3 binaries alternating in one cooled
  window: a code prompt at the CLI defaults (sampling 0.7 / repetition
  penalty 1.1 / top-k 40) 6.5 → 16.1 tok/s, the same prompt with
  `--greedy` 13.6 → 17.3, a 40-token answer 10.3 → 17.4, the speculative
  bench 15.3 → 20.0, a greedy essay 6.8 → 8.1 and a Russian one
  7.1 → 8.1, a sampled essay 6.8 → 6.7, plain decode 6.70 → 6.77. Greedy
  output is byte-identical to 0.7.2 on code, essay and Russian prompts.
  The pieces follow.
- Native Metal runs its fastest known configuration with no environment
  variables, and says so: the first generation logs one line under
  `RUST_LOG=info` (`metal native: spec k=7 greedy (batched verify, draft
  shortlist 65536, trial: proxy), state4 on, async replay on, prefill
  graph on, MTP graph on, attend auto, probe bypassed (q1 force)`). The speculation
  trial no longer times eight plain tokens inside every answer on Metal
  (about 1.1 s on the 27B at ~143 ms a token): the loop speculates from
  the first token, keeps speculating while the rounds land 3.5+ tokens
  each, and otherwise times the plain path over the fewest tokens that
  measure it (two on the 27B, up to eight on a small model) before the
  unchanged keep/stop rule decides. Greedy output is byte-identical to
  0.7.2 on the code, essay and Russian prompts.
- Native Metal speculates on the sampling and the penalized arms by
  default, not only on plain greedy: the Metal verify tile is flat in
  the batch (a round costs ~1.9 plain tokens), so both pay there where
  they did not on the 5090. Before this Metal speculated only for greedy
  decoding without penalties, so the CLI's own defaults (temperature 0.7,
  rep 1.1) never did. Measured on the 27B / M4 against 0.7.2, cooled and
  interleaved, CLI defaults with seed 42, code prompt: 6.5 → 16.1 tok/s;
  greedy with rep 1.1 (`--temperature 0 --rep-penalty 1.1`) speculates
  with the text byte-identical to the plain path and to 0.7.2 (code and
  essay prompts). The per-round watchdog
  still turns speculation off where it loses. `CMF_GRAPH_SPEC_SAMPLE=0`
  keeps the sampling arm plain, `CMF_GRAPH_SPEC=0` all of it; a sampled
  answer for a fixed seed differs from the previous binary (the
  speculative sampler draws the same distribution through a different
  random stream). wgpu/CUDA/CPU keep their gates.
- Suppressed token ids (`enable_thinking: false` over the API suppresses
  `<think>`) no longer keep a request off the speculative path on native
  Metal: the draft and the verify mask the same ids, and the
  penalized-argmax verify regime scores them exactly. wgpu/CUDA/CPU keep
  the old rule — penalties and suppressed ids take the plain path there —
  because no card but this Mac was measured.
- OpenAI endpoints: `temperature: 0` is greedy in the `cortiq run
  --greedy` sense (repetition penalty 1.0 unless the request sets one),
  so a greedy request speculates; `repetition_penalty` and
  `presence_penalty` are accepted as vLLM-style request fields on
  `/v1/chat/completions` and `/v1/completions`.
- The native-Metal verify reads back b draft ids instead of b × 248320
  logits when the round is plain greedy: `argmax_rows` reduces each row
  on the device (the host's tie rule, the highest index among equal
  maxima), and the logits readback stays for sampling and penalties.
  The verify's b-row scratch is sized once for eight rows, so a round
  of a different width no longer allocates fresh Shared buffers — their
  first touch is zero-filled by the driver inside the command buffer,
  which is what the 400+ ms outlier rounds were (two in 34 on a code
  prompt, now none). The MTP warm-up is split into submit and finish so
  its wait overlaps host work. `CMF_GRAPH_SPEC_TIME=2` prints per-round
  host stamps; `CMF_METAL_VBUF_BC=0` restores the old scratch sizing.
- A native-Metal speculative round drafts its whole chain in ONE command
  buffer. The k MTP steps are encoded back to back; between them the
  device closes the loop the host used to close — `argmax_slot` picks
  each step's draft id from the head's logits (the sampler's tie rule,
  the highest index among equal maxima) and `embed_q4tp_norm` gathers
  and normalises that id's embedding row straight out of the q4tp table
  — so the round pays one submit and one wait instead of seven of each.
  The shortlist-versus-full-head decision is taken once before the chain
  (`draft_full_streak` only moves on a commit, so per-step and whole-
  chain see the same head), the MTP KV mirror advances one row per step
  and the k appended rows land in the CPU cache exactly where k
  `mtp_step_metal` calls would have left them. The chain takes the round
  only when it is plain greedy on a q4tp embedding table of the loaded
  blob; anything else (sampling, penalties, DSV4/Qwen4-exp/G3n routing,
  a Prism inverse embedding) falls back to the per-step path, and
  `CMF_MTP_CHAIN=0` forces it. Qwen3.8-27B q4tp on an M4 (24 GB), a code
  prompt at 160 tokens, k=7, three runs an arm interleaved on a quiet
  machine: the round's draft phase 35.5 → 31.6 ms, the round
  272 → 268 ms, decode 16.8 → 17.1 tok/s, acceptance unchanged. Greedy output is byte-identical
  to 0.7.2 on the code, essay and Russian prompts, and the per-round
  draft ids are identical to the per-step path's.
- Native Metal speculation folds the GDN state with a 4-lane re-tile of
  the state kernel (`gdn_state_b4`, `CMF_METAL_STATE4=0` restores the
  old tile): the 27B verify pass over 8 rows spends 6.7 ms on the state
  instead of 16.4 and a 5-token replay 4.8 instead of 11.8. The
  speculative commit's replay now runs on a second command queue behind
  an `MTLSharedEvent`, overlapped with the next round's draft chain
  (`CMF_METAL_ASYNC_REPLAY=0` keeps it synchronous); every reader of the
  GDN owners — the plain forward, the rows graph, the session export,
  the sequence reset and the pipeline drop — collects it first, and a
  failed replay fails the generation closed. Qwen3.8-27B q4tp on an M4
  (24 GB), cooled and interleaved against the 0.7.2 binary: plain
  6.71 → 6.74 tok/s, a code prompt with speculation 10.9 → 11.5, the
  speculative bench 15.3 → 15.9; a round is draft 32 + verify 229 +
  commit 5-21 ms (was verify 253, commit 25-45). Greedy output is
  bit-identical to 0.7.2; the commit oracle (`CMF_METAL_VERIFY_CHECK=2`)
  reads the appended K/V rows exactly and the GDN states within 1.2e-3
  of the plain path (8e-4 with the old state kernel over the same 15
  rounds of a code prompt).

### Fixed
- A speculative round no longer runs past `max_tokens`: the round's
  draft depth is capped by the tokens left, so `-n 40` returns 40 tokens
  (0.7.2 could return a token or two more, and a server response could
  exceed its `max_tokens`). The cap is applied before drafting, because
  the accepted drafts are already in the KV cache when the round returns;
  a capped tail round does not move the adaptive draft depth.

## [0.7.2] - 2026-09-23

### Changed
- Speculative decode picks its draft depth adaptively: a round starts at
  k=3 on discrete cards (7 on native Metal, whose verify tile is flat in
  the batch) and moves with the accepted fraction — up to the card's
  optimum while nearly every draft lands, down to 2 where fewer than half
  do. The verify's cost climbs with the rows on a discrete card (RTX PRO
  4000, Qwen3.8-27B q4tp: 52 ms at 2 rows, 74 at 5, 80 at 6), so prose
  wants a short round and code or the repetitive bench a long one:
  measured k=3 33.6 vs k=5 27.6 tok/s on an essay, 45.6 vs 38 on code.
  `CMF_GRAPH_SPEC_K` still pins it; `CMF_GRAPH_SPEC_TIME=1` prints the
  moves.
- The draft head's vocabulary shortlist (`CMF_DRAFT_VOCAB`, default 65536,
  the cut the native Metal draft already took) now applies on wgpu too — a
  draft step reads 170 MB of head instead of 660 — and it is adaptive: a
  committed id from the high table (at or above 131072, where Cyrillic and
  CJK sit in Qwen's vocabulary) switches the next 16 draft steps to the
  full head, so Russian or Chinese prose keeps the full-head acceptance
  while Latin text keeps the cheaper draft. RTX PRO 4000: bench 50.5 →
  54.9 tok/s, a code prompt 38.7 → 42.3, Russian prose unchanged; on an M4
  the shortlist halves the draft (66 → 32 ms for seven steps).
- `bench --ignore-eos` is a loop flag now, not a sampler suppression. The
  suppression counted as a penalty and switched the speculative round and
  the greedy burst off, so `bench --ignore-eos` never measured either
  (`mtp_drafted` stayed 0 on every card). Qwen3.8-27B on an RTX PRO 4000
  reads 54.7 tok/s with the default speculation against 27.6 plain.
- wgpu q4tp matvecs of few row blocks (the GDN and attention projections,
  the FFN down) run on a persistent grid of 192 workgroups
  (`CMF_MV_GRID_NARROW`, `CMF_MV_NARROW_BLOCKS`): measured on an RTX PRO
  4000 the GDN block 9.72 → 9.08 ms and the down projections 3.37 → 3.12 ms
  a token, while the same cap on the wide gate+up lost 6.5% and stays off.
- The GDN a/b control projections (two f32 [heads, hidden] planes a layer)
  take a vectorized 256-lane kernel instead of 64 lanes of scalar loads:
  31 → 8 µs a layer, 1.1 ms a token on Qwen3.8-27B, output unchanged
  (`CMF_MV_PAIR4=0` restores the old kernel).
- The int8 speculative verify runs eight rows a workgroup (two a lane,
  `q4tp_matvec4_bk8h`, bit-identical to the sixteen-row kernel): 74.4 →
  72.4 ms for five rows on an RTX PRO 4000; `CMF_VERIFY_HALF=0` reverts.
- The greedy burst (`CMF_MULTISTEP`) keeps the mid-stack chain split for
  steps > 1, so its k frames of host encode overlap the card instead of
  serializing before one submit; still opt-in (+2% on a bare-metal card,
  the win is on virtualized queues where a submit costs ~0.7 ms).

- The batched graph prefill is the default on discrete cards whenever the
  prompt takes the graph route (GDN hybrids and MoE stacks): 32 positions
  per submit instead of one. Qwen3.8-27B q4tp on an RTX PRO 4000 reads a
  2048-token prompt at 53 tok/s against 28.5 (TTFT 38 s against 72).
  Prompt chunks keep f32 activations (the int8 batched matvec is the
  speculative verify's alone). The batched kernels accumulate in a
  different order than the per-position walk — after a 600-token prompt
  the hidden state differs by ~7% of its rms at the worst element, the
  same band as Metal against the CPU — so a long prompt's greedy
  continuation can resolve a near-tie differently (both continuations
  were measured plausible; the first token and its margin agree).
  `CMF_BATCH_K=0` restores the per-position walk; `bench` reports the
  route the pipeline actually takes.
- Native Metal: the GDN run of the token graph encodes a whole run of
  layers into ONE compute encoder instead of seven per layer, and the
  speculative verify's chunk attend no longer walks the K mirror a seventh
  time for an attention-importance mass that nothing reads. Both are
  structural: a cooled, alternating A/B on an M4 (Qwen3.8-27B q4tp)
  measured them neutral (plain 6.65 vs 6.63 tok/s, GPU span 145 ms either
  way; code with speculation 10.5 vs 10.5), greedy output byte-identical.
  The draft depth stays pinned at 7 on Metal — its verify tile is flat in
  the batch, so a shorter round only forfeits tokens.

### Measured and closed (kept behind flags so they are not re-opened)
- `CMF_VERIFY_COOP=1` (the verify on the cooperative-matrix GEMM): 175 ms
  against 73 for five rows — a 64-row tile over five live rows does not
  stream, although the same kernel wins the k=32 batched prefill 1.7x.
- `CMF_VERIFY_STAGE=1` (activations of the whole batch staged in
  workgroup memory per 64-group slab): 99.9 ms against 74.4 — the slab
  barriers cost more than the L2 traffic they save.

## [0.7.1] - 2026-09-23

### Fixed
- Metal: a model whose file exceeds `maxBufferLength` (the 15.8 GB
  Hy-MT2-30B-A3B on a 24 GB M4, cap 13.6 GB) maps as overlapping windows,
  and the MoE jobs kernels — which read expert bases the select kernel
  emits — refused the windowed arena, so every MoE layer of such a file ran
  on the CPU. The jobs kernels now take up to four windows and the stride
  and resolve the window themselves (`WeightArena::locate` on the device).
  Hy-MT2-30B-A3B on the M4: 17.9 → 32.3 tok/s, one command buffer per
  layer, greedy output identical to the CPU path.
- Metal: the token-graph select kernel learned sigmoid scores with a
  selection bias, the routed scale on the routed mix only and an ungated
  shared expert (weight 1), so hy_v3 / DeepSeek-style routers ride the
  graph instead of the CPU; the softmax / gated contract is unchanged.
- wgpu: prompt ingest of MoE models with no linear-attention layers
  (Hy-MT2-30B-A3B, Qwen3-MoE-style stacks) went through the chunked host
  prefill, where every expert ran on the CPU — 8 tok/s on an RTX PRO 4000
  against 53 of decode. The graph-prefill predicate now admits MoE stacks
  when the whole model is resident (per-position: 65 tok/s on a 41-token
  prompt, 56 at 512; `CMF_BATCH_K=32` batched: 80 / 71), and the batch
  graph's admission stopped rejecting sigmoid / biased routers it already
  implemented. With a VRAM prefix the chunked path stays, because the
  per-position walk would finish every prompt position on the host. The
  same predicate carries LFM2.5-8B-A1B (short-conv + MoE, no GDN): 33 →
  166 tok/s of ingest on the same card, greedy output unchanged.

## [0.7.0] - 2026-09-22

### Added
- Tencent HunYuan support: the dense family (`hunyuan_v1_dense` — Hy-MT2-1.8B
  / 7B) and the hy_v3 MoE (Hy-MT2-30B-A3B). The converter maps
  `query_layernorm` / `key_layernorm`, `mlp.router.gate` and
  `mlp.shared_mlp` onto the canonical layout, applies the NTK-alpha RoPE
  base once (`base · alpha^(d/(d−2))`, full native window), reads the
  sigmoid + expert-bias router with `route_norm` and
  `router_scaling_factor`, adds `eod_token_id` to the stop set, and skips
  the duplicated tied `lm_head` of the dense checkpoints.
- `ModelArch::qk_norm_after_rope`: per-head q/k RMSNorm applied after RoPE
  (HunYuan dense). Honoured on the CPU path and by the Metal
  (`attn_rope_qkn`, `attn_rope_qkn_b`, `chunk_rope_kv`) and WGSL
  (`attn_rope_qkn`) rope kernels via flag bit 32; the default order is
  unchanged for every other family.
- `cortiq import-gguf` decodes ggml `STQ1_0` (Tencent AngelSlim sparse
  ternary, 1.3125 bpw) and carries it over as `q1t` **exactly** — per-group
  scale, base-3 codes, empty overlay — never through a second quantizer.
  `--quant q1t` on such a file keeps the non-ternary token table at
  `q8_2f`. New `--tokenizer-dir DIR` embeds the vendor `tokenizer.json` and
  chat template verbatim for pre-tokenizers the GGUF reconstruction cannot
  express (HunYuan splits digits 1–3 and isolates CJK).

- The wgpu whole-token and batch graphs now carry a routed scaling factor
  (`routed_scaling_factor`, applied to the routed mix only) and an UNGATED
  shared expert (weight 1), and the batch select kernel learned sigmoid scores
  with a selection bias. Before, any MoE layer with a scale ≠ 1 or a shared
  expert without a gate fell to the per-op path whole — Hy-MT2-30B-A3B decoded
  at 1.2 tok/s (145 submits/token) on an RTX PRO 4000; on the graph it decodes
  at 53 tok/s with 12 submits/token. Softmax / gated models pass scale 1.0 and
  the old flag bits, so their kernels change no bit.

### Fixed
- 0.6.9 regression: `prism::is_inverse_embedding` answered the embedding's
  name before the Prism header gate, so every non-Prism file whose
  embedding row is decoded through `row_f32` (any q4t/q4tp/q8_2f embedding)
  panicked with "Prism tensor without prism_hadamard metadata" on the first
  token. The header gate now comes first; regression test
  `tests/prism_guard.rs`.

### Changed
- The release version is `0.7.0` across the workspace and all internal crate
  dependency constraints.

## [0.6.9] - 2026-09-20

### Added
- Added the explicit `q2tp_affine` dtype-16 Prism profile with signed
  Hadamard and affine metadata. It preserves ordinary `q2tp` midrise semantics
  and requires the corresponding feature bits at load time.
- Added streamed affine conversion, descriptor validation, and CPU/GPU
  regression coverage for the affine Q2TP operator while retaining the public
  Qwen Image modules and existing backends.

### Changed
- Native Vulkan and Metal dispatch use the affine operator only for validated
  tensors; unsupported or malformed tensors keep the established fallback.
- The release version is `0.6.9` across the workspace and all internal crate
  dependency constraints.

### Known limitations
- The affine Bonsai profile is an experimental, model-specific text-generation
  path. Reported quality and speed are workload/device measurements, not a
  general performance guarantee; no VLM support claim is made for that model.

## [0.6.8] - 2026-09-11

### Added
- Native Qwen-Image-Edit-2509 image editing with a ready self-contained
  `qwen-image-edit-2509-q4tp.cmf` bundle. The bundle embeds the Qwen Image
  transformer, Qwen2.5-VL text/vision encoder, tokenizer/processor/config,
  VAE, scheduler, and bundle manifest; `cortiq imagine` accepts one or more
  reference images and writes PNG, JPEG, or PPM output.
- `cortiq imagine-pack --bundle ROOT --out FILE.cmf` for building the one-file
  bundle from standalone transformer, encoder, VAE, and scheduler files;
  standalone component files remain supported.
- `cortiq imagine-pack --component qwen-text-encoder|qwen-vae` for packing the
  official Qwen companion components.
- A focused [Qwen Image guide](docs/QWEN_IMAGE.md) with pinned source
  revisions, one-file and standalone run commands, and the canonical 1024²
  reference-area profile.

### Changed
- Qwen Image transformer GGUF import remains the standalone transformer
  conversion. After packing the companion components, `imagine-pack --bundle`
  creates the one-file edit artifact; a bundle defaults all component loaders
  to itself and explicit `--text-encoder`, `--vae`, and `--scheduler` options
  remain available.
- Native Qwen Image automatically selects the capability-gated resident Vulkan
  forward when its memory contract fits. Hidden state stays on the device across
  transformer blocks, with one final readback per forward; CPU and Metal fallback
  paths remain available.
- Qwen Image defaults to 1024×1024 output and 40 steps; Lumina defaults remain unchanged.

### Known limitations
- Qwen Image editing is available, but image-quality validation remains incomplete.

## [0.6.7] - 2026-09-11

### Added
- Streaming GGUF-to-CMF import for Qwen Image transformer checkpoints, including
  Qwen-Image-Edit-2509 Q6_K. Tensor names and floating-point bytes are preserved;
  existing GGML decoders convert quantized weights into native CMF formats.
  Transformer geometry is inferred from tensors and stored with the component.
  Its default Q8 profile uses the existing two-field codec to retain precision
  in modulation weights with large outliers.
- DeepSeek-V4.1-Flash Q4TP text and image inference support, including the
  native Engram byte tables, CED/CSA2 cache and index contracts, and the
  portable CPU fallback.
- A bounded packed main/index KV representation and the Vulkan attention/output
  tail for V4.1. The GPU path gathers selected rows only and preserves sink and
  logical-position semantics.

### Changed
- The opt-in CMF_DSV41_FUSED_Q=1 path reuses the existing GPU frame for the
  V4.1 Q projection and forward RoPE. The default query path remains unchanged;
  set CMF_DSV41_FUSED_Q=0 to keep it disabled.
- V4.1 retains a capability-gated dynamic MoE GPU path, BF16 boundaries and
  explicit CPU fallback. CMF_DSV41_PROF=1 enables one compact cumulative
  stage report for measurements.

### Fixed
- Concurrent Linux CPU pool construction no longer races on a shared worker
  registration barrier, which could leave inference or tests waiting forever.
- V4.1 GPU attention adapter materialization now uses the final normalized
  query contract and bounded selected-row storage, avoiding whole-history
  uploads and preserving CPU/GPU output layout.


## [0.6.6] - 2026-09-08

### Added
- Qwen3.8-27B Q4TP's opt-in `--o1` path now keeps an exact prefill and
  lead-in through the skeleton-safe boundary (`window + sink + 8 + 1`), then
  switches to bounded Nyström state. Sequential, batched, pair and split
  handoffs are covered, and a failed transition terminates the request until
  the normal reset boundary.

### Changed
- The Vulkan/wgpu O(1) landmark inverse readout computes independent output
  columns in parallel while preserving the existing per-column arithmetic and
  CPU/GPU parity. The default profile remains `m=32`, `window=128`, `sink=4`;
  `window=2048` remains experimental.
- In a matched six-run Qwen3.8-27B Q4TP screen on one RTX PRO 4000 Blackwell
  Vulkan setup (`ctx=8192`, 128 output tokens), TTFT median moved from
  73.8218 s to 68.3111 s (−7.46%) and steady decode from 25.7715 to
  26.1725 tok/s (+1.56%). Each run produced 128 tokens with 127 full-graph
  and 0 graph-miss tokens, 16 O(1) device layers, and 46,236,672 bytes of
  O(1) device state; the profile was `m=32`, `window=128`, `sink=4`,
  `CMF_O1_PREFILL=256`, `CMF_BATCH_K=128`, `CMF_BATCH_COOP=1`, and
  `CMF_MTP=0` (MTP off); this is a single-model, single-hardware result.
- The public Rust O(1) lifecycle is additive: `Pipeline::o1_begin_with_prefix`
  accepts an optional calibration prefix, and `Pipeline::o1_seal_checked`
  returns `Result<bool, String>` for callers that need transition errors.
  Existing `o1_begin`/`o1_seal` and the existing `Result`-returning forward and
  scoring signatures remain; those paths now surface deferred transition
  failures, so callers should propagate their existing `Err` results.

### Known limitations
- O(1) remains an opt-in approximation with an exact near window; it does not
  claim universal speed, exact unbounded-context recall, or a quality gain.
  `convert --o1` changes runtime attention behavior without native training.
- The corrected activation-tape replay is an opt-in test via
  `CMF_O1_REPLAY_TAPE`; no activation tape is bundled in the source or
  packages.

## [0.6.5] - 2026-09-08

### Changed
- Qwen Q4TP ordinary decode and the opt-in bounded O(1)/MTP graph paths now
  keep graph admission, device-state restore and token outcomes explicit, so
  a failed graph cannot be reported as a successful cancellation or silently
  continue from stale recurrent state.
- NLL/PPL scoring now returns runtime failures through the CLI, skill quality
  gates, GPTQ capture and maintained probe examples. Exact scoring remains the
  reference path for release measurements. This is a source API change:
  public `nll_ids_*`, `ppl_ids*`, `nll_ids_o1` and
  `probe_ffn_mass_batch` return `Result`; external Rust callers must handle
  those errors.
- The release workflow accepts a build-only manual dispatch that runs the
  complete package matrix while skipping GitHub release attachments; tag and
  attachment defaults remain unchanged.
- The 0.6.5 baseline adds Spectra's streaming dual-energy X-ray colorizer and
  portable profile serialization across core versions, and streamlines the
  project documentation.

### Fixed
- Qwen graph verification restores speculative KV/GDN state at the accepted
  cursor and records bounded prefill provenance in benchmark output.
- Windows release archives now emit portable LF checksum files.

### Known limitations
- O(1) retrieval and speculative paths remain opt-in experimental diagnostics;
  exact ordinary scoring is authoritative and no retrieval profile is promoted
  by this release.

## [0.6.4] - 2026-08-27

### Added
- Explicit IBM Granite 4.2 support for the 3B, 8B and 30B dense reasoning
  models, including their direct `attention_multiplier`, embedding/logit
  multipliers, GQA geometry and exact upstream thinking/non-thinking chat
  template.
- Published Q4TP and Q8_2F CMF profiles for every Granite 4.2 size. The Q4TP
  profile keeps the 100,352-row input embedding and untied `lm_head` in
  Q8_2F so both vocabulary boundaries retain the higher-quality layout.

### Changed
- Dense Vulkan execution now derives a fixed GPU layer prefix from the
  detected memory budget and runs an mmap-backed CPU tail when a model is
  larger than VRAM. Batched prefill and decode share the same boundary;
  `CMF_GPU_VRAM_MB` can impose a stricter ceiling.
- GPU KV mirrors start at 512 positions and grow geometrically rather than
  reserving a model's advertised maximum context on the first token.
- Metal and Vulkan graphs carry each model's explicit attention scale through
  single-token, split-context and batched paths. Granite no longer falls back
  solely because its scale differs from `1/sqrt(head_dim)`.

### Fixed
- Q8_2F graph payload accounting includes both fields for prefill and decode,
  preventing hidden re-uploads and driver-memory amplification on constrained
  cards. CPU tails are protected from accidentally re-entering the GPU arena.
- Vulkan graph admission checks the complete live payload before upload and
  leaves a physical driver/workspace reserve, allowing Granite 30B Q4TP and
  Q8_2F to complete under tested 16 GiB-equivalent budgets instead of OOM.
- Standalone wgpu attention parity helpers now populate the explicit scale
  field introduced for Granite; their previous zero-filled compatibility word
  made the direct GQA test compute uniform attention.
- The multilingual tokenizer parity test truncates its corpus only at a UTF-8
  character boundary instead of panicking when byte 20,000 splits a codepoint.

## [0.6.3] - 2026-08-27

### Added
- The DeepSeek-V4 q4tp MTP draft can use a protected `3 × 40 + shared`
  subset of the unified global expert arena. Its five-position graph now
  addresses the same descriptor-indexed banks on a batch axis; the old
  independent draft pack reproduced an A40 OOM after the trunk was loaded.
- A dedicated `qwen4_exp` runtime implements Qwen3.8-Flash-Next's four-stream
  Gated Residual, GDN/QSA split, PLE n-gram path and 512-expert MoE. Both the
  mixed q4tp/q8_2f quality profile and the smaller q2tp/q4tp/q8_2f profile run
  from the same mmap-backed artifact on CPU and supported GPUs.

### Changed
- Shared-pool speculation is not armed merely because a draft frequency
  tally exists. The exact zero-knob path measured 2.06–2.45 tok/s; two cold
  general-mode draft misses reduced the short run to 0.5 tok/s. Explicit
  `CMF_DSV4_SPEC=1` keeps the diagnostic path available until a held-out
  acceptance/tok/s profile proves that it pays.
- Qwen q2tp automatically selects the exact dynamic Vulkan MoE path on
  supported GPUs with at least a 14 GB budget, while q4tp retains the faster
  measured CPU/GPU auto plan. At a 16 GB budget on RTX 5090, q2tp reaches
  7.13–7.34 tok/s steady; at 32 GB, two warmed runs reach 6.58–6.62 tok/s.
- The Qwen expert arena requests 75% of the advertised budget before the
  allocator's driver/workspace reserve. Cache metadata is now a dense
  layer/expert table with an O(1) free list and lazy admission counters.

### Fixed
- Expected DSV4 batch-preflight refusals (the first chunk has not transferred
  state ownership yet; a one-token tail cannot batch) are debug diagnostics,
  not warnings. Both cases immediately take the exact fallback and no longer
  look like generation errors in a normal run.

## [0.6.2] - 2026-08-24

The first tag whose release binaries actually build: 0.6.0 and 0.6.1
tag builds died on unix-only code in the CLI. Note on lineage: the
global-arena code below physically entered the 0.6.1 crate build (it was
swept into that commit alongside the portability fix); 0.6.2 is the
release that completes and documents it.

### Added
- **Unified global Q4TP expert pool for DeepSeek V4 on Vulkan.** One physical
  segmented arena is shared by every layer, with a live
  `(layer, expert) -> slot` table. Layers borrow unused capacity from one
  another; pinned shared experts and a protected per-layer floor prevent the
  cyclic-scan collapse of a plain global LRU. The eight descriptor-indexed
  segments keep every storage binding below Vulkan's 4 GiB range.

### Changed
- Nearby `<model>.moe-mass.json` files are no longer loaded automatically.
  A hard routing mask is a diagnostic experiment only and now requires an
  explicit `CMF_MOE_MASK`. Production acceleration preserves the complete
  router and services a non-resident winner through an exact refill/cold
  completion.

### Fixed
- The global arena leaves an automatic 2–4 GiB workspace for late
  attention/KV peaks instead of sizing itself from apparently free startup
  VRAM.
- `CMF_DSV4_MOE_CHECK=1` now keeps its reference recomputation inside
  `cpu_scope`. The purported CPU oracle previously let generic matvec upload a
  second expert cache to the GPU and caused an OOM after otherwise-correct
  global-pool layers.
- The runtime now applies the embryo short conv (`vmf_attn.conv1d.weight`,
  genomes born with `--conv-k`): a causal depthwise conv before the mixer
  projections, its k−1-input ring kept at the tail of the layer state so
  decode stays O(1), with the speculative pair lane advancing a tentative
  ring exactly like the phase state. The projections are trained on the
  conv output — ignoring the tensor scrambled the layer (heldout PPL
  93 539 → 48.9 after the fix; the conv-free path is untouched).
- Release binaries build on Windows again: one last un-gated
  `std::os::unix::io::AsRawFd` import in `bench --bw` (the 0.6.1 sweep
  missed it because only the engine, not the CLI, was cross-checked).

## [0.6.1] - 2026-08-24

### Fixed
- The release binaries build again on Windows and iOS: the 0.6.0
  residency/bank code used `std::os::unix` positional reads and the
  libc crate's `atexit` unconditionally. Reads go through a per-target
  helper now (pread on unix, `seek_read` on windows), and the prefetch
  exit hook calls the C runtime's `atexit` symbol directly.

## [0.6.0] - 2026-08-24

DeepSeek-V4-Flash q4tp on one GPU measured up to 21.5 tok/s on an A40
46 GiB with a task routing mask. That historical number is not an exact
general-model result: later long autoregressive validation rejected the mask,
and the Unreleased section removes its implicit activation. The remaining
machine-dependent acceleration defaults require no environment knobs.

### Added
- **Dynamic LRU expert slots**: the packed subset follows the router
  instead of a load-time frequency guess. A miss is fetched into an LRU
  slot within a per-machine quota; the device still routes for real and
  returns unmapped winners as cold picks for the CPU — a wrong
  prediction costs one unused fill, never a wrong number.
- **Chain-of-one**: a partial layer runs as ONE submission — attention,
  folds and the subset MoE in a single frame, per-(kv, layer) cold/post
  slots, exact cold correction from the preserved post. Default-on under
  a device.
- **Zero-knob DSV4 defaults**: adaptive VRAM margin (1-2 GiB physical
  reserve instead of a flat 8 GiB), expert slots split across the
  remaining layers so the stack's head cannot evict its tail, the
  host-to-VRAM bandwidth measured and driving the refill quota, the
  batched verify-chain sized by VRAM, and the MTP draft in the FILE'S
  OWN quant (q4 for q4tp) gated by a geometric VRAM check — the
  at-upload q4-to-q2 requant that fed the draft a coarser model than its
  verifier is no longer the default path.
- **Task-mask sidecar experiment** (superseded above): this release could
  load `<model>.moe-mass.json` automatically. Short-window PPL was not a
  sufficient safety gate; this behaviour is retained here only as release
  history and is disabled in the next build.
- **`cortiq bench --bw`**: the three bandwidths the offload split is
  arithmetic over — host-RAM copy, host-to-VRAM upload (submits
  included), and storage read with the cache dropped — measured once
  per machine, in the spirit of calibrate-not-guess.
- **Embryo: a short causal conv before the mixer projections**
  (`--conv-k`): the twin-pair diagnosis said the hybrid's gap to full
  softmax is short-range mixing, and a free 4-tap conv equals a paid
  softmax anchor (-7% ppl at zero step time); gradchecked whole-graph.

### Changed
- **The pool wakes only as many workers as the job has grains** — a
  361-dispatch DSV4 token stops paying 380 unparks per dispatch; big
  matvecs still take every worker.
- The four-row gate/up path shares one activation load and now serves
  q2tp in chain-of-one and batch verify as well.
- `bench --core` warms real decode (including the lazy DSpark pack)
  before its window.

### Fixed
- The chain and batch verify silently miscomputed with partial or
  refilled packs (`remap: None` asserted a build-time packing that no
  longer held): 0 of 625 drafts accepted, wrong experts under plausible
  sums. Both now refuse what they cannot represent, and the chain
  encode ranks over every expert through the live remap when the pack
  is a subset.
- A speculative block could run past `max_tokens` (66 tokens for a
  64-token request); the last verify is clamped to the remaining budget
  before it runs, so KV/state never advance past what the user sees.
- The partial walk's self-poisoning (its frames trusted pooled slots a
  neighbour rewrote) — the walk seeds its own slots at entry.
- The tier prefetch thread raced libc exit and ate the process's
  buffered stdout on short runs; it stops and joins via atexit now.
- The greedy expert pack starved the trunk (22.4 of 24.4 GB budget on a
  32 GiB card): every attention tensor re-uploaded per token. The pack
  spreads across layers and the draft reserve is carved before packing.

### Measured (bench --core steady, one process)
- A40 46 GiB q4tp: 0.665 (old default) -> 1.5-1.8 (exact dynamic LRU).
  The historical 11.0–21.5 masked measurements changed routing semantics and
  are not accepted as production exact-mode results.
- RTX 5090 32 GiB q4tp: 1.14 -> 3.0-3.5 (slots, fetch-all).
- RTX PRO 6000 96 GiB q4tp: 1.5 -> 3.49 (chain-of-one + reuse-gated
  fills). The q2tp 40.2 on the same card remains the speculative
  reference: its expert mass fits the budget whole.


### Notes
- **The Metal path is kernel-bound where the wgpu path was host-bound.**
  Measured on an M4 with MiniMax-H3 at 384×288, nine frames, four steps:
  `q4tp mm x1091: upload 0.7 s · submit+wait 51.1 s · readback 1.3 s` — two
  seconds of host work out of 53, against three quarters of a call on wgpu.
  Unified memory makes the copies free and the kernels already use
  `simdgroup_matrix`; that render is ~210 TFLOP sustained at ~4.1 TFLOPS,
  about what an M4 has. So 0.5.96's win does not port to Macs, and the lever
  there is fewer tokens (`--upscale`, `--stream-chunk`), not a faster GEMM.

## [0.5.100] - 2026-08-22

One flag, and the pipeline it completes. NVIDIA's H3 Super Acceleration
page is a 4-step Turbo draft plus a 3-step LTX refinement — and the
refinement half has been in this engine all along (`ltx-video --video
<dir> --video-strength`). What was missing was the handoff.

### Added
- **`cortiq animate --frames-dir <d>`** dumps every rendered frame as
  `frame_%04d.ppm` — the interchange `ltx-video --video` reads back, and
  the chunk-handoff format for a second machine. The recipe, verified on
  a 5090 (draft 40 s at 512×288×39; refine 499 s at 1024×576):

      cortiq animate h3-turbo.cmf --prompt "…" --frames-dir draft/
      cortiq ltx-video --model ltx25.cmf --prompt "…" \
          --video draft/ --video-strength 0.45 --width 1024 --height 576

  Two range bugs were caught by the round-trip test rather than by eyes:
  `Anim.rgb` is [0, 1] while the LTX frame codec speaks [−1, 1] (an
  unmapped pass ships a washed-out clip, not an error), and the PPM
  writer's truncation is now a rounding, at half a quantisation step.

### Notes
- The two temporal grids differ: H3 renders 17k+5 frames, the LTX VAE
  takes 8k+1 — trim the draft to 33 or 41 frames for the refine until
  the handoff resamples. And the refine's own cost is 76% VAE (encode +
  decode), 20% denoise — which is the measured argument for offloading
  the VAE to a second machine, not the DiT.

## [0.5.99] - 2026-08-21

The other half of 0.5.98: LFM2.5's MoE build now rides the whole-token graph
too. Its router is sigmoid-scored with a per-expert selection bias and no
shared expert — three things the graph's select kernel did not speak, so the
whole model declined to the per-op path at 14.6 tok/s on an A100.

### Added
- **Sigmoid routing with a selection bias in the graph's MoE select.** The
  ranking key and the mixing weight are kept apart — the bias ranks the
  top-k choice and never touches the weights (noaux_tc), renormalisation
  uses the 1e-6 floor, and a model without a shared expert leaves the
  shared slot unwritten instead of requiring one. The softmax arm is
  bit-for-bit the old behaviour, and the subgroup fast-select only runs on
  the plain contract. LFM2.5-8B-A1B on an A100: 14.6 → **123.5 tok/s**,
  output token-identical to the CPU path over greedy runs.

With 0.5.98's short-conv arm this closes the family: 230M ×10, 2.6B ×7.6,
8B-A1B ×8.5, all on the same file the CPU path reads.

## [0.5.98] - 2026-08-21

One graph arm. LFM2.5's mixer — a gated short convolution — had no entry in
the whole-token wgpu graph, so the graph refused the entire model and every
token fell to the per-op path: ~100 submits at ~0.4 ms each, 18.5 tok/s on an
A100 for a 1.4 GB file, 1.6% of the card's bandwidth.

### Added
- **The whole-token graph runs LFM2's short-conv mixer.** The conv ring lives
  on the device in the host's own layout (`[channel][kernel−1]`, slot 0
  newest), seeded from the CPU state at the first decode token — prefill
  stays per-op, so the CPU ring is the truth there. The step kernel reuses
  `gdn_conv`'s binding set, and the two projections ride the graph's
  existing quantized matvec. Measured on an A100 (Vulkan, steady decode):
  LFM2.5-230M 39.0 → **390.6 tok/s**, LFM2.5-2.6B 18.5 → **141.3 tok/s**.
  The MoE build (LFM2.5-8B-A1B) still declines the graph — its
  sigmoid-with-bias router is not graphed yet — and stays on the honest
  per-op path.
- **A probe class whose device arm always declines now settles on the host.**
  A decline carries no timing, so nothing was recorded and the class could
  never decide — `ffn` was still undecided after 9000 calls on an M4,
  alternating arms and paying a failed device attempt on half of them
  (83.55 ms a token against 41.85 with the device off). Sixteen declines
  close the class.
- LFM2.5 support end to end: `Lfm2ForCausalLM` / `Lfm2MoeForCausalLM`
  convert as before, and the chat template's `{% generation %}` /
  `{% endgeneration %}` markers — a transformers training-mask extension
  minijinja does not know — are neutralised with their whitespace control
  preserved, instead of failing the render and silently serving a ChatML
  approximation of a differently-shaped prompt.

## [0.5.97] - 2026-08-21

A 27B specialist bake was attempted on rented hardware three times and died
three different ways, none of them in the arithmetic. What follows is those
three, plus two trainer modes that came out of trying to heal a compressed
model without one.

### Fixed
- **`/proc/meminfo` reports the HOST inside a container**, so the FCD replica
  read 944 GB on a box whose cgroup would hand out 117, concluded the f32
  copy fit with room to spare, streamed nothing and was SIGKILLed a minute in.
  Both memory probes now take the lower of the host figure and the cgroup
  ceiling (v2 `memory.max`, v1 `memory.limit_in_bytes`), and headroom is the
  limit minus what the cgroup already holds. Worth knowing alongside it:
  `/dev/shm` counts against the same limit, so 32 GB of models in tmpfs is
  32 GB the trainer cannot have.
- **The device arm was judged on its first call, which compiles its
  pipeline.** `gemm-nt` on an A100 was timed at 117.01 ms against the host's
  3.19 and sent to the CPU for the life of the process — a 27B bake then ran
  on 2.6 cores with the card idle. The cold flag catches buffer and weight
  uploads but not every pipeline creation (the wgpu path has 21 creation
  sites against 12 cold notes), so the probe now discards one device sample
  per class as warm-up. The decision already compared each arm's best sample;
  this removes the whole class of first-call artefacts rather than one of them.
- **A buffer over the device's limit was fatal instead of declined.** wgpu
  caps one storage buffer at 4 292 870 144 bytes on an A100; a 248 320-token
  vocabulary at hidden 5120 is 5 085 593 600 bytes in f32, and
  `create_buffer` treats the overrun as a validation error that panics. The
  GEMM and attention bake paths now check every operand against
  `max_buffer_size` and return to the host arm, which was sitting right there.
- **The FFN mass probe accumulated zeros whenever the card was on.** The
  fused FFN chain keeps `g` on the device, and the host-side accumulator at
  the bottom of the function only sees what came back — so the probe reported
  a statistic of zeros rather than failing. It now declines the fused chain
  while a probe is installed, which is what the refit pass already did.
- **A fully-open task mask disabled every fast path.** A narrowed file
  carrying an all-ones mask ran 11.0 tok/s against 55.5 on a 27B. The mask is
  dropped at generation and scoring entry when it gates nothing.
- **A per-layer-narrow file could panic in `build_sparse_index`** on the
  start-index computation; the index is clamped to the bit vector.

### Added
- **`cortiq fcd --polish-only`** — `--o1` then names which layers are
  TRAINABLE (their FFN and the two layer norms) instead of which are converted,
  and both teacher and student keep exact attention. This is the shape a
  compression correction has: the damage is in the FFN, not in the attention
  kernel. On a hybrid the eligibility filter used to drop every recurrent
  layer, which silently turned `--o1 deep8` into two layers where 48 of 64 are
  GatedDeltaNet; under `--polish-only` every layer is eligible.
- **`cortiq fcd --teacher <file>`** — distil from a separate, uncompressed
  `.cmf` instead of the model's own frozen state. Without it the KL anchor of a
  compressed model is the damage itself, which makes `--kl 0` the only sane
  setting; with it the anchor is what the model is supposed to do. The two
  files share embeddings and head, so one loss head serves both exactly.
- `cortiq tube-bake` and `cortiq ffn-transpose`, with the probes behind them
  (`CMF_FFN_PROBE_SQ`, `CMF_FFN_PROBE_TOPK`, `CMF_FFN_REFIT`,
  `CMF_FFN_GATE_TOPK`, `CMF_FFN_ORACLE_TOPK`) — a coherent permutation of the
  FFN intermediate axis, cut into segments with a task mask per segment. The
  mechanism is exact (a full-width tube file scores 10.543 against the dense
  10.554) and the bytes convert to speed (27B at half FFN width: 9.82 GB
  against 14.27, 68.5 tok/s against 55.5 on a 5090). Read the note below
  before building anything on it.

### Notes on what did NOT work, so it is not rediscovered
- **Per-task tubes do not pay on real task types.** Across js/java/go/python/
  rust/cpp, a task's own mask is WORSE than one global mask at equal width —
  own/global 1.054 at 75% and 1.113 at 50%. Neighbouring tasks light up the
  same neurons (keep-sets overlap 50–60%), and at widths that survive without
  training the union is 95–99% of the layer, so there is nothing to divide.
  The value is in narrowing plus healing, not in the tubes.
- **Cross-entropy alone is not healing.** Training a narrowed 2B on its own
  answers with no separate teacher made it worse in the training domain and
  out of it: code held-out 4.588 → 4.898 against a dense 3.618, wikitext
  20.82 → 21.03 at its best step and 26.11 by step 60. Distillation from the
  dense file moves the other way (6.38 → 6.35 in fifteen steps, teacher 5.05).
- **Two-bit weights do not hold a dense 27B without training.** The file
  converts and loads (11.42 GB, 866 tensors, MTP intact) and reasons
  coherently for a page before collapsing into a repeating fragment. The
  `q2tp` profile is for models with expert redundancy to spend.
- **A line-based loop check is blind to a single enormous line.** The
  degenerate output above scored 100% distinct lines. The check now also reads
  the share of distinct 5-grams in the tail: healthy text is above 30%, a
  collapse is near zero.

## [0.5.96] - 2026-08-19

Three quarters of a four-bit FFN call was host time, and most of that was one
scan the card could do itself.

### Changed
- **The four-bit FFN takes its activation scale from the card.** Three quarters
  of one call was host time — 126.2 ms against 41.4 ms of card at 768×448 —
  and the largest piece the GPU could take back was the scan for max|x| over
  the activation panel: 13.2 M floats per call at DiT shapes, on one core,
  before anything is submitted. The resident-operand path already computed
  that scale on the device and the kernel already read it from a buffer.
  Measured two runs each way: host time per call 116.4 / 118.6 ms → 77.0 ms,
  denoise 68.1 / 71.1 s → 62.0 / 62.8 s, output byte-identical.
  `CMF_FFN_HOST_SCAN=1` keeps the old arm.
- **The four-bit fc2 plane arm was gated on a reduction the card may not
  have**, so `CMF_FFN_FC2_COOP=1` turned on an arm that then refused itself.
  It now accepts either form of the reduction; worth about 10 ms of a 116 ms
  call. It stays opt-in.

### Added
- `CMF_FFN_COUNT=1` reports the packed FFN's calls and its split between host
  preparation and waiting for the card — the measurement that found the above.
- `CMF_PROJ_DEV_SCAN=1` applies the same device-side scale to the qkv and
  output projections. Opt-in, and honestly so: the machine it would have been
  measured on went away before a single frame came out of that path.

### Notes on what did NOT work, so it is not rediscovered
- **Caching the unpacked f16 plane across calls** (`CMF_PLANE_CACHE_MB`):
  eight alternating runs, denoise off 72.9 / 71.1 / 69.5 / 76.6 against on
  60.6 / 71.1 / 73.6 / 76.2. One fast run, and the spread inside a single arm
  is 10%.
- **Lowering the four-bit plane gate** (`CMF_Q4TP_PLANE_MIN=8`): worse at both
  sizes, 36 s against 31 s.
- The 3D VAE's four-bit FFN phase costs the same ~24 s at 512×288 and at
  768×448 while an eight-bit container spends 5.4 s there. Its card half is
  12.6 ms per call against the eight-bit path's 14 ms *for the whole call* —
  so what is left is host preparation, not arithmetic.

## [0.5.95] - 2026-08-19

The eight-bit build stops costing four times what it should, and the DiT
learns to render a clip in chunks.

Measured on an RTX 5090, MiniMax-H3 at 512×288, 22 frames, four steps, one
machine in one sitting: **171.5 s → 43 s** for the q8_2f container. Against
the four-bit file of the same weights, three alternating runs each, both
warm — denoise 29.6 s against 21.5 s, video VAE 8.6 s against 8.8 s. So the
eight-bit build is four times faster than it was, its VAE now matches, and its
denoise is 1.38× behind; 27 GB of weights against 15 GB is most of the rest.
At 768×448 the order reverses — q8_2f renders in 69 s against 131 s, its VAE
in 11.7 s against 38.5 s — because the four-bit path still unpacks inside its
FFN kernel, per tile of activations, and that costs more the wider the panel.
Both arms of every switch below render the same picture.

### Added
- **The chunk-causal path (`--stream-chunk`).** The DiT renders a clip in
  chunks instead of one packed sequence: each chunk attends to a sink of the
  first frames and a window of the last, with the already-clean frames entering
  at timestep 0. `--stream-sink` and `--stream-window` set the two spans. Built
  for the RAVEN streaming adapter, which trains exactly this rollout.
- **An int8 weight reaches the matrix units.** The four-bit path unpacks its
  weight into an f16 plane and hands that to the cooperative GEMM; int8 ran
  the scalar kernel on the scalar ALUs, which is most of what separated the
  two codecs on the clock. `q8_dq_f16` writes the same plane — and folds the
  two-field codec's column field into it, so the activation is no longer
  multiplied by that field on the host before every projection.
  `CMF_Q8_COOP=0` keeps the scalar arm.
- **The fused chains gate on having a device GEMM, not on being four-bit.**
  `QTensor::mapped_q4tp` was the door to every fused path in the DiT and the
  3D VAE, so an eight-bit container walked past all of them into per-op GEMMs
  — including after those kernels learned its codec. `mapped_device_gemm`
  answers for q4tp, q8_row and q8_2f alike.
- **`ffn_packed`, `fused_panel_keep`, `fused_gemm_from_device`.** The fused DiT
  submissions used to ask for a four-bit weight by name; a container packed any
  other way fell back to per-op GEMMs with a readback between every one, and a
  readback drains the queue. The qkv panel, the output projection and the FFN
  pair now pick a kernel by the weight's dtype. For the two-field int8 codec
  the column field folds into the host activation on the way in, and meets a
  device-side panel through a `colscale` kernel on the way out.
- **`CMF_FUSED_ANY=0`** puts a non-four-bit container back on the per-op path,
  so the fusion can be measured against itself on one machine.

### Changed
- **The streaming sink and window count latent frames, not chunks.** The
  reference card's `sink 2 / window 2` is the attention-sink trick as everyone
  else writes it — two frames pinned at the start, a couple trailing the
  current chunk — and reading them as chunks made every chunk attend to four
  chunks of context, more rows than the bidirectional path it replaces.
  `CMF_STREAM_UNIT=chunks` keeps the old reading.
- **The two-field int8 encoder uses the whole machine.** `encode_q8_2f` walked
  the tensor twice on one core while `encode_q4tp` beside it split rows across
  the box — an order of magnitude on the codec a 20 B DiT gets packed in, and
  packing a container was the wait. The column field is a reduction across
  rows, so it is blocked at a fixed 256 rows and summed in index order: the
  bytes must not depend on the core count, and the byte-identity test now
  covers this codec too.

### Fixed
- **The FFN splits its rows to fit a storage binding.** A 321-frame clip
  rendered bidirectionally asks for a `[gate|up]` panel of exactly 2 GiB and
  died at a validation error; it renders in 404 s now. The passes are sized
  against the scratch allocator, which rounds capacity to the next power of
  two — so a panel of 2 GiB minus a row still got a 2 GiB buffer, and the
  first split did not help at all.
- **The 3D VAE's fused attention read whichever codec it was handed.** Widening
  the gate in front of it left it calling the four-bit entry points by name, so
  an eight-bit VAE read int8 as four-bit tiles: a decode that ran three times
  too fast and returned a flat grey frame. The four-bit GEMM now refuses a
  tensor that is not four-bit instead of returning plausible garbage.
- **A resident operand is no longer overwritten by the host buffer.** The
  device-side callers pass an empty slice, so the unconditional upload also
  indexed past the end of nothing.
- **The int8 matrix-unit arm holds the scratch guard end to end.** Taking that
  lock twice — std's Mutex is not reentrant — hung the card at 0% with the
  process idling.
- **A tail shorter than half a chunk joins the chunk before it.** 41 frames in
  chunks of 13 left a final chunk of two latent frames, and two frames with
  four frames of context reliably wandered off into a different street.
- The parity harness did not know the two context segment kinds the streaming
  layout added, which stopped the whole workspace compiling under
  `--all-targets`.


## [0.5.94] - 2026-08-19

The eight-bit build runs on the card: two gates, not a missing kernel.

### Fixed
- **The MiniMax-H3 startup probe matched on `Q4TiledP`.** It looked for a
  four-bit qkv weight by name *and* dtype and, finding none, declared the host
  path for the whole render — for a codec that has a device GEMM of its own.
  `QTensor::device_matmat` is now the one place that knows which entry point
  each codec has, and the probe asks it. The two-field int8 folds its column
  field into the activation, which leaves the per-row int8 kernel both
  backends already ship.
- **The wgpu weight-residency budget was the whole heap minus a gigabyte.**
  Every container published before this one had weights far under it; 24 GB of
  eight-bit weights took the card and the first scratch allocation died with
  `wgpu error: Out of Memory`. A quarter of the heap is held back now (1–8 GB):
  a 32 GB card budgets 24 GB of weights, a 24 GB card 18, a 16 GB card 12.

  Measured on an RTX 5090, `mmh3-turbo-clipproj4b-fl2va-v2-q8_2f.cmf`,
  512×288, 22 frames, four steps: **357.3 s → 171.5 s**, GPU 0% → 58%,
  2 MiB → 29.7 GB resident. The probe agrees with the CPU arm to 5.77e-3.

  Still 2.8× the four-bit file's 60.2 s, and that part is kernels: `q4tp` has
  the fused qkv → attention → output submission and the packed FFN, `q8_2f`
  goes through the generic per-op GEMM.

## [0.5.93] - 2026-08-19

The latent upscaler, an eight-bit build, and reference clips.

### Added
- **The MiniMax-H3 latent upscaler is ported** (`crates/cortiq-engine/src/mmh3ups.rs`),
  and `cortiq animate --upscale <file.safetensors> --upscale-by 2.0` runs it:
  render small, resize the *latent* with the learned net, decode at the
  larger size. The 5 B-parameter VAE never does a decode → pixel resize →
  encode round trip, and none of the ghosting a bilinear latent resize
  leaves is there.

  345 M parameters: twelve residual blocks and six temporal convolutions on
  each side of a trilinear resize, with a scalar scale embedding modulating
  every block. **Parity against the node's own torch module: worst 6.68e-6,
  relative rms 3.92e-7** (`examples/mmh3_ups_parity.rs`, oracle written by
  `tools/mmh3_ups_oracle.py`). Loaded from the published `.safetensors`
  beside the container, the way an adapter is — it is a third-party model
  with its own licence.
- **`animate-pack --quant q8_2f`** — the two-field int8, `w = q·row[o]·col[i]`:
  eight bits with a second scale field along the *input* axis, which is
  where an activation-outlier channel shows up from the weight side. The
  step up from q4tp for a machine with the memory, asked for in discussion #5.
  Packed and published as `mmh3-turbo-clipproj4b-fl2va-v2-q8_2f.cmf`, 26.90 GB,
  26.21 B parameters, `cortiq verify` clean. **It renders on the host**: every
  device path here is q4tp-shaped and there is no `q8_2f` matmat on either
  backend yet, only a matvec — the probe refuses with `no q4tp qkv tensor —
  host path` and the card sits idle. Measured on a 5090, 512×288, 22 frames:
  **357.3 s** against 60.2 s for the q4tp file. Said on the model card rather
  than discovered by a user.
- **`animate --video <dir> --video-stride n`** — every n-th frame of a
  reference clip becomes a condition pinned to its own moment of the render.
  This is the `fl2va` keyframe path with more than two frames; the source
  clip is mapped onto the render's length by position. Not a port of the
  release's own v2v node, and the card says so.
- The audio VAE's **encoder half is packed** from now on. The DiT already
  takes a reference soundtrack — the layout carries the segment kind and its
  condition timestep — and the container had nothing to turn a `.wav` into
  latents. The runtime path is still to write; the weights are in place so
  nobody re-downloads a 14 GB file for them.

### Verified
- The spatial adapter's behaviour was a prediction from its header
  and is now measured: `lora: rank 16, 208/258 branches bound; not applied:
  blocks…linear ×50`, and the render completes — rank 16 is not a multiple
  of 32, so it takes the split path rather than the fused kernel.

## [0.5.92] - 2026-08-19

Community adapters run against MiniMax-H3, and a router that turns off the
branches that do not matter.

### Added
- **`cortiq animate --lora <file.safetensors> --lora-strength <s>`** — runtime
  LoRA for MiniMax-H3, the way `ltx-video` already had it. The container's
  weights are q4tp and a rank-32 update cannot be folded into a four-bit
  ladder, so the branch `s·(x·Aᵀ)·Bᵀ` is evaluated beside the base projection
  (`crates/cortiq-engine/src/mmh3.rs`, `BlockLora`). It binds
  `attn.qkv_proj`, `attn.out_proj`, `mlp.fc1` and `mlp.fc2` on all fifty
  blocks and both token-refiner blocks, and prints what bound:
  `lora: rank 32, 104/104 branches bound`.

  Branches that find no projection are **named**, not dropped in silence —
  `adaln_proj.linear` is the real gap, because this container carries the
  modulation as a rank-24 curve and folding an adaLN update into it needs the
  time embedding only the packer has (`animate-pack --lora --time-embedder`
  does that, and is how the Turbo LoRA got in).
- **`CMF_LORA_ROUTE=<r>` — the branch router.** Each branch's contribution
  `‖s·ΔY‖/‖Y‖` is measured against the base panel on the first step it runs;
  every branch below `r` is switched off for the rest of the render, and the
  projection it sat on gets its fused device path back. That last part is the
  point: an adapter's cost is not its arithmetic (0.5% of the projection) but
  the fusion it stands down — a branch has to read the panel the fused kernels
  keep on the card.
- **`CMF_LORA_PROBE=1`** prints every branch by measured contribution,
  loudest first, with the router's verdict beside it.

  Measured on an M4 (24 GB), 512×288, 22 frames, 4 steps, against
  `fal/MiniMax-H3-Realism-People-LoRA` — 104 branches at rank 32, all of
  which bind:

  ```
  lora branches by contribution ‖sΔY‖/‖Y‖ (41 of 104 live):
      0.1633  on   blocks.13.attn.qkv_proj
      0.0946  on   blocks.9.attn.qkv_proj
      …
      0.0011  off  blocks.1.attn.qkv_proj
  ```

  The loudest branch is 150× the quietest; blocks 0–2 contribute nothing this
  adapter would miss, and what matters sits in the middle of the stack. At
  `r = 0.02`, 41 of 104 branches survive, and the render still looks like the
  adapter rather than like the base: 13.34 dB PSNR against the base render
  where the full adapter is 13.76, and 16.75 dB against the full adapter.

  What it costs, measured back to back with the machine's memory freed:
  **denoise 133.6 s with the adapter against 126.1 s without — 1.06×.** The
  video VAE, which no adapter touches, moved 53.4 → 56.9 s between those two
  runs, so the adapter sits at or below this machine's own noise. Earlier in
  the same session, with 6 GB of swap in use, the same pair read 1.13× and
  1.37×, because the base render alone drifted from 22.2 to 32.5 s a step.
  On a memory-bound Mac an adapter is effectively free; where the DiT is fully
  resident the fusion it stands down should show, and that number is owed.

  The branch's own GEMMs are not the cost — on Metal they ride inside the base
  GEMM's submission (`q4tp_matmat_lora`) and pay no transfer. What an adapter
  costs is the *attention* fusion standing down: `dit_qkv_attn_out` keeps qkv,
  the attention and the output projection on the card with nothing in between,
  and a branch on either projection needs exactly those panels.

  `--lora-strength 0` reproduces the base render **byte for byte** — the gate
  that says the adapter path perturbs nothing it should not.
- [`docs/LORA.md`](docs/LORA.md) — adapters on both video models: which names
  bind, what an adapter costs and why, the router, reference conditioning.

### Changed
- The adapter loader accepts the three naming conventions in the wild rather
  than one: `diffusion_model.…` (ComfyUI single-file), `base_model.model.…`
  (PEFT) and the bare module path, and normalizes the container's own `dit.`
  prefix on both sides. A PEFT-trained adapter used to bind nothing at all.

### Fixed
- The MiniMax-H3 card claimed "there is no reference-audio input — H3
  conditions on text and keyframes only". That was wrong: the release is
  tagged `audio-to-audio-video` and `video-to-audio-video`, and the packed
  layout here already carries a reference-audio segment kind with its own
  condition timestep. What is missing is the audio VAE's **encoder half**,
  which `pack_audio_vae` skips as unused. The card now says so, and lists
  what each unported conditioning path actually needs.

## [0.5.91] - 2026-08-18

An LTX adapter stops costing 2.6× a step.

### Changed
- **The LoRA branch is fused into the base GEMM's submission on Metal**
  (`q4tp_matmat_lora`). It reads the activation buffer that GEMM already
  uploaded, runs its two products as `mul_mm_f32nt` encoders in the same
  command buffer, and accumulates into the output buffer through `axpy`
  before the single download — so an adapter now costs **no transfer at all**.
  The adapter's own matrices upload once per render and are keyed by a stable
  branch id.

  Measured on an M4, 384 tokens, same render throughout: **182.7 s** a step
  with the branch as scalar loops, **39.7** through `gemm_nt` under the
  device probe, **22.2** pinned to the host, **10.1** fused — against **8.6**
  with no adapter at all. An adapter is now **1.17×** a step, not 2.6×.

  Correctness is gated by `examples/lora_fused_parity.rs`: fused against a
  host reference on a real container tensor, worst relative 5.96e-4, where
  the base GEMM alone already differs from the host by 6.40e-4. The branch
  adds nothing beyond the codec's own half-precision staging.

  One trap the oracle exists for: `activation_boost` divides the activation
  buffer by a power of two when a row would overflow half and folds the
  factor into the *weight* side. The branch's weights get no such fold, so it
  has to put the factor back — and `wboost` is 1.0 unless something
  overflows, so the wrong direction would have been invisible until the one
  prompt that does.
- The batched q/k/v entry declines when an adapter is loaded: one submission
  carrying three weights cannot carry three branches, and fusing each
  projection with its own branch is the cheaper of the two.

## [0.5.90] - 2026-08-18

LoRA adapters for LTX-2.5, and the multi-subject reference conditioning the
community adapters ship with them.

### Added
- **`--lora <file.safetensors>` / `--lora-strength` on `ltx-video`.** The
  container's weights are q4tp, so an adapter cannot be folded into them
  without dequantizing the whole DiT and requantizing it — the branch is
  evaluated beside them instead, `y = x·Wᵀ + s·(x·Aᵀ)·Bᵀ`, on every path
  including the fused Metal q/k/v submission. Both halves go through the same
  blocked `gemm_nt` the rest of the engine uses, which is not a detail: the
  first version wrote them as scalar loops and cost 182.7 s a step against
  68.1 through Accelerate's AMX, on the same render. They are also pinned to
  the host: the generic `GemmNt` probe sends them to the device, where they
  queue behind the q4tp projection they are standing beside — 39.7 s a step
  through the probe against 22.2 pinned, at 384 tokens on an M4.

  What an adapter costs is placement, not arithmetic. The branch's own GEMMs
  are 1.1 s of a step measured directly (250–1300 GFLOP/s on those shapes),
  about 4% of the base model's flops; the step still goes 8.6 s → ~22 s,
  because host-side f32 work standing beside a device-side 4-bit GEMM does not
  overlap it. A fused device-side branch is the way to close that, and is not
  in this release.
- **`--ref <still.ppm>` (1 to 5) and `--ref-frames`.** Adapters carrying a
  `reference_slot_embedding` condition on reference images. Each still is held
  for 25 or 33 pixel frames, encoded by the same video VAE the render uses,
  given its slot's learned per-channel bias on the latent, and placed at a
  negative frame offset — slot 1 furthest back, the last reference nearest the
  clip. The tokens ride in the same sequence, frozen, and are cropped off the
  result. Verified against LiconStudio's MSR V1: 480 branches at rank 128 bind
  to the container's projections, and three references at 384×256 add 1152
  tokens beside 384 of clip at frames −3, −2, −1. The render carries the
  references' subjects: the man's jacket and haircut, the woman's coat, and
  the club interior all arrive from their own slots. Eight steps at that size
  with three references: 509.5 s denoise, 576.2 s end to end.
- `Conditioning::with_references` and `Geometry::guide_positions` — the
  sequence-extension and the negative-time RoPE coordinates, separately
  testable from the CLI.

### Notes
- A file that does not match is refused rather than approximated: a lone
  `lora_A`, a slot embedding whose width is not the latent's channel count, or
  metadata asking for a token order this build does not implement, all stop
  with a sentence. Reference stills must already be the render's size — this
  build does not guess an aspect fit.

## [0.5.89] - 2026-08-18

A finished stage gives its memory back.

### Changed
- **LTX-2.5 render: the page cache of a stage that has run is released.** The
  container is 20.5 GiB and a Mac with 24 GB of unified memory cannot hold it
  and the render at once, so the machine answers with the compressor and the
  denoise loop slows down as it goes. The prompt encoder is 6.8 GiB that runs
  once; the DiT is 10.8 GiB that is finished before either VAE opens. Both are
  now madvised away at the moment they stop being read — clean file-backed
  pages, so anything that wants them again just refaults. Measured on an M4
  (24 GB), 384x256x25 with sound: the eight denoising steps used to climb
  12.4 -> 13.1 s with a 26 s spike and now hold 8.5-8.7 s flat, and the stage
  goes from 117.5 s to 72.8 s. Nothing about the arithmetic changes.
- `ltx-video` prints the `CMF_MM_AB=1` table when that diagnostic is on. Both
  arms of every eligible q4tp GEMM run back to back on the same data inside one
  call, which is the only device-vs-host comparison a laptop that drifts
  between runs can be trusted to give. On the M4 the Metal kernel is 2.01x the
  host over a whole render (4096x16384 2.17x, 16384x4096 2.21x, 4096x4096
  1.81x) and the two arms disagree by at most 9e-4 relative.

## [0.5.88] - 2026-08-18

The prompt is encoded once.

`ltx-video` caches the prompt encoder's output under
`~/.cache/cortiq/ltx-context/`, keyed by the token ids and by the container's
path, size and mtime. A 12 B forward that depends on nothing else has no
reason to run twice for the same prompt:

```
prompt: 24 tokens → 1024-token context in 29.1s          # first render
prompt: 24 tokens → 1024-token context from cache in 0.03s
```

Twenty-five megabytes a prompt, and `--no-context-cache` turns it off. On an
M4 a small clip went 76 s → 41 s; on a 384×256 49-frame render it is half a
minute off a three-and-a-half-minute total.


## [0.5.87] - 2026-08-18

Metal, a quarter faster again — by profiling instead of guessing.

`CMF_LTX_PROF=1` now reports the q4tp GEMM's own split (upload, kernel,
download) and attention's internals. Three things fell out of it:

* **The feed-forward's gelu ran in f64 on one thread** — half a billion
  values a step, 672 tokens × 16384 wide × 48 blocks, while nine cores
  waited. In f32 across the pool: that phase 11.6 s → 6.1 s.
* **Every activation buffer was scanned scalar-with-a-branch** to find
  whether anything exceeds half's range: 2.7 billion floats a step, one
  thread. Eight accumulators and a comparison instead of `is_finite()` lets
  it vectorize, and past a megabyte it goes to the pool — which is idle at
  that moment, because it is the thread that called in. The value is
  identical, exactly.
* **Independent projections now share a command buffer.** A completion costs
  ~1.3 ms whatever it holds and a step submitted 1344 of them; self-attention's
  q, k and v read the same buffer, and every attention's k and v do.

M4 with 24 GB, 384×256, 49 frames, back to back on the same machine:
**22-23 s → 16.2 s a denoising step**, and the optimized run holds 16.1-16.3 s
where the old one drifted upward under load.

Quality is the same picture: the same prompt and seed before and after match
at 42.6 dB with the same composition, lighting and detail — the last-bit
difference between an f32 and an f64 gelu, amplified by eight sampling steps.

The scalar paths are unchanged, so this is a Metal and CPU-arithmetic
improvement that costs nothing anywhere else.


## [0.5.86] - 2026-08-18

The conditioned modes, actually run.

### Fixed

* **A frozen stream is clean, and has to say so.** The audio↔video fusion gate
  reads the *other* stream's sigma and closes on noise, so a picture handed to
  the model intact was being discounted because it still carried the
  schedule's sigma. The reference forces zero for a frozen modality; so do we
  now. Measured on `--video-to-audio`: the soundtrack came out three times
  louder, and it follows the prompt — "a dog panting softly, a quiet kitchen"
  gives an even 0.007 RMS, "loud sizzling and clattering pans, a dog barking
  sharply twice" gives 0.035 with transients at 0.046, 0.056 and 0.040.

### Added

* **`--video-strength`**, and with it a real video-to-video. A clip that
  covers the whole render is now *re-noised* to the requested level and
  denoised from there — freezing it, which is what the previous code did,
  handed back exactly what was given. A clip shorter than the render is still
  frozen and continued, which is the other useful thing.
* The schedule for a strength starts at exactly that level. Filtering the
  distilled ladder alone silently started lower: at 0.72 the nearest rung
  below is 0.42, a different edit than the one asked for.


## [0.5.85] - 2026-08-18

Metal on a 24 GB Mac: the device is used, and it stays used.

A 22 GB container does not fit in one Metal buffer, so it is mapped as two
overlapping windows — and the driver accounts its working set by buffer
length. Materializing both put more on its books than it will keep wired, so
it evicted and re-wired between commits and a 190 ms matmul took 2.7 s. Three
strikes and the kill switch put the whole process on the CPU. Three changes:

* **windows are built on first use**, so a phase that lives in one of them
  never causes the other to exist;
* **a phase can park the device process-wide** (`gpu::pause_gpu`) — the LTX
  prompt encoder does, because its weights are in the window the denoising
  loop never touches, and `cpu_scope` is thread-local so the pool's workers
  ignore it;
* **a phase can take the probe out of the loop** (`gpu::trust_gpu`). The
  per-op probe times ops in isolation and alternates arms to do it, which
  reads a sustained diffusion step as slower on the device than it is:
  it measured 1.25 ms against the CPU's 0.88 ms and picked the CPU, whose
  loop then ran 23.9 s a step against the device's 19.7 s.

Measured on an M4 with 24 GB, 384×256, 49 frames, no environment variables:

| | before | after |
|---|---|---|
| prompt encode | 45 s | 33 s |
| denoising step | 23.2 s | 19.9 s |
| GPU stalls | 3, then the CPU for the rest of the process | none |


## [0.5.84] - 2026-08-18

Every conditioning mode LTX-2.5 has, and the numbers to justify two of them.

### Added

* **The video VAE encoder** (`ltxenc.rs`) — the decoder run backwards:
  `patchify(4)`, a causal 3-D convolution, then the checkpoint's own
  `encoder_blocks` ladder of `res_x` stacks and `SpaceToDepthDownsample`
  (a stride-1 convolution folded into the channel axis, plus a skip that
  folds the input the same way and averages each group down to width).
* **The audio VAE encoder and a log-mel front end** (`ltxaudio.rs`) — a
  slaney filterbank and a centered Hann STFT, rebuilt because the reference's
  preprocessing computes them rather than storing them.
* **Conditioning in the sampler**: `mask[t] = 0` freezes token `t` at its
  clean value — before the noise, in the velocity, and after every step — and
  hands the transformer a timestep of zero for it. That single mechanism is
  every mode: `--image` (image-to-video), `--video` (video-to-video),
  `--video-to-audio`, `--audio-in` (audio-to-video, audio-to-audio) and the
  image+audio pairs.
* A phase profiler behind `CMF_LTX_PROF=1`: where a denoising step actually
  goes, because guessing at that is how ports stay slow. On an RTX 5090 at
  672 video tokens it is feed-forward 45-50 %, prompt cross-attention 25-28 %,
  self-attention 15 %, audio↔video fusion 10 %, and the adaLN and modulation
  arithmetic together under 1 %.

### Changed

* The per-token work inside a block (ada-zero, the post-SA fold, the gated
  residuals, the output head) runs on the pool instead of one thread.
  Together with attention as GEMMs, a step at 384×256 went from 30 s to 19 s
  on an RTX 5090 and the three-step 768×512 refinement from 580 s to 211 s.
* Metal windows over the file mapping are built on first use, and a phase can
  park the device process-wide (`gpu::pause_gpu`). On a 24 GB Mac the prompt
  encoder uses it: its weights are in a part of the container the denoising
  loop never touches, and putting both on the driver's books made it evict
  between commits while the hot loop paid for it.

### Fixed

* `patchify` is `b c (f p) (h q) (w r) -> b (c p r q) f h w` — the *width*
  offset varies slower than the height one. Getting it backwards does not
  fail; it encodes a picture as a grid of shuffled tiles.


## [0.5.83] - 2026-08-18

The LTX-2.5 release: text to video, end to end, on the Rust engine.

### Added

* **`cortiq ltx-video`** — prompt in, frames out, one process and one 22 GB
  CMF file. It runs the Gemma-4 12 B prompt encoder, the aggregate
  projections and the connectors; the 48-block audio-video diffusion
  transformer; the distilled sampler; and the 3-D convolutional video VAE.
  `--two-stage` adds the learned latent upscaler and the three-step
  refinement the distilled model was trained for.
* **`crates/cortiq-engine/src/ltxdit.rs`** — the `AVTransformer3DModel`
  forward. Per block: video and audio self-attention under split 3-D/1-D
  RoPE evaluated at patch midpoints, prompt cross-attention with its own
  adaLN pair on the query and on the prompt's keys and values, both
  directions of audio↔video cross-attention taken off the pre-fusion state,
  and a gelu-approximate feed-forward — every one of them modulated by adaLN
  values computed once per *distinct* timestep rather than once per token.
* **`ltxte.rs`** — Gemma-4 12 B over a 1024-token window: forty
  sliding-window layers at head 256 and eight full-attention layers at head
  512 whose value projection is the key projection, unscaled attention,
  per-layer scalars. Then the per-token per-layer RMS over all forty-nine
  hidden states, the two aggregate projections, and the eight-block
  connectors with their 128 learnable registers.
* **`ltxups.rs`** — the ×2 spatial latent upscaler (1024-channel 3-D
  convolutions, GroupNorm, pixel shuffle), run in the VAE's own units.
* **`ltxpipe.rs`** — latent geometry, the distilled sigma schedules and the
  ancestral / deterministic Euler steps.
* **`ltx-encode`, `ltx-render`, `ltx-decode`, `ltx-dit`** — the stages
  separately, each with a `--gate` that walks every captured activation
  against a dump of the reference implementation and reports the first place
  it diverges.

* **The audio path** (`ltxaudio.rs`): the spectrogram VAE — 2-D convolutions
  over (time, mel bin) with PixelNorm and height-causal padding so a frame
  never sees the future — and BigVGAN v2 with bandwidth extension: six
  transposed convolutions each followed by three multi-receptive-field blocks
  whose outputs are averaged, every activation a SnakeBeta sandwiched between
  a ×2 sinc upsample and a ×2 sinc downsample, then a second generator
  predicting a 48 kHz residual from the mel of the first one's output.
  `ltx-video --out-audio out.wav` writes 48 kHz stereo; `ltx-audio` decodes a
  saved audio latent on its own, with per-stage statistics and a gate.
* **The duration head** (`ltxdur.rs`): how long a shot the prompt implies,
  read off the connector outputs before a single denoising step runs.

### Changed

* Attention is a pair of GEMMs per head instead of a scalar loop, in both the
  transformer and the prompt encoder — a third off every denoising step.
* `ltx-pack` keeps two more things exact, both found by that gate rather than
  by taste: the **adaLN-single stacks** (their output is the scale and shift
  applied to every token in every block — quantized, they put 3.6·10⁻² of
  relative error into the first normalization of block 0; exact, 5.9·10⁻³)
  and the **token embedding table** at 8 bits (it *is* the residual stream at
  layer zero — q4tp put 11 % into every hidden state). One gigabyte on a
  22 GB file.
* Large projections are chunked before the GPU dispatch: the prompt encoder's
  aggregate reads 188160 numbers per token, which is past what a single
  binding may address.
* The video VAE picks whichever packed config actually describes a VAE, so a
  container packed from the transformer first no longer fails on
  `vae.decoder_blocks`.


## [0.5.82] - 2026-08-16

The Apple-silicon release. Two silent numerics bugs in the Metal backend
are fixed — every q4tp batched prefill on a Mac was noise, and the
device attend of every Qwen3.5-family model ran 15–20% off the CPU on
every token — and speculative decode is now native Metal: a b-row
whole-model graph verifies the MTP head's chain in one submit, the same
graph runs the prompt in 256-token chunks, and the GDN recurrent state
no longer crosses the CPU/GPU boundary at all. Qwen3.8-27B q4tp on an
M4 (24 GB): plain **5.7 → 6.7 tok/s**, code **12 tok/s** greedy with
speculation, a 447-token prompt **42 → 11.6 s** to first token.

### Fixed

- **Metal q4tp GEMM read an unbound `wboost` constant.** The half-range
  activation boost added to `q4tp_mul_mm` in the animate fix was bound
  only by `q4tp_matmat`; the chunk graph (`enc_mul_mm`), the fused
  prefill FFN (`q4tp_ffn`) and the DiT block dispatched the same kernel
  with slot 6 unbound — an undefined weight scale. Every q4tp batched
  prefill on Metal produced noise since then: Qwen3.5-0.8B `ppl` read
  1.3e6 (18.27 now, equal to the CPU); Qwen3.8-27B answered
  `<parameter=1>` to any prompt longer than a chunk. Bound explicitly
  everywhere (the host boost where the activations are host-visible,
  1.0 for device-resident inputs).
- **Metal `attn_rope_qkn` skipped the K heads' norm and RoPE** on models
  whose `nh + nkv` is not a multiple of 8. The kernel derived its head
  from `threadgroup_position × simdgroups_per_threadgroup + simdgroup`
  under a `dispatch_threads` launch, and the partial last threadgroup
  reports its own smaller simdgroup count — heads 8,9 of Qwen3.5-0.8B
  and 24..27 of Qwen3.8-27B (and their MTP blocks) came out as heads
  0..3, so the raw K went into the cache and the device attend ran
  15–20% off the CPU's on every token (`CMF_GPU_ATTEND=0` was exact).
  The head is `thread_position_in_grid / 32` now; the attend oracle
  (`CMF_ATTN_ORACLE=1`) reads max|Δao| = 0 against the CPU, and the
  decode hidden equals the strict CPU path to 1e-6.

### Added

- **Native Metal speculative decode** (on by default for greedy q4tp on
  macOS, the same gate as the wgpu graph): `q4tp_mul_mm_n8`, a 64-row ×
  ≤8-batch simdgroup-matrix GEMM (magic-mantissa half unpack, permuted
  K order, per-row power-of-two activation pre-scale) — 0.64 ms per 46 MB
  gate call, flat in the batch; `VerifyGraph`, a b-row whole-model
  graph: batched norms and FFN, the GDN recurrence over the b positions
  in registers WITHOUT writing state (the commit replays the accepted
  prefix from the same initial state), attention appends b rows to the
  mirror and attends each row over its own prefix, the head folded in;
  the MTP block draft as one token-graph submit (`mtp_step_metal`, its
  input projection folded in), the round's warm-ups as one b-row run
  of the block, a draft-head vocabulary shortlist (`CMF_DRAFT_VOCAB`,
  default 65536: 662 → 170 MB a step, the verify keeps the full head so
  a token past the cut is only a rejected draft), k = 7 on Metal (the
  8-wide tile is free). Oracles: `CMF_METAL_VERIFY_CHECK=1` (every
  verify row against the plain path) and `=2` (the replayed states and
  appended K/V rows against the plain path after commit).
- **Rows-graph prefill on Metal** for q4tp GDN hybrids: the prompt in
  chunks of 256 positions (`CMF_METAL_PREFILL_CHUNK`, `=0` off via
  `CMF_METAL_PREFILL=0`) through the same graph — wide GEMMs, the device
  recurrence writing its state in the same pass, batched RoPE
  (`attn_rope_qkn_b`), the chunk attend — and the MTP warm-up rows as
  one batched run of the block per chunk. Qwen3.8-27B, 447 tokens: 42 s
  (per-position graph) / 24 s (CPU chunked) → **11.6 s**; 0.8B, 910
  tokens: 3.3 s → 0.9 s. Numerics equal the CPU-batched path (8e-4 rel
  against the strict CPU).
- **Zero-copy GDN states on Metal** (`host_state_buffer`): the CPU
  owner's Vec is wrapped as a shared buffer (large mallocs are page-
  aligned on macOS), so the token graph and the verify read and write it
  in place — 300 MB a token / 400 MB a round of memcpy gone; plain 6.0 →
  6.7 tok/s on the 27B. `CMF_METAL_STATE_ZEROCOPY=0` restores the copy.
- Diagnostics: `CMF_LOGIT_DUMP=path` (+`CMF_LOGIT_DUMP_STEP=n`) writes
  one decode step's hidden and logits as raw f32 for cross-backend
  diffing (the strict CPU reference is `CMF_SDOT=0 CMF_GPU=0`);
  `CMF_SPEC_DBG=1` prints drafts against verified ids per round;
  `CMF_VERIFY_SKIP=sag` attributes the verify's cost; `CMF_MM_AB=1` now
  reports any GPU/CPU matmat disagreement above 1%; `CMF_PREFILL_GRAPH=0`
  takes the CPU chunked prefill on Metal.

### Measured (Qwen3.8-27B q4tp, M4 mini 24 GB)

- Plain decode 6.7 tok/s (was 5.7); speculation: code body 12.2 tok/s
  (avg 3 of 7 drafts accepted, round ≈ 295 ms = draft 33 + verify 242 +
  commit 18), prose 7 (the monitor mostly sits at plain); TTFT 38 tok/s.
- The verify's 242 ms is 199 ms of GEMMs at 68 GB/s (the n8 kernel; the
  one-vector matvec streams at 95) + 14 GDN recurrence + 8 attend + ~20
  of small kernels; the memory path alone measures 0.54 ms per gate call
  against the matvec's 0.48 — five layouts tried, none faster.
- The MTP chain probe on the fox text reads d1..d4 = 91/87/84/81 for both
  MTP arms now (the pod's "94%" was that degenerate bench prompt at k=4);
  the 0.8B's head is weak (42% first draft) — acceptance work belongs on
  the 27B.
- `iogpu.wired_limit_mb` makes no difference (the weights are not
  evicted); the M4's 120 GB/s is the only wall for the plain token.

## [0.5.81] - 2026-08-16

### Fixed
- Speculation does not default on over **wgpu/Metal**: the batched
  verify graph there returned 0 accepted drafts and garbage text on
  Qwen3.5-0.8B (the plain graph is fine, Vulkan is bit-exact). The Mac's
  default backend is native Metal, which has no batch graph, so this
  only touched `CMF_GPU=wgpu` on macOS; `CMF_GRAPH_SPEC=1` still forces
  it, with a warning, for the investigation.

## [0.5.80] - 2026-08-16

The Qwen3.8-27B q4tp release, converted straight from the bf16
checkpoint (streamed shard by shard from the hub — never re-coded
from q4t: a second quantization is a quality cut). 14.27 GB against
q4t's 15.43, wikitext-2 perplexity 8.793 against 8.857 on the same
windows. Published to `infosave/Qwen3.8-27B-cmf` with its own
aquarium example. And the decode it gets: speculation off the MTP head
is on by default for greedy — **76 tok/s against a plain 48.7** on the
RTX 5090 (`bench --core`; a code prompt 56.5 against 45.7, prose at
the plain rate by the monitor's choice) — with the draft on the token
graph, an int8-activation batched verify, a sparse sampler chain and a
speculation monitor in place of the one-shot trial. Beside it, the
tools that made the week's measurements: `dequant`/`patch-tensor`, the
FCD tail heal (q4tp 8.79 → 8.49), the structured fold to a 19.8B and its
KD-LoRA heal, and two field-report fixes for the MiniMax video path.

### Added

- **The int8-activation batched verify** (default; `CMF_VERIFY_I8=0`
  restores the f32 one; `q4tp_matvec4_bk8`): the speculative verify's rows on int8
  activations (per-32 symmetric, the Q8_1 grid) and `dot4I8Packed` —
  a weight word's eight nibbles become two packed int8x4 shared across
  the batch, each element costs two dp4a per word against 32 FMAs and
  a share of 32 unpacks before; one pipeline per batch size (constant
  `NB8`) so the element loop unrolls. Measured on the RTX 5090,
  Qwen3.8-27B q4tp, `bench --core`: plain 48.5, speculative f32 66.4,
  **speculative int8 76.3 tok/s (k=5)**; a code prompt at 2.3k
  context 45.7 → 51.7 (f32) → **56.4** (int8); acceptance unchanged.
  Not the plain path's bits (a near-tie can resolve differently — the
  essay diverged, the aquarium did not); `CMF_VERIFY_I8=0` gives the
  bit-exact f32 verify back; the parity test bounds the drift at 4.7e-3
  rel rms. Speculation itself is on by default for greedy decoding of
  q4tp files (the monitor below stops it where it does not pay);
  speculative SAMPLING stays opt-in (`CMF_GRAPH_SPEC_SAMPLE=1`: 60%
  acceptance at the instruct row, break-even).
- **The speculation monitor** replaces the one-shot trial: an
  exponential average of tokens-per-round and round time against the
  measured plain token decides on EVERY round (stop after four losing
  rounds, retry 128 tokens later). The trial mis-called prose (the
  formulaic first rounds accept well, the body does not: an essay
  measured 39 against a plain 44.8 while "speculating"); with the
  monitor prose sits at the plain rate (46.5 vs 45.3–47.7) and code
  keeps its gain.
- **FCD tail heal** of a quantized file (`tools/fcd_tail_heal.py`):
  layers 0..61 as the file has them (dequantized), the last two layers
  + final norm trained against the bf16 teacher (0.3·CE + 0.7·KL on
  the teacher's top-64), 200 AdamW steps at 2e-5 on 32k calibration
  tokens, best checkpoint by held-out score, exported through
  `patch-tensor`. Measured, wikitext-2 12×512 (`cortiq ppl`): **q4tp
  8.793 → 8.467** (tail at f16, +1.1 GB), **q2tp 14.333 → 12.580**;
  the teacher itself scores 9.14 against the q4tp student's 9.51 in
  the same torch harness, so the heal closes most of the 4-bit gap on
  this eval — with the caveat that wikitext-train was in the
  calibration mix (the held-out code/chat rows improved too: CE 2.208
  → 2.174, KL to teacher 0.099 → 0.094). A tail at f16 has no token-
  graph arm and decodes at 6.8 tok/s; the q8_2f tail is the shippable
  form (below).
- **Structured fold** of Qwen3.8-27B to the per-layer Qwen3.5-9B
  configuration (FFN 12288, 16 attention heads, 32 GDN value heads;
  `tools/nvg_fold_qwen35.py`, math in docs/NVG_FOLD_ATTN_GDN.ru.md):
  19.84B parameters, q4tp 10.37 GB, closed form from activation Grams
  on 32k tokens, no training. Measured: ppl 11.97 (×1.36 the 27B's
  8.79), decode 58.7 tok/s (+20%); the essay is coherent with dated
  facts, the aquarium prompt gets a plan and an early stop — a heal
  (KD from the 27B) is what makes this a model, not the fold alone.
- **Video: the contention kill is disarmed during the prompt encode**
  (`gpu::mm_kill_arm`). The encoder is a one-shot pass over 12 GB; on a
  24 GB Mac with the 25.7 GB fl2va file it streams from disk and its
  GEMMs run over budget for reasons that are not contention — users had
  to gut `mm_kill` in the source to keep the denoise loop on the GPU
  (HF discussion #4). It arms when the denoise starts.
- **macOS: the pool's workers ask for the performance cores**
  (`QOS_CLASS_USER_INITIATED`). A keyframe's video-VAE encode ran ~140 s
  on an M4 with the E-cores at 100% and the P-cores asleep (`asitop`,
  same report); threads without a QoS class are the scheduler's to
  place.
- The MiniMax card's field notes carry the 24 GB frame budgets from that
  sweep (25.7 GB file: 512×256 to ~70–90 frames, 768×448 caps at 40–50;
  the 14.5 GB v2 file: 448×768 × 50 frames at 136 s/step, 90 frames is
  the paging edge) and the v2 face-consistency confirmation.
- **The sparse sampler chain** for configs with a top-k (Qwen's own
  rows: 0.7/0.8/20 and 1.0/0.95/20): the dense chain built six or
  seven passes over 248k floats per token — copy, exp, select,
  filter, sort, renormalise — and every one past the selection
  touched only the k survivors. Now: penalties on a copy only when
  there are penalties, one pooled pass for the top-k penalized
  logits (ties at the k-th place kept, as the dense chain keeps
  them), one for the vocab-wide softmax denominator (top-p is defined
  against the FULL normalisation), the rest over k entries. Same
  distribution — the test checks the survivor set, the probabilities
  to fp, and that a seed lands on the same token; the draw walks ids
  in order like the dense inverse-CDF, so seeded runs reproduce.
  Speculative SAMPLING uses it for its nine distributions a round.
- **The speculation trial is a measurement, not a guess**: on
  ambiguous inputs the round pays or does not depending on the text.
  The loop now times rounds 2–5 (round 1 pays the batch scratch and
  the draft mirror), then 8 plain tokens, keeps whichever is faster
  by 3%, re-checks every 256 tokens; a batch graph that keeps
  DECLINING the verify counts as a round that produced one token (a
  q2tp file spun forever: 792 drafts, 0 accepted, 35 against 46
  tok/s). Off by default under penalties (repetition 1.1 lets 2 of
  16 drafts through). Measured on the 5090 pod: greedy core 60.5
  against a plain 48.7 tok/s; a penalized full loop 46.4 (was 43.4
  when the trial still tried).
- The batch graph admits the 2-bit plane (kind 9) to its GEMM path —
  a q2tp file's verify declined every round.
- **Magic-mantissa nibble unpack** in every q4tp/q2tp decode kernel:
  a nibble ORed into the mantissa of 2^23 minus 2^23 + 8 is exactly
  n − 8, without an integer-to-float conversion (I2F issues at 1/8 of
  the FMA rate on NVIDIA and there were eight per weight word). Same
  bits, greedy output identical; `CMF_MAGIC_UNPACK=0` restores the
  conversions. Measured neutral on the 5090's token (the one-vector
  kernel is not ALU-bound), kept for the batched kernels.
- `cortiq dequant` (one tensor, or a prefix with `--all`, → raw
  f32/bf16) and `cortiq patch-tensor` (raw f32 → the tensor's own
  quantization in place, or another dtype into a new file with
  everything else copied verbatim) — the bridge that lets offline
  tools (the FCD tail heal, the structured fold) work on a quantized file's
  exact numerics and write their result back.
- `tools/nvg_fold_qwen35.py` — the structured fold of a Qwen3.5/3.8
  hybrid in closed form (FFN width, attention q-heads, GDN value
  heads) from activation Grams, layer-streamed and grouped for a
  memory-capped box; `tools/fcd_tail_heal.py` — the last layers of a
  quantized file trained against the bf16 teacher (0.3·CE + 0.7·KL
  on the teacher's top-k), layer-streamed on one GPU. Both are
  experiments in flight; see docs/NVG_FOLD_ATTN_GDN.ru.md.
- **Speculative sampling on the token graph** (`CMF_GRAPH_SPEC=1
  CMF_GRAPH_SPEC_SAMPLE=1`): draft from the MTP head's own post-chain
  distribution, accept with min(1, p/q), correct from max(0, p − q) —
  the emitted stream is distributed exactly as the plain sampler's (a
  400k-trial test holds the empirical law within L1 0.01 of the
  target). Opt-in: on the RTX 5090 pod at the Qwen instruct row it
  decoded 19–22 tok/s against a plain 40 (nine post-chain
  distributions a round, lower acceptance than greedy, a verify that
  costs ~2.7 single tokens). Greedy — now with penalties too, by
  argmax equality of penalized rows — stays bit-exact and pays:
  q4tp k=3 51.2 / k=4 52.3 tok/s against a plain 47.1–48.2.
- **The MTP draft block runs on the token graph**: one submit for
  block + fused head with device attention over the block's own
  mirror, hidden and logits back in one map; the round's accepted
  pairs warm the block as one batched graph run. `CMF_MTP_GRAPH=0`
  keeps the per-op arm. Measured, q4tp on the 5090 pod: speculative
  greedy k=4 **58.7 tok/s** against 52.5 with the per-op draft and a
  plain 48.1.
- **Pass merging** on the two graph encoders: a compute-pass boundary
  costs ~9 µs on this Vulkan stack and a token issued 147 of them, a
  batched verify ~500; dispatches inside a pass are serialized with
  memory visibility, so a graph needs a boundary only where the
  encoder itself is used (copy, timestamp, swap, finish) — those flush
  it. `CMF_PASS_MERGE=0` reverts.
- **The batched verify's rows land on the plain token's bits**: the
  batched matvec now sums a group's four scalar chains first and scales
  once, the one-vector kernel's expression — 0 of 3000 outputs apart on
  the RTX 5090 (Metal's fast math keeps a rounding between them, which
  the test reports rather than asserts). A speculative greedy decode is
  therefore identical to the plain one on Vulkan.
- The batch graph's per-row attention (verify, batched prefill) takes
  the decode/split kernels — it was walking every cached position with
  the 32-lane per-head kernel; at a 2.3k-token prompt a k=4 verify spent
  more there than in its matvecs (26 tok/s against a plain 44).
- **GQA-shared split-K decode attention** (`gqa_attend_gpart`): one
  workgroup per (kv head, 256-position chunk) serves every query head
  of the group, so a K/V row is read once instead of once per query
  head — Qwen3.8 has six per kv head, and at 12k context the old
  kernel streamed ~600 MB a layer against a 100 MB cache. Parity with
  the CPU reference 2.7e-7 on the 5090. `CMF_ATTEND_GQA=0` reverts.
- `run` prints first-token latency and decode tok/s separately — the
  single number over the whole window read "6 tok/s" on a short
  answer from a model that decodes at 45.
- `CMF_MV16W=0`: the wide-row q4tp decode matvec on the 8-row pair
  kernel (q4t's shape) for like-for-like kernel A/B.
- **`q4tp_matvec16w_x2`** — two wide projections of one input in ONE
  dispatch (FFN gate+up, the GDN's qkv+z, attention's k+v), body
  generated from the 16w kernel so per-row arithmetic is bit-identical
  (tested). Motive: 700 tiny dispatches issued in one submit cost
  ~10-20 µs each on the RTX 5090 pod — a third of a token that the
  kernels themselves never see. `CMF_MV_X2=0` splits them again.
- Batched prefill can route its wide GEMMs through the tensor-core
  kernel with a device-computed activation scale (`CMF_BATCH_COOP=1`,
  opt-in until measured).
- MiniMax-H3 card: field notes from the 24 GB Mac and 20 GB card
  reports — what fits, for how many frames, and the draft → final
  workflow.

### Changed

- **The sampler runs its whole-vocab passes over the CPU pool** and
  finds top-k's threshold with a streaming k-slot heap instead of a
  second vocab-sized copy and `select_nth`. Bit-identical token for
  the same seed (tested); at Qwen3.8's 248k vocab the serial chain
  had cost the production loop ~8% of the token.

### Fixed

- **The f16 tensor-core GEMM applied its device-computed activation
  scale at one end only**: the operand went in unscaled and the result
  came out divided by 1000/max|x| — off by max|x|/1000 on exactly the
  inputs large enough to need the scale (fused-FFN fc2, the DiT block's
  device-scaled path). A test now drives it with activations at 3000:
  relative rms 2.0 before, 2.8e-4 after.
- **The contention kill needed one slow op; it needs three now.** A
  24 GB Mac running the 25.7 GB MiniMax file (field report, HF
  discussion #2) pages the first post-encode weights from the SSD, and a
  single seconds-long op sent the whole run to the CPU. Consecutive
  strikes, page-ins exempt, `CMF_MM_KILL=0` to disable.
- `bench --json weight_gb_per_token` divided the PROCESS total (warmup,
  the timed prefill, the pair micro-bench) by the steady token count —
  21.9 GB/token on a 15.4 GB file, a 1.5× "amplification" that was the
  arithmetic. It is the steady-window delta now.

## [0.5.79] - 2026-08-15

The Mac 27B release. A windowed weight arena — a model beyond Metal's
`maxBufferLength` runs on the GPU at all — with the windows overlapping
by one tensor rather than half (27B decode 2.2 → 5.7 tok/s), the device
attend by default for GDN hybrids up to head dim 256, and the O(1)
Nyström attention ported to Metal (`CMF_O1_METAL=1`). Qwen3.8-27B q4t
on an M4 24 GB: 5.8 tok/s decode, 20.8 tok/s prefill at 2k, o1 decode
4.7 tok/s at 2k and flat beyond. The diagnostics that closed the "2×
amplification" question (weight bytes per token across backends; the
factor was a looped architecture, not the kernels) rode along.

## [0.5.78] - 2026-08-15

O(1) decode rides the whole-token graph. Two design requirements had
collided silently on GDN hybrids — the graph seeds its recurrent
mirrors during prefill, Nyström records its sealing q-trace only in
the CPU prefill — and Qwen3.8, the first model with both, ran o1 at
0.7 tok/s on the per-op path with nothing saying why. Prefill now
stays on the CPU when o1 is active and the graph's first decode seeds
the GDN state from the host: ~25 tok/s measured, 35× the per-op path,
output verified coherent. Four silent gates on that trail now speak
(the o1 view export, the seal counter, the geometry limits, the
exact-only seal), because the whole day was spent listening to their
silence.

Also here: an in-kernel elimination toolkit for the q4tp matvec
(CMF_MV_PROBE bits for codes, activations, reduction and ladder; a
dual gate+up dispatch behind CMF_MV_DUAL; a VRAM bandwidth test), and
the honest verdict it produced — every in-kernel suspect measures
null on a virtualized 5090 whose clean streams reach 1.6 TB/s, so the
next decode speedup needs bare metal or a whole-layer fusion, not
another shave.

## [0.5.77] - 2026-08-14

The Qwen3.8-27B bring-up release. The model's recommended sampling
needs six knobs and `run` exposed two; the missing four — `--top-p`,
`--top-k`, `--min-p` and a true additive `--presence-penalty` — are the
difference between a 27B that writes a working Three.js aquarium in one
shot and one that drifts into a Turkish essay at the same depth every
time. And the depth itself had a reason: the KV cache's silent 8192
default. At that boundary the token graph declines, the cache evicts
half, and a GDN hybrid's device-resident state goes stale — fluent
output, vanished mind. The default is 32768 now, the eviction warns
loudly, and `CMF_MAX_SEQ` overrides both ways.

## [0.5.76] - 2026-08-14

`cortiq music` got its GPU. A 3090's denoise dropped 1.75x and both
vocoders dropped ~3-4.7x, and not one of those seconds came from a
faster kernel — the q4tp GEMM was measured at ~5 TFLOP/s all along.
The engine was spending its time on the bus: column matrices built,
transposed and shipped when the source was `k` times smaller, 45 MB
readbacks between projections that ran back to back on the same card.
This release deletes the traffic instead of racing it, and ships the
instruments that told the truth after four wall-clock A/Bs had lied —
per-call arm comparison, kernel-vs-readback split, per-stage render
timers.

### Fixed

- **The DiT block now runs resident on the card, both halves.** The
  attention half goes through the engine's fused qkv → RoPE →
  attention → out-projection chain with ONE readback at the end;
  Music-3 could not call it before because that path unconditionally
  applied a qk-norm this model does not have, and `eps < 0` is now the
  rope-only sentinel. The FFN half keeps `ff_in`'s result on the
  device, runs the GLU where that result lives, and lets `ff_out` read
  it in place — 68 MB of traffic per block-step becomes 11. Measured in
  one clock-stable window against the full host chain, same seed:
  denoise 50.1 s → 28.6 s, parity 0.105% RMS, worst sample 26 of 32767.
  `CMF_MUSIC3_DEVATT=0` / `CMF_MUSIC3_DEVFFN=0` restore the host arms
  independently.

- **The DiT's FFN stopped shipping its activations across the bus.**
  A split timer (`CMF_MM_SPLIT=1`) put the q4tp GEMM at ~5 TFLOP/s and
  the readback around it at 82% of the device arm's time — every
  earlier "the GPU barely wins" number was nine parts PCIe to one part
  math. The FFN chain now runs resident: ff_in keeps its result on the
  card, the GLU runs there, ff_out reads it in place, and 68 MB of
  traffic per block-step becomes 11. Measured on a 3090: ffn
  29.1 s → 17.3 s, denoise 50.0 s → 35.2 s, parity 0.10% RMS.
  `CMF_MUSIC3_DEVFFN=0` restores the host chain.

- **The same convolution on Metal, where it was 42% of a render.** The
  wgpu backend stopped shipping the column matrix across the bus; Metal
  kept building it, and on a Mac that made the vocoder the most
  expensive thing in a song — 2152 s of the 5090 s a 95-second render
  took. `conv1d_mul_mm` goes one better than the wgpu arm: the columns
  are not materialized on either side, the gather walking one axis with
  a dilation straight out of the implicit-GEMM tile loop. On an M4 the
  vocoder goes 84.8 s → 18.2 s and a whole render 141.8 s → 72.4 s, at
  0.26% relative RMS against the host arm.

  The kernel ships with a unit test against a reference loop, and that
  is not ceremony: the first cut was fast and wrong — one digit in the
  B-tile stride — and an implicit GEMM fails by making plausible audio
  rather than by crashing. A whole-render parity check said "245% off"
  without saying where; five shapes against a reference said which line.

- **The vocoder stopped losing to its own CPU fallback.** It was the
  slowest stage of a `cortiq music` render and the one the GPU made
  worse — 54.0 s with the device on against 30.2 s with it off. The
  convolution was never the problem. `Conv1d::apply` built a column
  buffer on the host, built a second buffer of equal size to transpose
  it, and uploaded that: up to 2.37 GB of bus traffic for a 20-second
  song, to send data already on the machine `k` times smaller. The new
  `conv1d_gemm` uploads the input and expands the columns in a kernel,
  writing the layout the GEMM wants directly. On a 3090 the vocoder
  goes 54.0 s → 18.2 s and a whole render 151.4 s → 103.5 s, which is
  the first time the device path beats the host one end to end.
  Parity against the host arm on the same latent is 0.086% relative
  RMS — f16 accumulation in the cooperative-matrix GEMM.

### Changed

- Every render now prints where its time went (`stages: denoise …s,
  vocoder …s`) alongside the AR timer. Three optimizations in a row
  had been argued about without this.
- The AR's whole-token graph is opt-in behind `CMF_MUSIC3_GRAPH=1`. It
  had been gated on a GPU check that the AR runs too early to see as
  true, so it was never once attempted; with that removed and the graph
  genuinely taking the token, it costs 136.7 s of AR against 47.8 s on
  the host. A batch-1 matvec is too small an errand to amortise a
  submit when the fallback has 256 cores to spread it over.
- The f32 cooperative GEMM stages its K tiles double-buffered — one
  barrier per K step instead of two — and reads its operands as vec4.
  Parity-clean at every shape including ragged tiles; measured within
  noise on the stand it was written on BECAUSE transfers dominated
  there, kept for the machines where they do not.

### Diagnostics

The reason this release's numbers can be believed, and the previous
attempts' could not. `CMF_MM_AB=1` runs both matmat arms back to back
on the same activations inside one call and reports their ratio per
shape with the worst output disagreement alongside — wall-clock A/B on
a shared stand had read 2.4x, 1.0x and 1.0x for the same change.
`CMF_MM_SPLIT=1` times the kernel and its readback separately (that is
what convicted the bus), `CMF_RB_TRACE=1` splits a readback into
DMA+fence vs mapped-memory copy, `CMF_MUSIC3_PROF=1` splits a denoise
step four ways, and a roofline test reports the coop GEMM in GFLOP/s
on the DiT's own shapes. One stand-level finding worth repeating: a
virtualized card can sit at P8 / 210 MHz in the middle of a render —
bursty submits never wake the driver's DVFS, a process lands in a fast
or slow clock state and stays there, and every whole-process wall-clock
number taken without pinning the clocks carries up to 7x of that.

## [0.5.75] - 2026-08-14

Two fixes to `cortiq music`, one that halves a render and one that
changes how it sounds. Both came out of a session where measurement
also killed three optimizations, which is the more useful half of the
story.

### Fixed
- **The sigma schedule was uniform, and it should not be.** I walked
  σ from 1 to 0 in equal steps; ComfyUI's `normal_scheduler` evaluates
  at `linspace(σ_max, σ_min, steps)` and only THEN appends zero, and
  this model's `ModelSamplingDiscreteFlow` has σ_min = 1/1000. So the
  reference measures a velocity essentially at the end of the
  trajectory while mine stopped at 1/steps — 0.125 at eight steps —
  and integrated the whole remaining tail from a velocity sampled well
  before it. That is a smeared final approach, and it is audible.
  Corrected to the reference's schedule. Measured on the same prompt
  and seed: rms 0.046 → 0.075 and the spectral centroid 3792 → 2410 Hz
  at eight steps, 0.094 and 2099 Hz at sixteen. A high centroid over a
  low rms is hiss carrying the signal; the correction moves energy back
  into the body.

### Performance
- **The DiT's attention is parallel over heads**, which it was not.
  It is quadratic in the sequence and runs 36 times a step, and at 431
  latent frames it WAS the denoise — on one core, while every GEMM
  around it was already threaded. Heads are independent and write
  disjoint columns, so they split without a lock. On an RTX 3090 pod,
  8 steps over 430 latent frames: denoise **192.1 s → 84.1 s** with the
  device, **203.8 s → 93.9 s** without; a 5-second render 308 s → 201 s.
  Verified bit-identical across runs.

### Measured, and reverted
- **Lowering the `b >= 32` floor on GPU matmats made it slower.** The
  reasoning was sound — an autoregressive decode runs at b=2 and reads
  25 M weights to produce two rows, which is bandwidth rather than
  arithmetic, the regime the matvec arm already admits on `rows * cols`
  alone. The measurement disagreed: 336 s against 308 s with the device
  off, and the AR itself went 63.9 s → 75.5 s. Reverted.
- **On that pod the CPU path beats the GPU path for this workload**
  (201 s against 228 s). The device wins the denoise (84 s against 94)
  and loses more than that to initialization and shader compilation.


## [0.5.74] - 2026-08-14

**`cortiq music`: a caption and lyrics become 44.1 kHz stereo, out of one
5.55 GB file.** MiniMax-Music-3 is ported — all five pieces — and the
converted weights are published at
[infosave/MiniMax-Music-3-cmf](https://huggingface.co/infosave/MiniMax-Music-3-cmf)
with a sample this build generated.

| | source | packed |
|---|---|---|
| AR stack (Qwen3-8B + RVQ depth decoder) | 15.56 GiB bf16 | `q4tp` |
| flow-matching DiT | 4.58 GiB fp16 | `q4tp` |
| DAV vocoder | 207 MiB | exact |
| **total** | **20.34 GiB, three files** | **5.55 GiB, one** |

### Added
- **`animate-pack --music-te / --music-dit / --music-vae`** and
  **`cortiq music`**. The AR stack does not encode the prompt, it
  GENERATES the conditioning: a Qwen3-8B backbone prefilled at batch two
  (the words, and a copy whose middle is `<|audio_cfg|>`), then sampled a
  frame at a time at 25 fps — `c0` from the pruned head under
  classifier-free guidance at 1.5 with the top-k mask taken from the
  CONDITIONED logits, then seven codebooks through the depth decoder,
  each fed back through its own embedding table. Those eight hidden
  states, softmax-mixed by `cond_layer_logits`, are what the DiT sees.
  Then an Euler flow walk (σ 1→0, the DiT asked at `1−σ`, windowed
  689/344 with the overlap averaged) and the vocoder at 512 samples a
  latent frame.
- Its own KV cache: `multi_head_attention` takes raw f32 weights, and
  dequantizing a `q4tp` 8B to reach it would be 3.6 GB of qkv alone.

### Seven conventions that a tensor name cannot tell you
Each was a wrong guess first, each corrected by reading ComfyUI's
`comfy/ldm/minimax_music/`, and each fails SILENTLY — the model keeps
producing plausible sound:
- the vocoder's residual dilations are **1, 3, 9**, not BigVGAN's 1, 3, 5
- its Snake reads α **verbatim** where this engine's H3 vocoder keeps α
  and β in log scale and exponentiates on load
- the 128 latent channels are a **stereo pair of 64**, not evidence of a
  second VAE between `latent_channels: 128` and `dec_in_proj [1024,64,1]`
- the DiT's input is `[x | zeros_like(x) | condition]` on the channel
  axis, and both its 1×1 convs are **residual**
- its timestep embedding is a prepended **token**, dropped before
  `project_out`, and its output is **negated**
- `cond_layer_logits[8]` mixes RVQ **codebook levels**, not transformer
  layers — the condition encoder's `num_condition_layers: 8` invites the
  wrong one of two eights
- the sampler is NOT the `FlowMatchEulerDiscreteScheduler` named in
  MiniMax's own config. With `num_train_timesteps: 1` that scheduler's
  schedule degenerates to a constant; ComfyUI registers this model as a
  plain `ModelType.FLOW` with `process_timestep = 1 − t`

### Deliberately not the reference, and marked in the source
- The top-k sampler is a plain xorshift, not torch's seeded `Generator`.
  Nothing downstream needs one seed to mean the same song across
  implementations, only that it means one song here.
- The lyrics normaliser skips the reference's markdown scrubbing, which
  only ever removes characters a caption should not carry.

### Fixed
- **`cortiq animate` panicked on every run on macOS** —
  `gpu::dit_attention_packed` was compiled out under
  `not(target_os = "macos")`, so it was a silent `false`, and the caller
  had already skipped the host qk-norm on the strength of it. The
  decision now asks `dit_attention_packed_available()`, which consults
  the live wgpu context, and the wgpu arm compiles on macOS.
- **The Metal `q4tp` GEMM overflowed `half` on outlier activations**, so
  Apple Silicon rendered uniform grey above 256×160. One row of 982 in a
  MiniMax-H3 frame reaches 3.0e6 by block 44 against `half`'s 65504. The
  host now scales by a power of two ONLY when the panel would overflow
  and folds the reciprocal into the weight side; at 1.0 the path is
  bit-identical, which a text model over Metal confirms by never
  triggering it. 512×288 on an M4: **298.5 s, correct**, against 747.7 s
  over wgpu.

### Measured
- `CMF_METAL_MMPROF=1` splits the Metal GEMM: over 1071 calls, upload
  0.7 s, submit+wait 41.6 s, readback 1.4 s. The copies are 5% — on
  unified memory the round trip is not the cost, so fusing a block into
  one command buffer buys almost nothing.
- The GEMMs are 86% of an H3 denoise (fc1 32.0%, qkv 25.9%, fc2 20.8%),
  attention 11%. The Metal flash-attention kernel is a **2× regression**
  on that workload, not a win.
- Music-3 on an M4: 5 s at 8 steps is 206 s — AR 0.45 s/frame, denoise
  6.5 s/step at 430 latent frames, vocoder 19 s. The vocoder was 75 s
  until it was handed the thread pool.

### Fixed
- **`cortiq animate` panicked on every run on macOS.**
  `gpu::dit_attention_packed` was compiled out under
  `not(target_os = "macos")`, so on that platform it was a silent
  `false` — and `mmh3::attention` turns that refusal into
  `assert!(nr.is_none())`, because the block had already SKIPPED the
  host qk-norm on the strength of the device taking it. The decision to
  skip asked only whether a GPU existed (`enabled_here() && n >= 256`),
  never whether this backend had the kernel. It now asks
  `dit_attention_packed_available()`, which consults the live wgpu
  context and its `dit_qkv_split` pipeline, and the wgpu arm compiles on
  macOS too — `CMF_GPU=wgpu` runs it over Metal like anywhere else. A
  device that refuses is a fallback again, not a crash.

  Measured on an M4 after the fix, 256×160×22 at four steps: native
  Metal 46.1 s, wgpu 117.3 s. Both correct, and neither ran at all
  before.

### Measured, and it says where Metal time is NOT
- **`CMF_METAL_MMPROF=1`** splits the q4tp GEMM into upload, submit-and-wait
  and readback. On an M4 over 1071 calls of a MiniMax-H3 render: **upload
  0.7 s, submit+wait 41.6 s, readback 1.4 s.** The host↔device copies are
  5% — on unified memory the round trip is not the cost, the kernel is.
  That retires the obvious optimization (fuse a block into one command
  buffer to save round trips) before anyone spends a week on it.
- **`CMF_MMH3_PROF=1` on Metal, 512×288:** fc1 32.0%, qkv 25.9%, fc2
  20.8%, out 10.7% — **the GEMMs are 86% of the denoise and attention is
  11%.** Optimization belongs in `q4tp_mul_mm`'s tiling, not around it.
- **The Metal flash-attention kernel (`CMF_DIT_FLASH=1`) is a 2×
  regression** on this workload, not a win: denoise 346.9 s against
  174.1 s for the scalar path at 512×288. It stays off by default, now
  with a number attached.

### Fixed
- **The Metal `q4tp` GEMM overflowed `half` on outlier activations,**
  which is why `cortiq animate` came out uniform grey above 256×160 on
  Apple Silicon while wgpu rendered the same file correctly. The kernel
  stages activations into threadgroup memory as `half`, so anything past
  65504 is `inf` and then NaN. It was not hypothetical and not diffuse:
  on MiniMax-H3 exactly ONE row of 982 — row 49, inside the audio
  segment, the same row every run — grows from 1.7e3 through the middle
  blocks to 4.3e5 at block 36 and 3.0e6 by block 44, then takes the
  audio stream NaN on the second sampling step and the picture with it.

  The host now measures the panel's absmax on the way in and, only when
  it would overflow, scales the activations by a POWER OF TWO — exact,
  no mantissa lost — handing the kernel the reciprocal to fold into the
  weight side, where quantized values have room to spare. The product is
  unchanged. **When nothing is out of range the factor is 1.0 and every
  bit is what it was**, which is the point: this kernel serves every
  q4tp model on Metal. Verified: a text model over Metal triggers the
  scale zero times and its output is unchanged.

  512×288 on an M4 now renders correctly in **298.5 s against wgpu's
  747.7 s** — the backend that was broken is also the fast one.

  Found with two probes kept behind env vars because they are what made
  it findable: `CMF_MMH3_NANPROBE=1` reports which side of the output
  head a NaN is on and which rows of the residual stream carry it, and
  `CMF_MMH3_WATCHROW=<r>` traces one row's magnitude block by block —
  a growing number is an overflow, a sudden NaN is a kernel.

## [0.5.73] - 2026-08-13

**A video model fits a 20 GB card by swapping its prompt encoder, not by
spending fewer bits.** Half of MiniMax-H3's file is a Qwen3-VL-32B truncated
at layer 50 — 12.2 GB that runs once per generation and then sits in the way
of the DiT that actually draws. The `q2tp` build squeezed it and the model
stopped following the prompt. Replacing it instead keeps four bits everywhere:

| `mmh3-turbo-*-q4tp.cmf` | encoder | file | prompt encode |
|---|---|---|---|
| stock | 32B @ 50 | 23.47 GB | 49.2 s |
| ClipProj | 4B @ 24 | **13.16 GB** | **1.9 s** |

The conditioning is a tap, so the layers above it never execute and packing
them is pure file size.

### Added
- **`animate-pack --clip-proj <file>` and `--te-layers <n>`.** A
  [ClipProj](https://github.com/nicolab28/ComfyUI-ClipProj) file carries a
  ridge fit from a small Qwen3-VL's hidden state into the DiT's conditioning
  space: `cond = ((h - mean_in)/std_in) @ W [+ GELU residual] * std_out +
  mean_out`, with token 0 — the attention sink, an outlier no regression fits
  — overwritten by a stored `sink_out`. All ten tensors are packed EXACT
  (f32): 304 MB deciding whether a 10 GB saving still reads as the same
  prompt is not where to spend a quantizer.
- **`CMF_TE_DUMP=<path>`** writes the conditioning the DiT receives as
  `[u64 n][u64 width]` then f32 rows. This is what makes the substitution
  checkable without rendering a frame — cosine against the 32B on one prompt:
  **0.9198** mean at tap 24 (worst token 0.7982), against a floor of 0.5914
  between two different tokens of the teacher itself, and **0.9999** on the
  sink. At tap 25 the worst token sits ON that floor, so the off-by-one in a
  0-based tap index is a real failure mode and now has a cheap detector.
- **`CMF_TE_TAP=<n>`** runs fewer encoder layers than the file carries, so a
  tap can be calibrated against the teacher without repacking.

### Fixed
- **`animate-pack --in` carried components by TENSOR NAME.** A 24-layer
  encoder packed over a carried 50-layer one left `te.layers.24..49` of the
  old stack in the output — six gigabytes that `num_hidden_layers` then
  excludes from the forward, so disk and VRAM budget pay for weight that
  never runs, and the only symptom is a file that is inexplicably too big.
  Re-running a component now replaces it whole.
- **The prompt-encoder packer only knew `model.layers.N`.** A full Qwen3-VL
  checkpoint — which is what the ComfyUI single-file text encoders are — puts
  the LM under `model.language_model.` beside `model.visual.`, and packing
  one failed with "no layers". Both roots are detected.
- **q8_2f addressed its column-scale plane in whole words.** That plane starts
  `rows` half-words after the int8 body, so on an ODD row count the old
  address landed half a word early and every column scale was off by one f16.
  No shipped file trips it (`down_proj` rows are even), which is exactly why
  it needed a test rather than a rendering: `wgpu_q8_2f_odd_rows_matches_cpu_reference`.

### Changed
- **Adreno runs the q1 matvec as 16 rows / 256 threads** instead of the
  desktop 8 / 128, reusing each staged activation tile twice as far; steady
  decode 0.589 → 0.856 tok/s on an Adreno 642L. `CMF_Q1_RPG=8|16` pins it.
  Read that number with its caveat: it is wall-clock, and the 8/128 baseline
  wandered 0.589 / 0.602 / 0.758 across sessions on that phone, so only the
  sign is safe. Other GPUs keep the measured desktop default.
- **`bench --json` reports `tensor_dtypes`,** a histogram over every dtype in
  the file. A whole Adreno tuning round went into a q8_2f kernel that the
  measured artifact has zero tensors of, while wall-clock noise obligingly
  drew an "effect" — two files named `bonsai` with the same 310 tensors and
  different composition. A histogram, not three hand-picked counters: the q1
  family alone is `q1`/`q1s`/`q1t`.
- **`bench --json` GPU counters are steady-state deltas.** `wgpu_submits_per_token`
  and `wgpu_passes_per_token` divided PROCESS-GLOBAL totals — warmup, prefill
  and a microbenchmark included — by the tokens measured. They are now taken
  between the first and last token stamp, the same window as
  `decode_tok_s_steady`, and the counters themselves were made complete
  (every pass and submit is counted, not most of them). The honest numbers
  for a token graph on Adreno are **1 submit and 87 passes per token**, not
  43 and 319 — which retracts "token time = pass count × 4.4 ms" from 0.5.72's
  notes, a law derived entirely from the broken denominator.

### Not fixed, stated plainly
The ClipProj file renders the right clip with plainer set dressing: across the
39 frames the pancake still leaves the surface and comes back, but the 32B's
griddle and patterned wallpaper become a white plate and a flat ground. A 0.92
cosine is close, not equal, and where it is not equal is the furniture. If you
have the VRAM for the 32B encoder, use it.

## [0.5.72] - 2026-08-13

**Turning the GPU on stopped costing three minutes.** On a Snapdragon
778G the phone app spent 256.8 s producing its first answer with the GPU
enabled, against 10.5 s on the CPU path, and paid it again on every
launch. It was the driver's shader compiler, and nothing was keeping
what it produced.

| Adreno 642L / Vulkan | before | now |
|---|---|---|
| CLI bench, whole run | 176 s | **10 s** |
| app, first answer in a fresh process | 256.8 s | **49 s** |
| app, a later turn | 3.6–7.0 s | 2.7–4.6 s |
| steady decode with GPU enabled | 12.40 tok/s | **14.19–14.42** (CPU path: 14.31) |

### Added
- **A `wgpu::PipelineCache` on disk.** Loaded before the first pipeline
  is built and passed to every one of them; 1.73 MB on this device.
  Three things guard a file that goes straight to a driver — which is
  why wgpu makes `create_pipeline_cache` unsafe: the name is keyed by
  driver string, device and engine version, so another build or another
  GPU does not find it; `fallback: true` makes a rejected blob cost a
  recompile rather than the run; and the write is write-then-rename,
  because a half-written blob handed over next boot is exactly the crash
  being avoided. `CMF_PIPELINE_CACHE=0` opts out, `=path` relocates it.
- **Probe verdicts survive the process** (`CMF_PROBE_CACHE`), keyed the
  same way. It does not fix the compile — measured, the wall clock did
  not move — but a verdict reached from cold, unramped samples should
  not be re-rolled every launch: the CPU arm of one probe measured 7.42
  ms in one run and 55.23 in the next, which is the governor, not the
  kernel.

### Fixed
- **Both caches had nowhere to write on Android.** `std::env::temp_dir()`
  answers `/tmp` with no `TMPDIR`, which does not exist in an app
  sandbox, so every save failed silently — and it looked like it worked
  because the shell binary has `TMPDIR=/data/local/tmp`. They now write
  beside the model, a directory the caller already writes to.

### Measured, not changed
- **The GPU still loses on this phone, and the arbitration is right.**
  Forced onto it, decode is 0.883 tok/s against 14.31 on the CPU. What
  changed is that the losing option no longer costs minutes to discover.
  The earlier "−13% for enabling the GPU" is retracted: that was the
  compile bleeding into the measurement.
- **Flushing the cache more than once buys nothing.** An exponential
  backoff (generations 2, 4, 8 …) was tried on the theory that a chat
  turn compiles shapes the first did not: a fresh process then spent
  49.0, 58.7 and 61.3 s on its first answer across three passes. One
  flush, at the start of the second generation.
- **Unexplained:** the app's first answer is 50–60 s where the CLI on
  the same phone and model is 10. Not the pipeline cache — the backoff
  would have caught late pipelines and did not.
- **The GPU path is correct here, just slow.** Greedy text with
  `CMF_GPU=1` is byte-identical to the CPU path on the same prompt, so
  nothing about this is a wrong-answer bug.
- **And the hardware is not what limits it.** 0.883 tok/s on a 591 MB
  model is ~0.5 GB/s, on a bus the CPU itself drives at ~8.5. Routing
  the token through the whole-token graph instead of per-op dispatches
  makes it worse, not better (0.224 tok/s), so it is not submit
  overhead either. These kernels are written and tuned for desktop
  GPUs; an Adreno wants its own pass — subgroup width (64/128 against
  the 32 the cross-lane reductions assume) and the byte-load pattern of
  the quantized unpack are where to start. The verdict "the GPU loses"
  belongs to THESE kernels on THIS chip, not to the silicon.
- **The first Adreno arm was tried and it is a null result.** The matvec
  re-reads the activation vector out of global memory for every row —
  2048 rows × 8 KB on a 2048-wide layer — so `CMF_Q8MV=tiled` stages it
  into workgroup memory once and every row reads it from there. Decode
  went 0.905 → 0.913 tok/s. Kept behind the flag with the number,
  because the useful part is what it rules out: activation traffic is
  not what this GPU is spending its time on. At ~112 dispatches a token
  and 1.1 s a token, that time is ~10 ms per dispatch — a submit and a
  full readback each — which points at the whole-token graph, not at
  the kernel. That path exists and today measures WORSE (0.224 tok/s),
  which makes it the next thing to fix rather than the answer.

## [0.5.71] - 2026-08-12

**The wire now does its work and leaves.** Every split mode so far kept
the network in the loop forever; this release adds the one that does
not. A phone hands its prompt to a laptop, takes the state home, and the
cable can be pulled — measured end to end, with the peer killed the
moment the state landed.

| Xiaomi 12 Lite ↔ M4 | before | now |
|---|---|---|
| 1800-token prompt to first token (USB) | 86.9 s | **16.3 s** |
| thin client over Wi-Fi, bonsai 1.7B | 13.3 tok/s | **23.6** |
| thin client over Wi-Fi, 34.7B MoE | 6.5 tok/s | **12.4** |
| finding a peer | type the address | `cortiq peers`, 5 s |

### Added
- **Wire v7 / `--peer-prefill`: prefill on the peer, pull the state
  home, decode locally.** Prefill and decode have opposite shapes — a
  prompt ships in whole chunks while decode pays one round trip per
  token — so offloading the prompt is the one thing a split does that a
  local run cannot match: 1799 positions cost 86.9 s on the phone and
  10.3 s on the laptop, and the state follows in 5.9 s over USB (206.5
  MB in f16 at the 35 MB/s a cable actually sustains). Verified as
  stated: the worker AND the tunnel were killed the moment the state
  arrived, and the phone generated its tokens anyway.
- **`LayerKvCache::{export_wire, import_wire}`.** The state is 224 KiB a
  position (measured), so `--net-dtype f16` decides whether the trade
  pays. It REFUSES rather than travelling half-described — q8 storage, a
  Nyström overlay and frozen columns each hold state this format does
  not carry. Attention-importance state travels too: every attention call
  accumulates it and eviction reads it, so leaving it behind would make
  the far side forget the wrong positions later, under pressure, long
  after the transfer looked fine. The oracle is what the layer ANSWERS —
  export, import into a fresh layer, `attend()` must match bit for bit.
- **Wire v6 / `--peer-run-ahead K`: K tokens for one round trip.** In
  head mode over the whole stack the coordinator does nothing between
  tokens, so asking permission each time costs a round trip and buys
  nothing. Not speculation: no draft model, no verification, the same
  sequential decode with the handshakes removed, and output identical
  token for token. `StepId` carries the caller's remaining budget so a
  batch never advances the worker's KV past what will be emitted.
- **`cortiq peers`: discovery by asking.** The obvious design — a worker
  announcing itself — was refuted before it shipped: broadcast from the
  laptop never reaches an Android phone on the same Wi-Fi, while unicast
  to that phone always does. So the seeker broadcasts one query and each
  worker answers by unicast. The answer carries the model file name,
  dir_hash, geometry, wire version and whether a token is needed — never
  the token, never the path. `CMF_NET_BEACON=0` opts out.

### Measured, not changed
- **A worker running ON a phone is not discoverable**, and it is not
  broken: it binds the port, serves fine when its address is typed in,
  and is invisible to a scan because the phone never receives the query.
  Two phones therefore cannot find each other this way at all — the
  phone-to-phone section of `docs/MOBILE_SPLIT.ru.md` records what a
  pair would need instead, and the arithmetic saying a pair is only ever
  worth it for a model that fits neither.
- **Run-ahead cannot help a capacity split.** It is legal only when the
  coordinator idles between tokens; two phones split precisely because
  each must compute. That topology is where a real speculative batch —
  and a draft head — would be needed.

## [0.5.70] - 2026-08-12

**A phone can now drive a desktop, which is the opposite of what the
roadmap planned for it — and the measurements are why.** The mobile
extender was specified as a phone adding memory and compute to a host.
It fails that test: a layer split does not parallelise a token, so every
configuration where both sides compute is slower than the faster side
alone (bonsai 1.7B: 28.6 tok/s on an M4, 14.3 on the phone, 14.0 split
in half over USB). Inverted, it pays enormously — a Xiaomi 12 Lite with
2 GB of free RAM generates from a 34.7B MoE at 16.3 tok/s.

| Android coordinator + Mac worker, all layers remote, USB | head local | head on peer |
|---|---|---|
| bonsai 1.7B | 12.6–13.0 tok/s | **26.0–27.3** |
| Qwen3.6 35B-A3B q2tp (34.7B) | 9.1–9.4 | **15.7–16.3** |
| per-token wire | 4 KB | **16 bytes** |
| prefill, 1800 positions, phone alone → offloaded | 86.9 s | **11.3 s** |

### Added
- **Wire v5: `Assign.head` moves the final norm, `lm_head` and the
  sampler to the worker, which answers a token ID** (`--peer-head`).
  The head does not shrink as layers move away — at `--peer-split 0` a
  phone computing no layers at all still spent 29 ms of a 73 ms token on
  it, because 151669 × 2048 sat on the weakest machine. Moving only the
  head would have lost: those logits are 300 KB a token in f16, 20 ms at
  the measured 14.6 MB/s of Wi-Fi. The sampler goes with it, so `Ids`
  ships the prompt history the repetition penalty reads, and the sampler
  config travels as JSON in `Assign` — a greedy run here against a
  default temperature there would have been a different answer with no
  error anywhere. With the worker on layer 0, `StepId` replaces the
  hidden and the token costs 16 bytes of wire.
- **`Stats` and `nodestat.rs`: what a node is worth right now.** Thermal
  zone, mains power, the fastest core's current and peak clock, free
  memory, pool size. Every field is `Option` — on the test device
  `/sys/class/power_supply` is unreadable to a shell process and the
  field stays empty rather than claiming false. Unknown and zero must
  never be the same value to a scheduler. `cortiq run --peer` prints the
  line on connect.
- **`cortiq_worker_start(json)`, `cortiq_set_peer(json)`,
  `cortiq_peer_stats()` in the C ABI.** Phase 4b required the worker to
  be a library, and the ABI had no networking at all — which blocked iOS
  outright. The port is bound on the caller's thread so a busy port is a
  message, not a dead background thread; the peer segment is cached
  across generates for cross-turn KV reuse and dropped on a broken wire
  so the next call redials.
- **`docs/MOBILE_SPLIT.ru.md`** — the integration guide: four roles with
  the numbers that rank them, the ABI, Dart bindings, and six traps.

### Fixed
- Nothing behavioural. `serve --peer` keeps the head local (the sampler
  config is per-request there and `Assign` carries it once).
- **The GPU tests raced each other**, and CI caught it on this release:
  `gpu_q4tp` failed with "Buffer with 'q4tpmm-stage' label is still
  mapped" plus two poisoned-mutex panics behind it. The tests set
  `CMF_GPU` — process-global — from parallel threads and share the wgpu
  scratch slots, whose lock is dropped before the buffers it hands out
  are used. The engine is single-stream by contract; the harness broke
  that contract, so every test in that binary now takes one mutex and
  recovers from poisoning, which is what turned one failure into three.
  Test-only; no runtime path changed. Five other GPU test binaries hold
  the same exposure and are named in the fix rather than changed blind.

### Measured, not changed
- **The transport is ranked by its tail, not its bandwidth.** One 4 KB
  round trip — exactly one hidden state: USB p50 1.89 ms / p99 2.94;
  Wi-Fi 5 GHz ax at −53 dBm with a 680 Mbit/s link, p50 8.95 / **p99
  94.81**, and p90 85 when the coordinator pauses 100 ms between tokens.
  One round trip per token means the tail is what the user sees.
- **The phone's DVFS is worth 2×, and it is not thermal.** The same
  worker served the same span at 22.6 ms and then 42.4 ms at 36 °C with
  no throttling: `schedutil` never raises the clock for a task that
  computes for a few milliseconds and then blocks on a socket (cpu4 sat
  at 691 of 2400 MHz). The fix is ADPF, for which `cortiq_worker_tids()`
  already exists.
- **The worker pool's big-core sizing is already optimal on big.LITTLE**
  — pinning adds 0.3%, and letting the pool grow to all 8 cores costs
  28% (14.3 → 10.3 tok/s), because an A55 becomes the straggler on every
  layer barrier. An earlier +16% for pinning was an artifact of timing
  `run` instead of `bench --json`.

## [0.5.69] - 2026-08-12

**Speculative decode stopped costing money and started making it, and the
27B's decode is now known to be bus-bound — proven three ways, so nobody
spends another day tuning that matvec.** The headline speed number is
small and said so plainly: on an RTX 5090 the production loop goes 43.6
→ 44.3 tok/s and greedy 48.2 → 49.0. Greedy with speculation goes 43.6 →
**51.1**, which is the real result: that path was an 11% LOSS and is now
a win.

| Qwen3.6-27B q4tp, RTX 5090, medians of three | before | now |
|---|---|---|
| production loop (full sampler) | 43.6 | 44.3 |
| greedy | 48.2 | 49.0 |
| greedy + `CMF_GRAPH_SPEC=1` | 43.6 | **51.1** |
| batched FFN in a k=2 verify | 15.05 ms | **11.15 ms** |
| speculative verify round | 53.3 ms | **45.9 ms** |

### Added
- **`CMF_MV_PROBE` — the quad-row matvec with its arithmetic taken
  out, and the answer it gives: the decode is the weight stream and
  nothing else.** Bit 1 drops the nibble unpack and the per-weight FMA,
  +2 the activation loads, +4 the code-plane loads, +8 the cross-lane
  reduction. Stripped to nothing but weight loads the token goes 17.68
  → **16.95 ms** — four percent. The answers are garbage on purpose;
  the time is the point.

- **`q4tp_matvec4_bku` (`CMF_MV_BK`, default 2): a batched matvec that
  unpacks each packed u32 ONCE and multiplies it by every activation
  vector.** At b=1 a dense FFN layer needs 8.9 ms of weight stream
  against 6.3 ms of arithmetic, so the arithmetic hides; at b=3 the
  stream still needs 6.5 while the arithmetic needs 13.8, dead linear in
  batch, because the fused unpack-and-multiply redid the unpack per
  element. Sharing it: batched FFN 15.05 → 11.15 ms, verify round 53.3
  → 45.9. It also carries batches past four now, in chunks of four — a
  k=4 draft verifies five positions, fell off the kernel entirely and
  paid five weight reads, and measured slower than k=3 for that reason
  alone (43.8 → 50.0).

- **The speculative round's third phase is timed, and the submissions
  each phase pays are counted** (`CMF_GRAPH_SPEC_TIME`). Draft and
  verify did not add up to the round; the commit — the MTP block re-run
  once per accepted token — is 5.4 ms of 68. It earns it:
  `CMF_SPEC_WARM=0` skips it and acceptance falls 89% → 81% at k=3.

### Changed
- **`CMF_GRAPH_SPLIT` defaults to 16, i.e. four-layer submit chunks**
  (49.5 vs 48.4 tok/s, medians of three). Every setting above 16 is the
  same configuration once the four-layer floor binds — and five such
  settings measured 44.8/44.7/44.7/44.7/49.4, which is this stand's
  honest spread on a single end-to-end run and the reason every number
  here is a median. GPU timestamps are steady to 0.3%; tok/s is not.
- **`CMF_GRAPH_SPEC_K` defaults to 3**, measured: k=2 46.1, k=3 51.1,
  k=4 50.0, k=5 47.4, k=6 45.2, with acceptance 89-91% throughout. What
  turns the curve over is the verify at ~7.4 ms per extra position, not
  the draft quality. Speculation itself stays opt-in — the greedy
  continuation is byte-identical to the plain path on this model, but
  one architecture is not grounds for changing what every greedy decode
  does.
- The batched graph shares the token graph's content-addressed constant
  buffer cache instead of minting a fresh device buffer per norm weight
  per call. Measured null on time (52.5-53.6 ms verify against
  52.5-53.9) and kept for being strictly less work, not for being
  faster.

### Fixed
- **The sampler allocated a second whole-vocab copy every token.**
  `apply_top_k` needs its own buffer because `select_nth_unstable`
  permutes, but it took a fresh one each call — a megabyte at Qwen3.6's
  248320 vocab, on the decode hot path, next to the `probs` copy that
  had already been moved into the scratch struct for exactly this
  reason. Production loop 44.3 → 45.1 tok/s in isolation.
- **`--no-default-features` did not compile.** The manifest documents it
  as the CPU-only build; `Commands::Gpu` called into `gpu_wgpu`
  unconditionally and that module is behind the `gpu` feature.

### Measured and rejected
Recorded with their numbers in `GPU_KERNEL_RECIPES.md` so they are not
re-walked:
- Persistent grids for the matvecs (`CMF_MV_GRID`): 17.66 → 17.67 ms a
  token; one workgroup per SM is worse at 20.81.
- Halving the batch kernel's live registers by unpacking row pairs: 52%
  SLOWER (FFN 13.40 → 20.39 ms). Registers were never the wall — the
  activation loads are, which is the opposite of the hypothesis.
- Unpacking into f32 registers before the batch loop: fewer ALU ops and
  still a loss, because 32 registers of dequantized weight crowd out the
  occupancy that hides load latency.
- Lowering `par_copy`'s threshold so the per-token logit readback splits
  across threads: 44.4 → 42.5 tok/s. `thread::scope` spawns fresh OS
  threads per call.
- `CMF_MULTISTEP` (k frames a submit, on-device argmax) on this model:
  29 tok/s against 49.

### Retracted
- "The matvec runs at 63% of the card's peak, so there is headroom" —
  there is not. Two decode processes on one 5090 aggregate 52.8 tok/s
  against a single process's 48.8: one stream already saturates ~92% of
  what two can pull, and 1056 GB/s is the bus for this access pattern.
- "Half of a speculative verify is host command encoding" — the batch
  graph's encode timer includes queue backpressure from its own chunked
  submissions, so encode-vs-k came out 16.2/29.0/17.1 ms with no shape
  at all. Against GPU timestamps the verify is ~86% device.
- The bench's `Pair: 2 singles 38.56 ms vs fused 1641.00 ms` is not a
  bug in serve. `measure_pair_fusion` compares device singles against
  the HOST pair walk; all three production callers of `forward_pair` are
  already behind graph guards.

## [0.5.68] - 2026-08-11

**A render is 7.5× faster than it was this morning: 716.6 s → 91.6 s at
8 steps, 42.8 s at 2.** Every stage of the video pipeline now runs on
the card and stays there — the DiT block, both VAE decoders, and the
audio vocoder's convolutions — and the two bugs that were quietly
corrupting the fused paths are fixed. Renders are bit-reproducible for a
given seed, which they were not.

| stage | before | now |
|---|---|---|
| denoise (8 steps) | 8×11.23 s | 8×7.92 s |
| video VAE | 38.3 s | 16.6 s |
| audio VAE | 9.2 s | 5.0 s |
| **whole render, 8 steps** | **143.2 s** | **91.6 s** |

(The 716.6 s figure is where this pipeline started the session; 143.2 s
is where 0.5.67 left it.)

### Added
- **A phase profiler for the audio decoder (`CMF_AVAE_TIME=1`), and
  what it says: 95.4% of that stage is the resblocks' dilated
  convolutions.** Tiling those over time as well as output channels
  took the stage 8.6 s → 8.2 s, bit-identical — small, and that IS the
  result: they are not starved of parallelism, they are ~8 s of
  convolution arithmetic on the CPU while the card is idle. The audio
  decoder is now the only host-bound stage left in a render.

- **The audio decoder's FIR runs across the pool: that stage 9.2 s →
  8.1 s, output bit-identical.** Every channel is independent and the
  whole filter ran on one thread, sharing a single scratch buffer;
  each worker owns one now. The win is smaller than the shape
  suggested, which is itself the finding: the stage's time is in the
  convolutions, and those split over output channels — a dimension
  this decoder narrows to a handful of near the output, exactly where
  the samples are longest.

- **The VAE decoder's resident chain is the default: the stage runs
  26.1 s → 16.6 s and an 8-step render 107.3 s → 95.6 s.** qkv GEMM,
  bias, the weightless q/k norm, RoPE, attention and the output
  projection all run without a panel crossing the bus; only the
  projection's result comes home. 2.33e-3 rel rms from the host chain
  (max 8/255 on 3% of pixels), four times inside the gate the DiT's own
  device path is held to, and bit-reproducible run to run.
  `CMF_VAE3D_FUSE=0` restores the host chain.

  It measured 0.296 rel rms and 97% of pixels for most of a day, and
  none of that was this code — see the split-encoder fix below.

- **The VAE split kernel is exonerated: it reproduces the host repack
  exactly.** Run alone into private buffers (`CMF_VAE3D_CHECK=1`), the
  head-interleaved split matches the host element for element —
  maxdiff 0.0000e0. The zeros the device attention returns are made
  further down the chain, in qk-norm, QK, softmax, PV or the unstack,
  every one of which reads shared grow-only scratch the DiT touched
  first at larger dimensions. The probe itself hit that trap: a
  grow-only slot keeps the usage flags it was FIRST created with, so
  asking an existing plane for COPY_SRC is silently not granted.

- **The VAE chain's defect located: the device attention writes zeros.**
  With a harness that proves the device arm wrote (sentinel fill) and
  cannot recurse into itself, the verdict is unambiguous: every element
  is written, and every element is zero — the reported distance to the
  host equals `max|host|` exactly. So the split's addressing, its bias
  and its layout were all downstream of a stage already producing
  nothing, which is why every layout experiment agreed with every
  other. Prime suspect is shape: the DiT drives these same kernels at
  nh=56 hd=128 and is correct, the VAE asks for hd=64.

- **On the VAE chain: a measurement that measured itself.** A check
  harness compared the device attention against a host reference and
  reported "both layouts byte-identical, 7.2765 off the host". Both
  halves were wrong: its reference arm re-entered the very function it
  was checking, and its device arm was never asserted to have written
  anything — 7.2765 is simply max|host| against two buffers of zeros.
  A tripwire settled it: making the split kernel write ZEROS for this
  layout changed the verdict by nothing, which no working comparison
  can report. Harness removed rather than left to be believed. The
  replacement must assert the device arm wrote before comparing, and
  call the host repack directly instead of through the dispatcher.

- **The VAE decoder's resident chain, opt-in (`CMF_VAE3D_FUSE=1`), NOT
  yet correct.** The split and qk-norm kernels learned this decoder's
  head-interleaved panel and its qkv bias, and the chain runs: 26.1 s →
  16.1 s on the stage, 57.6 s → 47.2 s on a 2-step render. But it is
  0.296 rel rms off the host chain on 97% of pixels, so the default is
  unchanged and byte-identical to before (same md5, 57.2 s).

  Bisected: the error survives with both GEMMs on the host
  (`CMF_VAE3D_SPLIT=1` reproduces it byte for byte), so it lives in the
  two kernels, not the resident hand-off. The open contradiction:
  teaching BOTH kernels the layout and the bias changed the output by
  NOTHING — impossible at nh=32, where block and head-interleaved
  addressing differ for every head above the first. The one-shot probe
  fires on the DiT's first call and never reaches the VAE's; instrument
  per layout.

- **The VAE decoder's host loops meet the thread pool: the stage drops
  38.3 s → 26.1 s and a 2-step render 69.8 s → 57.5 s (−17.6%).** Its
  norms, biases and gated residuals were sequential `chunks_exact`
  walks — the DiT has run the same work across the pool since the
  start. Norm rows alone: 3.3 s → 0.5 s. Every loop is per-token and
  independent, so the arithmetic is unchanged, operand for operand.
- **A phase profiler for the VAE decoder (`CMF_VAE3D_PROF=1`) and a
  permanent stage line for every render.** The DiT had a profiler for
  months; the VAE — the LARGER half of a short render — had none, and
  that is the whole reason it went untuned this long. The stage line
  (`prepare · text encode · denoise · video vae · audio vae`) is what
  showed it: at 2 steps the denoiser is 19.2 s of 68.9 and the two VAEs
  are 47.1.

### Fixed
- **The qkv split kernel never ran — for anyone.** (Swept afterwards:
  of the 92 command encoders in the wgpu backend this was the only one
  that was never consumed — every other is either finished in place or
  handed to `readback`/`submit`, which finish it.) Its command encoder
  was created, filled with the dispatch, and dropped; only the qk-norm
  encoder that follows reached the queue. q and k hid it, because
  qk-norm reads the packed panel itself and rewrites both planes. Only
  `v` had no second writer, so it held whatever the previous block left
  in the slot.

  The DiT's fused attention has been shipping with that stale `v`. With
  the encoder submitted, the fused path now equals the host chain
  EXACTLY — identical md5, zero differing pixels — where before it did
  not, and it is 15% faster than that chain (57.1 s against 67.2 s).

  It also explains the VAE's all-zero device attention: there `v` was
  never anything but zeros, and P·V of a zero V is zero — which is why
  every layout experiment agreed with every other. With the split
  running, the layout finally matters: 0.61 from the host at this
  decoder's layout against 15.29 at the DiT's.

- **Two GEMMs on one device could compute on each other's operand.**
  The activation, result and staging slots are ONE buffer each per
  context: written under the scratch lock, then read at submit time
  after that lock is released. Two threads in `tp_matmat` would upload
  into the same slot and one would run against the other's data. The
  batch parity test caught it the moment an unrelated edit moved the
  parameter write a few lines later — but the window had been open all
  along, and the parameters were a shared slot too. Parameters are now
  built per call, and a per-device gate holds the whole GEMM (upload,
  encode, submit, readback). The scratch lock could not do that job:
  `readback` takes it itself and std mutexes do not re-enter. Verified
  four consecutive clean runs against one failure in three before.

- **A seeded render is reproducible again.** It was not: three runs of
  one binary with one seed produced two different files. While a probe
  class is undecided the arbitration ALTERNATES arms on real user data
  (`flip % 2`), and whether it ever decides depends on how many samples
  the cold-discard throws away — so which ops ran on which arm, and the
  frames that came out, turned on a race. `animate` now pins the arms
  (an explicit `CMF_GPU_PROBE` still wins). Measured cost: none —
  57.4 s and 57.8 s against 57.5 s with probing.

  This also invalidated every md5 comparison made against a render from
  a previous binary: the 6.7e-4 and 7.8e-4 "deltas" attributed to two
  optimizations today were this race, not the changes, both of which are
  arithmetic-for-arithmetic identical.

- **The output projection joins the resident chain: a DiT step is 29%
  faster (11.23 s → 7.92 s), a full render 143.2 s → 116.4 s at 8 steps.**
  With qkv, qk-norm, RoPE and attention already on the card, the output
  projection was the last thing pulling a panel home — and a readback is
  never just its own bytes, it drains the queue, so the card idled once
  per block waiting for the host to take delivery. `dit_qkv_attn_out`
  now runs qkv → attention → projection with nothing crossing the bus;
  only the projection's own result (n×hidden) comes home.

  Two guards had to learn about a resident operand, and both refused
  silently until instrumented: `dit_attention_inner` size-checks a host
  slice that keep-mode does not have, and `tp_matmat_impl` rejects an
  empty `xs`. The second one refused AFTER attention had already run, so
  the caller redid the whole chain — the fused arm measured 3 s SLOWER
  than the one it replaced until that was found. Refuse at the door or
  not at all.

  The activation scale is now computed by the card (`act_absmax` over
  the resident panel) because the host never sees the numbers; without
  a scale the f16 operands overflow, which is how this kernel first
  produced NaN. When that reduction is unavailable the scalar arm runs
  instead — it reads f32 and cannot overflow. Frames: max 6/255 on
  0.26% of pixels, rel rms 7.8e-4, an order below the parity gate; the
  difference is f16 rounding around a scale computed in a different
  place, not a different result. `CMF_MMH3_FUSEOUT=0` restores the
  previous chain.

  Measured in both orders (cold-first and warm-first) after a first
  attempt compared a cold run against a warm one and read the probe's
  cold arbitration as a frame difference.
- **The DiT profiler stops lying by 59%.** The fused attention path
  never stamped its slots, so a step the card spent 13.4 s in reported
  as 5.5 s and named the FFN as 92% of the work. It is 38%. Every early
  return now stamps the same slots the long path does.
- **The DiT's qkv panel stops crossing the bus: 716.6 s → 98.1 s (7.3×).**
  Three pieces had to land in order. qk-norm and RoPE became a device
  kernel (one workgroup per token-head for the reduction; q and k are
  two dispatches of the same kernel, differing only in output plane,
  weights and offset — WGSL cannot take a storage binding as a
  parameter, which is what sank the first draft). Then the FFN half of
  a block became its own function, so the attention half can return
  early. Then the projection writes into a device buffer that the split
  reads in place. 160 MB down and the same back up, per block, per
  step — gone. Frames bit-identical at 1, 2 and 4 steps.
  `CMF_MMH3_QKNORM=cpu` / `CMF_MMH3_FUSEQKV=0` restore the host path.

### Added
- **`CMF_DIT_ATTN_PROF=1` splits the attention phase into its three
  walls, and it named the culprit in one run**: QK 1.65 s, softmax
  0.97 s, **PV 4.76 s** per step at 512×288. PV is 3× QK at identical
  FLOPs, so it is not arithmetic — its right operand `v` is stored
  [n][hd] and the GEMM reads it down columns. The fix is n·hd of
  transposing against n²·hd of work.
- **PV now rides the matrix units too, and it is the default.** Its
  operand is transposed first (`dit_v_transpose`, n·hd of copying
  against n²·hd of work), which turns PV into the same NT product QK
  already was. Two traps on the way, both recorded: an auto bind-group
  layout is built PER ENTRY POINT and renumbers, so the transpose needed
  its own module; and the NT form took its reduction width as
  `cols4 * 4`, which truncated PV's k of 1859 to 1856 and dropped three
  columns of every score row (frames 59% off) — the spare uniform word
  now carries the true k. Measured: **PV 4.76 → 2.91 s** a step, frames
  within 0.1% of the scalar path, full render **111.0 → 106.9 s**.
  `CMF_DIT_ATTN_COOP=0` / `CMF_DIT_PV_COOP=0` opt out.

### Added
- **The qkv split moved to the device, and it was the attention
  bottleneck all along.** Timing the phase's halves separately showed
  4.4 s of a 7.3 s attention phase was the HOST building head-major
  q/k/v out of the interleaved panel — more than the device work it fed,
  and the reason last round's tensor-core QK (correct, and worth
  nothing) optimized the wrong half. `dit_qkv_split` sends the panel up
  in one piece and scatters it on the card. Measured at render size:
  repack **4.4 → 1.5 s**, full render **130.0 → 111.8 s**, frames
  **bit-identical** (delta 0.000). `CMF_MMH3_ATTN=repack` forces the
  host form. Against where this started, a render is now 716.6 →
  **111.8 s (6.4×)**.

### Fixed
- **A rejected shader had silently disabled the dequantize-once path.**
  The device-side activation scale added a `pmm_s` binding to the f16
  cooperative GEMM but declared it in the wrong source, so wgpu rejected
  the module — with a warning nobody was reading — and every call fell
  back to the in-kernel unpacker for several commits. Declaration fixed;
  more usefully, the parity test now ASSERTS instead of skipping when a
  device that advertises cooperative matrices has no f16 pipeline, which
  is exactly the shape this bug had. A skipped test is not a passing one.
- **And the binding it declared then failed to bind.** With the shader
  compiling again, every dispatch hit "4 bindings against a layout of
  5": the code decided whether to add the scale entry by comparing
  pipeline ADDRESSES, and the handle passed in is not the object held
  in the context. wgpu 30 exposes no identity on either handle, so the
  caller now says so directly — it passes a scale buffer exactly when
  the f16 twin is the pipeline. Render restored end to end: 130.0 s,
  frames within 2.6% of the reference.

### Fixed
- **A cold call now takes the device arm while the probe is deciding.**
  Every GPU sample from a cold weight is discarded (the upload is not
  steady state), and in a diffusion stack every layer is touched once
  per step — so on step 1 the GPU arm never accumulates and the class
  keeps alternating. With exactly two arbitrated GEMMs per block and a
  shared alternation counter, one projection drew the CPU arm for the
  whole first step. Handing it to the host bought nothing: the upload
  was needed for step 2 regardless. MiniMax DiT, first step: `out`
  **9.8 s → 3.0 s**, whole step **27.5 s → 18.9 s**; full render
  136.4 s → **127.8 s**, frames unchanged. LLM decode/prefill unmoved
  (W2 122.6/155.7, nanbeige 81.2/58.7).

### Added
- **The video FFN runs end to end on the device — a render is now
  716.6 s → 137.4 s (5.2×).** MiniMax's DiT and the 3D VAE both use a
  SwiGLU whose fc1 emits gate and up PACKED in one row, so neither could
  reach the existing fused path; each block shipped its intermediate
  panel across the bus twice (at render size ~660 MB down and ~330 MB
  back up, per block, per step). `q4tp_ffn_packed` keeps fc1 → SwiGLU →
  fc2 in device buffers: one upload, one readback. DiT step at 256×160:
  **16.0 s → 6.4 s**; full render **251.9 s → 136.4 s**, frames within
  2.6% of the host reference — and 716.6 s → 136.4 s (**5.3×**) against
  where the host path started. `CMF_MMH3_FFN=cpu` / `CMF_VAE3D_FFN=cpu`
  force the host chain.

### Added (measured neutral, kept behind a flag)
- **`CMF_FFN_FC2_COOP=1`** puts the fused FFN's second GEMM on the
  matrix units, with the activation scale computed ON the device
  (`act_absmax` reduces max|x| of a panel the host never sees, and the
  cooperative kernel reads its scale from that buffer instead of a
  uniform). Correct — frames match the default path exactly — but a
  wash: 139.8 s against 137.4 s. The suspected cause — a single
  workgroup walking 330 MB — was then removed (a two-stage reduction:
  512 workgroups of partials, then a fold) and it made no difference
  either: 139.6 s, frames bit-identical. So the cost is the SECOND plane
  unpack, 77 M elements per call, and the scalar arm stays the default
  on evidence rather than on suspicion.

### Fixed
- **`.min(MAX_WG)` on a 1-D dispatch is silent corruption, not a
  guard.** wgpu caps each grid dimension at 65 535; clamping x means the
  tail of the data keeps whatever the buffer held. It bit twice today —
  the q4tp plane dequantized a fifth of its weights, and the SwiGLU left
  most activations untouched (frames 92% smaller, i.e. nearly blank, at
  512×288 while 256×160 looked perfect). Both now dispatch 2-D and index
  `gid.y·(65535·256) + gid.x`.
- **A fused chain must carry the activation scale to EVERY cooperative
  GEMM in it.** The second GEMM of the packed FFN read its input from a
  device panel the host never sees, so no scale could be computed for it
  and its f16 operands overflowed. It runs the scalar arm — which reads
  f32 directly — until a device-side max reduction can feed the scale.

### Added
- **A real gate under the tensor-core GEMM.** The neighbouring coop test
  only PRINTED its worst relative error, so the f16 operands, the
  activation scale and the unpacked plane could all drift unwatched.
  `wgpu_q4tp_mm_coop_matches_scalar` now runs both arms over the same
  weights with activations spanning ±3000 — the range that used to
  overflow f16 — and asserts they agree: measured 3.19e-4 relative rms
  on an RTX 5090, threshold 1e-2. It skips cleanly on machines without
  a cooperative-matrix device.
- **Kernel-level number for the dequantize-once work**: the same q4tp
  GEMM (9216×2304, n=2085) runs **25.0 → 51.9 TFLOP/s** with the tensor
  cores, measured by `wgpu_q4tp_mm_throughput` on both arms.

## [0.5.67] - 2026-08-11

### Added
- **The tensor cores stop waiting on a nibble unpacker: q4tp GEMM
  dequantizes ONCE per call.** The cooperative-matrix kernel unpacked
  4-bit weights inside its inner loop — about as many scalar ops per
  weight tile as the matrix units spend MACs on it, repeated for every
  64-row tile of activations, so the units idled through a
  dequantizer. Now a separate pass unpacks the plane into f16 in a
  reused scratch buffer and a pure f16 GEMM runs over it. Measured on
  an RTX 5090 (MiniMax DiT step): **22.1 s → 14.7 s**, fc1 8.3 → 4.3,
  qkv 4.9 → 2.1. Caching planes per tensor was tried first and is the
  wrong idea — this model would want 38 GB of them.
- **`cortiq animate` runs the tensor cores by default now.** The hold
  that pinned it to the scalar arm is lifted: the kernel carries an
  activation scale, dequantizes once, and the engine's parity probe
  validates that exact path on the file's own weights before a frame is
  drawn. `CMF_COOP=0` still forces the scalar arm.
- **The f16 operands carry an activation scale.** DiT activations run
  past f16's 65504 and that overflow was the NaN this kernel was
  benched for; the host now brings max|x| to ~1000 and the store
  multiplies it back (f16's relative precision is scale-free, so
  nothing is lost). Parity probe on the real weights: 4.65e-3 relative
  rms, the same as the scalar arm.
- **`--peer-split` now moves the boundary of the in-process split too**
  (`run/bench --gpus 2 --peer-split K`), not just the network one —
  the help had promised it for both.
- **The whole video pipeline, end to end: 716.6 s → 251.9 s (2.8×) on
  one RTX 5090.** Denoise step 105 s (host) → 37.6 s, video VAE 201 s →
  91 s, and the frames land within 0.1% of the previous render's — the
  attention move is not a quality trade.
- **MiniMax-H3 attention moved to the device — 41.5% of a denoise step
  became 16.6%.** The kernels were already there (`dit_qk` →
  `dit_softmax` → `dit_pv`, scores staying in device buffers) and
  Lumina's DiT already rode them; MiniMax kept its own host loop, which
  materialized an n×n score plane — 144 MB at render size — and walked
  it across the bus twice per head. Now it repacks q/k/v head-major and
  calls the same path. Measured (512×288, RTX 5090, CMF_MMH3_PROF):
  attention **33.3 s → 8.5 s**, whole DiT step **80.3 s → 51.4 s**.
  `CMF_MMH3_ATTN=cpu` forces the host loop back.
- **The local layer split runs IN-PROCESS now — and it is finally
  free.** `run/bench --gpus N` splits the stack across cards inside one
  process: segment i executes pinned to card i, and the only thing
  crossing a boundary is a hidden vector that never leaves the address
  space. No second process, no socket, no serialization, no dir_hash
  handshake. Measured on 2×RTX 5090 (honest bench, steady decode):
  nanbeige 4.2 **80.9 → 82.4 tok/s (1.02×)**, W2 34.7B **115.4 → 115.7
  (1.00×)** — where the TCP split cost 0.77–0.85×. Output stays
  byte-identical to the single-card run on both. `--peer` remains the
  answer for a model bigger than one HOST.
- **Per-token confidence is computed when it will be shown, not always.**
  It is a softmax over the whole vocabulary (151936 rows on this model)
  on every token; the OpenAI surface never returns it and `run` only
  shows it under `--confidence`/`--trace`. Serving one request went
  109.2 → 114.0 tok/s, and four concurrent 185 → 222.9.
- **`CMF_SLOTS_PER_GPU`: slots per card, default 1 — because the
  measurement said so.** The frame profiler (`CMF_GPU_TS=1`) shows a
  decode dispatch leaves an RTX 5090 mostly idle — 30-70 µs of work per
  layer where the card wants thousands of workgroups — so a second slot
  per card looks like free throughput. It is not: four concurrent
  requests over four slots ran 185 tok/s against 210 over two. They
  contend for the queue and the CPU pool rather than interleaving. The
  knob ships for hardware that disagrees; the default does not guess.
- **`serve --gpus N` picks the right mode by itself.** Replicas need the
  model to fit one card; when it does not, the honest answer is the
  layer split, and the server now says which mode it took and why
  (weights vs the card's measured budget) instead of refusing or
  thrashing N copies.
- **`cortiq serve --gpus N`: N GPU replicas in ONE process, and the
  multi-GPU mode that actually scales.** Each slot holds the whole
  model on its own card and serves whole requests, so N requests decode
  at once. Measured on 2×RTX 5090 (W2 34.7B, 200-token completions):
  one request 115.3 tok/s, two concurrent **218.5 tok/s aggregate
  (1.9×)**, both cards resident at 14.4 GB and busy. Refuses loudly
  when asked for more replicas than there are adapters, or together
  with --peer (replicas and layer split are different answers to
  different problems: throughput vs capacity).
- **The engine addresses GPUs by device, not by process.** wgpu
  contexts are now a registry keyed by adapter index — and since weight
  buffers, KV mirrors and scratch live INSIDE a context, per-device
  contexts give per-device caches for free. A thread-local pin says
  which card the current thread talks to (`gpu::set_current_device` /
  `with_device`), the worker pool carries that pin into its threads
  (a dispatch begun on card 1 no longer finishes on card 0), and the
  server re-pins inside its blocking task — without that last piece two
  "replicas" quietly shared card 0 and measured exactly one card's
  throughput.

### Fixed
- **Prefill was 15× slower than it had to be: the CPU pair walk was
  eating the GPU graph's positions.** `forward_ids` — the path `bench`
  times as "prefill" and `ppl` scores through — used neither of
  generation's two routing guards. It took the batched CPU prefill on
  models whose recurrent state is GPU-resident (a correctness hazard:
  decode then reads buffers the prefill never wrote), and then let the
  CPU pair walk consume every remaining position, 89 ms of host forward
  where the resident token graph needs 7 ms. Both guards now live in
  one predicate used by both entry points. W2 34.7B on an RTX 5090,
  ctx 512: prefill **8.7 → 137.4 tok/s**, decode unchanged at ~105.
  Attention-only models keep the chunked CPU prefill they measured
  faster on (nanbeige 101.6, bonsai-8b 51.6 — unchanged).
- **The same fix on the split's span prefill made capacity mode FREE.**
  `prefill_span_ids`/`prefill_span_hidden` took the batched CPU span on
  models whose state is device-resident, so both sides of a two-GPU
  split paid host prefill and desynced their device state. With the
  predicate applied there too, W2 on 2×RTX 5090: split decode
  **100.6 → 119.96 tok/s — dead level with a single card's 119.8** (was
  0.85×), and TTFT **4569 → 268 ms**. Split output stays byte-identical
  to the single-GPU run.

### Added
- **`cortiq animate` decides host-vs-GPU by a parity probe, not a
  hardcoded verdict.** The wgpu wide-GEMM arm was measured wrong on one
  driver stack (RTX PRO 6000: step-1 rms off, step-2 NaN) and byte-
  healthy on another (2×RTX 5090: the plain f32 arm within 3.5% of the
  host render — legal accumulation drift; the coop arm stays off for
  animate, its f16-operand overflow at packed-sequence scale is
  bisected and unfixed). So
  the pipeline now probes ITS OWN first qkv weight at DiT-scale
  activations (±2000 mixed with ±2) against the host path and takes
  the device only under 1e-2 relative rms — the measured failure was
  ~24%, honest drift ~1e-5, a decade of margin each side.
  CMF_MMH3_GPU=1/0 still forces. On the 5090 the device render cuts a
  denoise step from 105 s to ~60 s with attention STILL on the host —
  the device-resident DiT block is the recorded next lever.
- **An honest multi-GPU benchmark: `cortiq bench --gpus 2` (also
  --peer/--peer-split/--net-dtype).** One untimed warmup generation
  (shader compile, weight upload, cold prefill land there), then three
  measured repeats of ≥256 tokens, median steady decode from
  inter-token stamps, TTFT, cold-prefill line, wire share. The contract
  has teeth: a run where the local segment refused the token graph or
  where weights re-uploaded inside the steady window EXITS NON-ZERO —
  a CPU number can no longer wear a GPU label. Engine grew the
  counters that enforce it (GRAPH_TOK_OK/MISS, gpu::upload_bytes()).
  First honest numbers (W2 34.7B, 2×RTX 5090): single 119.8 tok/s,
  split 101.4 — capacity mode costs 15%, not the 2-10× the
  window-tainted `run` numbers suggested.

### Fixed
- **`--gpus` device pinning could put both processes on one card.** An
  externally set CMF_GPU_ADAPTER was inherited by the worker verbatim;
  now the coordinator keeps its pin and the worker takes a DIFFERENT
  index, both logged. `--peer-split` no longer requires `--peer` (it
  works with --gpus); `--gpus 0/1` is a loud error instead of a silent
  single-GPU run.

- **A span ending ON a loop boundary dropped the boundary norm (wgpu
  graph).** The executor fuses each layer's residual with the NEXT
  layer's input norm, and the last layer of a span took the plain-
  residual branch without consulting `loop_norm_at` — so a network/
  multi-GPU split cut exactly at a Looped-Transformer iteration edge
  (nanbeige's default half: 22 of 44 virtual layers) handed the peer a
  raw, un-normed hidden. The tail then spoke template noise ("М user").
  The builder always promised the boundary norm stays with the span
  ("keeps its boundary norm even when it is the span's own last
  layer"); the executor now honours it: residual + final_norm before
  readback. Found on 2×RTX 5090, reproduced on wgpu-Metal, fixed with
  the split producing the CPU reference's wording.

### Added
- **Local multi-GPU in one flag: `cortiq run model.cmf --gpus 2`.** The
  layer stack splits across two cards via the proven `--peer` path — a
  worker process is spawned on 127.0.0.1 pinned to the second adapter,
  handshakes by dir_hash, and is killed when the run ends (guard on
  drop, no zombie model-sized processes). The wire is loopback, whose
  cost the Thunderbolt-stand numbers already showed is amortised by the
  two processes overlapping their submit bubbles. Exactly two cards in
  v1: the coordinator speaks to ONE worker; N-card chaining is the
  recorded next step, and pretending otherwise would run N−2 cards idle.
- **`CMF_GPU_ADAPTER` pins the wgpu card** — an index into the
  `cortiq gpu` listing (now numbered) or a case-insensitive name
  substring. Without the pin every process on a host gets the same
  "best" adapter, which is precisely wrong for a two-GPU split. Unknown
  values fail loudly with the adapter count instead of silently taking
  the default card.

## [0.5.66] - 2026-08-10

### Added
- **Metal-MoE in the shared command buffer.** MoE layers now live inside
  the whole-token Metal graph: a device-side `moe_topk_select` kernel
  (softmax router, top-k with lower-index tie-break, norm/scale weight
  semantics, gated shared expert — unit oracle against `moe_route`
  including a deliberate bit-equal tie) fills the weight vector and the
  jobs base tables, so routing never leaves the GPU and the per-layer
  commit+wait round trip is gone. Layer types carry `MetalFfn::{Dense,
  Moe}`; `encode_post_moe_ffn` chains addnorm → f32 router → select →
  gate/up jobs (q4tp or the mixed q2tp profile) → fused SiLU → down
  jobs → weighted reduce → residual in ONE encoder. The plan builder
  maps softmax-router MoE with a gated shared expert and refuses
  sigmoid/bias/τ routers, masks, per-expert scales, router-input norm
  and non-SiLU experts to the CPU path unchanged.

### Changed
- **Device-attend policy is decided after the plan scan.** The hd>128
  default-off was measured on dense models; a MoE plan inverts it —
  every CPU-attend sandwich costs a commit+wait. W2 q2tp-MoE 34.7B on
  M4 (steady decode): sandwiched graph 14.7 tok/s, device-attend graph
  **24.8–27.1 tok/s**, pure CPU 18.8 — the graph now beats CPU on MoE,
  which was the point of the spec. Dense models keep the measured
  hd≤128 default; `CMF_GPU_ATTEND=0/off/force/256` still override.
  Parity: with the CPU-attend sandwich the graph's texts match the
  exact-CPU reference 48/48 with confidence drift 0.098 — inside the
  CPU's own i8↔exact envelope (0.11); device-attend drift is the
  pre-existing lever's class, not the MoE branch's.
- **Known limit, measured:** the 17.8 GB 35B-A3B q4tp file exceeds this
  M4's Metal `maxBufferLength` (13.6 GB), so NO Metal weight path (per
  op or graph) can run it single-device; the 12.9 GB W2 fits. Follow-up
  recorded: window the no-copy file buffer to the layer span (the same
  windowing the network split wants).

### Fixed
- **Streaming swallowed short no-think replies whole.** With
  `enable_thinking=false` the chat template prefills an EMPTY think
  block, so the reply never emits `</think>` — and the SSE think-filter
  buffered forever waiting for one; any answer under its 100-char
  escape hatch shipped zero content chunks (usage and finish arrived,
  the words did not). The filter buffer is now shared with the
  post-generation path and flushed by the filter's own rules: a buffer
  that never opened `<think>` IS the answer, a closed block ships its
  tail, an unterminated block stays private. Found while validating
  `serve --peer` streaming; applies to every serve, split or not.

### Added
- **Network pipeline-split (v1): a second machine's compute joins a
  generation** — `cortiq worker model.cmf --listen IP:9911` holds a layer
  span of the model; `cortiq run … --peer IP:9911 [--peer-split N]` runs
  layers `[0..N)` + embed/head/sampler locally and ships one boundary
  hidden per token (prefill batches positions per frame, one round trip
  per chunk). New crate `cortiq-net`: length-prefixed bincode frames,
  wire version checked at handshake, worker as a LIBRARY entry
  (`worker_serve`) so app-packaged platforms (iOS) can host one. The
  worker proves it holds the same model by `dir_hash` — a mismatch is
  refused with both hashes named; beyond loopback `--token` is required.
  The `.cmf` container is untouched: the split is a property of the run,
  never of the file. Engine side: `forward_layers_upto` generalized to a
  span `[from..=upto]` (delegation, zero behavior change at `from=0`),
  pub building blocks `embed_id` / `forward_span` / `logits_from_hidden`
  / `sample_next` / `reset_session`, and `split_supported()` refusing
  the un-cuttable stacks (DSV4, Gemma-3n, O(1) attention) loudly.
  Measured (bonsai-1.7b-q1, greedy, 48 tok, byte-identical output in
  EVERY config): loopback split 82.5 vs 83.1 tok/s single-process; over
  a real Thunderbolt bridge to an M1 worker — 34.5 tok/s at half the
  stack remote (15.96 ms/token remote+wire), 44.1 tok/s at one layer
  remote. A split of a model that already fits locally onto a slower
  peer is a net LOSS, as the roadmap predicts — pipeline split buys
  capacity, not single-stream speed. And the capacity claim is now
  MEASURED at scale: Qwen3.6-27B q4tp (13.3 GB, 64 layers) on a
  24 GB + 16 GB Mac pair answers correctly at ~1.3–1.6 tok/s warm
  (split 40, CPU worker) where the 24 GB machine alone thrashes at
  0.4–0.9 tok/s and the 16 GB one cannot run it at all. Two pinned
  operational facts: a memory-tight worker must run `CMF_GPU=0`
  (Metal's buffer footprint on top of a near-full span collapses it —
  11 s/token at 6.4 GB span), and the M1's practical resident span
  ceiling is ~4.8 GB regardless of nominal free RAM — plan spans to
  the measured ceiling, not the spec sheet.
- **Wire v2: the protocol stopped costing more than the wire.** v1 shipped
  a frame as TWO write syscalls — under TCP_NODELAY the 4-byte length
  prefix went out as its own segment, four packets per round trip. v2:
  one buffer, one write; per-token frames (Step/Hidden/Prefill) are raw
  little-endian instead of bincode; float payloads reuse scratch (the
  hot path does not allocate); optional f16 payload negotiated
  EXPLICITLY in Assign (`run --net-dtype f16`, default stays bit-exact
  f32); a bounded busy-poll before blocking reads (`CMF_NET_SPIN` µs,
  default 3000, 0 disables) — the wakeup from a cold blocking read on a
  power-managed core costs more than the Thunderbolt wire, and the
  no-spin A/B drops 77.7 → 50.8 tok/s at the same RTT. Measured on the
  same stand, same prompt, output identical in every config INCLUDING
  f16: Thunderbolt split-14 34.5 → 53.6 tok/s (+55%; the last chunk
  from `CMF_GPU=0` on the worker — per-op Metal submits on a partial
  stack lose to the NEON q1 path on M1, 13.0 vs 9.0 ms for 14 layers —
  the honest fix is the per-segment graph, roadmap Phase 2), split-27
  44.1 → 77.7 tok/s (+76%), wire cost per token 4.33 → 3.24 ms;
  loopback split-14 82.5 → 99.8 tok/s — ABOVE the 83.1 single-process
  baseline (two processes overlap their submit/readback bubbles).
- **Wire v3: pipelined prefill.** Prefill frames are fire-and-forget and
  a `Sync` barrier fetches the last boundary hidden — the coordinator
  computes chunk k+1 while the worker chews chunk k (prefill wall ≈ max
  of the sides, not their sum); decode round-trip stats no longer mix
  prefill in. Validated on the LOOPED Nanbeige-4.2 (22 phys × 2 loops =
  44 virtual layers): split at the loop boundary, mid-loop-1 and
  mid-loop-2 all match the single-process output token-for-token —
  bit-exact when both sides run the same device kind (CPU⇔CPU); a
  mixed CPU/Metal split diverges within normal GPU-vs-CPU numerics,
  same as any `CMF_GPU` toggle (ppl's CPU-reference rule applies).
  Worker device recipe is PER-QUANT on the M1: q1 runs faster on NEON
  (`CMF_GPU=0`, 9.0 vs 13.0 ms), q4t runs faster on Metal (24.9 vs
  37.9 ms per token for its span). And the honest headline: a 4.17B
  that FITS locally decodes 16 tok/s local vs 6.1 tok/s best-split to
  a 2× slower peer — pipeline split buys capacity, not single-stream
  speed, exactly as the roadmap says.
- **Batched span prefill.** `prefill_batch_masked` generalized to a layer
  span `[from..upto)` over ids OR ready boundary hiddens (pure
  delegation at full range — local behavior bit-identical, baselines
  re-verified); the macOS chunk graph takes a hard cap so a device run
  never crosses the split boundary. Both split sides now prefill through
  the same layer-major GEMM/graph machinery as a local run: Nanbeige
  42-position prefill on the stand 2.3 s → 0.47 s, 138 positions →
  1.07 s (~5× vs the per-position walk), best-split decode 6.1 →
  11.1 tok/s. Found and pinned along the way: PREFILL PANEL WIDTH IS
  PART OF THE GENERATION — a different `CMF_PREFILL_CHUNK` reorders
  GEMM accumulation and can legitimately flip a greedy argmax (measured
  on the same CPU with chunk 64 vs 512). `pipeline::prefill_chunk()` is
  now pub and the network split chunks EXACTLY like the local path, so
  a split run reproduces the local generation bit-for-bit when both
  sides run the same device kind.
- **Cross-turn KV reuse over the wire.** `generate_split` mirrors
  `generate_from_ids`: when a chat turn strictly EXTENDS the forwarded
  history, only the tail is prefilled and the worker's KV rides along
  untouched (no Reset frame) — turn latency stays proportional to the
  new text, not the session. `CMF_KV_REUSE=0` disables, a cancelled
  prefill poisons the history, and the net line now reports it
  honestly: `prefill 1224 ms (37 of 197 pos, 160 reused)` — measured
  on the stand, a full 197-position re-prefill would have cost ~3.5 s.
  Same trigger as local reuse: the re-rendered history must retokenize
  to the exact forwarded ids — a reply ending in a truncated multibyte
  sequence blocks it (observed on Nanbeige's byte-token tails).
  Pinned, not yet chased: a short TAIL prefill runs at ~2× the
  per-position cost of a long fresh one (small-batch attend arms below
  their GEMM thresholds + deeper KV) — a constant factor the linear
  history saving dwarfs; belongs to the per-segment-graph phase.
- **Layer-skip speculation measured DEAD on present models** — recorded
  so nobody builds it. New tool `spec-probe` (cortiq-net bin):
  teacher-forced acceptance of argmax(final-norm + lm_head over the
  hidden after L layers) against the full model's own greedy token.
  Nanbeige-4.2 (looped, 44 virtual): 0% at every depth except exactly
  the loop-1 boundary (9.4% at layer 22) — mid-loop hiddens live in a
  different representation space than the head reads. Bonsai (plain
  qwen3, 28L): ≤1.6% until layer 23, and only 32.8% at 82% depth,
  where a draft saves nothing. Network speculative decode therefore
  needs an MTP-carrying arch or a companion draft model — not an
  early-exit head. Ten minutes of measurement, days of machinery not
  built.
- **First MoE over the wire.** Qwen3.6-35B-A3B q4tp (18.7 GB) across
  the Thunderbolt pair: split 20/20, f16, CPU worker — 12.2–12.4 tok/s
  warm, remote 32 ms/token, byte-identical to the local CPU run. That
  MATCHES the box's own best (11.6–12.1 tok/s local CPU) while halving
  each side's hot set — MoE is the split's natural cargo: per-token
  remote compute is the routed experts only, so the wire's fixed cost
  stops dominating. Same file's local numbers double as the honest
  llama.cpp comparison base for the "20 tok/s" claim.
- **Model open no longer blocks on a whole-file readahead.** `open`
  issued one `madvise(WillNeed)` over the entire mapping; macOS runs
  that SYNCHRONOUSLY, so a 12.9 GB MoE file held open() for ~6.5 s
  while prefetching experts a routed decode never touches. The advise
  is now capped at 4 GiB: dense small/mid files keep the readahead
  (every weight gets touched anyway), big files — the MoE class above
  all — rely on demand paging. `CMF_MMAP_ADVISE=1` forces the old
  blanket advise, `=0` still disables. Measured: W2 open 6.5 s →
  0.49 s cold / 0.01 s warm, `run -n 2` 7.6 → 3.4 s, chat turns
  4.0/5.0 → 4.8/5.5 tok/s; nanbeige (2.2 GB, under the cap) keeps its
  readahead and its 15-16 tok/s.
- **MoE prefill: parallelism inverted over experts.** The batched
  prefill already grouped positions by expert, but each tiny panel
  (a few positions of a 512-inter expert) went through `dense_ffn_batch`
  with the POOL — thousands of barrier-priced dispatches per chunk.
  Workers now take WHOLE experts (serial math inside, zero inner
  barriers), results land in per-expert panels, and one deterministic
  scatter in expert order reproduces the serial accumulation exactly;
  small batches keep the old path. W2 sustained decode+prefill rose
  8.1–10.1 tok/s at n=64 (from 7.7–7.9), chat turns 4.0/5.0/3.1
  (from 3.5/4.7/2.9), output byte-identical. Engine suite 152/152.
- **Metal grew its 2-bit MoE kernel** — the gap behind "GPU no faster
  than CPU on the W2": the experts (the bulk of a 2-bit MoE's compute)
  never reached Metal at all. New MSL `q2tp_matvec_jobs` (twin of the
  q4tp jobs kernel: same ladder planes and 5-bit rung codes; 8-byte
  weight chunks where a uint carries SIXTEEN 2-bit fields, and rung 0
  of the ladder is an EXACT ZERO so pruned groups stay silent), the
  jobs pipeline flips only stage 1 (gate/up) — silu, the q4tp down and
  the weighted sum are dtype-blind. The mixed trio now flows end to
  end: `MoeJob.gu_q2`, a Q2TiledP arm in `moe_parts`, trio validation
  demanding a plain q4tp down under 2-bit gate/up, and an honest
  refusal in the wgpu per-op moe_block (its 2-bit lanes live in the
  graphs). Measured on the M4: the CPU still wins (5.9 vs 2.8 tok/s
  forced-GPU — 30 synchronous per-layer submits) and the Batch/Ffn
  probes keep it, exactly as designed; the kernel is for GPU-strong
  devices, and folding the MoE block into the token command buffer is
  the recorded follow-up, together with a device-vs-dequant unit
  oracle for strict bit-level kernel verification.
- **q2tp CPU decode: the scalar holdout joined the i8 family.**
  `dot_q2tp_row_i8` — the half-integer grid (c − 1.5) becomes exact
  integer math through group sums, NEON unpacks the four 2-bit fields
  by shift+mask against a vld4-deinterleaved activation vector
  (widening MACs, exact i32); the a8w8 branch landed in `q2tp_matvec`,
  the fused `matvec_silu_mul` arm covers 2-bit gate/up pairs, and
  `moe_gate_up_many` accepts the q2tp expert profile (coverage gap #12
  for this class) — the per-expert pool-barrier storm of a 2-bit MoE
  collapses into two dispatches per layer. Grid-exact unit test pins
  i8 == exact scalar; W2 output byte-identical. Profile after: the
  2-bit dot fell from 58% of decode compute to a co-equal share with
  the q4tp ladder decode; measured sustained W2 decode on the M4 rose
  to 7.7–7.9 tok/s at n=64 (3 runs), with per-turn arithmetic putting
  steady decode near ~15-20 tok/s and the remaining wall in PREFILL —
  the MoE prefill still walks experts per position, that is the next
  slice, together with the promised Metal q2tp expert kernel (MSL twin
  of `q4tp_matvec`, same ladder planes, 2-bit unpack) + the mixed-trio
  `MoeJob` so Metal finally accelerates 2-bit MoE.
- **Coverage gap #6 CLOSED: the q2tp-MoE mixed profile reaches the wgpu
  batch/prefill graph** — validated against a real parity oracle
  (Qwen3.6-35B-A3B-Escha-W2, 34.7B, 2-bit experts): the builder gained
  the token graph's q2tp ladder (q4t → q2tp gate/up over q4tp down →
  q4tp, uniform per layer), `gu_q2` now flows through `BFfn::Moe` into
  both executor lanes; the per-position lane dispatches
  `moe_gate_up_q2tp` + the EXACT `moe_down_q4tp` (the DSV4-chain pair),
  the GU uniform stride comes from `expected_nbytes(Q2TiledP)`, and the
  whole-chunk q4tp fast lane now EXCLUDES `gu_q2` explicitly — the
  mixed profile sets `q4tp=true`, so without `!gu_q2` that lane would
  have ground q2tp bytes through the q4tp kernel into silent garbage.
  CPU⇔wgpu long-prompt output is byte-identical, zero batch-graph
  refusals under RUST_LOG, engine suite 151/151, bonsai/nanbeige
  baselines untouched. Deliberately NOT wired: `bt_moe_gate_up_q2tp`
  (whole-chunk 2-bit lane stays a future optimization — the
  per-position lane lives in the same submit) and `moe_down_q2tp_b`
  (a DSpark draft-grade kernel, excluded from the exact path by its
  own contract).
- **Coverage gap #6 (q2tp MoE batch) rediagnosed, wiring deliberately
  NOT done (superseded above the same day).** The batch q2tp kernels (`bt_moe_gate_up_q2tp(_r4)`,
  `moe_down_q2tp_b`) are registered but dispatched NOWHERE: the batch
  executor's whole-chunk lane hardcodes the q4tp pipeline and the
  per-position lane branches on `q4tp` only — q2tp bytes under a q4tp
  kernel would be silent garbage, which is exactly why the builder's
  `gu_q2: false` stays. The wire needs the builder plus BOTH executor
  lanes with their own layouts/strides, and it cannot be validated
  blind: the stand has no MoE checkpoint at all. Prerequisite recorded
  in QUANT_COVERAGE.ru.md — convert an MoE model (Qwen3-30B-A3B also
  settles the llama.cpp comparison), then wire with parity.
- **Coverage gaps #5 and #8-q8 closed.** `gpu_batch_job` grew Q4Tiled /
  Q4TiledP arms — the attention QKV batch can now reach the Metal batch
  kernels the GDN projection path already uses; the existing
  OpClass::Batch probe arbitrates, and on both stand machines it
  honestly keeps the CPU (measured: no regression at 15.3–15.9 and
  8.6–8.7 tok/s) — the route matters where the batch amortizes its
  submit. The dense-FFN fuse grew a Q8Row arm on a new portable
  `q8_row_dot` (SDOT/AVX2 fast arms + an exact scalar oracle, unit test
  pins fast==scalar; a q8 checkpoint bench is pending — none on the
  stand). Q8_2f is excluded from the fuse ON PURPOSE: its column field
  prescales activations per tensor, breaking the shared split_act
  contract. Engine lib suite: 151/151.
- **Coverage gaps #2 and #8 closed** (from QUANT_COVERAGE.ru.md).
  Q4Tiled decode matvec got its missing GPU dispatcher — `gpu::q4t_matvec`
  facade + the probe arm in `QTensor::matvec`, same shape as the q4tp
  twin (Metal enters via the existing kernel; wgpu stays an honest
  refusal until a discrete-GPU q4t model reaches the bench; on M4 the
  probe keeps the CPU head, as it does for q4tp — the route matters
  where the GPU wins). And the q1 dense FFN got its fused
  `matvec_silu_mul` arm — one row pass over both sign streams with
  shared activation group-sums instead of two dispatches + a combine
  loop: the bonsai-recipe M1 worker span dropped 9.03 → 7.5–7.9
  ms/token (−14%), CPU output byte-identical to the reference.
- **Quant-coverage audit: every dtype × every execution path**, written
  down as `docs/QUANT_COVERAGE.ru.md` — 17 dtypes against 10 paths with
  file:line evidence, 13 open "kernel exists, caller filters it out"
  gaps and the honest no-kernel list. Two findings overturned this
  session's own working theory: the Metal block graph is NOT q1-only —
  `proj_abs` already encodes Q1/Q1T/Q4Block/Q4Tiled/Q4TiledP/Q8Row/
  Q8_2f and the graph executes the whole GDN-hybrid 27B (the `q1_*`
  names are historical); and the decode brake on hd=256 archs is the
  device-attend gate, not the kernels — `CMF_GPU_ATTEND=256` cut the
  27B coordinator span 159 → 108 ms/token (−35%) on the stand, taking
  the 24+16 GB pair to ~3.5 tok/s steady decode (from 0.4 at the start
  of the investigation). Fixed along the way: `q1_parts` advertised
  Q2TiledP to a backend with no q2tp kernel, silently truncating the
  block plan at the first q2tp layer; the graph's break reasons now
  print under the existing `CMF_GRAPH_DBG`.
- **q4tp prefill panels reach the Metal GPU.** `dense_ffn_batch` wired
  the fused on-device SwiGLU only for q4_tiled; a q4tp model's prefill
  FFN silently stayed on the CPU. The q4tp twin now rides
  `gpu::q4tp_ffn` — the exact kernel the image DiT has run in
  production. (On the GDN-hybrid 27B the prefill floor is the
  sequential GDN recurrence, so the win there is small; full-attention
  q4tp models get the full panel offload.) Pinned for the next Phase-2
  slice, with the decode floor measured: a GDN layer's q4tp
  projections run on CPU (~4-5 ms/layer incl. the scales_into ladder
  decode) because the Metal token graph's weight extraction is
  q1-only (`q1_parts()` throughout `q1_graph_gpu`), while the
  ProjKind::Q4tp ENCODER already exists — the extension is typed
  weights in GdnGpuLayer/AttnGpuLayer, not new shaders.
- **Per-segment wgpu token graph (roadmap Phase 2, first cut).** The
  whole-token wgpu graph — the discrete-GPU fast path (4090 class:
  76 → 137 tok/s) — generalized from all-or-nothing to a layer span
  `[from..=upto]`: a split coordinator and worker each run their whole
  SEGMENT in one submit per token instead of falling to the per-op
  path. `forward_token_graph` takes a `layer_base` so span and
  full-stack runs address the same per-layer KV/GDN mirrors; lm_head
  folds in only when the span reaches the last layer; looped-model
  boundary norms go span-relative (a span ending mid-stack keeps its
  boundary norm). Span runs skip the graph RACE (its state is global
  and calibrated on full stacks) and engage only where the graph is
  trusted by default. Verified on loopback with `CMF_GPU=wgpu`
  (bonsai): both sides build exactly their segment (`graph L1..L13` /
  `graph L14..L27` under CMF_GRAPH_DEBUG), output byte-identical to
  the full-graph baseline; the default Metal path is untouched
  (`wgpu_graph_default` already requires the wgpu backend). The
  Metal-native q4t decode graph remains the next Phase-2 slice.
- **Skills, task masks and O(1) attention ride the network split**
  (wire v4). `Assign` carries the session spec — skill overlay id,
  task-mask name, O(1) config — and the worker mirrors it over its own
  layers: reloads its pipeline with the same skill (same file, verified
  by dir_hash, so the overlay resolves to identical bytes), resolves
  the mask from ITS catalog and masks the layers IT runs, applies the
  same `O1Cfg` and runs the o1 lifecycle over its span (begin at
  Reset, collect through prefill, seal at the Sync barrier — exactly
  where the local path seals). Unknown skill / unknown task / bad o1
  spec are loud Ack refusals; `--blend`, `--route-dynamic` and
  `--state` stay refused (they desync by construction). Validated with
  a new parity oracle — `mkskill-test` writes a `skill.test` whose
  tensors are byte copies of the layer-0 FFN, so `--skill test` MUST
  equal the backbone: local backbone == local skill == split skill,
  byte-for-byte (CPU⇔CPU), and o1 local == o1 split with the
  approximation active. Measured on the Thunderbolt stand at a
  ~1000-token context: `--o1 all` cuts the worker's per-token cost
  14.44 → 9.73 ms (−33%), the O(1)-vs-O(n) gap growing with context.
- **`serve --peer`: the OpenAI API rides the network split.** Same
  flags as `run --peer` (`--peer-split`, `--net-token`, `--net-dtype`);
  the worker is dialed and verified (dir_hash, geometry, wire version)
  BEFORE the listener starts, so a bad peer fails the whole serve
  loudly. Peer mode forces one slot — one worker holds one KV session —
  and a request carrying a task mask is refused with a clear message
  rather than half-masked. SSE streaming, usage accounting, session
  turnover and the cross-turn KV reuse all flow through unchanged;
  per-generation net stats land in the server log via tracing.
  Speculation,
  task masks, skills and multi-worker plans stay refused-not-degraded —
  they return per MULTI_DEVICE_ROADMAP.ru.md.

## [0.5.65] - 2026-08-10

### Fixed
- **Masked GENERATION on a looped model produced garbage** — the first
  decode with an active per-visit mask ever run. Three layers to it:
  `layer_alive()` defaulted an ABSENT gate to dead, the writer recorded
  gates per physical layer, and the decode loop asks by the VIRTUAL
  index — so the entire second pass was silently skipped as "dead
  layers" (batched scoring never consults gates, which is why every
  scorer said the file was fine). Absent gates now read alive, the
  codec replicates gates to every visit exactly like the FFN rows, and
  the writer records them per visit. Pinned in `loop_masks.rs`.
- **Masked decode rides the same activation-zeroing arm as the batched
  sweep** (b=1) — the per-dtype zoo of sparse decode arms diverged on
  q8_row trained masters; one contract, one implementation. Masked
  generation is coherent at normal decode speed now.
- **The scalar dx arm accepts only matvec-sized grids** (≤2^16
  workgroups without cooperative matrices): it has no probe arbitrating
  it, and on macOS it shadowed the Accelerate BLAS arm below — a
  phase-B dx ground a bake to 12% CPU for an hour.

## [0.5.64] - 2026-08-09

### Added
- **Masked inference is a fast path.** A task mask used to eject
  scoring and generation into a per-position path that dequantized
  three FFN matrices per call (a masked gate ran hours). The mask now
  lands on the ACTIVATIONS between the fused halves — arithmetically
  the pruned network, zero quantized bytes touched — and rides the
  batched sweep: scoring 75 s where it took an hour, generation with an
  active skill mask batched too, the bake gate scores specialists
  masked (the way they serve). Faithfulness proven by a decomposition
  probe (`skillbake::replica_score_file_mask`): runtime masked within
  0.8% of the replica's f32 math on the same written file.
- **The bake's attention forward is one device chain** (tensor-core
  qkv/wo around split+qk-norm+RoPE, causal softmax·V and the output
  gate on device; RoPE from a host-precomputed f64 table). Parity vs
  the host reference 7e-4; Nyström layers and strict-f32 phase A stay
  host by design.

### Fixed
- **Trained FCD masters write as 8-bit rows.** Requantizing freshly
  trained masters to q4 erased the fine co-adaptation with the mask
  (+7.9% held-PPL, enough to turn the mask into a net loss). With
  Q8Row masters the coding specialist's masked runtime gate went from
  +7.7% to **−1.1% vs its backbone** (replica 9.515, runtime 9.633 —
  the requant now costs 1.2%).
- **Matvec-style GPU kernels refuse billion-thread grids.** Phase B's
  dw shapes on a device without cooperative matrices dispatched
  3072×21504 workgroups — minutes per call, a bake that looked hung.
  Grid products past 2^22 go to the CPU outright.
- The Metal context banner logs once, not per operation (a bake left
  47k copies in its log).

## [0.5.63] - 2026-08-09

### Added
- **Standalone skill files: bake once, share the delta.**
  `cortiq skill export <specialist> --base <base> -o x.skill.cmf` cuts
  a baked specialist against its base by the directory's per-tensor
  hashes into a `.cmf` carrying only the changed tensors, the mask
  catalog, and IDENTITY KEYS (`base_dir_hash` — the exact bytes the
  delta was cut against, `base_arch`, `task`, `provenance`).
  `cortiq skill apply <base> <skill> -o out.cmf` verifies the key,
  refuses a stranger base (`--force` overrides), and reproduces the
  specialist byte-equivalently. New feature bit `SKILL_FILE` (6): old
  readers refuse the file loudly; the runtime refuses to RUN one and
  says to apply it. Measured: the Nanbeige graphics specialist
  (2364 MB) travels as a 557 MB skill; applied PPL identical to the
  last digit. Spec §9.1; docs/SKILLS.md.

### Fixed
- **Phase A trains in strict f32 — f16 rounding was mis-selecting
  neurons.** The mask SELECTS by the ordering of tiny gradient values,
  and f16 operand rounding on the tensor-core arms reordered that tail:
  hard-PPL 5.207 vs the reference 4.293 at the SAME 2.56% sparsity,
  while an f32 run retraces the reference to the third decimal. The
  bake's training steps now decline the device arms (forward/eval
  sweeps keep tensor cores — their PPL matches f32 at print
  precision). Verified end-to-end: phase A bottom 4.225@4.40% (ref
  4.223), FCD 3.929 on the replica, runtime gate −1.5% vs backbone.

### Changed
- **The bake's GEMMs run on tensor cores** (`gemm_nt_coop` /
  `gemm_nn_coop`, wgpu cooperative matrices — f16 operands, f32
  accumulator, parity vs CPU reference ~1e-3). The vocabulary head
  (166k rows) reaches the card for the first time; the probe judges
  warm calls only (weight uploads are one-off, not steady state);
  activation/staging buffers are pooled; mapped readbacks above 4 MB
  copy in parallel; the weight cache's content check is sampled.
  Measured on a rented RTX 5090, 3-step phase A: 455 s (CPU fallback)
  → 200 s, GEMM 233 → 44 ms/call, backward 52.5 → 12.8 s — with
  baseline/mask/FCD pinned at 4.187 and the runtime gate at +0.0%
  at every step. Devices without cooperative matrices (Apple via
  wgpu) keep the scalar arm bit-for-bit.
- **The bake runs as device chains** — frozen FFN forward (gate+up →
  silu·mask → down, one submit) and its backward riding per-layer
  planes parked on the card; a finished bake releases its VRAM before
  the runtime gate. The weight cache admits only matrices that RECUR
  (fingerprint probation), so phase B's per-step activation planes can
  no longer grow it past the card — the failure mode that silently
  killed a 90-step phase B at step ~40.

### Fixed
- **A GPU cache hit by host address now proves its bytes.** Both
  backends parked constant vectors (norms, row scales, sinks, bake
  weights) on the card keyed by `(pointer, length)` — but an address is
  not an identity: a reloaded model's mmap lands where the dropped
  one's was, and the streaming replica re-dequantizes evicted layers
  into recycled Vecs. Scoring model B after model A in one process
  served A's norms to B wherever the mappings overlapped — an intact
  specialist file measured PPL in the millions while a fresh process
  measured 5.1. Every pointer-keyed entry now carries a sampled content
  fingerprint (~µs even on a 126 MB matrix) and is refreshed **in
  place** on mismatch, so cached bind groups stay coherent. Found by
  the bake gate the moment it was made fast enough to finish.
- **`skill bake`'s runtime gate scores the specialist bare, and says
  so.** The per-position masked scorer was an hours-long no-op on
  quantized storage (the FFN mask application doesn't reach fused
  quantized kernels yet); the gate now takes the fast batched path and
  prints that masked quality is the replica's mask+FCD figure.

## [0.5.62] - 2026-08-08

### Added
- **Per-visit FFN masks — a Looped Transformer can finally be masked**
  (format feature bit `LOOP_MASKS`). The runtime indexes task masks by
  the VIRTUAL layer, exactly as it indexes KV, but the mask area stored
  one row per physical layer: on a looped model every row past the
  first pass was missing and the sparse path silently zeroed the entire
  second pass's FFN. Rows are now stored per virtual layer
  (pass-major); legacy masks replicate to every pass at decode;
  unlooped files are byte-identical. Measured on Nanbeige 4.2: a shared
  mask closing 24 of 236 544 neurons cost ×32 perplexity; per-visit
  masks close ~21 000 visit-neurons at the denoising bottom for 0.9%,
  and FCD on top lands the specialist BELOW the untouched baseline
  (4.069 vs 4.187 held-out).
- **Tool calling in `cortiq serve`** — the OpenAI protocol end to end:
  `tools`/`tool_choice` in, the FILE's own chat template renders them
  (its `{%- if tools %}` branch had been waiting since the first
  convert), `<tool_call>` blocks parsed out — JSON and Nanbeige's XML
  grammar both — plus the strict bare-JSON fallback small models need,
  streaming with marker holdback and an indexed `tool_calls` delta,
  `finish_reason: "tool_calls"`, nullable `content`, `role: "tool"`
  history. Proven live on converted Qwen3-0.6B and Nanbeige 4.2: call,
  tool-result round trip, stream. Both real templates are test
  fixtures now.
- **`CMF_TASK=off`** starts a mask-carrying file bare — full-speed
  paths, no default task, honest `Sparsity: 0%`.
- **`--calib-chunks`** on `skill bake`: the corpus cap (112 chunks,
  silently truncating in file order) becomes a knob.

### Fixed
- **The bake now works on Looped Transformers.** Three compounding
  defects: the mask init (σ(2.0) per VISIT squares to 0.776 over two
  passes — baseline 4.187 read 278.4 at step 30 with nothing pruned),
  the unnormalised per-visit gradient accumulation (one step meant
  `loops` steps), and `pruned={:.0}%` printing a flat 0% for anything
  under half a percent. Init is solved per loop depth, steps are
  normalised per phase, five closed-form invariants pin all of it.
- **A mask-carrying file no longer pays for masks it is not using**:
  the loader forced whole-model f32 (16.7 GB for a 2.4 GB file, swap on
  a laptop) for ANY mask; f32 is now forced only by actual head
  restrictions. The specialist writer emitted all-zero head rows ("no
  active heads"); `examples/fix_head_masks` repairs written files.
  Measured: 0.2 → 32 tok/s.
- **Chat templates stopped failing silently**: minijinja gains the
  `json` feature (`tojson` — without it every tools branch errored into
  a TOOLLESS ChatML fallback), transformers' `visible_text()` helper is
  provided, `tool_call_format` is pinned to the JSON grammar in every
  render arm, and string `arguments` normalise to objects for templates
  that iterate them.

### Performance
- **Skill-bake GEMM submits cut ×4** (~4200 → 1040 on the 5-step
  probe), each an exact-equivalence change: the held set scores in one
  batched pass instead of twelve; QKV and gate+up fuse to one submit in
  the forward; their gradients fuse in the backward; the lm-head scores
  in 64-position blocks. In-process phase and per-shape profilers keep
  the accounting honest — the dispatch tax (~20 ms per submit on the
  stand's Vulkan stack, 5-10× the multiply it carries) is now a named,
  measured quantity. Projected on the profiled stand: ~26 s/step → ~10.

## [0.5.61] - 2026-08-07

### Fixed
- **A software rasteriser was being accepted as a GPU.** Mesa ships
  lavapipe/llvmpipe in most container images — Hugging Face Spaces, CI
  runners, cloud VMs — and with no real card present wgpu hands it to
  `request_adapter` as the best available. `force_fallback_adapter: false`
  means "do not PREFER a fallback", not "refuse one", so the engine took
  it, logged `wgpu GPU path: on (llvmpipe (LLVM 19.1.7) / Vulkan)` and ran
  every shader through an LLVM rasteriser on the same cores its native
  kernels were already using: the same silicon plus an emulation layer,
  and slower than doing nothing.

  Caught on a CPU Space, where a 256x256 Lumina render announced a GPU
  that did not exist. `init()` now declines a `DeviceType::Cpu` adapter
  and returns Err, which the caller already treats as a clean CPU
  fallback. `CMF_GPU_SOFTWARE=1` takes it anyway — checking a shader
  against a reference rasteriser is the one job it is good at.

  The same trap sits on ZeroGPU: a probe there found eight NVIDIA devices
  present but the ICD directory holding only Mesa drivers, no
  `nvidia_icd.json` and `NVIDIA_DRIVER_CAPABILITIES` unset. A card cortiq
  cannot enumerate through Vulkan is a card it cannot use, whatever CUDA
  reports.

## [0.5.60] - 2026-08-07

Keyframe-to-video on the published MiniMax-H3 file, and a two-bit build
measured beside it.

### Added
- **The video VAE's encoder, one temporal tap of it.** `fl2va`
  conditions on single FRAMES, and a causal 3-D convolution fed one
  frame pads its front with zeros — the reference's own `autopad`
  therefore trims the kernel to `weight[:, :, -T:]`, which at T = 1 is
  the last tap and nothing else. `animate-pack` stores that tap alone
  and the runtime runs plain 2-D convolutions over it: a third of the
  encoder's bytes for the same numbers, matched to max 2.4e-6 on a
  signal of rms 0.67. Encoding real video (`ref2va`) needs the other
  two taps back.

- **Qwen3-VL's vision tower** — the other half of what a keyframe needs,
  since the presentation puts the picture in the TEXT stream
  (`"<Picture 1>: "` and a vision block) alongside the latent the DiT
  conditions on. 27 ViT blocks at hidden 1152, a merger down to the
  LM's 5120, three deepstack mergers.

  Three of its conventions pass any single-patch check and fail on a
  real image, so the fixture uses a grid that exercises all three: the
  48×48 position table is read BILINEARLY and then permuted into 2×2
  merge blocks; the patches arrive in that same block order rather than
  row-major (the reference's `permute(0, 3, 6, 4, 7, …)`); and the
  blocks' MLP wants the tanh GELU while both mergers want the exact
  one. Preprocessing matches bit for bit, the merged tokens to 6.2e-6
  on a signal of rms 1.79, both deepstack outputs the same.

- **`fl2va`'s conditioning, and the DiT agrees with the reference on
  it.** Keyframe condition rows sit between the text and the audio,
  share the TARGET spatial grid, and are pinned to the time coordinate
  of the frame they stand for — the first at the text's end, the last a
  whole clip further on minus one span. They never advance the cursor,
  so the audio and video streams still start where they would have.
  They also get a timestep of their own near 1: they are conditions,
  not noise being removed. Measured against the reference at
  7.1e-5 (video) and 4.9e-5 (audio), beside t2va's 8.7e-5.

  That timestep is the noise-augmentation figure and not a separate
  constant — the reference blends `aug` of the latent with `1 − aug` of
  noise and then tells the block the row sits at `aug` — so it is a
  field here rather than a literal. The blend's 0.1% comes from a
  torch-seeded stream this port does not reproduce; ours is its own,
  and the parity gate sets `aug = 1` so everything else compares
  exactly.

- **`cortiq animate --first-frame / --last-frame`** — the pipeline
  around all of the above. A picture conditions the run twice, from one
  read: the VAE encoder turns it into the latent the DiT holds in a
  condition row, and the vision tower turns it into the tokens the
  prompt carries as `"<Picture 1>: "` and a vision block. The first
  frame is a geometry anchor and is stretched to the canvas; the last
  one follows and is cover-cropped, which is what the reference node
  does with each.

  Pictures come in as binary P6 PPM. A PNG or JPEG decoder is a few
  hundred lines of table-driven code for something every tool on the
  machine can already write, and this binary earns its "nothing to
  install" by not carrying code it does not need.

  `tools/mmh3_fl2va_pack.sh` adds the two stacks to an existing file
  rather than repacking it: the tower comes out of the 51.5 GB prompt
  encoder by ranged read — 351 tensors, 1.19 GB — and the encoder out of
  the video VAE, so the whole upgrade is ~7 GB of transfer and about
  half a gigabyte of growth.

- **`ref2va`'s layout**, which is the part of it that is arithmetic. A
  reference block ADVANCES the cursor where a keyframe does not — an
  image by one, standalone audio by its length, a clip by the greater
  of its soundtrack and its frame spans — so every later stream's time
  coordinate moves with it. A clip's soundtrack packs immediately
  before its frames from the same origin and takes its stereo w
  extremes from the block's own grid rather than the target's. Compared
  against the reference's `PackedLayout` row by row: 164 rows, all
  three coordinates, worst difference 0.000e0, and the same eight
  segments at the same bounds. Reference rows also get their own
  timestep — visual conditions at 0.999, audio at 1.0, which is not
  noised at all.

  What `ref2va` still needs to RUN is two encoders: the video one's
  other two temporal taps, which a single frame cannot reach, and the
  audio VAE's encoder, which is not packed at all.

  The parity harness for all of this now runs on an ordinary host, with
  no GPU and no stand. The DiT's reference needs a CUDA-only fused
  rms+rope kernel, so `tools/mk_mmh3_toy.py` carries a torch stand-in
  for it — checked rather than trusted: the t2va golden it produces
  lands the port at 8.733e-5 where the CUDA-built one landed 8.784e-5,
  so a stand-in with the convention wrong would have moved that.

- **A device GEMM for the two-bit plane.** `q2tp` had no GPU arm at all,
  so a two-bit file ran its WIDEST projections on the host while the
  four-bit one had the card — a codec paying for its size twice. The
  kernel is the q4tp one with three changes and no others: the weight
  plane is 8 bytes a group rather than 16, a byte holds four 2-bit
  codes instead of two nibbles, and the ladder is shifted down a rung
  because rung 0 is spent naming the exact zero the ±0.5/±1.5 grid
  cannot reach. Params and codes are byte-identical, so the dispatch,
  the buffers and the bind group are shared — `mm_pipeline` picks by
  width.

  No cooperative variant: the tensor-core kernel is written against the
  4-bit plane, and a shader compiled against a layout the weights do
  not have is a silently wrong answer — which this release already has
  three of. Against the host on the shapes a q2tp file actually uses:
  max |Δ| 1.3e-5 on a signal of 3.5, no non-finite values, at both
  batches (`tests/gpu_q4tp_batch.rs`).

- **A two-bit build, measured and not shipped.** `--quant q2tp` puts the
  gate/up planes at two bits and leaves the rest at four, which is the
  policy DeepSeek-V4 measured at 1.3x the perplexity for 0.71x the file.
  Here it builds (23.94 GB → 18.74, `verify` clean) and, with the device
  kernel above, renders FASTER than the four-bit file — 217.3 s against
  258.4, there being less weight to move.

  It also stops following the prompt. Same seed, same four steps: the
  four-bit render puts the corgi behind a pan with batter in it, drawn
  flat and clean; the two-bit one is a different animal in a different
  style with no pan and no pancake at all. That is not detail traded for
  size. The likely cause is where the two bits landed — half the file is
  the PROMPT ENCODER, so the policy cut the part that decides what the
  clip is about rather than the part that draws it. A build confined to
  the DiT would save ~2.9 GB instead of 5.2 and is what to measure next.
  Both clips are on the Hub beside each other.

## [0.5.59] - 2026-08-07

### Added
- **MiniMax-H3 with the 4-step Turbo LoRA: video AND synchronized stereo
  audio, from one 23.5 GB file.** `cortiq animate-pack` packs the DiT, the
  Qwen3-VL-32B prompt encoder, the ViT3D video decoder and the BigVGAN
  vocoder into one mmap; `cortiq animate` renders an MJPEG+PCM AVI and a
  .wav with no ffmpeg and nothing to install. Against the reference — four
  files plus a ComfyUI checkout — that is 124.4 GB down to 23.5.

  Most of the reduction is not quantization. **Forty per cent of the
  released 33 B DiT is `adaln_proj.linear`**: `[96768, 2688]` per block,
  13 B parameters, for a map whose input is one number. Its output over
  the schedule is a 1-D curve, and Comfy-Org's pruned checkpoints already
  ship it as a rank-8 one. The Turbo LoRA is written against the full
  matrix, which is why the ComfyUI node re-injects the time conditioning
  at run time; the packer folds both into one rank-24 basis,
  `[W_p | B] · [u(t) ; A·silu(e(t))]`, 4.6 MB a block instead of 520.
  `tools/mmh3_fetch.py check` measures what the collapse costs by
  range-reading 520 MB out of the 66 GB file: rms 8.7e-5 against a signal
  of rms 0.464, with the time curve's 9th singular value already 3.7e-5
  of its first.

  Parity is per stack, against ComfyUI's own modules on toy checkpoints
  carrying the release's real tensor names and real schedules
  (`tools/mmh3_toy_gate.sh`): DiT video velocity 8.8e-5 worst on a signal
  of 0.515, audio velocity 5.2e-5 on 0.409, prompt encoder 1.1e-6, video
  decoder 4.2e-7 including its 256-pixel tiling — which is part of the
  output, not a memory strategy, because the decoder is global attention —
  and the vocoder 1.7e-9.

### Fixed
- **`gemm_nt_f32` cached the device-side weight buffer BY POINTER
  ADDRESS.** Every batched attention in this engine allocates one k/v
  scratch pair per call and refills it per head, so the address is
  constant across heads while the matrix is not — head 0's keys came
  back for every head, on the GPU only, silently. It is the same
  mistake `CmfModel::uid` documents on the model mapping, one file
  over. The cache is keyed on a content fingerprint now: one sequential
  read against a PCIe upload, so a genuinely stable weight still
  uploads once. `tests/gpu_gemm_scratch.rs` refills a buffer between
  two calls and would have caught it.
- **`gemm_nt` took every job over 4 M MACs on sight, with no CPU arm to
  lose to.** It carries attention's per-head QKᵀ and AV and the video
  decoder's projections, where the round trip costs more than the work
  — on the MiniMax-H3 decoder the device was THREE TIMES SLOWER than
  the host it displaced. It goes through the same probe as every other
  op class now (`OpClass::GemmNt`), which on that stack measures
  0.24 ms against the host's 0.13 and hands the work back.

  That probe is shared by every `gemm_nt` caller, and one verdict
  deciding for two populations is the hazard `MatmatWide` was split to
  avoid — so Lumina-Image, the other model on this path, was measured
  either side of the change: 512×512 at 30 steps, 14.4 s on 0.5.58
  against 14.6 s on 0.5.59, and the two renders agree to 55 dB (mean
  |Δ| 0.16 of 255 — the summation order of a GEMM that moved off the
  device, not a change in behaviour). Both of its populations land on
  the host too, so the shared verdict costs nothing today; it is worth
  splitting the moment one of them wants the card.
- **The cooperative-matrix GEMM runs THIS model out of f16 range.** At
  256×160 the render is correct; at 512×288 the audio stream goes NaN
  on the second sampling step and the video follows. Bisected against
  the alternatives: `CMF_BAKE_GPU=0` does not help, `CMF_COOP=0` does.
  The hold is model-scoped on purpose — Lumina-Image on the same card
  and the same kernel renders 20.5 s without it against 14.8 with, and
  the two agree to 42.6 dB, which is the f16 cost the kernel documents
  and not a fault. So `cortiq animate` pins `CMF_COOP=0` and nothing
  else changes; what the kernel needs is a scale on its operands
  before it can carry activations this large.

  Separately and NOT from this work: the native Vulkan lane's own
  `tests/vk_coop.rs` fails identically on 0.5.58 and 0.5.59 — "256x512
  b=48: cooperative GEMM off by 8.760e3 of the row's magnitude", same
  cell either side — which is what master's CI has been red on. Two
  cooperative-matrix implementations, two separate problems.
- **`cortiq animate` decides its own device policy before the backend
  comes up.** `gpu::cpu_scope` cannot do it: it sets a thread-local the
  op probe's own CPU arm reads, while the probe still executes the
  device arm for real while timing it.

### Changed
- **MiniMax-H3 on one GPU: 371.3 → 172.0 s** for a 512×288, 39-frame
  render, against the same host baseline and the same four steps. The
  weight GEMMs go to the device (25.8 ms against the host's 92.0),
  attention and the small per-head products stay on it. What was left
  on the host after that was the DiT's elementwise glue — four RMS
  norms, two modulations, two gated residuals and a SwiGLU per block,
  all running on one thread while forty-seven sat idle — plus four full
  copies of `n·heads·head_dim` per block to normalize q and k through a
  scratch buffer. The norms, the modulation, the residuals and the
  activation are across the pool now, and the rotation happens where
  the values already lie: 10 G element copies a render, gone.

- **DeepSeek-V4 decode: 10.6 → 27.2 tok/s** on an RTX PRO 6000, measured at
  each step against the same 192-token bench and gated on five toy stands
  plus golden parity. In order: the chain's bind groups cached; the hash
  layers joined the chain; the whole token became ONE submission; the head
  reached the card through the matvec kernel rather than the batched GEMM
  at b=1 (0.32 ms against the host's 9.43); compute passes went 23 a layer
  to 4; and then the strategy changed.

  What changed it was measuring what a dispatch actually costs instead of
  dividing a frame by its count: `CMF_GPU_DISPATCH_BENCH=1` on `cortiq gpu`
  says 2.67 µs on Vulkan, with a barrier between dependent dispatches
  essentially free. So the chain was never made of overhead — it was
  kernels using a rounding error of the card. `f32_matvec` gave a row 64
  threads and one workgroup, which for the hyper-connection mix is 24
  workgroups of 64: fifteen hundred threads on a machine that holds
  hundreds of thousands. Width by shape — 256 threads where rows are many,
  1024 where they are few, 1024 for the reducing kernels that are one
  workgroup by construction, four rows to a workgroup where the columns
  leave no width to take — is most of the second half of that number.

- **`CMF_GPU_UPLOAD=staged`** maps a staging buffer and issues the weight
  copy itself instead of handing the bytes to `queue.write_buffer`: 48 MB/s
  to 280+ on a cold page cache, which is half an hour of first-token wait
  turned into minutes. The profile reports the rate.

### Fixed
- **DeepSeek-V4 on the device now matches the host EXACTLY** — perplexity
  3.282 against the CPU's 3.282, where the chained path had read 3.301 and
  that 0.6% had been written down as a device-summation contract. It was
  not arithmetic: the indexer's head weights were left at zero by the
  `axpy` bug below, so every compressed position scored the same and the
  top-k degenerated to the first k. The model's long-range memory was
  attending to the wrong positions.
- **`axpy` did nothing.** Its uniform was written `[n, 0, 0, w]` against a
  shader declaring `{ w: f32, n: u32, … }`, so the kernel read `n` as zero
  and every invocation returned at the bounds check. Two callers: the
  DeepSeek-V4 indexer's score scaling (head weights left at zero, so every
  compressed position scored the same and top-k fell back to the first k)
  and the overlapping compressor's position bias. It had no test; it has
  one now.
- **A WGSL reserved word took the whole device with it.** Naming a field
  `set` made the q8 module fail to parse — which does not disable one
  kernel, it stops wgpu initialising, and every op falls to the host behind
  a single WARN. `tools/dsv4_toy_gate.sh` proves the device is up before it
  compares anything.
- **`cortiq bench` could not bench DeepSeek-V4 at all** — the paired prefill
  inside `forward_ids` and `measure_pair_fusion` walk `weights.layers`, which
  an architecture that loads its own layers leaves empty. Both ask
  `pair_supported()` now. 0.5.45 shipped with this because the numbers were
  taken with `run`, which never takes that path.
- **`matvec` refuses a short `out`** instead of writing past it: the Mapped
  kernels write `rows` entries through a raw pointer, and the `debug_assert`
  two of them carried is compiled out of the release.
- **The budget message no longer blames a mask that isn't there** when a
  layer has no VRAM left for a single expert.

### Changed
- **The experts' host pages are released once they reach the card**
  (`madvise(DONTNEED)` + `posix_fadvise`; discrete GPUs on Linux,
  `CMF_UPLOAD_EVICT=0` opts out). Uploading reads ~94 GB through the mapping
  and the page cache kept every byte — a second copy of weights that now live
  in VRAM, and on a 112 GB model that copy is the machine's RAM. Alternated
  off/on/off/on from a warmed file, 256 tokens each:

  | | resident | decode |
  |---|---|---|
  | off | 94 GB, 91 GB | 1.0, 0.5 tok/s |
  | on | 5 GB, 5 GB | 6.9, 6.1 tok/s |

  It is not a trade: holding the second copy is what was costing the speed.
  Opening no longer asks for `WillNeed` over the whole file when the pages
  are headed for a device that will drop them — reading 104 GB ahead only to
  evict it behind the uploader had the kernel fetching the same bytes twice.
  A CPU run, a UMA device and every non-Linux target keep the readahead.

### Changed
- **The kernels borrow their scale row** instead of allocating one per
  worker per dispatch: 22474 allocations a token become 15021. Decode is
  unchanged, which is the point worth recording — five separate reductions
  of overhead (dispatch count twice, the harness loop, submissions, and now
  allocations) have all left the token where it was, so the cost is in the
  kernels, not around them.

### Added
- **`CMF_DSV4_CHAIN=1`** puts a run of consecutive device-capable layers in
  ONE submission: 59 pool dispatches a token against 285. The compressor,
  the indexer and the window append all moved to the card to make it
  possible. Exact on the toy (perplexity 136.750 either way over 200
  tokens); **wrong on the release checkpoint (50.280 against the CPU's
  3.282) and slower (12.8 tok/s against 16.2)**, so it is off by default.

### Known limitations
- **`CMF_DSV4_CHAIN` is correct now and not yet fast.** The in-run clobber
  that produced perplexity 50.280 is found and fixed — queue writes land
  before a run's single submit, so every layer routed with the LAST layer's
  noaux_tc bias; the bias now lives in the pack with a process-stable
  address, and the hash layers run as runs of one. Full-run parity on the
  release is 3.301 against the CPU's 3.282, the same device-summation
  contract as every configuration of this path. Speed is 12.5 tok/s against
  the two-frame path's 14.9-16.3: the saved fences are spent encoding ~30
  passes a layer, ~8 of them building fresh bind groups per call. Caching
  those — with generation guards on the regrowable buffers — is the sized,
  single next step.
- **The process can abort at exit, after printing a correct answer**
  (`double free or corruption`, `corrupted double-linked list`). Located
  with AddressSanitizer, and it is not ours: a 48-byte block allocated by
  `libEGL` while the NVIDIA driver compiles a shader is freed through the
  Rust allocator on the `init → create_compute_pipeline → wgpu_hal::vulkan
  → naga` path, and freed a second time by `libGLX_nvidia` at process exit.
  Nothing in this crate writes out of bounds — results are unaffected, the
  abort lands after the work is done. Seen on wgpu 30 with driver 580 on a
  hand-registered GLVND EGL vendor; not reproduced elsewhere yet. Earlier
  notes tied it to the cold split, which was coincidence: it aborts with the
  split off, on both 60 GB and 94 GB budgets, in `ppl` and in `bench`.

## [0.5.45] — 2026-08-02

The cold-expert split works: hot experts run on the card, cold ones are
finished on the host, and no layer has to leave the device because its
experts do not all fit. This closes the first known limitation of 0.5.44 and
unblocks the whole-layer frame's economics.

**Correction to this entry, written after release:** the split is opt-in
(`CMF_DSV4_COLD_CPU=1`), not on by default — the code always required the
variable to be set. It stays opt-in for now: it is exact (perplexity 3.282
against the CPU's 3.282 on the release checkpoint, at every budget), but it
is also the arm the abort above follows.

### Fixed
- **The router's bias went in short.** The bias was uploaded `n_pack` long
  while the kernel ranked over `n_all`. WGSL CLAMPS an out-of-bounds read
  instead of faulting, so every expert past the packing boundary got the
  LAST packed expert's bias — a plausible number, and one that made the
  router prefer the resident experts. It looked exactly like a router bug.
  Scores, bias and the routing uniform now take ONE width, computed once;
  toy perplexity is the CPU's number at packings of 64, 32, 8 and 2 of 64.
  `CMF_DSV4_COLD_CPU=0` restores all-or-nothing.
- **The kernel reports every winner** in the second half of `rt_cold`, so
  "the router chose no cold experts" and "the readback is broken" are no
  longer the same empty list. Nothing reads it but a human.
- **`x86_gemm`'s CPU-against-CPU comparison silently became CPU-against-GPU**
  whenever `CMF_GPU` was set — off by the 5e-3 that summation order costs,
  and blaming the blocked kernel for it. It refuses the changed question now.
- **A machine nobody pointed at wgpu and a machine where wgpu came up dead
  read the same in tests.** `selected_and_up()` tells them apart: not
  selected is a legitimate skip (what CI runners look like), selected with
  no context fails — that is the case that once hid a reserved-word shader
  error behind a wall of green skips.

### Added
- **The Hub model cards live in the tree** (`docs/hf/`), so the copy that
  says what the engine can do is versioned with the engine that does it.

## [0.5.44] — 2026-08-01

DeepSeek-V4-Flash: the architecture, the converter that fits it on a laptop's
disk, and a GPU path that decodes it **2.7 → 12.7 tok/s** on one card without
moving a digit of the answer. Also a thread-pool bug that had been quietly
single-threading every short job in the engine.

### Added
- **`deepseek_v4` architecture** — hyper-connections with a Sinkhorn mix,
  double-LoRA attention, a 512-wide shared KV, the learned attention sink, an
  overlapping KV compressor, the sparse indexer, grouped low-rank output and
  hash-routed MoE layers. Numerical parity against a NumPy transcription of
  the reference forward (1.6e-3), then against the CPU at every step.
  Published: `infosave/DeepSeek-V4-Flash-0731-cmf`, q4tp 158 GB and q2tp
  112 GB.
- **`CmfStreamWriter`** — conversion writes each payload ONCE, appending and
  patching the head afterwards, so a 158 GB model no longer needs 276 GB of
  disk to be born. `convert --resume` continues from a per-shard checkpoint,
  the download included.
- **GPU frames for DeepSeek-V4** (`CMF_DSV4_GPU_ATTN=1`,
  `CMF_DSV4_GPU_MOE2=1`): the attention block and the MoE block each in ONE
  submission, with the experts resident. Perplexity 5.211 against the CPU's
  5.211 on the release checkpoint.
- **Whole-layer frame** (`CMF_DSV4_GPU_LAYER=1`) — one submission per layer,
  hyper-connections and the router on the device. Correct and, on a card that
  cannot hold every expert, slower than the two frames; see below.
- **Routing field tools**: `CMF_MOE_STATS` records it, `CMF_MOE_MASK` /
  `CMF_MOE_MASK_COVER` preview a restriction, `cortiq gpu` says what the
  backend can see, `CMF_DSV4_PROFILE` splits a token into attention, experts,
  hyper-connections and head.

### Changed
- **Thread pool grain** — `grain = (rows / (workers*8)).max(32)` handed any
  job with fewer than 32 rows to ONE worker while waking all the others. The
  grain is now also capped at one chunk per worker; wide jobs keep the stride
  they had, bit for bit. The hyper-connection projection (24 rows, twice a
  layer) was the visible victim: 42 → 4 ms a token.
- **Expert upload** goes straight from the mapping to the queue instead of
  through a per-layer gather buffer — 94 GB of copying that bought nothing.
  Short generations gained 40%.
- **Quantizer**: the group scale is chosen by error rather than by absmax —
  25% less noise at 2 bits, 6% at 4, same bytes. `q2tp` rung 0 is an exact
  zero, because a pruned group must not come back as dither.

### Fixed
- **RoPE pairs ADJACENT coordinates**, not halves. The two agree exactly at
  position 0 and nowhere else, which is why every short test passed.
- **The tokenizer applies every `Split` of a `Sequence`**, not just the first.
- **A declared MTP head is not a present one** — the loader now checks.
- **`const_buf` is keyed on a host address**, which is sound for model weights
  and wrong for anything built per call: the MoE bias, assembled per layer,
  had every layer routing with layer zero's bias.
- **`shared` is a reserved word in WGSL** — naming a local that compiled and
  then failed pipeline creation, which takes the whole context down. Every
  GPU test "passed" by skipping; they now panic instead.

### Known limitations
- The per-expert cold split (`CMF_DSV4_COLD_CPU=1`, hot experts resident and
  the rest finished on the host) is off by default: on a partial packing the
  router still ranges over only the packed set on some layers. Five suspects
  are eliminated by measurement — the weights, the readback, both caches, the
  full-packing path — and `CMF_DSV4_PACK_MAX=N` reproduces it on a toy in
  seconds.
- The whole-layer frame is correct but slower where the experts do not all
  fit: a layer that misses runs on the host entirely. It pays once the cold
  split above works.


## [0.5.43] — 2026-07-31

A GPU-kernel release. Same weights, same answers, roughly half the frame:
decode on a discrete card went **67.8 → 99.6 tok/s** on Qwen3.6-35B-A3B,
**32.3 → 39.1** on the dense 27B, **37.5 → 77.6** on a q4t 3B and
**28.8 → 37.4** on a q1t 8B. Nothing here changes a file format.

### Added
- **`q2tp`, a 2-bit tile layout** (dtype 16): the `q4tp` predicted per-row
  scale ladder over a 4-level ±0.5/±1.5 grid, 8 bytes per 32-weight group.
  Rung 0 of the ladder is an EXACT ZERO — the grid cannot otherwise spell
  one, and a pruned group would come back as noise. `--quant q2tp` writes
  the mixed profile the 2-bit-class checkpoints want: 2-bit expert
  `gate`/`up` (routed AND shared), 4-bit `down` and skeleton.
- **GPU frame profiler**: `CMF_GPU_TS=1` stamps pass boundaries,
  `CMF_GPU_TS=2` stamps every dispatch inside the first layer of each kind.
  Every optimization below was found with it; see
  `docs/GPU_KERNEL_RECIPES.md` for the recipes AND the measured failures.

### Changed
- **Attention decode kernel**: 256 threads per head (lanes are positions
  for the scores, output dims for the values) instead of one warp with a
  257-stride accumulator — 137 → 45 µs a layer. `CMF_ATTEND_DEC=0` reverts.
- **GDN state access follows the layout's grain**: four dv-contiguous
  columns per workgroup as one 16-byte access instead of a column per
  workgroup striding the row. The single largest step of the release.
- **vec4 loads across the kernels**: q4tp matvec (8-row and a 16-row twin
  for narrow matrices), the q4t matvec, the MoE gate/up and down kernels,
  and the batched GEMM trio. Add order is preserved everywhere, so greedy
  output is unchanged — gated on real models, not just unit tests.
- **q1t** reads each base-3 code byte once for its five codes instead of
  re-reading it per weight.
- **Fewer compute passes**: the layer's norms ride the FFN pass, and a
  short-context attention layer runs rope + kv-append + attend + gate +
  O-projection in ONE pass. `CMF_PASSFUSE=0` reverts.
- **Subgroup MoE select** where the adapter carries the feature
  (`Features::SUBGROUP`), in its own shader module. `CMF_SELECT_SG=0` off.

### Notes
- Binary `q1` was measured and left alone: it reads 4 bytes per 32 weights
  and the recipe buys nothing there (152.8 vs 152.3 tok/s).
- Multi-step greedy decode (k frames per submit, on-device argmax) is
  implemented behind `CMF_MULTISTEP` and defaults OFF — at equal
  generation length it measured at or below the plain path.

## [0.5.42] — 2026-07-31

The Qwen3.6 release. The hybrid MoE flagship (35B-A3B) and the dense 27B run
whole-token on discrete GPUs — 64.5 tok/s decode on an RTX 5090, 99 tok/s
batched prompt ingest — keep their multi-token-prediction heads through
conversion, and O(1) Nyström attention now rides the GPU graph instead of
dragging the model back to the CPU.

### Added
- **Qwen3.6 MTP heads survive conversion.** The converter keeps `mtp.*`
  (renamed to the loader layout) instead of dropping it, and the loader
  builds MoE FFNs inside the MTP block — previously it only knew dense
  heads, so an MTP-bearing MoE file failed to load.
- **O(1) attention on the wgpu graph** (`CMF_O1_GPU=1`): the sealed
  landmark skeleton, far-field flash accumulators and FM rectifier run as
  graph kernels. Qwen3.6-35B-A3B holds a flat 53.8 tok/s at ctx 16 384
  where exact attention has fallen to 37.8.
- **Batched prompt ingest through the graph** (`CMF_BATCH_K`): token-axis
  MoE kernels route each position individually while the surrounding
  skeleton stays batched — 99 tok/s ingest against 33 per-position.
- Metal: the whole MoE block in four dispatches (M4 35B-A3B decode
  10.6 → 18.2 tok/s), with a loud `maxBufferLength` refusal.
- Measurement probes for the decode frame: `CMF_TOPK_PROBE`,
  `CMF_SKIP_PROBE`, `CMF_LAYERS_PROBE` — measure before optimizing.

### Fixed
- **q4t/q4tp files never entered the whole-token graph** — a hole in the
  layout prep silently sent every quantized-tile model to the CPU.
- **The graph's GDN device state started zeroed after a CPU prefill**
  (o1 calibration, `--state` resume): now seeded from the CPU recurrence.
- The OpenAI-compatible server accepts `content` as a block array as well
  as a string (Cline/Zoo-style clients got 422).
- `bench --ctx` decoded without the synthetic context it had just built.
- CPU MoE: every routed expert now runs under one pool dispatch instead
  of one dispatch each.

### Changed
- Graph refusals are loud: the graph logs ACTIVE/declined with the
  reason, and the VRAM budget prints the numbers it compared
  (`RUST_LOG=info`).

## [0.5.41] — 2026-07-30

A hotfix: **0.5.40 shipped a Metal backend that does not initialize.** Update.

### Fixed
- **The q4tp GEMMs referenced a variable that 0.5.40 deleted.** Hoisting the
  per-row scale out of the K loop removed `uint wr`, and two lines still used
  it. The MSL then fails to compile, `ctx()` returns None, and every model on
  macOS silently falls back to the CPU — not just q4tp ones.

  It reached a release because the parity test returned early when
  `gpu_metal::enabled()` was false, which is exactly what a broken shader
  causes. A test that skips on the condition it is meant to detect is worse
  than no test; it now asserts the backend came up.

- **Packed 3-D expert tensors doubled the `mlp.` prefix for the qwen
  lineage.** gemma-4 names the tensor `layers.N.experts.gate_up_proj` and
  qwen3.5/3.6 `layers.N.mlp.experts.gate_up_proj`; the splitter stripped the
  suffix and appended `.mlp.experts`, so the qwen form came out as
  `layers.N.mlp.mlp.experts.0.*`. Conversion succeeded — valid file, hashes
  matched — and the model failed at load with "router present but no expert
  tensors", which points nowhere near the naming. Qwen3.6-35B-A3B converts
  and runs now.


## [0.5.40] — 2026-07-29

q4tp reaches parity on the image path, plus the AWNP tooling and the
measurements that closed it. Measured on a fanless MacBook Air M4.

### Added
- **`cortiq awnp`** — activation-weighted nullspace projection: drop the
  weakest input channels of every MoE expert and refit the survivors through
  `C[:,S]·C[S,S]⁻¹` so they absorb what was removed. `--drop`, `--ridge`,
  `--rescale`. Output keeps the original shapes, so the result runs on
  today's runtime and the quality question is settled before any format
  change.
- **`CMF_RMS_TRACE`** (per-channel activation energy) and **`CMF_ACT_DUMP`**
  (raw FFN-input rows) — the calibration AWNP needs. Nothing in the runtime
  produced activation statistics before, so "is the flat weight-energy curve
  a property of the weights or of the criterion" could only be asserted.
- **q4tp in the Russian and Chinese README and spec.** The English pair had
  the new dtype and the localized ones did not.

### Fixed
- **The q4tp GEMMs read their per-row scale inside the K loop.** `lo`/`step`
  are loop-invariant — a thread's row is fixed across the whole loop — so
  that was a dependent chain (load → exp2 → scale) paid per staged tile for
  nothing. On Lumina's DiT the runtime probe measured the q4tp GEMM as the
  slower arm and routed the whole render to the CPU: 18 s against q4t's 13.
  Hoisted, interleaved at 256px/8 steps: 26 and 27 s for q4tp against 27 and
  26 for q4t. The image is unchanged at 43.6 dB PSNR.
- **The fused DiT SwiGLU chain had no q4tp twin**, so a q4tp image model
  shipped its `[b, inter]` intermediates across the CPU boundary twice per
  layer — 28 s before the twin, 18 s after, parity after the hoist above.
- **`sgemm_public` did not compile off macOS/aarch64.** `sgemm_rm` exists
  only where there is an f32 GEMM to call; x86 has quantized kernels and no
  such path. A portable triple loop now backs it — only the offline AWNP
  pass reaches it, where correctness matters and throughput does not.

### Notes
- **AWNP measured and not productized.** On KAT-Coder-V2.5 (qwen3_5_moe),
  25000 calibration rows over 2048 channels from hundreds of distinct
  dialogues, evaluated on a held-out half sharing no record with the
  calibration: baseline PPL 23.4, −12.5% channels 50.1, −25% channels 194.8.
  Widening the calibration from 2.9 to 12.2 samples per channel and adding a
  real ridge halved the damage, and the patent's variance-preserving rescale
  does not help — a least-squares refit already returns the minimum-error
  weights, so scaling them back up moves away from that optimum. The
  projection alone, without a healing pass, does not transfer out of sample.
  A skill overlay is the better lever for the same goal.


## [0.5.39] — 2026-07-29

Same code as 0.5.38 plus the documentation it should have shipped with.
0.5.38 was tagged but never published to crates.io: its CI was red because
`examples/q4tp_gpu_ab.rs` referenced the Metal module unconditionally and so
failed `--all-targets` on Linux, and the README and spec said nothing about
the new dtype. Both fixed here; 0.5.39 is the release to use.

### Added
- **`q4tp` in the README** — what it costs, what it saves, and `requant` for
  files already published.
- **`q4tp` in `docs/CMF_V2_SPEC.md`** as dtype 15, with its byte layout and
  the two encoder requirements (round `lo`/`step` to f16 before choosing
  codes; quantize nibbles against the reconstructed scale) that keep a
  writer and a reader on the same scale.

### Fixed
- `examples/q4tp_gpu_ab.rs` is a stub outside macOS. It times Metal encoders
  directly; the wgpu kernels are covered by `tests/gpu_q4tp.rs`, which runs
  on every backend.


## [0.5.38] — 2026-07-29

A new weight layout and the kernels to run it, plus a negative result that
is the reason the layout looks the way it does. Measured on a fanless
MacBook Air M4 (Metal and, via `CMF_GPU=wgpu`, the WGSL path).

### Added
- **`q4tp` (dtype 15) — q4_tiled with predicted scales.** A q4t tile spends
  16 bits on a standalone f16 scale for 32 weights: 0.5 of its 4.5
  bits/weight, 11% of the file. q4tp keeps the nibbles byte-identical and
  makes that scale a 5-bit rung on a per-row geometric ladder
  (`[nibbles][row (f16 lo, f16 step)][5-bit codes]`), for 4.17 bits/weight.

  Quantizing the SAME fp32 weights both ways, q4tp's error against the
  source is 9.71% where q4t's is 9.71% — +0.1% relative at the median
  within-row scale spread measured on KAT-Coder-V2.5 (1.27 in log2), +0.3%
  at its 90th percentile, +0.8% past the tail. A coarser scale costs almost
  nothing because the nibbles simply re-round against it; the 4-bit grid
  dominates either way. Nanbeige-3B keeps its top-5 next tokens in the same
  order with logits within 0.7%.

  Design points, each settled by measurement rather than taste: the row's
  `lo`/`step` are rounded to f16 FIRST and the codes chosen against those
  values, so `lo`'s rounding is absorbed by the code instead of stacking on
  it; codes round to nearest, not up (1.19% vs 1.60% RMS — letting the top
  tile clip one nibble beats coarsening the whole row); a per-tensor Lloyd
  codebook was tried and rejected (0.0576% vs 0.0591% NMSE at 4 bits, since
  within a row the log-scales are near-uniform); and `lo`/`step` come from
  the row's exact min/max, so no code is ever out of range and the format
  needs no escape hatch.

- **`cortiq requant <model> --output <out> --quant q4tp`** — recodes a
  published `.cmf` in place, without the original checkpoint. The
  checkpoints behind published CMF files are tens of gigabytes;
  re-converting them is the expensive path this avoids. KAT-Coder-V2.5:
  12.65 → 11.80 GB (19254 tensors) in 2 min. Nanbeige-3B: 2.36 → 2.19 GB,
  peak RSS 2.42 → 2.19 GB. `convert --quant q4tp` also works from HF.

- **q4tp kernels on every path.** CPU: scalar, sdot/avx2/vnni int8, blocked
  1×4, Accelerate sgemm, and the fused SwiGLU pair. Metal: `q4tp_matvec`,
  `q4tp_mul_mm`, `q4tp_mul_mm_silu`, plus the chunk-graph plumbing. wgpu:
  `q4tp_matvec` and `q4tp_mul_mm` under codec kind 6 — deliberately not
  sharing q4t's 5, since sharing a kind is exactly how q4t once got fed to
  the q4_block kernel and produced garbage on real Vulkan.

  The layout suits a GPU better than q4t's: a 16 B nibble stride is
  4-aligned, so Metal loads four uints where q4t needs nine unaligned
  ushorts and WGSL reads words straight off the storage array. Decode is at
  parity model-level (Metal 12.4 vs 12.4 tok/s) and the kernels themselves
  are faster — 0.100 vs 0.117 ms on o_proj, 23.8 vs 26.2 ms for a cold
  sweep over all 156 weight tensors. The batched GEMM is faster on both
  backends at b=64: Metal 9.51 vs 10.13 ms (2096 vs 1968 GFLOP/s), wgpu
  9.83 vs 10.76 (2027 vs 1853).

### Notes
- **MoE dictionary compression: gate failed, and the mechanism is known.**
  The hypothesis was that fine-grained MoE experts are one function with
  local variations — keep one as a base, code the rest as residuals against
  a shared dictionary. On KAT-Coder-V2.5 (~202 experts/layer) it does not
  hold: `sigma(W_e − W_base)/sigma(W_e)` is 1.34–1.38 against 1.414 for
  independent matrices, so the residual is WIDER than the weight and a base
  costs more bits than it saves. After optimal bipartite matching of neuron
  triplets (gate-row ⊕ up-row ⊕ down-column, 6144 dims) the aligned cosine
  is 0.037–0.047 against a chance level of 0.045 — there is no permutation
  bringing experts together, so tuning the metric, block shape or clustering
  has nothing to find. Load balancing decorrelates experts on purpose.

  What survived is the only redundancy that measured real: a shared
  per-channel scale profile (neuron-profile correlation 0.000 across
  experts, channel-profile +0.16…+0.62). That is what q4tp exploits — and
  per-row coding turned out to subsume the channel profile entirely, which
  is why the format has no profile plane.

  Structural pruning by raw magnitude is also empty here (dropping the
  weakest 12.5% of neurons costs 11% of Frobenius energy — proportional).
  That is NOT a verdict on AWNP, whose criterion is activation-weighted; no
  calibration traces were run.

## [0.5.37] — 2026-07-29

A batch of "the kernel was already there, nobody wired it up" and two
copies of the same defect in two languages. Measured on an RTX 3090 with
a 256-core EPYC beside it, and on a fanless MacBook Air M4.

### Added
- **DiT attention on wgpu** (`gpu::dit_attention` had a Metal arm and
  nothing else, so Vulkan ran the whole attention block on the CPU).
  Three WGSL kernels on the tile machinery the quantized GEMMs use —
  scores, row softmax, P·V — plus a panel unstack, all in one
  submission with the intermediates resident.
- **Causal chunk attention on wgpu** for LLM prefill. The CPU twin needs
  Accelerate or the NEON micro-GEMM, so x86 had no batched attend at all
  and fell back to a per-position scalar loop.
- **Fused QKV** for the batched attention path: one upload of the normed
  chunk, three GEMMs, one readback.

### Fixed
- **The tiled WGSL GEMMs kept their register block in memory.** All four
  (q8, q1, q1t, q4t) declared the 4×4 accumulator as
  `array<array<f32,4>,4>` and indexed it with loop variables; a
  dynamically indexed private array does not stay in registers on this
  backend. The GEMM ran at 373 GFLOP/s of an RTX 3090's ~35 TFLOP/s.
  Sixteen named scalars instead — bit-identical output, and the stage
  itself went ×4.1.
- **The same defect in AVX2**: the blocked q4t kernel folded each group's
  eight i32 lanes to a scalar inside the loop, 288 cross-lane reductions
  per weight row. Four f32 accumulator vectors and one reduction per row.
  Also more accurate — perplexity 9.777 → 9.572, because summing 72
  scalars in sequence loses more than accumulating in eight lanes.
  (`avx2` does not imply `fma`: without it declared, LLVM lowered
  `_mm256_fmadd_ps` to a libm call per lane and the "optimized" kernel
  ran 2× slower than the one it replaced.)
- **The batched dense FFN never used the fused GPU kernel**, so prefill
  paid three round trips per layer and shipped the 22 MB gate/up panels
  across the bus for nothing. The kernel had existed since the image DiT.
- **The default thread cap left big machines idle.** `min(available−1, 8)`
  meant eight threads on a 256-core box. Raised to 32 — a ceiling, not a
  target: decode is memory-bound and collapses past it (14.8 tok/s at 32,
  5.5 at 64, 1.6 at 256). Machines with nine cores or fewer, and
  heterogeneous ARM, are untouched.
- **A coin flip decided whether image generation ran at half speed**: the
  fused DiT paths gated themselves on a per-op probe that is a tie on
  Metal (2.62 vs 2.56 ms) and mere overhead on a discrete card. They now
  trust the device on native Metal and on discrete wgpu adapters;
  integrated and mobile keep probing.

### Changed
- Lumina's caption embedding and context refiner are hoisted out of the
  denoise loop — they depend on the prompt alone, so 30 CFG steps were
  evaluating 60 times a value with two distinct instances. Bit-identical,
  and honestly small (~0.25% of a step).
- `cortiq imagine`'s help caught up with reality: it still said "CPU f32
  (experimental; CMF packaging comes later)" long after `imagine-pack`
  shipped and the DiT moved onto the device.

### Measured
Lumina-Image 2.0 at 512², two steps, RTX 3090: **67.7 s → 24.75 s**.
Nanbeige 4.2 on the same box: Vulkan prefill **15.1 → 25.0 tok/s** at
ctx 512 and **15.0 → 23.0** at ctx 1024; CPU decode **7.8 → 14.3**, CPU
prefill **11.8 → 16.7**. Perplexity is unchanged at every step.

## [0.5.36] — 2026-07-28

### Fixed
- **A coin flip decided whether image generation ran at half speed.**
  The fused DiT paths (whole block, all-heads attention, SwiGLU FFN)
  gated themselves on the wide-GEMM probe, which asks "is ONE wide
  matmat faster on the GPU" — and for Lumina that is a tie: 2.62 ms GPU
  against 2.56 ms CPU, landing on either arm run to run. But a fused
  block's advantage is not per-op speed, it is that the hidden state,
  the packs and the attention panels never leave the device. Measured
  on a fanless MacBook Air M4, 512² Lumina-Image 2.0: a step takes
  ~4.5–5.8 s when the probe picks the GPU and **7.7–9.0 s when it picks
  the CPU**, and it picked the CPU in a third to two thirds of runs. On
  native Metal the fused paths now trust the device
  (`gpu::fused_block_trusted`); other backends keep probing, where the
  submit latency is real. Renders are bit-identical, just no longer
  randomly half-speed.

### Changed
- Lumina's caption embedding and its context-refiner blocks are hoisted
  out of the denoise loop. They depend on the prompt alone — not the
  timestep, not the latents — so 30 CFG steps evaluated 60 times what
  has two distinct values. Output is bit-identical; the saving is small
  (~0.25% of a step: the caption is ~60 tokens against 1024 image
  tokens), this is about not recomputing a constant.

## [0.5.35] — 2026-07-28

### Added
- **q4_tiled weights in the Metal chunk-prefill graph.** The graph
  required `q8_row` on all seven projections of a layer, so every q4t
  model — the whole Nanbeige/Bonsai class — silently fell back to the
  CPU prefill. An empty `row_scale` now marks q4t per weight, and the
  new `q4t_mul_mm_silu` kernel gives the fused down-GEMM its q4t twin.
  A non-`q8_row` embedding matrix no longer refuses the whole run
  either: the CPU fills the hidden and the graph starts from it.
  Nanbeige 4.2 on M4: 512-token prefill 6.1 s → 2.8 s (≈185 tok/s),
  1024-token 13.1 s → 6.6 s.
- `CMF_GQA_SPLIT` — how many simdgroups may split one Q-head's
  positions in the Metal decode attend (default 8).

### Fixed
- **Decode collapsed with context depth on Metal.** Two causes, both in
  `gqa_attend`: its attention-importance pass recomputed the QK dot with one
  position per lane, so each lane walked a whole K row and the reads
  never coalesced; and the kernel ran one simdgroup per Q-head, putting
  only `num_heads` simdgroups on the device — nowhere near enough to
  hide the per-position `simd_sum` latency. The importance pass now
  reuses the main loop's lane-sliced layout, and the attend is
  flash-decoding shaped (one threadgroup per head, its simdgroups
  splitting the positions, partials combined through threadgroup
  memory). Nanbeige 4.2 on M4, decode: 9.1 → 13.8 tok/s at ctx 512,
  6.0 → 11.6 at ctx 1024. `chunk_attend` got the same importance fix.
- **Looped Transformers prefilled one position at a time.**
  `graph_prefill_preferred()` sent them through the decode graph on the
  grounds that it beat the CPU *pair* path; the real competitor is the
  batched chunk-GEMM, which amortizes each weight over the whole chunk
  (512-token prompt: 85 tok/s chunked vs 14 through the graph). TTFT at
  ctx 1024 fell from 107 s to 7.9 s.
- **Metaspace `prepend_scheme` in the PRE-tokenizer was ignored.** The
  leading `▁` was read only off a `Prepend` normalizer (the llama
  shape), so tokenizers that carry Metaspace in the pre-tokenizer with
  a null normalizer — Nanbeige 4.2 — lost it: every raw prompt encoded
  `'Hello'` where HF encodes `'▁Hello'`, and `decode` kept the leading
  space the decoder's `Strip` removes. Chat prompts hid it (they open
  with an added token, so no section is at offset 0 and neither side
  prepends). Nanbeige perplexity over the same text: 10.13 → 9.81.
  `tokenizer_parity` is green on Nanbeige 4.2, gemma-3n-E4B(-it),
  gemma-4-26B and MiniCPM3.

### Added
- **q4_tiled weights in the Metal chunk-prefill graph.** The graph
  required `q8_row` on all seven projections of a layer, so every q4t
  model — the whole Nanbeige/Bonsai class — silently fell back to the
  CPU prefill. An empty `row_scale` now marks q4t per weight, and the
  new `q4t_mul_mm_silu` kernel gives the fused down-GEMM its q4t twin.
  A non-`q8_row` embedding matrix no longer refuses the whole run
  either: the CPU fills the hidden and the graph starts from it.
  Nanbeige 4.2 on M4: 512-token prefill 6.1 s → 2.8 s (≈181 tok/s),
  1024-token 13.1 s → 6.6 s.
- `CMF_GQA_SPLIT` — how many simdgroups may split one Q-head's
  positions in the Metal decode attend (default 8).

### Fixed
- **Decode collapsed with context depth on Metal.** Two causes, both in
  `gqa_attend`: its attention-importance pass recomputed the QK dot with one
  position per lane, so each lane walked a whole K row and the reads
  never coalesced; and the kernel ran one simdgroup per Q-head, putting
  only `num_heads` simdgroups on the device — nowhere near enough to
  hide the per-position `simd_sum` latency. The importance pass now
  reuses the main loop's lane-sliced layout, and the attend is
  flash-decoding shaped (one threadgroup per head, its simdgroups
  splitting the positions, partials combined through threadgroup
  memory). Nanbeige 4.2 on a fanless MacBook Air M4: decode 9.1 → 17.6
  tok/s at ctx 512, 6.0 → 14.2 at ctx 1024. `chunk_attend` got the same
  importance fix.
- **Looped Transformers prefilled one position at a time.**
  `graph_prefill_preferred()` sent them through the decode graph on the
  grounds that it beat the CPU *pair* path; the real competitor is the
  batched chunk-GEMM, which amortizes each weight over the whole chunk
  (512-token prompt: 85 tok/s chunked vs 14 through the graph). Time to
  first token at ctx 1024 fell from 107 s to 7.9 s.

### Changed
- One Metal compute encoder per attention layer instead of eleven.
  Dispatches inside an encoder are serial on Apple Silicon and already
  see the previous dispatch's writes, so the per-step encoder was a
  GPU pass with nothing to show for it (44 virtual layers × 11 = 484
  passes per token on Nanbeige 4.2).

## [0.5.34] — 2026-07-28

### Added
- **Gemma-3n E-series** (E4B/E2B): the dedicated stack — AltUp's four
  hidden replicas with tanh-router predict/correct, LAuReL low-rank
  residuals, per-layer embeddings, KV sharing across the last 15
  layers (shared layers attend over the source layer's cache and
  never append), and gaussian-top-k activation sparsity (population
  std + Acklam's inverse normal CDF). Formulas 1:1 from transformers'
  reference; the coefficient transpose is oracle-tested against a
  literal index port. Gated end-to-end on E4B-it (7.9 GB streamed →
  3.96 GB q4t): factual answer + clean stop, correct code generation
  at 11.7 tok/s on M4. v1 runs the sequential path (batched/pair
  prefill and GPU graphs stay off for this arch).

### Fixed
- Gemma-3n declares its multi-space ▁-runs as ADDED tokens — decode
  passed them through verbatim and leaked ▁ into generated code.
  Added non-special tokens now de-metaspace like vocabulary ones in
  both the full and the streaming decoder.

## [0.5.33] — 2026-07-28

### Added
- **`cortiq_execution_info()`**: one JSON line for status/About
  surfaces — `{"simd":"neon","threads":4,"gpu_backend":true}` — with
  the thread count from the pool's own resolution (forced >
  `CMF_THREADS` > big-core topology), valid before and after load.

### Fixed
- `cortiq_worker_tids` raced pool startup: tid registration ran on
  the worker threads while the embedder reads the registry right
  after `cortiq_load` — a phone saw "· 1 threads" with four workers
  alive. Pool construction now waits for every registration (thread
  start is milliseconds); the registry is complete the moment the
  pool exists.

## [0.5.32] — 2026-07-28

### Added
- **`cortiq_cancel(handle)`** in the C ABI: thread-safe cooperative
  cancellation — the engine honours it at every prefill chunk AND
  decode step (a 50-second mobile prefill is exactly where it
  matters), finishes with `finish_reason: "cancelled"`, clears the
  flag itself, and invalidates the KV-reuse history on a mid-prefill
  abort. A server can now honour a dropped connection.

### Fixed
- The forward-layers GPU-graph gate's unset branch read "is the GPU
  on" instead of the discrete-only `wgpu_graph_default()` — the one
  site of three that skipped the rule. `cortiq_set_gpu(true)` alone
  made the 0.2 tok/s whole-token graph race-eligible on mobile
  adapters (a measured 12–14× first-token cost on Adreno). Unset now
  means the same everywhere: discrete adapters only — the app-side
  `CMF_GPU_WGPU_GRAPH=0` workaround can be deleted.
- `execution_mode` reported a stub ("Avx2 · available_parallelism"
  even on an ARM phone with a 4-worker pool). It now reports the REAL
  pool size (the same forced > `CMF_THREADS` > big-core-topology
  resolution the pool itself uses, via `Pool::effective_threads`) and
  the target's actual SIMD.

## [0.5.31] — 2026-07-28

### Added
- **Cross-turn KV reuse**: chat apps resend the whole conversation
  every turn — the engine now remembers which ids the KV cache holds
  and, when the new turn strictly EXTENDS them, prefills only the new
  tail. Turn latency becomes proportional to the new text instead of
  the whole session (previously linear per turn, quadratic per
  conversation). Extension-only — no rollback — so it is exact for
  every layer kind including recurrent state (GDN/KDA/conv rings) and
  sliding windows; an edited turn, a new chat, a skill swap or any
  scorer run falls back to the fresh-sequence path. Gated off under
  MTP, O(1) attention and task masks; `CMF_KV_REUSE=0` disables;
  `CMF_PREFILL_PROF` logs the cache hit. Gate: a reused second turn
  is token-identical to a fresh prefill of the same ids.

### Fixed
- Release pipeline: every Android artifact links with 16 KB
  max-page-size (Android 15+ rejects 4 KB-aligned .so) and a readelf
  verify step FAILS the release on a regression; the iOS static
  library ships the wgpu-Metal backend so `cortiq_gpu_available()`
  can turn true on an iPhone.

## [0.5.30] — 2026-07-28

### Added
- **Mobile GPU support in the C ABI** (cmfmobile TUNING.md engine
  items): `cortiq_gpu_available()` — true when the build carries a
  GPU backend AND the device brings an adapter up (Vulkan on Android,
  Metal on iOS/macOS), so an app can tell "GPU off" from "GPU
  impossible"; `cortiq_set_threads(n)` — worker-pool size from the
  embedder instead of the process-wide `CMF_THREADS`;
  `cortiq_worker_tids(out, cap)` — kernel tids of the pool workers
  for ADPF work-duration reporting. Verified on real cross builds
  (NDK 28, 16 KB pages): arm64-v8a `--features gpu` imports dlopen
  and carries the wgpu Vulkan backend; armeabi-v7a and x86_64 build
  too; the aarch64-apple-ios staticlib carries wgpu-Metal.
- **Native MXFP4 decode** (OCP Microscaling FP4,
  compressed-tensors "mxfp4-pack-quantized" — Kimi-K3 experts): E2M1
  nibbles + per-32-group E8M0 scales decode straight into the normal
  quantize path; E8M0 NaN refuses loudly. Validated on a real Kimi-K3
  expert fetched by HTTP Range and by an exact synthetic roundtrip.
- **Big-core detection on EAS-less kernels**: when
  `cpu_capacity` is absent, the pool sizing AND the worker affinity
  pin fall back to `cpufreq/cpuinfo_max_freq` — same cluster
  ordering, so the 62.5% big-core rule keeps working.

### Fixed
- `moe-defrag` now slices the noaux_tc selection bias
  (`mlp.expert_bias`) with its experts and accepts F16 router rows —
  a renumbered expert used to read another expert's bias on
  Kimi/DeepSeek-V3/LFM2-class routers. Gated on Kimi-Linear-48B:
  27.7 → 17.7 GB (−36%), held-out code ppl +2.7%, decode ×2.3 on a
  24 GB MacBook (the specialist fits the page cache).

## [0.5.29] — 2026-07-28

### Added
- **DeepSeek-V2 MLA** (E12): latent attention executed as
  expand-to-MHA — per-token latent projection, K heads laid out
  [rope|nope] with the DeepSeek pair-interleave undone at convert, V
  zero-padded to the K head dim and sliced before O; YaRN mscale²
  softmax-scale correction. Gated on DeepSeek-V2-Lite (ppl 8.78).
- **gemma-4 MoE 26B-A4B** (E13b): dual-branch `DenseMoe` FFN — dense
  branch from the normed input plus expert branch from the RAW
  residual through its own norm sandwich; softmax→top-8→renorm router
  with per-expert scales, its scale-less input gain folded into the
  projection columns at convert; dual-geometry attention (sliding GQA
  hd=256 + every-6th global MQA hd=512). Gated by scorer/decoder
  parity: the scorer reproduces the model's own greedy tokens 40/40.
- **Kimi Delta Attention (KDA)** — Kimi Linear / Kimi-K3 linear mixer:
  delta rule with a PER-CHANNEL log decay (diagonal, vs GDN's
  per-head scalar), separate q/k/v projections each behind its own
  causal short conv, low-rank decay stage, sigmoid-gated output
  RMSNorm; both decay-gate formulas (standard softplus and the K3
  lower-bound sigmoid). Validated against a literal port of the FLA
  reference kernels; **Kimi-Linear-48B-A3B gated end-to-end** (98 GB
  streamed → 27.7 GB q4t on a MacBook, coherent generation).
- **Kimi-K3 machinery**: compressed-q MLA (q_a→rms→q_b), the `situ`
  activation, MLA NoPE (full-attention layers apply no rotary — the
  KDA layers carry position). K3-only pieces with no public modeling
  reference (mxfp4 packing, `attn_res_block_size` residual streams,
  latent MoE, MLA output gate) refuse with named errors.
- **tiktoken → tokenizer.json in Rust**: Kimi ships a tiktoken rank
  table instead of tokenizer.json; the converter synthesizes a
  standard one — byte-level BPE vocab plus the merge list RECOVERED
  from the ranks (transformers' algorithm), specials from
  `added_tokens_decoder`. 163k-entry table converts in ~320 ms.
- **MiniCPM3** — the compressed-q gate carrier: `scale_depth`/√L
  residual scaling folded into o_proj/down_proj at convert,
  `scale_emb` via the embedding multiplier, `dim_model_base` logit
  scale as a new `logit_multiplier` header field (the head is tied to
  the embedding — the divisor cannot be baked into the shared
  tensor), and longrope's per-dim short factors as
  `rope_freq_factors` dividing inv_freq at load (they are the TRAINED
  rope inside the native window — nothing like phi's ≈1 factors).
- **Streaming hub convert**: hub checkpoints convert one shard on
  disk at a time (fetch → process → delete) — a 98 GB release
  converts on a laptop whose free disk only fits the output plus one
  shard.

### Fixed
- Teacher-forced scorers double-applied the gemma final-logit softcap
  in the sequential branches (`lm_head_forward` already caps) —
  tanh∘tanh flattered every reported gemma-class ppl; branches now
  agree within int8-activation noise.
- The fused-pair prefill cached RAW V on v-norm architectures
  (gemma-4): q/k were normalized, V was not — pair prefill diverged
  from singles (argmax parity 28/40 → 40/40). Regression-tested
  against two singles.
- Pair prefill dispatched dual-branch FFNs into an `unreachable!`;
  models whose layers have no pair arm (MLA, KDA) now fall back to
  the single-position path instead of panicking.
- gemma tokenizer.json declares `<bos>` only as an added token —
  detect it there and set add_bos, or scoring ran bos-less.
- DeepSeek MLA rope pairs are interleaved in the checkpoint (view
  d/2,2 → transpose): the converter stores rope dims even-first so
  the runtime's half-split rotation reproduces their math; the
  interleave is correctly SKIPPED for half-split (MiniCPM3) and NoPE
  (Kimi) families.

## [0.5.28] — 2026-07-27

### Added
- **`cortiq moe-mask`** — the runtime-switchable twin of `moe-defrag`:
  bakes a task's expert restriction as a first-class task mask (new
  optional expert-bitfield area in the masks section, spec §5) instead
  of cutting the file. The full expert set stays on disk; `run --task
  <name>` narrows MoE routing to the mask's experts — one file, many
  specialists. Gated: decode through a baked mask is token-identical
  to the equivalent `CMF_MOE_MASK` runtime restriction.
- **`cortiq sign`** — detached model signing: Ed25519 over the file's
  SHA-256 written to `<model>.sig` (spec §8.2); `cortiq verify` checks
  it automatically when present. Authenticity on top of the format's
  integrity hash chain, no container rewrite.
- **`cortiq compact`** — native-Rust port of the container compactor:
  reclaims dead directory/header tails left by append-only skill
  growth, streaming payloads from the source mmap.
- `moe-defrag` writes an honest provenance block
  (`provenance.moe_defrag`: tool, cover, stats hash, kept_per_layer)
  and embeds the routing B-field remapped to the new expert numbering —
  `--stats` becomes optional when re-defragging a specialist tighter.

### Changed
- Spec synchronized with the implementation: dtypes 13 (`q1s`) / 14
  (`q1t`) fully specified, MoE expert defrag contract (§11.1), pipeline
  containers (§12), expert role-contiguity SHOULD (§2.2), sparse index
  marked deprecation-pending (§7); the RU/ZH specs — a whole section
  behind — brought level with EN.

## [0.5.27] — 2026-07-27

### Added
- **`cortiq moe-defrag` — carve a task specialist out of a MoE model.**
  MoE expert usage turns out to be strongly task-conditional (measured
  on KAT-Coder 34.7B-A3B: the top-64 expert sets for code vs prose
  overlap with Jaccard 0.25 — near-disjoint), so a model serving ONE
  task carries hundreds of experts it never routes to. The pipeline:
  run the task's representative corpus once with `CMF_MOE_STATS=f.json`
  (per-layer expert-selection counts), then
  `cortiq moe-defrag model.cmf --stats f.json --cover 0.95 --output
  specialist.cmf` keeps, per layer, the smallest top expert set
  reaching that fraction of the routing mass, renumbers the kept
  experts into a contiguous prefix, slices the router's rows to match
  and drops the rest from the file. Softmax renormalizes over the kept
  set. Measured on KAT-Coder, code-calibrated at 95% cover, on an M4
  24 GB: **19.6 → 12.7 GB (−35%)**, held-out code perplexity 5.058 →
  5.198 (+2.8%) — and because the specialist now fits the machine's
  memory where the full model paged, decode goes **7.6 → 13.7 tok/s
  (×1.8)** and prefill **6.1 → 20.0 tok/s (×3.3)**.
- **`CMF_MOE_MASK=<stats.json>`** (+ `CMF_MOE_MASK_COVER`, default
  0.9): the same expert restriction applied at RUNTIME, no file
  rewrite — selection happens over the allowed set only. Use it to
  ppl-gate a mask before committing to the physical defrag (the two
  are semantically identical; measured ppl matches to 3 digits).
- `CmfModel::write_ref` (+ `TensorSpecRef`): container rewrite with
  borrowed payloads sliced from the source mmap — a 19.6 GB model
  repacks in 94 s without materializing its tensors in RAM.

### Changed
- MoE expert lists now enumerate by tensor presence up to the header
  count (a defrag'd layer keeps fewer than `arch.moe.num_experts`);
  the router's row count must match the expert count, and `top_k`
  clamps to it. Files with the full expert set load exactly as before.

## [0.5.26] — 2026-07-27

### Changed
- **`cargo install cortiq-cli` now includes the GPU backend by
  default.** The `gpu` feature (wgpu → Vulkan / DX12) is on by default
  for the CLI crate — a bare install from crates.io previously built
  CPU-only and silently missed Vulkan, while the release binaries had
  always shipped with it. `--no-default-features` restores the
  CPU-only build; native Metal on macOS was and remains always in.

## [0.5.25] — 2026-07-27

### Added
- **Routed MoE inside the whole-token GPU graph** (wgpu / Vulkan &
  DX12). A MoE layer no longer breaks the one-submit-per-token decode
  graph: the router matvec, the shared-expert gate, the top-k
  selection, the fused gate+up+SiLU over every selected expert and the
  weighted down-projection all execute on-device, in one compute pass
  per layer. Expert weights live in per-layer concatenated buffers
  (the always-on shared expert rides as the trailing block, pinned by
  the select kernel with its sigmoid weight), counted against the
  usual VRAM budget. The select kernel is fully parallel — k rounds of
  an argmax reduction with lowest-index tie-breaking that matches the
  CPU scan on routing decisions; the serial one-thread top-k it
  replaces cost 22 ms/token at k=8 across 40 layers. Scope: softmax
  routers with a shared expert and q4t expert weights, ≤256 routed
  experts, top-k <16 (the KAT-Coder / Qwen3.6-MoE class);
  sigmoid/biased routers and `CMF_MOE_TAU` keep the CPU path.
  Measured on KAT-Coder-V2.5-Dev (34.7B-A3B) on an RTX 5090: decode
  **32.8 tok/s steady vs 14.4 on the host's 32-core CPU (2.3×)**,
  15.6 ms/token forward, output token-coherent. A step-by-step
  walkthrough from GGUF download to GPU decode on both Vulkan and
  Metal is in [docs/KAT_CODER.md](docs/KAT_CODER.md).
- **q4_tiled MoE expert blocks on both per-op GPU backends** (Metal +
  wgpu) — MoE models whose experts quantize to q4t now qualify for the
  per-op expert offload path (previously q1-only), with the runtime
  probe arbitrating as usual.
- `CMF_GRAPH_PROF=1` now also prints the caller-side total per token,
  so graph-build cost is visible next to encode and submit+readback.

### Fixed
- **GPU-vs-CPU probe verdicts now compare per-arm minima** instead of
  means. A first CPU op measured mmap-cold (page-fault storm, ~3×
  steady state) could poison the CPU arm's mean and lock a losing GPU
  path for the whole process; minima measure honest steady state.
- Uploading many large weight buffers before the first submit no
  longer transiently doubles memory (the staging belt is flushed per
  MoE layer) — fixes a device OOM on discrete cards when a 17 GB
  expert set was staged all at once.
- `import-gguf --quant` help text now lists the full codec set
  (`q4t`, `q1` were accepted but undocumented).

## [0.5.24] — 2026-07-27

### Added
- **qwen35moe GGUF import** — `cortiq import-gguf` now handles the
  Qwen3.6-MoE / KAT-Coder class (GDN linear-attention hybrid +
  256-expert MoE + shared expert) natively in Rust, instead of
  refusing all SSM hybrids. The layer schedule is derived from tensor
  presence; the 3-D routed-expert tensors split into per-expert
  matrices; and every llama.cpp storage convention is undone on
  import (the baked +1 in RMS norm weights — except the GDN gated
  norm, whose weights live near 1 naturally; `ssm_a` stored as
  −exp(A_log); the tiled V-head order on every V-indexed tensor,
  including the out_proj columns). GGUF files are memory-mapped (a
  21 GB MoE file imports on a 24 GB machine) and tied-embedding
  GGUFs work. Measured on KAT-Coder-V2.5-Dev (34.7B-A3B, Q4_K_M →
  q4t): a 32-core EPYC-class CPU decodes at **16.6 tok/s where
  llama.cpp does 4.7 on the same file — 3.5× faster**; `--o1 all`
  runs the whole model O(1)-in-context (30 of 40 layers are already
  linear) and cuts KV+state at 4K context from 238 MB to **83 MB**.
- **Adaptive MoE routing** (`CMF_MOE_TAU=0.x`, opt-in): keep the
  smallest prefix of the router's top-k whose renormalized mass
  reaches τ — confident tokens touch 1–2 experts, flat ones keep all
  k. MoE decode is memory-bound (every routed expert streams its
  three matrices per token), so skipped experts are skipped weight
  traffic. Preliminary numbers on KAT (M4): τ=0.9 decodes **12%
  faster at better perplexity than the model's own fixed top-8**
  (trailing near-zero experts contribute mostly noise); τ=0.8 is
  +58% at a modest quality cost and beats fixed k=4 on both axes.
  `CMF_MOE_TOPK=N` provides the fixed-k variant. Defaults untouched.
- **Bring-up diagnostics**: `CMF_DEBUG_LAYERS=1` prints per-layer
  hidden-state rms/max with layer kinds, and the `cmpcmf` example
  numerically diffs two `.cmf` files worst-cosine-first — together
  they turned a "healthy dynamics, garbage output" import bug into a
  one-tensor pinpoint.

## [0.5.23] — 2026-07-26

### Added
- **Text-to-image on Vulkan / DX12 (wgpu)** — the DiT's quantized
  GEMMs now run on every wgpu adapter (NVIDIA / AMD / Intel desktop
  cards, Adreno / Mali phone GPUs), not just Apple Metal. The WGSL
  `q4t_mul_mm` is the register-blocked cousin of the Metal kernel
  (18-byte tile decode in the W staging; parity on an RTX 4090:
  5.2e-6 vs an exact f64 reference), and the SwiGLU FFN runs fused —
  w1/w3/silu·u/w2 as four passes in ONE submission with one readback,
  because on discrete cards the per-op submits and the PCIe round
  trips of the intermediates dominate the GEMM itself. Weights stay
  cached in VRAM. The same per-process CPU-vs-GPU probe and
  contention kill-switch gate the path everywhere: a phone GPU that
  loses simply keeps the CPU arm — enabling the GPU never makes
  generation slower.
- **`cortiq_imagine` in the C FFI** (cortiq-ffi): text → interleaved
  RGB8 into a caller buffer, with a per-step progress callback — the
  entry point mobile apps need. `guidance ≤ 1` disables CFG and
  halves the work (the right default on phones); weights stream from
  the mmap, so peak RSS stays far below the model size.

### Performance
RunPod RTX 4090 (Vulkan) vs the same pod's 32-core CPU, 30 steps,
CFG 4, the one 3.2 GB q4t file:
- 512×512: **454 s** fused GPU / ~700 s per-op GPU / ~960 s CPU
- 256×256: **147 s** GPU / 222 s CPU
Renders are visually identical to the CPU path. The remaining wall on
discrete cards is CPU-side attention and the portable f32 GEMM — the
next port targets.

## [0.5.22] — 2026-07-26

### Added
- **VAE decoder on the Metal GPU**. conv2d runs as an implicit GEMM —
  the receptive field is gathered straight from the NCHW image inside
  the kernel's staging, where the CPU path materializes a ≥2 GB im2col
  patch matrix per high-resolution conv (that matrix, not the GEMM,
  was the VAE's wall). Whole resnet blocks execute in one command
  buffer (new GroupNorm reduce/apply kernels with SiLU fused, residual
  add on-device), and the nearest-2× upsample is fused with its
  following conv so only the small pre-upsample image is uploaded.
  Conv/norm weights upload once per process. VAE decode on an M4:
  512px **7.8 → 2.9 s**, 1024px **33.4 → 14.7 s**; renders visually
  identical (parity 9.3e-4 vs the CPU conv, pixel drift unchanged).
- **Flash attention for the DiT** — experimental, opt-in
  (`CMF_DIT_FLASH=1`): online softmax, no n×n scores in device
  memory, essentially exact (3.4e-8 vs an f64 reference). The V2
  kernel loads operand blocks straight from device memory and runs
  its KV loop with zero threadgroup barriers, but still trails the
  default GEMM attention chain on M4 (15.5 vs 12 ms at 512px shapes,
  270 vs 124 ms at 1024px) — the measured dead ends are documented in
  the gate comment, and the default path is unchanged.
- **GPU micro-bench harness** (`CMF_BENCH=1 cargo test --test
  gpu_q4t_bench`): the q4t GEMM at the Lumina FFN shape, the
  attention chain at 512px/1024px sequence lengths, and the VAE
  decode (`CMF_VAE_BENCH_HW` picks the resolution). Written for a
  noisy machine: alternate A/B runs, trust medians.

### Performance
- 256×256 / 30 steps / CFG 4 now renders in **~37 s** end to end on
  an M4 (0.5.20 CPU baseline: 164 s). The 512px render is VAE-bound
  no longer; the remaining wall is the q4t GEMM itself, measured at
  ~75% of the device's practical fp32 peak (a grid swizzle and a
  pre-transposed K both landed inside noise — the X panel already
  lives in the SLC).

## [0.5.21] — 2026-07-25

### Added
- **Text → image, end to end** (`cortiq imagine`): a native Rust
  pipeline for **Lumina-Image 2.0 (2.6B)** — Gemma-2-2B prompt encoder,
  Next-DiT flow-matching denoiser, FLUX VAE decoder — each with a numpy
  parity reference on the real weights (rel/abs max|Δ| 1.4e-4 / 2.1e-5 /
  6.6e-6). CFG with per-row norm rescale, σ′=6σ/(1+5σ) shift schedule,
  P6 PPM output.
- **`cortiq imagine-pack`**: folds a diffusers tree into ONE quantized
  `.cmf` (text encoder + DiT + VAE + tokenizer + configs) — 19 GB →
  **3.2 GB**. Projections q4t (default) or q8; AdaLN modulation and
  embeddings stay q8, VAE f16, norms f32. The runtime runs the
  quantized projections straight off the mmap.
- **DiT on the Metal GPU**: every modulated DiT block executes as one
  command buffer — norms/modulation, q4t GEMMs, qk-norm + 3-axis RoPE,
  all-heads attention (scores → row softmax → P·V), and the SwiGLU FFN
  all device-resident; only the hidden state crosses the CPU boundary
  (~10 MB/block instead of ~100 MB over ~7 roundtrips). The new
  `q4t_mul_mm` kernel decodes the 18-byte tiles inside the GEMM's
  K loop — the two-pass dequant variant was bandwidth-bound on ~2.8 GB
  of scratch re-reads per FFN-shaped op. The CPU/GPU probe gained a
  wide-batch class (prompt-encode and DiT batches have opposite
  winners in the same process), and a work-proportional contention
  kill-switch (cold PSO builds exempt) drops to CPU when another
  process owns the device.
- `CMF_DIT_PROF=1` — per-stage wall-time profile of the denoiser,
  dumped when the model unloads.

### Performance
M4, 30 steps, CFG 4, the one 3.2 GB q4t file; CPU/GPU renders visually
identical (pixel drift ≤ 10/255 at 512px):
- 256×256: **48 s** GPU / 79 s CPU-only
- 512×512: **161 s** GPU / 322 s CPU-only
- 1024×1024 is now practical: the DiT forward takes 13.6 s at 4136
  tokens on the block graph.
The CPU DiT path is pool-parallel end to end (bit-exact — same-seed
renders are byte-identical to the serial code).

### Fixed
- Gemma tokenizer picked `<s>` (id 204) as BOS instead of `<bos>`
  (id 2) — both live in added_tokens and the scan order chose the
  wrong one. BOS now comes from the post_processor template; golden
  test against HF tokenizers.
- A stale probe cold-flag could permanently disarm the GPU contention
  kill-switch on a thread, and a first-use pipeline compile counted as
  device contention — cold one-off costs are now exempt everywhere.

## [0.5.20] — 2026-07-25

### Fixed
- **Mobile GPU ~75× slower than the CPU**: 0.5.19 made the wgpu
  whole-token graph both correct and default-on everywhere, but tiled
  mobile GPUs (Adreno/Mali) drain their pipeline at every barrier and
  the ~300-dispatch graph collapsed to ~0.2 tok/s. The graph now **races
  the normal path** on integrated adapters at generation granularity:
  generations alternate arms, per-token wall times accumulate, and the
  faster side wins for the process — a fast phone GPU keeps the graph, a
  slow one costs a single discarded token (the first graph token bails
  immediately when it is already >4× the measured CPU pace). Discrete
  adapters and GDN hybrids trust the graph as before;
  `CMF_GPU_WGPU_GRAPH=1/0` still forces either way.

## [0.5.19] — 2026-07-25

### Fixed
- **Mobile GPU decoded garbage**: the wgpu attend kernels need 33 KB of
  workgroup memory, but phone GPUs (Adreno/Mali) and wgpu-on-Metal cap it
  at 32 KB — the invalid pipeline silently turned attention into a no-op
  (slow AND wrong). Stride-129 kernel twins (16.5 KB) now serve
  `head_dim ≤ 128` on every device; `head_dim > 128` models fall back to
  the CPU cleanly on 32 KB devices; and pipeline validation errors now
  fail GPU init into an honest CPU fallback instead of corrupting output.

## [0.5.18] — 2026-07-25

### Fixed
- **wgpu whole-token graph never engaged from the CLI**: the gate's default
  read only the FFI toggle (`cortiq_set_gpu`), so `CMF_GPU=1` on discrete
  Vulkan/DX12 cards silently ran the slow per-op path. The graph now
  defaults ON whenever the wgpu backend is active. RTX 4090 decode:
  Bonsai-27B q1 (GDN hybrid) **5.2 → 40.2 tok/s (×7.7)**, Bonsai-1.7B q1
  65 → 154 tok/s, Nanbeige4.2-3B (Looped Transformer) 10.6 → 30.8 tok/s —
  greedy output token-identical to the CPU path on all three.
- **q4_tiled on the wgpu graph produced garbage**: `Q4Tiled` and `Q4Block`
  shared graph codec kind 2, so 18-byte interleaved tiles were fed to the
  split-layout `q4b_matvec` shader. `Q4Tiled` is now kind 5 with its own
  `q4t_matvec` WGSL kernel (u16-assembled tile reads).
- clippy `erasing_op` in the wgpu GDN ring-size expression
  (compiled only under `--features gpu`).

### Added
- **wgpu attend depth work**: vec4 K/V/Q loads (+12% short-context decode)
  and split-K flash-decoding past 256 cached positions — one 128-position
  chunk per workgroup plus a log-sum-exp merge in the same compute pass.
  4090, 1.7B q1: ctx1024 47 → 99.5 tok/s (×2.1), ctx2048 94.9 vs CPU ~40.
- **Metal whole-token graph: Q4Tiled** — new `q4t_matvec` MSL kernel
  (ushort tile reads, parity with the q4b kernel); q4t models used to
  silently fall off the graph.
- **CPU kernels**: ARM 1×4 SDOT blocking for q4_tiled (prefill GEMM ×2.1
  on Apple Silicon, mirroring the ×2.1 EPYC result), fused ternary pair
  `q1t_matvec2` (×1.83 on the MTP verify path), fused `silu(gate)·up` for
  q4_tiled pairs (+7% on AVX2).
- **AVX-512 VNNI tile kernels** for q4t/q4b/q1/q1t (`vpdpbusd`, 256-bit VL,
  bit-identical sums), default ON where VNNI exists — measured on Zen 4
  (7950X): q4t +8%, q1 +6%, q4b +4%. `CMF_VNNI_TILES=0` opts out.
- **`skill bake`**: `--target-sparsity`, `--l1-aggression`, `--ffn-align`
  (default 32 — keeps the defragged FFN on grouped codecs and SIMD fast
  paths) and `--uniform-inter` (one FFN width across layers, required by
  the whole-token GPU graphs).

## [0.5.17] — 2026-07-23

### Added
- **Sampler-Level Token Suppression (`suppress_tokens`)**: Added `suppress_tokens: Vec<u32>` field to `SamplerConfig`. Suppressed tokens have their logits set to `-infinity` prior to sampling, preventing models from generating banned initial tokens (e.g. `<think>`) on CPU/GPU.

### Fixed
- **Reasoning / Thinking Suppression**:
  - Implemented token logit suppression for reasoning tokens (`<think>`) in `cortiq-server` when `enable_thinking=false` or `think_budget=0`, forcing immediate direct answer generation in 0.1s without wasting completion tokens on thinking.
  - Added stream and non-stream `<think>...</think>` block filtering fallback in `cortiq-server`.
  - Added `chatml_fallback_opts` thinking suppression support to `Tokenizer` when no custom Jinja template is embedded.

## [0.5.16] — 2026-07-23

### Fixed
- **Reasoning / Thinking Suppression**: Improved chat template `enable_thinking=false` prefill handling in `cortiq-engine` tokenizer to match `assistant` markers without requiring a trailing newline. Fixes reasoning mode suppression for ChatML models like Nanbeige 4.2 / Qwen 3.5.

## [0.5.12] — 2026-07-23

### Added
- **Looped Transformer GPU acceleration** (Metal, Apple Silicon): both loop
  iterations now execute in a single Metal graph submission with the
  `loop_final_norm` applied on-device via `encode_loop_norm` (RMS norm + blit).
  Eliminates the CPU round-trip at loop boundaries. Nanbeige4.2-3B Q4: 5.6 →
  18.6 tok/s steady decode (3.3×), TTFT 5.2 → 1.8 s (2.9×).
- **GPU graph prefill for looped models**: `graph_prefill_preferred()` returns
  true for `loop_final_norm` models on macOS — each prompt token goes through
  the same device-attend graph as decode, doubling prefill throughput.

### Fixed
- **GPU loop_final_norm insertion**: the `continue` after `q1_graph_gpu` /
  `chunk_run_gpu` returns no longer skips the per-loop norm — the norm is
  applied either on-device (fused graph) or on CPU (fallback) before the
  next loop iteration.
- **Clippy**: resolved all CI errors — `div_ceil`, `needless_borrow`,
  `needless_range_loop`, missing struct fields in tests.

## [0.5.11] — 2026-07-23

### Fixed
- **Looped Transformer prefill**: `loop_final_norm` was only applied in the decode
  path (`forward_layers_upto`) but missing from `prefill_batch` and `forward_pair`
  (MTP speculative). This corrupted the KV cache at loop boundaries during prompt
  processing, producing garbage output for Nanbeige4.2-3B. Now all forward paths
  apply the per-loop final norm correctly.
- **GPU graph guards**: `q1_graph_gpu`, `chunk_run_gpu`, and `try_token_graph_wgpu`
  now refuse looped models (`loop_final_norm=true`) — the flat layer graph cannot
  express mid-stack norm insertion. Falls through to the correct CPU path.

### Added
- **`enable_thinking` fallback**: Templates that ignore `enable_thinking` (e.g.
  Nanbeige/Qwen-legacy) get `</think>\n\n` injected after `assistant\n` when
  thinking is explicitly disabled — the model answers directly without reasoning.

## [0.5.10] — 2026-07-22

### Fixed
- **Metal GPU Q4Block matvec**: Fixed nibble extraction order in `q4_dot8_fast`
  and `q4_dot8_half` — the v0.5.7 ILP refactor swapped lo/hi nibble lanes,
  producing garbage output for all Q4Block models on the whole-token graph path.

## [0.5.9] — 2026-07-22

### Added
- **Looped Transformer support (Nanbeige 4.2)**: Native `num_loops` + `loop_final_norm`
  architecture fields. The 22-layer Nanbeige4.2-3B re-applies its layer stack twice
  (44 virtual layers) with per-loop final normalization — 4.17B effective parameters
  from 2.1B physical weights. Conversion, inference (CPU + Metal GPU), and O(1)
  Nyström attention all work with looped models.
- **Metal GPU whole-token graph for looped models**: `q1_graph_gpu` iterates
  `total_layers()` (num_layers × num_loops) with per-loop final-norm insertion,
  device-attend KV mirror handles the growing cache across loops.

### Performance (Nanbeige4.2-3B, Apple M4, CMF_GPU=1)
- Q8 decode: **13.2 tok/s** (92% of theoretical bandwidth limit)
- Q4 decode: **20.4 tok/s** (best throughput, 2.4 GB model)
- O(1) mode: **10.2 tok/s constant** at any context (vs 2.8 tok/s exact at ctx=2048 — ×3.7 speedup)
- Q8 GPU prefill: **211 tok/s** (chunk graph)

## [0.5.7] — 2026-07-21

### Added & Optimized
- **Metal GPU Shader Optimizations (Q4 & Q8)**: Implemented 4-way ILP unrolling and register activation vector caching (`float4 xv[8]`) in `q4b_matvec`, `q8_matvec`, and `q8_matmat`, achieving up to **+21.9% decode speedup** on Apple Silicon (M4).
- **Q1T CPU Performance**: Added zero-stack bitwise register unpacking (`q1t_unpack_reg_u64s`) and 2-way ILP unrolling along with macOS physical P-core auto-discovery via `sysctlbyname("hw.perflevel0.physicalcpu")`, yielding **14.85 tok/s** on Bonsai-8B (**8.25x speedup** over single-thread baseline).
- **Quantization Parity & Verification**: Verified 100% text generation accuracy and coherence across Q1T (1.58-bit), Q4 (4-bit), VBIT (4.25-bit), and Q8 (8-bit) models.

## [0.5.5] — 2026-07-21

### Fixed
- **GPU Metal/WGSL**: Fixed MSL compilation crash caused by invalid `packed_uint` memory access in the `q1t_matvec` kernel which was forcing a silent fallback to CPU.
- **WGSL Backend**: Replaced undefined `pow3t` usage with `Q1T_LUT` table in `q1t_matmat`.
- **CPU Path**: Resolved vector allocation bottlenecks by reusing thread-local buffers (`PRESCALE_BUF`), dramatically improving inference speed.

## [0.5.3] — 2026-07-21

### Fixed
- Fixed the global GPU toggle: `cortiq_set_gpu(bool)` now correctly enables/disables the `wgpu` and `metal` device initializers. Previously they ignored the toggle because the backend selection only checked `CMF_GPU`.

## [0.5.2] — 2026-07-21

### Added
- **Mobile GPU Toggle**: Added `cortiq_set_gpu(bool)` to the FFI C ABI to allow mobile apps (e.g. Flutter) to enable/disable the discrete Vulkan/Metal graph dynamically at runtime before loading a model.

## [0.5.1] — 2026-07-21

### Added
- **GPU Metal optimizations**: ported fused `add_rmsnorm` from Vulkan.
- **Metal `TokenGraph` Q8 support**: `q8_row` tensors are now supported natively in the Metal decode graph, eliminating CPU fallback.
- **CPU `add_rmsnorm` fusion**: integrated residual addition and RMSNorm into a single SIMD pass (`add_rmsnorm_fused_into`), reducing memory bandwidth overhead.

### Added

- **Whole-token wgpu decode graph on discrete GPUs (Vulkan / DX12 / Metal).**
  The entire layer stack for one decode token is encoded into a single command
  buffer with the hidden state resident in VRAM and exactly one readback per
  token — covering q1 / q8 / q4_tiled / q1t projections and Gated-DeltaNet
  attention hybrids (Bonsai-27B, Qwen3.5), with the final RMSNorm + lm_head
  folded into the same submit so the graph hands logits straight to the sampler.
  Opt-in via `CMF_GPU_WGPU_GRAPH=1`; token-identical to the CPU f32-activation
  path. Ships portable WGSL kernels (rmsnorm, RoPE + q/k-norm, flash-decode GQA
  attention, GDN conv + delta-rule step, 1-bit and int8 matvecs).

### Changed

- **Blob laid out in execution order.** The converter now writes tensors in the
  order the engine touches them (embed → per-layer: norm/attn/norm/router/experts/
  ffn → final norm → lm_head → mtp → tail), with each layer's — and each MoE
  expert's — tensors contiguous. The kernel's up-front `madvise(WILLNEED)` readahead
  now streams the file in the same order the forward pass consumes it, so page
  faults are hidden behind compute instead of thrashing. Byte-for-byte identical
  weights; only their on-disk position changed. Readers are unaffected.
- **Large tensors are page-aligned.** Tensors ≥ 16 KB are aligned to 4096 in the
  blob (was a uniform 64 B). Cold skill / MoE-expert / mask weights now sit on
  their own page(s), so "unused weights cost 0 RSS" holds at page granularity.
  Small tensors keep the 64 B packing (no size bloat). `4096 % 64 == 0`, so
  existing readers accept the files unchanged.

### Performance

- **~2× faster GPU decode on 1-bit models (RTX 4090, Vulkan).** A 16-way
  shared-memory bank conflict in the q1 matvec's activation tile was inflating
  the FFN kernel ~8× (all 16 lanes of a row hit the same 4 banks). Padding each
  32-column group to 33 slots spreads them across 16 distinct banks; identical
  math and accumulation order, so still token-identical. Bonsai-27B q1 decode
  ~18 → ~36 tok/s pure decode; the whole-token submit halved (51 → 25 ms).
- **Token-invariant graph state cached across decode tokens.** Per-layer norm
  weights, the GDN f32 in-projections (~63 MB re-uploaded every token), q8 row
  scales, and matvec param uniforms are now uploaded once and reused, cutting
  per-token host work from ~33 ms to ~1 ms and re-upload traffic to zero.
- **Independent projections share one compute pass.** QKV, the GDN in-projection
  (qkv/z/a/b), and FFN gate/up — all reading the same normed hidden — are issued
  in a single compute pass so the GPU overlaps them instead of draining between
  per-op barriers (+5–8%, token-identical).
- **Model open touches less memory.** The in-memory tensor directory is now indexed
  by a 64-bit hash of the tensor name (with a collision-safe overflow list) instead
  of a `String`-keyed map, so opening a model no longer allocates a copy of every
  tensor name. Lookups verify the full name on hit, so there are no false matches.

## [0.4.1] — 2026-07-19

### Added

- **`cortiq_set_options` gains `enable_thinking`** (C FFI) — a sticky per-handle
  flag for reasoning-model chat templates (Qwen3/3.5). `false` makes the model
  answer directly with no `<think>` block; `true` re-enables it; absent or
  `null` leaves the current value untouched. Lets embedders (the CMF Mobile app)
  expose a "disable thinking" toggle without a bespoke API. The `cortiq_chat` /
  `cortiq_chat_messages` render path now honors it.

## [0.4.0] — 2026-07-19

Training-free **q1t** ternary post-training quantization — take an ordinary
checkpoint to ~2.25–3.5 bits/weight (below `q4`) with no retraining — and full
GPU acceleration for it on **both** engine backends: native Metal and wgpu
(Vulkan / DX12 / Intel). On a 14.8B GDN-hybrid the q1t model is 6.27 GB (−25 %
vs `q4`) and, on the GPU, *faster* than the same model in `q4` on the CPU:
decode 3.9 tok/s, TTFT 6.0 s, PPL identical to the CPU path.

### Added

- **q1t codec** (`TensorDtype::Q1T`) — per 32-group ternary `{−s,0,+s}` packed
  base-3 (5 values/byte → ~2.25 bpw) with a sparse per-row outlier overlay
  `[u32 row_ptr[rows+1]][(u16 col, f16 val)]` (4 B/outlier, no binary search).
  Built on error-feedback transfer: preserve the layer output `W·x`.
- **`quantize-gptq` command** — a calibration-driven, training-free path
  (`CMF_GPTQ_TERNARY=1`): two-field outlier mask (`|W|·RMS(x)`), a closed-form
  per-row output-stabilising rescale (*докрутка*), and a keep-precise skip-list
  (`CMF_GPTQ_SKIP`, `CMF_GPTQ_DOWN_KEEP`). Streams one tensor per worker;
  diagonal Hessian capture fits a 12B.
- **q1t CPU kernels** — fused sign-LUT decode (no per-weight base-3 divide),
  int8 SDOT on **ARM dotprod and x86 AVX2**, a u64-store group unpack, and a
  `value·x` overlay correction. Decode + batched prefill both accelerated;
  `CMF_SDOT=0` keeps the exact f32 path.
- **q1t GPU (Metal)** — `q1t_matvec`/`q1t_overlay` (full-precision decode),
  `q1t_mul_mm` register-blocked prefill GEMM, and integration into the
  **whole-token GPU graph** so a q1t decode token runs entirely on-device.
- **q1t GPU (wgpu)** — WGSL `q1t_matvec` + `q1t_overlay`, `q4b_matvec`, and the
  `q1t_mul_mm` prefill GEMM + `q1t_overlay_mm`, with weights resident in VRAM.
  q1t/q4 now GPU-accelerate on NVIDIA / AMD / Intel via Vulkan / DX12.
- **`q4_block` GPU kernels** (Metal `q4b_matvec`, wgpu `q4b_matvec`) — a precise
  4-bit weight (e.g. `down_proj`, `lm_head`) stays on the GPU without
  ternarizing.

### Changed

- The whole-token GPU graph's projection dispatch (`proj_abs`/`encode_proj`)
  now accepts **Q1, Q1T or Q4-block** (was Q1-only). Consequence: **q4 models
  get the whole-token GPU decode path too** — 12B `q4` decode 3.0 → 5.6 tok/s
  on an M4, where before `q4` had no GPU kernel at all.
- `dequant_q1t` takes `(rows, cols)` (like `dequant_q8_row`/`vbit`) for the
  per-row overlay.

## [0.3.12] — 2026-07-18

LFM2-MoE support: the LiquidAI **LFM2.5-8B-A1B** hybrid — short-convolution
mixers, a sparse Mixture-of-Experts FFN, and a handful of full-attention
layers — converts and runs natively. Coherent generation verified
end-to-end (q4, `<think>` reasoning + correct answers).

### Added

- **LFM2 / LFM2-MoE architecture** (`lfm2_moe`). A new `ShortConv` token
  mixer (`AttnKind::ShortConv`, `LayerType::ShortConv`): the gated short
  convolution `out_proj(C ⊙ conv1d(B ⊙ x))` with a causal depthwise
  kernel and a per-channel ring state kept in the layer's linear state —
  decode and chunked prefill share one path, verified bit-identical. The
  full-attention layers reuse the existing per-head qk-norm → RoPE path
  with no new code.
- **Sigmoid MoE routing** (DeepSeek-V3 `noaux_tc` family): a shared
  `moe_route` scores each expert with a sigmoid, adds an optional
  per-expert selection bias (`mlp.expert_bias`) to the top-k *choice*
  only (the gathered weights stay unbiased), then renormalizes with a
  1e-6 floor and a routed scale. The Qwen softmax-over-all path is
  unchanged, bit-identical.
- **Converter** maps the LFM2 vendor tensor names onto CMF's canonical
  layout (`operator_norm`→`input_layernorm`, `conv.*`→`short_conv.*`,
  `feed_forward.wN`→`mlp.{gate,up,down}_proj`, `embedding_norm`→`norm`,
  `self_attn.out_proj`→`o_proj`, …) and reads the `lfm2_moe` config
  (`conv` → `ShortConv` layers, sigmoid routing, `conv_L_cache` kernel,
  `norm_eps`).

### Fixed

- **Chat template not bundled** when a checkpoint ships it as a sidecar
  `chat_template.jinja` (LFM2, newer Qwen3 releases) rather than
  embedding it in `tokenizer_config.json`: the downloader now fetches the
  file and the converter ignores an empty one. Without it, `run` fell
  back to a generic ChatML default that did not match the model and
  produced degenerate output.

### Changed

- `cortiq info` / `story` report conv-mixer layers distinctly (e.g.
  `24 (6 full / 18 conv)`) instead of lumping them under "linear".

## [0.3.4] — 2026-07-17

The whole token on the GPU, and the prefill on the AMX. Bonsai-27B (q1)
decode on an Apple M4 goes 5 → 10–11 tok/s with the first token 12.4 → 3.5 s;
Bonsai-1.7B goes 28 → ~75–79. On q8 (Qwen2.5-0.5B, same M4, interleaved
runs, both sides at their best measured configs) CMF now decodes faster
than llama.cpp's Metal backend and its default CPU config, within 5% of
its best CPU config, and prefills within 12% (pp512 377 → ~1030).

### Added

- **Whole-token Metal graph for q1** (macOS): full-attention layers join
  the GDN block graph. First as a sandwich — norm+QKV on the GPU, one
  sync, the CPU attends (it owns the KV cache), O+FFN encode into the
  next buffer with the following GDN run (~17 syncs/token instead of
  ~64) — and then all the way: new MSL kernels for per-head qk-norm +
  partial RoPE with gate split, KV append into per-layer shared-memory
  mirrors, grouped online-softmax attend with attention importance banked via
  `atomic_float`, and the sigmoid output gate. One wait per token. The
  CPU cache stays the owner of record — any divergence (eviction,
  rollback, a CPU-path append) re-uploads the mirror, and after each
  token the appended row replays through the normal `append` +
  importance bookkeeping. Guards fall back per-layer to the sandwich
  (`CMF_GPU_ATTEND=0` forces it; `CMF_GPU_BLOCK=0` disables the graph).
- **Early commit**: the graph submits each command buffer as soon as it
  is encoded, so the GPU crunches layer N while the CPU encodes N+1 —
  continuous submission also keeps the Metal clocks warm (measured 5.8 ms
  warm vs 8.8 ms mixed per block). The token's single `sync` waits only
  on the last buffer (queue order covers the rest).
- **Hybrid q1 prefill rides the token graph**: the chunked CPU
  prefill-GEMM is walled by the sequential scalar GDN recurrence on q1
  hybrids, so the prompt now runs position-by-position through the same
  graph as decode (Bonsai-27B TTFT 12.4 → 3.5 s). Pure-attention models
  keep the batched path, where chunk-GEMM amortization wins.
- **Prefill on the Apple matrix units** (macOS): big prefill batches
  route through Accelerate `cblas_sgemm` over dequantized f32 tiles
  (scale folded in, pool-parallel dequant, tiles stay in cache) — the
  same engine llama.cpp's `-ngl 0` prefill uses. The prefill chunk is
  platform-adaptive (512 on macOS; `CMF_PREFILL_CHUNK` overrides), and
  `CMF_ACCEL=0` opts out. Decode (M=1) never takes this path.
- **Batched causal attention for prefill**: the chunk preps and appends
  every position first, then attends per KV group in two fat GEMMs
  (scores `Q·Kᵀ` with the group's Q-heads stacked into one panel, and
  `P·V` after a causal masked softmax that zeroes the invisible tail),
  with attention importance from the masked column sums. Softmax `exp` is a
  NEON Cephes-style polynomial — scalar `expf` over a long prefill's
  ~10⁸ calls would have eaten the GEMM win. The quadratic wall is gone:
  pp1024 390 → 976 tok/s. Chunks under 32 positions and non-F32 KV
  modes keep the exact per-position order.
- **`cortiq bench --core`** — llama-bench-contract timing: greedy argmax
  without the sampler's full-vocab working copy, no repetition-penalty
  pass, no per-token confidence softmax (`Pipeline::set_confidence`).
  The default `bench` still measures the full production loop. The
  clone-free greedy argmax also lands in production for every
  greedy-with-no-penalty caller.
- q1 Metal matvec goes four rows per simdgroup with per-tile processing
  (halves the L1 activation traffic per weight byte; the earlier
  four-row attempt cached the whole x block and spilled).

### Changed

- **Numerics contract, stated plainly**: GPU-graph decode and GEMM-path
  prefill are distribution-equivalent to the CPU path (first-token
  probabilities match to ~0.3%, PPL matches) but not bit-identical on
  every prompt — floating-point reductions run in a different order.
  This was already true of every GPU offload since 0.3.3; now it is
  documented instead of implied. CPU paths remain bit-exact (21 suites +
  token-for-token golden parity).

### Measured, for the record

- llama.cpp head-to-head (Qwen2.5-0.5B q8, M4, interleaved, fresh
  processes): tg128 — theirs 165.5 tok/s at its best `-t 6`, 129.4 at
  its default `-t 4`, 150.9 on Metal; CMF `--core` 151–158. pp512 —
  theirs 1168, CMF 1017–1037; pp1024 CMF 976.
- Dead ends, measured and reverted: an XOR sign-flip in the q1 kernel
  lost 23% to the `select` chain the Metal compiler already emits
  optimally; double-buffering the prefill dequant against the sgemm
  lost ~6% (Accelerate's own threads starve); a hybrid CPU∥GPU lm_head
  split on UMA lost 15% (the runtime probe had it right all along).

## [0.3.3] — 2026-07-16

1-bit models get a real GPU: Bonsai-27B (q1) decode on an Apple M4 goes
from 2.2 to 5.0–5.8 tok/s.

### Added

- **q1 on the native Metal backend**: a two-rows-per-simdgroup matvec
  kernel over the 6-byte tiles (aligned u32 pair loads, activations hot
  in L1), q1 trios in the FFN chain, q1 jobs in the batched matvec
  (QKV / GDN mixers), and a single-matvec route for out_proj/lm_head —
  all no-copy over the mmap (UMA), GPU math in plain f32 (no A8
  activation quantization at all). wgpu refuses q1 jobs honestly until
  its WGSL kernel lands.
- **Whole-block GDN graph**: a run of consecutive GatedDeltaNet layers
  executes in ONE command buffer — rmsnorm (Qwen/Gemma), mixer, causal
  conv + silu, decay/β gates, per-head l2 norms, the delta-rule
  recurrence with gated RMSNorm, out_proj, residuals and the FFN chain —
  hidden state device-resident across the block, one sync per block of
  ~3 layers instead of ~12 per layer. Recurrent states round-trip
  through shared memory, so the CPU stays their owner and prefill / MTP /
  probe paths remain coherent by construction. Anything ineligible
  falls through to the per-layer path unchanged; `CMF_GPU_BLOCK=0`
  opts out.
- q1 ops skip the runtime probe on native Metal (`gpu::q1_force`): the
  CPU q1 kernel is load-port-bound and probe alternation itself cooled
  the device between samples. Other dtypes and backends keep probing.

### Measured, for the record

- A synchronous Metal command-buffer round trip costs ~1.3 ms while
  back-to-back submits pipeline at 0.022 ms — the wall is completion
  latency, which is why the block graph (fewer submissions) is the
  design, not faster waits. A shared-buffer "fast flag" completion
  trick was tried and reverted: flag visibility does not order other
  buffers' write-backs (parity tests passed, real decode corrupted).

## [0.3.2] — 2026-07-16

The 1-bit release: a 27B in 4.8 GB on a 24 GB MacBook.

### Added

- **`q1` (dtype 12)** — 1-bit binary weights for 1-bit-TRAINED models
  (Bonsai / BitNet class): 6-byte tiles `[f16 scale][4B sign bits]` per
  32-group, 1.5 bits/weight; the scale is the group's mean |v| — the
  L2-optimal binary level, which recovers a binary-trained checkpoint's
  stored levels exactly. Explicit opt-in (`--quant q1`): as PTQ of a
  normal model it destroys quality. Fused kernels on all paths; on ARM
  the vtst mask feeds `sdot` directly (0xFF = −1) via
  `dot = −(2·sdot(mask, x) + Σx_group)` — no ±1 expansion at all, with
  per-group activation sums shared across every row. Verified
  end-to-end on prism-ml Bonsai: 1.7B q1 = 334 MB (vs 1653 MB q8) with
  greedy output token-identical to q8; 27B = 4.75 GB, ~3.2 tok/s on an
  M4 with `CMF_THREADS=10`.
- **qwen3_5 hybrid runs from safetensors**: GatedDeltaNet linear layers
  + full attention every 4th (Bonsai-27B class), 248K vocab, MTP head —
  the native converter maps it 1:1; hybrid GGUFs stay refused by
  design (the mixer tensors would be lost).
- Q1 joins `matvec_many` multi-matrix jobs (QKV / gate+up fuse again on
  new-arch models) and the four GDN input projections run under one
  pool dispatch — hybrid 27B: 449 → 353 dispatches/token.

### Changed

- **GDN/linear-core state is f32** (the vendor operator's own dtype —
  `mamba_ssm_dtype: float32`): SIMD-able elementwise state passes
  (read×2/write×1 instead of ×2/×2), heads fan out across the worker
  pool, per-worker scratch from the shared freelists. State memory
  halves; the GDN oracle stays green at 1e-3. `vmf_phase` keeps f64
  math per cell at half the storage.
- **Worker pool defaults to `CMF_POOL_SPIN=4000`** (was 0): at ~39
  dispatches/token, park-immediately paid an unpark syscall per worker
  per dispatch. Measured on M4: q8 decode +14%, q4t +27%, the 50M bench
  model +74%. `CMF_POOL_SPIN=0` remains the share-the-box serving mode.
- q8 4-row interleaved repack ships opt-in (`CMF_REPACK=1`): the
  single-stream hypothesis lost on Apple Silicon (the prefetcher likes
  four adjacent row streams more); kept for x86 experiments,
  bit-identical either way.

## [0.3.1] — 2026-07-16

The GPU release. Field report that triggered it: a 35B model (70 GB bf16 →
35 GB CMF) decoding at 1.9 tok/s on an RTX 4090 — the weights were streaming
through DDR on every token because `CMF_GPU` offload was effectively
unreachable for layer-class matrices and the release binaries shipped
without the backend. Both are fixed; the design principle that emerged is
**measure, don't trust**: enabling the GPU must never make you slower.

### Added

- **Runtime GPU-vs-CPU probe**: per op class (FFN chain, large matvec,
  prefill GEMM, QKV batch) the first calls alternate between the GPU arm
  and the pure-CPU arm, both timed; cold GPU calls (weight upload, cache
  fill) are discarded, and after six clean samples per arm the faster arm
  wins for the rest of the process. Measured on a discrete Radeon Pro 560X,
  where per-op submit+poll costs ~3–4 ms: the old always-GPU path lost 4×
  on decode and 8× on prefill against CPU AVX2 — the probe settles on CPU
  and keeps full speed; on stacks with cheap submissions the same probe
  keeps the GPU. `CMF_GPU_PROBE=0` restores unconditional offload.
- **VRAM-budget weight residency** (`CMF_GPU_VRAM_MB`, default 8192 on
  discrete cards, unlimited on unified memory): tensors become resident in
  first-touch order — decode touches layers in order, so the budget behaves
  like llama.cpp's `-ngl` without a flag. Over budget → the honest CPU path.
- **Device-class thresholds**: discrete cards take FFN/QKV-class matrices
  (≥4096 rows), unified memory only lm_head-class (≥65536) —
  `CMF_GPU_MIN_ROWS` overrides. `WGPU_BACKEND=vulkan|dx12|metal|gl` pins
  the wgpu backend.
- **Fewer polls per token**: Q/K/V projections in one device submission
  (`matvec_batch`, one pooled staging buffer for all readbacks), the dense
  FFN chain gate→silu·up→down in one command buffer with device-resident
  intermediates (the MoE block path, now also covering `q8_row`), pooled
  per-op scratch buffers, and per-tensor scale/col buffers cached across
  tokens. Field path for a dense model: 7 → 3 submissions per layer.
- **Pipeline slot pool in `cortiq serve`** (`CMF_SERVE_SLOTS`): N pipelines
  over one shared mmap check out per request — concurrent requests no
  longer serialize on a mutex.
- **`vbit_ro` (dtype 10)**: v-bit with an in-file row-offset table — readers
  index any row in O(1) instead of scanning bit-lengths; the native
  converter writes it by default, legacy `vbit` (dtype 8) stays readable
  forever, the Python reference reader handles both.
- **`q4_tiled` (dtype 11, `--quant q4t`)**: 18-byte interleaved q4 tiles
  (`[f16 scale][16B nibbles]`) — scale and payload land in one cache line.
  Kernel A/B: ARM ×1.66, x86 ×1.13; end-to-end on Qwen2.5-0.5B: prefill
  +24–32%, decode at parity, bit-identical to `q4_block` (parity-tested).
  The `q4` default stays split-layout until the x86 end-to-end pass.

### Hardened

- `validate_payload` now checks exact payload lengths for every dtype
  (v-bit included: exact bit-length sum, offsets monotonic, bounds before
  slice), and duplicate tensor names are rejected at open and shard merge.

### Fixed

- **Correction of the 0.3.0 performance claim.** The published
  "+70% pp512 / +60% tg128 over llama.cpp" table had unknowingly
  benchmarked an x86-64 build of `llama.cpp` under Rosetta 2 emulation
  (no SIMD). Against native arm64 `llama.cpp` on the same machine, CMF is
  currently **behind**: −67% pp512 / −38% tg128 on CPU (and llama.cpp's
  Metal GPU path is ~9× ahead on prefill). The README table is corrected
  and the correction is kept visible; the file-size (−26%) and
  quant-quality (+0.38% PPL) rows were unaffected.
- Release binaries now build with `--features gpu` on every platform — the
  0.3.0 artifacts shipped CPU-only, so `CMF_GPU=1` did nothing for binary
  users (the root of the field report above).
- The v0.3.0 release was missing `cortiq-aarch64-apple-darwin.tar.gz.sha256`
  (upload interrupted); re-uploaded.
- CLI logs now go to stderr — `bench --json` and piped generation output
  stay machine-parseable under `RUST_LOG`.

## [0.3.0] — 2026-07-16

The performance release: ten waves of engine work guided by the internal
performance roadmap, verified on three machines (Apple Silicon, Intel AVX2,
Xeon Granite Rapids). First like-for-like run against `llama.cpp` (b9310,
Qwen2.5-0.5B, CPU-only, 8 threads, exact attention both): **pp512 +70%,
tg128 +60%, file −26%**, with quantization quality matched (CMF q8 vs own
f16: +0.38% PPL over 12×512 windows). One model on one machine — the full
matrix is still open; reproduce with `cortiq bench --json`.

> **Correction (0.3.1):** the +70%/+60% figures above are wrong — that run
> had benchmarked an x86-64 `llama.cpp` under Rosetta 2 emulation. See the
> 0.3.1 "Fixed" section; the engine-work speedups over CMF's own baseline
> and the file-size/quality rows stand.

### Added

- **x86 SIMD kernels** (the engine previously had explicit SIMD only on
  AArch64): AVX2/FMA i8×f32 and f32 dots, `maddubs` A8W8 int8 path for q8,
  register-level q4 nibble kernels, SIMD unpack for the dominant vbit width
  (B=4), and an AVX-512 VNNI q8 path (bias-trick `vpdpbusd`, four
  accumulators). Runtime-detected; `CMF_AVX2=0` / `CMF_AVX512=0` opt out,
  `CMF_SDOT=0` keeps exact kernels on every architecture.
- **Multi-matrix jobs**: Q/K/V and gate+up projections run under a single
  worker-pool dispatch (`Pool::run_many`, `QTensor::matvec_many` /
  `matvec2_many`) on all codecs, in both the single and the MTP-pair decode
  paths.
- **Fused multi-token q4/vbit kernels**: true `matvec2` (weights unpacked
  once per activation pair) and batched `matmat` (weight row decoded once
  per prefill microbatch) — bit-identical to the per-position kernels.
- **Chunk-GEMM prefill attention**: Q/K/V and O projections run as
  chunk-level GEMMs inside `prefill_batch`; generation now uses the same
  batched prefill as `bench`/`ppl` (the pair path remains for
  dynamic-routing prompts).
- **Grouped exact-GQA attention**: all Q-heads of a KV group stream the
  shared K/V storage once per position (bit-identical per head, covered by
  parity tests in both f32 and q8 KV modes).
- **`cortiq bench --json`** with steady-state counters: allocations/token
  and pool dispatches/token are sampled per token over the same inter-token
  window as the steady tok/s.

### Changed

- **Worker pool rewritten**: shared job slot + atomic epoch + park/unpark
  instead of an `Arc<Latch>` and an mpsc message per worker per matvec; the
  caller joins the work as an extra participant. Dispatch no longer
  heap-allocates (`CMF_POOL_SPIN` tunes the spin budget, default 0).
- **Steady-state allocations cut from hundreds to ~26 per token**: reusable
  norm/projection/FFN buffers, a crate-wide buffer freelist (attention and
  FFN outputs, vocab-sized lm_head logits), allocation-free activation
  splitting, vbit row offsets precomputed at load, `select_nth_unstable`
  sampler top-k with candidates-only top-p.
- Release profile now builds with thin LTO and a single codegen unit.

### Fixed

- Metal no-copy buffers on Macs without unified memory (Intel-era discrete
  GPUs) silently returned stale data — such devices are now refused at
  init with a CPU fallback.
- Batched q4 `matmat` on non-SDOT platforms rounded differently from the
  per-position kernel (flat vs pairwise accumulation) — bit-parity restored.
- `QTensor::from_model` no longer scans the tensor directory linearly
  (O(N²) pipeline build on MoE/skills files).

## [0.2.2] — 2026-07-15

### Added

- **`cortiq ppl --o1 all|deepN|list|off`** (with `--o1-m` / `--o1-window` /
  `--o1-sink` / `--o1-prefill`, `--windows`, `--window-len`) — scores the
  **converted** model through the real streaming kernel and prints the exact
  baseline over the identical tokens next to it. The O(1) path's quality had
  never been measurable natively: the scoring path ran exact attention by
  design, so the only published numbers came from the reference probe, which
  rectifies every estimated far weight individually — a step a streaming
  operator cannot perform — and derives landmarks from the whole scored
  window. Each window's first `--o1-prefill` tokens run the exact pass that
  freezes the landmarks; every scored position then goes through
  `NystromState::step()`, the same code decode runs. The default is
  unchanged: `ppl` scores the backbone exactly even for a model carrying an
  `--o1` hint.
- **`--o1-rect agg|fm`** (and `CMF_O1_RECT`) — selects how the indefinite
  skeleton is rectified. `agg` (default) clamps only the aggregate far
  denominator; `fm` clamps `FM = F_u·M_u` per query row, which is the
  intuitively "correct" per-key guarantee and, measured, the worse one
  (×1.296 vs ×1.414 at the default landmark budget). `agg` wins at every m.
- Prebuilt **Windows** binaries in GitHub Releases — `x86_64-pc-windows-msvc`
  and `aarch64-pc-windows-msvc`, shipped as `.zip` + `.sha256` (the
  convention there) rather than `.tar.gz`; the ARM64 row cross-compiles from
  the x86_64 runner. The runtime needed no porting: Metal is gated behind
  `cfg(target_os = "macos")`, the NEON/SDOT kernels behind
  `cfg(target_arch = "aarch64")`, and `memmap2` covers Windows.
- The release workflow accepts `workflow_dispatch`, so the binaries for an
  existing tag can be rebuilt on demand.

### Changed

- **The O(1) exact window, sink buffer and landmark keys (K̃) are now shared
  per KV group.** The window ring and sink buffer hold the *group's* keys and
  values, and K̃ is `seg_means` over those same keys, so under grouped-query
  attention every query head in a group was storing byte-identical copies.
  `NystromState` is now one state per KV group — a shared `NystromGroup`
  (ring, sinks, K̃, `m_eff`, geometry) plus a `Vec<NystromHead>` for what
  genuinely depends on the head's queries: the far accumulators and their
  running maxima, Q̃, and the mixing matrix `M = pinv(exp(Q̃K̃ᵀ/√d))`.
  Eviction becomes a group event — `advance()` evicts a position once and
  each head then absorbs that key into its own accumulators before the slot
  is reused (one eviction, one insertion per head, which is the invariant the
  partition rests on). **Arithmetic is untouched and the output is
  bit-identical**, proven three ways: a 4-head group and 4 independent
  single-head states agree on `to_bits()`; on a real 4B hybrid, greedy
  generation from a 370-token prompt matches on token ids and top-1
  confidences to 1e-6 — also with a narrow `W=16 m=8 sink=2` window that
  maximizes evictions; and `ppl --o1 all` reproduces to the digit.
  `fcd_runtime_parity` is unmoved at 9.373e-7 against its pinned 9.4e-7. A
  dedicated test asserts each head's `far_len` equals the eviction count and
  closes the books with `far_len + w + sink == t`; it was verified to have
  teeth by injecting a double insert (the bit-identity test alone does *not*
  catch that mutant, since both paths share `advance`). Measured (qwen3_5 4B
  hybrid, 16 q-heads / 4 kv-heads, head_dim 256, `W=128 m=32 sink=4`, Apple
  M4): nystrom state **47.9 → 18.8 MB** (÷2.55), KV+state **153.2 → 124.1
  MB**, and against plain KV at ctx 4096 **÷2.48 → ÷3.06**; the crossover
  where `--o1` starts *saving* memory moves **731 → 287 tokens**.
- **Dynamic row chunking in the thread pool** — `Pool::run_rows` hands out
  row ranges from an atomic cursor instead of a static 1/n split, so a
  performance core takes several chunks per efficiency-core chunk instead of
  waiting at the latch; on an asymmetric-core machine the cores no longer
  wait on each other. Rows stay disjoint, so output is bit-identical.
  Measured: weight-path bandwidth 54.5 → 58.9 GB/s (+8%), decode +4–5% at
  every thread count on a 4B q8_2f model.
- **Corrected O(1) conversion quality figures.** Measured through the shipped
  streaming kernel on held-out wikitext, landmarks sealed from a 256-token
  prefill, scoring only the drift rows (the harshest region): Qwen3-0.6B with
  28/28 layers converted ×1.296; a Qwen3.5-4B hybrid with 8/32
  converted ×1.132. The ×1.177 previously in the docs was the reference
  operator with whole-window landmarks — an upper bound this runtime cannot
  reach by construction. Corrected in the module docs and the
  `convert --o1` help.

- `cortiq run` defaults to the `warn` log level — the loader's INFO lines are
  noise in front of an answer. `RUST_LOG` overrides; every other command
  keeps `info`.
- `convert` / `import-gguf` paint one in-place progress line on a terminal
  instead of several hundred `@PROGRESS` lines. The markers are byte-for-byte
  unchanged when stdout is not a terminal, which is where supervisors parse
  them.

### Fixed

- **`cortiq run` is a chat again.** It advertised "Interactive chat mode" but
  never rendered the container's chat template — `generate()` encodes the
  prompt verbatim — and `generate_from_ids` clears the KV cache per call
  ("Fresh sequence"), so the interactive loop carried no history either. The
  first command a new user runs answered correctly and then repeated "The
  answer is correct." until `max_tokens`; `finish: stop` was unreachable,
  because raw completion never emits `<|im_end|>`. `run` now renders the
  file's template through `apply_chat_template_opts` — the same call the
  server makes — and carries the conversation across turns. The gate is
  `chat_template.is_some()`, **not** the template call itself: with no
  template that helper falls back to hardcoded ChatML, which is not what a
  base model wants, so those still run completion — as does `--state`, whose
  frozen prefix is a raw token replay. A long chat drops its oldest exchange
  (never a system turn) rather than prefill past the RoPE range.
  - `--raw` — skip the template: the previous behavior, verbatim.
  - `--no-think` — render with `enable_thinking=false`; Qwen3/3.5 answer
    directly instead of emitting a `<think>` block.

- **`cortiq fcd` polished an operator the runtime never serves** — the
  trainer built its far field from whole-window landmarks and the per-(t,j)
  clamp. It now seals landmarks from a prompt prefix (`NysCfg.prefill`,
  default `t/2` — the same discipline `ppl --o1` uses), derives `m_eff` from
  the sealed prompt, runs the aggregate far-denominator guard with raw
  negative mass kept on passing rows, and leaves pre-seal rows exact. A new
  `fcd_runtime_parity` test pins the trainer forward against the live
  `NystromState` at 9.4e-7 (tol 2e-5), while the per-key rectifier differs by
  5.7e-2 on the same fixture — the test cannot pass a trainer that reinstates
  the clamp. The trainer-reported zero-shot ratio moves ×1.168 → ×1.146 on
  its own windows (teacher identical, a clean control).
- **`o1_seal`** now requires `num_heads % num_kv_heads == 0` and degrades to
  exact attention instead of panicking on an index overflow.

## [0.2.1] — 2026-07-14

### Added

- **`enable_thinking`** — `/v1/chat/completions` accepts `enable_thinking`
  (top-level) or the vLLM-style `chat_template_kwargs.enable_thinking`.
  `false` renders the chat template with `enable_thinking=false` — Qwen3/3.5
  prefill an empty `<think>` block and answer directly. Absent = the
  template's default. The tokenizer gains `apply_chat_template_opts`; the
  render context defines the variable only when it is set.

### Changed

- README: an O(1) conversion quick-start — the `convert --o1` commands, the
  `run` / `serve` / `bench` overrides, `CMF_O1`, the tuning knobs, and the
  `cortiq fcd` polish stage.

### Fixed

- **Corrupt published crate tarball** — `cargo package` deterministically
  corrupted the tarball on the previous `README.md` byte layout; a trailing
  newline works around it.

## [0.2.0] — 2026-07-14

### Added

- **O(1) constant-memory streaming attention conversion** — `cortiq convert
  --o1 all|deepN|list` (with `--o1-m` / `--o1-window` / `--o1-sink`) converts
  any softmax checkpoint to per-layer O(1) attention in seconds, with the
  **weights byte-identical**: the conversion records a hint in provenance and
  the binary envelope is unchanged. The kernel (`nystrom.rs`) is an exact
  sliding window plus a PSD far-field skeleton under a single joint
  denominator, with permanent sink tokens (the first `S=4`, which never enter
  the far field), per-landmark flash-style running-max accumulators, and
  delayed insertion — a key enters the far state only when it leaves the
  exact window. Guards: short-prompt exact mode, `m_eff = clamp(T/8, 4, m)`,
  and a ridge pseudo-inverse (f64 Cholesky) with jitter fallback. At runtime
  prefill runs exact attention, then `seal()` builds the landmarks and `M`
  per head, replays the prompt into the state and **drops the layer's full
  KV**; seal refuses on q8 KV and masked-sparse heads, the speculative pair
  path is disabled under o1, and eviction no-ops on sealed layers. Dispatch
  priority: CLI > `CMF_O1` env > the `provenance.o1_attn` header hint. Golden
  parity vs the validated reference math: max 1.1e-6 (sink=4). Measured (M4,
  Qwen3-0.6B q8, `--o1 all`): ctx 4096 decode 19.6 → 68.6 tok/s (×3.5) at
  84.9 MB constant state vs 954 MB KV (÷11.2); ctx 1024 ×1.5 / ÷2.9 — decode
  is near-flat in context length. (The zero-shot quality ratios published
  with this release came from the reference probe rather than the shipped
  kernel; corrected in 0.2.2.)
- **Native FCD restoration trainer** — `cortiq fcd <model.cmf> --corpus …`
  (`--steps`, `--eval-every`, `--kl`, `--gen-check`, `--gen-gate`,
  `--gate-threshold`, `--gate-slack`, `--out`): the bounded KL-anchored
  polish stage for `--o1` conversions, with **no ML framework** — one binary
  end to end. `fcd_ops.rs` is a fixed-graph op library with hand-derived
  backwards over an `Fp` trait (pooled f32 GEMMs, RMSNorm plain and
  zero-centered, RoPE, SwiGLU, segment means, exact causal attention,
  Nyström-joint attention, GatedDeltaNet BPTT, and CE + KL(teacher‖student)
  loss); every op carries a central finite-difference gradcheck (rel err
  1e-9…1e-12; whole-graph block checks ≤ 8.9e-4; GDN forward parity vs the
  runtime kernel 3.4e-8). Teacher and student share one frozen mmap and the
  trainable set is only the normalization gains and FFN tensors of converted
  layers (AdamW, grad clip, deterministic held-out eval, best-checkpoint
  restore, `provenance.fcd` on the written tensors). **Generation-gated
  selection**: each eval probes greedy long-context generation through the
  real streaming kernel and admits a checkpoint only if no prompt loops — if
  none passes, the zero-shot state is restored, so the stage cannot make
  generation worse than conversion alone. The motive is measured: on a
  6/24-softmax hybrid, ppl-only selection reached ×0.86 teacher ppl yet
  regressed all three generation probes into loops.
- **hybrid_k core support** — the vmf_phase linear core now honors an
  optional selective-write gate: `model.layers.{i}.vmf_attn.k_gate.weight`
  `[nh, hidden]` + `.bias [nh]`; κ_h = σ(W_k·x + b)_h multiplies the state
  write (`S = decay·S + κ·φk⊗v`). Presence-driven: files without the
  tensors run the classic phase kernel unchanged. Mechanism-level basis
  («phase + input gate», stage 71): fastest convergence and best/tied
  accuracy across the recall grid, correlated-noise robustness the bare
  phase kernel lacks, and an LM crossover vs softmax at SEQ 512.

- **NEON decode attention** — `attention_head` score/weighted-sum loops and
  the q8-KV `attend` branches now run through NEON kernels (`dot_f32`,
  `axpy_f32`, per-group `dot_i8_f32`, `axpy_i8_f32`). Measured on
  Qwen3-0.6B q8 (28 full-attention layers, teacher-forced 1536 tokens,
  interleaved rounds): **×1.61 wall-time** (29.5 s → 18.3 s); the gain grows
  linearly with context depth. PPL 22.053 → 22.084 (+0.14%, summation
  regrouping only).
- **Long-context bench mode** — `cortiq bench --ctx N` builds a synthetic
  N-token prompt, raises `CMF_MAX_SEQ` so eviction cannot skew the curve,
  and prints `Memory: KV+state X MB at seq_len N` (O(context) KV for
  full-attention vs O(1) state for the linear core, measured).
- Hot-path hygiene: `row_dot` (active-neuron path) NEON for q8_row/q8_2f
  (new `dot_i8_col_f32` folds the column scale field without a prescaled copy);
  vbit SDOT per-row heap allocation replaced by a per-worker scratch
  (lm_head ≈ 150k rows/token); `prescale` returns borrowed activations
  for non-q8_2f dtypes (was an unconditional copy per matvec). Short-ctx
  q4 decode +4% (64.0 vs 61.6 tok/s, interleaved).

- **q4 SDOT decode path** — `q4_block` matvec now runs through the A8W8
  int8 `sdot` kernel on ARMv8.2+ (nibbles → centered i8 per 32-group, exact
  outlier correction), replacing the scalar inner loop. Measured on
  Qwen3.5-0.8B q4 (M4, interleaved runs): decode 5.3 → 14.4 tok/s (×2.7),
  prefill 7.3 → 24 tok/s (×3.3), PPL 4.008 → 4.022 (+0.35%, bounded A8W8
  noise — the same contract as q8/vbit). `CMF_SDOT=0` keeps the exact
  scalar path.

### Fixed

- **The `bench` memory line under-reported a fully-folded model** — an
  all-linear model reported `KV+state 0.0 MB` because the recurrent state
  (f64, constant in context) was not counted. Both cache kinds are now
  honest: the folded 0.6B reports its analytic 58.7 MB constant state against
  242 → 946 MB of growing KV for the softmax original.
- **The `x86_64-apple-darwin` release binary is published again** — the
  retired `macos-13` runner pool left the Intel job queued with zero steps
  for 24 h before being auto-cancelled, losing that asset on v0.1.8, v0.1.9
  and v0.1.10. It now cross-compiles on `macos-latest`, with a 30-minute
  timeout so a stuck pool fails loudly instead of silently dropping the
  binary.

## [0.1.10] — 2026-07-09

### Added

- **Physical defragmentation** — `cortiq convert --defrag <skill_dir>` drops
  pruned FFN neurons so they are neither stored nor computed (Patent 2 claims
  9/10; spec §11). The mask overlay (§5) is virtual sparsity — the full tensors
  stay on disk; defrag bakes one task's keep-set into the weights and emits a
  standalone, smaller dense `.cmf`. Per-layer variable: each layer shrinks to
  its own live-neuron count (no global-max bottleneck). The keep-set comes from
  an explicit `ffn_keep.npy`, or is autodetected from zeroed `down_proj` columns.
  Native Rust (minimal `.npy` reader); masks are dropped; provenance records the
  pre/post neuron counts. FFN output is bit-identical to the masked model before
  quantization.

### Changed

- The FFN dims are derived from tensor shapes throughout; the loader now
  enforces the FFN triple invariant (`gate.rows == up.rows == down.cols`,
  `down.rows == hidden`) loudly, and runtime telemetry reports per-layer neuron
  counts from the actual shapes rather than the nominal `intermediate_size`.

## [0.1.9] — 2026-07-08

### Added

- **Native v-bit quantization** — `cortiq convert --quant vbit` /
  `cortiq import-gguf … --quant vbit` now encode the grouped variable-bit format
  in Rust (no Python): per-row bit-width (3–8, water-filled by log2 row
  amplitude toward a 4.25-bit budget), per-32-group f16 scale, MSB-first packing
  — byte-compatible with the `cortiq-core` v-bit reader. A round-trip unit test
  and a real-model convert→run confirm it (≈40% smaller than q8, coherent
  output). Only the **GPTQ-calibrated** v-bit variant (which needs an activation
  Hessian) still uses the Python converter; the weight-only path is fully native.

## [0.1.8] — 2026-07-08

### Fixed

- **f16 subnormal decode bug** (`cortiq-core`) — `f16_to_f32` computed the
  subnormal exponent as `127-15-e`, one too small, which **halved every
  subnormal half-float**. This corrupted GGUF K-quant super-block scales (which
  are frequently subnormal), producing garbage output. The biased exponent is
  now `113-e`; covered by new round-trip tests. It also slightly affects any
  runtime f16 weight that happened to be subnormal.

### Added

- **Full GGUF quant coverage** in `cortiq import-gguf` — every common ggml type
  is now dequantized natively (no Python): `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`,
  `Q8_0`, the K-quants `Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`, `Q8_K`, `BF16`, and
  the non-linear-codebook `IQ4_NL` / `IQ4_XS` (used inside `q2_k`/`q3_k` mixes).
  Each codec is a faithful port of ggml `dequantize_row_*`; Q4_K/Q5_K/Q6_K have
  unit tests against fp16 ground truth, and all nine Qwen2.5 GGUF quantizations
  convert and generate coherently. Only the `IQ1`/`IQ2`/`IQ3` grid codebooks
  remain unsupported (an honest error, never silent garbage).
- **`cortiq import-gguf <owner/repo>`** now accepts a Hugging Face repo id (the
  best natively-supported `.gguf` is picked and downloaded in parallel), or
  `owner/repo/file.gguf` for a specific file, or a local path. `--hf-token` for
  gated repos. A linear-attention / SSM (GatedDeltaNet) GGUF is refused with a
  clear message pointing at the safetensors path — never silently mangled.
- **Native fused-GatedDeltaNet split** in `cortiq convert` — qwen3_next /
  AgentWorld checkpoints that fuse the GDN projections (`in_proj_qkvz` /
  `in_proj_ba`, group-interleaved) are split into the canonical hub tensors
  natively, so those models no longer need the Python converter. The split is a
  pure row permutation with a unit test; it is not yet generation-verified on
  real fused weights (no small public fused checkpoint exists).
- A GGUF-only repo passed to `cortiq convert` now returns an actionable error
  (use `import-gguf`, or convert the source safetensors repo) instead of a raw
  404 on the missing `config.json`.

## [0.1.7] — 2026-07-07

### Added

- **GatedDeltaNet linear attention** (Qwen3.5 hub layout) in `cortiq convert` —
  the per-layer linear/full schedule, the canonical GatedDeltaNet core, the
  zero-centered `(1+w)` norms, and the multimodal-wrapper tensor names are all
  handled natively. Validated: Qwen3.5-0.8B converts and generates identically
  to the reference Python converter. Fused qwen3_next / AgentWorld checkpoints
  (interleaved `in_proj_qkvz`/`in_proj_ba`) still use the Python path.

## [0.1.6] — 2026-07-07

### Added

- **`cortiq import-gguf <file.gguf> --output model.cmf`** — a native Rust GGUF
  importer (F32 / F16 / Q8_0; llama / qwen2 / qwen3), which also reconstructs a
  Hugging Face tokenizer.json from the embedded ggml metadata. No Python.
  K-quants (Q4_K / Q5_K / Q6_K) still use the Python importer.
- **Mixture-of-experts** in `cortiq convert` — the router and per-expert matrices
  are converted and the runtime dispatches the sparse FFN (qwen2-moe / qwen3-moe).

## [0.1.5] — 2026-07-07

### Added

- `cortiq convert --quant q8_2f` — the row/column-scale int8 quantization that
  recovers most of the int8→fp16 quality gap at the same file size.
- Converter round-trip tests (q8 / q8_2f / q4 encoders + a tiny end-to-end
  convert) run in CI.
- A release workflow that attaches prebuilt `cortiq` binaries (Linux x86_64,
  macOS arm64 / x86_64) to each GitHub Release — usable with no Rust toolchain.

### Changed

- **Byte-faithful, lighter conversion**: round-half-to-even quantization (matches
  numpy — weights are now byte-identical to the reference converter), and the
  input safetensors are memory-mapped and processed one tensor at a time, so peak
  RAM is ≈ the output size rather than the whole model.
- **Resilient downloads**: each byte-range chunk retries with exponential backoff
  and shows a live percentage.

## [0.1.4] — 2026-07-07

### Added

- `cortiq convert --model <owner/name>` now accepts a **Hugging Face repo id**
  directly and downloads it (config, tokenizer, and safetensors weights) before
  converting — the whole HF → `.cmf` pipeline lives in one place, no external
  tooling. `--hf-token` for gated/private repos.
- **Parallel downloads**: weight files are fetched in concurrent 32 MiB
  byte-range chunks over reused connections (saturates bandwidth for both a
  single large file and sharded models). Tunable via `CORTIQ_HF_THREADS`
  (default 8). Downloads are cached under `~/.cache/cortiq/hf`.

## [0.1.3] — 2026-07-07

### Added

- **`cortiq convert`** — a native Rust converter from a Hugging Face checkpoint
  (`config.json` + `*.safetensors` + `tokenizer.json`) to `.cmf`, with **no
  Python / numpy / torch dependency**. Reads safetensors and quantizes in Rust
  (q8 / q4 / f16), embeds the tokenizer and chat template, and writes via
  `cortiq_core::CmfModel::write`. Standard dense transformers (qwen2 / qwen3 /
  llama / mistral-style); output is generation-identical to the reference
  Python converter. MoE / linear-attention models still use the Python path.

## [0.1.2] — 2026-07-07

### Added

- `cortiq serve --host <HOST>` to control the bind address (default `0.0.0.0`;
  set `127.0.0.1` for a local-only server).
- A `/healthz` liveness endpoint on the server — for process managers that embed
  `cortiq serve` as a local model backend (e.g. an LLM gateway).

## [0.1.1] — 2026-07-07

### Added

- `cortiq run --max-tokens <N>` (short `-n`) to cap the number of generated
  tokens (default 256); previously the generation length was fixed at 256.

## [0.1.0] — 2026-07-07

Initial public release.

### Added

- **`cortiq-core`** — the CMF v2 on-disk format: 128-byte envelope, section
  table, memory-mappable tensor directory, tokenizer and chat-template records,
  per-task mask records, and per-skill full-shape replacement-tensor delta
  records with a byte-offset delta index.
- **Quantization codecs** — including the two-field `q8_2f` (row/column scales)
  path and v-bit stacking, with golden round-trip and parity tests.
- **`cortiq-engine`** — a dependency-free runtime that memory-maps a container
  and runs inference on **CPU or GPU**. Overlay execution reads per-skill
  replacement tensors *in place of* the shared backbone at forward time without
  materializing a separate model. Optional `gpu` feature uses a portable wgpu
  backend (Vulkan / Metal / DX12) with CPU/GPU parity.
- **`cortiq-server`** — an optional axum-based HTTP serving layer.
- **`cortiq-cli`** — the `cortiq` command-line binary for inspecting, converting,
  and running containers.
- **Converters** — self-contained Python tooling to produce `.cmf` files from
  source models, plus a pure-Python reader for inspecting containers.
- **Documentation** — the CMF v2 specification and a comparison against GGUF,
  safetensors, ONNX, PyTorch `.pt`, GGML, and TensorRT, in English, Russian,
  and Chinese.
- **Developer tooling** — `Makefile` and `justfile` shortcuts, a pinned
  `rust-toolchain.toml`, GitHub Actions CI (build + test on Linux and macOS,
  clippy, rustfmt), and contributor / community-health docs
  (`CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, issue/PR templates).
- **Licensing** — Apache-2.0 with an explicit patent-grant explanation
  (`LICENSE`, `NOTICE`, `PATENTS.md`).

[Unreleased]: https://github.com/infosave2007/cmf/compare/v0.7.9...HEAD
[0.7.9]: https://github.com/infosave2007/cmf/compare/v0.7.8...v0.7.9
[0.7.8]: https://github.com/infosave2007/cmf/compare/v0.7.7...v0.7.8
[0.7.7]: https://github.com/infosave2007/cmf/compare/v0.7.6...v0.7.7
[0.6.9]: https://github.com/infosave2007/cmf/compare/v0.6.8...v0.6.9
[0.6.8]: https://github.com/infosave2007/cmf/compare/v0.6.7...v0.6.8
[0.6.7]: https://github.com/infosave2007/cmf/compare/v0.6.6...v0.6.7
[0.6.6]: https://github.com/infosave2007/cmf/compare/v0.6.5...v0.6.6
[0.5.62]: https://github.com/infosave2007/cmf/compare/v0.5.61...v0.5.62
[0.5.61]: https://github.com/infosave2007/cmf/compare/v0.5.60...v0.5.61
[0.5.60]: https://github.com/infosave2007/cmf/compare/v0.5.59...v0.5.60
[0.5.59]: https://github.com/infosave2007/cmf/compare/v0.2.2...v0.5.59
[0.2.2]: https://github.com/infosave2007/cmf/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/infosave2007/cmf/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/infosave2007/cmf/compare/v0.1.10...v0.2.0
[0.1.10]: https://github.com/infosave2007/cmf/compare/v0.1.9...v0.1.10
[0.1.9]: https://github.com/infosave2007/cmf/compare/v0.1.8...v0.1.9
[0.1.8]: https://github.com/infosave2007/cmf/compare/v0.1.7...v0.1.8
[0.1.7]: https://github.com/infosave2007/cmf/compare/v0.1.6...v0.1.7
[0.1.6]: https://github.com/infosave2007/cmf/compare/v0.1.5...v0.1.6
[0.1.5]: https://github.com/infosave2007/cmf/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/infosave2007/cmf/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/infosave2007/cmf/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/infosave2007/cmf/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/infosave2007/cmf/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/infosave2007/cmf/releases/tag/v0.1.0
