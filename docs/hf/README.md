# Model cards, kept in the repository

The card that ships on the Hub is generated from nowhere and edited by hand,
which means the version on the Hub and the truth in this tree drift apart
silently. These files are the source: edit here, then upload.

```bash
hf auth login                       # or: export HF_TOKEN=...
hf upload infosave/DeepSeek-V4-Flash-0731-cmf \
    docs/hf/DeepSeek-V4-Flash-0731-cmf.md README.md
hf upload infosave/MiniMax-H3-Turbo-cmf \
    docs/hf/MiniMax-H3-Turbo-cmf.md README.md
hf upload infosave/Granite-4.2-cmf \
    docs/hf/Granite-4.2-cmf.md README.md
hf upload infosave/Hy-MT2-cmf \
    docs/hf/Hy-MT2-cmf.md README.md
hf upload infosave/Nemotron-Labs-Dory1.0-4B-cmf \
    docs/hf/Nemotron-Labs-Dory1.0-4B-cmf.md README.md
hf upload infosave/Nemotron-Labs-Dory2.0-4B-cmf \
    docs/hf/Nemotron-Labs-Dory2.0-4B-cmf.md README.md
hf upload infosave/Qwen3.8-27B-Turbo-cmf \
    docs/hf/Qwen3.8-27B-Turbo-cmf.md README.md
hf upload infosave/EmbeddingGemma-2-cmf \
    docs/hf/EmbeddingGemma-2-cmf.md README.md
hf upload infosave/flint-cmf docs/hf/Flint-cmf.md README.md
hf upload infosave/flint-v1.1-cmf docs/hf/Flint-v1.1-cmf.md README.md
hf upload infosave/Qwen4-35B-A3B-cmf docs/hf/Qwen4-35B-A3B-cmf.md README.md
hf upload infosave/Muse-Glimmer-1.5-30B-cmf \
    docs/hf/Muse-Glimmer-1.5-30B-cmf.md README.md
hf upload infosave/Muse-Glimmer-1.5-30B-Turbo-cmf \
    docs/hf/Muse-Glimmer-1.5-30B-Turbo-cmf.md README.md
hf upload infosave/Looped-Qwen4-35B-A3B-cmf \
    docs/hf/Looped-Qwen4-35B-A3B-cmf.md README.md
hf upload infosave/Ornith-1.5-cmf docs/hf/Ornith-1.5-cmf.md README.md
hf upload infosave/Ornith-1.5-122B-cmf docs/hf/Ornith-1.5-122B-cmf.md README.md
hf upload infosave/TinyASR-cmf docs/hf/TinyASR-cmf.md README.md
hf upload infosave/Drama-3-cmf docs/hf/Drama-3-cmf.md README.md
hf upload infosave/cmf docs/hf/cmf.md README.md
hf upload infosave/phonon-40m-multilingual-cmf \
    docs/hf/Phonon-40M-Multilingual-cmf.md README.md
hf upload infosave/cmf docs/hf/FORMATS.md FORMATS.md
```

A card claims measured numbers. When a release changes them — as 0.5.44 did,
moving DeepSeek-V4-Flash from "CPU only, 0.1–3 tok/s" to 12.7 on one card —
the card is part of the release, not a follow-up.
