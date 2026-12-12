# Ideogram 4.6 dev

Ideogram's open-weight text-to-image and image-editing model
([ideogram-ai/Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev)). The pipeline has three parts:

- a 9.3B single-stream DiT: 34 layers, width 4608, 18 heads of 256, SwiGLU 12288, sandwich RMS norms, adaLN with
  tanh gates, 3-axis interleaved MRoPE with θ 5·10⁶;
- the language model of Qwen3-VL-8B as the text encoder: 13 residual streams before the final norm become one
  53248-wide feature per token;
- a Flux2 VAE with 32 latent channels, packed 2×2 into 128 per token.

It samples in 12 steps without guidance on a logit-normal schedule that depends on the resolution. cortiq ships the
whole pipeline as one `.cmf` file.

The weights are under the
[Ideogram Non-Commercial Model Agreement](https://github.com/ideogram-oss/ideogram4.6/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL),
and a packed file is a Model Derivative under that agreement:

- non-commercial use is allowed;
- commercial use is allowed only below US$1M annual revenue;
- running the model as a Model Service is not allowed.

Anyone who redistributes a file passes on those terms, the agreement and its Notice. A file packed by cortiq is not
an official Ideogram release.

## Run

```sh
cortiq imagine image-4.6-dev.cmf --prompt "a ginger cat wearing a tiny wizard hat reading a spellbook"
cortiq imagine image-4.6-dev.cmf --prompt "make the hat bright green" --image photo.png
```

The model gives its best results with structured JSON captions (see the upstream
[prompting guide](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md)). Plain prompts work too.
A prompt is wrapped in the reference's chat template exactly as written.

Options:

| option | meaning |
|---|---|
| `--height`, `--width` | image size. Each side must be a multiple of 16, between 256 and 8192, with at most 4096² pixels and an aspect ratio of at most 6. The default is 1024². With `--image` the default is the first reference's size. |
| `--image` | a reference image for editing. Pass it once per reference. Each reference is snapped to a multiple of 32 and to at most 4096² pixels, with PIL-exact bicubic resampling. |
| `--no-snapback` | keep the edited image as generated. By default, pixels the edit did not change are restored from the first reference, as the reference pipeline does: a blurred difference mask, a feathered distance transform and a LAB shade match. |
| `--steps` | 12 by default, the model's one preset |
| `--num-images N` | image i uses seed + i. Files are named `<stem>_<i>.<ext>`. |
| `--seed` | random seed |
| `--hive-text-key`, `--hive-visual-key` | safety screening, see below |
| `--out` | output path: `.png` (default `out.png`) or `.jpg` |

These options do not apply and are refused: `--cfg`, `--negative-prompt`, `--shift`, `--scheduler`,
`--text-encoder`, `--vae`, `--slg-*`, `--max-sequence-length`, `--reference-size`.

## Safety screening

Ideogram's reference script screens the prompt, every reference image and every output with
[Hive](https://thehive.ai/) moderation. Ideogram's
[safety notes](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/safety.md) expect anyone who serves or
redistributes the model to keep these filters, or equal or stronger ones, in place.

`cortiq imagine` runs the same checks with the same endpoints, classes and thresholds:

- With `HIVE_TEXT_MODERATION_KEY` set (or `--hive-text-key`), the prompt is screened before any work.
- With `HIVE_VISUAL_MODERATION_KEY` set (or `--hive-visual-key`), every reference image is screened before
  generation, and every generated image before it is written.

A flagged prompt or image stops the run with exit code 2, and nothing is saved. Without the keys, the reference's
warnings are printed and generation continues. cortiq sends nothing anywhere unless a key is set.

## Pack

```sh
hf download ideogram-ai/Ideogram-4.6-dev --local-dir Ideogram-4.6-dev --exclude "magic_prompt_lora/*" "assets/*"
cortiq imagine-pack Ideogram-4.6-dev --quant f16 --out Ideogram-4.6-dev-f16.cmf
```

| option | meaning |
|---|---|
| `--quant` | the DiT block projections: `q8` (q8_2f, the default), `f16`, `q4tp`, `raw` (the source bf16) |
| `--te-quant` | the text encoder projections: `q8` (the default), `q4tp`, `raw` |
| `--dit-keep` | DiT projections kept at q8_2f whatever `--quant` is: `layers.N`, a kind (`to_q`, `to_k`, `to_v`, `to_out`, `w1`, `w2`, `w3`), or `layers.N.<kind>`; `llm_cond_proj` keeps the text-feature projection at the source bf16 |
| `--te-keep` | text-encoder projections kept at the source bf16 (`layers.N`, `layers.N.mlp.down_proj`, or a kind such as `down_proj`); the default is `layers.6.mlp.down_proj`, `none` keeps nothing |
| `--no-source-sha` | skip hashing the source shards into the header |

The other tensors are packed as follows:

- **Kept at the source bf16** (once per step or once per image, so their size does not matter): adaLN, the time
  MLP, `adaln_proj` and the final modulation.
- **q8_2f**: `llm_cond_proj` (53248 → 4608, once per prompt), unless the base codec is 16-bit.
- **f32**: norms, biases and the indicator embeddings.
- **Not packed**: the vision tower of Qwen3-VL, because this pipeline never runs it.

The default `--te-keep` comes from the text encoder: the MLP of Qwen3-VL's layer 6 writes a few channels of
size ~13 000 (the largest value before it is 66). At q8 its `down_proj` costs the other channels of every later tap
6–30 % of their size; keeping it at bf16 adds 0.05 GB to the file.

## Codec choice

Measured against the reference in fp32 on the same noise, 12 steps, 1024², on CUDA:

- **DiT.** With the reference's own text features, the f16 DiT matches fp32 at 57.0 dB; the q8_2f DiT reaches
  29.3 dB. Its error is spread over all 34 layers, the MLP and `to_v`/`to_out` the most: the first and last two
  layers at bf16 give nothing, the whole MLP at bf16 gives 36.9 dB at 256².
- **Text encoder.** q8 with layer 6's `down_proj` at bf16 brings the whole f16 file to 38.0 dB. torch's own bf16
  run lands at 38.6 dB from its fp32 run.
- **Speed.** Both DiT codecs take the same 0.38 s per 1024² step on an RTX PRO 6000 through CUDA, 0.68–0.70 s
  through Vulkan. On a 12 GB card the f16 DiT does not fit and streams: an A100 held to 11 GB
  (`CMF_GPU_VRAM_MB=11000`) takes 2.75 s per step through CUDA.
- **A whole image.** 12 steps from a detailed JSON caption (250–520 tokens) on the same card, the f16 file:
  7.4–7.9 s through CUDA and 13.0–13.8 s through Vulkan, 0.9 s and 1.1 s of it in the text encoder. With 8 CPU
  cores instead of 48: 8.1 s and 14.3 s. The q8_2f file takes 6.7–7.2 s through CUDA; the same card held to 8 GB
  and 6 GB (`CMF_GPU_VRAM_MB`) takes 8.6 s and 9.3 s.

The packer changes the layout in three places:

- **q/k rows.** Inside every head, the `to_q`/`to_k` rows and `norm_q`/`norm_k` are reordered so that dimensions
  (j, j+128) become (2j, 2j+1). The reference's rotate-half RoPE then becomes the adjacent-pair form the engine's
  kernels use, and q·k is unchanged.
- **VAE encoder.** `quant_conv` is folded into the encoder's `conv_out` in f64 and cut to the 32 mean channels,
  the only ones the pipeline reads.
- **Rotary table.** The reference's f32 rotary table is stored in the file. torch's
  `1 / 5e6 ** (arange(0, 256, 2) / 256)` in f32 differs from a libm-f32 table in 20 of 128 entries and from a
  rounded f64 table in 34.

## Devices

- **CPU.** Every stage can run on the CPU; this is the reference path.
- **Text encoder on a GPU.** All 36 layers run as one chain on CUDA, wgpu and Metal, and the 13 hidden states are kept
  on the card and come back together. The projections may mix q4tp, q8_2f, q8_row, f16 and bf16. The weights stream
  through one layer's worth of f16 planes, so the encoder needs about 1 GB of card memory. Against the host with exact
  q8 products, the worst token of any hidden state differs by 0.05–0.6 %. 512 tokens take 0.8 s through CUDA and
  9.9 s on 48 CPU cores.
- **DiT on a GPU.** The DiT blocks run through the shared whole-block entry that Lumina and Z-Image use:
  - CUDA (`CMF_GPU=cuda`) reads q8_2f/q8_row/q4tp/f16 planes, one codec per weight, so a stack that mixes them runs
    too. Weights stay on the card for all 34 blocks of a step while they fit, and the rest stream;
  - wgpu (`CMF_GPU=wgpu`: Vulkan, DX12, Metal) reads q4tp/q4t for a whole stack, or q8_2f/q8_row/f16 in any mix;
    the rows stay on the card from the first block to the last, and weights the card has no room for are
    uploaded for their call. On matrix units the projections run on them (NVIDIA's 16×16, Apple's 8×8), and on
    NVIDIA so does the attention of the 256-wide heads; other cards take a tiled f32 GEMM, several times slower;
  - Metal reads q4tp/q4t/q8_2f/q8_row/f16, one codec per weight, one block per call. At 1024² a block takes 1.0 s on
    a base M4, against 2.4 s on its CPU.
- **On the host.** The projection of the text features (once per image: 0.3–0.45 s on 48 cores, 0.8 s on 8), the
  embeddings and the final layer.
- **VAE.** The decoder takes the same device path as the other Flux-VAE models.
- **Between stages.** Each stage frees its device weights before the next one starts, so the VAE has room on a
  12 GB card.

| variable | effect |
|---|---|
| `CMF_IDEOGRAM_PROF=1` | stage times, the step times, and the backends that ran the text encoder and the DiT blocks |
| `CMF_IDEOGRAM_TRACE=<dir>` | raw f32 dumps: `tokens`, `feats`, `ref_tokens`, `v_k`, `z_k`, `image_raw` |
| `CMF_INIT_LATENT=<raw f32 [n_img,128]>` | injects the initial noise, for example the reference's `torch.randn` |
| `CMF_IDEOGRAM_FEATS=<raw f32 [L,53248]>` | skips the text encoder |
| `CMF_IDEOGRAM_GPU=0` | the DiT on the CPU |
| `CMF_IDEOGRAM_BLOCKWISE=1` | CUDA: one call per block instead of the resident stack |
| `CMF_IDEOGRAM_CHAIN=0` | wgpu: the rows go back to the host after every block |
| `CMF_DIT_COOP=0` | wgpu: the f32 GEMM and attention instead of the matrix units |
| `CMF_IDEOGRAM_TE_GPU=0` | the text encoder on the CPU |
