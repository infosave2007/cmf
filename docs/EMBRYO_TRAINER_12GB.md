*Languages: **English** · [Русский](EMBRYO_TRAINER_12GB.ru.md) · [中文](EMBRYO_TRAINER_12GB.zh.md)*

# The Embryo trainer on a 12 GB GeForce

How to train an Embryo genome on a consumer card whose memory does not hold the run's batch: gradient
accumulation that keeps the batch's dynamics, bf16 GEMMs, and the experts' GEMMs on parallel CUDA streams.
Measured on an RTX 3060 12 GB (Ampere, CUDA 12.4 libraries, `--features cuda`).

| Model | Before | After | Gain |
|---|---|---|---|
| 340M (16 × 768, 4 routed experts + shared, GDN, anchors), base4's batch B8 × T1024 | B8 did not fit; B1 4 950 tok/s | B1 × 8 accumulated, 7 940 tok/s | +60 %, B8 dynamics |
| 56M (8 × 384, 4 experts, GDN, 2 anchors), T1024 | B6 25 500 tok/s | B7 36 400 tok/s | +43 % |

## Switches

| Switch | What it does | Bits |
|---|---|---|
| `birth --accum K` | A step of K micro-batches of `batch / K` rows each, then one AdamW step | the batch's gradient up to the order of sums |
| `CMF_CUDA_GEMM_BF16=1` | cuBLAS GEMMs in bf16 with f32 accumulation (TF32 otherwise) | different; held-out loss within 0.001 |
| `CMF_CUDA_LANES=N` | the routed experts' GEMMs on N side CUDA streams, each with its own cuBLAS handle | same |
| `CMF_CUDA_BAND_SPLIT=1` | the anchor's banded GEMMs as 128-row blocks over each KV group's band | same |
| `CMF_CUDA_DYN_TAIL=0` | expert rows past their count are not cleared (no reader looks past the count) | same |
| `CMF_CUDA_ALLOC_LOG=MIN` | prints every card allocation of at least MIN bytes with a running total | — |
| `CMF_SHARD_READ=1` | `--shard` files are read into memory, as before; by default they are mapped read-only and the page cache keeps the pages the sampler touches, so a mix larger than RAM trains (37 GB of shards on a 31 GB machine) | same |

The 340M at base4's dynamics on a 12 GB card:

```bash
CMF_CUDA_GEMM_BF16=1 CMF_CUDA_LANES=4 CMF_CUDA_BAND_SPLIT=1 CMF_CUDA_DYN_TAIL=0 \
CMF_CUDA_ANCHOR_TC=1 CMF_CUDA_TC_SMALL=1 \
cortiq-embryo birth --resume base4.ckpt --shard ... --batch 8 --accum 8 --seq 1024 \
  --carry --carry-reset-every 16 --carry-eot 32760 --dropless --out run.ckpt
```

`--batch` stays the run's batch; `--accum` only splits it. Use `--accum` only when the batch does not fit:
a batch that fits in one pass is faster than the same batch in parts.

## How accumulation keeps the batch's dynamics

- **Data and carry.** The sampler draws `--batch` rows as before, each row its own stream. Every micro-batch
  keeps its own carry set (GDN state, conv history, anchor tails) and swaps it into the model for its window;
  the buffers of one pass are shared.
- **Gradient.** Every write into the gradient arena accumulates (GEMMs with β = 1, the RMS, conv, GDN, sink and
  embedding sums) and the arena is zeroed once a step, so the micro-batches sum straight into `g` with no second
  buffer. Micro-batches with different numbers of valid targets are weighted by those numbers.
- **Router descriptors.** The forward pass of one batch moves μ (EMA) and the balancing bias once. With
  accumulation the routing statistics of all micro-batches are pooled and applied once at the step's end.
  Applying α / K per micro-batch instead drifted up to 0.012 in loss against one pass and was dropped.
- **Descriptor subspaces** (a PCA of expert inputs every 200 steps): the covariances are pooled over all
  micro-batches of the step.
- **Validation** runs in chunks of `batch / K` rows.

## Measurements

340M, resumed from base4's stage 4 362 200, T1024 (`scripts/hermes-core/main/b4_bench.sh`):

| Setting | ms per 8192 tokens | tok/s |
|---|---|---|
| B1, TF32 | 1 655 | 4 950 |
| B1, bf16 | 1 347 | 6 080 |
| B1 × 8, bf16, a separate sum buffer | 1 217 | 6 730 |
| B1 × 8, bf16, sum in `g` | 1 090 | 7 500 |
| **+ 4 expert lanes** | **1 034** | **7 940** |

Peak card memory 9.9 GiB of 12. Memory map of the 340M: weights, gradient and the two Adam moments take
4 × 1.36 GB; activations take about 3.4 GB a batch row, most of it the dropless expert buffers sized for every
row. B2 micro-batches need 3.4 GB more and do not fit; moving the moments to the host would cost about 0.4 s a
step, more than B2 would gain.

56M, T1024 (`scripts/hermes-core/main/bench.sh`): B6 TF32 241 ms → bf16 200 → bf16 + band split + no tail
clearing 180 → B7 with the table head 197 ms a step = 36 400 tok/s. The anchor's GEMMs went from 30 to 13 ms.

## Checks

- Without `--accum` and lanes the trainer gives the previous build's bits up to the first subspace refresh
  (step 200), where the `moe_center` fix below takes effect.
- Lanes on and off give the same checkpoint sha256.
- B2 in one pass against B1 × 2 (20 steps): loss within 0.002 with frozen descriptors, within 0.005 with the
  pooled update.
- bf16 against TF32, 300 steps of B1 × 8, both evaluated in TF32: every held-out set within 0.001.
- `crates/cortiq-embryo/tests/accum.rs` (a toy genome with GDN, 4 experts and an anchor with sinks, full f32):
  two micro-batches with unequal target counts give one pass's gradient; the pooled descriptor update and the
  pooled subspace covariance equal one pass's.

## A trainer bug fixed on the way

The `moe_center` kernel (CUDA and Vulkan since 0.8.1) centres expert inputs for the subspace refresh. It read
the expert's row count from μ's words instead of the count buffer, so up to 63 stale rows an expert entered the
covariance. The Metal kernel was right. Runs trained with an older build refresh their subspaces slightly
differently from this build.

## Notes

- The first subspace refresh after a resume costs 0.01–0.04 held-out loss on contract sets: the covariance EMA
  is not saved in the checkpoint, so that refresh sees one batch.
- On an A100 or larger the batch fits without accumulation; bf16 gave +9 % on an A40 and nothing on an
  RTX PRO 6000; lanes matter most when one expert's GEMM does not fill the card.
- Measured on CUDA only.
