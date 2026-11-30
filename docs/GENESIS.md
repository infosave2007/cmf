# Metric genesis: `cortiq genesis`

Trains the f16 fields a q4tp / q2tp file already stores — every row's `lo` and `step` and the RMSNorm gains —
under a float teacher, codes frozen. The output has the same size and format and runs on the same kernels.
This is the Rust port of `tools/quant/metric_refit.py`. Measured on MiniCPM5-2B, 30.11.2026.

[Русская версия](GENESIS.ru.md) · [中文版](GENESIS.zh.md)

## Result

MiniCPM5-2B q2tp (gate/up 2-bit, other linears q4tp), a 1 314 231 679-byte file in every row. Perplexity on
WikiText-2 test, 160 windows of 512 tokens. Genesis: 256 training windows × 512 tokens, one epoch = 32 steps,
the same budget for both rows.

| File | Perplexity | Change |
|---|---|---|
| plain GPTQ q2tp | 28.431 | — |
| + genesis | 23.955 | −15.75 % ± 1.26 (better in 160 of 160 windows) |
| [channel scale + code refinement](Q2TP_SCALE_REFINE.md) | 26.426 | −7.05 % ± 1.20 |
| + genesis | 23.214 | −18.35 % ± 1.45; −3.09 % ± 0.60 against plain + genesis |

Intervals are 95 % over paired windows; scored through a q8_2f copy of each file (`requant --quant tiled-q8_2f`).
The channel scale keeps about 45 % of its gain after genesis. Both runs were still improving at the last step.

## Principle

The weight of group `g` in row `r` of a tiled tensor is `code · 2^(lo_r + k_rg · step_r)`, `k_rg` the group's
rung. Genesis learns, in log2 units starting at 0:

```
lo_r   += a_r                    a row gain
step_r += b_r   (b_r ≥ −step_r/2) the tilt between the group rungs
γ_c     = (γ_c + o) · 2^(n_c) − o   every RMSNorm gain (o = 1 for zero-centred norms)
```

The loss is KL(teacher ‖ student) on the teacher's top-64 tokens plus one tail bucket. With `W` the current
weight and `dW` its gradient:

```
∂L/∂a_r = ln2 · Σ_j dW_rj · W_rj
∂L/∂b_r = ln2 · Σ_g k_rg Σ_{j∈g} dW_rj · W_rj
∂L/∂n_c = ln2 · (γ_c + o) · ∂L/∂γ_c
```

`dW` lives only for this reduction. Adam (0.9, 0.99), 8 warm-up steps, cosine to 0.1×, learning rate 1e-3
(1/16 of it for `b`). After each step the f32 replica is rescaled in place, so every forward sees the weights
the file would decode. The checkpoint with the lowest held-out CE is written. The written file is then opened
again and scored on the held-out windows; on MiniCPM5 it matched the trained value to 5e-4 nats.

## Command

```bash
CMF_PPL_IDS_OUT=train.ids cortiq ppl MODEL.q8_2f.cmf --file train.txt --windows 1 --window-len 8
CMF_PPL_IDS_OUT=held.ids  cortiq ppl MODEL.q8_2f.cmf --file held.txt  --windows 1 --window-len 8

CMF_GPU=0 CMF_BAKE_MATS_LAYERS=0 cortiq genesis MODEL.q2tp.cmf --teacher MODEL.f16.cmf \
  --train-ids train.ids --held-ids held.ids --train-windows 256 --held-windows 24 \
  --epochs 1 --bs 8 --mb 4 --teacher-cache teacher/ --output MODEL.q2tp.genesis.cmf --report genesis.json
```

The teacher's top-K is computed once and cached in `--teacher-cache`, so the next student of the same model
skips that pass. `--no-step` trains `lo` only and `--no-norm` freezes the norms.

## Limits

- Dense full-attention models of the llama family (llama, mistral, MiniCPM5, qwen2/3). GDN hybrids, attention
  with an output gate and looped stacks are refused. Linears that are not q4tp / q2tp stay frozen; so do the
  embedding and the head.
- CPU only. The whole f32 replica stays in RAM: about 11 GB for a 2B model. On an M4 MacBook (24 GB) a step of
  8 × 512 tokens took 130–155 s.
- Measured on one model with WikiText calibration and a short budget (32 steps). The Python tool ran 256 steps
  for its 22.48 (from 27.76); longer runs are untested here.

## Code

`crates/cortiq-engine/src/genesis.rs` (trainer), `crates/cortiq-cli/src/genesis_cmd.rs` (command, teacher cache,
writing). The test `crates/cortiq-engine/tests/genesis_grad.rs` checks the `a`, `b` and `n` gradients against
central finite differences through a whole tiny model.
