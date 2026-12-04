# Aion-1.0-Instruct-2.3B: Microsoft's benchmark set on the CMF files

lm-evaluation-harness 0.4.13; the bf16 column is Transformers 5.22.1; the CMF files run in cortiq 0.9.26 + #220 on CUDA.
Chat turns use the model's template with current_date 2026-12-03, greedy decoding.

| benchmark | setting | Microsoft's card | bf16 | q8_2f | q4tp |
|---|---|---:|---:|---:|---:|
| MMLU | 0-shot loglikelihood | 55.15 | 54.87 | 55.14 | 54.55 |
| MMLU-Pro | `leaderboard_mmlu_pro`, 5-shot loglikelihood | 33.35 | 32.27 | 32.46 | 31.24 |
| GSM8K | 5-shot as chat turns, `max_gen_toks=1024`, flexible-extract | 74.91 | 71.95 | 71.57 | 68.99 |
| IFEval | 0-shot chat, mean of prompt- and instruction-level strict | 83.90 | 81.73 | 81.36 | 79.50 |

Stand: NVIDIA L4 (Google Colab); `q4tp_mmlupro` and a second `q8_2f_mmlupro` (the same 32.46) on an RTX 3060.
The JSON files here are lm-eval's results of the runs that survived (MMLU, IFEval and the L4's first GSM8K and
MMLU-Pro q8_2f runs were lost with a Colab runtime; their numbers come from the run logs). Not run in this pass:
MMMLU, GSMPlus, MATH-500, GPQA (gated), IFBench and Multi-IF (outside lm-eval), chrF++ (no dataset on the card).
