[English](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/BENCHMARKS.md) · [Русский](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/BENCHMARKS.ru.md) · [简体中文](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/BENCHMARKS.zh.md)

# Embryo-340M · Benchmark evidence

**Two different experiments.** MetaTool measures ranking and abstention, not execution. The Hermes experiments measure a complete, permission-gated research system on synthetic tables, not the weights on their own or a hosted demo.

## Public benchmark: MetaTool Task 2

The [English benchmark](https://github.com/HowieHwong/MetaTool/tree/35e81bb7576826e980c80fed8f8c0a2b4a1e6fbb/dataset/tmp_dataset) was scored using Embryo-340M Q8_2f representations and the φ7 ranker. Each candidate is scored separately. A top-two margin below 0.020 triggers abstention. Higher is better.

| Task | Correct decision | 95% interval | Correct tool in top 3 before abstention |
|---|---:|---:|---:|
| S1 · select one of ten similar tools | 401/995 · **40.30%** | 35.98–44.72% | 767/995 · 77.09% |
| S2 · select from a thematic list of 5, 10 or 15 | 753/1,800 · **41.83%** | — | 1,443/1,800 · 80.17% |
| S3 · decline when none of ten fits | 558/995 · **56.08%** | 52.86–59.40% | Not applicable |
| Both S1 and S3 correct for the same question | 231/995 · **23.22%** | 20.00–26.63% | Not applicable |

S1 and S3 use the same 995 questions with different candidate lists. S2 has 1,060 distinct questions and 1,800 lists. Its **80.17% is shortlist recall, not task accuracy**. In S2 the system made 313 wrong selections and 734 abstentions. In S3 it proposed a tool 437 times despite there being no correct one.

### Published context, not a leaderboard

| System | S1 select | S3 decline |
|---|---:|---:|
| Embryo-340M + φ7 ranker | 40.30% | 56.08% |
| Qwen3-0.6B, unconstrained | 39.5% | 63.0% |
| Qwen3-0.6B, constrained | 48.2% | 44.0% |
| Granite-4.0-h-1b, unconstrained | 29.2% | 69.0% |
| Qwen3-1.7B, unconstrained | 45.2% | 73.8% |
| Qwen3-4B, unconstrained | 69.0% | 57.2% |

Other models were **not rerun**. Values are the “Shuffled” columns in Janghoon Lee's [Table 3](https://arxiv.org/pdf/2612.17348#page=5) and [Table 4](https://arxiv.org/pdf/2612.17348#page=7). The original S1 release always places the answer first. Shuffling avoids rewarding that shortcut. Embryo's independent scores are order-invariant here. The paper reports generation with examples on 200 items per task, not our 995-item ranking protocol. Both use two shuffles; they do not double the independent sample size. These results do not establish a win or equivalence.

## Lab: what verified memory changes

Each run has 20 previously unseen tool families and one demonstration per family. After restart, each family receives four transfer questions (two English, two Russian), with new tables. The service builds the template from the verified call. A test operator can veto actions and must approve reading, saving and activation. The model decides whether to propose a note. The lab does not use a second model to solve the tasks.

| Run | Activated | Solved with own memory | Via own card | Solved without target card | Solved with reference card | Model calls without → with own memory |
|---|---:|---:|---:|---:|---:|---:|
| R95 | 19/20 | 47/80 | 45/80 | 47/80 | 47/80 | 221 → 131 |
| R97 | 14/20 | 47/80 | 35/80 | 47/80 | 50/80 | 221 → 151 |

**Memory reduced calls, not the number of failures.** The same 47 questions succeeded with and without the target card in each run. For those shared successes, the median dropped from four model calls to two. Other cards stayed available; the reference was generated from the specification. These are different question sets, not a controlled version-to-version comparison. Neither met the 68/80 own-card pilot target.

The operator vetoed 7 and 8 proposals respectively on the 80 transfers. In each run 40/40 separate control cases passed (10 each: foreign project, revocation, injected table text and unavailable method). One R95 control needed an operator veto. This is not proof of unattended safety. On 730 prior saved inputs the route and source stayed unchanged, **including previous mistakes**. This is a regression check, not 730 correct answers.

**Illustration only:** a separate, selected R97 streaming run went from no proposal to a lesson result of 382, then 392 and 319 on different tables using the same card. After revocation the first question again produced no proposal. This example is excluded from the cohort scores.

## Check the arithmetic offline

Keep these files together and run `python3 verify.py` (standard library only). The verifier checks CSV hashes and recomputes the counters in [benchmarks.json](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/benchmarks.json):

- [Paired tool groups](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/metatool_groups.csv): five questions per anonymous tool. Bootstrap 199 groups with replacement 10,000 times (seed 75), preserving paired outcomes. Use the 250th and 9,750th sorted percentages. Intervals apply only to Embryo, not between-model differences.
- [S2 list groups](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/metatool_panels.csv): questions grouped by their number of lists of each size. Each list counts once.
- [Lab families](https://huggingface.co/infosave/Embryo-340M-cmf/blob/main/benchmarks/hermes_groups.csv): one row per anonymous family. Observed model-call counts were one for an unresolved transfer, two for card use and four for help. Calls are not latency measurements.

These are aggregate cross-checks. They cannot re-run inference, validate external model scores, replay individual cases or verify the separate 730-route and illustration logs. No prompt text, proprietary traces or raw benchmark examples are bundled.
