#!/usr/bin/env python3
"""The comparison table from run_eval.py results: Microsoft's card, the bf16 reference on our stand,
and the CMF files. table.py RES_DIR [RES_DIR ...] > table.md

A row is read from the first result file found under its tag in any RES_DIR; a missing one is "—"."""
import json
import os
import sys

dirs = sys.argv[1:]

# benchmark, Microsoft's number, task key, metric (or a function of the task's results), setting, tag suffix
ROWS = [
    ("MMLU", 55.15, "mmlu", "acc,none", "0-shot, loglikelihood", "mmlu0"),
    ("MMLU-Pro", 33.35, "leaderboard_mmlu_pro", "acc,none", "5-shot, loglikelihood (Open LLM Leaderboard task)", "mmlupro"),
    ("MMMLU", 45.51, "mmmlu", "acc,none", "0-shot, loglikelihood, 14 languages", "mmmlu"),
    ("GSM8K", 74.91, "gsm8k", "exact_match,flexible-extract", "5-shot, chat turns, answers up to 1024 tokens, loose (flexible) match", "gsm8k5cL"),
    ("GSMPlus", 49.56, "gsm_plus_mini", "exact_match,flexible-extract", "testmini (2 400), chat turns, answers up to 1024 tokens, loose match", "gsmplusminiL"),
    ("MATH-500", 48.00, "minerva_math500", "math_verify,none", "4-shot Minerva prompt, chat turns, answers up to 1024 tokens", "math500mL"),
    ("IFEval", 83.90, "ifeval", lambda r: (r["prompt_level_strict_acc,none"] + r["inst_level_strict_acc,none"]) / 2,
     "0-shot, chat; mean of prompt- and instruction-level strict", "ifeval"),
]
COLS = [("bf16 (Transformers)", "bf16"), ("q8_2f", "q8_2f"), ("q4tp", "q4tp")]


def find(tag):
    for d in dirs:
        p = os.path.join(d, tag + ".json")
        if os.path.exists(p):
            return json.load(open(p))
    return None


def value(res, task, metric):
    if res is None or task not in res.get("results", {}):
        return None
    r = res["results"][task]
    try:
        v = metric(r) if callable(metric) else r[metric]
    except KeyError:
        return None
    return 100 * v


print("| benchmark | setting | Microsoft's card | " + " | ".join(c for c, _ in COLS) + " |")
print("|---|---|---:|" + "---:|" * len(COLS))
for name, ms, task, metric, setting, suf in ROWS:
    cells = []
    for _, pre in COLS:
        v = value(find(f"{pre}_{suf}"), task, metric)
        cells.append("—" if v is None else f"{v:.2f}")
    print(f"| {name} | {setting} | {ms:.2f} | " + " | ".join(cells) + " |")
