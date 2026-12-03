#!/usr/bin/env python3
"""Rows for card_figures.py from the summary lines of the Flint 1.1 sweep (one line a run, as the L4 bench script
prints them):  TAG BACKEND cN rc=0: "decode_tok_s": D "prefill_tok_s": P "ttft_s": T peak_MiB=M
bench_rows.py OUT.json SUMMARY.txt...   (TAG v11q2 -> "q2tp", v11q4 -> "q4tp"; BACKEND cuda -> "cuda", 1 -> "vulkan";
a later line for the same file, backend and length replaces an earlier one)"""
import json
import re
import sys

out, summaries = sys.argv[1], sys.argv[2:]
FILE = {"v11q2": "q2tp", "v11q4": "q4tp"}
rows = {"cuda": {}, "vulkan": {}}
lines = [line for p in summaries for line in open(p, encoding="utf-8")]
for line in lines:
    m = re.match(r"(\S+) (\S+) c(\d+) rc=0: (.*)", line.strip())
    if not m or m.group(1) not in FILE:
        continue
    be = {"cuda": "cuda", "1": "vulkan"}.get(m.group(2))
    vals = dict((k, float(v)) for k, v in re.findall(r'"(\w+)": *([0-9.]+)', m.group(4)))
    peak = re.search(r"peak_MiB=(\d+)", m.group(4))
    if be is None or "ttft_s" not in vals or not peak:
        continue
    rows[be].setdefault(FILE[m.group(1)], []).append({
        "ctx": int(m.group(3)),
        "ttft": vals["ttft_s"],
        "decode": vals.get("decode_tok_s_steady", vals.get("decode_tok_s")),
        "vram_gb": int(peak.group(1)) / 1024,
    })
for be in rows:  # a rerun of the same context replaces the earlier line
    for f in rows[be]:
        rows[be][f] = sorted({r["ctx"]: r for r in rows[be][f]}.values(), key=lambda r: r["ctx"])
rows = {be: d for be, d in rows.items() if d}
json.dump(rows, open(out, "w"), indent=1)
print({be: {f: [(r["ctx"], round(r["decode"], 1)) for r in v] for f, v in d.items()} for be, d in rows.items()})
