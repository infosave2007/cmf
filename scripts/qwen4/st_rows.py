#!/usr/bin/env python3
"""Rows for card_figures.py from speedtest summary lines (scripts/fastcode/pod/speedtest.py through `cortiq serve`):
  TAG rN ctx C: prompt P tok, TTFT T s = X tok/s, decode N tok at D tok/s
  TAG peak_MiB=M                (card peak by nvidia-smi)
  TAG engine_peak_MiB=M (...)   (an emulated small card: the card peak less the memory vramfill holds)
st_rows.py OUT.json MAP SUMMARY.txt...   MAP = "TAG=backend/series,..." e.g. "q2_cu_mtp=cuda/q2tp,q4_cu=cuda/q4tp".
Runs of one tag and context are averaged; rows carry the prompt's actual token count (the speedtest's context plus
the task), the first-token time, the decode rate and the peak memory in GB."""
import json
import re
import sys

out, mapping, summaries = sys.argv[1], sys.argv[2], sys.argv[3:]
TAGS = dict(kv.split("=") for kv in mapping.split(","))
runs, peak = {}, {}
for line in (l for p in summaries for l in open(p, encoding="utf-8")):
    m = re.match(r"(\S+) r\d+ ctx (\d+): prompt (\d+) tok, TTFT ([0-9.]+) s = [0-9.]+ tok/s, decode \d+ tok at ([0-9.]+) tok/s", line.strip())
    if m and m.group(1) in TAGS:
        runs.setdefault((m.group(1), int(m.group(2))), []).append((int(m.group(3)), float(m.group(4)), float(m.group(5))))
        continue
    m = re.match(r"(\S+) (engine_)?peak_MiB=(\d+)", line.strip())
    if m and m.group(1) in TAGS and (m.group(2) or m.group(1) not in peak):
        peak[m.group(1)] = int(m.group(3)) / 1024
rows = {}
for (tag, ctx), rs in sorted(runs.items()):
    be, series = TAGS[tag].split("/")
    n = len(rs)
    rows.setdefault(be, {}).setdefault(series, []).append({
        "ctx": round(sum(r[0] for r in rs) / n),
        "ttft": round(sum(r[1] for r in rs) / n, 3),
        "decode": round(sum(r[2] for r in rs) / n, 1),
        "decode_range": [min(r[2] for r in rs), max(r[2] for r in rs)],
        "vram_gb": round(peak.get(tag, 0), 1),
    })
json.dump(rows, open(out, "w"), indent=1)
print({be: {s: [(r["ctx"], r["decode"]) for r in v] for s, v in d.items()} for be, d in rows.items()})
