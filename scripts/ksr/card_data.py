#!/usr/bin/env python3
"""DATA.json of the card from the measurements: card_data.py DIR METRICS.json Q8 Q4 > DATA.json (a file, or its size in bytes)

DIR holds speed_{cuda,vulkan,ref,metal,cpu_m4,cpu}.jsonl (bench.sh, ref_bench.py)."""
import json, os, sys

d, metrics, q8, q4 = sys.argv[1:5]
TILES = {1024: 1, 2048: 9, 4096: 25, 8192: 121}


def rows(name):
    p = os.path.join(d, f"speed_{name}.jsonl")
    out = []
    for l in open(p) if os.path.exists(p) else []:
        if l.startswith("{"):
            r = json.loads(l)
            mem = r.get("vram_mb") or r.get("rss_mb")
            out.append({"side": r["side"], "tiles": r.get("tiles") or TILES[r["side"]], "time": r["total_s"], "mem_gb": mem / 1024})
    return out


speed = {}
for stand in ("cuda", "vulkan", "metal", "cpu_m4", "cpu"):
    if rows(stand):
        speed[stand] = {"q8": rows(stand)}
if rows("ref") and "cuda" in speed:
    speed["cuda"]["ref"] = rows("ref")
q = json.load(open(metrics))
json.dump({"speed": speed, "quality": {k: {"n": v["n"], "mean": v["mean"]} for k, v in q.items()},
           "files": {k: os.path.getsize(v) if os.path.exists(v) else int(v) for k, v in (("q8", q8), ("q4", q4))}, "publish_q4": True}, sys.stdout, indent=1)
