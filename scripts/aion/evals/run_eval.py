#!/usr/bin/env python3
"""One lm-evaluation-harness run for the Aion comparison.

run_eval.py --lm hf-aion|cortiq --tasks gsm8k [--model FILE.cmf] [--fewshot N] [--chat]
            [--limit N] [--out DIR] [--tag NAME] [--batch 16] [--workers 1]

hf-aion: microsoft/Aion-1.0-Instruct-2.3B in bf16 through Transformers (the reference).
cortiq:  a CMF file; generation needs `cortiq serve FILE` running on --base-url.
Writes DIR/TAG.json (lm-eval's results, configs and n-shot) and DIR/TAG.samples.jsonl.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cortiq_lm  # noqa: F401,E402  (registers hf-aion and cortiq)
import lm_eval  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--lm", required=True, choices=["hf-aion", "cortiq"])
ap.add_argument("--tasks", required=True)
ap.add_argument("--model", default="")
ap.add_argument("--fewshot", type=int, default=None)
ap.add_argument("--chat", action="store_true", help="apply the chat template, few-shot as turns")
ap.add_argument("--limit", type=float, default=None)
ap.add_argument("--out", default="results")
ap.add_argument("--tag", default="")
ap.add_argument("--batch", default="16")
ap.add_argument("--workers", type=int, default=1)
ap.add_argument("--base-url", default="http://127.0.0.1:8091")
ap.add_argument("--cortiq", default="cortiq")
ap.add_argument("--gen-kwargs", default=None)
a = ap.parse_args()

if a.lm == "hf-aion":
    frac = os.environ.get("AION_TORCH_FRACTION")
    if frac:  # the reference shares the card with a cortiq run
        import torch
        torch.cuda.set_per_process_memory_fraction(float(frac))
    from cortiq_lm import AionHFLM
    lm = AionHFLM(pretrained=cortiq_lm.REF_ID, trust_remote_code=True, dtype="bfloat16",
                  batch_size=a.batch, max_length=32768)
else:
    from cortiq_lm import CortiqLM
    lm = CortiqLM(model=a.model, cortiq=a.cortiq, base_url=a.base_url, workers=a.workers)

t0 = time.time()
res = lm_eval.simple_evaluate(
    model=lm,
    tasks=a.tasks.split(","),
    num_fewshot=a.fewshot,
    apply_chat_template=a.chat,
    fewshot_as_multiturn=a.chat,
    limit=a.limit,
    log_samples=True,
    gen_kwargs=a.gen_kwargs,
    random_seed=0, numpy_random_seed=1234, torch_random_seed=1234, fewshot_random_seed=1234,
)
os.makedirs(a.out, exist_ok=True)
tag = a.tag or f"{a.lm}_{a.tasks}"
samples = res.pop("samples", {})
res["wall_s"] = time.time() - t0
res["run"] = vars(a)
json.dump(res, open(os.path.join(a.out, tag + ".json"), "w"), indent=1, default=str)
with open(os.path.join(a.out, tag + ".samples.jsonl"), "w") as f:
    for task, rows in samples.items():
        for r in rows:
            f.write(json.dumps({"task": task, "doc_id": r.get("doc_id"), "target": r.get("target"),
                                "filter": r.get("filter"), "resps": r.get("resps"), "filtered": r.get("filtered_resps"),
                                "metrics": {k: r.get(k) for k in r.get("metrics", [])}},
                               ensure_ascii=False, default=str) + "\n")
print("RESULTS", tag, json.dumps(res.get("results", {}), default=str))
print(f"DONE {tag} in {res['wall_s']:.0f} s")
