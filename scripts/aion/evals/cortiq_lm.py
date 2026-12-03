"""lm-evaluation-harness models for the Aion comparison.

`cortiq`: a CMF file through the cortiq engine. Loglikelihood requests go to
`cortiq loglik` in one call (the requests as JSONL, lm-eval's HFLM split of
context and continuation, the device scorer on CUDA); generation goes to a
`cortiq serve` already running on `base_url`, one /v1/completions request
per lm-eval request, greedy, cut at the task's stop strings as HFLM cuts.

`hf-aion`: lm-eval's own HFLM (the Transformers reference), with the chat
template rendered on a fixed date.

Both render chat turns with the Transformers tokenizer of the original model
and the same `current_date`, so the bf16 reference and the CMF files see the
same prompt text, special tokens included (cortiq matches added tokens in
raw text, as the HF tokenizer does).
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from lm_eval.models.huggingface import HFLM

CURRENT_DATE = os.environ.get("AION_EVAL_DATE", "2026-12-03")
REF_ID = "microsoft/Aion-1.0-Instruct-2.3B"


def _render(tok, chat_history, add_generation_prompt):
    return tok.apply_chat_template(
        chat_history,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        continue_final_message=not add_generation_prompt,
        current_date=CURRENT_DATE,
    )


@register_model("hf-aion")
class AionHFLM(HFLM):
    def apply_chat_template(self, chat_history, add_generation_prompt=True):
        return _render(self.tokenizer, chat_history, add_generation_prompt)


@register_model("cortiq")
class CortiqLM(LM):
    def __init__(self, model, cortiq="cortiq", base_url="http://127.0.0.1:8091", tokenizer=REF_ID,
                 workers=1, scorer="auto", log_every=50, **kwargs):
        super().__init__()
        from transformers import AutoTokenizer

        self.model = model
        self.cortiq = cortiq
        self.base_url = base_url.rstrip("/")
        self.tok = AutoTokenizer.from_pretrained(tokenizer, trust_remote_code=True)
        self.workers = int(workers)
        self.scorer = scorer
        self.log_every = int(log_every)

    # ---- chat ----
    @property
    def tokenizer_name(self):
        return REF_ID.replace("/", "__")

    def chat_template(self, chat_template=False):
        return self.tok.chat_template

    def apply_chat_template(self, chat_history, add_generation_prompt=True):
        return _render(self.tok, chat_history, add_generation_prompt)

    # ---- loglikelihood ----
    def loglikelihood(self, requests, disable_tqdm=False):
        if not requests:
            return []
        with tempfile.TemporaryDirectory() as d:
            src, dst = os.path.join(d, "req.jsonl"), os.path.join(d, "out.jsonl")
            with open(src, "w") as f:
                for i, r in enumerate(requests):
                    ctx, cont = r.args
                    f.write(json.dumps({"context": ctx, "continuation": cont, "id": i}, ensure_ascii=False) + "\n")
            t0 = time.time()
            cmd = [self.cortiq, "loglik", self.model, "--requests-jsonl", src, "--out", dst,
                   "--split", "hflm", "--scorer", self.scorer]
            print(f"cortiq loglik: {len(requests)} requests", flush=True)
            subprocess.run(cmd, check=True, stdout=sys.stderr)
            rows = [json.loads(l) for l in open(dst)]
            keep = os.environ.get("CORTIQ_LM_KEEP")
            if keep:  # the requests and the engine's answers, for audits
                os.makedirs(keep, exist_ok=True)
                stamp = time.strftime("%Y%m%d-%H%M%S")
                shutil.copy(src, os.path.join(keep, f"loglik-{stamp}.req.jsonl"))
                shutil.copy(dst, os.path.join(keep, f"loglik-{stamp}.out.jsonl"))
        rows.sort(key=lambda r: r["id"])
        assert len(rows) == len(requests), (len(rows), len(requests))
        print(f"cortiq loglik: {len(rows)} requests in {time.time() - t0:.0f} s", flush=True)
        return [(float(r["logprob"]), bool(r["is_greedy"])) for r in rows]

    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        raise NotImplementedError("loglikelihood_rolling is not used by these tasks")

    # ---- generation ----
    def _complete(self, prompt, max_tokens):
        body = json.dumps({"model": "aion", "prompt": prompt, "max_tokens": int(max_tokens),
                           "temperature": 0}).encode()
        req = urllib.request.Request(self.base_url + "/v1/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=3600) as r:
                    out = json.loads(r.read())
                return out["choices"][0]["text"], out.get("usage", {}).get("completion_tokens", 0)
            except Exception as e:  # a dropped connection: retry the same request
                if attempt == 4:
                    raise
                print(f"completion retry {attempt + 1}: {e}", flush=True)
                time.sleep(5)

    def generate_until(self, requests, disable_tqdm=False):
        t0 = time.time()
        done = [0, 0]

        def one(r):
            ctx, kw = r.args
            kw = dict(kw or {})
            until = kw.get("until") or []
            if isinstance(until, str):
                until = [until]
            max_tokens = kw.get("max_gen_toks", 256)
            text, n = self._complete(ctx, max_tokens)
            for s in until:
                if s and s in text:
                    text = text.split(s)[0]
            done[0] += 1
            done[1] += n
            if done[0] % self.log_every == 0:
                dt = time.time() - t0
                print(f"generate: {done[0]}/{len(requests)} in {dt:.0f} s, {done[1] / dt:.1f} tok/s", flush=True)
            return text

        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            out = list(ex.map(one, requests))
        print(f"generate: {len(out)} requests in {time.time() - t0:.0f} s", flush=True)
        return out
