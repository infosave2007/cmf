"""Check numeric variations of the three demos against a running LOCAL Space. No remote default."""
import argparse
import json
import random
from urllib.request import Request, urlopen

SEED = 3402026


def panel():
    rng = random.Random(SEED)
    for kind in ("sum", "max", "count"):
        for i in range(8):
            values = rng.sample(range(1, 10000), 4)
            if kind == "count" and i < 4:
                values[i] = 2692  # equality must not count
            yield {"lang": "en", "probe": kind, "values": values}


def evaluate(port):
    rows = []
    for payload in panel():
        req = Request(f"http://127.0.0.1:{port}/api/probe", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=300) as res:
            result = json.load(res)
        rows.append(dict(payload, **{k: result[k] for k in
                                     ("expected", "answer", "tool_ok", "answer_ok", "ok")}))
    return {"seed": SEED, "n": len(rows), "correct": sum(r["ok"] for r in rows), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    print(json.dumps(evaluate(parser.parse_args().port), indent=2))
