#!/usr/bin/env python3
"""Warm, single-client OpenAI chat measurements. No table/card hits count as inference."""
import argparse
import hashlib
import json
import os
import socket
import statistics as stats
import subprocess
import time
import urllib.request as http

HOST = "127.0.0.1"
OPENER = http.build_opener(http.ProxyHandler({}))


def measure(url, i):
    prompt = f"{i}. Please write a numbered list of the first twenty prime numbers with a short description for each one."
    body = {"model": "embryo-340m", "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": 80, "stream": True}
    req = http.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                       {"Content-Type": "application/json"})
    start = time.perf_counter()
    first = timing = done = None
    content = []
    with OPENER.open(req, timeout=120) as r:
        for line in r:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            d = json.loads(data)
            if d.get("timings"):
                timing = d["timings"]
            for c in d["choices"]:
                delta = c.get("delta") or {}
                txt = delta.get("content")
                if txt:
                    if first is None:
                        first = (time.perf_counter() - start) * 1000
                    content.append(txt)
    wall = (time.perf_counter() - start) * 1000
    if not done or not timing or first is None or timing["predicted_n"] < 16:
        raise RuntimeError((done, first, timing, content[:4]))
    return {"visible_ms": round(first, 2), "wall_ms": round(wall, 2),
            "prompt_ms": round(timing["prompt_ms"], 2),
            "decode_tps": round(timing["predicted_per_second"], 2),
            "tokens": timing["predicted_n"] + 1, "cache": timing["cache_n"],
            "hash": hashlib.sha256("".join(content).encode()).hexdigest()[:12]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe")
    parser.add_argument("model")
    args = parser.parse_args()
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = str(sock.getsockname()[1])
    url = f"http://{HOST}:{port}"
    env = dict(os.environ, CMF_SERVE_SLOTS="1", CMF_BUILTIN_HELP="0")
    server = subprocess.Popen([args.exe, "serve", args.model, "--host", HOST, "--port", port],
                              stdout=2, env=env)
    try:
        for _ in range(240):
            if server.poll() is not None:
                raise RuntimeError("server failed")
            try:
                with OPENER.open(url + "/healthz", timeout=1):
                    break
            except OSError:
                time.sleep(.5)
        else:
            raise RuntimeError("server not ready")
        measure(url, 0)
        results = [measure(url, i) for i in range(1, 6)]
        metrics = ("visible_ms", "wall_ms", "prompt_ms", "decode_tps")
        summary = {k: stats.median(r[k] for r in results) for k in metrics}
        print(json.dumps(dict(summary, samples=results)))
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    main()
