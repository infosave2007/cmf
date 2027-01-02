#!/usr/bin/env python3
"""Single-stream OpenAI benchmark for Cortiq and Shifter, with no dependencies.

python3 scripts/bench_qwen4_stream.py --url http://127.0.0.1:18201 --rounds 3 \
    --tokens 256 --output run.jsonl

Use one model and one slot. Times are client seconds, POST to first nonempty
content and POST to [DONE]. SSE events may contain multiple tokens; only the
server's usage supplies token counts. Use identical options on both servers.
Pass --prefill-only with a separate output path for three uncached lookups
of approximately 7,691 input tokens, measured to first visible content.
"""
import argparse
import hashlib
import http.client
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit


PROMPTS = {
    "python": "Implement a bounded LRU cache in Python with TTL, a fake monotonic clock, "
              "and thread safety. Include a full unittest suite with at least ten distinct "
              "edge cases. Return only Python source, starting with imports.",
    "jsonl": 'Generate 80 distinct telemetry events, one JSON object per line. Each must '
             'contain id (integer), city (name), temp_c (number), and online (boolean). '
             'Start at id 1. JSONL only, no markdown or commentary.',
    "sql": "Write a complete PostgreSQL migration for a bicycle rental service, including "
           "eight related tables, constraints, indexes, realistic example data and five "
           "monthly report queries. Output SQL only.",
    "csv": "Produce a CSV table of 100 fictional train departures from several German "
           "cities. Include a header: id,origin,destination,departure,minutes,platform. "
           "Use local HH:MM, plausible durations and unique IDs. Only CSV, no fences.",
    "math": "Explain how to derive a closed formula for the sum of the first n fourth "
            "powers. Give two independent proofs, all intermediate algebra, and numerical "
            "checks at n=1, 5 and 20. Aim for 700 words.",
    "prose": "Write a 900-word story about a lighthouse keeper who receives tomorrow's "
             "weather reports on an old radio. Use first person, realistic dialogue, "
             "and a surprising but plausible ending. Begin directly with the story.",
    "ru": "Напиши по-русски подробный рассказ на 800 слов о том, как геолог ищет "
          "исчезнувшее озеро на старой карте Алтая. Добавь диалог с местным жителем "
          "и правдоподобное научное объяснение. Начни сразу с рассказа.",
}


def request(url, path, body=None):
    # No proxy discovery or redirects: only contact the explicitly chosen server.
    client = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    # Compiling CUDA kernels on the first request can take several minutes.
    conn = client(url.hostname, url.port, timeout=690)
    data = json.dumps(body).encode() if body else None
    conn.request("POST" if body else "GET", url.path.rstrip("/") + path, data,
                 {"Content-Type": "application/json", "Connection": "close"})
    response = conn.getresponse()
    if response.status != 200:
        with response:
            raise RuntimeError(f"{path}: HTTP {response.status}: {response.read(512)!r}")
    return response


def stream(url, model, prompt, limit):
    body = dict(model=model, messages=[dict(role="user", content=prompt)],
                temperature=0, top_p=1, top_k=0, min_p=0, repeat_penalty=1,
                presence_penalty=0, max_tokens=limit, chat_template_kwargs={"enable_thinking": False},
                stream=True, stream_options={"include_usage": True}, include_performance=True)
    parts, diagnostics = [], {}
    usage = first = finish = None
    start = time.perf_counter()
    with request(url, "/v1/chat/completions", body) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            event = line[5:].strip()
            if event == b"[DONE]":
                wall = time.perf_counter() - start
                break
            chunk = json.loads(event)
            if "error" in chunk:
                raise RuntimeError(str(chunk["error"]))
            # Cortiq sends usage BEFORE finish_reason, Shifter AFTER it.
            usage = chunk.get("usage") or usage
            if chunk.get("timings"):
                diagnostics["timings"] = chunk["timings"]
            if chunk.get("shifter", {}).get("performance"):
                diagnostics["performance"] = chunk["shifter"]["performance"]
            for choice in chunk.get("choices", []):
                finish = choice.get("finish_reason") or finish
                part = choice.get("delta", {}).get("content")
                if part:
                    if first is None:
                        first = time.perf_counter() - start
                    parts.append(part)
        else:
            raise RuntimeError("incomplete SSE stream: no [DONE]")
    if first is None or not usage or finish not in ("stop", "length"):
        raise RuntimeError(f"missing content/usage or unexpected finish: {finish!r}, {usage!r}")
    n = usage["completion_tokens"]
    if not 0 < n <= limit:
        raise RuntimeError(f"invalid token count: {n} for max_tokens={limit}")
    text = "".join(parts)
    return dict(model=model, prompt=prompt, prompt_tokens=usage["prompt_tokens"], tokens=n,
                ttft=first, decode_s=wall-first, wall=wall, finish=finish, text=text,
                sha256=hashlib.sha256(text.encode()).hexdigest(), **diagnostics)


def warnings(case, row):
    text = row["text"]
    if not text.strip() or "\ufffd" in text:
        yield "empty or replacement characters"
    if row["finish"] == "stop":
        yield "early stop"
    if case == "ru" and not any("а" <= ch <= "я" for ch in text.lower()):
        yield "no Cyrillic letters"
    if case == "jsonl":
        lines = [s for s in text.splitlines() if s.strip()]
        # A hard token limit often cuts the last record in half.
        if row["finish"] == "length" and not text.endswith("\n"):
            lines = lines[:-1]
        if not lines:
            yield "no complete JSONL records"
        for line in lines:
            try:
                item = json.loads(line)
                if not isinstance(item, dict) or not {"id", "city", "temp_c", "online"} <= item.keys():
                    yield "unexpected JSONL schema"
                    break
            except ValueError:
                yield "invalid JSONL"
                break


def summary(label, rows):
    n = sum(r["tokens"] for r in rows)
    decode = (n - len(rows)) / sum(r["decode_s"] for r in rows)
    e2e = n / sum(r["wall"] for r in rows)
    ttft = sum(r["ttft"] for r in rows) * 1000 / len(rows)
    print(f"{label:12} {n:5d} tokens  TTFT {ttft:7.1f} ms  decode {decode:7.2f} tok/s  "
          f"end-to-end {e2e:7.2f} tok/s", flush=True)


def prefill(url, model, output):
    """Calibrate rows with two small requests. Save actual counts, not estimates."""
    def prompt(prefix, data):
        return (f"{prefix}. Look up the entry in the numbered list.\n{data}"
                "Return the value in row 0419. Only the five digits.")

    def probe(n):
        data = "".join(f"Row {j:04}: {12345 + j:05}\n" for j in range(n))
        return stream(url, model, prompt("Check", data), 4)["prompt_tokens"]

    a, b = probe(9), probe(19)
    per, remainder = divmod(b - a, 10)
    if remainder or not 5 <= per <= 18:
        raise RuntimeError("cannot infer tokens per row")
    rows, extra = divmod(7691 - a, per)
    if rows + 9 <= 419:
        raise RuntimeError("lookup would be outside the table")
    for i, label in enumerate(("Archive", "Directory", "Catalog")):
        # Vary both the prefix and the records so the previous lookup cannot
        # supply the answer or a long cached prefix.
        tags = [f"{((j + 19) * (391 + i) + 263) % 100000:05}" for j in range(rows + 9)]
        data = "".join(f"Row {j:04}: {tag}\n" for j, tag in enumerate(tags))
        row = stream(url, model, prompt(label + " X" * extra, data), 24)
        row["expected"] = tags[419]
        print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
        print(f"{row['prompt_tokens']} tokens; TTFT {row['ttft']:.3f} s; "
              f"input {row['prompt_tokens'] / row['ttft']:.2f} tok/s; "
              f"correct {row['text'].strip() == tags[419]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, type=urlsplit)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--cases", default=",".join(PROMPTS))
    parser.add_argument("--prefill-only", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cases = [c.strip() for c in args.cases.split(",")]
    if not args.url.hostname or args.url.scheme not in ("http", "https") or args.url.query or args.url.fragment:
        parser.error("--url must be the HTTP(S) server base, without /v1")
    if args.rounds < 1 or args.tokens < 2 or not all(c in PROMPTS for c in cases):
        parser.error("positive --rounds, --tokens >= 2 and --cases from " + ",".join(PROMPTS))
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    with request(args.url, "/v1/models") as response:
        model = json.load(response)["data"][0]["id"]
    if args.prefill_only:
        with args.output.open("x", encoding="utf-8") as output:
            prefill(args.url, model, output)
        return
    print(f"model={model}, warming up", flush=True)
    stream(args.url, model, "Describe the history of an ancient trading port in 500 words.", min(128, args.tokens))
    rows = []
    with args.output.open("x", encoding="utf-8") as output:
        for number in range(1, args.rounds + 1):
            for case in cases:
                # Vary the beginning to avoid replaying entire cached prompts.
                prompt = f"{number} / {case}: " + PROMPTS[case]
                row = dict(case=case, round=number, **stream(args.url, model, prompt, args.tokens))
                row["warnings"] = list(warnings(case, row))
                print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
                rows.append(row)
                summary(f"{number}/{case}", [row])
                if row["warnings"]:
                    print(f"  {case}: {', '.join(row['warnings'])}", file=sys.stderr)
    summary("overall", rows)


if __name__ == "__main__":
    main()
