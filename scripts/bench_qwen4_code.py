#!/usr/bin/env python3
"""Time reading source code and writing an answer, using the same client as bench_qwen4_stream.

    python3 scripts/bench_qwen4_code.py --url http://127.0.0.1:18201 --output code.jsonl

Run against a warmed server. The two public benchmark scripts, not arbitrary user files, are the
inputs. Compare the actual prompt text and counts between runs: editing the scripts changes them.
"""
import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

from bench_qwen4_stream import request, stream, summary


def prompts():
    here = Path(__file__).resolve().parent
    client = (here / "bench_qwen4_stream.py").read_text(encoding="utf-8")
    quality = (here / "check_qwen4_quality.py").read_text(encoding="utf-8")
    for name, code, task in (
        ("review", client[:6100], "Review this Python code for performance and accuracy issues."),
        ("russian", quality, "Подробно объясни по-русски, что делает скрипт и как его улучшить."),
        ("combined", client + "\n\n# file two\n" + quality, "Write a comprehensive suite of Python unit tests for these scripts."),
    ):
        yield name, f"{task} Give a detailed answer of at least 700 words.\n{code}\n{task}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, type=urlsplit)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.url.scheme not in ("http", "https") or not args.url.hostname or args.url.query or args.url.fragment:
        parser.error("--url must be an HTTP(S) server base, without /v1")
    with request(args.url, "/v1/models") as response:
        model = json.load(response)["data"][0]["id"]
    with args.output.open("x", encoding="utf-8") as output:
        for case, prompt in prompts():
            row = stream(args.url, model, prompt, 192)
            row["case"] = case
            print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
            summary(case, [row])


if __name__ == "__main__":
    main()
