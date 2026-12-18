#!/usr/bin/env python3
"""Offline ONE acceptance: python3 scripts/portable_acceptance.py cortiq ONE.cmf"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import urllib.request

HOST = "127.0.0.1"
KEY, ALIAS, ANSWER = "Atlas backup", "Бэкап Атласа", "Каждую пятницу"
ENV = dict(os.environ, CMF_GPU="0", CMF_BUILTIN_HELP="0", CMF_LOOKUP_MODE="answer", RUST_LOG="error")
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.digest()


def check_chat(base, tools, stream, proposal):
    prompt = "/weather New York" if proposal else ALIAS + "?"
    body = dict(model="personal", stream=stream, max_tokens=16,
                messages=[{"role": "user", "content": prompt}])
    if proposal:
        body.update(tools=tools, tool_choice="auto")
    request = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with HTTP.open(request, timeout=30) as response:
        if stream:
            assert response.headers.get_content_type() == "text/event-stream"
            data = [line[5:].strip() for line in response if line.startswith(b"data:")]
            assert data and data[-1] == b"[DONE]", data
            frames = [json.loads(event) for event in data[:-1]]
        else:
            frames = [json.load(response)]
    routes = [f["x_cortiq_route"] for f in frames if f.get("x_cortiq_route")]
    target = "portable_proposal" if proposal else "portable_card"
    assert len(routes) == 1 and routes[0]["target"] == target and routes[0]["generated"] is False, routes
    choices = [c for f in frames for c in f["choices"]]
    parts = [c["delta" if stream else "message"] for c in choices]
    finish = [c["finish_reason"] for c in choices if c.get("finish_reason")]
    text = "".join(p.get("content") or "" for p in parts)
    calls = [call for part in parts for call in (part.get("tool_calls") or [])]
    if proposal:
        assert finish == ["tool_calls"] and not text and len(calls) == 1, choices
        call = calls[0]
        assert call["type"] == "function" and call["id"]
        assert call["function"]["name"] == "weather"
        assert json.loads(call["function"]["arguments"]) == {"city": "New York"}
        if stream:
            assert call["index"] == 0
    else:
        assert finish == ["stop"] and text == ANSWER and not calls, choices


def check_server(exe, model, tools):
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    base = f"http://{HOST}:{port}"
    command = [exe, "serve", model, "--host", HOST, "--port", str(port)]
    server = subprocess.Popen(command, env=ENV, stdout=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 90
        while server.poll() is None and time.monotonic() < deadline:
            try:
                with HTTP.open(base + "/healthz", timeout=2) as r:
                    assert json.load(r)["status"] == "ok"
                break
            except OSError:
                time.sleep(0.25)
        else:
            raise RuntimeError(f"server failed to start (exit={server.poll()})")
        for stream in (False, True):
            for proposal in (False, True):
                check_chat(base, tools, stream, proposal)
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def same_genome(exe, model, child):
    """A lesson replaces the old header, so genome-verify reports a different prefix and exits with 1 when the
    model already had an appended one. Everything before that header, and every tensor, must be the same."""
    with open(model, "rb") as f:
        header = int.from_bytes(f.read(0x18)[0x10:], "little")
    p = subprocess.run([exe, "genome-verify", model, child], env=ENV, timeout=180,
                       capture_output=True, encoding="utf-8")
    report = json.loads(p.stdout)
    assert report["equal"] and report["all_entries_equal"], report
    assert report["trunk_entries"] == report["trunk_entries_f1"] == report["trunk_entries_equal"], report
    assert report["prefix_bytes_equal"] or report["prefix_first_diff"] >= header, (header, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cortiq")
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O; this test relies on assertions")

    def run(*argv, reject=None):
        p = subprocess.run([args.cortiq, *argv], env=ENV, timeout=180,
                           capture_output=True, encoding="utf-8")
        if reject:
            assert p.returncode != 0 and reject in p.stderr, (argv, p.stderr)
        else:
            assert p.returncode == 0, (argv, p.stderr)
        return p.stdout

    before = digest(args.model)
    with tempfile.TemporaryDirectory(prefix="portable-") as directory:
        child = Path(directory) / "personal.cmf"
        remember = ["memory", "remember", args.model, "--out", child, "--answer", ANSWER]
        run(*remember, "--key", "EMBRYO GUIDE?", reject="duplicate card key")
        assert not child.exists()
        run(*remember, "--key", KEY, "--key", ALIAS)
        original = digest(child)
        assert child.stat().st_mode == args.model.stat().st_mode
        run(*remember, "--key", "New key", reject="already exists")
        assert digest(child) == original
        run("verify", child)
        same_genome(args.cortiq, args.model, child)
        assert run("run", child, "-p", KEY.lower()).strip().splitlines()[-1] == ANSWER
        listing = json.loads(run("memory", "list", child))
        assert [KEY, ALIAS] in listing["keys"]
        check_server(args.cortiq, child, listing["tools"])
        assert digest(child) == original
    with tempfile.TemporaryDirectory(prefix="new-tool-") as directory:
        custom = Path(directory) / "custom.cmf"
        run("memory", "tool", args.model, "--out", custom, "--name", "library",
            "--argument", "title", "--description", "Search a host library by title.")
        proposal = json.loads(run("agent", custom, "-p", "/library The Castle"))
        assert proposal == {"name": "library", "arguments": {"title": "The Castle"}, "executed": False}
    assert digest(args.model) == before
    print("PASS: duplicate, no-clobber, integrity, CLI, JSON/SSE card and new tool proposal")


if __name__ == "__main__":
    main()
