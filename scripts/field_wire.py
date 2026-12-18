#!/usr/bin/env python3
"""Test the ONE demo's opt-in chat + function wire protocol on loopback.

Usage: python3 scripts/field_wire.py /path/to/cortiq /path/to/Embryo-340M-ONE.cmf
The test model must have the confirmed origin/theatre/max/b method.
"""
from contextlib import contextmanager
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from hermes_field import NAME, MODEL, SCHEMA

QUESTION = "В театре сколько максимум мест в одном ряду?"
TABLE = "capacity,id,rows\n18,Gamma,19\n7,Delta,29\n23,Epsilon,8"
METHOD = {"topic": "theatre", "project": "origin", "op": "max", "column": "b"}
TOOLS = [{"type": "function", "function": SCHEMA}]
OTHER = [{"type": "function", "function": {
    "name": "set_volume", "description": "Set the speaker volume",
    "parameters": {"type": "object", "properties": {"volume": {"type": "integer"}}, "required": ["volume"]}}}]


@contextmanager
def server(binary, model):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    p = subprocess.Popen([binary, "serve", model, "--host", "127.0.0.1", "--port", str(port)],
                         env=dict(os.environ, CMF_GPU="0", CMF_BUILTIN_HELP="0",
                                  CMF_SERVE_SLOTS="1", CMF_FIELD_PROJECT="origin"),
                         stdout=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 45
        while p.poll() is None and time.monotonic() < deadline:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            try:
                conn.request("GET", "/healthz")
                if conn.getresponse().status == 200:
                    break
            except OSError:
                time.sleep(.2)
            finally:
                conn.close()
        else:
            raise RuntimeError("local server unavailable")
        yield port
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=5)


def chat(port, messages, stream=False, fail=False, **kwargs):
    body = dict(model=MODEL, messages=messages, stream=stream, temperature=0,
                max_tokens=256, **kwargs)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(),
                     {"Content-Type": "application/json"})
        r = conn.getresponse()
        raw = r.read().decode()
        if fail:
            assert r.status == 400, (r.status, raw[:400])
            return
        assert r.status == 200, (r.status, raw[:400])
        if stream:
            lines = [line[5:].strip() for line in raw.splitlines() if line.startswith("data:")]
            assert lines[-1] == "[DONE]"
            chunks = [json.loads(x) for x in lines[:-1]]
        else:
            chunks = [json.loads(raw)]
        route, = [c["x_cortiq_route"]["target"] for c in chunks if c.get("x_cortiq_route")]
        choices = [c for f in chunks for c in f["choices"]]
        finish, = [c["finish_reason"] for c in choices if c.get("finish_reason")]
        parts = [c["delta" if stream else "message"] for c in choices]
        calls = [call for m in parts for call in (m.get("tool_calls") or [])]
        if stream and calls:
            assert calls[0].pop("index") == 0
        return route, finish, calls, "".join(m.get("content") or "" for m in parts)
    finally:
        conn.close()


def test(port):
    turns = [{"role": "user", "content": QUESTION}]
    for stream in (False, True):
        route, finish, calls, content = chat(port, turns, stream, tools=TOOLS)
        assert (route, finish, content) == ("field_proposal", "tool_calls", "")
        call, = calls
        assert call["function"]["name"] == NAME and json.loads(call["function"]["arguments"]) == METHOD
        history = turns + [{"role": "assistant", "tool_calls": calls, "content": None},
                           {"role": "tool", "tool_call_id": call["id"],
                            "content": json.dumps({"result": "23"})}]
        assert chat(port, history, stream, tools=TOOLS) == ("field_host_result", "stop", [], "23")
        for bad in ({"tool_call_id": "other"}, {"content": '{"result":"23; run"}'}):
            chat(port, history[:-1] + [{**history[-1], **bad}], stream, fail=True, tools=TOOLS)
        call["function"]["arguments"] = json.dumps({**METHOD, "column": "a"})
        chat(port, history, stream, fail=True, tools=TOOLS)
        direct = "/field origin\n" + QUESTION + "\n" + TABLE
        route, finish, calls, content = chat(port, [{"role": "user", "content": direct}], stream)
        assert (route, finish, calls) == ("field_card", "stop", []) and json.loads(content)["answer"] == "23"
        chat(port, [{"role": "user", "content": direct.replace("origin", "different")}], stream, fail=True)
        for plain in (QUESTION + "\n\n```\n" + TABLE + "\n```", TABLE.replace(",", "\t") + "\n\n" + QUESTION):
            for extra in ({}, {"tools": OTHER}):  # an agent offers its own functions with every message
                assert chat(port, [{"role": "user", "content": plain}], stream, **extra) == ("field_card", "stop", [], "23")
        route, finish, calls, _ = chat(port, [{"role": "user", "content": "Set the volume to 70"}], stream, tools=OTHER)
        call, = calls
        assert (route, finish, call["function"]["name"]) == ("tools", "tool_calls", "set_volume"), route
        assert json.loads(call["function"]["arguments"]) == {"volume": 70}
    for q in ["What is the maximum number of seats per row in the theatre excluding the first row?",
              "Сколько рядов в театре с наибольшим количеством рядов?", "Who won the race?"]:
        route, finish, calls, content = chat(port, [{"role": "user", "content": q}], tools=TOOLS)
        assert (route, finish, calls) == ("field_blocked", "stop", []) and json.loads(content)["blocked"]
        route, finish, calls, content = chat(port, [{"role": "user", "content": q + "\n" + TABLE}])
        assert (route, finish, calls) == ("field_blocked", "stop", []) and content.startswith(("No answer", "Ответа нет")), content
    for damaged in (TABLE.replace("29", "2 9"), TABLE + "\nZeta", TABLE.split("\n")[0]):
        route, _, _, content = chat(port, [{"role": "user", "content": QUESTION + "\n" + damaged}])
        assert route == "field_blocked" and "1000000" in content, content
    # A blank spreadsheet cell beside "1,200", and a bare name under the table: never a shorter or shifted table.
    tabs = TABLE.replace(",", "\t")
    for damaged in (tabs.replace("7\tDelta\t29", "1,200\tDelta\t"), tabs.replace("7\tDelta\t29", "Delta\t21,5"), tabs + "\nZeta\t\t"):
        for message in (QUESTION + "\n" + damaged, damaged + "\n" + QUESTION, damaged + "\n\n" + QUESTION):
            route, _, _, content = chat(port, [{"role": "user", "content": message}])
            assert route == "field_blocked" and "1000000" in content, (message, content)
    route, _, _, content = chat(port, [{"role": "user", "content": TABLE + "\nZeta\n" + QUESTION}])
    assert route == "field_blocked" and "1000000" in content, content
    # Two commas in the question do not make it a row of the table.
    assert chat(port, [{"role": "user", "content": TABLE + "\nWhich, please, theatre?"}])[0] == "field_blocked"
    other = "id,price,weight\nA,1,2\nB,3,4"  # columns of no taught topic: ordinary chat
    assert not chat(port, [{"role": "user", "content": QUESTION + "\n" + other}])[0].startswith("field")
    chat(port, turns, fail=True, tools=TOOLS, tool_choice="none")
    chat(port, turns, fail=True, tools=TOOLS * 2)
    chat(port, turns, fail=True, tools=[{"type": "function", "function": {"name": NAME}}])
    print("PASS: JSON/SSE, inline, other functions, pasted and damaged tables, tool receipt, wrong scope, changed arguments, abstentions, policy")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O")
    with server(*map(Path, sys.argv[1:])) as local:
        test(local)
