#!/usr/bin/env python3
"""Run one read-only table question through Hermes and a local Cortiq server.

The CSV comes from stdin, never from the model. One isolated AIAgent, one
registered function, no shell tool, no changes to an existing Hermes profile.
See docs/hf/embryo-340m/FIELD.md. Requires a trusted local model/server.
"""
import argparse
from contextlib import ExitStack
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

LIMIT = 1024 * 1024
NAME = "embryo_table"
MODEL = "embryo-340m"
PARAMS = {
    "type": "object",
    "properties": {
        "project": {"type": "string"}, "topic": {"type": "string"},
        "op": {"type": "string", "enum": ["sum", "min", "max", "argmin", "argmax"]},
        "column": {"type": "string", "enum": ["a", "b", "mul"]},
    },
    "additionalProperties": False,
    "required": ["project", "topic", "op", "column"],
}
SCHEMA = {"name": NAME, "parameters": PARAMS,
          "description": "One confirmed read-only table method. The host owns the CSV."}


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def send(sock, value):
    data = json.dumps(value, ensure_ascii=False).encode() + b"\n"
    check(len(data) <= LIMIT, "oversize message")
    sock.sendall(data)


def receive(stream):
    line = stream.readline(LIMIT)
    check(line.endswith(b"\n"), "missing or truncated message")
    return json.loads(line)


def local_only(event, args):
    if (event.startswith(("socket.connect", "socket.getaddrinfo", "socket.sendto",
                          "socket.bind", "socket.sendmsg", "subprocess.Popen", "os.exec",
                          "os.system", "os.fork", "os.posix_spawn"))
            or event == "open" and Path(str(args[0])).name == ".env"):
        raise PermissionError("isolated agent: " + event)


def worker(fd, checkout):
    # No model/tool response is mocked. Only avoid changing the Hermes install,
    # reading credentials or starting unrelated background work in this example.
    from types import SimpleNamespace
    from unittest.mock import patch

    home = Path(os.environ["HERMES_HOME"])
    check(sys.flags.isolated and Path.home() == Path.cwd()
          and home == Path.cwd() / "profile", "requires a temporary home")
    home.mkdir(mode=0o700)
    sock = socket.socket(fileno=fd)
    sock.settimeout(120)
    stream = sock.makefile("rb")
    prompt = receive(stream)["question"]
    sys.addaudithook(local_only)
    sys.path.insert(0, checkout)
    (home / "config.yaml").write_text("tools:\n  tool_search:\n    enabled: false\n")
    with (patch("hermes_cli.venv_sync.prepare_launch", return_value=None),
          patch("hermes_cli._early_recovery.recover_if_needed"),
          patch("pm.environments.activate_dependencies"),
          patch("hermes_cli._early_recovery.restore_interrupted_pull", return_value=False),
          patch("hermes_cli.env_loader.load_hermes_dotenv", return_value=[])):
        from run_agent import AIAgent
    from providers import register_provider
    from providers.base import ProviderProfile
    from openai.types.chat import ChatCompletion
    from tools.registry import registry

    def apply_table(args, **kwargs):
        send(sock, {"apply": args})
        return json.dumps(receive(stream))

    registry.register(name=NAME, toolset="embryo_local", schema=SCHEMA, handler=apply_table)

    class Client:
        HERMES_SKIP_TRANSPORT_WRAP = True
        HERMES_SKIP_ASYNC_WRAP = True

        def __init__(self):
            self.chat = SimpleNamespace(completions=self)
            self.turns = 0

        def create(self, **kwargs):
            self.turns += 1
            body = {**kwargs, **(kwargs.get("extra_body") or {})}
            check(self.turns <= 2 and not body.get("stream") and body["model"] == MODEL,
                  "unexpected stream, model or retry")
            keys = ("messages", "model", "max_tokens", "temperature", "tools", "tool_choice")
            send(sock, {"chat": {k: body[k] for k in keys if k in body}})
            return ChatCompletion.model_validate(receive(stream))

        def close(self):
            pass

    client = Client()

    class Provider(ProviderProfile):
        def create_client(self, **kwargs):
            return client

    profile = Provider(name="embryo-local", auth_type="external_process", base_url="process://embryo",
                       supports_streaming=False, supports_model_listing=False, supports_health_check=False)
    register_provider(profile)
    with (patch("agent.title_generator.maybe_auto_title"),
          patch("agent.model_metadata.fetch_model_metadata", return_value={}),
          patch("hermes_cli.plugins.discover_plugins", return_value=None)):
        agent = AIAgent(provider=profile.name, api_mode="chat_completions", model=MODEL,
                        base_url=profile.base_url, api_key="unused", quiet_mode=True,
                        max_iterations=3, max_tokens=256, enabled_toolsets=["embryo_local"],
                        skip_context_files=True, skip_memory=True, skip_background_review=True,
                        save_trajectories=False, run_budget_seconds=120)
        try:
            check(agent.valid_tool_names == {NAME} and len(agent.tools) == 1, "unexpected Hermes tools")
            agent._cached_system_prompt = "Use only a confirmed local table method. Never guess."
            result = agent.run_conversation(prompt, task_id="embryo-field")
            send(sock, {"final": result.get("final_response")})
        finally:
            agent.close()


def post(port, data):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=95)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(data).encode(),
                     {"Content-Type": "application/json"})
        res = conn.getresponse()
        check(res.status == 200, "Cortiq HTTP %s" % res.status)
        return json.loads(res.read(LIMIT))
    finally:
        conn.close()


def execute(opts, args, csv):
    check(isinstance(args, dict) and set(args) == set(PARAMS["required"])
          and args["project"] == opts.project and isinstance(args["topic"], str)
          and args["topic"].isascii() and 1 <= len(args["topic"]) <= 64
          and args["topic"][0].isalpha() and all(c.isalnum() or c in "_-" for c in args["topic"])
          and args["column"] in PARAMS["properties"]["column"]["enum"]
          and args["op"] in PARAMS["properties"]["op"]["enum"], "invalid method address")
    # Fixed executable and fixed model chosen by the caller. No shell, paths,
    # commands, CSV, or additional flags are taken from the LLM.
    p = subprocess.run([opts.cortiq, "memory", "apply", opts.model,
                        "--project", opts.project, "--topic", args["topic"],
                        "--op", args["op"], "--column", args["column"]], input=csv,
                       check=True, capture_output=True, timeout=60)
    receipt = json.loads(p.stdout)
    check(set(receipt) == {"result"} and isinstance(receipt["result"], str), "bad local result")
    return receipt


def exchange(opts, sock, csv):
    send(sock, {"question": opts.question})
    expected = "chat"
    call = answer = receipt = None
    with sock.makefile("rb") as stream:
        for _ in range(4):
            msg = receive(stream)
            check(set(msg) == {expected}, "out of order Hermes turn")
            if expected == "final":
                check(msg["final"] == answer, "incorrect Hermes final answer")
                return {"agent": "Hermes AIAgent", "method": call, "answer": answer,
                        "tool_calls": int(receipt is not None)}
            if expected == "apply":
                check(call is not None and msg["apply"] == call and receipt is None,
                      "unapproved or repeated method")
                receipt = execute(opts, call, csv)
                send(sock, receipt)
                expected = "chat"
                continue
            body = msg["chat"]
            tools = body.get("tools") or []
            check(body["model"] == MODEL and len(tools) == 1
                  and tools[0]["function"]["name"] == NAME
                  and tools[0]["function"]["parameters"] == PARAMS, "wrong tool schema")
            messages = body["messages"]
            roles = ["system", "user"] + (["assistant", "tool"] if receipt else [])
            check([m["role"] for m in messages] == roles and messages[1]["content"] == opts.question,
                  "unexpected conversation")
            if receipt:
                check(json.loads(messages[-1]["content"]) == receipt, "modified tool result")
            data = post(opts.port, body)
            choice, = data["choices"]
            result = choice["message"]
            route = data["x_cortiq_route"]["target"]
            if route == "field_proposal" and call is None:
                item, = result["tool_calls"]
                check(choice["finish_reason"] == "tool_calls" and item["function"]["name"] == NAME,
                      "bad proposal")
                call = json.loads(item["function"]["arguments"])
                expected = "apply"
            else:
                answer = result["content"]
                check(choice["finish_reason"] == "stop" and not result.get("tool_calls")
                      and ((receipt and route == "field_host_result" and answer == receipt["result"])
                           or (not receipt and route == "field_blocked"
                               and json.loads(answer) == {"blocked": True, "calls": []})),
                      "invalid answer or server not configured")
                expected = "final"
            send(sock, data)
    raise RuntimeError("missing final answer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "python", "cortiq", "model"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--question", required=True)
    opts = parser.parse_args()
    opts.checkout = opts.checkout.resolve(strict=True)
    check(1024 <= opts.port <= 65535 and not opts.project.startswith("-"), "invalid port or project")
    csv = sys.stdin.buffer.read(128 * 1024 + 1)
    check(0 < len(csv) <= 128 * 1024, "expected an inline CSV on stdin")
    with tempfile.TemporaryDirectory(prefix="one-agent-") as tmp, ExitStack() as stack:
        sock, child = socket.socketpair()
        stack.enter_context(sock)
        stack.enter_context(child)
        home = Path(tmp).resolve()
        sock.settimeout(125)
        proc = subprocess.Popen([opts.python.absolute(), "-IB", Path(__file__).resolve(), "--worker",
                                 str(child.fileno()), opts.checkout], pass_fds=[child.fileno()],
                                cwd=home, env=dict(HOME=str(home), TMPDIR=str(home),
                                                   HERMES_HOME=str(home / "profile"), PATH="/usr/bin:/bin"))
        try:
            child.close()
            result = exchange(opts, sock, csv)
            check(proc.wait(timeout=15) == 0, "Hermes worker failed")
            print(json.dumps(result, ensure_ascii=False))
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        worker(int(sys.argv[2]), sys.argv[3])
    else:
        main()
