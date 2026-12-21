"""Small gateway of the Embryo-340M Space. The public CMF runs in `cortiq serve`.

/api/table  asks the ready table memory of the file a free-text question.
/api/teach  teaches a visitor's own topic into a temporary copy of the file and asks it in a new process.
/api/probe  runs an editable table question through that same CMF.

/api/chat  forwards a dialog to the engine's chat endpoint.
/api/test  runs one case of tests.json in the same prompt format as the measured runs and grades it here:
           agent tasks loop over lookup / terminal, and the engine itself answers calc and table calls.
/api/hermes  runs one model step of a recorded Hermes Agent conversation (hermes_chains.json): the history up to
           that step goes to the engine with Hermes's own system prompt and tools, and the reply is compared with
           the recorded right step. The tool results are the recorded ones; nothing here runs a tool.
"""
import json
import os
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import checks
from probes import build_probe, grade_probe
import tablebook

ROOT = Path(__file__).resolve().parent
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/memory.js": ("memory.js", "text/javascript; charset=utf-8"),
    "/quantity80.json": ("quantity80.json", "application/json; charset=utf-8"),
    "/memory.css": ("memory.css", "text/css; charset=utf-8"),
    "/topics.json": ("topics.json", "application/json; charset=utf-8"),
    "/lab.js": ("lab.js", "text/javascript; charset=utf-8"),
    "/lab.css": ("lab.css", "text/css; charset=utf-8"),
    "/probe_results.json": ("probe_results.json", "application/json; charset=utf-8"),
    "/benchmarks.json": ("benchmarks.json", "application/json; charset=utf-8"),
    "/chat.js": ("chat.js", "text/javascript; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/tests.json": ("tests.public.json", "application/json; charset=utf-8"),
    "/hermes.js": ("hermes.js", "text/javascript; charset=utf-8"),
    "/hermes.css": ("hermes.css", "text/css; charset=utf-8"),
    "/hermes_chains.json": ("hermes_chains.json", "application/json; charset=utf-8"),
}
MAX_BODY = 32768
MAX_MESSAGES = 16
MAX_TEXT = 1500
MAX_TOKENS = 320
INFLIGHT = threading.BoundedSemaphore(2)
ENGINE_PORT = int(os.environ.get("CORTIQ_PORT", "18080"))
ENGINE = f"http://127.0.0.1:{ENGINE_PORT}"
ASSISTANT = "<|im_start|>assistant\n"
TESTS = json.loads((ROOT / "tests.json").read_text(encoding="utf-8"))
CASES = {(s["id"], c["id"]): (s["kind"], c) for s in TESTS["sets"] for c in s["cases"]}
CHAINS = {c["id"]: c for c in json.loads((ROOT / "hermes_chains.json").read_text(encoding="utf-8"))["chains"]}
HERMES_TOKENS = 400


def validate(value):
    """The request the engine sees: user text and history, nothing else."""
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object.")
    messages = value.get("messages")
    if not isinstance(messages, list) or not 1 <= len(messages) <= MAX_MESSAGES:
        raise ValueError(f"Send 1 to {MAX_MESSAGES} messages.")
    clean = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            raise ValueError("Each message needs the role user or assistant.")
        text = m.get("content")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Enter a message first.")
        if len(text.strip()) > MAX_TEXT:
            raise ValueError(f"Each message must fit in {MAX_TEXT} characters.")
        clean.append({"role": m["role"], "content": text.strip()})
    if clean[-1]["role"] != "user":
        raise ValueError("The last message must come from the user.")
    tokens = value.get("max_tokens", 256)
    if not isinstance(tokens, int) or isinstance(tokens, bool):
        raise ValueError("max_tokens must be a number.")
    return {
        "model": "embryo-340m",
        "messages": clean,
        "max_tokens": max(1, min(tokens, MAX_TOKENS)),
        "temperature": 0,
        "stream": value.get("stream") is True,
    }


class Engine:
    def __init__(self, binary, model):
        self.binary, self.model = binary, model
        self.process = None
        self.ready = False
        self.lock = threading.Lock()
        self.stopping = False

    def start(self):
        # Two vCPUs: one slot, so a request gets both cores (cortiq 0.9.28 runs the batched prefill and the
        # pool on both).
        env = dict(os.environ, CMF_GPU="0", CMF_SERVE_SLOTS="1", RUST_LOG="warn", CMF_FIELD_PROJECT=tablebook.PROJECT)
        self.process = subprocess.Popen(
            [self.binary, "serve", self.model, "--port", str(ENGINE_PORT), "--host", "127.0.0.1"],
            env=env,
            stdout=subprocess.DEVNULL,
        )
        threading.Thread(target=self.watch, daemon=True).start()

    def watch(self):
        while True:
            alive = self.process.poll() is None
            ok = False
            if alive:
                try:
                    with urlopen(f"{ENGINE}/healthz", timeout=3) as r:
                        ok = r.status == 200
                except (URLError, OSError):
                    ok = False
            self.ready = ok
            if not alive:
                with self.lock:
                    if not self.stopping:
                        self.start()
                return
            time.sleep(2 if ok else 0.5)

    def stop(self):
        with self.lock:
            self.stopping = True
            if self.process and self.process.poll() is None:
                self.process.terminate()


ENGINE_PROC = Engine(os.environ.get("CORTIQ_BIN", "cortiq"), os.environ.get("CMF_MODEL", "model.cmf"))
WORKSHOP = tablebook.Workshop(ENGINE_PROC.binary, Path(ENGINE_PROC.model).resolve(), os.environ.get("TEACH_DIR", "/tmp/embryo-teach"))
TEACH = {"preview": WORKSHOP.preview, "learn": WORKSHOP.learn, "ask": WORKSHOP.recall}


def complete(prompt, max_tokens, builtin=False, stop=None):
    """One raw completion; `builtin`: the engine answers calc / table calls itself and generates on."""
    body = {"model": "embryo-340m", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0}
    if builtin:
        body["builtin_tools"] = True
    if stop:
        body["stop"] = stop
    req = Request(f"{ENGINE}/v1/completions", data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=300) as r:
        return json.load(r)


def usage_of(r):
    u = r.get("usage") or {}
    return u.get("completion_tokens", 0)


def run_agent(case):
    """The lookup loop of the measured runs: lookup gets the task's reference cards, terminal ends the task,
    calc / table go to the engine. At most three lookups."""
    prompt, steps, tokens = case["prompt"], [], 0
    answer, finish = "", "no_answer"
    for _ in range(4):
        r = complete(prompt, 200, builtin=True)
        tokens += usage_of(r)
        text = r["choices"][0]["text"]
        done = r.get("x_cortiq_tools")
        if done:
            for th in checks.THINK_RE.findall(done["transcript"]):
                steps.append({"kind": "think", "text": th.strip()})
            for call in done["calls"]:
                steps.append({"kind": "engine", "name": call["name"], "arguments": call["arguments"], "result": call["result"]})
            prompt += done["transcript"]
        think, _ = checks.split_think(text)
        calls = checks.TOOL_CALL_RE.findall(text)
        if think:
            steps.append({"kind": "think", "text": think})
        if not calls:
            answer, finish = checks.plain_answer(text), "plain"
            steps.append({"kind": "answer", "text": answer})
            break
        parsed = []
        for c in calls:
            try:
                o = json.loads(c)
                args = o.get("arguments", {}) if isinstance(o, dict) else None
                parsed.append((o.get("name"), args) if isinstance(args, dict) else (None, {}))
            except ValueError:
                parsed.append((None, {}))
        term = next((a for n, a in parsed if n == "terminal"), None)
        if term is not None:
            answer, finish = str(term.get("command", "")).strip(), "terminal"
            steps.append({"kind": "call", "name": "terminal", "arguments": term})
            break
        if any(n != "lookup" for n, _ in parsed):
            finish = "malformed"
            steps.append({"kind": "answer", "text": text.strip()})
            break
        prompt += text.strip() + "<|im_end|>\n"
        for _, a in parsed:
            body = case["cards"] if (case["cards"] and str(a.get("query", "")).strip()) else "No cards found."
            steps.append({"kind": "call", "name": "lookup", "arguments": a})
            steps.append({"kind": "cards", "text": body})
            prompt += "<|im_start|>tool\n<tool_response>\n" + body + "\n</tool_response><|im_end|>\n"
        prompt += ASSISTANT
    return {"ok": checks.grade_agent(case, answer), "answer": answer, "finish": finish, "steps": steps, "tokens": tokens}


def run_bfcl(case):
    r = complete(case["prompt"], case["max_tokens"], stop=["<|im_end|>", "<|endoftext|>"])
    think, visible = checks.split_think(r["choices"][0]["text"])
    ok, calls = checks.grade_bfcl(case, visible)
    return {"ok": ok, "think": think, "answer": visible, "calls": calls, "tokens": usage_of(r)}


def run_ifeval(case):
    r = complete(case["prompt"], case["max_tokens"], stop=["<|im_end|>", "<|endoftext|>"])
    think, visible = checks.split_think(r["choices"][0]["text"])
    ok, each = checks.grade_ifeval(case, visible)
    return {"ok": ok, "think": think, "answer": visible, "each": each, "tokens": usage_of(r)}


def hermes_case(value):
    """(chain, step) of a model step that is not given in the history."""
    chain, step = CHAINS.get(str(value.get("chain"))), value.get("step")
    if chain is None:
        raise ValueError("No such conversation.")
    if not isinstance(step, int) or isinstance(step, bool) or not 0 <= step < len(chain["turns"]):
        raise ValueError("No such step.")
    turn = chain["turns"][step]
    if turn["role"] != "assistant" or turn.get("given"):
        raise ValueError("This step is not the model's.")
    return chain, step


def hermes_messages(chain, upto):
    """The OpenAI-format history Hermes Agent sends: earlier calls as tool_calls, results as tool messages."""
    out = [{"role": "system", "content": chain["system"]}]
    for t in chain["turns"][:upto]:
        if t["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": "c", "content": t["content"]})
        elif t["role"] == "user":
            out.append({"role": "user", "content": t["content"]})
        elif "calls" in t:
            out.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                for c in t["calls"]]})
        else:
            out.append({"role": "assistant", "content": t["text"]})
    return out


def run_hermes(case):
    chain, step = case
    want = chain["turns"][step]
    body = {"model": "embryo-340m", "messages": hermes_messages(chain, step), "tools": chain["tools"],
            "max_tokens": HERMES_TOKENS, "temperature": 0}
    req = Request(f"{ENGINE}/v1/chat/completions", data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=300) as r:
        a = json.load(r)
    m = a["choices"][0]["message"]
    calls = []
    for c in m.get("tool_calls") or []:
        f = c.get("function") or {}
        try:
            args = json.loads(f.get("arguments") or "{}")
        except ValueError:
            args = {"unparsed": f.get("arguments")}
        calls.append({"name": f.get("name"), "arguments": args})
    think, text = checks.split_think(m.get("content") or "")
    think = think or (m.get("reasoning_content") or "").strip()
    if "calls" in want:
        match = calls == want["calls"]
    else:
        match = not calls and " ".join(text.split()) == " ".join(want["text"].split())
    u = a.get("usage") or {}
    return {"ok": match, "calls": calls, "text": text, "think": think, "route": a.get("x_cortiq_route"),
            "prompt_tokens": u.get("prompt_tokens", 0), "tokens": u.get("completion_tokens", 0)}


RUNNERS = {"hermes": run_hermes, "agent": run_agent, "bfcl": run_bfcl, "ifeval": run_ifeval,
           "probe": lambda case: grade_probe(case, run_agent(case)),
           "table": lambda case: tablebook.ask(ENGINE, case),
           "teach": lambda case: TEACH[case["step"]](case)}


class Handler(BaseHTTPRequestHandler):
    server_version = "embryo-space"
    sys_version = ""

    def log_message(self, *_):
        # User text never reaches a log; the access line carries nothing useful either.
        pass

    def send_json(self, code, value):
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/health":
            self.send_json(200, {"ready": ENGINE_PROC.ready, "cpus": os.cpu_count()})
            return
        entry = STATIC.get(path)
        if entry is None:
            self.send_json(404, {"error": "Not found."})
            return
        body = (ROOT / entry[0]).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", entry[1])
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= MAX_BODY:
            raise ValueError("The request is too long.")
        return json.loads(self.rfile.read(length))

    def do_POST(self):
        if self.path not in ("/api/chat", "/api/test", "/api/probe", "/api/table", "/api/teach", "/api/hermes"):
            self.send_json(404, {"error": "Not found."})
            return
        try:
            value = self.read_json()
            if self.path == "/api/chat":
                request = validate(value)
            elif self.path == "/api/probe":
                kind, case = "probe", build_probe(value)
            elif self.path == "/api/hermes":
                kind, case = "hermes", hermes_case(value)
            elif self.path == "/api/table":
                kind, case = "table", value
                tablebook.clean_question(value.get("question"))
            elif self.path == "/api/teach":
                kind, case = "teach", value
                if value.get("step") not in TEACH:
                    raise ValueError("Unknown step.")
            else:
                key = (str(value.get("set")), str(value.get("id")))
                if key not in CASES:
                    raise ValueError("No such test.")
                kind, case = CASES[key]
        except (ValueError, json.JSONDecodeError, AttributeError) as e:
            self.send_json(400, {"error": str(e)})
            return
        if not ENGINE_PROC.ready:
            self.send_json(503, {"error": "The model is still loading."})
            return
        if not INFLIGHT.acquire(timeout=120):
            self.send_json(503, {"error": "The Space is busy, try again in a moment."})
            return
        try:
            if self.path == "/api/chat":
                self.forward(request)
            else:
                t0 = time.time()
                try:
                    result = RUNNERS[kind](case)
                except ValueError as e:
                    self.send_json(400, {"error": str(e)})
                    return
                except (HTTPError, URLError, OSError, subprocess.TimeoutExpired):
                    self.send_json(502, {"error": "The engine did not answer."})
                    return
                result["seconds"] = round(time.time() - t0, 3)
                self.send_json(200, result)
        finally:
            INFLIGHT.release()

    def forward(self, request):
        req = Request(
            f"{ENGINE}/v1/chat/completions",
            data=json.dumps(request).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            upstream = urlopen(req, timeout=300)
        except HTTPError as e:
            self.send_json(502, {"error": f"The engine answered {e.code}."})
            return
        except (URLError, OSError):
            self.send_json(502, {"error": "The engine did not answer."})
            return
        with upstream:
            if not request["stream"]:
                self.send_json(200, json.load(upstream))
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            try:
                for line in upstream:
                    self.wfile.write(line)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass


def main():
    ENGINE_PROC.start()
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "7860"))
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.daemon_threads = True

    def stop(*_):
        ENGINE_PROC.stop()
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
