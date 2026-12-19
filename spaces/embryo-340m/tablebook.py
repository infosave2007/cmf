"""Table memory of the Space: ask the ready demo project, or teach a topic of your own into a temporary copy of the file.

Asking goes to the running server (`/field demo TOPIC`). Teaching runs the same commands a user runs at home:
`cortiq agent --preview`, `cortiq memory learn`, and then `cortiq agent` in a new process on the new file.
"""
import json
import os
import re
import secrets
import subprocess
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

PROJECT = "demo"
TOPICS = {"theatre": ("rows", "seats_per_row"), "school": ("classes", "pupils_per_class"),
          "hotel": ("floors", "rooms_per_floor"), "orchard": ("trees", "apples_per_tree")}
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,31}")
LABEL = re.compile(r"[^\W_][\w '’-]{0,47}")
MAX_QUESTION = 300
MAX_ROWS = 12
KEEP = 4            # taught copies at a time, one model file each
TTL = 900           # seconds a taught copy lives
OPS = ("sum", "min", "max", "argmin", "argmax")


def clean_question(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Type a question first.")
    text = " ".join(value.split())
    if len(text) > MAX_QUESTION:
        raise ValueError(f"The question must fit in {MAX_QUESTION} characters.")
    return text


def clean_table(rows, a, b):
    """Rows {id, a, b} to the three-column CSV the engine reads."""
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_ROWS:
        raise ValueError(f"The table needs 1 to {MAX_ROWS} rows.")
    out, seen = [f"id,{a},{b}"], set()
    for r in rows:
        name = r.get("id") if isinstance(r, dict) else None
        if not isinstance(name, str) or not NAME.fullmatch(name) or name.lower() == "total":
            raise ValueError("Row names: a Latin letter, then letters, digits, - or _.")
        if name in seen:
            raise ValueError("Row names must differ.")
        seen.add(name)
        pair = [r.get("a"), r.get("b")]
        if any(not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= 1_000_000 for v in pair):
            raise ValueError("Numbers must be whole, from 0 to 1,000,000.")
        out.append(f"{name},{pair[0]},{pair[1]}")
    return "\n".join(out)


def clean_schema(value):
    """Visitor labels in English and Russian to a schema with fixed technical names."""
    if not isinstance(value, dict):
        raise ValueError("Fill in the topic first.")
    schema = {"project": "mine", "topic": "topic", "a": "groups", "b": "per_group"}
    for lang in ("en", "ru"):
        part = value.get(lang)
        labels = {}
        for key in ("entity", "a", "b", "mul"):
            text = part.get(key) if isinstance(part, dict) else None
            text = " ".join(text.split()) if isinstance(text, str) else ""
            if not LABEL.fullmatch(text) or len(text.split()) > 6:
                raise ValueError("Each name: 1 to 6 words, letters only.")
            labels[key] = text
        if len({v.lower() for v in labels.values()}) != 4:
            raise ValueError("The four names must differ.")
        schema[lang] = labels
    return schema


def once(words):
    """Cortiq 0.9.53 names a word with "ё" twice, the second time with "е"."""
    seen = {}
    for w in words or []:
        seen.setdefault(w.replace("ё", "е"), w)
    return list(seen.values())


def slim(result):
    """What the page needs of the engine's reply."""
    call = (result.get("calls") or [{}])[0]
    args = call.get("arguments") or {}
    out = {"blocked": bool(result.get("blocked")), "answer": result.get("answer"), "reason": result.get("reason"),
           "words": once(result.get("words")), "new_words": result.get("new_words") or [],
           "columns": result.get("columns") or [],
           "reading": result.get("reading"),
           "op": args.get("op"), "column": args.get("column"), "topic": result.get("inferred_topic")}
    skill = (result.get("decision") or {}).get("skill")
    if skill:
        out["skill"] = {"role": skill["role"], "p": round(skill["p"], 4), "other": round(skill["other"], 4)}
    return out


def ask(engine, value):
    """One question to the demo project of the running server."""
    topic = value.get("topic")
    if topic not in TOPICS:
        raise ValueError("No such topic.")
    question, csv = clean_question(value.get("question")), clean_table(value.get("rows"), *TOPICS[topic])
    body = {"model": "embryo-340m", "temperature": 0, "max_tokens": 64,
            "messages": [{"role": "user", "content": f"/field {PROJECT} {topic}\n{question}\n{csv}"}]}
    req = Request(f"{engine}/v1/chat/completions", data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=60) as r:
        return slim(json.loads(json.load(r)["choices"][0]["message"]["content"]))


class Workshop:
    """Taught copies of the model file. Each visitor gets a random token; nothing is kept past the time limit."""

    def __init__(self, binary, model, folder):
        self.binary, self.model, self.folder = binary, model, Path(folder)
        self.lock = threading.Lock()
        self.copies = {}
        self.folder.mkdir(parents=True, exist_ok=True)
        for old in self.folder.glob("*.cmf"):
            old.unlink(missing_ok=True)

    def run(self, *args):
        r = subprocess.run([self.binary, *args], env=dict(os.environ, CMF_GPU="0", RUST_LOG="error"), text=True, capture_output=True, timeout=180)
        if r.returncode:
            line = (r.stderr.strip().splitlines() or ["The engine refused."])[-1]
            raise ValueError(re.sub(r"^(Error|error):\s*", "", line)[:200])
        return r.stdout

    def drop(self, token):
        item = self.copies.pop(token, None)
        if item:
            item["path"].unlink(missing_ok=True)

    def sweep(self):
        now = time.monotonic()
        for token in [t for t, c in self.copies.items() if now - c["used"] > TTL]:
            self.drop(token)
        while len(self.copies) >= KEEP:
            self.drop(min(self.copies, key=lambda t: self.copies[t]["used"]))

    def preview(self, value):
        schema = clean_schema(value.get("schema"))
        csv = clean_table(value.get("rows"), schema["a"], schema["b"])
        out = self.run("agent", str(self.model), "--project", schema["project"], "--topic", schema["topic"],
                       "--preview", json.dumps(schema, ensure_ascii=False), "-p", clean_question(value.get("question")), "--table", csv)
        return slim(json.loads(out))

    def learn(self, value):
        """The visitor confirmed operation, column and answer: write a new file with this one method."""
        schema = clean_schema(value.get("schema"))
        csv = clean_table(value.get("rows"), schema["a"], schema["b"])
        op, column, answer = value.get("op"), value.get("column"), value.get("answer")
        if op not in OPS or column not in ("a", "b", "mul") or not isinstance(answer, str) or not re.fullmatch(r"[\w, -]{1,400}", answer):
            raise ValueError("Preview the example first.")
        with self.lock:
            self.sweep()
            old = value.get("token")
            base = self.copies[old]["path"] if old in self.copies else self.model
            token = secrets.token_urlsafe(12)
            path = self.folder / f"{token}.cmf"
            try:
                self.run("memory", "learn", str(base), "--schema", json.dumps(schema, ensure_ascii=False), "-p", clean_question(value.get("question")),
                         "--table", csv, "--confirm", f"{op}:{column}:{answer}", "--out", str(path))
            except (ValueError, OSError, subprocess.TimeoutExpired):
                path.unlink(missing_ok=True)
                raise
            self.copies[token] = {"path": path, "used": time.monotonic()}
            self.drop(old)
        return {"token": token, "bytes": path.stat().st_size - Path(self.model).stat().st_size}

    def recall(self, value):
        """A new process opens the taught file. It gets the question and the table, not the topic."""
        item = self.copies.get(value.get("token"))
        if item is None:
            raise ValueError("This copy has expired. Teach it again.")
        item["used"] = time.monotonic()
        csv = clean_table(value.get("rows"), "groups", "per_group")
        out = self.run("agent", str(item["path"]), "--project", "mine", "-p", clean_question(value.get("question")), "--table", csv)
        return slim(json.loads(out))
