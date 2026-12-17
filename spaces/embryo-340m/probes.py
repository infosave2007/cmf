"""Live, editable table probes. The model chooses the tool; this module never runs a command.

Values are db.log, debug.log, mail.log, boot.log, in that order. Sum asks for
boot + debug lines, max for the longest file, count for files
strictly larger than 2692 bytes. All UI languages share the English model prompt.
These are demonstrations, not extra rows in the published benchmark.
"""
import json
import re
from functools import lru_cache
from pathlib import Path

FILES = ("db.log", "debug.log", "mail.log", "boot.log")
LIMIT = 2692
QUESTIONS = {
    "sum": "How many lines do boot.log and debug.log have together?",
    "max": "Which file has the most lines?",
    "count": f"How many of these files are larger than {LIMIT} bytes?",
}


@lru_cache(maxsize=1)
def _template():
    """Reuse the exact measured Set R system prompt, without its example table or answer."""
    sets = json.loads(Path(__file__).with_name("tests.json").read_text(encoding="utf-8"))["sets"]
    source = next(c for s in sets if s["id"] == "agent" for c in s["cases"] if c["id"] == "arith.wc_sum.0")
    start, end = source["prompt"].split(source["task"])
    return start, end


def build_probe(payload):
    """Return a case for run_agent; reject arbitrary strings, commands and tool arguments."""
    if type(payload) is not dict or set(payload) != {"probe", "values", "lang"}:
        raise ValueError("Send exactly probe, values and lang.")
    probe, values, lang = payload["probe"], payload["values"], payload["lang"]
    if type(probe) is not str or probe not in QUESTIONS:
        raise ValueError("Choose sum, max or count.")
    if type(lang) is not str or lang not in ("en", "ru", "zh"):
        raise ValueError("Choose en, ru or zh.")
    if type(values) is not list or len(values) != 4 or not all(type(n) is int and 1 <= n <= 9999 for n in values):
        raise ValueError("Send four integers from 1 to 9999.")

    if probe == "count":
        command = "ls -l /var/log/app"
        table = [f"-rw-r--r-- 1 user user {n:5d} Jan 15 10:00 {name}" for name, n in zip(FILES, values)]
        accept = [str(sum(n > LIMIT for n in values))]
    else:
        command = "wc -l *.log"
        table = [f"{n:5d} {name}" for name, n in zip(FILES, values)]
        table.append(f"{sum(values):5d} total")
        accept = ([str(values[3] + values[1])] if probe == "sum" else
                  [name for name, n in zip(FILES, values) if n == max(values)])

    response = "the file name" if probe == "max" else "a number"
    task = "Output of `" + command + "`:\n" + "\n".join(table) + "\n\nQuestion: " + QUESTIONS[probe] + f"\nAnswer with {response}."
    start, end = _template()
    return {
        "id": "probe." + probe, "cat": "arith", "family": "ls_count" if probe == "count" else "wc_" + probe,
        "task": task, "prompt": start + task + end, "cards": None, "accept": accept, "probe": probe,
    }


def _number(value, expected):
    """Accept integers (including a printed thousands separator), not bools or approximate floats."""
    if type(value) is int:
        return value == expected
    if type(value) is not str:
        return False
    return re.fullmatch(rf"(?:{expected}|{expected:,})(?:\.0+)?", value.strip()) is not None


def _column(value, column):
    return (type(value) is int and value == column) or (type(value) is str and value.strip() == str(column))


def _arguments(probe, args):
    op = "argmax" if probe == "max" else probe
    if not isinstance(args, dict) or args.get("op") != op or set(args) - {"op", "column", "where", "rows"}:
        return False
    # A restricted max on a subset can accidentally yield the right number.
    rows = args.get("rows")
    if isinstance(rows, list) and all(isinstance(name, str) for name in rows):
        rows = [name.strip() for name in rows]  # cortiq trims row selectors
    wanted = ("boot.log", "debug.log") if probe == "sum" else FILES
    if rows is None:
        if probe == "sum":
            return False
    elif not (isinstance(rows, list) and len(rows) == len(wanted) and all(name in rows for name in wanted)):
        return False
    where = args.get("where")
    if probe == "count":
        return (_column(args.get("column", 5), 5)
                and isinstance(where, dict) and set(where) == {"op", "column", "value"}
                and _column(where["column"], 5) and where["op"] == ">" and _number(where["value"], LIMIT))
    return _column(args.get("column"), 1) and where is None


def grade_probe(case, result):
    """Grade the server's run_agent trace, not client input or a model-written tool-call string."""
    probe = case["probe"]
    expected = " / ".join(case["accept"]) if probe == "max" else int(case["accept"][0])

    def correct(value):
        if probe == "max":
            return isinstance(value, str) and value.strip() in case["accept"]
        return _number(value, expected)

    steps = result.get("steps")
    tool_ok = False
    if isinstance(steps, list) and all(isinstance(s, dict) for s in steps):
        calls = [s for s in steps if s.get("kind") not in ("think", "answer")]
        if len(calls) == 1:
            call = calls[0]
            tool_ok = (call.get("kind") == "engine" and call.get("name") == "table"
                       and _arguments(probe, call.get("arguments"))
                       and correct(call.get("result")))
    answer_ok = result.get("finish") == "plain" and correct(result.get("answer"))
    return dict(result, probe=probe, task=case["task"], expected=expected,
                tool_ok=tool_ok, answer_ok=answer_ok, ok=tool_ok and answer_ok)
