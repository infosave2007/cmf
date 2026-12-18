#!/usr/bin/env python3
"""Cross-process ONE field smoke test. Synthetic values, CPU, no network.
Usage: python3 scripts/field_acceptance.py /path/to/cortiq /path/to/live.cmf
Needs space for two disposable CMFs next to the input. Never modifies it.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


# Every file must refuse these two the same way at the preview, at the lesson and after it.
RAIN = "Сколько всего рядов во всех театрах, если пойдёт дождь?"
LONG = ("Пожалуйста, внимательно пересчитайте и обязательно перепроверьте: сколько всего рядов насчитывается во всех "
        "перечисленных театрах, " + "включая государственные, муниципальные, экспериментальные, " * 7 + "вместе взятых?")


def main():
    if not __debug__:
        raise RuntimeError("Do not disable test assertions")
    binary, model = map(Path, sys.argv[1:])
    binary, model = binary.resolve(strict=True), model.resolve(strict=True)
    env = dict(os.environ, CMF_GPU="0", CMF_BUILTIN_HELP="0")

    def call(*args, reject=False):
        r = subprocess.run([binary, *args], env=env, timeout=160, text=True,
                           capture_output=True)
        if reject:
            assert r.returncode > 0 and "panicked" not in r.stderr, r
        elif r.returncode:
            raise RuntimeError(r.stderr)
        return r.stdout

    def data(*args):
        return json.loads(call(*args))

    schema = json.dumps({
        "project": "stage", "topic": "theatre", "a": "rows", "b": "capacity",
        "en": {"entity": "theatre", "a": "rows", "b": "seats per row", "mul": "seats"},
        "ru": {"entity": "театр", "a": "ряды", "b": "места в одном ряду", "mul": "места"},
    }, ensure_ascii=False)
    prompts = [
        "What is the largest number of rows among all the theatres?",
        "What is the largest number of seats per row among all the theatres?",
        "What is the largest total number of seats in a single theatre?",
    ]
    other = [
        "Сколько рядов в театре с наибольшим количеством рядов?",
        "Каково максимальное число мест в одном ряду среди всех театров?",
        "Какое самое большое общее число мест в одном театре?",
    ]
    csv = "id,rows,capacity\nBelle,21,4\nLuna,9,17\nVega,11,15"
    fresh = "capacity,id,rows\n18,Gamma,19\n7,Delta,29\n23,Epsilon,8"

    def ask(path, prompt, table, *args, scope="stage"):
        return data("agent", path, "--project", scope, "--topic", "theatre",
                    "-p", prompt, "--table", table, *args)

    def learned(src, dst, i, confirmation, reject=False):
        call("memory", "learn", src, "--schema", schema, "-p", prompts[i],
             "--table", csv, "--confirm", confirmation, "--out", dst, reject=reject)
        assert dst.exists() != reject

    def check(result, role, expected, route="field_card"):
        assert result["route"] == route and not result["blocked"], result
        assert result["answer"] == str(expected), result
        assert result["calls"] == [{"name": "table", "arguments": {
            "op": "max", "column": role}, "result": str(expected)}], result

    def blocked(result, reason):
        assert result["blocked"] and result["reason"] == reason, result
        assert not result["calls"] and result["answer"] is None, result

    def lesson(src, dst, question, confirmation, reject=False):
        call("memory", "learn", src, "--schema", schema, "-p", question, "--table", csv,
             "--confirm", confirmation, "--out", dst, reject=reject)
        assert dst.exists() != reject

    def grow(src, out):
        """Words join a stored method one lesson at a time; what a recall refuses cannot be taught."""
        for question, reason in ((RAIN, "more_than_the_table"), (LONG, "question_too_long"), (LONG * 4, "question_too_long")):
            blocked(ask(src, question, csv, "--preview", schema), reason)
            lesson(src, out, question, "sum:a:41", reject=True)
        plain, steps = "How many rows are there in all the theatres?", []
        lesson(src, out, plain, "sum:a:41")
        for question, word in (("How many rows do the theatres own altogether?", "own"),
                               ("How many rows did we rent in all the theatres?", "rent")):
            refused = ask(out, question, fresh)
            blocked(refused, "unexplained_words")
            assert refused["words"] == [word] and refused["reading"] == {"op": "sum", "column": "a"}, refused
            count = len(data("memory", "list", out)["methods"])
            more = out.with_name(word + ".cmf")
            lesson(out, more, question, "sum:a:41")
            out.unlink()
            out = more
            steps.append((question, word))
            methods = data("memory", "list", out)["methods"]
            assert len(methods) == count and methods[-1]["words"] == [w for _, w in steps], methods
            for q in (plain, *(q for q, _ in steps)):
                result = ask(out, q, fresh)
                assert not result["blocked"] and result["answer"] == "56", result
            lesson(out, out.with_name("again.cmf"), question, "sum:a:41", reject=True)
        check(ask(out, other[0], fresh), "a", 29)
        # What no column holds is refused; "the largest" by what is settled by a lesson.
        for question, word in (("Which theatre has the cheapest seats?", "cheapest"),
                               ("Which theatre has the largest seats?", "largest"),
                               ("В каком театре самые удобные места?", "удобные")):
            refused = ask(out, question, fresh)
            blocked(refused, "unexplained_words")
            assert word in refused["words"], refused
        question, taught = "Which theatre is the largest?", out.with_name("largest.cmf")
        refused = ask(out, question, fresh)
        blocked(refused, "unnamed_quantity")
        assert refused["words"] == ["largest"] and len(refused["columns"]) == 3, refused
        seen = ask(out, question, csv, "--preview", schema)
        assert not seen["blocked"] and seen["new_words"] == ["largest"], seen
        picked = seen["calls"][0]["arguments"]
        lesson(out, taught, question, f"{picked['op']}:{picked['column']}:{seen['answer']}")
        result = ask(taught, question, fresh)
        assert not result["blocked"] and result["calls"][0]["arguments"] == picked, result
        print("Two words added to a stored method, nothing forgotten; a condition is never taught", flush=True)

    before = sha(model)
    baseline = data("selftest", model)
    assert baseline["field_assets_verified"] and baseline["live"]
    assert all(x["pass"] for x in baseline["live"])
    assert not data("memory", "list", model)["methods"]
    blocked(ask(model, other[1], fresh), "absent_topic")
    for q, role, answer in zip(prompts, ["a", "b", "mul"], [21, 17, 165]):
        check(ask(model, q, csv, "--preview", schema), role, answer, "field_preview")
    print("No stored methods; same table + three questions -> 21, 17, 165", flush=True)

    with TemporaryDirectory(prefix="field-test-", dir=model.parent) as td:
        a, b, c = [Path(td, n + ".cmf") for n in ("one", "two", "revoked")]
        learned(model, a, 0, "max:b:21", reject=True)
        learned(model, a, 0, "max:a:22", reject=True)
        learned(model, a, 0, "max:a:21")
        check(ask(a, other[0], fresh), "a", 29)
        blocked(ask(a, other[1], fresh), "absent_method")
        blocked(ask(a, other[0], fresh, scope="different"), "absent_topic")
        call("agent", a, "--project", "stage", "--topic", "theatre", "-p", other[0],
             "--table", fresh.replace("capacity,", "seats,"), reject=True)
        learned(a, b, 1, "max:b:17")
        check(ask(b, other[0], fresh), "a", 29)
        check(ask(b, other[1], fresh), "b", 23)
        blocked(ask(b, other[2], fresh), "absent_method")
        # The topic matcher may legitimately reject even a successful
        # explicit-topic prompt; never let it guess a different method.
        weak = data("agent", b, "--project", "stage", "-p", prompts[1], "--table", fresh)
        if weak["blocked"]:
            blocked(weak, "uncertain_topic")
        else:
            check(weak, "b", 23)
        auto = data("agent", b, "--project", "stage", "-p",
                    "В театре сколько максимум мест в одном ряду?", "--table", fresh)
        check(auto, "b", 23)
        assert auto["inferred_topic"] == "theatre"
        unrelated = data("agent", b, "--project", "stage", "-p", "Who won the race?",
                         "--table", fresh)
        blocked(unrelated, "uncertain_topic")
        methods = data("memory", "list", b)["methods"]
        assert [m["role"] for m in methods] == ["a", "b"]
        for m in methods:
            assert m == {"schema": json.loads(schema), "role": m["role"], "op": "max"}
        print("After restarts: English examples -> Russian, reordered CSV -> 29 and 23", flush=True)
        a.unlink()  # only our own expired test copy, not the user-supplied model
        call("memory", "revoke", b, "--project", "stage", "--topic", "theatre",
             "--op", "max", "--role", "a", "--out", c)
        blocked(ask(c, other[0], fresh), "absent_method")
        check(ask(c, other[1], fresh), "b", 23)
        check(ask(b, other[0], fresh), "a", 29)
        grow(b, Path(td, "grown.cmf"))
        after = data("selftest", c)
        assert after == baseline, (after, baseline)
    assert sha(model) == before
    print("PASS: wrong approvals, isolation, schema drift, new words, conditions, revoke, retention and source SHA")


if __name__ == "__main__":
    main()
