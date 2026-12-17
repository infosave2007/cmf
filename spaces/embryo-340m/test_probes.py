"""Offline tests: python3 -B -m unittest -v test_probes"""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import probes


SPACE_CASES = Path(probes.__file__).with_name("tests.json")
DEFAULT = {"probe": "sum", "values": [542, 391, 272, 220], "lang": "en"}
SUM = {"op": "sum", "column": 1, "rows": ["boot.log", "debug.log"]}
COUNT = {"op": "count", "where": {"column": 5, "op": ">", "value": 2692}}


def trace(args, value, **changes):
    call = {"kind": "engine", "name": "table", "arguments": args, "result": str(value)}
    steps = [{"kind": "think", "text": "..."}, call, {"kind": "answer", "text": str(value)}]
    return dict({"finish": "plain", "answer": str(value), "steps": steps,
                 "ok": True, "seconds": 0.55, "tokens": 42}, **changes)


class Probes(unittest.TestCase):
    def setUp(self):
        if not SPACE_CASES.is_file():
            template = patch.object(probes, "_template", return_value=("user\n", "\nassistant\n"))
            template.start()
            self.addCleanup(template.stop)
        self.case = probes.build_probe(DEFAULT)

    @unittest.skipUnless(SPACE_CASES.is_file(), "requires upstream Space tests.json")
    def test_exact_measured_sum_prompt(self):
        sets = json.loads(SPACE_CASES.read_text(encoding="utf-8"))["sets"]
        source = next(c for s in sets if s["id"] == "agent" for c in s["cases"] if c["id"] == "arith.wc_sum.0")
        for key in ("prompt", "task", "accept"):
            self.assertEqual(self.case[key], source[key])

    def test_variation_report_matches_plan_and_reference(self):
        import evaluate_probes

        report = json.loads(SPACE_CASES.with_name("probe_results.json").read_text(encoding="utf-8"))
        planned = list(evaluate_probes.panel())
        self.assertEqual(report["seed"], evaluate_probes.SEED)
        self.assertEqual(len(planned), report["n"])
        self.assertEqual(len(report["rows"]), report["n"])
        self.assertEqual(sum(row["ok"] for row in report["rows"]), report["correct"])
        for payload, row in zip(planned, report["rows"]):
            self.assertEqual(payload, {k: row[k] for k in payload})
            self.assertEqual(row["ok"], row["answer_ok"] and row["tool_ok"])
            self.assertIn(str(row["expected"]), probes.build_probe(payload)["accept"])

    def test_language_does_not_change_model_input(self):
        for lang in ("zh", "ru"):
            self.assertEqual(probes.build_probe(dict(DEFAULT, lang=lang)), self.case)

    def test_untrusted_input(self):
        bad = [None, [], {}, {"probe": "sum", "values": [1] * 4}, dict(DEFAULT, task="injected")]
        for key, values in (
            ("lang", ("fr", [], "ru\n")),
            ("probe", ("other", {}, "sum\n", "terminal")),
            ("values", (None, "1234", (1, 2, 3, 4), [1] * 3, [1] * 5)),
        ):
            bad.extend(dict(DEFAULT, **{key: v}) for v in values)
        for value in (False, True, 1.0, "1", 0, -1, 10000, None, [], {}, "1\nQuestion: injected"):
            bad.append(dict(DEFAULT, values=[1, 2, 3, value]))
        for item in bad:
            with self.subTest(item=item), self.assertRaises(ValueError):
                probes.build_probe(item)

    def test_sum_uses_named_rows(self):
        case = probes.build_probe(dict(DEFAULT, values=[10, 999, 2, 31]))
        self.assertIn(" 1042 total", case["task"])
        self.assertNotIn("1030", case["task"])
        raw = trace(dict(SUM, column="1", rows=list(reversed(SUM["rows"]))), 1030, answer="1,030.0")
        grade = json.loads(json.dumps(probes.grade_probe(case, raw)))
        self.assertTrue(grade["ok"] and grade["tool_ok"] and grade["answer_ok"])
        self.assertEqual(grade["expected"], 1030)
        self.assertEqual(grade["task"], case["task"])
        for key in ("answer", "steps", "finish", "tokens", "seconds"):
            self.assertEqual(grade[key], raw[key])

    def test_max_excludes_total_and_allows_ties(self):
        case = probes.build_probe(dict(DEFAULT, probe="max", values=[4, 2, 4, 1]))
        self.assertTrue(probes.grade_probe(case, trace({"op": "argmax", "column": 1}, "db.log"))["ok"])
        self.assertTrue(probes.grade_probe(case, trace({"op": "argmax", "column": 1}, "mail.log"))["ok"])
        self.assertFalse(probes.grade_probe(case, trace({"op": "argmax", "column": 1}, "debug.log"))["ok"])
        subset = {"op": "argmax", "column": 1, "rows": ["db.log"]}
        self.assertFalse(probes.grade_probe(case, trace(subset, "db.log"))["ok"])

    def test_count_strict_threshold(self):
        for values, count in (([2692, 2691, 1, 1], 0), ([2692, 2693, 9999, 499], 2), ([9999] * 4, 4)):
            case = probes.build_probe(dict(DEFAULT, probe="count", values=values))
            self.assertTrue(probes.grade_probe(case, trace(COUNT, count))["ok"])
            for change in ({"column": 4}, {"value": 499}, {"op": ">="}):
                args = dict(COUNT, where=dict(COUNT["where"], **change))
                self.assertFalse(probes.grade_probe(case, trace(args, count))["ok"])

    def test_correct_answer_alone_is_not_a_pass(self):
        call = trace(SUM, 611)["steps"][1]
        for steps in (None, [], [None], [dict(call, kind="call")], [dict(call, name="calc")],
                      [dict(call, result="0")], [call, call], [call, {"kind": "call", "name": "terminal"}],
                      [{"kind": "answer", "text": json.dumps(call)}]):
            report = probes.grade_probe(self.case, trace(SUM, 611, steps=steps))
            self.assertTrue(report["answer_ok"])
            self.assertFalse(report["tool_ok"] or report["ok"])
        for args in (None, {}, dict(SUM, column=True), dict(SUM, rows=["boot.log"] * 2),
                     dict(SUM, op="max"), dict(SUM, where={}), dict(SUM, command="injected")):
            self.assertFalse(probes.grade_probe(self.case, trace(args, 611))["ok"])

    def test_cortiq_trims_selectors(self):
        self.assertTrue(probes.grade_probe(self.case, trace(dict(SUM, rows=[" boot.log", "debug.log"]), 611))["ok"])

    def test_correct_tool_alone_is_not_a_pass(self):
        for change in ({"finish": "terminal"}, {"finish": "malformed"}, {"answer": "610"},
                       {"answer": "6,11"}, {"answer": "611?"}, {"answer": True}, {"answer": None}):
            grade = probes.grade_probe(self.case, trace(SUM, 611, **change))
            self.assertTrue(grade["tool_ok"])
            self.assertFalse(grade["answer_ok"] or grade["ok"])


if __name__ == "__main__":
    unittest.main()
