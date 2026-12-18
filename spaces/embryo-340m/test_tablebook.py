"""Offline tests: python3 -B -m unittest -v test_tablebook"""
import json
import tempfile
import unittest
from pathlib import Path

import tablebook

TOPICS = json.loads(Path(tablebook.__file__).with_name("topics.json").read_text(encoding="utf-8"))
ROWS = [{"id": "Ada", "a": 3, "b": 4}, {"id": "Bor", "a": 5, "b": 2}]
NAMES = {"en": {"entity": "bakery", "a": "trays", "b": "buns per tray", "mul": "buns"},
         "ru": {"entity": "пекарня", "a": "противни", "b": "булочки на одном противне", "mul": "булочки"}}


class Tablebook(unittest.TestCase):
    def test_table(self):
        self.assertEqual(tablebook.clean_table(ROWS, "rows", "seats"), "id,rows,seats\nAda,3,4\nBor,5,2")
        for bad in (None, [], ROWS * 2, [{"id": "total", "a": 1, "b": 1}], [{"id": "x,y", "a": 1, "b": 1}],
                    [{"id": "Ada", "a": True, "b": 1}], [{"id": "Ada", "a": 1.5, "b": 1}], [{"id": "Ada", "a": -1, "b": 1}]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tablebook.clean_table(bad, "rows", "seats")

    def test_question(self):
        self.assertEqual(tablebook.clean_question("  How\nmany? "), "How many?")
        for bad in (None, "", " ", "x" * 301):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tablebook.clean_question(bad)

    def test_schema(self):
        self.assertEqual(tablebook.clean_schema(NAMES)["ru"], NAMES["ru"])
        for key, value in (("a", "buns"), ("a", ""), ("a", "x{}"), ("a", None)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                tablebook.clean_schema({**NAMES, "en": {**NAMES["en"], key: value}})

    def test_reply(self):
        refused = tablebook.slim({"blocked": True, "reason": "unexplained_words", "words": ["kids"],
                                  "reading": {"op": "argmax", "column": "mul"}, "calls": []})
        self.assertEqual((refused["answer"], refused["words"], refused["reading"]["op"]), (None, ["kids"], "argmax"))
        unnamed = tablebook.slim({"blocked": True, "reason": "unnamed_quantity", "words": ["largest"],
                                  "columns": ["classes", "pupils per class", "pupils"], "calls": []})
        self.assertEqual((unnamed["columns"][0], refused["columns"]), ("classes", []))

    def test_word_is_named_once(self):
        self.assertEqual(tablebook.once(["дешёвые", "дешевые", "red"]), ["дешёвые", "red"])
        self.assertEqual(tablebook.once(None), [])

    def test_failed_lesson_leaves_no_file(self):
        with tempfile.TemporaryDirectory() as d:
            shop = tablebook.Workshop("cortiq", "model.cmf", d)

            def broken(*args):
                Path(args[-1]).write_bytes(b"half")
                raise ValueError("stopped")
            shop.run = broken
            names = {"entity": "shop", "a": "shelves", "b": "books per shelf", "mul": "books"}
            lesson = {"schema": {"en": names, "ru": names}, "rows": [{"id": "A", "a": 2, "b": 3}],
                      "question": "How many books?", "op": "sum", "column": "mul", "answer": "6"}
            with self.assertRaises(ValueError):
                shop.learn(lesson)
            self.assertEqual(([], {}), (list(Path(d).iterdir()), shop.copies))

    def test_topics_match_the_server(self):
        self.assertEqual({t["id"]: tuple(t["columns"]) for t in TOPICS["topics"]}, tablebook.TOPICS)
        for t in TOPICS["topics"]:
            methods = {f"{op}:{c}" for op in tablebook.OPS for c in ("a", "b", "mul")}
            self.assertEqual(set(t["plain"]["en"]), methods)
            self.assertLessEqual(set(t["plain"]["ru"]), methods)


if __name__ == "__main__":
    unittest.main()
