"""Check every ensemble and single-seed decision against the Rust reference."""

import hashlib
import io
import json
import unittest
from collections import Counter
from unittest.mock import patch

import roles


class TestField(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = roles.load_demo()

    def test_rust_argmax(self):
        votes = [[row["predicted"], *row["seeds"]] for row in self.rows]
        raw = json.dumps(votes, separators=(",", ":")).encode()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "d8cf8c50f48633268952a2b005e6a984f3b95fd353114d36b08e9a7629b78dbc")
        self.assertEqual(sum(a == b for _, a, b in votes), 74)

    def test_panel(self):
        self.assertEqual([r["id"] for r in self.rows], list(range(1, 81)))
        self.assertEqual(Counter(r["lang"] for r in self.rows), {"en": 40, "ru": 40})
        groups = Counter((r["topic"], r["lang"]) for r in self.rows)
        self.assertEqual(len(groups), 40)
        self.assertEqual(set(groups.values()), {2})
        correct = [r for r in self.rows if r["predicted"] == r["expected"]]
        self.assertEqual(Counter(r["lang"] for r in correct), {"en": 32, "ru": 32})
        self.assertEqual(Counter(r["expected"] for r in self.rows), {"a": 24, "b": 28, "mul": 28})
        self.assertEqual(Counter(r["expected"] for r in correct), {"a": 16, "b": 25, "mul": 23})
        self.assertEqual(sum(r["routed"] for r in self.rows), 65)
        self.assertEqual(sum(r["routed"] for r in correct), 51)

    def test_tie(self):
        self.assertIsNone(roles._choose([1, 0, 1, -1]))

    def test_invalid_input(self):
        invalid = roles.ROW.pack(4096, -20481, *([0] * 862))
        for packet in (b"", bytes(1728), bytes(1729), invalid, "a question"):
            with self.assertRaises(ValueError):
                roles.score(packet)

    def test_modified_file(self):
        for name, (size, _) in roles.FILES.items():
            with patch("pathlib.Path.open", return_value=io.BytesIO(bytes(size))):
                with self.assertRaises(ValueError):
                    roles._read(name)


if __name__ == "__main__":
    unittest.main()
