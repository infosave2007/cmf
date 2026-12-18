"""Guard the language coverage of the public model card, illustrations and Space."""
import re
import unittest
from pathlib import Path

SPACE = Path(__file__).resolve().parent
DOCS = SPACE.parents[1] / "docs" / "hf"
LANGS = ("en", "ru", "zh")


def sections(path):
    parts = re.split(r"^## (?:English|Русский|中文)$", path.read_text(encoding="utf-8"), flags=re.M)
    if len(parts) != 4:
        raise AssertionError(f"Expected English, Русский and 中文 in {path.name}")
    return dict(zip(LANGS, parts[1:]))


class TestDocumentation(unittest.TestCase):
    def test_model_card(self):
        for lang, text in sections(DOCS / "Embryo-340M-cmf.md").items():
            with self.subTest(lang=lang):
                tag = "" if lang == "en" else "." + lang
                self.assertEqual(len(re.findall(r"^#{3,4} ", text, re.M)), 17)
                self.assertEqual(len(re.findall(r"^\|:?-{3,}:?\|", text, re.M)), 9)
                self.assertEqual(text.count("```"), 12)
                self.assertIn("/benchmarks/BENCHMARKS" + tag + ".md", text)
                self.assertIn("/roles/README" + tag + ".md", text)
                for marker in ("embryo-340m-one-q8_2f.cmf", "cortiq selftest ONE.cmf",
                               "cortiq memory remember", "CMF_GPU=cuda", "CMF_GPU=wgpu",
                               "CMF_GPU=1", "CMF_GPU=0", "401/995", "558/995", "231/995", "64/80", "47/80",
                               "R97", "SmolLM2", "Qwen3", "Granite", "verify.py", "roles.py"):
                    self.assertTrue(marker in text, marker)
                images = re.findall(r"^!\[[^\]]+\]\([^\n]+/assets/([^/)]+)\)", text, re.M)
                expected = ["benchmarks-v2" + ("" if lang == "en" else "_" + lang) + ".png"]
                expected += [f"{stem}_{lang}.png" for stem in ("tools", "memory", "quality", "architecture")]
                self.assertCountEqual(images, expected)

    def test_space_and_appendices(self):
        for lang, text in sections(SPACE / "README.md").items():
            with self.subTest(lang=lang):
                tag = "" if lang == "en" else "." + lang
                self.assertIn("embryo_o1_demo_" + lang + ".gif", text)
                self.assertIn("benchmarks-v2" + ("" if lang == "en" else "_" + lang) + ".png", text)
                for marker in ("sync_assets.py", "evaluate_probes.py", "/api/probe", "3402026"):
                    self.assertIn(marker, text)
                for stem, directory in (("README", SPACE / "roles"),
                                         ("BENCHMARKS", DOCS / "embryo-340m" / "benchmarks")):
                    name = stem + tag + ".md"
                    self.assertIn("/" + name, text)
                    self.assertTrue((directory / name).is_file(), name)


if __name__ == "__main__":
    unittest.main()
