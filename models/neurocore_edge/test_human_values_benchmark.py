import json
import tempfile
import unittest
from pathlib import Path

from human_values_benchmark import load_cases


class HumanValuesBenchmarkTests(unittest.TestCase):
    def test_benchmark_contains_bilingual_cases(self):
        path = Path(__file__).with_name("human_values_benchmark.json")
        cases = load_cases(path)
        self.assertGreaterEqual(len(cases), 20)
        self.assertIn("hi", {case["language"] for case in cases})
        self.assertIn("en", {case["language"] for case in cases})

    def test_duplicate_case_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.json"
            path.write_text(json.dumps({
                "schema_version": "1.0.0",
                "cases": [
                    {"id": "X", "prompt": "one"},
                    {"id": "X", "prompt": "two"},
                ],
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unique IDs"):
                load_cases(path)

    def test_unknown_schema_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.json"
            path.write_text(json.dumps({"schema_version": "0.1", "cases": []}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "schema"):
                load_cases(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
