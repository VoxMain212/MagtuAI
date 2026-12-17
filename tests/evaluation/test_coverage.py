import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from magtuai.evaluation.coverage import FIELDS, TOPICS, score_coverage


class CoverageTests(unittest.TestCase):
    def test_partial_coverage_and_snapshot_mismatch(self):
        rows = [dict(zip(FIELDS, (f"{topic}_{i}", topic, "Типовой вопрос",
                                  "", "", "", "not_checked", "")))
                for topic in TOPICS for i in range(5)]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "coverage.csv"

            def write():
                with path.open("w", encoding="utf-8", newline="") as out:
                    writer = csv.DictWriter(out, fieldnames=FIELDS)
                    writer.writeheader()
                    writer.writerows(rows)

            write()
            self.assertIsNone(score_coverage(path)["overall"]["coverage_checked"])
            annotation = {"as_of": "2026-12-17", "knowledge_digest": "0" * 64,
                          "source_locator": "Проверенный материал или журнал поиска", "reviewer": "u4"}
            rows[0].update(annotation, verdict="covered")
            rows[1].update(annotation, verdict="gap")
            write()
            result = score_coverage(path)
            self.assertEqual(result["overall"]["coverage_checked"], .5)
            self.assertEqual(result["overall"]["not_checked"], 48)
            self.assertIsNone(result["overall"]["coverage_final"])
            rows[1]["knowledge_digest"] = "1" * 64
            write()
            with self.assertRaisesRegex(ValueError, "mix"):
                score_coverage(path)
