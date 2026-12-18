import json
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[2] / "benchmark" / "contributions" / "u4"
AUDIT = runpy.run_path(str(ROOT / "audit-drafts.py"))["audit"]


class DraftAuditTest(unittest.TestCase):
    def setUp(self):
        self.rows = [json.loads(line) for line in
                     (ROOT / "draft-candidates.jsonl").read_text(encoding="utf-8").splitlines()]
        self.overrides = json.loads((ROOT / "draft-family-overrides.json").read_text(encoding="utf-8"))

    def test_public_rehearsal_is_stable_and_does_not_split_families(self):
        result = AUDIT(self.rows, self.overrides, "u4-public-rehearsal-v1-815")
        self.assertEqual(result, AUDIT(list(reversed(self.rows)), self.overrides,
                                       "u4-public-rehearsal-v1-815"))
        self.assertEqual(result["dataset_status"], "public_drafts_only_not_a_sealed_holdout")
        self.assertEqual(result["partition_counts"], {
            "public_dev_rehearsal": 30, "public_holdout_rehearsal": 70})
        assignments = result["assignments"]
        for first, last in [(1, 3), (22, 97), (32, 42), (36, 41)]:
            self.assertEqual(assignments[f"u4_draft_{first:03}"],
                             assignments[f"u4_draft_{last:03}"])
        self.assertTrue(all(set(counts) == set(result["categories"])
                            for counts in result["partition_categories"].values()))

    def test_rejects_normalized_duplicate(self):
        self.rows[1]["question"] = "  " + self.rows[0]["question"].upper()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            AUDIT(self.rows, self.overrides, "test")

    def test_rejects_unknown_override(self):
        with self.assertRaisesRegex(ValueError, "unknown family"):
            AUDIT(self.rows, {"unknown": "schedule_1"}, "test")
