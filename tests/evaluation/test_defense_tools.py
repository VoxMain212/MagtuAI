"""Regression checks for the hand-off guard and open scoring (no hidden inputs)."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import unittest

DEFENSE = Path(__file__).resolve().parents[2] / "benchmark/contributions/u4/defense"

def load(name, suffix):
    spec = spec_from_file_location(name, DEFENSE / suffix)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

class Valid:
    def is_valid(self, row):
        return True

class DefenseToolsTest(unittest.TestCase):
    def setUp(self):
        self.guard = load("freeze_guard", "review/freeze_guard.py")
        self.dev = [dict(case_id=f"d{i}", family_id=f"d{i}", question=f"devquestion{i}", split="dev",
                         is_synthetic=False) for i in range(30)]
        self.holdout = [dict(case_id=f"h{i}", family_id=f"h{i}", question=f"holdoutquestion{i}",
                             split="holdout", is_synthetic=False) for i in range(70)]

    def test_minimum_and_open_overlap(self):
        self.guard.check_splits(self.dev, self.holdout, [], Valid())
        with self.assertRaisesRegex(ValueError, "at least 100"):
            self.guard.check_splits(self.dev, self.holdout[1:], [], Valid())
        with self.assertRaisesRegex(ValueError, "public/private overlap"):
            self.guard.check_splits(self.dev, self.holdout, [{"question":"HoldoutQuestion0?"}], Valid())

    def test_family_and_near_duplicate(self):
        self.holdout[0]["family_id"] = "d1"
        with self.assertRaisesRegex(ValueError, "family leak"):
            self.guard.check_splits(self.dev, self.holdout, [], Valid())
        self.holdout[0].update(family_id="h0", question="как получить справку в университете")
        with self.assertRaisesRegex(ValueError, "near-duplicate"):
            self.guard.check_splits(self.dev, self.holdout, [{"question":"как получить справку в университете сегодня"}], Valid())

    def test_economics_boundaries(self):
        econ = load("econ_model", "economics/model.py")
        econ.self_test()
        row = econ.model(econ.BASE | econ.CASES["conservative"], 12.614125, 1000)
        self.assertEqual(row["daily_capacity"], 941)
        self.assertEqual(row["monthly_overflow"], 1770)

    def test_partial_score_matches_explicit_classification(self):
        score = load("defense_score", "metrics/score.py").score
        retest = DEFENSE.parent / "corpus-pilot-retest-2026-12-19"
        args = (retest / "run", retest / "reviews.jsonl")
        self.assertIsNone(score(*args, None)["overall"]["partly_correct_answers"]["value"])
        assessed = score(*args, DEFENSE / "metrics/retest-grades.csv")["overall"]
        self.assertEqual(assessed["partly_correct_answers"]["numerator"], 3)
        self.assertEqual(assessed["partly_correct_answers"]["denominator"], 22)
        self.assertEqual(assessed["scenario_success"]["numerator"], 24)
