import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from magtuai.evaluation.metrics import score_run

ROOT = Path(__file__).resolve().parents[2]


class ScoreRunTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.fixture = json.loads((ROOT / "contracts/example.v1.json").read_text(encoding="utf-8"))
        self.reviews_path = self.directory / "reviews.jsonl"
        self.run_id = self.fixture["run"]["run_id"]

    def write_rows(self, name, rows):
        path = self.directory / name
        raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
        path.write_bytes(raw)
        return raw

    def write_run(self, cases, observations, failures, reviews):
        run = dict(self.fixture["run"])
        run["benchmark_digest"] = hashlib.sha256(self.write_rows("cases.jsonl", cases)).hexdigest()
        (self.directory / "run.json").write_text(json.dumps(run), encoding="utf-8")
        self.write_rows("observations.jsonl", observations)
        self.write_rows("failures.jsonl", failures)
        self.write_rows("reviews.jsonl", reviews)

    def case(self, suffix, *, expected="answered", split="dev", **fields):
        case = copy.deepcopy(self.fixture["case"])
        case.update(case_id=f"case_{suffix}", family_id=f"family_{suffix}", split=split)
        if expected != "answered":
            case.update(
                expected_status=expected, knowledge_status="insufficient",
                expected_source_ids=[], relevant_chunk_ids=[], absence_check="Small synthetic corpus.",
                category="out_of_scope",
            )
        return case | fields

    def observation(self, case, status, elapsed):
        observation = copy.deepcopy(self.fixture["observation"])
        observation.update(case_id=case["case_id"], elapsed_ms=elapsed)
        answer = observation["answer"]
        answer["status"] = status
        if status != "answered":
            answer["citations"] = []
            answer["trace"].update(hits=[], context_chunk_ids=[])
            observation["context"] = []
        if status == "unavailable":
            answer["trace"]["error_code"] = "model_timeout"
        return observation

    def review(self, case, **fields):
        return dict(self.fixture["review"], case_id=case["case_id"]) | fields

    def failure(self, case):
        return dict(
            run_id=self.run_id, case_id=case["case_id"], elapsed_ms=1000,
            http_status=None, error_code="transport_timeout", message="timed out",
        )

    def test_manual_arithmetic_and_split(self):
        a = self.case("first", category="multi_evidence", relevant_chunk_ids=["example_schedule_01", "second_relevant"])
        b = self.case("missing", split="holdout")
        c = self.case("refusal", expected="insufficient", split="holdout", topic=None)
        d = self.case("false_refusal", split="holdout")
        e = self.case("unavailable", expected="insufficient")
        hit = self.observation(a, "answered", 12)
        hit["answer"]["trace"]["hits"] = [
            {"chunk_id": "unrelated", "rank": 1, "score": 2},
            {"chunk_id": "example_schedule_01", "rank": 2, "score": 1},
        ]
        # The model got both shown hits (in rank order), but only one is relevant.
        irrelevant = copy.deepcopy(hit["context"][0])
        irrelevant.update(chunk_id="unrelated", text="Irrelevant fixture text.")
        hit["context"].insert(0, irrelevant)
        hit["answer"]["trace"]["context_chunk_ids"].insert(0, "unrelated")
        c_obs = self.observation(c, "insufficient", 8)
        d_obs = self.observation(d, "clarify", 100)
        unavailable = self.observation(e, "unavailable", 999)
        self.write_run(
            [a, b, c, d, e], [hit, c_obs, d_obs, unavailable], [self.failure(b)],
            [
                self.review(a, correctness=False, factual_claims=2, supported_claims=1,
                            has_hallucination=True),
                self.review(c, correctness=None, factual_claims=0, supported_claims=0),
                self.review(d, correctness=False, factual_claims=0, supported_claims=0),
            ],
        )
        result = score_run(self.directory, self.reviews_path)
        group = result["overall"]
        self.assertAlmostEqual(group["recall_at_5"]["value"], 1 / 6)
        self.assertAlmostEqual(group["mrr_at_5"]["value"], 1 / 6)
        self.assertAlmostEqual(group["context_recall"]["value"], 1 / 6)
        self.assertEqual(group["hit_rate_at_5"], {"numerator": 1, "denominator": 3, "value": 1 / 3})
        self.assertEqual(group["multi_evidence_all_annotated_in_search_at_5"]["value"], 0)
        self.assertEqual(group["multi_evidence_all_annotated_in_context"]["denominator"], 1)
        self.assertEqual(group["technical_success_rate"]["value"], .6)
        self.assertEqual(group["unsupported_claims_when_information_missing"]["value"], 0)
        self.assertEqual(group["correctness"]["value"], 0)
        self.assertAlmostEqual(group["false_refusals"]["value"], 1 / 3)
        self.assertEqual(group["faithfulness"]["value"], 0.5)
        self.assertEqual(group["all_claims_supported"]["value"], 0)
        self.assertEqual(group["hallucinations"]["value"], 0.2)
        self.assertEqual(group["technical_failure_rate"]["value"], 0.4)
        self.assertEqual(group["scenario_success"]["value"], 0.2)
        self.assertEqual(group["correct_non_answer_handling"]["value"], 0.5)
        self.assertEqual(group["nontechnical_server_latency_ms"], {"count": 3, "median": 12, "p95": 100})
        self.assertEqual(result["by_split"]["holdout"]["cases"], 3)
        self.assertEqual(result["holdout_by_topic"]["no_topic"]["cases"], 1)
        self.assertIsNone(result["by_topic"]["no_topic"]["faithfulness"]["value"])

    def test_partial_review_does_not_infer_factual_quality(self):
        a = self.case("a")
        self.write_run([a], [self.observation(a, "answered", 1)], [], [])
        result = score_run(self.directory, self.reviews_path)["overall"]
        self.assertEqual(result["recall_at_5"]["value"], 1)
        self.assertEqual(result["missing_review_case_ids"], ["case_a"])
        self.assertIsNone(result["hallucinations"]["value"])
        self.assertIsNone(result["correctness"]["value"])
        self.assertIsNone(result["faithfulness"]["value"])

    def test_failed_or_revised_snapshots_are_not_scored(self):
        a = self.case("a")
        observation = self.observation(a, "answered", 1)
        self.write_run([a], [observation], [self.failure(a)], [])
        with self.assertRaisesRegex(ValueError, "run coverage"):
            score_run(self.directory, self.reviews_path)
        self.write_run([a], [], [], [])
        with self.assertRaisesRegex(ValueError, "run coverage"):
            score_run(self.directory, self.reviews_path)
        self.write_run([a], [observation], [], [])
        with (self.directory / "cases.jsonl").open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaisesRegex(ValueError, "benchmark digest"):
            score_run(self.directory, self.reviews_path)
        observation["answer"]["trace"]["knowledge_digest"] = "a" * 64
        self.write_run([a], [observation], [], [])
        with self.assertRaisesRegex(ValueError, "snapshot digest"):
            score_run(self.directory, self.reviews_path)

    def test_final_reviews_are_unique_and_have_valid_counts(self):
        a = self.case("a")
        observation = self.observation(a, "answered", 1)
        review = self.review(a)
        self.write_run([a], [observation], [], [review, review])
        with self.assertRaisesRegex(ValueError, "duplicate case_id"):
            score_run(self.directory, self.reviews_path)
        self.write_rows("reviews.jsonl", [review | {"factual_claims": 0}])
        with self.assertRaisesRegex(ValueError, "supported claims exceed factual"):
            score_run(self.directory, self.reviews_path)

    def test_hallucination_flag_must_match_claim_counts_in_both_directions(self):
        case = self.case("grounding")
        observation = self.observation(case, "answered", 1)
        for review in (
            self.review(case, supported_claims=0, has_hallucination=False),
            self.review(case, supported_claims=1, has_hallucination=True),
        ):
            with self.subTest(review=review):
                self.write_run([case], [observation], [], [review])
                with self.assertRaisesRegex(ValueError, "has_hallucination disagrees with unsupported claims"):
                    score_run(self.directory, self.reviews_path)

    def test_manually_correct_but_unsupported_answer_is_not_fully_successful(self):
        case = self.case("ungrounded")
        observation = self.observation(case, "answered", 1)
        review = self.review(case, correctness=True, supported_claims=0, has_hallucination=True)
        self.write_run([case], [observation], [], [review])
        analysis = score_run(self.directory, self.reviews_path)["overall"]
        self.assertEqual(analysis["faithfulness"]["value"], 0)
        self.assertEqual(analysis["hallucinations"]["value"], 1)
        self.assertEqual(analysis["scenario_success"]["value"], 0)
