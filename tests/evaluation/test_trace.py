"""The HTTP recorder and offline scorer must enforce the same trace invariants."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from magtuai.evaluation import run_suite, score_run

from .test_runner import FIXTURE, http_stub, rows, serve, write_jsonl


def _response(defect):
    obs = deepcopy(FIXTURE["observation"])
    response = {key: obs[key] for key in ("answer", "rendered_text", "context", "elapsed_ms")}
    response["mode"] = "fixture"
    answer = response["answer"]
    trace = answer["trace"]
    other = {"chunk_id": "other_chunk", "rank": 2, "score": 1}
    if defect == "missing_digest":
        trace["knowledge_digest"] = None
    elif defect == "missing_digest_model_timeout":
        trace.update(knowledge_digest=None, error_code="model_timeout")
        answer.update(status="unavailable", citations=[])
    elif defect == "unknown_index_with_hits":
        trace.update(knowledge_digest=None, error_code="index_unavailable")
        answer.update(status="unavailable", citations=[])
    elif defect == "wrong_digest":
        trace["knowledge_digest"] = "f" * 64
    elif defect == "duplicate_id":
        trace["hits"].append({**other, "chunk_id": trace["hits"][0]["chunk_id"]})
    elif defect == "duplicate_rank":
        trace["hits"].append({**other, "rank": 1})
    elif defect == "rank_gap":
        trace["hits"].append({**other, "rank": 3})
    elif defect == "first_rank":
        trace["hits"][0]["rank"] = 2
    elif defect == "rank_order":
        trace["hits"].insert(0, other)
    elif defect == "missing_hits":
        trace["hits"] = []
    elif defect == "not_a_prefix":
        trace["hits"].insert(0, {**other, "rank": 1})
        trace["hits"][1]["rank"] = 2
    elif defect == "context_mismatch":
        response["context"][0]["chunk_id"] = "other_chunk"
    elif defect == "index_without_digest":
        trace.update(knowledge_digest=None, error_code="index_unavailable", hits=[], context_chunk_ids=[])
        answer.update(status="unavailable", citations=[])
        response["context"] = []
    return response


BAD_TRACES = {
    "missing_digest": "missing knowledge digest",
    "missing_digest_model_timeout": "missing knowledge digest",
    "unknown_index_with_hits": "cannot produce search hits or context",
    "wrong_digest": "snapshot digest mismatch",
    "duplicate_id": "duplicate search hit",
    "duplicate_rank": "ranks must be consecutive",
    "rank_gap": "ranks must be consecutive",
    "first_rank": "ranks must be consecutive",
    "rank_order": "ranks must be consecutive",
    "missing_hits": "not a prefix",
    "not_a_prefix": "not a prefix",
    "context_mismatch": "context trace mismatch",
}


class SharedTraceTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.case = FIXTURE["case"]
        self.run = FIXTURE["run"]

    def test_bad_http_traces_are_failures_and_next_cases_continue(self):
        suite = self.directory / "suite.jsonl"
        metadata = self.directory / "meta.json"
        output = self.directory / "run"
        cases = [*BAD_TRACES, "index_without_digest", "valid_case"]
        write_jsonl(suite, [{**self.case, "case_id": key, "question": key} for key in cases])
        metadata.write_text(json.dumps(self.run), encoding="utf-8")
        health = {"contract_version": "1.0.0", "mode": "fixture",
                  "answer_configured": True, "answer_source": "fixture"}
        with serve(http_stub(health, lambda body: (200, _response(body["question"])))) as url:
            run_suite(suite, output, base_url=url, metadata_path=metadata, timeout_seconds=1)

        failures = rows(output / "failures.jsonl")
        self.assertEqual([row["case_id"] for row in failures], list(BAD_TRACES))
        for failure in failures:
            key = failure["case_id"]
            with self.subTest(key=key):
                self.assertEqual(failure["http_status"], 200)
                code = "snapshot_mismatch" if key == "wrong_digest" else "invalid_response"
                self.assertEqual(failure["error_code"], code)
                self.assertIn(BAD_TRACES[key], failure["message"])
        observations = rows(output / "observations.jsonl")
        self.assertEqual([row["case_id"] for row in observations], ["index_without_digest", "valid_case"])

    def test_score_rejects_each_corrupt_stored_trace(self):
        write_jsonl(self.directory / "cases.jsonl", [self.case])
        digest = sha256((self.directory / "cases.jsonl").read_bytes()).hexdigest()
        run = {**self.run, "benchmark_digest": digest}
        (self.directory / "run.json").write_text(json.dumps(run), encoding="utf-8")
        write_jsonl(self.directory / "failures.jsonl", [])
        reviews = self.directory / "reviews.jsonl"
        write_jsonl(reviews, [])
        for defect, message in BAD_TRACES.items():
            with self.subTest(defect=defect):
                response = _response(defect)
                response.pop("mode")
                observation = {"run_id": run["run_id"], "case_id": self.case["case_id"], **response}
                write_jsonl(self.directory / "observations.jsonl", [observation])
                with self.assertRaisesRegex(ValueError, message):
                    score_run(self.directory, reviews)
        response = _response("index_without_digest")
        response.pop("mode")
        write_jsonl(self.directory / "observations.jsonl", [
            {"run_id": run["run_id"], "case_id": self.case["case_id"], **response},
        ])
        self.assertEqual(
            score_run(self.directory, reviews)["overall"]["technical_failure_rate"]["value"], 1,
        )
