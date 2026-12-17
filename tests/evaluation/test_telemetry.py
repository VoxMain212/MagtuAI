from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from magtuai.evaluation._io import record
from magtuai.evaluation.generation import _generation_statistics
from magtuai.evaluation.telemetry import ProbeLog, confirmed, create_probe, payload_digest
from evaluation.test_runner import http_stub, serve
from magtuai.evaluation.client import MagtuAIClient


class TelemetryTests(unittest.TestCase):
    def test_empty_and_unknown_do_not_affect_model_stats(self):
        model = "qwen:test"
        evidence = {"requested_model": model, "response_model": model, "http_status": 200,
                    "done": True, "eval_count": 8, "total_duration_ns": 200_000_000}
        actual = {"output": {}, "execution": "model_confirmed", "client_elapsed_ms": 240,
                  "ollama_telemetry": evidence}
        base, daemon = _generation_statistics([actual], model)
        grouped, same_daemon = _generation_statistics(
            [actual, {"output": {}, "execution": "no_model_empty_context", "client_elapsed_ms": 1},
             {"output": {}, "execution": "unknown", "client_elapsed_ms": 9999}], model)
        self.assertEqual(grouped["model_confirmed"], base["model_confirmed"])
        self.assertEqual(grouped["no_model_empty_context"]["count"], 1)
        self.assertEqual(grouped["unknown"]["median_ms"], 9999)
        self.assertEqual(daemon, same_daemon)
        with self.assertRaisesRegex(ValueError, "confirmation"):
            _generation_statistics([{**actual, "ollama_telemetry": None}], model)

    def test_probe_logs_only_metadata_and_matches_payload(self):
        model = "qwen:test"
        payload = {"question": "Не записывать этот текст", "context": []}
        import json
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "probe.jsonl"
            with path.open("x", encoding="utf-8") as log:
                tracker = ProbeLog(path)
                upstream = http_stub({}, lambda _: (200, {"model": model, "done": True, "eval_count": 7,
                                                         "message": {"content": "Не записывать ответ"}}))
                with serve(upstream), serve(create_probe(0, upstream.server_port, log, 1)) as url:
                    client = MagtuAIClient(url, 1)
                    client.request("/api/chat", {"stream": False, "model": model,
                                                 "messages": [{"role": "user", "content": json.dumps(payload)}]})
                event = tracker.evidence(payload, model)
                self.assertTrue(confirmed(event, model))
                self.assertEqual(event["payload_digest"], payload_digest(payload))
                self.assertIsNone(tracker.evidence(payload, model))
                self.assertNotIn("Не записывать", path.read_text(encoding="utf-8"))
                record(log, event)
                record(log, event)
                self.assertIsNone(tracker.evidence(payload, model))
