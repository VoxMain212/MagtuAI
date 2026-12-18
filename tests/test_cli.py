"""Integration boundaries of the shared CLI. No VK account or model required."""

import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from magtuai.__main__ import main
from magtuai.api import create_server
from magtuai.contracts import default_directory
from magtuai.core.fixture import Fixture
from magtuai.core.service import RagService
from magtuai.types import ModelUnavailable

SUITE = Path(__file__).resolve().parents[1] / "benchmark/contributions/u4/fixture"


class CliTests(unittest.TestCase):
    def cli(self, *args):
        with patch("sys.argv", ["magtuai", *map(str, args)]), redirect_stdout(io.StringIO()) as out:
            main()
        return out.getvalue()

    def test_explicit_vk_transport_and_isolated_demo(self):
        with patch("magtuai.__main__.run_vk") as live, patch.dict(os.environ, {}, clear=True):
            for args in (["--fixture"], ["--offline"], ["--live", "--fixture"],
                         ["--offline", "--live", "--fixture"]):
                with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                    self.cli("run-vk", *args)
                self.assertEqual(exc.exception.code, 2)
            result = self.cli("run-vk", "--offline", "--fixture")
            self.assertIn("https://example.org/schedule", result)
            self.assertEqual(result.count("Ответ "), 3)
            live.assert_not_called()

    def test_offline_vk_exits_nonzero_when_model_cannot_answer(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("magtuai.ollama.OllamaGenerator.generate",
                  side_effect=ModelUnavailable("synthetic outage")) as generate,
            redirect_stdout(io.StringIO()) as out,
            redirect_stderr(io.StringIO()) as err,
            patch("sys.argv", ["magtuai", "run-vk", "--offline", "--fixture", "--generator", "ollama"]),
            self.assertRaises(SystemExit) as exc,
        ):
            main()
        self.assertEqual(exc.exception.code, 1)
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(out.getvalue().count("Ответ "), 3)
        self.assertIn("Контрольный вопрос не получил ответ", err.getvalue())

    def test_live_fixture_is_labelled_and_index_uses_service_callback(self):
        env = {"VK_GROUP_ID": "42", "VK_GROUP_TOKEN": "synthetic-only"}
        sample = Fixture(default_directory() / "example.v1.json")
        with patch.dict(os.environ, env, clear=True), patch("magtuai.__main__.run_vk") as live:
            self.cli("run-vk", "--live", "--fixture")
            config, answer = live.call_args.args
            self.assertEqual(config.group_id, 42)
            self.assertIn("Данные вымышлены", answer(sample.question))
            with patch("magtuai.application.load_index", return_value=sample) as load:
                self.cli("run-vk", "--live", "--index", "test.sqlite3")
                load.assert_called_once_with(Path("test.sqlite3"))
            self.assertIsInstance(live.call_args.args[1].__self__, RagService)

    def test_benchmark_round_trip_preserves_api_trace(self):
        with tempfile.TemporaryDirectory() as temp, create_server(default_directory(), mode="fixture", port=0) as api:
            output = Path(temp) / "run"
            thread = threading.Thread(target=api.serve_forever, kwargs={"poll_interval": 0.02})
            thread.start()
            try:
                self.cli("benchmark", "run", "--base-url", f"http://127.0.0.1:{api.server_port}",
                         "--suite", SUITE / "cases.jsonl", "--metadata", SUITE / "run.json", "--output", output)
            finally:
                api.shutdown()
                thread.join()
            rows = [json.loads(line) for line in (output / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
            expected = json.loads((default_directory() / "example.v1.json").read_text(encoding="utf-8"))
            self.assertEqual(rows[0]["answer"]["trace"], expected["observation"]["answer"]["trace"])
            self.assertEqual(rows[0]["context"], expected["observation"]["context"])
            score = json.loads(self.cli("benchmark", "score", "--run", output,
                                        "--reviews", SUITE / "reviews.jsonl"))
            summary = score["overall"]
            self.assertEqual(summary["scenario_success"], {"numerator": 3, "denominator": 3, "value": 1})
            self.assertEqual(summary["technical_failure_rate"]["numerator"], 0)
            for metric in ("recall_at_5", "mrr_at_5", "context_recall"):
                with self.subTest(metric=metric):
                    self.assertEqual(summary[metric], {"numerator": 1, "denominator": 1, "value": 1})
            self.assertEqual(set(score["by_split"]), {"dev", "holdout"})
            self.assertTrue(score["is_synthetic"])

            empty = Path(temp) / "empty-reviews.jsonl"
            empty.touch()
            partial = json.loads(self.cli("benchmark", "score", "--run", output, "--reviews", empty))["overall"]
            self.assertEqual(partial["recall_at_5"]["value"], 1)
            for metric in ("correctness", "hallucinations", "scenario_success"):
                with self.subTest(metric=metric):
                    self.assertIsNone(partial[metric]["value"])

    def test_benchmark_coverage_does_not_count_unchecked_as_gaps(self):
        report = json.loads(self.cli("benchmark", "coverage", "--checklist", SUITE.parent / "coverage-checklist.csv"))
        self.assertEqual(report["overall"]["not_checked"], 50)
        self.assertEqual(report["overall"]["gap"], 0)
        self.assertIsNone(report["overall"]["coverage_final"])
        self.assertEqual(len(report["by_topic"]), 10)
