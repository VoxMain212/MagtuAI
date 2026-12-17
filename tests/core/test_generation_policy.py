"""Regression cases for non-factual statuses carrying unsolicited citations."""

import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from magtuai.contracts import Contracts
from magtuai.grounding import CLARIFICATION, REFUSAL
from magtuai.ollama import BackendError, OllamaGenerator


class GenerationPolicyTests(unittest.TestCase):
    def setUp(self):
        self.model = OllamaGenerator(Contracts(Path(__file__).resolve().parents[2] / "contracts"))
        self.context = [
            {"chunk_id": "help", "text": "Заявление на помощь принимают в отделе А."},
            {"chunk_id": "transfer", "text": "Заявление на перевод принимают в отделе Б."},
        ]
        self.evidence = [{"chunk_id": item["chunk_id"], "quote": item["text"]}
                         for item in self.context]

    def generate(self, content):
        reply = {"done": True, "message": {"content": content}}
        with patch.object(self.model.opener, "open", return_value=io.BytesIO(json.dumps(reply).encode())):
            return self.model.generate_from_items("Куда подать заявление?", self.context)

    def test_nonfactual_response_never_displays_model_text_or_extra_evidence(self):
        for status, text in (("clarify", CLARIFICATION), ("insufficient", REFUSAL)):
            for count in (1, 2):
                with self.subTest(status=status, count=count):
                    raw = {"status": status, "text": "Недостоверная версия", "evidence": self.evidence[:count]}
                    self.assertEqual(self.generate(json.dumps(raw)),
                                     {"status": status, "text": text, "evidence": []})

    def test_invalid_evidence_is_still_rejected(self):
        for status, evidence in (
            ("answered", []),
            ("conflict", self.evidence[:1]),
            ("clarify", [{"chunk_id": "unknown", "quote": self.context[0]["text"]}]),
            ("insufficient", [{"chunk_id": "help", "quote": "Вымышленная цитата"}]),
        ):
            with self.subTest(status=status):
                self.check_error(json.dumps({"status": status, "text": "test", "evidence": evidence}),
                                 "evidence")

    def test_distinguishes_invalid_json_and_schema_without_logging_content(self):
        self.check_error("sensitive_data", "model_json")
        self.check_error('{"status":"sensitive_data"}', "model_schema")

    def check_error(self, content, stage):
        with self.assertLogs("magtuai.ollama", level="WARNING") as logs:
            with self.assertRaises(BackendError) as error:
                self.generate(content)
        self.assertEqual(error.exception.code, "invalid_output")
        self.assertEqual([r.getMessage() for r in logs.records], [f"invalid_output stage={stage}"])
