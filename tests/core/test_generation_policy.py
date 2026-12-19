"""Regression cases for evidence verification and non-factual statuses."""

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

    def test_cited_effective_date_warning_is_retained_once(self):
        caveat = "Дата вступления этой редакции положения в силу не подтверждена."
        raw = {"status": "answered", "text": "-", "evidence": self.evidence[:1]}
        self.context[1]["text"] += " " + caveat
        self.assertNotIn(caveat, self.generate(json.dumps(raw))["text"])
        self.context[0]["text"] += " " + caveat
        result = self.generate(json.dumps(raw))
        self.assertEqual(result["text"].count(caveat), 1)
        self.assertEqual(result["evidence"][-1], {"chunk_id": "help", "quote": caveat})
        self.assertEqual(self.generate(json.dumps(result)), result)

    def test_ollama_format_saves_budget_for_evidence_only(self):
        self.assertEqual(self.model.output_format["properties"]["text"]["enum"], ["-"])
        self.assertNotIn("enum", self.model.validator.schema["properties"]["text"])
        result = self.generate(json.dumps({"status": "answered", "text": "-", "evidence": self.evidence[:1]}))
        self.assertEqual(result["text"], self.evidence[0]["quote"])

    def test_nonfactual_response_never_displays_model_text_or_extra_evidence(self):
        for status, text in (("clarify", CLARIFICATION), ("insufficient", REFUSAL)):
            for count in (1, 2):
                with self.subTest(status=status, count=count):
                    raw = {"status": status, "text": "Недостоверная версия", "evidence": self.evidence[:count]}
                    self.assertEqual(self.generate(json.dumps(raw)),
                                     {"status": status, "text": text, "evidence": []})

    def test_restore_original_line_break_without_allowing_rewording(self):
        source = "Справки можно заказать:\nчерез единое окно."
        self.context[0]["text"] = source
        raw = {"status": "answered", "text": "test",
               "evidence": [{"chunk_id": "help", "quote": source.replace("\n", " ")}]}
        result = self.generate(json.dumps(raw))
        self.assertEqual(result["text"], source)
        self.assertEqual(result["evidence"][0]["quote"], source)
        raw["evidence"][0]["quote"] = "Справки можно заказать: через деканат."
        self.check_error(json.dumps(raw), "evidence")

    def test_capitalized_excerpt_after_colon_is_restored_from_source(self):
        self.context[0]["text"] = "Условие: первую попытку принимает преподаватель."
        raw = {"status": "answered", "text": "test", "evidence": [
            {"chunk_id": "help", "quote": "Первую попытку принимает преподаватель."}]}
        result = self.generate(json.dumps(raw))
        self.assertEqual(result["evidence"][0]["quote"], "первую попытку принимает преподаватель.")
        raw["evidence"][0]["quote"] = "Вторую попытку принимает преподаватель."
        self.check_error(json.dumps(raw), "evidence")

    def test_one_letter_preposition_after_colon_preserves_exact_source(self):
        self.context[0]["text"] = "Инструкция: в строке поиска укажите название."
        raw = {"status": "answered", "text": "test", "evidence": [
            {"chunk_id": "help", "quote": "В строке поиска укажите название."}]}
        result = self.generate(json.dumps(raw))
        self.assertEqual(result["evidence"][0]["quote"], "в строке поиска укажите название.")
        raw["evidence"][0]["quote"] = "В строке поиска укажите пароль."
        self.check_error(json.dumps(raw), "evidence")

    def test_whole_record_recovery_never_rewrites_numbers_or_negation(self):
        source = ("Заявления студентов о выдаче документов принимаются в ауд.301 главного "
                  "корпуса в с понедельника до среды. В выходные отдел не работает.")
        self.context[0]["text"] = source
        quote = source.replace("ауд.301", "ауд. 301").replace("в с ", "в ")
        raw = {"status": "answered", "text": "test",
               "evidence": [{"chunk_id": "help", "quote": quote}]}
        result = self.generate(json.dumps(raw))
        self.assertEqual(result["text"], source)
        self.assertEqual(result["evidence"][0]["quote"], source)
        for invalid in (quote.replace("301", "302"), quote.replace("не ", ""),
                        quote.replace("среды", "пятницы"), quote[10:]):
            raw["evidence"][0]["quote"] = invalid
            self.check_error(json.dumps(raw), "evidence")

    def test_verified_table_row_drops_url_cell_from_text_and_evidence(self):
        prefix = "Расписание занятий | Без авторизации"
        row = prefix + " | https://example.org/schedule"
        self.context[0]["text"] = row
        raw = {"status": "answered", "text": "test",
               "evidence": [{"chunk_id": "help", "quote": row}]}
        result = self.generate(json.dumps(raw))
        self.assertEqual(result["text"], prefix)
        self.assertEqual(result["evidence"], [{"chunk_id": "help", "quote": prefix}])
        raw["evidence"][0]["quote"] = row + "/invented"
        self.check_error(json.dumps(raw), "evidence")

    def test_inline_links_and_markup_remain_blocked(self):
        for row in ("Перейдите на https://example.org", "Ссылка | https://example.org | ещё текст",
                    "<b>Отдел</b> | https://example.org", "Отдел | javascript:alert(1)"):
            self.context[0]["text"] = row
            self.check_error(json.dumps({"status": "answered", "text": "test",
                                         "evidence": [{"chunk_id": "help", "quote": row}]}), "evidence")

    def test_service_url_splits_into_two_literal_excerpts(self):
        prefix = "Расписание опубликовано на сайте"
        suffix = "Вход без авторизации."
        row = f"{prefix} https://timetable.magtu.ru/. {suffix}"
        self.context[0]["text"] = row
        raw = {"status": "answered", "text": "ignored",
               "evidence": [{"chunk_id": "help", "quote": row}]}
        result = self.generate(json.dumps(raw))
        self.assertEqual([e["quote"] for e in result["evidence"]], [prefix, suffix])
        self.assertNotIn("https:", result["text"])
        self.assertEqual(self.generate(json.dumps(result)), result)
        raw["evidence"][0]["quote"] = row.replace("timetable", "newlms")
        self.check_error(json.dumps(raw), "evidence")

    def test_service_url_cannot_hide_untrusted_destinations_or_markup(self):
        for url in ("https://magtu.ru.example.org/", "https://magtu.ru@other.ru/",
                    "https://magtu.ru/redirect?to=other", "https://magtu.ru/<b>"):
            row = f"Сервис {url}. Текст."
            self.context[0]["text"] = row
            self.check_error(json.dumps({"status": "answered", "text": "test",
                                         "evidence": [{"chunk_id": "help", "quote": row}]}), "evidence")
        self.context[0]["text"] = "Сервис https://magtu.ru/other"
        self.check_error(json.dumps({"status": "answered", "text": "test",
                                     "evidence": [{"chunk_id": "help", "quote": "Сервис https://magtu.ru/"}]}),
                         "evidence")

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
