from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from magtuai.knowledge import build_index, open_retriever


class AcademicCalendarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        index = Path(folder.name) / "calendar.sqlite"
        kb = Path(__file__).resolve().parents[2] / "knowledge"
        build_index(kb, index, as_of=date(2026, 12, 20))
        cls.retriever = open_retriever(index)
        cls.addClassCleanup(cls.retriever.close)

    def rows(self, question):
        return [hit["context"] for hit in self.retriever.search(question, k=5)]

    def test_verified_groups_get_source_and_dates(self):
        for group, day in (("АПИб‑24‑1", "28"), ("АПИб-24-2", "28"), ("АВб-24-2", "26")):
            with self.subTest(group=group):
                first = self.rows(f"Когда первый день зимних каникул у {group} в 2026/27 году?")[0]
                self.assertIn(f"{day} января 2027", first["chunk"]["text"])
                self.assertIn("стр. 6", first["chunk"]["locator"])
                self.assertTrue(first["source"]["url"].endswith(".pdf"))
        first = self.rows("Когда начинается зимняя сессия у АПИб-24-1?")[0]
        self.assertIn("с 14 по 27 января 2027", first["chunk"]["text"])

    def test_unconfirmed_requests_get_catalog_without_dates_for_other_groups(self):
        for question in (
            "Когда первый день каникул?",
            "Когда каникулы у АПИб-25-1?",
            "Когда каникулы у АПИб-24-1 и АВб-24-2?",
            "Когда начнутся летние каникулы у АПИб-24-1?",
            "Когда первый день зимних каникул у АПИб-24-1 в 2027/28 году?",
            "Когда начинается зимняя сессия у АВб-24-2?",
            "Когда каникулы у АПИб-24-1 в январе 2026 года?",
            "Когда каникулы у АПИб-24-1 в декабре 2027?",
            "Когда каникулы у АПИб-24-1 в феврале?",
        ):
            with self.subTest(question=question):
                rows = self.rows(question)
                self.assertTrue(rows)
                self.assertTrue(all(r["source"]["source_id"] == "u2_academic_calendar_2026_catalog" for r in rows))

    def test_dates_do_not_leak_to_other_queries(self):
        rows = self.rows("Где посмотреть расписание экзаменов АПИб-24-1 и аудитории?")
        self.assertNotIn("u2_academic_calendar_2026_ieias", [r["source"]["source_id"] for r in rows])
        self.assertIn("u2_eios_exams", [r["chunk"]["chunk_id"] for r in rows])

    def test_exam_qualifier_and_group_after_question_mark(self):
        for question, expected in (
            ("Когда каникулы после экзаменов у АПИб-24-1?", "28 января 2027"),
            ("Когда у АПИб-24-1 сессия?", "14 по 27 января 2027"),
            ("Когда у группы АПИб-24-1 будут каникулы?", "28 января 2027"),
            ("Когда у АПИб-24-1 каникулы в январе 2027?", "28 января 2027"),
            ("Когда у меня начинается сессия? Для группы АПИБ‑24‑1.", "14 по 27 января 2027"),
            ("Когда у меня начнутся зимние каникулы? АПИб-24-1", "28 января 2027"),
        ):
            with self.subTest(question=question):
                self.assertIn(expected, self.rows(question)[0]["chunk"]["text"])

    def test_mixed_questions_keep_regular_topic_and_calendar(self):
        cases = (
            ("Когда заканчивается сессия и где получить справку-вызов?",
             "u2_attestation_regulation_call_certificate", "u2_academic_calendar_2026_catalog_lookup"),
            ("Когда заканчивается сессия и где взять реквизиты для оплаты обучения?",
             "u2_tuition_quittance_requisites", "u2_academic_calendar_2026_catalog_lookup"),
            ("Какая у меня стипендия? А когда заканчивается сессия?",
             "u2_how_to_get_scholarship_personal", "u2_academic_calendar_2026_catalog_lookup"),
            ("Когда каникулы у АПИб-24-1 и где посмотреть расписание экзаменов?",
             "u2_eios_exams", "u2_academic_calendar_2026_ieias_apib24"),
        )
        for question, regular, calendar in cases:
            with self.subTest(question=question):
                for k in (1, 2, 5):
                    hits = self.retriever.search(question, k=k)
                    ids = [hit["context"]["chunk"]["chunk_id"] for hit in hits]
                    self.assertEqual(ids[0], regular)
                    if k > 1:
                        self.assertEqual(ids[1], calendar)
                    self.assertEqual(len(ids), len(set(ids)))
                    self.assertLessEqual(len(ids), k)
                    self.assertEqual([hit["rank"] for hit in hits], list(range(1, len(ids) + 1)))

    def test_session_as_context_does_not_replace_the_requested_topic(self):
        for question, expected in (
            ("Как восстановиться после отчисления во время зимней сессии?", "u2_restoration_conditions"),
            ("Где взять справку-вызов для работодателя перед сессией?",
             "u2_attestation_regulation_call_certificate"),
            ("Где взять реквизиты для оплаты обучения до начала сессии?", "u2_tuition_quittance_requisites"),
        ):
            with self.subTest(question=question):
                rows = self.rows(question)
                ids = [row["chunk"]["chunk_id"] for row in rows]
                self.assertIn(expected, ids)
                self.assertFalse(any(chunk_id.startswith("u2_academic_calendar_") for chunk_id in ids))

    def test_api_service_renders_date_and_official_citation(self):
        from unittest.mock import Mock
        from magtuai.core import RagService

        generator = Mock()

        def generate(_question, context):
            chunk = context[0]["chunk"]
            return {"status": "answered", "text": "", "evidence": [
                {"chunk_id": chunk["chunk_id"], "quote": chunk["text"]},
            ]}

        generator.generate.side_effect = generate
        service = RagService(self.retriever, generator)
        result = service.answer_detailed("Когда первый день каникул у АПИб-24-1?")
        self.assertEqual(result["answer"]["status"], "answered")
        self.assertIn("28 января 2027", result["rendered_text"])
        self.assertIn(".pdf", result["rendered_text"])

    def test_api_service_gets_both_sources_for_mixed_request(self):
        from unittest.mock import Mock
        from magtuai.core import RagService

        generator = Mock()
        expected = (
            "u2_attestation_regulation_call_certificate",
            "u2_academic_calendar_2026_ieias_apib24",
        )

        def generate(_question, context):
            chunks = [row["chunk"] for row in context[:2]]
            self.assertEqual(tuple(chunk["chunk_id"] for chunk in chunks), expected)
            return {"status": "answered", "text": "", "evidence": [
                {"chunk_id": chunk["chunk_id"], "quote": chunk["text"]} for chunk in chunks
            ]}

        generator.generate.side_effect = generate
        result = RagService(self.retriever, generator).answer_detailed(
            "Когда каникулы у АПИб-24-1 и где получить справку-вызов?"
        )
        self.assertEqual(result["answer"]["status"], "answered")
        self.assertIn("28 января 2027", result["rendered_text"])
        self.assertIn("справку-вызов", result["rendered_text"])
