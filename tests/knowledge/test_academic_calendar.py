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
        ):
            with self.subTest(question=question):
                rows = self.rows(question)
                self.assertTrue(rows)
                self.assertTrue(all(r["source"]["source_id"] == "u2_academic_calendar_2026_catalog" for r in rows))

    def test_dates_do_not_leak_to_other_queries(self):
        rows = self.rows("Где посмотреть расписание экзаменов АПИб-24-1 и аудитории?")
        self.assertNotIn("u2_academic_calendar_2026_ieias", [r["source"]["source_id"] for r in rows])
        self.assertIn("u2_eios_exams", [r["chunk"]["chunk_id"] for r in rows])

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
