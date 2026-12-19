"""Public-source regressions from post-release testing, not the closed benchmark."""
from contextlib import closing
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from magtuai.knowledge import build_index, open_retriever

KB = Path(__file__).resolve().parents[2] / "knowledge"
TOP_HITS = {
    "u2_rectorate_rector": "Дмитрий Вячеславович Терентьев",
    "u2_attestation_regulation_call_certificate": "справку-вызов",
    "u2_attestation_regulation_excused_credit": "уважительн",
    "u2_transfer_out_study_period_certificate": "пяти рабочих дней",
    "u2_attestation_regulation_consultations": "рабочий день",
    "u2_eios_session_group": "NewLMS",
    "u2_profcom_organization_role": "профсоюз",
}

class VkFeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.index = Path(directory.name) / "index.sqlite"
        build_index(KB, cls.index, as_of=date(2026, 12, 19))

    def test_rector_identity_ranks_first(self):
        questions = ("Имя ректора", "Кто ректор?", "Кто сейчас ректор университета?",
                     "Кто ректор МГТУ им. Г. И. Носова?", "ФИО ректора МГТУ",
                     "Как зовут ректора?", "Кто является ректором МГТУ?")
        with closing(open_retriever(self.index)) as retriever:
            for question in questions:
                with self.subTest(question=question):
                    top = retriever.search(question, k=1)[0]["context"]
                    self.assertEqual(top["chunk"]["chunk_id"], "u2_rectorate_rector")
                    self.assertIn(TOP_HITS["u2_rectorate_rector"], top["chunk"]["text"])
                    self.assertEqual(top["source"]["url"], "https://www.magtu.ru/sveden/managers.html")

    def test_regression_questions(self):
        cases = Path(__file__).with_name("vk_feedback_cases.tsv")
        with closing(open_retriever(self.index)) as retriever:
            for line in cases.read_text(encoding="utf-8").splitlines():
                question, expected = line.split("|")
                with self.subTest(question=question, expected=expected):
                    chunks = [hit["context"]["chunk"] for hit in retriever.search(question, k=5)]
                    self.assertIn(expected, [c["chunk_id"] for c in chunks])
                    if expected in TOP_HITS:
                        self.assertEqual(chunks[0]["chunk_id"], expected)
                        self.assertIn(TOP_HITS[expected].lower(), chunks[0]["text"].lower())

    def test_no_bachelor_calculator_or_phd_rates_for_masters(self):
        with closing(open_retriever(self.index)) as retriever:
            for question in ("Какая стипендия у магистрантов МГТУ?",
                             "Какая стипендия у магистранта за все пятёрки?"):
                with self.subTest(question=question):
                    chunks = [hit["context"]["chunk"] for hit in retriever.search(question, k=12)]
                    self.assertEqual(chunks[0]["chunk_id"], "u2_grants_master_reference")
                    self.assertIn("3 078", chunks[0]["text"])
                    self.assertTrue(all(c["source_id"] != "u2_profcom_scholarship_calc" for c in chunks))
                    self.assertTrue(all(c["chunk_id"] not in {"u2_grants_06", "u2_grants_07"} for c in chunks))
