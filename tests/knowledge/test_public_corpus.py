from contextlib import closing
from datetime import date
from pathlib import Path
import re
import tempfile
import unittest

from magtuai.knowledge import build_index, open_retriever
from magtuai.knowledge.corpus import load_active


class TestPublicCorpus(unittest.TestCase):
    def test_published_corpus_is_university_only(self):
        corpus = Path(__file__).resolve().parents[2] / "knowledge"
        excluded = re.compile(
            r"\bспо\b|колледж|средне[- ]профессиональ|/mpk/|белорец|"
            r"\bu2_grants_0[24]\b|\bu2_bell_archive\b", re.IGNORECASE
        )
        for name in ("sources.jsonl", "chunks.jsonl", "contributions/u2/inputs.json"):
            with self.subTest(file=name):
                self.assertIsNone(excluded.search((corpus / name).read_text(encoding="utf-8")))

    def test_december_19_topics_and_search_regressions(self):
        corpus = Path(__file__).resolve().parents[2] / "knowledge"
        as_of = date(2026, 12, 19)
        sources, _, digest = load_active(corpus, as_of=as_of)
        self.assertNotIn("u2_dormitory_schedule_2026", {s["source_id"] for s in sources})
        cases = (
            ("На каком сайте МГТУ искать пары по номеру группы?",
             ["u2_timetable_search", "u2_eios_classes"]),
            ("К какому институту относится кафедра БИиИТ и какие аудитории указаны "
             "для самой кафедры и заведующей?",
             ["u2_department_biit_address", "u2_ieias_automation"]),
            ("Сколько стоит общежитие МГТУ для очников?", ["u2_dormitory_fees_2026_full_time"]),
            ("Какие документы нужны для первого заселения в общежитие?",
             ["u2_dormitory_move_in_documents"]),
            ("Где войти на портал дистанционного обучения МГТУ?", ["u2_distant_home_login"]),
            ("Как согласовать практику в компании и оформить договор?", ["u2_practice_company"]),
        )
        with tempfile.TemporaryDirectory() as directory:
            index = Path(directory) / "index.sqlite"
            self.assertEqual(build_index(corpus, index, as_of=as_of), digest)
            self.assertEqual(build_index(corpus, index, as_of=as_of), digest)
            with closing(open_retriever(index)) as retriever:
                self.assertEqual(retriever.knowledge_digest, digest)
                for question, wanted in cases:
                    with self.subTest(question=question):
                        found = retriever.search(question, k=5)
                        self.assertEqual(
                            [h["context"]["chunk"]["chunk_id"] for h in found[:len(wanted)]],
                            wanted,
                        )
                for question, wanted, amount in (
                    ("Сколько платят за все пятёрки в бакалавриате МГТУ?",
                     "u2_profcom_scholarship_calc_excellent", "5 836,97"),
                    ("Сколько составляет стипендия за одну четвёрку и остальные пятёрки?",
                     "u2_profcom_scholarship_calc_mixed", "4 806,91"),
                ):
                    with self.subTest(question=question):
                        found = {h["context"]["chunk"]["chunk_id"]: h["context"]
                                 for h in retriever.search(question, k=5)}
                        self.assertIn(wanted, found)
                        self.assertIn(amount, found[wanted]["chunk"]["text"])
                        self.assertIn("а не утверждённая сумма", found[wanted]["chunk"]["text"])
                        self.assertEqual(found[wanted]["source"]["url"],
                                         "https://profcom.magtu.ru/stipend_calculator/")
                self.assertIn("u2_distant_contacts_office", [
                    h["context"]["chunk"]["chunk_id"]
                    for h in retriever.search("Куда обращаться по дистанционному обучению?", k=5)
                ])
