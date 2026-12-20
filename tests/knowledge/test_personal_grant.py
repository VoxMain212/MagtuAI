"""Public amounts are not evidence of an individual payment."""
from contextlib import closing
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from magtuai.knowledge import build_index, open_retriever


class PersonalGrantTests(unittest.TestCase):
    def test_personal_amount_and_public_rates_are_separate(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "index.sqlite"
            build_index(Path(__file__).resolve().parents[2] / "knowledge", path, as_of=date(2026, 12, 19))
            with closing(open_retriever(path)) as index:
                for question in ("Сколько стипендия у бакалавра?",
                                 "Какая стипендия у бакалавра на бюджете?",
                                 "Сколько получают бакалавры стипендию?",
                                 "Какой размер академической стипендии в бакалавриате?",
                                 "Какая степендия у бакалавров МГТУ?"):
                    with self.subTest(question=question):
                        hits = index.search(question, k=5)
                        chunks = [h["context"]["chunk"] for h in hits]
                        self.assertEqual([x["chunk_id"] for x in chunks], ["u2_grants_01"])
                        self.assertIn("базовый размер для ВО", chunks[0]["text"])
                for question in ("Какая стипендия?", "Какая у меня стипендия?",
                                 "Сколько платят стипендию?", "Размер стипендии у магистрантов",
                                 "Виды стипендий", "О стипендиях"):
                    with self.subTest(question=question):
                        expected = index.search(question, k=5)
                        self.assertTrue(expected)
                        typo = question.replace("стипенди", "СТЕПЕНДИ")
                        self.assertEqual(index.search(typo, k=5), expected)
                for question in ("Какая у меня стипендия?", "Сколько мне начислили стипендии?",
                                 "Как узнать точный размер своей стипендии?", "Как узнать мою стипендию?"):
                    with self.subTest(question=question):
                        chunks = [h["context"]["chunk"] for h in index.search(question, k=5)]
                        self.assertEqual([x["chunk_id"] for x in chunks], ["u2_how_to_get_scholarship_personal"])
                        self.assertNotIn("₽", chunks[0]["text"])
                for question in ("Какая стипендия у магистранта за все пятёрки?",
                                 "Сколько стипендий у бакалавра?",
                                 "Сколько степендий платят бакалаврам?",
                                 "Сколько стипендия у бакалавра за все пятёрки?",
                                 "Какая социальная стипендия у бакалавра?",
                                 "Сколько стипендия у бакалавра и магистранта?",
                                 "Какая у меня будет стипендия, если одна четвёрка?",
                                 "Какая у меня социальная стипендия?",
                                 "Какое место я занимаю в списке на стипендию?"):
                    with self.subTest(question=question):
                        self.assertGreater(len(index.search(question, k=5)), 1)
