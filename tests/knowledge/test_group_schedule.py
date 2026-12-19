"""Public group grid and exact lookup regressions."""
from contextlib import closing
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from magtuai.knowledge import build_index, open_retriever

KB = Path(__file__).resolve().parents[2] / "knowledge"
QUERY = "Я учусь в группе АПИб-24-1, выдай мне расписание на понедельник по четной недели"
PORTAL = "u2_timetable_search"
PREFIX = "u2_timetable_group_apib_24_1_"


class GroupScheduleTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.index = Path(directory.name) / "index.sqlite"
        build_index(KB, self.index, as_of=date(2026, 12, 19))
        self.search = open_retriever(self.index)
        self.addCleanup(self.search.close)

    def test_exact_week_and_subgroups(self):
        hits = self.search.search(QUERY, k=5)
        chunks = [h["context"]["chunk"] for h in hits]
        self.assertEqual([x["chunk_id"] for x in chunks],
                         [PREFIX+"1_even_1", PREFIX+"2_even_1", PORTAL])
        self.assertIn("10:10–11:40", chunks[0]["text"])
        self.assertIn("ауд. 1-441к", chunks[0]["text"])
        self.assertNotIn("08:30–10:00", chunks[0]["text"])
        self.assertIn("08:30–10:00", chunks[1]["text"])
        self.assertIn("ауд. 1-372/1к", chunks[1]["text"])
        self.assertTrue(hits[1]["context"]["source"]["url"].endswith("-24-1_2"))
        self.assertEqual(self.search.search(QUERY, k=1)[0]["context"]["chunk"]["chunk_id"], PORTAL)

    def test_specific_subgroup_and_odd_week(self):
        hits = self.search.search("Какие пары у АПИБ‑24‑1 в понедельник нечётной недели, 2-я подгруппа?", k=5)
        self.assertEqual([h["context"]["chunk"]["chunk_id"] for h in hits],
                         [PREFIX+"2_odd_1", PORTAL])
        self.assertIn("Лекция".lower(), hits[0]["context"]["chunk"]["text"])

    def test_general_portal_not_another_groups_grid(self):
        for question in (
            "Расписание АПИб-24-2, понедельник чётной недели",
            "Какие пары завтра у АПИб-24-1?",
            "Расписание АПИб-24-1 на понедельник чётной недели 28 декабря",
            "Расписание АПИб-24-1, понедельник чётной недели, 3 подгруппа",
        ):
            with self.subTest(question=question):
                hits = self.search.search(question, k=5)
                self.assertEqual([h["context"]["chunk"]["chunk_id"] for h in hits], [PORTAL])
        for question in ("Где расписание моей группы?", "Где расписание экзаменов для АПИб-24-1?"):
            self.assertFalse(any(h["context"]["chunk"]["chunk_id"].startswith(PREFIX)
                                 for h in self.search.search(question, k=5)))

    def test_review_deadline_excludes_snapshot(self):
        build_index(KB, self.index, as_of=date(2026, 12, 27))
        with closing(open_retriever(self.index)) as fresh:
            self.assertEqual([h["context"]["chunk"]["chunk_id"] for h in fresh.search(QUERY, k=5)], [PORTAL])
