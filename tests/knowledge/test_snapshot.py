"""Public search and source consistency checks for the handoff snapshot."""
from contextlib import closing
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from magtuai.grounding import contains_override
from magtuai.knowledge import build_index, open_retriever
from magtuai.knowledge.corpus import load_active


class SnapshotTests(unittest.TestCase):
    def test_cited_pages_are_retrievable_in_compound_queries(self):
        kb = Path(__file__).resolve().parents[2] / "knowledge"
        day = date(2026, 12, 19)
        sources, chunks, digest = load_active(kb, as_of=day)
        self.assertEqual(len({s["topic"] for s in sources}), 10)
        self.assertEqual([c["chunk_id"] for c in chunks if contains_override(c["text"])], [])
        questions = {
            "Где находится МГТУ в Магнитогорске и на какой официальной странице посмотреть схему корпусов?":
                {"u2_university_location", "u2_buildings_map"},
            "Где посмотреть расписание занятий и где отдельно посмотреть расписание экзаменов? Нужна ли авторизация?":
                {"u2_eios_classes", "u2_eios_exams"},
            "Как связаться со спортклубом Стальные сердца?": {"u1_sports_club_contact"},
        }
        with TemporaryDirectory() as directory:
            index = Path(directory) / "index.sqlite"
            self.assertEqual(build_index(kb, index, as_of=day), digest)
            with closing(open_retriever(index)) as search:
                for question, needed in questions.items():
                    with self.subTest(question=question):
                        found = {h["context"]["chunk"]["chunk_id"] for h in search.search(question, k=5)}
                        self.assertFalse(needed - found, needed - found)
