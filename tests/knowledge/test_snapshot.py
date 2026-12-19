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

    def test_candidate_uses_main_campus_library(self):
        import json
        from urllib.parse import urlsplit

        kb = Path(__file__).resolve().parents[2] / "knowledge"
        sources = [json.loads(line) for line in (kb / "sources.jsonl").read_text(
            encoding="utf-8").splitlines()]
        by_id = {s["source_id"]: s for s in sources}
        keys = set()
        for source in sources:
            url = urlsplit(source["url"])
            host = url.hostname.removeprefix("www.")
            self.assertTrue(host == "magtu.ru" or host.endswith(".magtu.ru"), source)
            self.assertNotIn(host.split(".")[0], {"fil", "ttmp"}, source)
            self.assertNotRegex(url.path, r"/(?:mnogoprofilnyj-kolledzh|srednee-professionalnoe-obrazovanie)(?:/|$)")
            key = (host, url.path.rstrip("/"), url.query)
            self.assertNotIn(key, keys, source)
            keys.add(key)
        inputs = json.loads((kb / "contributions/u2/inputs.json").read_text(encoding="utf-8"))
        self.assertNotIn("u2_library", {r["source_id"] for r in inputs})
        self.assertEqual(by_id["u2_library_main"]["url"], "https://lib.magtu.ru/elektronnaya-biblioteka")
        _, chunks, _ = load_active(kb, as_of=date(2026, 12, 19))
        self.assertEqual({c["chunk_id"]: c for c in chunks}["u2_library_digital"]["source_id"],
                         "u2_library_main")

    def test_open_pilot_and_new_sources(self):
        import json
        from fractions import Fraction

        repo = Path(__file__).resolve().parents[2]
        public_pilot = repo / "benchmark/contributions/u4/corpus-pilot-2026-12-18/cases.jsonl"
        cases = [json.loads(line) for line in public_pilot.read_text(encoding="utf-8").splitlines()]
        # No unannotated cases and no private evaluation inputs.
        annotated = [case for case in cases if case["relevant_chunk_ids"]]
        self.assertEqual(len(annotated), 22)
        checks = {
            "Как найти книгу по фамилии автора в электронном каталоге БИК МГТУ?":
                {"u2_library_catalog_search"},
            "Как студенту пользоваться ЭБС удалённо из NewLMS?": {"u2_library_ebs_remote"},
            "Я забыл пароль от NewLMS, куда обратиться студенту ИЭиАС?": {"u2_faq_newlms_recovery"},
            "Где смотреть вакантные места для перевода на бакалавриат МГТУ?":
                {"u2_transfer_vacancy_lookup"},
            "Можно ли восстановиться после отчисления и куда подавать документы?":
                {"u2_restoration_application", "u2_restoration_conditions"},
            "Какая производственная практика у АПИб-24-1 в шестом семестре?":
                {"u2_api24_1_production_practice"},
        }
        with TemporaryDirectory() as directory:
            index = Path(directory) / "index.sqlite"
            build_index(repo / "knowledge", index, as_of=date(2026, 12, 19))
            with closing(open_retriever(index)) as search:
                total_rr = Fraction()
                for case in annotated:
                    ids = [hit["context"]["chunk"]["chunk_id"]
                           for hit in search.search(case["question"], k=5)]
                    gold = set(case["relevant_chunk_ids"])
                    with self.subTest(case=case["case_id"]):
                        self.assertTrue(gold.issubset(ids), gold - set(ids))
                        total_rr += Fraction(1, next(i for i, cid in enumerate(ids, 1) if cid in gold))
                self.assertGreaterEqual(total_rr, 21)
                for question, needed in checks.items():
                    with self.subTest(question=question):
                        found = {h["context"]["chunk"]["chunk_id"] for h in search.search(question, k=5)}
                        self.assertTrue(needed.issubset(found), needed - found)
