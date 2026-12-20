"""Regression checks for the Institute of Culture Organizers on the public index."""

from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from magtuai.core import RagService
from magtuai.core.render import render_answer
from magtuai.evaluation.trace import validate_answer_trace
from magtuai.grounding import render_grounded
from magtuai.knowledge import build_index, open_retriever


CULTURE_COMMUNITY = "https://vk.com/institutkultorgov"


class CultureOrganizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        path = Path(temp.name) / "index.sqlite"
        build_index(Path(__file__).resolve().parents[2] / "knowledge", path, as_of=date(2026, 12, 19))
        cls.search = open_retriever(path)
        cls.addClassCleanup(cls.search.close)

    def test_description_and_contacts(self):
        for question, needed in [
            ("Кто такие Культорги?", "activity"),
            ("Как стать культоргом?", "contact"),
            ("Чем занимаются культорги и как с ними связаться?", "contact"),
        ]:
            with self.subTest(question=question):
                model = Mock()
                hits = self.search.search(question, k=5)
                chunk = hits[0]["context"]["chunk"]
                self.assertEqual(chunk["chunk_id"], "u2_culture_organizers_" + needed)
                evidence = [{"chunk_id": chunk["chunk_id"], "quote": chunk["text"]}]
                # Check both passes, in the model adapter and in RagService.
                model.generate.return_value = render_grounded(
                    {"status": "answered", "text": "-", "evidence": evidence}, [chunk])
                result = RagService(self.search, model).answer_detailed(question)
                answer = result["answer"]
                validate_answer_trace(answer, result["context"], self.search.knowledge_digest)
                self.assertEqual(answer["status"], "answered")
                self.assertNotIn("https:", answer["text"])
                self.assertIn("institut-kultorgov.html", result["rendered_text"])
                if needed == "activity":
                    self.assertIn("организуют мероприятия", answer["text"])
                    self.assertNotIn(CULTURE_COMMUNITY, result["rendered_text"])
                else:
                    self.assertIn("Калинина, 26", answer["text"])
                    self.assertEqual(result["rendered_text"].count(CULTURE_COMMUNITY), 1)
                    answer["citations"][0]["url"] = "https://example.org"
                    self.assertNotIn(CULTURE_COMMUNITY, render_answer(answer, [h["context"] for h in hits]))

    def test_vk_question_with_both_model_quotes(self):
        question = "Кто такие Культорги?"
        context = [hit["context"] for hit in self.search.search(question, k=5)]
        quotes = [
            {"chunk_id": "u2_culture_organizers_activity",
             "quote": "Институт культоргов МГТУ объединяет студентов, которые организуют мероприятия "
                      "и развивают навыки работы с командой."},
            {"chunk_id": "u2_culture_organizers_contact",
             "quote": "Уточнить, как стать культоргом или присоединиться к организации мероприятий, "
                      "можно в сообществе Института культоргов МГТУ во ВКонтакте: "
                      "https://vk.com/institutkultorgov."},
        ]
        model = Mock()
        model.generate.return_value = render_grounded(
            {"status": "answered", "text": "-", "evidence": quotes}, [c["chunk"] for c in context])
        result = RagService(self.search, model).answer_detailed(question)
        validate_answer_trace(result["answer"], result["context"], self.search.knowledge_digest)
        self.assertIn(quotes[0]["quote"], result["rendered_text"])
        self.assertEqual(result["rendered_text"].count(CULTURE_COMMUNITY), 1)
        self.assertTrue(result["answer"]["text"].endswith("во ВКонтакте"))

    def test_unverified_links_are_rejected(self):
        for url in (CULTURE_COMMUNITY + "_other", CULTURE_COMMUNITY + "?next=evil",
                    "https://vk.com/other", "https://vk.com.example.org/institutkultorgov"):
            with self.subTest(url=url):
                text = f"Сообщество {url}. Адрес для связи."
                with self.assertRaises(ValueError):
                    render_grounded({"status": "answered", "text": "-", "evidence": [
                        {"chunk_id": "contact", "quote": text}]}, [{"chunk_id": "contact", "text": text}])

    def test_links_in_real_records(self):
        root = Path(__file__).resolve().parents[2] / "knowledge"
        sources = {r["source_id"]: r for r in map(json.loads, (root / "sources.jsonl").read_text(
            encoding="utf-8").splitlines())}
        chunks = {r["chunk_id"]: r for r in map(json.loads, (root / "chunks.jsonl").read_text(
            encoding="utf-8").splitlines())}
        for key, link in {
            "u2_culture_organizers_contact": CULTURE_COMMUNITY,
            "u2_profcom_organization_role": "https://vk.com/pkmagtu",
            "u2_student_science_activity": "https://vk.com/sno_mgtu",
            "u2_arts_collectives_teams": "https://vk.com/molodezh_nmstu_art",
            "u2_eios_classes": "https://timetable.magtu.ru/",
            "u2_tuition_quittance_account": "https://newlms.magtu.ru/report/magtu_bill_quittance_for_student/",
            "u2_paid_education_receipt": None,
        }.items():
            with self.subTest(key=key):
                chunk = chunks[key]
                source = sources[chunk["source_id"]]
                context = [{"source": source, "chunk": chunk}]

                def render(quote):
                    raw = {"status": "answered", "text": "-",
                           "evidence": [{"chunk_id": key, "quote": quote}]}
                    result = render_grounded(raw, [chunk])
                    self.assertEqual(render_grounded(result, [chunk]), result)
                    self.assertNotIn("https:", result["text"])
                    self.assertNotIn("www.", result["text"])
                    result["citations"] = [dict(source, evidence=result["evidence"])]
                    return render_answer(result, context)

                text = render(chunk["text"])
                self.assertIn(source["url"], text)
                if key == "u2_eios_classes":
                    self.assertIn("сайт, где можно искать", text)
                    self.assertNotIn(link, render("Для просмотра пар авторизация не нужна."))
                if key == "u2_tuition_quittance_account":
                    self.assertIn("личный кабинет можно проверить", text)
                if key == "u2_paid_education_receipt":
                    self.assertIn("университета в разделе", text)
                if link:
                    self.assertEqual(text.count(link), 1)
                if link and link.startswith("https://vk.com/"):
                    fragment = chunk["text"].split(link)[0] + link
                    self.assertEqual(render(fragment).count(link), 1)
                    if key != "u2_culture_organizers_contact":
                        self.assertNotIn(link, render(chunk["text"].split(". ")[0]))
                    chunk = dict(chunk, text=chunk["text"].replace(link, link + "_fake"))
                    with self.assertRaises(ValueError):
                        render(fragment)
