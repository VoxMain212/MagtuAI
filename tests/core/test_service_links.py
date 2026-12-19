from unittest import TestCase

from magtuai.core.render import render_answer


class ServiceLinkTests(TestCase):
    directory = "https://magtu.ru/sveden/objects/purposeeios.html"
    classes = "https://timetable.magtu.ru/"
    exams = "https://newlms.magtu.ru/report/magtu_timetable_exams/"

    def setUp(self):
        self.context = [
            {"source": {"url": self.directory, "source_id": "directory"},
             "chunk": {"chunk_id": key, "text": f"Сервис {url}. Требования к доступу."}}
            for key, url in (("lectures", self.classes), ("exams", self.exams))
        ]
        self.answer = {"status": "answered", "text": "Условия доступа", "citations": [
            {"url": self.directory, "title": "Каталог", "source_id": "directory",
             "evidence": [{"chunk_id": "lectures"}, {"chunk_id": "exams"}]}]}

    def test_separate_verified_destinations_and_no_duplicate(self):
        rendered = render_answer(self.answer, self.context)
        self.assertIn(self.exams, rendered)
        self.assertIn(self.classes, rendered)
        self.answer["citations"].append({"url": self.classes, "source_id": "direct", "title": "Занятия"})
        self.assertEqual(render_answer(self.answer, self.context).count(self.classes), 1)

    def test_only_cited_records_and_exact_urls(self):
        self.answer["citations"][0]["evidence"].pop()
        self.assertNotIn(self.exams, render_answer(self.answer, self.context))
        self.context[0]["chunk"]["text"] = self.classes + "redirect?url=external"
        self.assertNotIn(self.classes, render_answer(self.answer, self.context))

    def test_unrelated_source_and_conflict_do_not_add_links(self):
        self.context[0]["source"]["url"] = "https://example.org"
        self.assertNotIn(self.classes, render_answer(self.answer, self.context))
        self.answer["status"] = "conflict"
        self.assertNotIn(self.exams, render_answer(self.answer, self.context))

    def test_bill_link_is_bound_to_its_own_cited_directory(self):
        bill = "https://newlms.magtu.ru/report/magtu_bill_quittance_for_student/"
        url = "https://magtu.ru/servisy-sajta/generator-kvitantsij.html"
        self.context[0]["chunk"]["text"] = f"Квитанция {bill}."
        self.assertNotIn(bill, render_answer(self.answer, self.context))
        self.context[0]["source"]["url"] = url
        self.answer["citations"][0]["url"] = url
        self.assertIn(bill, render_answer(self.answer, self.context))
        self.assertNotIn(self.exams, render_answer(self.answer, self.context))
        self.context[0]["chunk"]["text"] = bill + "?other"
        self.assertNotIn(bill, render_answer(self.answer, self.context))
