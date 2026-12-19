"""Public smoke queries reported by U3 or based on official campus pages."""
from contextlib import closing
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from magtuai.knowledge import build_index, open_retriever

KB = Path(__file__).resolve().parents[2] / "knowledge"
AS_OF = date(2026, 12, 19)
APPEAL = "u2_attestation_regulation_appeal_submit"
SCHEDULE = "u2_attestation_regulation_individual_exam_schedule"


class PostreleaseSearchTests(unittest.TestCase):
    def test_attestation_and_student_life(self):
        questions = {
            "Как подать апелляцию, если не согласен с оценкой за экзамен?": APPEAL,
            "Как оспорить оценку на экзамене?": APPEAL,
            "Где скачать заявление на индивидуальный график экзаменов?": SCHEDULE,
            "Что делать, если пропустил экзамен из-за болезни?": "u2_attestation_regulation_excused_credit",
            "Чем занимаются культорги и как с ними связаться?": "u2_culture_organizers_contact",
            "Что такое профком и чем он помогает студентам?": "u2_profcom_organization_role",
            "Что такое СНО и чем там занимаются?": "u2_student_science_activity",
            "Какие есть студотряды МГТУ?": "u2_student_teams_activity",
            "Что такое Даймонд в МГТУ?": "u2_diamonds_festival_vocal",
            "Чем можно заняться после пар в МГТУ?": "u2_student_clubs_overview",
            "Как вступить в медиацентр МГТУ?": "u2_student_media_roles",
            "Где можно попробовать себя как волонтёр?": "u2_volunteer_center_activity",
            "Какой есть КВН в МГТУ?": "u2_kvn1934_activities",
            "Что такое Движение Первых?": "u2_first_movement_projects",
            "Где можно перекусить на Южке?": "u2_campus_catering_south",
            "Где поесть?": "u2_campus_catering_south",
            "Что перекусить?": "u2_campus_catering_south",
            "Где перекусить между парами в МГТУ?": "u2_campus_catering_south",
        }
        with TemporaryDirectory() as directory:
            index = Path(directory) / "index.sqlite"
            build_index(KB, index, as_of=AS_OF)
            with closing(open_retriever(index)) as search:
                for question, needed in questions.items():
                    with self.subTest(question=question):
                        hits = [h["context"]["chunk"] for h in search.search(question, k=5)]
                        self.assertEqual(hits[0]["chunk_id"], needed)
                        if needed == "u2_campus_catering_south":
                            self.assertIn("«Мама испекла» внутри университета", hits[0]["text"])
                            self.assertNotIn("Калинина", hits[0]["text"])
                            self.assertIn("уточнены студентом", hits[0]["locator"])
                        if needed == APPEAL:
                            self.assertIn("приложение Т", hits[0]["locator"])
                            self.assertIn("лично в день объявления оценки", hits[0]["text"])
                        if needed == SCHEDULE:
                            self.assertIn("приложение Б", hits[0]["locator"])
