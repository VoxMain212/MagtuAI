from datetime import date
from email.message import Message
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from magtuai.contracts import Contracts
from magtuai.knowledge.collector import Fetcher, ReviewRequired, checked_url, collect, make_draft, parse_html


PAGE = """<html><head><title>Страница</title>
<meta property="article:published_time" content="2026-04-04T10:00:00+05:00">
</head><body><nav>Меню</nav><main><h1>Порядок</h1>
<p>Информация &#8470; 1</p><h2 id="apply">Подача</h2>
<p hidden>Скрыто</p><p>Первый шаг.</p><script>скрытый код</script>
<table><tr><th>Название</th><th>Часы</th></tr>
<tr><td>Отдел</td><td>09:00</td></tr></table></main><footer>Подвал</footer></body></html>"""
ENTRY = {"source_id": "u2_documents", "topic": "documents", "url": "https://magtu.ru/students.html"}
DAY = date(2026, 12, 18)
RESULT = (ENTRY["url"], PAGE.encode(), "text/html", "utf-8")


class CollectorTest(unittest.TestCase):
    def test_extract_main_sections_dates_and_table(self):
        title, dates, result = parse_html(PAGE.encode())
        self.assertEqual((title, dates), ("Порядок", {"published_on": "2026-04-04"}))
        self.assertEqual(result, [("Порядок", "Порядок", "Информация № 1"),
                                 ("Подача", "#apply", "Первый шаг.\nНазвание | Часы\nОтдел | 09:00")])
        self.assertEqual(parse_html(PAGE.replace('<meta property="article:published_time" '
            'content="2026-04-04T10:00:00+05:00">', '').encode())[1], {})

    def test_draft_schema_and_stable_id(self):
        draft = make_draft(ENTRY, RESULT, DAY)
        self.assertTrue(draft["review_required"])
        self.assertEqual(draft["source"]["state"], "archived")
        contract = Contracts(Path(__file__).parents[2] / "contracts")
        contract.validator("Source").validate(draft["source"])
        for chunk in draft["chunks"]:
            contract.validator("Chunk").validate(chunk)
        self.assertEqual(draft["chunks"], make_draft(ENTRY, RESULT, date(2026, 12, 19))["chunks"])

    def test_repeat_and_failure_preserve_previous_draft(self):
        with tempfile.TemporaryDirectory() as out:
            path = Path(out)
            mock = unittest.mock.Mock()
            mock.fetch.return_value = RESULT
            self.assertTrue(collect([ENTRY], path, as_of=DAY, fetcher=mock)[0]["content_changed"])
            self.assertFalse(collect([ENTRY], path, as_of=DAY, fetcher=mock)[0]["content_changed"])
            original = (path / "u2_documents.json").read_bytes()
            mock.fetch.side_effect = ReviewRequired("недоступно")
            collect([ENTRY], path, as_of=DAY, fetcher=mock)
            self.assertEqual(original, (path / "u2_documents.json").read_bytes())
            self.assertTrue(json.loads((path / "report.json").read_text())["sources"][0]["previous_draft_retained"])

    def test_allowlist_robots_and_redirect_are_checked_before_requests(self):
        for url in ["http://magtu.ru/", "https://magtu.ru.evil.example/", "https://magtu.ru@evil.example/",
                    "https://magtu.ru:443/", "https://magtu.ru/%2e%2e/foo", "https://magtu.ru/../foo"]:
            with self.subTest(url=url), self.assertRaises(ReviewRequired):
                checked_url(url)
        headers = Message()
        headers["content-type"] = "text/plain"
        robots = b"User-agent: *\nAllow: /$\nDisallow: /"
        fetcher = Fetcher()
        with patch.object(fetcher, "_request", side_effect=[(robots, headers), (None, "https://evil.example/")]) as request:
            with self.assertRaises(ReviewRequired):
                fetcher.fetch("https://timetable.magtu.ru/")
            with self.assertRaises(ReviewRequired):
                fetcher.fetch("https://timetable.magtu.ru/hidden")
            self.assertEqual(request.call_count, 2)

    def test_missing_main_or_scanned_pdf_requires_review(self):
        with self.assertRaises(ReviewRequired):
            parse_html(b"<body><nav>Only menu</nav></body>")
        with self.assertRaises(ReviewRequired):
            make_draft(ENTRY, (ENTRY["url"], b"%PDF-1.6", "application/pdf", None), DAY)


if __name__ == "__main__":
    unittest.main()
