from contextlib import closing
from datetime import date
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest

from magtuai.knowledge import build_index, open_retriever
from magtuai.types import IndexUnavailable


EXAMPLE = json.loads((Path(__file__).resolve().parents[2] / "contracts/example.v1.json").read_text(
    encoding="utf-8"
))
AS_OF = date.fromisoformat(EXAMPLE["run"]["as_of"])


class TestKnowledgeIndex(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.kb = self.root / "knowledge"
        self.kb.mkdir()
        self.index = self.root / "var" / "with spaces # index.sqlite"
        self.source = EXAMPLE["sources"][0]
        self.chunk = EXAMPLE["chunks"][0]
        self.write([self.source], [self.chunk])

    def write(self, sources, chunks):
        for name, records in (("sources", sources), ("chunks", chunks)):
            with (self.kb / f"{name}.jsonl").open("w", encoding="utf-8") as file:
                for record in records:
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")

    def build(self):
        return build_index(self.kb, self.index, as_of=AS_OF)

    def test_contract_example_through_public_api(self):
        digest = self.build()
        self.assertEqual(digest, EXAMPLE["run"]["knowledge_digest"])
        self.assertEqual(self.build(), digest)
        with closing(open_retriever(self.index)) as retriever:
            self.assertEqual(retriever.knowledge_digest, digest)
            self.assertEqual(retriever.search("где и когда?", k=5), [])
            self.assertEqual(retriever.search("термоядерный синтез", k=5), [])
            self.assertEqual(retriever.search("экзамены", k=0), [])
            hits = retriever.search('Где "расписания ЭКЗАМЕНА"? OR \x00', k=5)
            self.assertEqual(hits[0]["context"], {"source": self.source, "chunk": self.chunk})
            self.assertEqual(hits[0]["rank"], 1)
            self.assertGreater(hits[0]["score"], 0)

    def test_time_bounds_and_archive(self):
        sources = [self.source]
        chunks = [self.chunk]
        for label, changes in (
            ("border", {"effective_from": AS_OF.isoformat(), "effective_until": AS_OF.isoformat(),
                        "review_by": AS_OF.isoformat()}),
            ("expired", {"effective_until": "2026-12-03"}),
            ("stale", {"checked_on": "2026-12-01", "review_by": "2026-12-03"}),
            ("scheduled", {"effective_from": "2026-12-05"}),
            ("unverified", {"checked_on": "2026-12-05"}),
            ("archived", {"state": "archived"}),
        ):
            sources.append(dict(self.source, source_id=label, **changes))
            chunks.append(dict(self.chunk, source_id=label, chunk_id=label))
        self.write(sources[::-1], chunks[::-1])
        first = self.build()
        self.write(sources, chunks)
        self.assertEqual(self.build(), first)
        with closing(open_retriever(self.index)) as retriever:
            hits = retriever.search("экзаменами", k=10)
            self.assertEqual([hit["context"]["chunk"]["chunk_id"] for hit in hits],
                             ["border", self.chunk["chunk_id"]])
            self.assertEqual([hit["rank"] for hit in hits], [1, 2])

    def test_reject_bad_corpus_without_replacing_index(self):
        good = self.build()
        snapshot = self.index.read_bytes()
        for sources, chunks, reason in (
            ([self.source, self.source], [self.chunk], "duplicate source_id"),
            ([self.source], [self.chunk, self.chunk], "duplicate chunk_id"),
            ([self.source], [dict(self.chunk, source_id="missing")], "unknown source_id"),
            ([dict(self.source, checked_on="2026-02-30")], [self.chunk], "invalid checked_on"),
            ([dict(self.source, review_by="2026-12-01")], [self.chunk], "invalid date order"),
            ([dict(self.source, effective_from="2027-01-01", effective_until="2026-01-01")],
             [self.chunk], "invalid date order"),
            ([self.source], [dict(self.chunk, text="x" * 951)], "invalid text"),
        ):
            with self.subTest(reason=reason):
                self.write(sources, chunks)
                with self.assertRaisesRegex(ValueError, reason):
                    self.build()
                self.assertEqual(self.index.read_bytes(), snapshot)
        (self.kb / "chunks.jsonl").write_text('{"chunk_id":"a","chunk_id":"b"}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate JSON member"):
            self.build()
        with closing(open_retriever(self.index)) as retriever:
            self.assertEqual(retriever.knowledge_digest, good)

    def test_open_unavailable_or_incompatible_index(self):
        with self.assertRaises(IndexUnavailable):
            open_retriever(self.index)
        self.build()
        self.index.write_bytes(b"not sqlite")
        with self.assertRaises(IndexUnavailable):
            open_retriever(self.index)
        self.build()
        with closing(sqlite3.connect(self.index)) as database, database:
            database.execute("PRAGMA user_version=999")
        with self.assertRaisesRegex(IndexUnavailable, "unsupported index format"):
            open_retriever(self.index)
        self.build()
        with closing(sqlite3.connect(self.index)) as database, database:
            database.execute("UPDATE metadata SET value='invalid' WHERE key='knowledge_digest'")
        with self.assertRaisesRegex(IndexUnavailable, "invalid knowledge digest"):
            open_retriever(self.index)

    def test_old_reader_remains_on_its_digest_after_rebuild(self):
        old = self.build()
        with closing(open_retriever(self.index)) as reader:
            changed = dict(self.chunk, chunk_id="new_schedule", text="Расписание экзаменов обновлено.")
            self.write([self.source], [changed])
            try:
                new = self.build()
            except PermissionError as exc:
                if os.name != "nt":
                    raise
                self.assertIn("Остановите API/VK", str(exc))
                with closing(open_retriever(self.index)) as preserved:
                    self.assertEqual(preserved.knowledge_digest, old)
                new = None
            self.assertEqual(reader.knowledge_digest, old)
            self.assertEqual(reader.search("экзамены", k=1)[0]["context"]["chunk"], self.chunk)
        if new is None:
            new = self.build()
        self.assertNotEqual(new, old)
        with closing(open_retriever(self.index)) as fresh:
            self.assertEqual(fresh.knowledge_digest, new)
            self.assertEqual(fresh.search("экзамены", k=1)[0]["context"]["chunk"], changed)

    def test_safe_empty_result_when_no_sources_are_active(self):
        self.write([dict(self.source, state="archived")], [self.chunk])
        digest = self.build()
        with closing(open_retriever(self.index)) as retriever:
            self.assertEqual(retriever.knowledge_digest, digest)
            self.assertEqual(retriever.search("экзамены", k=5), [])
