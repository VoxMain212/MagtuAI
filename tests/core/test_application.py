"""Contract checks with a temporary SQLite index, independent of U2's layout."""

import io
import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from datetime import date
from pathlib import Path
from unittest.mock import patch

from magtuai import knowledge
from magtuai.__main__ import main
from magtuai.application import make_service
from magtuai.contracts import Contracts
from magtuai.core.fixture import Fixture
from magtuai.core.service import TEMPORARY_FAILURE
from magtuai.grounding import REFUSAL
from magtuai.ollama import OllamaGenerator
from magtuai.types import IndexUnavailable


class TestIndex:
    """Only exact matches. No knowledge of the production schema is required."""

    def __init__(self, path):
        self.path = path
        with closing(sqlite3.connect(path)) as db:
            self.knowledge_digest = db.execute("SELECT digest FROM sample").fetchone()[0]

    def search(self, question, *, k):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT hit FROM sample WHERE question=? LIMIT ?", (question, k))
            return [json.loads(row[0]) for row in rows]


class ApplicationTests(unittest.TestCase):
    def setUp(self):
        self.contracts = Contracts(Path(__file__).resolve().parents[2] / "contracts")
        self.fixture = Fixture(self.contracts.directory / "example.v1.json")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.index = Path(temp.name) / "temporary.sqlite3"
        self.enterContext(patch.dict(os.environ, {"KB_INDEX_PATH": str(self.index), "KB_DIR": temp.name}))
        self.enterContext(patch.object(knowledge, "open_retriever", TestIndex, create=True))

    def build(self, directory, path, *, as_of):
        self.assertEqual((directory, path, as_of), (self.index.parent, self.index, date(2026, 1, 1)))
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE sample(question, hit, digest)")
            db.execute("INSERT INTO sample VALUES (?,?,?)", (
                self.fixture.question, json.dumps(self.fixture.hits[0]), self.fixture.knowledge_digest))
            db.commit()
        return self.fixture.knowledge_digest

    def cli(self, *args):
        with patch("sys.argv", ["magtuai", *args]), redirect_stdout(io.StringIO()) as output:
            main()
        return output.getvalue().strip()

    def test_build_ask_and_vk_callback(self):
        with patch.object(knowledge, "build_index", self.build, create=True):
            result = self.cli("index", "build", "--as-of", "2026-01-01")
        self.assertEqual(result, self.fixture.knowledge_digest)
        with patch.object(OllamaGenerator, "generate", side_effect=self.fixture.generate) as generate:
            cli = json.loads(self.cli("ask", self.fixture.question, "--json"))
            service = make_service(self.contracts, OllamaGenerator(self.contracts), index=self.index)
            self.assertEqual(cli["answer"]["status"], "answered")
            self.assertEqual(service.answer_text(self.fixture.question), cli["rendered_text"])
            self.assertEqual(service.answer_text("Другой вопрос"), REFUSAL)
            with patch.object(service.retriever, "search", side_effect=IndexUnavailable()):
                self.assertEqual(service.answer_text(self.fixture.question), TEMPORARY_FAILURE)
            self.assertEqual(generate.call_count, 2)

    def test_bad_index_never_uses_fixture(self):
        generator = OllamaGenerator(self.contracts)
        with self.assertRaisesRegex(ValueError, "не найден"):
            make_service(self.contracts, generator, index=self.index)
        self.index.touch()
        with patch.object(knowledge, "open_retriever") as factory:
            factory.return_value.knowledge_digest = "broken"
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                make_service(self.contracts, generator, index=self.index)
        with self.assertRaisesRegex(ValueError, "Ollama"):
            make_service(self.contracts, self.fixture, index=self.index)
