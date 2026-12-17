"""Composition shared by the CLI, HTTP server and VK callback."""

import os
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

from . import knowledge
from .contracts import Contracts
from .core import RagService
from .core.fixture import Fixture
from .types import Generator, Retriever

if TYPE_CHECKING:
    from .ollama import OllamaGenerator


def index_path(contracts: Contracts, override: Path | None = None) -> Path:
    return override or Path(os.environ.get("KB_INDEX_PATH", contracts.paths["index"]))


def build_index(contracts: Contracts, path: Path, as_of: date) -> str:
    if not hasattr(knowledge, "build_index"):
        raise ValueError("Модуль У2 ещё не предоставляет knowledge.build_index.")
    directory = Path(os.environ.get("KB_DIR", Path(contracts.paths["sources"]).parent))
    return knowledge.build_index(directory, path, as_of=as_of)


def load_index(path: Path) -> Retriever:
    if not hasattr(knowledge, "open_retriever"):
        raise ValueError("Модуль У2 ещё не предоставляет knowledge.open_retriever.")
    if not path.is_file():
        raise ValueError(f"Индекс {path} не найден. Проверьте KB_INDEX_PATH или выполните index build.")
    retriever = knowledge.open_retriever(path)
    digest = retriever.knowledge_digest
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Индекс не предоставил корректный SHA-256 снимка.")
    return retriever


def make_generator(contracts: Contracts, mode: str) -> "Fixture | OllamaGenerator":
    if mode == "fixture":
        return Fixture(contracts.directory / "example.v1.json")
    if mode == "ollama":
        from .ollama import OllamaGenerator
        return OllamaGenerator(contracts)
    raise ValueError(f"Unknown generator: {mode}")


def make_service(contracts: Contracts, generator: Generator, *, index: Path | None) -> RagService:
    if index is None:
        retriever = generator if isinstance(generator, Fixture) else Fixture(
            contracts.directory / "example.v1.json"
        )
    else:
        if isinstance(generator, Fixture):
            raise ValueError("Для индекса нужен генератор Ollama.")
        retriever = load_index(index)
    return RagService(retriever, generator, k=contracts.defaults["retrieval_k"],
                      context_max_chars=contracts.defaults["context_max_chars"])
