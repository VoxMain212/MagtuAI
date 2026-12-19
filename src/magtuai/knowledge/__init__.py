"""Public knowledge index and retrieval integration boundary."""

from pathlib import Path

from ..types import Retriever
from .index import build_index
from .retriever import SQLiteRetriever

__all__ = ["build_index", "open_retriever"]


def open_retriever(index_path: Path) -> Retriever:
    return SQLiteRetriever(index_path)
