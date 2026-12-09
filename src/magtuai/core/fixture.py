"""Synthetic retrieval and generation for local integration checks."""

import json
from pathlib import Path
from typing import Sequence

from ..grounding import generation_item, refusal
from ..types import ContextChunk, GenerationItem, GeneratorOutput, RetrievedChunk


class Fixture:
    """Expose the checked integration example through both module protocols."""

    def __init__(self, path: Path) -> None:
        fixture = json.loads(path.read_text(encoding="utf-8"))
        self.knowledge_digest = fixture["run"]["knowledge_digest"]
        self.question = fixture["case"]["question"]
        answer = fixture["observation"]["answer"]
        sources = {source["source_id"]: source for source in fixture["sources"]}
        chunks = {chunk["chunk_id"]: chunk for chunk in fixture["chunks"]}
        self.hits: list[RetrievedChunk] = []
        for hit in answer["trace"]["hits"]:
            chunk = chunks[hit["chunk_id"]]
            self.hits.append({
                "context": {"chunk": chunk, "source": sources[chunk["source_id"]]},
                "rank": hit["rank"],
                "score": hit["score"],
            })
        self.output: GeneratorOutput = {
            "status": answer["status"],
            "text": answer["text"],
            "evidence": [item for citation in answer["citations"] for item in citation["evidence"]],
        }

    def search(self, question: str, *, k: int) -> list[RetrievedChunk]:
        return self.hits[:k] if question == self.question else []

    def generate(self, question: str, context: Sequence[ContextChunk]) -> GeneratorOutput:
        return self.generate_from_items(question, [generation_item(item) for item in context])

    def generate_from_items(self, question: str, context: Sequence[GenerationItem]) -> GeneratorOutput:
        available = {item["chunk_id"]: item["text"] for item in context}
        if question != self.question or any(
            item["quote"] not in available.get(item["chunk_id"], "") for item in self.output["evidence"]
        ):
            return refusal()
        return self.output
