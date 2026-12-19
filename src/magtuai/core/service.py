"""Compose retrieval, grounded generation and a traceable answer."""

import json
import logging
from typing import Sequence

from ..grounding import (
    REFUSAL, contains_override, generation_item, missing_details, other_university, render_grounded,
)
from ..knowledge.schedule import PORTAL, changes_request
from ..types import (
    Answer,
    AnswerDetails,
    AnswerStatus,
    Citation,
    ContextChunk,
    ErrorCode,
    Generator,
    GeneratorOutput,
    IndexUnavailable,
    InvalidOutput,
    ModelTimeout,
    ModelUnavailable,
    Retriever,
    Trace,
)
from .render import render_answer

CHANGES_GAP = "По доступным материалам не могу подтвердить, где публикуют замены занятий и переносы пар."
MAX_QUESTION_CHARS = 1500
TEMPORARY_FAILURE = "Сейчас не удалось подготовить ответ. Пожалуйста, попробуйте немного позже."


class RagService:
    def __init__(
        self,
        retriever: Retriever,
        generator: Generator,
        *,
        context_max_chars: int = 4000,
        k: int = 5,
    ) -> None:
        if not 1 <= k <= 5 or context_max_chars < 1:
            raise ValueError("Invalid retrieval or context limit")
        self.retriever = retriever
        self.generator = generator
        self.context_max_chars = context_max_chars
        self.k = k

    def answer(self, question: str) -> Answer:
        return self.answer_detailed(question)["answer"]

    def answer_text(self, question: str) -> str:
        """Render a single service pass for the VK transport."""
        details = self.answer_detailed(question)
        trace = details["answer"]["trace"]
        if trace["error_code"]:
            logging.getLogger(__name__).warning(
                "RAG unavailable code=%s digest=%s", trace["error_code"], trace["knowledge_digest"]
            )
        return details["rendered_text"]

    def answer_detailed(self, question: str) -> AnswerDetails:
        if len(question) > MAX_QUESTION_CHARS or not question.strip():
            raise ValueError(f"Вопрос должен содержать от 1 до {MAX_QUESTION_CHARS} символов.")
        question = question.strip()
        trace: Trace = {
            "knowledge_digest": None,
            "hits": [],
            "context_chunk_ids": [],
            "error_code": None,
        }

        try:
            trace["knowledge_digest"] = self.retriever.knowledge_digest
            if contains_override(question) or other_university(question):
                return self._details("insufficient", REFUSAL, trace)
            hits = self.retriever.search(question, k=self.k)
        except IndexUnavailable:
            return self._unavailable(trace, "index_unavailable")

        trace["hits"] = [
            {"chunk_id": hit["context"]["chunk"]["chunk_id"], "rank": hit["rank"], "score": hit["score"]}
            for hit in hits
        ]
        context: list[ContextChunk] = []
        encoded_chars = 2  # JSON array brackets.
        for hit in hits:
            item = hit["context"]
            encoded = json.dumps(generation_item(item), ensure_ascii=False, separators=(",", ":"))
            encoded_chars += len(encoded) + bool(context)
            if encoded_chars > self.context_max_chars:
                break
            context.append(item)
        if not context or any(contains_override(item["chunk"]["text"]) for item in context):
            return self._details("insufficient", REFUSAL, trace)

        changes = changes_request(question)
        if changes and len(context) == 1 and context[0]["chunk"]["chunk_id"] == PORTAL:
            # The current directory confirms only the timetable. Do not infer a
            # replacements feed or an exam route from a general timetable link.
            if changes == "changes":
                return self._details("insufficient", CHANGES_GAP, trace)
            question = "Где посмотреть расписание занятий по номеру группы?"
        else:
            changes = None

        clarification = missing_details(question)
        if clarification:
            return self._details("clarify", clarification, trace)
        trace["context_chunk_ids"] = [item["chunk"]["chunk_id"] for item in context]
        try:
            result = self.generator.generate(question, context)
        except ModelTimeout:
            return self._unavailable(trace, "model_timeout", context)
        except ModelUnavailable:
            return self._unavailable(trace, "model_unavailable", context)
        except InvalidOutput:
            return self._unavailable(trace, "invalid_output", context)

        try:
            result = render_grounded(result, [generation_item(item) for item in context])
            citations = self._citations(result, context)
        except (ValueError, KeyError, TypeError):
            return self._unavailable(trace, "invalid_output", context)
        text = result["text"]
        if changes == "both" and result["status"] == "answered":
            text += "\n\n" + CHANGES_GAP
        return self._details(result["status"], text, trace, context, citations)

    @staticmethod
    def _citations(result: GeneratorOutput, context: Sequence[ContextChunk]) -> list[Citation]:
        sources = {item["chunk"]["chunk_id"]: item["source"] for item in context}
        citations: dict[str, Citation] = {}
        for evidence in result["evidence"]:
            source = sources[evidence["chunk_id"]]
            source_id = source["source_id"]
            if source_id not in citations:
                citations[source_id] = {
                    "source_id": source_id,
                    "title": source["title"],
                    "url": source["url"],
                    "evidence": [],
                }
            citations[source_id]["evidence"].append(evidence)
        if result["status"] == "conflict" and len(citations) < 2:
            raise ValueError("A conflict requires two distinct sources")
        return list(citations.values())

    @staticmethod
    def _details(
        status: AnswerStatus,
        text: str,
        trace: Trace,
        context: Sequence[ContextChunk] = (),
        citations: Sequence[Citation] = (),
    ) -> AnswerDetails:
        answer: Answer = {"status": status, "text": text, "citations": list(citations), "trace": trace}
        return {
            "answer": answer,
            "rendered_text": render_answer(answer, context),
            "context": [item["chunk"] for item in context],
        }

    def _unavailable(
        self, trace: Trace, code: ErrorCode, context: Sequence[ContextChunk] = (),
    ) -> AnswerDetails:
        trace["error_code"] = code
        return self._details("unavailable", TEMPORARY_FAILURE, trace, context)
