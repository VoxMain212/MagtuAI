"""Public Python boundary for the RAG modules and JSON API."""

from typing import Literal, Protocol, Sequence, TypedDict

Topic = Literal[
    "structure", "staff", "navigation", "schedule", "academic_process",
    "documents", "financial_support", "career", "services", "student_life",
]
GenerationStatus = Literal["answered", "insufficient", "clarify", "conflict"]
AnswerStatus = GenerationStatus | Literal["unavailable"]
ErrorCode = Literal["index_unavailable", "model_timeout", "model_unavailable", "invalid_output"]


class Source(TypedDict):
    source_id: str
    title: str
    url: str
    topic: Topic
    checked_on: str
    published_on: str | None
    updated_on: str | None
    effective_from: str | None
    effective_until: str | None
    review_by: str
    state: Literal["active", "archived"]


class Chunk(TypedDict):
    chunk_id: str
    source_id: str
    section: str
    locator: str
    text: str


class ContextChunk(TypedDict):
    chunk: Chunk
    source: Source


class Hit(TypedDict):
    chunk_id: str
    rank: int
    score: float


class RetrievedChunk(TypedDict):
    context: ContextChunk
    rank: int
    score: float


class Evidence(TypedDict):
    chunk_id: str
    quote: str


class GenerationItem(TypedDict):
    chunk_id: str
    text: str


class GeneratorOutput(TypedDict):
    status: GenerationStatus
    text: str
    evidence: list[Evidence]


class Citation(TypedDict):
    source_id: str
    title: str
    url: str
    evidence: list[Evidence]


class Trace(TypedDict):
    knowledge_digest: str | None
    hits: list[Hit]
    context_chunk_ids: list[str]
    error_code: ErrorCode | None


class Answer(TypedDict):
    status: AnswerStatus
    text: str
    citations: list[Citation]
    trace: Trace


class AnswerDetails(TypedDict):
    answer: Answer
    rendered_text: str
    context: list[Chunk]


class IndexUnavailable(Exception):
    """The search index cannot be opened, validated or read."""


class ModelTimeout(Exception):
    """The generator exceeded its response deadline."""


class ModelUnavailable(Exception):
    """The local model or its runtime is unavailable."""


class InvalidOutput(Exception):
    """The generator returned a malformed or ungrounded result."""


class Retriever(Protocol):
    @property
    def knowledge_digest(self) -> str: ...

    def search(self, question: str, *, k: int) -> list[RetrievedChunk]: ...


class Generator(Protocol):
    def generate(self, question: str, context: Sequence[ContextChunk]) -> GeneratorOutput: ...


class AnswerService(Protocol):
    def answer(self, question: str) -> Answer: ...

    def answer_detailed(self, question: str) -> AnswerDetails: ...
