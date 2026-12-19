"""Local structured generation shared by the API and the RAG service."""

import json
import logging
import os
from typing import Sequence
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from jsonschema import ValidationError

from .contracts import Contracts
from .grounding import SYSTEM_PROMPT, contains_override, generation_item, other_university, refusal, render_grounded
from .types import (
    ContextChunk, ErrorCode, GenerationItem, GeneratorOutput, InvalidOutput, ModelTimeout,
    ModelUnavailable,
)


logger = logging.getLogger(__name__)

GENERATOR_ERRORS = {
    "model_timeout": ModelTimeout,
    "model_unavailable": ModelUnavailable,
    "invalid_output": InvalidOutput,
}

class BackendError(Exception):
    """An expected generation failure with a public error code."""

    def __init__(self, code: ErrorCode, message: str):
        super().__init__(message)
        self.code = code


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class OllamaGenerator:
    def __init__(self, contracts: Contracts) -> None:
        defaults = contracts.defaults
        self.model = os.environ.get("OLLAMA_MODEL", defaults["model"])
        self.options = {
            "temperature": defaults["model_temperature"],
            "num_ctx": defaults["model_context_tokens"],
            "num_predict": defaults["model_max_output_tokens"],
            "num_gpu": 0,
        }
        self.timeout = float(os.environ.get("ANSWER_TIMEOUT_SECONDS", defaults["answer_timeout_seconds"]))
        if not 0 < self.timeout <= 600:
            raise ValueError("ANSWER_TIMEOUT_SECONDS must be between 0 and 600")
        base_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        url = urlsplit(base_url)
        if (
            url.scheme != "http" or url.hostname not in {"127.0.0.1", "localhost"}
            or url.username or url.password or url.path not in {"", "/"} or url.query or url.fragment
        ):
            raise ValueError("OLLAMA_BASE_URL must be a local HTTP origin")
        self.endpoint = base_url.rstrip("/") + "/api/chat"
        self.opener = build_opener(ProxyHandler({}), NoRedirect())
        self.validator = contracts.validator("GeneratorOutput")
        # Raw prose is discarded. Reserve the token budget for evidence, while
        # keeping the public response schema unchanged for validated excerpts.
        self.output_format = {
            **self.validator.schema,
            "properties": {
                **self.validator.schema["properties"],
                "text": {"type": "string", "enum": ["-"]},
            },
        }

    def generate(self, question: str, context: Sequence[ContextChunk]) -> GeneratorOutput:
        try:
            return self.generate_from_items(question, [generation_item(item) for item in context])
        except BackendError as exc:
            raise GENERATOR_ERRORS[exc.code](str(exc)) from exc

    def generate_from_items(self, question: str, context: Sequence[GenerationItem]) -> GeneratorOutput:
        if not context or contains_override(question) or other_university(question) or any(
            contains_override(item["text"]) for item in context
        ):
            return refusal()
        payload = {
            "model": self.model,
            "stream": False,
            "format": self.output_format,
            "options": self.options,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps({"question": question, "context": context}, ensure_ascii=False)},
            ],
        }
        request = Request(self.endpoint, json.dumps(payload).encode(), {"Content-Type": "application/json"})
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                raw = response.read(256 * 1024 + 1)
        except TimeoutError as exc:
            raise BackendError("model_timeout", "Истекло время ожидания модели.") from exc
        except URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise BackendError("model_timeout", "Истекло время ожидания модели.") from exc
            raise BackendError("model_unavailable", "Локальная модель недоступна.") from exc
        except OSError as exc:
            raise BackendError("model_unavailable", "Локальная модель недоступна.") from exc

        stage = "ollama_envelope"
        try:
            if len(raw) > 256 * 1024:
                raise ValueError("Response exceeds the size limit")
            reply = json.loads(raw)
            if reply.get("done") is not True or reply.get("done_reason") == "length":
                raise ValueError("Incomplete generation")
            stage = "model_json"
            output = json.loads(reply["message"]["content"])
            stage = "model_schema"
            self.validator.validate(output)
            stage = "evidence"
            output = render_grounded(output, context)
            stage = "rendered_schema"
            self.validator.validate(output)
        except (ValueError, KeyError, TypeError, AttributeError, ValidationError) as exc:
            # ValidationError messages may include the full model output.
            logger.warning("invalid_output stage=%s", stage)
            raise BackendError("invalid_output", "Модель вернула ответ с ошибкой формата или цитирования.") from exc
        return output
