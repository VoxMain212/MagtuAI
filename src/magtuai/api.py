"""Loopback HTTP API for generation and end-to-end benchmark requests."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from time import perf_counter

from jsonschema import ValidationError

from .contracts import Contracts, default_directory
from .application import index_path, make_generator, make_service
from .types import IndexUnavailable
from .grounding import PROMPT_VERSION
from .ollama import BackendError

MAX_BODY_BYTES = 32 * 1024
BACKEND_STATUS = {"model_unavailable": 503, "model_timeout": 504, "invalid_output": 502}


def create_server(contract_dir, *, mode, port=8080, answer_backend=None, fixture_retrieval=False,
                  use_index=False, index=None):
    """Build the server. An answer backend accepts a question and returns ApiAnswerDetails."""
    if fixture_retrieval and (mode != "ollama" or answer_backend is not None):
        raise ValueError("fixture_retrieval requires Ollama mode and no external answer backend")

    use_index = use_index or index is not None
    if use_index and (mode != "ollama" or fixture_retrieval or answer_backend is not None):
        raise ValueError("Индекс требует --mode ollama и отдельного режима поиска.")
    contracts = Contracts(Path(contract_dir))
    defaults = contracts.defaults
    question_validator = contracts.validator("ApiQuestion")
    generate_validator = contracts.validator("ApiGenerationRequest")
    answer_validator = contracts.validator("ApiAnswerDetails")
    generator = make_generator(contracts, mode)
    ollama = generator if mode == "ollama" else None
    answer_source = "configured" if answer_backend is not None else None
    knowledge_digest = None
    if mode == "fixture" or fixture_retrieval or use_index:
        path = index_path(contracts, index) if use_index else None
        service = make_service(contracts, generator, index=path)
        answer_backend = service.answer_detailed
        answer_source = "configured" if use_index else "fixture"
        knowledge_digest = service.retriever.knowledge_digest

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(10)
            super().setup()

        def log_message(self, *_):
            pass

        def send_json(self, status, payload):
            data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def error(self, status, code, message):
            self.send_json(status, {"error": {"code": code, "message": message}})

        def valid_host(self):
            actual_port = self.server.server_port
            if self.headers.get("Host") in {f"127.0.0.1:{actual_port}", f"localhost:{actual_port}"}:
                return True
            self.error(400, "invalid_host", "Используйте локальный адрес API.")
            return False

        def do_GET(self):
            if not self.valid_host():
                return
            if self.path != "/healthz":
                self.error(404, "not_found", "Маршрут не найден.")
                return
            self.send_json(200, {
                "mode": mode, "contract_version": contracts.version,
                "answer_configured": answer_backend is not None,
                "answer_source": answer_source,
                "knowledge_digest": knowledge_digest,
                "model": ollama.model if ollama else None,
                "options": ollama.options if ollama else None,
                "prompt_version": PROMPT_VERSION if ollama else None,
            })

        def do_POST(self):
            if not self.valid_host():
                return
            if self.path not in {"/v1/answer", "/v1/generate"}:
                self.error(404, "not_found", "Маршрут не найден.")
                return
            if self.headers.get_content_type() != "application/json":
                self.error(415, "unsupported_media_type", "Ожидается application/json.")
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size > MAX_BODY_BYTES:
                    self.error(413, "body_too_large", "Превышен размер запроса.")
                    return
                if size < 1:
                    raise ValueError("Missing request body")
                payload = json.loads(self.rfile.read(size).decode("utf-8"))
                request_validator = question_validator if self.path == "/v1/answer" else generate_validator
                request_validator.validate(payload)
                question = payload["question"].strip()
            except (ValueError, ValidationError):
                self.error(400, "invalid_request", "Проверьте поля и размер запроса.")
                return
            except TimeoutError:
                self.error(408, "request_timeout", "Истекло время чтения запроса.")
                return

            start = perf_counter()
            try:
                if self.path == "/v1/answer":
                    if answer_backend is None:
                        self.error(501, "rag_not_configured", "Сервис RAG ещё не подключён.")
                        return
                    result = answer_backend(question)
                    answer_validator.validate(result)
                else:
                    context = payload["context"]
                    context_chars = len(json.dumps(context, ensure_ascii=False, separators=(",", ":")))
                    if (
                        len({item["chunk_id"] for item in context}) != len(context)
                        or context_chars > defaults["context_max_chars"]
                    ):
                        self.error(400, "invalid_context", "Контекст должен иметь уникальные ID и укладываться в бюджет.")
                        return
                    result = {"output": generator.generate_from_items(question, context)}
            except BackendError as exc:
                self.error(BACKEND_STATUS[exc.code], exc.code, str(exc))
                return
            except ValidationError:
                self.error(500, "invalid_backend_response", "Ответ сервиса не соответствует контракту.")
                return

            self.send_json(200, {**result, "mode": mode, "elapsed_ms": round((perf_counter() - start) * 1000)})

    return HTTPServer(("127.0.0.1", port), Handler)


def add_arguments(parser):
    parser.add_argument("--mode", choices=("fixture", "ollama"), default="fixture")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--contracts", type=Path, default=default_directory())
    parser.add_argument("--fixture-retrieval", action="store_true", help="Run Ollama with the synthetic corpus")
    parser.add_argument("--rag", action="store_true", help="Подключить индекс У2 из KB_INDEX_PATH")
    parser.add_argument("--index", type=Path, help="Подключить указанный индекс У2")


def execute(parser, args):
    try:
        server = create_server(
            args.contracts, mode=args.mode, port=args.port, fixture_retrieval=args.fixture_retrieval,
            use_index=args.rag, index=args.index,
        )
    except (OSError, ValueError, IndexUnavailable) as exc:
        parser.error(str(exc))
    with server:
        print(f"MagtuAI: http://127.0.0.1:{server.server_port} ({args.mode})", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    execute(parser, parser.parse_args())


if __name__ == "__main__":
    main()
