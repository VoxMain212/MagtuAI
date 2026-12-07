"""Loopback HTTP API for generation and end-to-end benchmark requests."""

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from time import perf_counter

from jsonschema import Draft202012Validator, FormatChecker, ValidationError

from .ollama import PROMPT_VERSION, BackendError, make_generator

MAX_BODY_BYTES = 32 * 1024
BACKEND_STATUS = {"model_unavailable": 503, "model_timeout": 504, "invalid_output": 502}


def create_server(contract_dir, *, mode, port=8080, answer_backend=None):
    """Build the server. An answer backend accepts a question and returns ApiAnswerDetails."""
    contract_dir = Path(contract_dir)
    manifest = json.loads((contract_dir / "manifest.v1.json").read_text(encoding="utf-8"))
    schema = json.loads((contract_dir / "schema.v1.json").read_text(encoding="utf-8"))
    defaults = manifest["defaults"]
    definitions = schema["$defs"]

    def inline(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return inline(definitions[node["$ref"].rsplit("/", 1)[-1]])
            return {key: inline(value) for key, value in node.items()}
        if isinstance(node, list):
            return [inline(value) for value in node]
        return node

    def validator(name):
        return Draft202012Validator(inline(definitions[name]), format_checker=FormatChecker())

    question_validator = validator("ApiQuestion")
    generate_validator = validator("ApiGenerationRequest")
    answer_validator = validator("ApiAnswerDetails")
    generation_output_validator = validator("GeneratorOutput")
    model = os.environ.get("OLLAMA_MODEL", defaults["model"])
    options = {
        "temperature": defaults["model_temperature"],
        "num_ctx": defaults["model_context_tokens"],
        "num_predict": defaults["model_max_output_tokens"],
        "num_gpu": 0,
    }
    if mode == "fixture":
        fixture = json.loads((contract_dir / "example.v1.json").read_text(encoding="utf-8"))
        observation = fixture["observation"]
        fixture_question = fixture["case"]["question"]

        def fixture_answer(question):
            if question == fixture_question:
                return {key: observation[key] for key in ("answer", "rendered_text", "context")}
            message = "В контрольном примере нет сведений по этому вопросу."
            trace = {"knowledge_digest": fixture["run"]["knowledge_digest"], "hits": [], "context_chunk_ids": [], "error_code": None}
            return {"answer": {"status": "insufficient", "text": message, "citations": [], "trace": trace}, "rendered_text": message, "context": []}

        def generate(question, context):
            answer = observation["answer"]
            evidence = answer["citations"][0]["evidence"]
            provided = {item["chunk_id"]: item["text"] for item in context}
            if question == fixture_question and all(item["quote"] in provided.get(item["chunk_id"], "") for item in evidence):
                return {"status": answer["status"], "text": answer["text"], "evidence": evidence}
            return {"status": "insufficient", "text": "В контрольном примере недостаточно сведений.", "evidence": []}

        answer_backend = fixture_answer
    elif mode == "ollama":
        timeout = float(os.environ.get("ANSWER_TIMEOUT_SECONDS", defaults["answer_timeout_seconds"]))
        if not 0 < timeout <= 600:
            raise ValueError("ANSWER_TIMEOUT_SECONDS must be between 0 and 600")
        generate = make_generator(
            os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
            model, options, timeout, inline(definitions["GeneratorOutput"]), generation_output_validator,
        )
    else:
        raise ValueError(f"Unknown API mode: {mode}")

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
                "mode": mode, "contract_version": manifest["contract_version"],
                "answer_configured": answer_backend is not None,
                "model": model if mode == "ollama" else None,
                "options": options if mode == "ollama" else None,
                "prompt_version": PROMPT_VERSION if mode == "ollama" else None,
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
                    result = {"output": generate(question, context)}
            except BackendError as exc:
                self.error(BACKEND_STATUS[exc.code], exc.code, str(exc))
                return
            except ValidationError:
                self.error(500, "invalid_backend_response", "Ответ сервиса не соответствует контракту.")
                return

            self.send_json(200, {**result, "mode": mode, "elapsed_ms": round((perf_counter() - start) * 1000)})

    return HTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fixture", "ollama"), default="fixture")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--contracts", type=Path, default=Path("contracts"))
    args = parser.parse_args()
    with create_server(args.contracts, mode=args.mode, port=args.port) as server:
        print(f"MagtuAI: http://127.0.0.1:{server.server_port} ({args.mode})", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
