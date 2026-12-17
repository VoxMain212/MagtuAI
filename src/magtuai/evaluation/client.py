"""Small replaceable HTTP adapter for the public MagtuAI API."""

import http.client
import json
import math
from time import perf_counter
from urllib.parse import urlsplit

from ._io import parse


class RequestFailure(Exception):
    def __init__(self, code, message, *, status=None, elapsed_ms=0):
        super().__init__(message)
        self.code, self.status, self.elapsed_ms = code, status, elapsed_ms


class MagtuAIClient:
    def __init__(self, base_url, timeout_seconds):
        url = urlsplit(base_url)
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username
                or url.password or url.path not in {"", "/"} or url.query or url.fragment):
            raise ValueError("base_url must be an HTTP(S) origin without credentials")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        self.connection = (http.client.HTTPSConnection if url.scheme == "https"
                           else http.client.HTTPConnection)
        self.host, self.port, self.timeout = url.hostname, url.port, timeout_seconds

    def request(self, path, payload=None):
        start = perf_counter()
        status = None
        connection = self.connection(self.host, self.port, timeout=self.timeout)
        try:
            body = None if payload is None else json.dumps(
                payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            headers = {"Accept": "application/json"}
            if body is not None:
                headers["Content-Type"] = "application/json; charset=utf-8"
            connection.request("GET" if body is None else "POST", path, body=body, headers=headers)
            response = connection.getresponse()
            status = response.status
            elapsed = lambda: round((perf_counter() - start) * 1000)
            if status != 200:
                raise RequestFailure("http_error", f"HTTP {status}", status=status, elapsed_ms=elapsed())
            raw = response.read(1_048_577)
            if len(raw) > 1_048_576 or response.headers.get_content_type() != "application/json":
                raise ValueError("invalid response size or media type")
            return parse(raw), elapsed()
        except TimeoutError as exc:
            code = "transport_timeout"
            message = "Истёк таймаут HTTP"
            cause = exc
        except (OSError, http.client.HTTPException) as exc:
            code = "transport_error"
            message = f"Сеть: {type(exc).__name__}"
            cause = exc
        except (ValueError, RecursionError) as exc:
            code = "invalid_response"
            message = "Некорректный JSON или тип/размер ответа"
            cause = exc
        finally:
            connection.close()
        raise RequestFailure(code, message, status=status,
                             elapsed_ms=round((perf_counter() - start) * 1000)) from cause

    def health(self):
        return self.request("/healthz")[0]

    def answer(self, question):
        return self.request("/v1/answer", {"question": question})

    def generate(self, payload):
        return self.request("/v1/generate", payload)
