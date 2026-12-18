"""Minimal VK API client; does not log URLs, response payloads or credentials."""

from dataclasses import dataclass, field
from http.client import HTTPException
import json
import os
import subprocess
import time
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .config import VkConfig

API = "https://api.vk.com/method/"
POLL_WAIT = 25
MAX_JSON_BYTES = 2 * 1024 * 1024
RETRYABLE_CODES = {1, 6, 9, 10, 29}


class VkError(Exception):
    def __init__(self, stage: str, code: int | str, *, retryable: bool = False):
        self.stage, self.code, self.retryable = stage, code, retryable
        super().__init__(f"{stage}: {code}")


@dataclass(frozen=True)
class PollSession:
    server: str = field(repr=False)
    key: str = field(repr=False)
    ts: str


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def request_json(request: Request, timeout: float) -> Any:
    if (os.name == "nt" and request.get_method() == "GET"
        and urlsplit(request.full_url).hostname == "lp.vk.com"):
        return windows_vk_poll(request, timeout)
    with build_opener(NoRedirects()).open(request, timeout=timeout) as response:
        body = response.read(MAX_JSON_BYTES + 1)
    if len(body) > MAX_JSON_BYTES:
        raise ValueError("JSON response too large")
    return json.loads(body)


def windows_vk_poll(request: Request, timeout: float) -> Any:
    """Use Windows' native TLS for the VK endpoint, with verification enabled."""
    url = request.full_url
    parts = urlsplit(url)
    if (parts.scheme != "https" or parts.netloc.lower() != "lp.vk.com"
        or any(c in url for c in ('"', '\\', '\r', '\n'))):
        raise ValueError("invalid VK polling URL")
    curl = os.path.join(os.environ["SystemRoot"], "System32", "curl.exe")
    # The ephemeral Long Poll key stays off the command line and out of logs.
    try:
        result = subprocess.run(
            [curl, "-q", "--config", "-", "--proto", "=https", "--silent",
             "--connect-timeout", "10", "--max-time", str(timeout),
             "--max-filesize", str(MAX_JSON_BYTES), "--write-out", "\n%{http_code}"],
            input=f'url = "{url}"\n'.encode("ascii"), stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, timeout=timeout + 2,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired:
        raise TimeoutError("native VK poll timed out") from None
    if result.returncode:
        raise OSError(result.returncode, "native VK poll failed")
    body, _, status = result.stdout.rpartition(b"\n")
    if not status.isdigit() or len(body) > MAX_JSON_BYTES:
        raise ValueError("invalid native VK response")
    if int(status) != 200:
        raise HTTPError(None, int(status), "native VK poll HTTP error", None, None)
    return json.loads(body)


def poll_timestamp(value: object) -> str:
    if type(value) is int and value >= 0:
        return str(value)
    if isinstance(value, str) and value.isascii() and value.isdigit():
        return value
    raise VkError("long_poll", "invalid_timestamp", retryable=True)


def checked_server(value: object) -> str:
    if isinstance(value, str):
        try:
            url = urlsplit(value)
            host = url.hostname or ""
            if (url.scheme == "https" and url.port in (None, 443)
                and not (url.username or url.password or url.query or url.fragment)
                and (host in {"vk.com", "vk.ru"} or host.endswith((".vk.com", ".vk.ru")))
                and not any(c.isspace() for c in value)):
                return value
        except ValueError:
            pass
    raise VkError("long_poll_server", "invalid_server")


class VkClient:
    def __init__(self, config: VkConfig, *,
                 request: Callable[[Request, float], Any] = request_json,
                 sleep: Callable[[float], None] = time.sleep):
        self._config = config
        self._request = request
        self._sleep = sleep

    def _json(self, req: Request, timeout: float, stage: str) -> dict[str, Any]:
        try:
            result = self._request(req, timeout)
        except HTTPError as e:
            e.close()
            raise VkError(stage, e.code, retryable=e.code == 429 or 500 <= e.code <= 599) from None
        except (HTTPException, OSError) as exc:
            code = "network"
            if stage == "long_poll":
                reason = exc.reason if isinstance(exc, URLError) else exc
                kind = type(reason).__name__ if isinstance(reason, OSError) else "URLError"
                number = getattr(reason, "winerror", None)
                if type(number) is not int:
                    number = getattr(reason, "errno", None)
                host = urlsplit(req.full_url).hostname
                code = f"network/{kind}/{host}"
                if type(number) is int:
                    code += f"/{number}"
            raise VkError(stage, code, retryable=True) from None
        except (ValueError, RecursionError):
            raise VkError(stage, "invalid_json", retryable=True) from None
        if not isinstance(result, dict):
            raise VkError(stage, "invalid_json", retryable=True)
        return result

    def _retry(self, action):
        for attempt in range(3):
            try:
                return action()
            except VkError as e:
                if not e.retryable or attempt == 2:
                    raise
                self._sleep(0.5 * (2 ** attempt))

    def _method(self, method: str, **fields: Any) -> Any:
        req = Request(API + method, data=urlencode({
            **fields, "access_token": self._config.token, "v": self._config.api_version,
        }).encode(), method="POST")

        def call():
            result = self._json(req, 10, method)
            if "error" in result:
                err = result["error"]
                code = err.get("error_code") if isinstance(err, dict) else None
                if type(code) is not int:
                    raise VkError(method, "invalid_error", retryable=True)
                raise VkError(method, code, retryable=code in RETRYABLE_CODES)
            if "response" not in result:
                raise VkError(method, "missing_response", retryable=True)
            return result["response"]
        return self._retry(call)

    def session(self) -> PollSession:
        result = self._method("groups.getLongPollServer", group_id=self._config.group_id)
        if not isinstance(result, dict):
            raise VkError("long_poll_server", "invalid_response", retryable=True)
        key = result.get("key")
        if not isinstance(key, str) or not key:
            raise VkError("long_poll_server", "missing_key", retryable=True)
        return PollSession(checked_server(result.get("server")), key, poll_timestamp(result.get("ts")))

    def poll(self, session: PollSession) -> dict[str, Any]:
        req = Request(checked_server(session.server) + "?" + urlencode({
            "act": "a_check", "key": session.key, "ts": session.ts, "wait": POLL_WAIT,
        }))
        return self._retry(lambda: self._json(req, POLL_WAIT + 10, "long_poll"))

    def send(self, peer_id: int, text: str, random_id: int) -> None:
        self._method("messages.send", peer_id=peer_id, message=text,
                     random_id=random_id, dont_parse_links=1)
