"""Route personal messages to the callback and safely deliver the replies."""

from collections import OrderedDict
from dataclasses import dataclass, replace
from hashlib import sha256
import logging
import re
import time
from typing import Callable, Protocol

from .client import PollSession, VkClient, VkError, poll_timestamp
from .config import VkConfig

LOG = logging.getLogger(__name__)
DONE_LIMIT = 4096
QUESTION_LIMIT = 1500
REPLY_LIMIT = 3500
ASK_TEXT = "Напиши вопрос текстом, пожалуйста. Вложения я пока не читаю."
ASK_SHORTER = "Вопрос слишком длинный. Сократи его до 1500 символов и отправь снова."
UNAVAILABLE = "Не получилось обработать вопрос. Попробуй чуть позже."
URL = re.compile(r"https?://[^\s<>]+", re.IGNORECASE)


class Transport(Protocol):
    def session(self) -> PollSession: ...
    def poll(self, session: PollSession) -> dict: ...
    def send(self, peer_id: int, text: str, random_id: int) -> None: ...


def split_reply(text: str, limit: int = REPLY_LIMIT) -> tuple[str, ...]:
    """Prefer whitespace boundaries, never cutting the middle of a URL."""
    if limit < 1:
        raise ValueError("limit must be positive")
    if len(text) <= limit:
        return (text,)
    links = [(x.start(), x.end()) for x in URL.finditer(text)]
    if any(e - s > limit for s, e in links):
        raise ValueError("a URL does not fit in one VK message")
    pieces = []
    start = 0
    link_i = 0
    while len(text) - start > limit:
        cut = start + limit
        boundary = next((i for i in range(cut, start, -1) if text[i].isspace()), cut)
        while link_i < len(links) and links[link_i][1] <= boundary:
            link_i += 1
        if link_i < len(links):
            lo, hi = links[link_i]
            if lo < boundary < hi:
                boundary = lo if lo > start else hi
        piece = text[start:boundary].strip()
        if piece:
            pieces.append(piece)
        start = boundary
        while start < len(text) and text[start].isspace():
            start += 1
    if last := text[start:].strip():
        pieces.append(last)
    return tuple(pieces)


def stable_id(group: int, peer: int, kind: str, message_id: int, part: int) -> int:
    raw = f"magtuai-vk-v1:{group}:{peer}:{kind}:{message_id}:{part}".encode()
    return (int.from_bytes(sha256(raw).digest()[:4], "big") % 2_147_483_647) + 1


def incoming(group: int, event: object) -> tuple[int, str, int, str] | None:
    if not isinstance(event, dict) or event.get("type") != "message_new":
        return None
    if "group_id" in event and event["group_id"] != group:
        return None
    obj = event.get("object")
    msg = obj.get("message") if isinstance(obj, dict) else None
    if not isinstance(msg, dict) or msg.get("out") or msg.get("is_bot"):
        return None
    peer, sender = msg.get("peer_id"), msg.get("from_id")
    if type(peer) is not int or type(sender) is not int or peer <= 0 or sender != peer:
        return None
    if msg.get("action"):
        return None
    # The dialog-local ID stays the same even if the global id is absent (0).
    for key in ("conversation_message_id", "id"):
        ident = msg.get(key)
        if type(ident) is int and ident > 0:
            question = msg.get("text", "")
            return peer, key, ident, question.strip() if isinstance(question, str) else ""
    return None


@dataclass
class Delivery:
    parts: tuple[str, ...]
    next_part: int = 0
    failed_batches: int = 0


class MessageRouter:
    """Caches unfinished sends; completed event keys retain no reply text."""

    def __init__(self, group_id: int, answer_text: Callable[[str], str], transport: Transport):
        self._group = group_id
        self._answer = answer_text
        self._transport = transport
        self._done: OrderedDict[tuple[int, str, int], None] = OrderedDict()
        self._pending: dict[tuple[int, str, int], Delivery] = {}

    def _reply(self, question: str) -> tuple[str, ...]:
        if not question:
            return (ASK_TEXT,)
        if len(question) > QUESTION_LIMIT:
            return (ASK_SHORTER,)
        try:
            reply = self._answer(question)
            if isinstance(reply, str) and reply.strip():
                return split_reply(reply)
        except Exception:
            # The callback may include user text or a credential in its exception.
            LOG.warning("vk callback failed")
            return (UNAVAILABLE,)
        LOG.warning("vk callback returned an empty or invalid reply")
        return (UNAVAILABLE,)

    def event(self, event: object) -> None:
        message = incoming(self._group, event)
        if message is None:
            return
        peer, kind, ident, question = message
        key = peer, kind, ident
        if key in self._done:
            return
        if key not in self._pending:
            self._pending[key] = Delivery(self._reply(question))
        self._deliver(key)

    def _deliver(self, key: tuple[int, str, int]) -> None:
        peer, kind, ident = key
        delivery = self._pending[key]
        while delivery.next_part < len(delivery.parts):
            i = delivery.next_part
            try:
                self._transport.send(peer, delivery.parts[i], stable_id(self._group, peer, kind, ident, i))
            except VkError as e:
                delivery.failed_batches += 1
                LOG.warning("vk send failed code=%s", e.code)
                if e.retryable and delivery.failed_batches < 2:
                    # Retry the same part once next loop with the same random_id.
                    return
                break
            delivery.next_part += 1
        self._pending.pop(key)
        self._done[key] = None
        if len(self._done) > DONE_LIMIT:
            self._done.popitem(last=False)

    def retry_pending(self) -> None:
        for key in tuple(self._pending):
            self._deliver(key)


def _run(config: VkConfig, answer_text: Callable[[str], str], transport: Transport,
         sleep: Callable[[float], None] = time.sleep) -> None:
    router = MessageRouter(config.group_id, answer_text, transport)
    session = None
    recovery = 1.0
    while True:
        router.retry_pending()
        try:
            if session is None:
                session = transport.session()
            response = transport.poll(session)
            failed = response.get("failed")
            if failed == 1:
                session = replace(session, ts=poll_timestamp(response.get("ts")))
            elif failed in (2, 3):
                refreshed = transport.session()
                session = replace(refreshed, ts=session.ts) if failed == 2 else refreshed
                sleep(1)
            elif failed is not None:
                raise VkError("long_poll", "unsupported_protocol")
            else:
                ts = poll_timestamp(response.get("ts"))
                updates = response.get("updates")
                if not isinstance(updates, list):
                    raise VkError("long_poll", "invalid_updates", retryable=True)
                for event in updates:
                    router.event(event)
                session = replace(session, ts=ts)
            recovery = 1.0
        except VkError as e:
            if not e.retryable:
                raise
            LOG.warning("vk polling failed stage=%s code=%s", e.stage, e.code)
            # Retain the last cursor on transient failures to avoid dropping pending updates.
            sleep(recovery)
            recovery = min(recovery * 2, 30.0)


def run_vk(config: VkConfig, answer_text: Callable[[str], str]) -> None:
    """Run Bots Long Poll until the operator interrupts it."""
    try:
        _run(config, answer_text, VkClient(config))
    except KeyboardInterrupt:
        return
