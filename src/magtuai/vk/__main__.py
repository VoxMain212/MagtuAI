"""Autonomous demo: fixture only; no side effects unless --live-fixture is given."""

import argparse
import json
import logging
from pathlib import Path

from ..contracts import default_directory
from .client import PollSession, VkError
from .config import VkConfig
from .runner import MessageRouter, run_vk


class LocalTransport:
    def __init__(self) -> None:
        self.delivered = []

    def session(self) -> PollSession:
        raise AssertionError("offline demo does not use Long Poll")

    def poll(self, session: PollSession) -> dict:
        raise AssertionError("offline demo does not use Long Poll")

    def send(self, peer_id: int, text: str, random_id: int) -> None:
        self.delivered.append(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Транспорт VK на учебном примере MagtuAI")
    parser.add_argument("--fixture", type=Path, default=default_directory() / "example.v1.json")
    parser.add_argument("--live-fixture", action="store_true",
                        help="Подключить реальное тестовое сообщество; ответы остаются синтетическими.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        sample = json.loads(args.fixture.read_text(encoding="utf-8"))
        expected = sample["case"]["question"]
        reply = sample["observation"]["rendered_text"]
        if not isinstance(expected, str) or not isinstance(reply, str) or not reply:
            raise ValueError("invalid fixture")
    except (OSError, KeyError, TypeError, ValueError):
        parser.exit(2, "Не удалось прочитать учебный пример. Запусти из корня репозитория.\n")

    def answer(question: str) -> str:
        if " ".join(question.split()).casefold() == " ".join(expected.split()).casefold():
            return reply
        return "В учебном примере нет сведений для ответа на этот вопрос."

    if args.live_fixture:
        try:
            run_vk(VkConfig.from_env(), answer)
        except (ValueError, VkError) as error:
            parser.exit(2, f"Запуск VK: {error}\n")
        return 0

    return offline_demo(expected, answer)


def offline_demo(expected, answer) -> int:
    transport = LocalTransport()
    router = MessageRouter(1, answer, transport)
    for i, text in enumerate((expected, "Когда откроется кафе на Марсе?", ""), 1):
        event = {"type": "message_new", "group_id": 1,
                 "object": {"message": {"peer_id": 1, "from_id": 1,
                                        "conversation_message_id": i, "text": text}}}
        router.event(event)
        router.event(event)
    if len(transport.delivered) != 3:
        raise RuntimeError("Offline fixture did not deliver exactly one reply per event")
    for i, text in enumerate(transport.delivered, 1):
        print(f"Ответ {i}: {text}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
