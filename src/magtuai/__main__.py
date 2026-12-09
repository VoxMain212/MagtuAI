"""Command-line entry point for MagtuAI."""

import argparse
import json
from pathlib import Path

from .contracts import Contracts
from .core import RagService
from .core.fixture import Fixture


def main() -> None:
    parser = argparse.ArgumentParser(description="MagtuAI — локальный помощник студентов МГТУ")
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask", help="Задать вопрос через локальный RAG")
    ask.add_argument("question")
    ask.add_argument("--fixture", action="store_true", help="Использовать синтетический контрольный пример")
    ask.add_argument("--generator", choices=("fixture", "ollama"), default="fixture",
                     help="Выбрать контрольный генератор или локальный Ollama")
    ask.add_argument("--json", action="store_true", help="Показать полный ответ и трассу в JSON")
    args = parser.parse_args()
    if not args.fixture:
        ask.error("Для контрольного запуска укажите --fixture. Реальный индекс ещё не подключён.")

    try:
        contracts = Contracts(Path("contracts"))
        fixture = Fixture(contracts.directory / "example.v1.json")
        generator = fixture
        if args.generator == "ollama":
            from .ollama import OllamaGenerator

            generator = OllamaGenerator(contracts)
        service = RagService(
            fixture, generator, context_max_chars=contracts.defaults["context_max_chars"],
            k=contracts.defaults["retrieval_k"],
        )
        result = service.answer_detailed(args.question)
    except (OSError, ValueError) as exc:
        ask.error(str(exc))
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(result["rendered_text"])
    if result["answer"]["status"] == "unavailable":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
