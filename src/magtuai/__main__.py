"""Command-line entry point for MagtuAI."""

import argparse
import json
from datetime import date
from pathlib import Path

from .application import build_index, index_path, make_generator, make_service
from .contracts import Contracts
from .types import IndexUnavailable


def main() -> None:
    parser = argparse.ArgumentParser(description="MagtuAI — локальный помощник студентов МГТУ")
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="Сборка снимка модулем У2")
    build = index.add_subparsers(required=True).add_parser("build")
    build.add_argument("--index", type=Path)
    build.add_argument("--as-of", type=date.fromisoformat, default=date.today(), metavar="YYYY-MM-DD")
    ask = commands.add_parser("ask", help="Задать вопрос через локальный RAG")
    ask.add_argument("question")
    source = ask.add_mutually_exclusive_group()
    source.add_argument("--fixture", action="store_true", help="Использовать синтетический пример")
    source.add_argument("--index", type=Path, help="Путь к индексу У2")
    ask.add_argument("--generator", choices=("fixture", "ollama"))
    ask.add_argument("--json", action="store_true", help="Показать полный ответ и трассу в JSON")
    args = parser.parse_args()
    try:
        contracts = Contracts(Path("contracts"))
        path = index_path(contracts, args.index)
        if args.command == "index":
            print(build_index(contracts, path, args.as_of))
            return
        mode = args.generator or ("fixture" if args.fixture else "ollama")
        service = make_service(contracts, make_generator(contracts, mode),
                               index=None if args.fixture else path)
        result = service.answer_detailed(args.question)
    except (OSError, ValueError, IndexUnavailable) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(result["rendered_text"])
    if result["answer"]["status"] == "unavailable":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
