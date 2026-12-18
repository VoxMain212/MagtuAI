"""Command-line entry point for MagtuAI."""

import argparse
import json
from datetime import date
from pathlib import Path

from .application import build_index, index_path, make_generator, make_service
from .contracts import Contracts, default_directory
from . import api
from .evaluation import __main__ as benchmark
from .types import IndexUnavailable
from .vk import VkConfig, run_vk
from .vk.client import VkError
from .vk.__main__ import offline_demo
from .core.fixture import Fixture


def main() -> None:
    parser = argparse.ArgumentParser(description="MagtuAI — локальный помощник студентов МГТУ")
    commands = parser.add_subparsers(dest="action", required=True)
    api_parser = commands.add_parser("api", help="Запустить HTTP API")
    api.add_arguments(api_parser)
    benchmark_parser = commands.add_parser("benchmark", help="Прогон, сравнение моделей и метрики")
    benchmark.add_arguments(benchmark_parser)
    index = commands.add_parser("index", help="Сборка снимка модулем У2")
    build = index.add_subparsers(required=True).add_parser("build")
    build.add_argument("--index", type=Path)
    build.add_argument("--as-of", type=date.fromisoformat, default=date.today(), metavar="YYYY-MM-DD")
    ask = commands.add_parser("ask", help="Задать вопрос через локальный RAG")
    ask.add_argument("question")
    vk = commands.add_parser("run-vk", help="Запустить адаптер ВКонтакте")
    transport = vk.add_mutually_exclusive_group(required=True)
    transport.add_argument("--offline", action="store_true", help="Локальная проверка без сети VK и ключей")
    transport.add_argument("--live", action="store_true", help="Получать и отправлять сообщения сообщества")
    for command in (ask, vk):
        source = command.add_mutually_exclusive_group()
        source.add_argument("--fixture", action="store_true", help="Использовать синтетический пример")
        source.add_argument("--index", type=Path, help="Путь к индексу У2")
        command.add_argument("--generator", choices=("fixture", "ollama"))
    ask.add_argument("--json", action="store_true", help="Показать полный ответ и трассу в JSON")
    args = parser.parse_args()
    if args.action == "benchmark":
        return benchmark.execute(benchmark_parser, args)
    if args.action == "api":
        return api.execute(api_parser, args)
    try:
        contracts = Contracts(default_directory())
        path = index_path(contracts, args.index)
        if args.action == "index":
            print(build_index(contracts, path, args.as_of))
            return
        if args.action == "run-vk" and args.offline and not args.fixture:
            vk.error("Для локального примера укажите --offline --fixture.")
        mode = args.generator or ("fixture" if args.fixture else "ollama")
        service = make_service(contracts, make_generator(contracts, mode),
                               index=None if args.fixture else path)
        if args.action == "run-vk":
            if args.offline:
                sample = Fixture(contracts.directory / "example.v1.json")
                sample_status = None

                def offline_answer(question: str) -> str:
                    nonlocal sample_status
                    result = service.answer_detailed(question)
                    if question == sample.question:
                        sample_status = result["answer"]["status"]
                    return result["rendered_text"]

                offline_demo(sample.question, offline_answer)
                if sample_status != "answered":
                    vk.exit(1, "Контрольный вопрос не получил ответ по источнику.\n")
                return
            config = VkConfig.from_env()
            if args.fixture:
                def demo_answer(question: str) -> str:
                    return "Учебный пример. Данные вымышлены.\n" + service.answer_text(question)
                return run_vk(config, demo_answer)
            return run_vk(config, service.answer_text)
        result = service.answer_detailed(args.question)
    except (OSError, ValueError, IndexUnavailable, VkError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(result["rendered_text"])
    if result["answer"]["status"] == "unavailable":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
