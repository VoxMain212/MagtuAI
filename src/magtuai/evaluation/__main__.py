"""Shared benchmark commands for standalone and top-level CLI entry points."""

import argparse
import json
from pathlib import Path

from . import run_suite, score_run
from .client import RequestFailure
from .coverage import score_coverage
from .generation import compare_generation, run_generation


def add_arguments(parser):
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "generate"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--suite", required=True, type=Path)
        cmd.add_argument("--metadata", required=True, type=Path)
        cmd.add_argument("--output", required=True, type=Path)
        cmd.add_argument("--base-url", default="http://127.0.0.1:8080")
        cmd.add_argument("--timeout", type=float, default=190)
        if name == "generate":
            cmd.add_argument("--telemetry", type=Path)
    cmd = sub.add_parser("score")
    cmd.add_argument("--run", required=True, type=Path)
    cmd.add_argument("--reviews", required=True, type=Path)
    cmd = sub.add_parser("compare-generation")
    cmd.add_argument("runs", type=Path, nargs="+")
    cmd = sub.add_parser("coverage")
    cmd.add_argument("--checklist", type=Path, required=True)


def execute(parser, args):
    try:
        if args.command in {"run", "generate"}:
            run = run_suite if args.command == "run" else run_generation
            options = {"telemetry_path": args.telemetry} if args.command == "generate" else {}
            run(args.suite, args.output, base_url=args.base_url,
                metadata_path=args.metadata, timeout_seconds=args.timeout, **options)
            return
        if args.command == "score":
            result = score_run(args.run, args.reviews)
        elif args.command == "coverage":
            result = score_coverage(args.checklist)
        else:
            result = compare_generation(args.runs)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    except (OSError, ValueError, RequestFailure) as exc:
        parser.exit(2, f"{exc}\n")


def main():
    parser = argparse.ArgumentParser(description="MagtuAI: инструменты У4")
    add_arguments(parser)
    execute(parser, parser.parse_args())


if __name__ == "__main__":
    main()
