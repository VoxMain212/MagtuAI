#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
python=.venv/bin/python
if [[ ! -x "$python" ]]; then python=python3; fi
if ! "$python" -c 'import jsonschema' 2>/dev/null; then
    echo "Установите зависимости из корня проекта:" >&2
    echo "python3 -m venv .venv && .venv/bin/python -m pip install 'jsonschema>=4.22,<5'" >&2
    exit 1
fi
export ANSWER_TIMEOUT_SECONDS="${ANSWER_TIMEOUT_SECONDS:-180}"
export PYTHONPATH=src
exec "$python" -u scripts/prompt_check.py "$@"
