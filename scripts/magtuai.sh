#!/usr/bin/env bash
# Run from the checkout so the CLI and API see the same contracts.
set -eu
cd "$(dirname "$0")/.."
python=.venv/bin/python
if [[ ! -x "$python" ]]; then python=python3; fi
export PYTHONPATH=src
if [[ "${1:-}" == api ]]; then
    shift
    exec "$python" -m magtuai.api "$@"
fi
exec "$python" -m magtuai "$@"
