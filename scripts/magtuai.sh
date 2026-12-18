#!/usr/bin/env bash
# Run from the checkout so the CLI and API see the same contracts.
set -eu
cd "$(dirname "$0")/.."
python=.venv/bin/python
if [[ ! -x "$python" ]]; then python=python3; fi
export PYTHONPATH=src
exec "$python" -m magtuai "$@"
