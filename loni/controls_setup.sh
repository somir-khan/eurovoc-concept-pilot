#!/usr/bin/env bash
# Separate CPU environment; no model downloads or scientific execution.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -c 'import sys; assert (3,11) <= sys.version_info[:2] <= (3,12)'
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
mkdir -p logs
python -m pip freeze > logs/controls_environment.lock.txt
python -m controlcheck status
