#!/usr/bin/env bash
# CPU dependencies only, in this separate checkout's environment.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -c 'import sys; assert (3,11) <= sys.version_info[:2] <= (3,12)'
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
mkdir -p logs
python -m pip freeze > logs/mechanism_environment.lock.txt
python -m mechanism status
