#!/usr/bin/env bash
# Dependency installation only, in this separate checkout's environment.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -c 'import sys; assert (3,11) <= sys.version_info[:2] <= (3,12)'
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e '.[inference]'
python -m unittest discover -s tests -v
mkdir -p logs
python -m pip freeze > logs/e5_environment.lock.txt
python -m e5 status
