#!/usr/bin/env bash
# Run on a LONI login node after activating the site's Python 3.11/3.12 module.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -c 'import sys; assert (3,11) <= sys.version_info[:2] <= (3,12)'
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e '.[inference]'
python -m unittest discover -s tests -v
python -m pilot environment
mkdir -p logs
python -m pip freeze > logs/environment.lock.txt
