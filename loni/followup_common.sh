#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source .venv/bin/activate
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME="${PILOT_HF_HOME:-$PWD/../pilot-models}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
