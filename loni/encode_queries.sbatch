#!/usr/bin/env bash
#SBATCH --job-name=evpilot_query
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --array=0-1%1
#SBATCH --output=logs/query_%A_%a.log
#SBATCH --error=logs/query_%A_%a.err
source loni/common.sh
encoders=(e5 mpnet)
encoder="${encoders[${SLURM_ARRAY_TASK_ID:?Submit as an array}]}"
python -m pilot encode --encoder "$encoder" --population query --kind u64
python -m pilot encode --encoder "$encoder" --population query --kind u256
python -m pilot encode --encoder "$encoder" --population query --kind prefix
