#!/usr/bin/env bash
#SBATCH --job-name=evpilot_dev
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --array=0-1%1
#SBATCH --output=logs/dev_%A_%a.log
#SBATCH --error=logs/dev_%A_%a.err
source loni/common.sh
encoders=(e5 mpnet)
encoder="${encoders[${SLURM_ARRAY_TASK_ID:?Submit as an array}]}"
# Default to one fresh inference pipeline for all 6,000 dev IDs. No mixed cache.
python -m pilot encode --encoder "$encoder" --population dev --kind u64 --overlap-sample 12
python -m pilot drift --encoder "$encoder"
python -m pilot encode --encoder "$encoder" --population dev --kind u64
# R64 references remain explicit. Only MPNet needs additional primary windows.
if [[ "$encoder" == mpnet ]]; then
  python -m pilot encode --encoder "$encoder" --population dev --kind u256
fi
