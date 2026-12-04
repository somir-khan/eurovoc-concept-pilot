#!/usr/bin/env bash
#SBATCH --job-name=evmech_evaldiag
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --array=0-1%1
#SBATCH --output=logs/mechanism_fresh_%A_%a.log
#SBATCH --error=logs/mechanism_fresh_%A_%a.err
source loni/followup_common.sh
# Post-result diagnostics; both encoders' unchanged query reports must be complete.
encoders=(mpnet e5)
encoder="${encoders[${SLURM_ARRAY_TASK_ID:?Submit as an array}]}"
python -m mechanism fresh --encoder "$encoder"
