#!/usr/bin/env bash
#SBATCH --job-name=evctrl_evaldiag
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --array=0-1%1
#SBATCH --output=logs/controls_fresh_%A_%a.log
#SBATCH --error=logs/controls_fresh_%A_%a.err
source loni/followup_common.sh
encoders=(mpnet e5)
encoder="${encoders[${SLURM_ARRAY_TASK_ID:?Submit as an array}]}"
# Same observed documents, post hoc. Both query reports must already be complete.
python -m controlcheck fresh --encoder "$encoder"
