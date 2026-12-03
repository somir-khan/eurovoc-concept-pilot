#!/usr/bin/env bash
#SBATCH --job-name=eve5_evaluate
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/e5_evaluate_%j.log
#SBATCH --error=logs/e5_evaluate_%j.err
source loni/followup_common.sh
# Same documents already evaluated with MPNet: encoder robustness, not fresh confirmation.
python -m e5 evaluate
