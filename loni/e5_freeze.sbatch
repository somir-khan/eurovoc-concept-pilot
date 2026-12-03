#!/usr/bin/env bash
#SBATCH --job-name=eve5_freeze
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/e5_freeze_%j.log
#SBATCH --error=logs/e5_freeze_%j.err
source loni/followup_common.sh
# Training diagnostics/secondary weights only; shrinkage and beta=0.5 stay fixed.
python -m e5 freeze
