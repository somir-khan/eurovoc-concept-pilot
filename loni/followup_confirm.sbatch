#!/usr/bin/env bash
#SBATCH --job-name=evfollow_confirm
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/followup_confirm_%j.log
#SBATCH --error=logs/followup_confirm_%j.err
source loni/followup_common.sh
# Separate submission after preparation, training freeze and fresh encoding succeed.
python -m followup confirm
