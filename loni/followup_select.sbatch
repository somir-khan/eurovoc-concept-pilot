#!/usr/bin/env bash
#SBATCH --job-name=evfollow_select
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/followup_select_%j.log
#SBATCH --error=logs/followup_select_%j.err
source loni/followup_common.sh
# Scores ONLY original selection queries, then freezes comparator, weights and identities.
python -m followup select
