#!/usr/bin/env bash
#SBATCH --job-name=evpilot_select_ab
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/select_ab_%j.log
#SBATCH --error=logs/select_ab_%j.err
source loni/common.sh
# Requires an explicitly finalized R choice; does not change its selection rule.
python -m pilot a --population query
python -m pilot b --population query
for size in 100 150 200; do
  python -m pilot cohort-estimate --per-band "$size"
done
