#!/usr/bin/env bash
#SBATCH --job-name=evpilot_c_train
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/c_%j.log
#SBATCH --error=logs/c_%j.err
source loni/common.sh
python -m pilot calibrate
python -m pilot c --population query
# Stop for inspection of training diagnostics. Dev C is a separate submission.
