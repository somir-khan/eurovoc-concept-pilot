#!/usr/bin/env bash
#SBATCH --job-name=evpilot_r
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/select_%j.log
#SBATCH --error=logs/select_%j.err
source loni/common.sh
python -m pilot r --population query
# Stop here: inspect training sensitivities, then finalize-r explicitly.
