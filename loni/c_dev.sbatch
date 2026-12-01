#!/usr/bin/env bash
#SBATCH --job-name=evpilot_c_dev
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/c_dev_%j.log
#SBATCH --error=logs/c_dev_%j.err
source loni/common.sh
# Run after inspecting train-only calibration and support/null diagnostics.
python -m pilot c --population dev
python -m pilot decision
