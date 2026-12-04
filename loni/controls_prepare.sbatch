#!/usr/bin/env bash
#SBATCH --job-name=evctrl_prepare
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/controls_prepare_%j.log
#SBATCH --error=logs/controls_prepare_%j.err
source loni/followup_common.sh
python -m controlcheck prepare
