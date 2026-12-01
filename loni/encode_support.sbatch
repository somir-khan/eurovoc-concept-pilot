#!/usr/bin/env bash
#SBATCH --job-name=evpilot_support
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/support_%j.log
#SBATCH --error=logs/support_%j.err
source loni/common.sh
encoder="$(python -c 'from pilot.io import *; print(selection(config(), "r")["primary"]["encoder"])')"
kind="$(python -c 'from pilot.representations import primary; from pilot.io import config; print(primary(config())["kind"])')"
python -m pilot encode --encoder "$encoder" --population support --kind "$kind"
