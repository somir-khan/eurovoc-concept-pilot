#!/usr/bin/env bash
#SBATCH --job-name=evpilot_ab
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/ab_%j.log
#SBATCH --error=logs/ab_%j.err
source loni/common.sh
python -m pilot r --population dev
python -m pilot a --population dev
python -m pilot b --population dev
