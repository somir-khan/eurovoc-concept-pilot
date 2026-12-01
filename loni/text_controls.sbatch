#!/usr/bin/env bash
#SBATCH --job-name=evpilot_text
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/text_%j.log
#SBATCH --error=logs/text_%j.err
source loni/common.sh
python -m pilot encode-text
python -m pilot text-report --population query
python -m pilot text-report --population dev
