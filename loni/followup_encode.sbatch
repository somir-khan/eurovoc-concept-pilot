#!/usr/bin/env bash
#SBATCH --job-name=evfollow_encode
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/followup_encode_%j.log
#SBATCH --error=logs/followup_encode_%j.err
source loni/followup_common.sh
# Fresh text embeddings only: no retrieval outcomes or fresh-driven tuning.
python -m followup encode-fresh
