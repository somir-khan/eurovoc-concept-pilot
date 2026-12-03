#!/usr/bin/env bash
#SBATCH --job-name=eve5_encode
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/e5_encode_%j.log
#SBATCH --error=logs/e5_encode_%j.err
source loni/followup_common.sh
# Authenticates reuse and encodes missing concepts/query/support/evaluation vectors only.
# No evaluation retrieval scoring or calibration occurs here.
python -m e5 encode
