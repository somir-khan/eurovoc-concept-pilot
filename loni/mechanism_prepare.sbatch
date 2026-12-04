#!/usr/bin/env bash
#SBATCH --job-name=evmech_prepare
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/mechanism_prepare_%j.log
#SBATCH --error=logs/mechanism_prepare_%j.err
source loni/followup_common.sh
# CPU-only source score/hit authentication and specification freeze.
python -m mechanism prepare
