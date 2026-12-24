#!/bin/bash
# Step 3-5 sul cluster, solo CPU, DOPO il pitch (pitch_done: true).
#   sbatch scripts/probes.sbatch gate | main | ablation
# Alzare eval.probe.n_jobs in config.yaml fino a --cpus-per-task.
#SBATCH --job-name=clevr-probes
#SBATCH --account=foundation.models26
#SBATCH --partition=edu-short
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out

set -e
mkdir -p logs
source .venv/bin/activate
case "$1" in
  gate) python -m src.gate ;;
  main) python -m src.evaluate --stage main ;;
  ablation) python -m src.evaluate --stage ablation ;;
  *) echo "uso: sbatch scripts/probes.sbatch gate|main|ablation"; exit 1 ;;
esac
