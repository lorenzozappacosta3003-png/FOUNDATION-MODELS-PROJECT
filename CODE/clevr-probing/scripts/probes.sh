#!/bin/bash
# Step 3-5 sul cluster, solo CPU, DOPO il pitch (pitch_done: true).
#   sbatch probes.sh gate | main | ablation
# Alzare eval.probe.n_jobs in config.yaml fino a --cpus-per-task.
#SBATCH --job-name=clevr-probes
#SBATCH --account=foundation.models26
#SBATCH --partition=edu-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:0
#SBATCH --mem=64G
#SBATCH --output=../logs/%x_%j.out

cd ..

module load Python/3.12.3-GCCcore-13.3.0 

source .venv/bin/activate
case "$1" in
  gate) python -m src.gate ;;
  main) python -m src.evaluate --stage main ;;
  ablation) python -m src.evaluate --stage ablation ;;
  *) echo "uso: sbatch scripts/probes.sbatch gate|main|ablation"; exit 1 ;;
esac
