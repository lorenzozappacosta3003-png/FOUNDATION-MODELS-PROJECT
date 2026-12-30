#!/bin/bash
# Ablations on the cluster, CPU only, one job per model. If the time limit stops a job, submit again: it continues.
#   sbatch ablation.sh            (from CODE/clevr-probing/scripts)
#SBATCH --job-name=clevr-ablation
#SBATCH --account=foundation.models26
#SBATCH --partition=edu-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:0
#SBATCH --mem=16G
#SBATCH --array=0-4
#SBATCH --output=../logs/%x_%A_%a.out

cd .. || exit 1
module load Python/3.12.3-GCCcore-13.3.0
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONPATH=.

MODELS=(clip siglip dinov2 dinov2reg randvit)
python -u scripts/ablation_parts.py --models "${MODELS[$SLURM_ARRAY_TASK_ID]}"
