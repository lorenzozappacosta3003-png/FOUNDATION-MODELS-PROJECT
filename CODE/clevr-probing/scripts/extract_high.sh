#!/bin/bash
# Step 2 sul cluster: un job GPU per modello.
#   sbatch scripts/extract.sbatch clip low      (modello, risoluzione: low | high)
# Completare partizione/account secondo la guida del cluster del dipartimento.
#SBATCH --job-name=clevr-extract
#SBATCH --account=foundation.models26
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=../logs/%x_%j_high.out


cd ..
module load Python/3.12.3-GCCcore-13.3.0 
mkdir -p logs
# Cluster Directory
export HF_HOME="$HOME/.cache/huggingface"

source .venv/bin/activate
python -m src.extract --models "$1" --res high --force
