#!/bin/bash

# step 2: 50 immagini, tutti i modelli, 2 risoluzioni

#SBATCH --job-name=celvr-labels
#SBATCH --account=foundation.models26
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --output=../logs/%x-%j.out


cd ..
export HF_HOME="$HOME/.cache/huggingface"

module load Python/3.12.3-GCCcore-13.3.0 
source .venv/bin/activate
python -m src.extract --smoke
