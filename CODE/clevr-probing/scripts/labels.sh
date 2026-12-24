#!/bin/bash

# step 1: etichette A e B, fold, filters.log

#SBATCH --job-name=celvr-labels
#SBATCH --account=foundation.models26
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --output=../logs/%x-%j.out


cd ..

module load Python/3.12.3-GCCcore-13.3.0 
source .venv/bin/activate
python -m src.labels
