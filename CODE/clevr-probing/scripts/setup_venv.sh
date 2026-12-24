#!/bin/bash
#SBATCH --job-name=set_venv
#SBATCH --account=foundation.models26
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:0
#SBATCH --mem=8G
#SBATCH --output=../logs/%x_%j.out


cd ..
module load Python/3.12.3-GCCcore-13.3.0 
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt