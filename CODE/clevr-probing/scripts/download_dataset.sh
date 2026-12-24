#!/bin/bash
#SBATCH --job-name=dataset_downlaod
#SBATCH --account=foundation.models26
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:0
#SBATCH --mem=8G
#SBATCH --output=../logs/%x_%j.out


cd ..

wget https://dl.fbaipublicfiles.com/clevr/CLEVR_v1.0.zip
mkdir -p data && unzip CLEVR_v1.0.zip 'CLEVR_v1.0/images/val/*' 'CLEVR_v1.0/scenes/CLEVR_val_scenes.json' -d data/
rm CLEVR_v1.0.zip     # si usa solo il val set (15.000 immagini)
# python -m src.labels  # work/labels.csv, folds.npz, objects.json, object_patches.csv, filters.log
