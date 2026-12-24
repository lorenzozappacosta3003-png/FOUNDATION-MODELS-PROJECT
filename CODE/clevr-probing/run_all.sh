#!/usr/bin/env bash
# Pipeline del WORKFLOW (dopo il download dei dati).
# Step 1-2 si possono eseguire prima del pitch (nessun risultato); gate e valutazione SOLO dopo il pitch.

#SBATCH --job-name=clevr-probes
#SBATCH --account=foundation.models26
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --output=logs/%x_%j.out

module load Python/3.12.3-GCCcore-13.3.0 
module load CUDA/12.5.0 
source .venv/bin/activate

# set -e
python -m src.labels                                              # step 1: etichette A e B, fold, filters.log
python -m src.extract --smoke                                     # step 2: 50 immagini, tutti i modelli, 2 risoluzioni
python -m src.extract --res low                                   # step 2: feature principali (+ pixel)
python -m src.extract --res high --models clip siglip dinov2      # step 2: ablazione di risoluzione
python -m src.check_token_norms                                   # step 2: istogrammi + regola degli artefatti
echo "Se la regola degli artefatti scatta: python -m src.extract --models dinov2reg"
echo "Dopo il pitch (task_option, main e soglie committati, pitch_done: true):"
echo "  python -m src.gate && python -m src.evaluate --stage main && python -m src.evaluate --stage ablation && python -m src.report"
