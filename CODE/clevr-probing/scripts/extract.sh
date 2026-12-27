#!/bin/bash
#SBATCH --job-name=clevr-extract
#SBATCH --account=foundation.models26
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --output=../logs/%x_%j.out

cd ..
mkdir -p logs

module load Python/3.12.3-GCCcore-13.3.0
export HF_HOME="$HOME/.cache/huggingface"
source .venv/bin/activate

usage() {
    cat >&2 <<EOF
usage: sbatch scripts/extract.sbatch <step> [args]

steps:
  smoke                 50 images, all main_models, both resolutions
  low                   15k images, all main_models, low resolution
  high <model>          15k images, one model, high resolution
  dinov2reg             15k images, dinov2reg, low + high
  highall               15k images, all 4 main models, high (sequential)
  norms                 check_token_norms (CPU-only; GPU sits idle)
  text                  recompute SigLIP text_embeds.npz only (fast, no images)
  penultimate [model]   add the penultimate layer to features already extracted (low res)

extra args are forwarded to src.extract / src.check_token_norms
(e.g. --force to re-extract existing features).
EOF
    exit 1
}

case "${1:-}" in
  smoke)
    shift
    python -m src.extract --smoke "$@"
    ;;
  low)
    shift
    python -m src.extract --res low "$@"
    ;;
  high)
    model="${2:-}"
    if [ -z "$model" ]; then usage; fi
    shift 2
    python -m src.extract --models "$model" --res high "$@"
    ;;
  dinov2reg)
    shift
    python -m src.extract --models dinov2reg --res low high "$@"
    ;;
  highall)
    shift
    for m in clip siglip dinov2 randvit; do
      python -m src.extract --models "$m" --res high "$@"
    done
    ;;
  text)
    shift
    python -m src.update_feats --text --models siglip "$@"
    ;;
  penultimate)
    shift
    if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then
      model="$1"; shift
      python -m src.update_feats --penultimate --models "$model" "$@"
    else
      python -m src.update_feats --penultimate "$@"
    fi
    ;;
  norms)
    shift
    python -m src.check_token_norms "$@"
    ;;
  *)
    usage
    ;;
esac