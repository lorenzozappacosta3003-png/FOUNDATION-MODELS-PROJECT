#!/bin/bash
# A first job: prints the node and the GPU Slurm gave you, then counts for 20 seconds so you can watch it run.
#
#   sbatch first_job.slurm
#   squeue -u $USER                 # R = running
#   tail -f first_job-<jobid>.log   # the output, live (Ctrl-C stops watching, not the job)
#
#SBATCH --job-name=hello-gpu
#SBATCH --account=foundation.models26
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --output=../logs/first_job-%j.out

cd ..

module load Python/3.12.3-GCCcore-13.3.0 
source .venv/bin/activate

# python -m src.extract --smoke --force
# cp -r work/features_smoke work/features_smoke_v5

# pip install --upgrade pip
# pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 \
#   --index-url https://download.pytorch.org/whl/cu124
# pip install "transformers>=5,<6"
# pip install numpy pandas scikit-learn scipy matplotlib pillow pyyaml tqdm jinja2 huggingface_hub sentencepiece protobuf pytest

# for m in clip siglip dinov2 randvit; do
#   for r in low high; do
#     [ -f work/features/$m/$r/spatial4_L24.npy ] && echo "OK spatial $m/$r" || echo "MISS $m/$r"
#   done
# done

python -c "import transformers; print(transformers.__version__)"