#!/bin/bash
# A first job: prints the node and the GPU Slurm gave you, then counts for 20 seconds so you can watch it run.
#
#   sbatch first_job.slurm
#   squeue -u $USER                 # R = running
#   tail -f first_job-<jobid>.log   # the output, live (Ctrl-C stops watching, not the job)
#
#SBATCH --job-name=check_token_norms
#SBATCH --account=foundation.models26
#SBATCH --partition=edu-medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=../logs/%x_%j.out

cd ..

module load Python/3.12.3-GCCcore-13.3.0 
source .venv/bin/activate
python -m src.check_token_norms
