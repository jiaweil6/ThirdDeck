#!/bin/bash
# Runs one of our Python scripts as a batch job on an NCSA Delta A40 (the cheapest GPU, 48 GB).
# Submit from the repo root on a Delta login node, with your env active (the job inherits it):
#   sbatch scripts/delta_job.sbatch scripts/check_cuda.py
#   sbatch scripts/delta_job.sbatch scripts/run_b2.py configs/jamendo_clips.csv --seeds 0 1 2 --out outputs/cuda/jamendo
#   sbatch --time=12:00:00 scripts/delta_job.sbatch scripts/run_stage1.py configs/jamendo_clips.csv --key --out outputs/cuda/jamendo
# scripts/replicate_cuda.sh submits all our experiments this way.
# Flags before the script name override the ones below. Output goes to outputs/slurm-<job id>.out.
# Check with `squeue -u $USER`, cancel with `scancel <job id>`.
#
#SBATCH --account=bjop-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=62G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/slurm-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u "$@"
