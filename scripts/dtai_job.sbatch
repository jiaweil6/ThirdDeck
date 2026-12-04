#!/bin/bash
# Same as delta_job.sbatch, on a DeltaAI GH200 (96 GB). Submit from the repo root on a DeltaAI login node with
# your env active (the job inherits it):
#   sbatch -p test --time=00:30:00 scripts/dtai_job.sbatch scripts/train_lora_masked.py --save_dir outputs/lora/smoke --steps 20
#   sbatch scripts/dtai_job.sbatch scripts/train_lora_masked.py --save_dir outputs/lora/run1 --steps 2000 --batch_size 4
# Output goes to outputs/slurm-<job id>.out. Check with `squeue -u $USER`, cancel with `scancel <job id>`.
#
#SBATCH --account=<your-account>
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --output=outputs/slurm-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
# the SA3 weights are gated and the token lives in the default cache, not in HF_HOME
if [ -z "${HF_TOKEN:-}" ] && [ -f ~/.cache/huggingface/token ]; then export HF_TOKEN=$(cat ~/.cache/huggingface/token); fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u "$@"
