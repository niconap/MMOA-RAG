#!/usr/bin/env bash
#SBATCH --job-name=mmoa-3b-2node
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --time=08:00:00
#SBATCH --output=logs/mmoa-3b-%j.out
#SBATCH --error=logs/mmoa-3b-%j.err
set -euo pipefail
export PROJECT="${PROJECT:-$SLURM_SUBMIT_DIR}"
module load 2023 Python/3.11.3-GCCcore-12.3.0
export VENV="/scratch-shared/scur0937/mmoa-rag-py311"
#export VENV="${VENV:-$PROJECT/.venv-snellius}"
cd "$PROJECT"
test -x "$VENV/bin/python"
export RUN_DIR="${RUN_DIR:-$PROJECT/outputs/snellius_3b_$SLURM_JOB_ID}"
export RESUME_RUN="${RESUME_RUN:-0}"
# Clock starts when the allocation begins, not after imports/model loading.
export JOB_DEADLINE="$(( $(date +%s) + 8*3600 - 120 ))"
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT="$((20000 + SLURM_JOB_ID % 20000))"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Deliberately do not disable InfiniBand or hardcode NIC names.
# One launcher per node sees four GPUs; that launcher starts four GPU workers.
srun --kill-on-bad-exit=1 --cpu-bind=none \
  bash tools/snellius_3b_multinode/launch_node.sh
