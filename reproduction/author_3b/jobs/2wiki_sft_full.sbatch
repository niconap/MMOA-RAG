#!/bin/bash
#SBATCH --job-name=2wiki_sft
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/sft/2wiki_sft_%j.out
#SBATCH --error=logs/sft/2wiki_sft_%j.err

set -euo pipefail

cd "${PROJECT:-$SLURM_SUBMIT_DIR}"

module load 2023
module load Python/3.11.3-GCCcore-12.3.0

source "${AUTHOR_VENV:-$PWD/.venv-mmoa}/bin/activate"

export PYTHONPATH="$PWD/LLaMA-Factory/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

unset WANDB_DISABLED || true

export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))

echo "===================================="
echo "MMOA-RAG FULL SFT TRAINING"
echo "===================================="

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Started: $(date)"

echo "=== GPUs ==="
nvidia-smi -L

echo "=== Training ==="

FORCE_TORCHRUN=1 \
NNODES=1 \
NPROC_PER_NODE=4 \
llamafactory-cli train \
    reproduction/author_3b/configs/2wikimultihopqa/sft_full.yaml

echo "===================================="
echo "FULL SFT TRAINING COMPLETED"
echo "Finished: $(date)"
echo "===================================="
