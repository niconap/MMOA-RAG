#!/bin/bash
#SBATCH --job-name=2wiki_sft
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/home3/scur0926/mmoa-rag/MMOA-RAG/MMOA-RAG/logs/sft/2wiki_sft_%j.out
#SBATCH --error=/gpfs/home3/scur0926/mmoa-rag/MMOA-RAG/MMOA-RAG/logs/sft/2wiki_sft_%j.err

set -euo pipefail

cd /home/scur0926/mmoa-rag/MMOA-RAG/MMOA-RAG

module load 2023
module load Python/3.11.3-GCCcore-12.3.0

source .venv-mmoa/bin/activate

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
    author_configs/2wikimultihopqa/sft_full.yaml

echo "===================================="
echo "FULL SFT TRAINING COMPLETED"
echo "Finished: $(date)"
echo "===================================="
