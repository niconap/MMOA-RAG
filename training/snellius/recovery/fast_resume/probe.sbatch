#!/usr/bin/env bash
#SBATCH --job-name=retrieval-fast-check
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=01:00:00
#SBATCH --output=logs/retrieval-fast-check-%j.out
#SBATCH --error=logs/retrieval-fast-check-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load 2023 Python/3.11.3-GCCcore-12.3.0
export RETRIEVAL_MEMORY_BUDGET_GIB=176
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"${VENV:-$PWD/.venv-snellius}/bin/python" -u training/snellius/recovery/fast_resume/probe.py
