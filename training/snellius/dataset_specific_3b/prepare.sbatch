#!/usr/bin/env bash
#SBATCH --job-name=mmoa-sft-data
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/sft-data-%j.out
#SBATCH --error=logs/sft-data-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load 2023 Python/3.11.3-GCCcore-12.3.0
: "${DATASET:?Set DATASET=ambigqa or 2wikimultihopqa}"
PYTHON="${VENV:-$PWD/.venv-snellius}/bin/python"
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
"$PYTHON" -u training/snellius/dataset_specific_3b/prepare.py build --dataset "$DATASET"
"$PYTHON" -u training/snellius/dataset_specific_3b/prepare.py validate --dataset "$DATASET"
