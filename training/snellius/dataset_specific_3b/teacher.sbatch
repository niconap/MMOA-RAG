#!/usr/bin/env bash
#SBATCH --job-name=2wiki-rewrites
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/2wiki-rewrites-%j.out
#SBATCH --error=logs/2wiki-rewrites-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load 2023 Python/3.11.3-GCCcore-12.3.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
"${VENV:-$PWD/.venv-snellius}/bin/python" -u \
  training/snellius/dataset_specific_3b/prepare.py teacher --dataset 2wikimultihopqa
