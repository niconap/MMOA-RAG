#!/usr/bin/env bash
#SBATCH --job-name=ambigqa-components
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=24G
#SBATCH --time=00:10:00
#SBATCH --output=logs/ambigqa-components-%j.out
#SBATCH --error=logs/ambigqa-components-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load 2023 Python/3.11.3-GCCcore-12.3.0
venv="${VENV:-/scratch-shared/$USER/mmoa-rag-py311}"
threads="$SLURM_CPUS_PER_TASK"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"
srun "$venv/bin/python" -u tools/experiment_ambigqa_components.py --threads "$threads" "$@"
