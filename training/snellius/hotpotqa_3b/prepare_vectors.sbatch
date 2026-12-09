#!/usr/bin/env bash
#SBATCH --job-name=mmoa-vectors
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=logs/prepare-vectors-%j.out
#SBATCH --error=logs/prepare-vectors-%j.err
set -euo pipefail
cd "${PROJECT:-$SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=4
"${VENV:-$PWD/.venv-snellius}/bin/python" -u training/snellius/hotpotqa_3b/prepare_vectors.py
"${VENV:-$PWD/.venv-snellius}/bin/python" training/snellius/hotpotqa_3b/preflight.py
