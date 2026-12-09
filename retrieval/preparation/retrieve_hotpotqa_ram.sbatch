#!/bin/bash
#SBATCH --job-name=mmoa_ram_retrieve
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/preparation/retrieval_%j.out
#SBATCH --error=logs/preparation/retrieval_%j.err
set -euo pipefail
cd "${PROJECT:-$SLURM_SUBMIT_DIR}"
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source "${AUTHOR_VENV:-$PWD/.venv-mmoa}/bin/activate"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MMOA_FAISS_THREADS=16
export TOKENIZERS_PARALLELISM=false
MODE="${MMOA_MODE:-original}"
MAX_NEW="${MMOA_MAX_NEW:-0}"
SCRIPT="$PWD/retrieval/preparation/prepare_full_retrieval_ram.py"
python -u "$SCRIPT" --mode "$MODE" --max-new "$MAX_NEW" --project-root "$PWD" \
  --output-root "${MMOA_DATA_ROOT:-$PWD/data/prepared}" &
CHILD_PID=$!
trap 'kill -TERM "$CHILD_PID" 2>/dev/null || true' TERM
wait "$CHILD_PID"
