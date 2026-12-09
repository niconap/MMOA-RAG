#!/bin/bash
#SBATCH --job-name=ambigqa_retrieval
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/retrieval/ambigqa_retrieval_%j.out
#SBATCH --error=logs/retrieval/ambigqa_retrieval_%j.err

set -euo pipefail

cd "${PROJECT:-$SLURM_SUBMIT_DIR}"

module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source "${AUTHOR_VENV:-$PWD/.venv-mmoa}/bin/activate"

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MMOA_FAISS_THREADS=16
export TOKENIZERS_PARALLELISM=false

MODE="${MMOA_MODE:-original}"
MAX_NEW="${MMOA_MAX_NEW:-0}"

echo "Dataset: ambigqa"
echo "Mode: $MODE"
echo "Maximum new questions: $MAX_NEW"
echo "Started: $(date)"

python -u retrieval/preparation/prepare_ambigqa_retrieval_ram.py \
  --dataset ambigqa \
  --mode "$MODE" \
  --max-new "$MAX_NEW" \
  --project-root "$PWD" \
  --output-root "${MMOA_DATA_ROOT:-$PWD/data/prepared}" &

CHILD_PID=$!

trap 'kill -TERM "$CHILD_PID" 2>/dev/null || true' TERM INT

wait "$CHILD_PID"

echo "Finished: $(date)"
