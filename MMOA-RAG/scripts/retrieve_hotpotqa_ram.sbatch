#!/bin/bash
#SBATCH --job-name=mmoa_ram_retrieve
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=/gpfs/scratch1/shared/scur0926/MMOA-RAG-prepared/retrieval_%j.out
#SBATCH --error=/gpfs/scratch1/shared/scur0926/MMOA-RAG-prepared/retrieval_%j.err
set -euo pipefail
cd /home/scur0926/mmoa-rag/MMOA-RAG/MMOA-RAG
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source .venv-mmoa/bin/activate
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MMOA_FAISS_THREADS=16
export TOKENIZERS_PARALLELISM=false
MODE="${MMOA_MODE:-original}"
MAX_NEW="${MMOA_MAX_NEW:-0}"
SCRIPT="$PWD/scripts/prepare_full_retrieval_ram.py"
python -u "$SCRIPT" --mode "$MODE" --max-new "$MAX_NEW" --project-root "$PWD" \
  --output-root /gpfs/scratch1/shared/scur0926/MMOA-RAG-prepared &
CHILD_PID=$!
trap 'kill -TERM "$CHILD_PID" 2>/dev/null || true' TERM
wait "$CHILD_PID"
