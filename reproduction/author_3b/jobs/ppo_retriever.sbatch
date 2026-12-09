#!/bin/bash
#SBATCH --job-name=mmoa_retriever
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=logs/ppo/retriever_%j.out
#SBATCH --error=logs/ppo/retriever_%j.err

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
export PYTHONUNBUFFERED=1

PORT=$((20000 + SLURM_JOB_ID % 20000))
HOST=$(hostname -f)

READY_FILE="$PWD/logs/ppo/retriever_${SLURM_JOB_ID}.url"
SERVICE_LOG="$PWD/logs/ppo/retriever_service_${SLURM_JOB_ID}.log"

rm -f "$READY_FILE"

echo "Initializing RAM retriever on $HOST:$PORT"

python -u \
  reproduction/author_3b/scripts/serve_existing_retriever.py \
  --project-root . \
  --config training/snellius/hotpotqa_3b/config.json \
  --host 0.0.0.0 \
  --port "$PORT" \
  --audit-log "$PWD/logs/ppo/retriever_audit_${SLURM_JOB_ID}.jsonl" \
  > "$SERVICE_LOG" 2>&1 &

SERVER_PID=$!

trap 'kill "$SERVER_PID" 2>/dev/null || true; rm -f "$READY_FILE"' EXIT

for i in $(seq 1 240); do
    if curl -fsS --max-time 2 \
       "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then

        echo "http://$HOST:$PORT/search" > "$READY_FILE"

        echo "RETRIEVER READY"
        echo "Endpoint: $(cat "$READY_FILE")"
        echo "Memory:"
        ps -p "$SERVER_PID" -o pid,rss,etime,stat

        wait "$SERVER_PID"
        exit $?
    fi

    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "Retriever terminated during initialization."
        tail -n 50 "$SERVICE_LOG"
        exit 1
    fi

    sleep 5
done

echo "ERROR: Retriever did not become ready."
tail -n 50 "$SERVICE_LOG"
exit 1
