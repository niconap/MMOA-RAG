#!/bin/bash
#SBATCH --job-name=single_node_experiment
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=02:00:00

set -euo pipefail

ROOT="$(cd "$SLURM_SUBMIT_DIR" && git rev-parse --show-toplevel)"
ALIGNED="$ROOT/evaluation/cross_dataset"

DATASET="${1:?Missing dataset}"
MODE="${2:?Missing experiment mode}"
SERVER_PID=""

cleanup() {
    if [ -n "$SERVER_PID" ]; then
        echo "Stopping local Retriever: $SERVER_PID"
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

module load 2023
module load Python/3.11.3-GCCcore-12.3.0

source "${VENV:-$ROOT/.venv-snellius}/bin/activate"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4

export MMOA_RETRIEVAL_CONFIG="$(realpath "${MMOA_RETRIEVAL_CONFIG:-$ALIGNED/retrieval_config.json}")"

cd "$ALIGNED"

python check_resources.py

REPO="$ROOT"
mkdir -p "$ROOT/logs" "$ROOT/results"

PORT=$((20000 + SLURM_JOB_ID % 20000))
RETRIEVER_URL="http://127.0.0.1:$PORT/search"

SERVICE_LOG="$ROOT/logs/local_retriever_${SLURM_JOB_ID}.log"
AUDIT_LOG="$ROOT/logs/local_audit_${SLURM_JOB_ID}.jsonl"

CUDA_VISIBLE_DEVICES="" \
OMP_NUM_THREADS=12 \
OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
MMOA_FAISS_THREADS=12 \
PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" \
python -u "$ALIGNED/aligned_retriever_server.py" \
    --project-root "$REPO" \
    --config "$MMOA_RETRIEVAL_CONFIG" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --audit-log "$AUDIT_LOG" \
    > "$SERVICE_LOG" 2>&1 &

SERVER_PID=$!

READY=0

for i in $(seq 1 240); do
    if curl -fsS --max-time 2 \
        "${RETRIEVER_URL%/search}/health" \
        >/dev/null 2>&1; then
        READY=1
        break
    fi

    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "ERROR: Local Retriever initialization failed."
        tail -n 50 "$SERVICE_LOG"
        exit 1
    fi

    sleep 5
done

if [ "$READY" -ne 1 ]; then
    echo "ERROR: Local Retriever readiness timeout."
    tail -n 50 "$SERVICE_LOG"
    exit 1
fi

echo "CPU Retriever ready."

DATASET_NAME=$(basename "$DATASET" .json)

OUTPUT="${3:-$ROOT/results/batched_${DATASET_NAME}_${SLURM_JOB_ID}}"

RESUME_ARGS=()

if [ -f "$OUTPUT/identity.json" ]; then
    RESUME_ARGS+=(--resume)
    echo "Resuming existing experiment."
fi

echo "Dataset: $DATASET"
echo "Mode: $MODE"
echo "Retriever: $RETRIEVER_URL"
echo "Output: $OUTPUT"

python -u run_aligned_experiment_batched.py \
    --dataset "$DATASET" \
    --output "$OUTPUT" \
    --mode "$MODE" \
    --retriever-url "$RETRIEVER_URL" "${RESUME_ARGS[@]}"

echo "Aligned experiment completed."
