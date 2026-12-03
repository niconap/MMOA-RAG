#!/bin/bash
#SBATCH --job-name=ambigqa_eval
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/gpfs/home3/scur0926/mmoa-rag/MMOA-RAG/MMOA-RAG/logs/eval/ambigqa_eval_%j.out
#SBATCH --error=/gpfs/home3/scur0926/mmoa-rag/MMOA-RAG/MMOA-RAG/logs/eval/ambigqa_eval_%j.err

set -euo pipefail

cd /home/scur0926/mmoa-rag/MMOA-RAG/MMOA-RAG

module load 2023
module load Python/3.11.3-GCCcore-12.3.0

source .venv-mmoa/bin/activate

export PYTHONPATH="$PWD:$PWD/LLaMA-Factory/src${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

export MMOA_EVAL_DATA="$PWD/data/ambigqa/eval.json"

test -s "$MMOA_EVAL_DATA"

CPU_JOB=""

cleanup() {
    status=$?
    trap - EXIT

    if [[ -n "$CPU_JOB" ]]; then
        echo "Cancelling retriever $CPU_JOB"
        scancel "$CPU_JOB" || true
    fi

    exit "$status"
}

trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

echo "=== Starting CPU retriever ==="

CPU_JOB=$(sbatch --parsable --time=06:00:00 scripts/ppo_retriever.sbatch)
CPU_JOB=${CPU_JOB%%;*}

echo "Retriever job: $CPU_JOB"

URL_FILE="$PWD/logs/ppo/retriever_${CPU_JOB}.url"

READY=0

for i in $(seq 1 60); do
    if [[ -s "$URL_FILE" ]]; then
        export MMOA_RETRIEVER_URL_TEMPLATE
        MMOA_RETRIEVER_URL_TEMPLATE=$(tr -d '\r\n' < "$URL_FILE")

        HEALTH_URL="${MMOA_RETRIEVER_URL_TEMPLATE%/search}/health"

        if curl -fsS --max-time 5 "$HEALTH_URL" >/dev/null; then
            READY=1
            break
        fi
    fi

    sleep 15
done

if [[ "$READY" -ne 1 ]]; then
    echo "ERROR: Retriever not ready"
    exit 1
fi

echo "=== Evaluating AmbigQA PPO checkpoint 74 ==="

python -u scripts/evaluate_qr_s_g.py

echo "=== Evaluation completed ==="
