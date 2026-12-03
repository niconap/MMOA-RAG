#!/usr/bin/env bash
#SBATCH --job-name=hotpotqa-authors-eval
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=20:00:00
#SBATCH --output=/gpfs/home3/scur0926/mmoa-rag/MMOA-RAG/MMOA-RAG/logs/eval/hotpotqa_eval_%j.out
#SBATCH --error=/gpfs/home3/scur0926/mmoa-rag/MMOA-RAG/MMOA-RAG/logs/eval/hotpotqa_eval_%j.err
set -euo pipefail
PROJECT=/gpfs/home3/scur0926/mmoa-rag/MMOA-RAG/MMOA-RAG
cd "$PROJECT"
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source .venv-mmoa/bin/activate
export PYTHONPATH="$PROJECT:$PROJECT/LLaMA-Factory/src${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export MMOA_EVAL_DATA="$PROJECT/data/hotpotqa/eval.json"
PPO="$PROJECT/outputs/author_mmoa/hotpotqa/ppo_full_resumable/checkpoint-698"
SFT="$PROJECT/outputs/author_mmoa/hotpotqa/sft_merged"
EVAL="$PROJECT/scripts/hotpotqa_evaluate.py"
OUT="$PROJECT/outputs/author_mmoa/hotpotqa/evaluation"
for f in "$EVAL" "$MMOA_EVAL_DATA" "$SFT/config.json" \
  "$PPO/adapter_config.json" "$PPO/adapter_model.safetensors"; do
  test -s "$f" || { echo "Missing or empty: $f" >&2; exit 1; }
done
test -e "$PPO/_MMOA_RESUME_COMPLETE" || { echo "Missing checkpoint completion marker" >&2; exit 1; }
python - <<'PY'
import json,os
with open(os.environ['MMOA_EVAL_DATA'],encoding='utf-8') as f: rows=json.load(f)
assert isinstance(rows,list) and len(rows)==7405, f'Unexpected HotpotQA eval count: {len(rows)}'
assert all(isinstance(r.get('question'),str) and isinstance(r.get('answer'),str) for r in rows)
print('Validated',len(rows),'HotpotQA evaluation questions',flush=True)
PY
CPU_JOB=""
cleanup() {
  status=$?
  trap - EXIT INT TERM
  if [[ -n "$CPU_JOB" ]]; then
    echo "Cancelling CPU retriever: $CPU_JOB"
    scancel "$CPU_JOB" 2>/dev/null || true
  fi
  echo "HotpotQA evaluator exited with status $status"
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'Eval job: %s\nPPO: %s\n' "$SLURM_JOB_ID" "$PPO"
CPU_JOB=$(sbatch --parsable --time=20:00:00 scripts/ppo_retriever.sbatch)
CPU_JOB=${CPU_JOB%%;*}
[[ "$CPU_JOB" =~ ^[0-9]+$ ]] || { echo "Invalid CPU job ID: $CPU_JOB" >&2; exit 1; }
echo "CPU retriever job: $CPU_JOB"
echo "$CPU_JOB" > "$PROJECT/logs/eval/hotpotqa_eval_${SLURM_JOB_ID}.retriever_jobid"
URL_FILE="$PROJECT/logs/ppo/retriever_${CPU_JOB}.url"
ready=0
for _ in $(seq 1 60); do
  if [[ -s "$URL_FILE" ]]; then
    MMOA_RETRIEVER_URL_TEMPLATE=$(tr -d '\r\n' < "$URL_FILE")
    health_url="${MMOA_RETRIEVER_URL_TEMPLATE%/search}/health"
    if curl -fsS --connect-timeout 3 --max-time 10 "$health_url" >/dev/null 2>&1; then
      export MMOA_RETRIEVER_URL_TEMPLATE
      ready=1
      break
    fi
  fi
  state=$(squeue -h -j "$CPU_JOB" -o %T | head -n 1 || true)
  [[ -n "$state" ]] || { echo 'CPU retriever disappeared before ready' >&2; exit 1; }
  sleep 15
done
[[ "$ready" -eq 1 ]] || { echo 'CPU retriever not ready within 15 minutes' >&2; exit 1; }
echo "Retriever ready: $MMOA_RETRIEVER_URL_TEMPLATE"
python author_alignment_3b_paper/scripts/probe_retriever.py \
  --url "$MMOA_RETRIEVER_URL_TEMPLATE" \
  --question 'What is the capital of France?'
mkdir -p "$OUT"
cd "$OUT"
echo 'Starting full 7,405-question HotpotQA evaluation'
python -u "$EVAL"
echo 'HotpotQA evaluation completed successfully'