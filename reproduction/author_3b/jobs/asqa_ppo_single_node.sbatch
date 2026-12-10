#!/bin/bash
#SBATCH --job-name=mmoa_asqa_ppo
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=224G
#SBATCH --time=12:00:00
#SBATCH --output=logs/ppo/asqa_ppo_resume_full_%j.out
#SBATCH --error=logs/ppo/asqa_ppo_resume_full_%j.err

set -euo pipefail

PROJECT="${PROJECT:-$SLURM_SUBMIT_DIR}"

cd "$PROJECT"

module load 2023
module load Python/3.11.3-GCCcore-12.3.0

source "${AUTHOR_VENV:-$PROJECT/.venv-mmoa}/bin/activate"

export PYTHONPATH="$PWD/LLaMA-Factory/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

unset WANDB_DISABLED || true

# PPO runtime configuration
source reproduction/author_3b/configs/asqa/runtime.env

SERVER_PID=""

# --------------------------------------------------
# Automatic cleanup
# --------------------------------------------------

cleanup() {
    status=$?

    trap - EXIT

    echo
    echo "===================================="
    echo "PPO JOB EXITING"
    echo "Exit status: $status"
    echo "===================================="

    if [[ -n "$SERVER_PID" ]]; then
        echo "Stopping local retriever $SERVER_PID"
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi

    echo "Finished: $(date)"

    exit "$status"
}

trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

echo "===================================="
echo "MMOA-RAG ASQA RESUMABLE PPO TRAINING"
echo "===================================="

echo "GPU job: $SLURM_JOB_ID"
echo "GPU node: $(hostname)"
echo "Started: $(date)"

echo
echo "=== GPU INFORMATION ==="

nvidia-smi -L

# --------------------------------------------------
# Submit CPU retriever AFTER GPU allocation
# --------------------------------------------------

echo
echo "=== STARTING LOCAL CPU RETRIEVER ==="

PORT=$((40000 + SLURM_JOB_ID % 20000))
RETRIEVER_URL="http://127.0.0.1:$PORT/search"

SERVICE_LOG="$PROJECT/logs/ppo/local_retriever_${SLURM_JOB_ID}.log"
AUDIT_LOG="$PROJECT/logs/ppo/local_audit_${SLURM_JOB_ID}.jsonl"

CUDA_VISIBLE_DEVICES="" \
OMP_NUM_THREADS=16 \
OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
MMOA_FAISS_THREADS=16 \
PYTHONPATH="$PROJECT" \
"${RETRIEVAL_VENV:-$PROJECT/.venv-mmoa}/bin/python" -u \
    reproduction/author_3b/scripts/serve_existing_retriever.py \
    --project-root . \
    --config "${MMOA_RETRIEVAL_CONFIG:-$PROJECT/evaluation/cross_dataset/retrieval_config.json}" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --audit-log "$AUDIT_LOG" \
    > "$SERVICE_LOG" 2>&1 &

SERVER_PID=$!

START_WAIT=$SECONDS
READY=0

for i in $(seq 1 180); do
    if curl -fsS --max-time 2 \
        "${RETRIEVER_URL%/search}/health" \
        >/dev/null 2>&1; then
        READY=1
        break
    fi

    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "ERROR: Local retriever terminated."
        tail -n 50 "$SERVICE_LOG"
        exit 1
    fi

    sleep 5
done

if [[ "$READY" -ne 1 ]]; then
    echo "ERROR: Local retriever readiness timeout."
    tail -n 50 "$SERVICE_LOG"
    exit 1
fi

export MMOA_RETRIEVER_URL_TEMPLATE="$RETRIEVER_URL"

echo
echo "=== RETRIEVER READY ==="

echo "Local retriever PID: $SERVER_PID"
echo "Endpoint: $MMOA_RETRIEVER_URL_TEMPLATE"
echo "Wait time: $((SECONDS - START_WAIT)) seconds"

echo
echo "=== RETRIEVAL CONNECTION TEST ==="

python reproduction/author_3b/scripts/probe_retriever.py \
    --url "$MMOA_RETRIEVER_URL_TEMPLATE" \
    --question "Who developed the theory of relativity?"

echo
echo "=== VERIFYING GOLD ANSWERS ==="

test -s "$MMOA_ANSWERS_PATH"

echo "Gold answers: $MMOA_ANSWERS_PATH"

echo
echo "=== VERIFYING PPO CONFIGURATION ==="

python - <<'PY'
import yaml
from pathlib import Path

path = Path("reproduction/author_3b/configs/asqa/ppo_resume_full.yaml")
config = yaml.safe_load(path.read_text())

model = Path(config["model_name_or_path"])

assert (model / "config.json").is_file()
assert list(model.glob("*.safetensors"))

assert config["learning_rate"] == 2e-5
assert config["ppo_epochs"] == 2
assert config["ppo_buffer_size"] == 1

print("Model:", model)
print("PPO learning rate:", config["learning_rate"])
print("PPO epochs:", config["ppo_epochs"])
print("Maximum steps:", config.get("max_steps"))
print("PASS: PPO configuration verified")
PY

# --------------------------------------------------
# PPO training
# --------------------------------------------------

echo
echo "===================================="
echo "STARTING PPO TRAINING"
echo "===================================="

echo "Started: $(date)"

export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))

export FORCE_TORCHRUN=1
export NNODES=1
export NPROC_PER_NODE=4
export MMOA_RESUMABLE_PPO=1
# The job is paused with a full checkpoint 20 min before its walltime.
# Convert Slurm's job TimeLimit formats (HH:MM:SS or D-HH:MM:SS).
MMOA_LIMIT_SECONDS=$(python - <<'PY_LIMIT'
import os,re,subprocess
s=subprocess.check_output(['scontrol','show','job','-o',os.environ['SLURM_JOB_ID']],text=True)
m=re.search(r'TimeLimit=([^ ]+)',s)
assert m, 'Cannot read Slurm TimeLimit'
t=m.group(1)
days=0
if '-' in t:
  d,t=t.split('-',1); days=int(d)
p=[int(x) for x in t.split(':')]
if len(p)==2:
  h,mi=p; sec=0
else:
  h,mi,sec=p
print(days*86400+h*3600+mi*60+sec)
PY_LIMIT
)
if (( MMOA_LIMIT_SECONDS < 1800 )); then
    echo 'ERROR: Too-short allocation for safety cutoff' >&2
    exit 1
fi
MMOA_END_TIME=$(squeue -h -j "$SLURM_JOB_ID" -o "%e")
MMOA_END_EPOCH=$(date -d "$MMOA_END_TIME" +%s)
export MMOA_PPO_STOP_EPOCH=$(( MMOA_END_EPOCH - 1200 ))

if (( MMOA_PPO_STOP_EPOCH <= $(date +%s) )); then
    echo "ERROR: Insufficient remaining training time" >&2
    exit 1
fi

echo "PPO safety cutoff: $(date -d "@$MMOA_PPO_STOP_EPOCH")"
# Use an immutable per-job copy of YAML; never edit the base configuration.
export MMOA_RESUME_CONFIG="logs/ppo/asqa_ppo_resume_full_${SLURM_JOB_ID}.yaml"
python - <<'PY_RESUME'
from pathlib import Path
import os,yaml
base=Path('reproduction/author_3b/configs/asqa/ppo_resume_full.yaml')
cfg=yaml.safe_load(base.read_text())
out=Path(cfg['output_dir'])
ready=[]
if out.exists():
    for p in out.glob('checkpoint-*'):
        if not p.is_dir() or not (p/'_MMOA_RESUME_COMPLETE').is_file():
            continue
        try: step=int(p.name.split('-')[-1])
        except ValueError: continue
        ready.append((step,p))
if ready:
    step,src=max(ready,key=lambda pair:pair[0])
    assert step <= cfg['max_steps'],(step,cfg['max_steps'])
    cfg['resume_from_checkpoint']=str(src.resolve())
    print(f'RESUMING MMOA PPO FROM step {step}: {src}',flush=True)
else:
    # Do not silently reset a partially written run.
    if out.exists() and any(out.iterdir()):
        raise RuntimeError('Output is not empty but has no complete resume checkpoint')
    cfg['resume_from_checkpoint']=None
    print('STARTING MMOA PPO FROM SFT BASELINE',flush=True)
Path(os.environ['MMOA_RESUME_CONFIG']).write_text(yaml.safe_dump(cfg,sort_keys=False))
PY_RESUME

llamafactory-cli train "$MMOA_RESUME_CONFIG"

echo
echo "===================================="
echo "PPO ALLOCATION FINISHED (CHECK COMPLETION STATUS)"
echo "===================================="

echo "Finished: $(date)"

# EXIT trap automatically stops local retriever.

python - <<'PY_FINAL_STATUS'
import json, os, yaml
from pathlib import Path
c=yaml.safe_load(Path(os.environ['MMOA_RESUME_CONFIG']).read_text())
out=Path(c['output_dir'])
f=out/'trainer_state.json'
assert f.exists(),f'Final trainer_state.json missing: {f}'
state=json.loads(f.read_text())
step=int(state['global_step'])
target=int(c['max_steps'])
print(f'MMOA_PPO_PROGRESS: {step}/{target}',flush=True)
if step >= target:
    print('MMOA_PPO_FULLY_COMPLETED',flush=True)
else:
    print('MMOA_PPO_PAUSED_RESUMABLE -- resubmit same script',flush=True)
PY_FINAL_STATUS
