#!/bin/bash
#SBATCH --job-name=2wiki_ppo_resume_full
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=30:00:00
#SBATCH --output=/gpfs/home3/scur0926/mmoa-rag/MMOA-RAG/MMOA-RAG/logs/ppo/2wiki_ppo_resume_full_%j.out
#SBATCH --error=/gpfs/home3/scur0926/mmoa-rag/MMOA-RAG/MMOA-RAG/logs/ppo/2wiki_ppo_resume_full_%j.err

set -euo pipefail

PROJECT=/gpfs/home3/scur0926/mmoa-rag/MMOA-RAG/MMOA-RAG
cd "$PROJECT"

module load 2023
module load Python/3.11.3-GCCcore-12.3.0
source .venv-mmoa/bin/activate

export PYTHONPATH="$PWD/LLaMA-Factory/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

unset WANDB_DISABLED || true

# Dataset-specific PPO runtime configuration.
source author_configs/2wikimultihopqa/runtime.env

CPU_JOB=""
WATCHDOG_PID=""

# --------------------------------------------------
# Cleanup on normal exit, failure, or termination.
# --------------------------------------------------
cleanup() {
    local status=$?
    trap - EXIT TERM INT

    echo
    echo "===================================="
    echo "PPO JOB EXITING"
    echo "Exit status: $status"
    echo "===================================="

    # Stop the health monitor before stopping its retriever.
    if [[ -n "${WATCHDOG_PID:-}" ]]; then
        kill "$WATCHDOG_PID" 2>/dev/null || true
        wait "$WATCHDOG_PID" 2>/dev/null || true
    fi

    if [[ -n "${CPU_JOB:-}" ]]; then
        echo "Cancelling CPU retriever job $CPU_JOB"
        scancel "$CPU_JOB" 2>/dev/null || true
    fi

    if (( status != 0 )); then
        echo "ERROR: PPO exited with status $status"
        # The GPU allocation would be released on exit anyway.
        # Explicit cancellation was requested for failure cases.
        if [[ -n "${SLURM_JOB_ID:-}" ]]; then
            echo "Cancelling GPU Slurm job $SLURM_JOB_ID"
            scancel "$SLURM_JOB_ID" 2>/dev/null || true
        fi
    else
        echo "PPO batch script exited successfully."
    fi

    echo "Finished: $(date)"
    exit "$status"
}

trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

echo "===================================="
echo "MMOA-RAG 2wikimultihopqa FULL RESUMABLE PPO"
echo "===================================="
echo "GPU job: ${SLURM_JOB_ID:?Submit through sbatch}"
echo "GPU node: $(hostname)"
echo "Started: $(date)"

echo
echo "=== GPU INFORMATION ==="
nvidia-smi -L

# --------------------------------------------------
# Launch CPU retriever only after GPU allocation starts.
# --------------------------------------------------
echo
echo "=== SUBMITTING CPU RETRIEVER ==="
CPU_JOB=$(sbatch --parsable --time=30:00:00 scripts/ppo_retriever.sbatch)
CPU_JOB=${CPU_JOB%%;*}
[[ "$CPU_JOB" =~ ^[0-9]+$ ]] || { echo "Invalid CPU job ID: $CPU_JOB" >&2; exit 1; }
echo "CPU retriever job: $CPU_JOB"
echo "$CPU_JOB" > "logs/ppo/2wiki_ppo_resume_full_${SLURM_JOB_ID}.retriever_jobid"
URL_FILE="$PROJECT/logs/ppo/retriever_${CPU_JOB}.url"

# --------------------------------------------------
# Wait for the retriever and verify it is healthy.
# --------------------------------------------------
echo
echo "=== WAITING FOR RETRIEVER ==="
WAIT_MAX_SECONDS=${WAIT_MAX_SECONDS:-900}
START_WAIT=$SECONDS
LAST_REPORT=0
READY=0

while (( SECONDS - START_WAIT < WAIT_MAX_SECONDS )); do
    ELAPSED=$((SECONDS - START_WAIT))

    if [[ -s "$URL_FILE" ]]; then
        RETRIEVER_URL=$(tr -d '\r\n' < "$URL_FILE")
        HEALTH_URL="${RETRIEVER_URL%/search}/health"
        if curl -fsS --connect-timeout 3 --max-time 10 \
            "$HEALTH_URL" >/dev/null 2>&1; then
            READY=1
            break
        fi
    fi

    STATE=$(squeue -h -j "$CPU_JOB" -o '%T' | head -n 1 || true)
    if [[ -z "$STATE" ]]; then
        echo "ERROR: CPU retriever job disappeared before becoming ready." >&2
        exit 1
    fi

    if (( ELAPSED - LAST_REPORT >= 60 )); then
        echo "Waited ${ELAPSED}s; CPU job $CPU_JOB status: $STATE"
        LAST_REPORT=$ELAPSED
    fi
    sleep 15
done

if [[ "$READY" -ne 1 ]]; then
    echo "ERROR: Retriever not ready within ${WAIT_MAX_SECONDS}s." >&2
    exit 1
fi

export MMOA_RETRIEVER_URL_TEMPLATE="$RETRIEVER_URL"

echo
echo "=== RETRIEVER READY ==="
echo "CPU job: $CPU_JOB"
echo "Endpoint: $MMOA_RETRIEVER_URL_TEMPLATE"
echo "Wait time: $((SECONDS - START_WAIT)) seconds"

echo
echo "=== RETRIEVAL CONNECTION TEST ==="
python author_alignment_3b_paper/scripts/probe_retriever.py \
    --url "$MMOA_RETRIEVER_URL_TEMPLATE" \
    --question "Who developed the theory of relativity?"

echo
echo "=== VERIFYING GOLD ANSWERS ==="
test -s "${MMOA_ANSWERS_PATH:?MMOA_ANSWERS_PATH is not set}"
echo "Gold answers: $MMOA_ANSWERS_PATH"

echo
echo "=== VERIFYING PPO CONFIGURATION ==="
python - <<'PY_CHECK'
import yaml
from pathlib import Path

path = Path('author_configs/2wikimultihopqa/ppo_resume_full.yaml')
config = yaml.safe_load(path.read_text())
model = Path(config['model_name_or_path'])
assert (model / 'config.json').is_file(), model
assert list(model.glob('*.safetensors')), model
assert config['learning_rate'] == 2e-5
assert config['ppo_epochs'] == 2
assert config['ppo_buffer_size'] == 1
assert config['per_device_train_batch_size'] == 2
assert config['gradient_accumulation_steps'] == 16
assert config['dataset'] == '2wikimultihopqa_author_ppo_qr_s_g', config['dataset']
assert '2wikimultihopqa/sft_merged' in str(model), model
assert '2wikimultihopqa/ppo_full_resumable' in config['output_dir'], config['output_dir']
print('Model:', model)
print('Dataset:', config['dataset'])
print('PPO learning rate:', config['learning_rate'])
print('PPO epochs:', config['ppo_epochs'])
print('Maximum steps:', config.get('max_steps'))
print('PASS: PPO configuration verified')
PY_CHECK

# --------------------------------------------------
# Four-GPU distributed launch settings.
# --------------------------------------------------
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export FORCE_TORCHRUN=1
export NNODES=1
export NPROC_PER_NODE=4
export MMOA_RESUMABLE_PPO=1

# --------------------------------------------------
# Stop 20 minutes BEFORE the actual Slurm end time,
# including time spent waiting for the CPU retriever.
# --------------------------------------------------
MMOA_PPO_STOP_EPOCH=$(python - <<'PY_LIMIT'
import datetime
import os
import re
import subprocess
import time

job = os.environ['SLURM_JOB_ID']
s = subprocess.check_output(
    ['scontrol', 'show', 'job', '-o', job], text=True
)

def field(name):
    m = re.search(r'(?:^|\s)' + re.escape(name) + r'=([^\s]+)', s)
    if not m:
        raise RuntimeError(f'Missing Slurm field: {name}')
    return m.group(1)

end = field('EndTime')
if end not in ('Unknown', 'N/A', 'None', 'UNLIMITED'):
    end_epoch = int(time.mktime(datetime.datetime.fromisoformat(end).timetuple()))
else:
    start = field('StartTime')
    limit = field('TimeLimit')
    if start in ('Unknown', 'N/A', 'None') or limit in ('UNLIMITED', 'Partition_Limit'):
        raise RuntimeError(f'Cannot calculate allocation end: StartTime={start} TimeLimit={limit}')
    days = 0
    if '-' in limit:
        d, limit = limit.split('-', 1)
        days = int(d)
    parts = [int(x) for x in limit.split(':')]
    if len(parts) == 2:
        h, minutes = parts
        seconds = 0
    elif len(parts) == 3:
        h, minutes, seconds = parts
    else:
        raise RuntimeError(f'Unsupported TimeLimit: {limit}')
    start_epoch = int(time.mktime(datetime.datetime.fromisoformat(start).timetuple()))
    end_epoch = start_epoch + days * 86400 + h * 3600 + minutes * 60 + seconds

stop_epoch = end_epoch - 1200
if stop_epoch <= time.time() + 60:
    raise RuntimeError('Less than 21 minutes remain in GPU allocation')
print(stop_epoch)
PY_LIMIT
)
export MMOA_PPO_STOP_EPOCH
printf 'PPO safety cutoff: %s\n' "$(date -d "@$MMOA_PPO_STOP_EPOCH")"

# --------------------------------------------------
# Create immutable YAML with latest complete checkpoint.
# --------------------------------------------------
export MMOA_RESUME_CONFIG="$PWD/logs/ppo/2wiki_ppo_resume_full_${SLURM_JOB_ID}.yaml"
python - <<'PY_RESUME'
from pathlib import Path
import os
import yaml

base = Path('author_configs/2wikimultihopqa/ppo_resume_full.yaml')
cfg = yaml.safe_load(base.read_text())
out = Path(cfg['output_dir'])
ready = []
if out.exists():
    for p in out.glob('checkpoint-*'):
        if not p.is_dir() or not (p / '_MMOA_RESUME_COMPLETE').is_file():
            continue
        try:
            step = int(p.name.split('-')[-1])
        except ValueError:
            continue
        ready.append((step, p))

if ready:
    step, src = max(ready, key=lambda pair: pair[0])
    assert step <= cfg['max_steps'], (step, cfg['max_steps'])
    cfg['resume_from_checkpoint'] = str(src.resolve())
    print(f'RESUMING MMOA PPO FROM step {step}: {src}', flush=True)
else:
    if out.exists() and any(out.iterdir()):
        raise RuntimeError('Output is not empty but has no complete resume checkpoint')
    cfg['resume_from_checkpoint'] = None
    print('STARTING MMOA PPO FROM SFT BASELINE', flush=True)

Path(os.environ['MMOA_RESUME_CONFIG']).write_text(
    yaml.safe_dump(cfg, sort_keys=False)
)
PY_RESUME

# --------------------------------------------------
# Monitor CPU retriever DURING training. Repeated
# failures cancel GPU job so it cannot waste allocation.
# --------------------------------------------------
watch_retriever() {
    trap - EXIT TERM INT
    local failures=0
    local state
    local max_failures=${WATCHDOG_MAX_FAILURES:-10}
    while sleep 60; do
        # An intermittent Slurm command failure should not
        # by itself trigger cancellation.
        if ! state=$(squeue -h -j "$CPU_JOB" -o '%T'); then
            echo 'WARNING: Unable to query retriever Slurm status.' >&2
            continue
        fi

        if [[ "$state" == RUNNING ]] && \
            curl -fsS --connect-timeout 3 --max-time 10 \
                "$HEALTH_URL" >/dev/null 2>&1; then
            failures=0
            continue
        fi

        failures=$((failures + 1))
        echo "WARNING: Retriever check failed ($failures/$max_failures), CPU state: ${state:-NOT FOUND}" >&2

        if (( failures >= max_failures )); then
            echo 'ERROR: CPU retriever repeatedly unavailable; cancelling GPU job.' >&2
            scancel "$SLURM_JOB_ID" 2>/dev/null || true
            return 0
        fi
    done
}

watch_retriever &
WATCHDOG_PID=$!
echo "Retriever watchdog started (PID $WATCHDOG_PID)"

# --------------------------------------------------
# PPO training.
# --------------------------------------------------
echo
echo "===================================="
echo "STARTING PPO TRAINING"
echo "===================================="
echo "Started: $(date)"

llamafactory-cli train "$MMOA_RESUME_CONFIG"

echo
echo "===================================="
echo "PPO ALLOCATION FINISHED (CHECK COMPLETION STATUS)"
echo "===================================="
echo "Finished: $(date)"

python - <<'PY_FINAL_STATUS'
import json
import os
from pathlib import Path
import yaml

c = yaml.safe_load(Path(os.environ['MMOA_RESUME_CONFIG']).read_text())
out = Path(c['output_dir'])
f = out / 'trainer_state.json'
assert f.exists(), f'Final trainer_state.json missing: {f}'
state = json.loads(f.read_text())
step = int(state['global_step'])
target = int(c['max_steps'])
print(f'MMOA_PPO_PROGRESS: {step}/{target}', flush=True)
if step >= target:
    print('MMOA_PPO_FULLY_COMPLETED', flush=True)
else:
    print('MMOA_PPO_PAUSED_RESUMABLE -- resubmit same script', flush=True)
PY_FINAL_STATUS