#!/bin/bash
#SBATCH --job-name=mmoa_ambigqa_ppo
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/ppo/ambigqa_ppo_resume_full_%j.out
#SBATCH --error=logs/ppo/ambigqa_ppo_resume_full_%j.err

set -euo pipefail

while (( $# )); do
    case "$1" in
        --help|-h)
            cat <<'USAGE'
Usage: sbatch [Slurm options] reproduction/author_3b/jobs/ambigqa_ppo_resume_full.sbatch [job options]
  --data-root PATH       Prepared data directory containing ambigqa/
  --reward MODE          f1, f2, em, or evidence_gain
  --output-dir PATH      Output directory for this PPO arm
  --stop-after-step N    Pause after completing positive rollout step N
USAGE
            exit 0
            ;;
        --data-root|--reward|--output-dir|--stop-after-step)
            if (( $# < 2 )) || [[ -z "$2" || "$2" == --* ]]; then
                printf 'Missing value for %s\n' "$1" >&2
                exit 2
            fi
            case "$1" in
                --data-root)
                    export MMOA_DATA_ROOT="$2"
                    export MMOA_ANSWERS_PATH="$2/ambigqa/train_top_k_docs.jsonl"
                    ;;
                --reward) export MMOA_SHARED_REWARD="$2" ;;
                --output-dir) export MMOA_PPO_OUTPUT_DIR="$2" ;;
                --stop-after-step)
                    if [[ ! "$2" =~ ^[1-9][0-9]*$ ]]; then
                        echo "--stop-after-step requires a positive integer." >&2
                        exit 2
                    fi
                    export MMOA_PPO_STOP_AFTER_STEP="$2"
                    ;;
            esac
            shift 2
            ;;
        *)
            printf 'Unknown job option: %s\n' "$1" >&2
            exit 2
            ;;
    esac
done

PROJECT="${PROJECT:-$SLURM_SUBMIT_DIR}"

cd "$PROJECT"

module load 2023
module load Python/3.11.3-GCCcore-12.3.0

source "${AUTHOR_VENV:-$PWD/.venv-mmoa}/bin/activate"

export PYTHONPATH="$PWD/LLaMA-Factory/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

unset WANDB_DISABLED || true

# PPO runtime configuration
source reproduction/author_3b/configs/ambigqa/runtime.env

export MMOA_SHARED_REWARD="${MMOA_SHARED_REWARD:-f1}"
case "$MMOA_SHARED_REWARD" in
    f1|f2|em|evidence_gain) ;;
    *) echo "MMOA_SHARED_REWARD must be f1, f2, em, or evidence_gain." >&2; exit 2 ;;
esac
test -s "$MMOA_ANSWERS_PATH" || { echo "Missing gold answers: $MMOA_ANSWERS_PATH" >&2; exit 1; }
test -s LLaMA-Factory/data/dataset_info.json || {
    echo "Missing LLaMA-Factory dataset registry. Register the prepared AmbigQA data first." >&2
    exit 1
}
printf 'Shared answer reward: %s\n' "$MMOA_SHARED_REWARD"

CPU_JOB=""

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

    if [[ -n "$CPU_JOB" ]]; then
        echo "Cancelling CPU retriever job $CPU_JOB"

        scancel "$CPU_JOB" 2>/dev/null || true
    fi

    echo "Finished: $(date)"

    exit "$status"
}

trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

echo "===================================="
echo "MMOA-RAG AMBIGQA RESUMABLE PPO TRAINING"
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
echo "=== SUBMITTING CPU RETRIEVER ==="

CPU_JOB=$(sbatch --parsable --export=ALL --time=12:00:00 reproduction/author_3b/jobs/ppo_retriever.sbatch)
CPU_JOB=${CPU_JOB%%;*}

echo "CPU retriever job: $CPU_JOB"

# Persist CPU job ID in case manual cleanup is needed.
echo "$CPU_JOB" > "logs/ppo/ambigqa_ppo_resume_full_${SLURM_JOB_ID}.retriever_jobid"

URL_FILE="$PROJECT/logs/ppo/retriever_${CPU_JOB}.url"

# --------------------------------------------------
# Wait for retriever
# --------------------------------------------------

echo
echo "=== WAITING FOR RETRIEVER ==="

# Maximum GPU waiting time: 15 minutes.
WAIT_MAX_SECONDS=${WAIT_MAX_SECONDS:-900}

START_WAIT=$SECONDS
LAST_REPORT=0
READY=0

while (( SECONDS - START_WAIT < WAIT_MAX_SECONDS )); do

    ELAPSED=$((SECONDS - START_WAIT))

    if [[ -s "$URL_FILE" ]]; then

        RETRIEVER_URL=$(tr -d '\r\n' < "$URL_FILE")

        HEALTH_URL="${RETRIEVER_URL%/search}/health"

        if curl -fsS \
            --connect-timeout 3 \
            --max-time 5 \
            "$HEALTH_URL" >/dev/null 2>&1; then

            READY=1
            break
        fi
    fi

    STATE=$(squeue -h -j "$CPU_JOB" -o "%T" | head -n 1 || true)

    if [[ -z "$STATE" ]]; then
        echo "ERROR: CPU retriever job disappeared before becoming ready."
        exit 1
    fi

    if (( ELAPSED - LAST_REPORT >= 60 )); then
        echo "Waited ${ELAPSED}s; CPU job $CPU_JOB status: $STATE"
        LAST_REPORT=$ELAPSED
    fi

    sleep 15

done

if [[ "$READY" -ne 1 ]]; then
    echo "ERROR: Retriever not ready within ${WAIT_MAX_SECONDS}s."
    exit 1
fi

# --------------------------------------------------
# Configure online retrieval
# --------------------------------------------------

export MMOA_RETRIEVER_URL_TEMPLATE="$RETRIEVER_URL"

echo
echo "=== RETRIEVER READY ==="

echo "CPU job: $CPU_JOB"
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

path = Path("reproduction/author_3b/configs/ambigqa/ppo_resume_full.yaml")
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
export MMOA_PPO_STOP_EPOCH=$(( $(date +%s) + MMOA_LIMIT_SECONDS - 1200 ))
# Use an immutable per-job copy of YAML; never edit the base configuration.
export MMOA_RESUME_CONFIG="$PWD/logs/ppo/ambigqa_ppo_resume_full_${SLURM_JOB_ID}.yaml"
python - <<'PY_RESUME'
from pathlib import Path
import os,yaml
base=Path('reproduction/author_3b/configs/ambigqa/ppo_resume_full.yaml')
cfg=yaml.safe_load(base.read_text())
metric = os.environ['MMOA_SHARED_REWARD']
if metric != 'f1':
    cfg['output_dir'] = str(Path(cfg['output_dir']).with_name(f'ppo_reward_{metric}'))
if os.environ.get('MMOA_PPO_OUTPUT_DIR'):
    cfg['output_dir'] = os.environ['MMOA_PPO_OUTPUT_DIR']
print(f"Shared reward: {metric}. Output: {cfg['output_dir']}", flush=True)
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

# EXIT trap automatically cancels CPU retriever.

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
