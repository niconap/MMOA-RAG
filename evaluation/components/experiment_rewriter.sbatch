#!/usr/bin/env bash
#SBATCH --job-name=rewriter
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/rewriter-%j.out
#SBATCH --error=logs/rewriter-%j.err

# Submit from the repository root with sbatch evaluation/components/experiment_rewriter.sbatch.
# An optional first argument is a previous run directory with complete rewrites.
# Set DATASET and PPO_ADAPTER to choose the evaluation data and checkpoint.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
saved_run="${REUSE_REWRITES:-}"
if (( $# )) && [[ "$1" != -- ]]; then
    saved_run="$1"
    shift
fi
if (( $# )) && [[ "$1" != -- ]]; then
    printf 'Usage: sbatch evaluation/components/experiment_rewriter.sbatch [SAVED_REWRITE_RUN] [-- OPTIONS]\n' >&2
    exit 2
fi
if (( $# )); then
    shift
fi
cli_args=("$@")
reuse_args=()
if [[ -n "$saved_run" ]]; then
    if [[ ! -r "$saved_run/identity.json" || ! -d "$saved_run/rewrites" ]]; then
        printf 'Saved rewrite directory is incomplete: %s\n' "$saved_run" >&2
        exit 2
    fi
    reuse_args=(--reuse-rewrites "$saved_run")
elif [[ "${SLURM_JOB_PARTITION:-}" == rome ]]; then
    printf 'The CPU job requires a saved rewrite run directory as a script argument.\n' >&2
    exit 2
fi

module load 2023 Python/3.11.3-GCCcore-12.3.0

venv="${VENV:-$PWD/.venv-snellius}"
dataset="${DATASET:-hotpotqa}"
if [[ "$dataset" != hotpotqa || -n "${MERGED_SFT_MODEL:-}" ]]; then
    : "${PPO_ADAPTER:?Set PPO_ADAPTER to a checkpoint or adapter directory}"
fi
ppo_adapter="${PPO_ADAPTER:-outputs/snellius_3b_fast_29591413/checkpoint_001950/adapter}"
output="${OUTPUT:-outputs/${dataset}_rewriter_${SLURM_JOB_ID}}"
threads="$SLURM_CPUS_PER_TASK"
ivfpq_dir="${IVFPQ_DIR-data/wikipedia/contriever_ivfpq}"
args=()
if [[ -n "$ivfpq_dir" ]]; then
    args+=(--ivfpq-dir "$ivfpq_dir" --nprobe "${NPROBE:-128}")
fi
for variable in QUESTIONS ANNOTATIONS MERGED_SFT_MODEL TRAINING_QUESTIONS MODEL SFT_ADAPTER PILOT DB INDEX_DIR RETRIEVER_MODEL; do
    if [[ -n "${!variable:-}" ]]; then
        option="${variable,,}"
        args+=("--${option//_/-}" "${!variable}")
    fi
done

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"
export PYTHONDONTWRITEBYTECODE=1

if (( ${#cli_args[@]} == 0 )); then
    printf 'Dataset: %s\nPPO checkpoint or adapter: %s\nOutput: %s\n' "$dataset" "$ppo_adapter" "$output"
fi
if [[ -n "$saved_run" ]]; then
    printf 'Saved rewrites: %s\n' "$saved_run"
fi
srun "$venv/bin/python" -u -m evaluation.components.experiment_rewriter \
  --dataset "$dataset" \
  --ppo-adapter "$ppo_adapter" \
  --output "$output" \
  --threads "$threads" \
  "${args[@]}" \
  "${reuse_args[@]}" \
  "${cli_args[@]}"
