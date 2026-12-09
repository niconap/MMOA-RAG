#!/usr/bin/env bash
#SBATCH --job-name=generator
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/generator-%j.out
#SBATCH --error=logs/generator-%j.err

# Submit from the repository root with a completed rewriter experiment directory.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
if [[ ! -r "${1:-}/per_question.json" || ! -r "${1:-}/identity.json" || ( $# -gt 1 && "${2:-}" != -- ) ]]; then
    printf 'Usage: sbatch evaluation/components/experiment_generator.sbatch COMPLETED_REWRITER_RUN [-- OPTIONS]\n' >&2
    exit 2
fi
rewriter_run="$1"
shift
if (( $# )); then
    shift
fi
cli_args=("$@")

args=()
for variable in DATASET PPO_ADAPTER MERGED_SFT_MODEL TRAINING_QUESTIONS MODEL SFT_ADAPTER PILOT SELECTOR_RUN SELECTOR_VARIANT MAX_NEW_TOKENS; do
    if [[ -n "${!variable:-}" ]]; then
        option="${variable,,}"
        args+=("--${option//_/-}" "${!variable}")
    fi
done

module load 2023 Python/3.11.3-GCCcore-12.3.0
venv="${VENV:-$PWD/.venv-snellius}"
threads="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1

srun "$venv/bin/python" -u -m evaluation.components.experiment_generator \
    --rewriter-run "$rewriter_run" \
    --candidate-variant "${CANDIDATE_VARIANT:-sft}" \
    --output "${OUTPUT:-outputs/generator_${SLURM_JOB_ID}}" \
    "${args[@]}" \
    "${cli_args[@]}"
