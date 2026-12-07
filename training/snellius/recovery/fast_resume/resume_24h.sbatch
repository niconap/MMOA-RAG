#!/usr/bin/env bash
#SBATCH --job-name=mmoa-3b-fast
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=24:00:00
#SBATCH --output=logs/mmoa-3b-fast-%j.out
#SBATCH --error=logs/mmoa-3b-fast-%j.err
set -euo pipefail
export PROJECT="$SLURM_SUBMIT_DIR"
cd "$PROJECT"
export JOB_DEADLINE="$(( $(date +%s) + 24*3600 - 120 ))"
module load 2023 Python/3.11.3-GCCcore-12.3.0
export VENV="${VENV:-$PWD/.venv-snellius}"
export SOURCE_RUN="${SOURCE_RUN:-$PROJECT/outputs/snellius_3b_ram_29548277}"
export RUN_DIR="$PROJECT/outputs/snellius_3b_fast_${SLURM_JOB_ID}"
test -x "$VENV/bin/python"
test -f "$SOURCE_RUN/latest.json"
test -f "$SOURCE_RUN/identity.json"
# Branch into a new run: preserve all original checkpoints and logs.
mkdir "$RUN_DIR"
cp -a "$SOURCE_RUN/." "$RUN_DIR/"
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT="$((20000 + SLURM_JOB_ID % 20000))"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
printf 'Source run: %s\nNew run: %s\n' "$SOURCE_RUN" "$RUN_DIR"
srun --kill-on-bad-exit=1 --cpu-bind=none bash training/snellius/recovery/fast_resume/launch.sh
