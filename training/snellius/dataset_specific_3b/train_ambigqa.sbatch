#!/usr/bin/env bash
#SBATCH --job-name=ambigqa_train
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=10:00:00
#SBATCH --output=logs/ambigqa-dataset-3b-%j.out
#SBATCH --error=logs/ambigqa-dataset-3b-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export JOB_DEADLINE="$(( $(date +%s) + 24*3600 - 120 ))"
module load 2023 Python/3.11.3-GCCcore-12.3.0
: "${DATASET:?Set DATASET=ambigqa or 2wikimultihopqa}"
case "$DATASET" in ambigqa|2wikimultihopqa) ;; *) exit 2;; esac
export VENV="${VENV:-$PWD/.venv-snellius}"
export CONFIG="training/snellius/dataset_specific_3b/${DATASET}.json"
export RUN_DIR="$SLURM_SUBMIT_DIR/outputs/${DATASET}_3b_specific_${SLURM_JOB_ID}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT="$((20000 + SLURM_JOB_ID % 20000))"
"$VENV/bin/python" training/snellius/dataset_specific_3b/prepare.py validate --dataset "$DATASET"
export RESUME_FLAG=0
if [[ -n "${SOURCE_RUN:-}" ]]; then
    test -f "$SOURCE_RUN/identity.json"
    test -f "$SOURCE_RUN/latest.json"
    mkdir "$RUN_DIR"
    cp -a "$SOURCE_RUN/." "$RUN_DIR/"
    export RESUME_FLAG=1
fi
srun --kill-on-bad-exit=1 --cpu-bind=none bash training/snellius/dataset_specific_3b/launch.sh
