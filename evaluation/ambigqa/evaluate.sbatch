#!/usr/bin/env bash
#SBATCH --job-name=ambigqa-final-eval
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=02:00:00
#SBATCH --output=logs/ambigqa-final-eval-%j.out
#SBATCH --error=logs/ambigqa-final-eval-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export EVAL_DEADLINE="$(( $(date +%s) + 2*3600 - 300 ))"
module load 2023 Python/3.11.3-GCCcore-12.3.0
export VENV="${VENV:-$PWD/.venv-snellius}"
export SOURCE_RUN="${SOURCE_RUN:-$SLURM_SUBMIT_DIR/outputs/ambigqa_3b_specific_29597603}"
export EVAL_OUTPUT="$SLURM_SUBMIT_DIR/reports/ambigqa_final_2002_${SLURM_JOB_ID}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_PORT="$((20000 + SLURM_JOB_ID % 20000))"
srun --kill-on-bad-exit=1 --cpu-bind=none \
  "$VENV/bin/python" -u -m torch.distributed.run \
  --nnodes=1 --nproc-per-node=4 --node-rank=0 \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" --max-restarts=0 \
  --module evaluation.ambigqa.evaluate \
  --source-run "$SOURCE_RUN" --checkpoint "${CHECKPOINT:-checkpoint_000388}" \
  --output "$EVAL_OUTPUT" --deadline "$EVAL_DEADLINE"
