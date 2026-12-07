#!/usr/bin/env bash
#SBATCH --job-name=retrieval-ram-probe
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=logs/retrieval-ram-%j.out
#SBATCH --error=logs/retrieval-ram-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load 2023 Python/3.11.3-GCCcore-12.3.0
export VENV=/scratch-shared/scur0937/mmoa-rag-py311
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$VENV/bin/python" -u tools/retrieval_ram_probe/probe.py \
  --questions 8 --output "reports/retrieval_ram_${SLURM_JOB_ID}"
