#!/usr/bin/env bash
#SBATCH --job-name=ambigqa-evidence-gain
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=logs/ambigqa-evidence-gain-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load 2023 Python/3.11.3-GCCcore-12.3.0
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD/LLaMA-Factory/src/llamafactory/train/ppo${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
"${VENV:-$PWD/.venv-snellius}/bin/python" -u evaluation/components/replay_evidence_gain.py \
    --output "reports/ambigqa_evidence_gain_${SLURM_JOB_ID}.json" "$@"
