#!/bin/bash
#SBATCH --job-name=mmoa_prepare
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/preparation/prepare_%j.out
#SBATCH --error=logs/preparation/prepare_%j.err

set -euo pipefail

cd "${PROJECT:-$SLURM_SUBMIT_DIR}"

module load 2023
module load Python/3.11.3-GCCcore-12.3.0

source "${AUTHOR_VENV:-$PWD/.venv-mmoa}/bin/activate"

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

export MMOA_DATA_ROOT="${MMOA_DATA_ROOT:-$PWD/data/prepared}"
export MMOA_DATASET=hotpotqa

export MMOA_REWRITE_DATA_JSON="$MMOA_DATA_ROOT/hotpotqa/rewrite_pairs_clean.json"

export MMOA_REWRITE_SUBQ_DOCS_JSONL="$MMOA_DATA_ROOT/hotpotqa/rewritten_top_k_docs.jsonl"

echo "================================="
echo "Preparing MMOA-RAG HotpotQA data"
echo "================================="

# Verify required inputs
test -s "$MMOA_DATA_ROOT/hotpotqa/train_top_k_docs.jsonl"
test -s "$MMOA_REWRITE_DATA_JSON"
test -s "$MMOA_REWRITE_SUBQ_DOCS_JSONL"

echo "=== SFT DATA PREPARATION ==="

python -u \
  reproduction/author_3b/qr_s_g_sft_data_alpaca.py

echo "=== PPO DATA PREPARATION ==="

python -u \
  reproduction/author_3b/get_ppo_data_alpaca.py

echo "=== VERIFY OUTPUT FILES ==="

test -s "$MMOA_DATA_ROOT/hotpotqa/hotpotqa_train_sft_qr_selector_generator_data.json"

test -s "$MMOA_DATA_ROOT/hotpotqa/hotpotqa_train_ppo_selector_generator_data.json"

echo "================================="
echo "SFT AND PPO PREPARATION COMPLETE"
echo "================================="
