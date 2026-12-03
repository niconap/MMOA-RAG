#!/bin/bash
#SBATCH --job-name=mmoa_prepare
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/scratch1/shared/scur0926/MMOA-RAG-prepared/prepare_%j.out
#SBATCH --error=/gpfs/scratch1/shared/scur0926/MMOA-RAG-prepared/prepare_%j.err

set -euo pipefail

cd /home/scur0926/mmoa-rag/MMOA-RAG/MMOA-RAG

module load 2023
module load Python/3.11.3-GCCcore-12.3.0

source .venv-mmoa/bin/activate

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

export MMOA_DATA_ROOT=/gpfs/scratch1/shared/scur0926/MMOA-RAG-prepared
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
  author_alignment_3b_paper/qr_s_g_sft_data_alpaca.py

echo "=== PPO DATA PREPARATION ==="

python -u \
  author_alignment_3b_paper/get_ppo_data_alpaca.py

echo "=== VERIFY OUTPUT FILES ==="

test -s "$MMOA_DATA_ROOT/hotpotqa/hotpotqa_train_sft_qr_selector_generator_data.json"

test -s "$MMOA_DATA_ROOT/hotpotqa/hotpotqa_train_ppo_selector_generator_data.json"

echo "================================="
echo "SFT AND PPO PREPARATION COMPLETE"
echo "================================="
