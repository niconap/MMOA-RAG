#!/bin/bash
#SBATCH --job-name=2wiki_prepare
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/home3/scur0926/mmoa-rag/MMOA-RAG/MMOA-RAG/logs/preparation/2wiki_prepare_%j.out
#SBATCH --error=/gpfs/home3/scur0926/mmoa-rag/MMOA-RAG/MMOA-RAG/logs/preparation/2wiki_prepare_%j.err

set -euo pipefail

cd /home/scur0926/mmoa-rag/MMOA-RAG/MMOA-RAG

module load 2023
module load Python/3.11.3-GCCcore-12.3.0

source .venv-mmoa/bin/activate

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

# Dataset configuration
export MMOA_DATA_ROOT=/gpfs/scratch1/shared/scur0926/MMOA-RAG-prepared
export MMOA_DATASET=2wikimultihopqa

DATASET_DIR="$MMOA_DATA_ROOT/$MMOA_DATASET"

export MMOA_REWRITE_DATA_JSON="$MMOA_DATA_ROOT/hotpotqa/rewrite_pairs_clean.json"
export MMOA_REWRITE_SUBQ_DOCS_JSONL="$MMOA_DATA_ROOT/hotpotqa/rewritten_top_k_docs.jsonl"

echo "========================================"
echo "MMOA-RAG: 2WikiMultihopQA preparation"
echo "Started: $(date)"
echo "========================================"

echo
echo "=== VERIFYING INPUT DATA ==="

for file in \
    "$DATASET_DIR/train_top_k_docs.jsonl" \
    "$MMOA_REWRITE_DATA_JSON" \
    "$MMOA_REWRITE_SUBQ_DOCS_JSONL"
do
    if [[ ! -s "$file" ]]; then
        echo "ERROR: Missing or empty input: $file"
        exit 1
    fi

    echo "FOUND: $file"
done

echo
echo "=== SFT DATA PREPARATION ==="

python -u \
    author_alignment_3b_paper/qr_s_g_sft_data_alpaca.py

echo
echo "=== PPO DATA PREPARATION ==="

python -u \
    author_alignment_3b_paper/get_ppo_data_alpaca.py

echo
echo "=== VERIFYING OUTPUT FILES ==="

SFT_OUTPUT="$DATASET_DIR/2wikimultihopqa_train_sft_qr_selector_generator_data.json"

PPO_OUTPUT="$DATASET_DIR/2wikimultihopqa_train_ppo_selector_generator_data.json"

test -s "$SFT_OUTPUT"
test -s "$PPO_OUTPUT"

echo
echo "SFT output:"
ls -lh "$SFT_OUTPUT"

echo
echo "PPO output:"
ls -lh "$PPO_OUTPUT"

echo
echo "========================================"
echo "2Wiki DATA PREPARATION COMPLETE"
echo "Finished: $(date)"
echo "========================================"