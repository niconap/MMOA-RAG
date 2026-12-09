#!/bin/bash
#SBATCH --job-name=contriever-index-test
#SBATCH --partition=gpu_a100
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=contriever-index-test-%j.out
#SBATCH --error=contriever-index-test-%j.err

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO_ROOT"

PASSAGES="$REPO_ROOT/data/psgs_w100.tsv"
OUTPUT="$REPO_ROOT/data/wikipedia.test.contriever"

if [[ ! -f "$PASSAGES" || ! -r "$PASSAGES" ]]; then
    echo "Passage file is missing or unreadable: $PASSAGES" >&2
    echo "host=$(hostname) pwd=$PWD" >&2
    ls -ld "$REPO_ROOT/data" "$PASSAGES" >&2 || true
    exit 1
fi

echo "host=$(hostname) repo=$REPO_ROOT"
stat -c 'passages=%n size=%s mode=%a' "$PASSAGES"

if [[ -x .venv/bin/python ]]; then
    PYTHON=.venv/bin/python
else
    PYTHON="$(command -v python || true)"
fi

if [[ -z "$PYTHON" ]]; then
    echo "Python was not found. Activate an environment with the project dependencies." >&2
    exit 1
fi

export TOKENIZERS_PARALLELISM=false

"$PYTHON" -m retrieval.indexing.build_contriever_index \
    --passages "$PASSAGES" \
    --output "$OUTPUT" \
    --model "${CONTRIEVER_MODEL:-facebook/contriever}" \
    --batch-size 256 \
    --max-passages 10000 \
    --device cuda