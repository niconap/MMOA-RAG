#!/bin/bash
#SBATCH --job-name=contriever-index
#SBATCH --partition=gpu_a100
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=48:00:00
#SBATCH --output=contriever-index-%j.out
#SBATCH --error=contriever-index-%j.err

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO_ROOT"

if [[ ! -f data/psgs_w100.tsv ]]; then
    echo "Missing data/psgs_w100.tsv" >&2
    exit 1
fi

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
    --passages data/psgs_w100.tsv \
    --output data/wikipedia.contriever \
    --model "${CONTRIEVER_MODEL:-facebook/contriever}" \
    --batch-size 256 \
    --device cuda