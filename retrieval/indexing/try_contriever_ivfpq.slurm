#!/bin/bash
#SBATCH --job-name=contriever-ivfpq
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=contriever-ivfpq-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"

if [[ $# -ne 2 ]]; then
    echo "Usage: sbatch retrieval/indexing/try_contriever_ivfpq.slurm OUTPUT_DIR SAVED_QUERIES_JSON" >&2
    exit 2
fi

output="$1"
queries="$2"
retriever_model="${CONTRIEVER_MODEL:-facebook/contriever}"
flat_dir="${FLAT_DIR:-data/wikipedia/contriever_shards}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

if [[ ! -s "$queries" ]]; then
    echo "Saved queries missing or empty: $queries" >&2
    exit 1
fi
if [[ -n "${PYTHON:-}" ]]; then
    python_bin="$PYTHON"
else
    venv="/scratch-shared/${USER:-$(id -un)}/contriever-venv"
    if [[ ! -r "$venv/bin/activate" || ! -x "$venv/bin/python" ]]; then
        echo "Contriever environment missing at $venv. Create it there or set PYTHON to its Python executable." >&2
        exit 1
    fi
    source "$venv/bin/activate"
    python_bin="$venv/bin/python"
fi
printf 'Using Python: %s\n' "$python_bin"
"$python_bin" -c 'import sys, faiss, torch; from transformers import AutoConfig, AutoTokenizer; AutoConfig.from_pretrained(sys.argv[1], local_files_only=True); AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True)' "$retriever_model"

if [[ ! -e "$output" ]]; then
    "$python_bin" -u -m retrieval.indexing.contriever_ivfpq --flat-dir "$flat_dir" build --output "$output"
fi
"$python_bin" -u -m retrieval.indexing.contriever_ivfpq --flat-dir "$flat_dir" compare \
    --ivfpq-dir "$output" --queries "$queries" --model "$retriever_model" \
    --output "${output%/}/comparison-${SLURM_JOB_ID:-local}.json"
