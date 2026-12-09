#!/bin/bash
#SBATCH --job-name=2wikimultihopqa_merge
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/merge/2wikimultihopqa_merge_%j.out
#SBATCH --error=logs/merge/2wikimultihopqa_merge_%j.err

set -euo pipefail

cd "${PROJECT:-$SLURM_SUBMIT_DIR}"

module load 2023
module load Python/3.11.3-GCCcore-12.3.0

source "${AUTHOR_VENV:-$PWD/.venv-mmoa}/bin/activate"

export PYTHONPATH="$PWD/LLaMA-Factory/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false

test -s outputs/author_mmoa/2wikimultihopqa/sft_full/adapter_model.safetensors

echo "Merging AmbigQA SFT adapter"
echo "Started: $(date)"

llamafactory-cli export \
  reproduction/author_3b/configs/2wikimultihopqa/merge.yaml

echo "AmbigQA merge completed"
echo "Finished: $(date)"
