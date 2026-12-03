#!/bin/bash
#SBATCH --job-name=mmoa_merge_sft
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/home3/scur0926/mmoa-rag/MMOA-RAG/MMOA-RAG/logs/merge/merge_%j.out
#SBATCH --error=/gpfs/home3/scur0926/mmoa-rag/MMOA-RAG/MMOA-RAG/logs/merge/merge_%j.err

set -euo pipefail

cd /home/scur0926/mmoa-rag/MMOA-RAG/MMOA-RAG

module load 2023
module load Python/3.11.3-GCCcore-12.3.0

source .venv-mmoa/bin/activate

export PYTHONPATH="$PWD/LLaMA-Factory/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=""
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

echo "=== MERGING SFT MODEL ==="
echo "Started: $(date)"

llamafactory-cli export \
  author_configs/hotpotqa/merge.yaml

echo "=== VERIFYING MERGED MODEL ==="

python - <<'PY'
from pathlib import Path
import yaml
import json

config = yaml.safe_load(
    Path("author_configs/hotpotqa/merge.yaml").read_text()
)

out = Path(config["export_dir"])

assert (out / "config.json").exists()
assert list(out.glob("*.safetensors"))

model_config = json.loads((out / "config.json").read_text())

assert model_config["hidden_size"] == 3072
assert model_config["num_hidden_layers"] == 28

print("PASS: Merged 3B model files exist")
print("Model directory:", out)
print("Model shards:", len(list(out.glob("*.safetensors"))))
PY

echo "=== SFT MERGE COMPLETED ==="
echo "Finished: $(date)"
