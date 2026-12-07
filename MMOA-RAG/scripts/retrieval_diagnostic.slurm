#!/usr/bin/env bash
#SBATCH --job-name=retrieval-diagnostic
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=logs/retrieval-diagnostic-%j.out
#SBATCH --error=logs/retrieval-diagnostic-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load 2023 Python/3.11.3-GCCcore-12.3.0
export VENV="/scratch-shared/scur0937/mmoa-rag-py311"

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

"$VENV/bin/python" -u - <<'PY'
import faulthandler
import json
import linecache
import sys
import time
from pathlib import Path

# Print the Python stack every minute if an operation stalls.
faulthandler.enable()
faulthandler.dump_traceback_later(60, repeat=True)

root = Path("tools/snellius_3b_multinode").resolve()
sys.path.insert(0, str(root))

from retrieval import Retriever

config = json.loads((root / "config.json").read_text())
started = time.perf_counter()

def trace(frame, event, arg):
    if (
        event == "line"
        and frame.f_code.co_filename == str(root / "retrieval.py")
    ):
        line = linecache.getline(
            frame.f_code.co_filename, frame.f_lineno
        ).strip()
        markers = (
            "faiss.read_index(",
            "AutoTokenizer.from_pretrained(",
            "AutoModel.from_pretrained(",
            "tokens = self.tokenizer(",
            "hidden = self.encoder(",
            "self.index.search(",
            "original = np.asarray(",
            "scores = original @ query",
            "row = self.db.execute(",
        )
        if any(marker in line for marker in markers):
            elapsed = time.perf_counter() - started
            print(f"[{elapsed:.2f}s] START {line}", flush=True)
    return trace

sys.settrace(trace)

print("Initializing retrieval service...", flush=True)
service = Retriever(config, in_memory=False)
print("Retrieval service initialized.", flush=True)

rows = json.loads(Path(config["tuning"]).read_text())
questions = [row["question"] for row in rows[:8]]

result = service.search(questions)

sys.settrace(None)
faulthandler.cancel_dump_traceback_later()

print("\nPASS: retrieval completed", flush=True)
print("New queries:", result["new_queries"])
print("Search seconds:", result["seconds"])
print("Total seconds including initialization:",
      time.perf_counter() - started)
print("Passage counts:",
      [len(result["docs"][q]) for q in questions])
PY
