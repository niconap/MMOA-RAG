Download 1B model
```bash
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python - <<'PY'
from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="meta-llama/Llama-3.2-1B-Instruct",
    local_dir="models/Llama-3.2-1B-Instruct",
    allow_patterns=["*.json", "*.safetensors", "tokenizer.model"],
)

print("Model downloaded to:", path)
PY
```

train 1b sft adapter
```bash
set -o pipefail

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u tools/hotpotqa_1b/train_hotpotqa_1b.py 2>&1 \
  | tee "logs/hotpotqa_1b_sft2000_$(date +%Y%m%d_%H%M%S).log"
```

```bash
python - <<'PY'
from pathlib import Path
import shutil

source = Path("tools/local_mappo")
destination = Path("tools/local_mappo_1b")

if destination.exists():
    raise SystemExit(
        f"{destination} already exists; stopped without overwriting it."
    )

engine_text = (source / "engine.py").read_text()
train_text = (source / "train.py").read_text()

old_engine = "device='cuda', chunk=16, offload=True"
new_engine = "device='cuda', chunk=16, offload=False"

old_prefix = "'hotpotqa_local_mappo_'"
new_prefix = "'hotpotqa_llama32_1b_mappo_'"

assert engine_text.count(old_engine) == 1, "Unexpected engine.py contents."
assert train_text.count(old_prefix) == 1, "Unexpected train.py contents."

engine_text = engine_text.replace(old_engine, new_engine)
train_text = train_text.replace(old_prefix, new_prefix)

compile(engine_text, "engine.py", "exec")
compile(train_text, "train.py", "exec")

shutil.copytree(
    source,
    destination,
    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
)

(destination / "engine.py").write_text(engine_text)
(destination / "train.py").write_text(train_text)

print("Prepared:", destination)
print("CPU activation offloading: disabled")
PY
```


3 rollout batches, 96 questions
```bash
set -o pipefail

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u tools/local_mappo_1b/train.py \
  --model models/Llama-3.2-1B-Instruct \
  --adapter outputs/hotpotqa_llama32_1b_sft2000_20261113_192803_600849/final_adapter \
  --questions-per-update 32 \
  --updates 3 \
  --max-context 3072 \
  --max-new-tokens 64 \
  2>&1 | tee "logs/hotpotqa_1b_ppo_benchmark_$(date +%Y%m%d_%H%M%S).log"
```