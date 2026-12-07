# MMOA-RAG: local 1B training and evaluation commands

Run commands from the `MMOA-RAG/` directory inside this repository.

Uses HotpotQA data and Wikipedia index

## 1. Activate the working environment

```bash
cd MMOA-RAG
conda activate mmoa-rag-1b
mkdir -p logs tools
set -o pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python --version
nvidia-smi
```


## 2. Files required before running

| Path | Purpose |
| --- | --- |
| `models/Llama-3.2-1B-Instruct/` | Local base model and tokenizer |
| `data/hotpotqa/train.json` | Original training split |
| `data/hotpotqa/tuning.json` | Held-out tuning split |
| `data/hotpotqa/eval.json` | Evaluation split, excluded from training |
| `data/hotpotqa/sft_2000/questions.json` | Prepared 2,000-question PPO pool |
| `data/hotpotqa/sft_2000/sft_train.json` | Prepared three-role SFT examples |
| `data/hotpotqa/sft_2000/sft_audit.json` | SFT role/row metadata |
| `data/hotpotqa/pilot/{questions,sft_train,sft_audit}.json` | Existing prompt templates |
| `data/wikipedia/contriever_shards/manifest.json` and shards | Full Wikipedia retrieval index |
| `data/wikipedia/passages.sqlite` | Passage lookup database |
| Hugging Face cache for `facebook/contriever` | Query encoder, loaded offline |
| `tools/hotpotqa_1b/` | 1B SFT script |
| `tools/local_mappo_1b/` | Original sequential PPO code adapted for 1B |
| `tools/compare_mappo/` | Paired evaluation code |



### Create the separate 1B PPO directory only if missing

```bash
python - <<'PY'
from pathlib import Path
import shutil
src = Path('tools/local_mappo')
dst = Path('tools/local_mappo_1b')
if dst.exists():
    print('Keeping existing', dst)
else:
    assert src.is_dir(), 'Extract local_mappo.zip first'
    engine = (src / 'engine.py').read_text()
    trainer = (src / 'train.py').read_text()
    assert engine.count('offload=True') == 1
    assert trainer.count("'hotpotqa_local_mappo_'") == 1
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (dst / 'engine.py').write_text(engine.replace('offload=True', 'offload=False'))
    (dst / 'train.py').write_text(trainer.replace(
        "'hotpotqa_local_mappo_'", "'hotpotqa_llama32_1b_mappo_'"))
    print('Created', dst, 'with CPU activation offload disabled')
PY
```

## 3. Optional: train a fresh 1B SFT adapter


```bash
python -u tools/hotpotqa_1b/train_hotpotqa_1b.py 2>&1 \
  | tee "logs/hotpotqa_1b_sft2000_$(date +%Y%m%d_%H%M%S).log"
```

Successful output ends with `FINISHED. Adapter saved to: .../final_adapter`.

```bash
export MODEL_1B='models/Llama-3.2-1B-Instruct'
export SFT_1B='outputs/hotpotqa_llama32_1b_sft2000_20261113_192803_600849/final_adapter'
export PPO_POOL='data/hotpotqa/sft_2000/questions.json'
export TUNING_200='outputs/hotpotqa_sft2000_offload_20261111_123816_427661/tuning_200/questions.json'

test -f "$MODEL_1B/config.json"
test -f "$SFT_1B/adapter_config.json"
test -f "$PPO_POOL"
test -f "$TUNING_200"
```

## 4. Run the CPU checks

```bash
python tools/local_mappo_1b/test_local.py
python tools/compare_mappo/test_metrics.py
```

These checks do not run full GPU training or retrieval.

## 5. Start a NEW PPO run

### Short integration run: 3 updates, 96 questions

```bash
python -u tools/local_mappo_1b/train.py \
  --model "$MODEL_1B" \
  --adapter "$SFT_1B" \
  --questions "$PPO_POOL" \
  --questions-per-update 32 \
  --max-context 3072 \
  --max-new-tokens 64 \
  --updates 3 \
  2>&1 | tee "logs/hotpotqa_1b_ppo_smoke_$(date +%Y%m%d_%H%M%S).log"
```

### Longer run: 62 updates, 1,984 questions, with a 12-hour backstop

```bash
timeout --signal=INT --kill-after=60s 43140s \
  python -u tools/local_mappo_1b/train.py \
  --model "$MODEL_1B" \
  --adapter "$SFT_1B" \
  --questions "$PPO_POOL" \
  --questions-per-update 32 \
  --max-context 3072 \
  --max-new-tokens 64 \
  --updates 62 \
  2>&1 | tee "logs/hotpotqa_1b_ppo_1984_$(date +%Y%m%d_%H%M%S).log"
```


## 6. Resume the original 1B PPO run

pre-optimization run directory is:

```bash
export PPO_RUN='outputs/hotpotqa_llama32_1b_mappo_20261113_200113_035697'
```

If continuing a newer run from section 5, set `PPO_RUN` to its printed run directory.

Inspect the saved settings before resuming:

```bash
python -m json.tool "$PPO_RUN/config.json"
```

Resume toward 62 TOTAL completed updates:

```bash
timeout --signal=INT --kill-after=60s 43140s \
  python -u tools/local_mappo_1b/train.py \
  --resume "$PPO_RUN" \
  --updates 62 \
  2>&1 | tee "logs/hotpotqa_1b_ppo_resume_$(date +%Y%m%d_%H%M%S).log"
```

## 7. Select a completed checkpoint for evaluation

Run after training stops. Set `PPO_RUN` to the run you actually want to evaluate.
This selects the latest checkpoint with a completion marker, excluding the
initial untrained checkpoint and temporary directories.

```bash
export PPO_ADAPTER="$(python - <<'PY'
import os, re
from pathlib import Path
run = Path(os.environ['PPO_RUN'])
checkpoints = sorted(p for p in run.glob('checkpoint_*')
    if re.fullmatch(r'checkpoint_\d{6}', p.name)
    and p.name != 'checkpoint_000000'
    and (p / 'complete.json').is_file())
if not checkpoints:
    raise SystemExit('No completed trained checkpoint found')
print(checkpoints[-1] / 'adapter')
PY
)"
test -f "$PPO_ADAPTER/adapter_config.json"
printf 'PPO adapter: %s\n' "$PPO_ADAPTER"
```

## 8. Compare the 1B SFT and PPO models on the fixed 200 questions

The comparison script defaults to 8B. The explicit model and SFT adapter flags
below are therefore essential. `SFT_1B` must be the exact SFT initialization of
this PPO run; the evaluator checks its checksum.

```bash
python -u tools/compare_mappo/evaluate.py \
  --model "$MODEL_1B" \
  --sft-adapter "$SFT_1B" \
  --ppo-adapter "$PPO_ADAPTER" \
  --questions "$TUNING_200" \
  --training-questions "$PPO_POOL" \
  2>&1 | tee "logs/hotpotqa_1b_sft_vs_ppo_$(date +%Y%m%d_%H%M%S).log"
```


### Optional fixed-evidence generator comparison


```bash
python -u tools/compare_mappo/evaluate.py \
  --model "$MODEL_1B" \
  --sft-adapter "$SFT_1B" \
  --ppo-adapter "$PPO_ADAPTER" \
  --questions "$TUNING_200" \
  --training-questions "$PPO_POOL" \
  --include-fixed-docs \
  --original-candidates outputs/hotpotqa_sft2000_offload_20261111_123816_427661/tuning_200/merged_candidates.jsonl \
  2>&1 | tee "logs/hotpotqa_1b_full_and_fixed_$(date +%Y%m%d_%H%M%S).log"
```


## 9. Monitor and inspect results

In a separate terminal:

```bash
nvidia-smi
```

From the repository root, list recent training logs:

```bash
ls -lt logs/hotpotqa_1b_*.log
```

```bash
python -m json.tool "$PPO_RUN/summary.json"
```
