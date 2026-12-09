# MMOA-RAG: local 8B training and evaluation commands

## 1. Activate the environment

```bash
conda activate mmoa-rag
mkdir -p logs
set -o pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python --version
nvidia-smi
```

## 2. Required local files

| Path | Purpose |
| --- | --- |
| `models/Meta-Llama-3-8B-Instruct/` | Local 8B model, four weight shards, tokenizer |
| `data/hotpotqa/train.json` | Training split |
| `data/hotpotqa/tuning.json` | Held-out tuning split |
| `data/hotpotqa/eval.json` | Evaluation split, excluded from training |
| `data/hotpotqa/sft_2000/questions.json` | Prepared 2,000-question training pool |
| `data/hotpotqa/sft_2000/sft_train.json` | Prepared SFT examples |
| `data/hotpotqa/sft_2000/sft_audit.json` | SFT row and role metadata |
| `data/hotpotqa/pilot/{questions,sft_train,sft_audit}.json` | Existing prompt templates |
| `data/wikipedia/contriever_shards/` | FAISS shards and manifest |
| `data/wikipedia/passages.sqlite` | Lookup for 21,015,324 Wikipedia passages |
| Cached `facebook/contriever` model | Offline query encoder |
| `training/local/hotpotqa_8b_sft/train_sft2000_offload.py` | 8B SFT trainer |
| `training/local/mappo_8b/` | Original 8B sequential PPO package |
| `evaluation/paired/` | Paired SFT/PPO evaluator |


## 3. Set paths for the existing successful experiment

```bash
export MODEL_8B='models/Meta-Llama-3-8B-Instruct'
export SFT_8B='outputs/hotpotqa_sft2000_offload_20261111_123816_427661/final_adapter'
export PPO_POOL='data/hotpotqa/sft_2000/questions.json'
export TUNING_200='outputs/hotpotqa_sft2000_offload_20261111_123816_427661/tuning_200/questions.json'
export PPO_RUN='outputs/hotpotqa_local_mappo_20261113_111509_409177'

test -f "$MODEL_8B/config.json"
test -f "$SFT_8B/adapter_config.json"
test -f "$PPO_POOL"
test -f "$TUNING_200"
```


## 4. Optional: repeat 8B SFT

To train a NEW SFT
adapter from the prepared 2,000-question dataset:

```bash
python -u training/local/hotpotqa_8b_sft/train_sft2000_offload.py 2>&1 \
  | tee "logs/hotpotqa_8b_sft2000_$(date +%Y%m%d_%H%M%S).log"
```

## 5. CPU tests

```bash
python training/local/mappo_8b/test_local.py
python -m evaluation.paired.test_metrics
```


## 6. Start a NEW PPO run

### Integration run: 3 updates, 12 questions

```bash
python -u training/local/mappo_8b/train.py \
  --model "$MODEL_8B" \
  --adapter "$SFT_8B" \
  --questions "$PPO_POOL" \
  --questions-per-update 4 \
  --max-context 2304 \
  --max-new-tokens 64 \
  --updates 3 \
  2>&1 | tee "logs/hotpotqa_8b_ppo_smoke_$(date +%Y%m%d_%H%M%S).log"
```

### Original comparison target: 25 updates, 100 questions
took 7/8 hours

```bash
timeout --signal=INT --kill-after=60s 43140s \
  python -u training/local/mappo_8b/train.py \
  --model "$MODEL_8B" \
  --adapter "$SFT_8B" \
  --questions "$PPO_POOL" \
  --questions-per-update 4 \
  --max-context 2304 \
  --max-new-tokens 64 \
  --updates 25 \
  2>&1 | tee "logs/hotpotqa_8b_ppo25_$(date +%Y%m%d_%H%M%S).log"
```

The printed run directory is `outputs/hotpotqa_local_mappo_TIMESTAMP`.
Set `PPO_RUN` to that directory if you want to resume/evaluate the new run.

Each rollout contains four questions, with two PPO optimizer epochs. Four
questions per rollout is not a GPU microbatch of four: this trainer processes
sequences one at a time and accumulates gradients. The question pool is shuffled
once, not cycled. At this batch size, 500 updates cover all 2,000 pool questions.
That is a larger experiment and is not guaranteed to finish within 12 hours.
The three initial 8B batches took roughly three minutes each, but this is not a
reliable runtime guarantee for later batches.

The external timeout interrupts at 11h59m and force-kills remaining processes
60 seconds later.
Exit status 124 means timeout, completed
checkpoints survive.

## 7. Resume the existing 8B PPO run

e.g to inspect interupted run, but do change the path for another

```bash
export PPO_RUN='outputs/hotpotqa_local_mappo_20261113_111509_409177'
python -m json.tool "$PPO_RUN/config.json"
```

To continue to 50 TOTAL updates (200 questions with the saved batch size of 4):

```bash
timeout --signal=INT --kill-after=60s 43140s \
  python -u training/local/mappo_8b/train.py \
  --resume "$PPO_RUN" \
  --updates 50 \
  2>&1 | tee "logs/hotpotqa_8b_ppo_resume_$(date +%Y%m%d_%H%M%S).log"
```

## 8. Select a checkpoint for evaluation

To reproduce the comparison already reported:

```bash
export PPO_ADAPTER="$PPO_RUN/checkpoint_000025/adapter"
test -f "$PPO_ADAPTER/adapter_config.json"
test -f "$PPO_RUN/checkpoint_000025/complete.json"
```

Alternatively, select the latest completed trained checkpoint of `PPO_RUN`:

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
printf 'Evaluating: %s\n' "$PPO_ADAPTER"
```

Do not evaluate while another GPU training job is running.

## 9. Paired 8B SFT versus PPO evaluation

```bash
python -u -m evaluation.paired.evaluate \
  --model "$MODEL_8B" \
  --sft-adapter "$SFT_8B" \
  --ppo-adapter "$PPO_ADAPTER" \
  --questions "$TUNING_200" \
  --training-questions "$PPO_POOL" \
  2>&1 | tee "logs/hotpotqa_8b_sft_vs_ppo_$(date +%Y%m%d_%H%M%S).log"
```

This runs both checkpoints with the same 200 tuning questions, greedy decoding,
role prompts, four-query rule, full Wikipedia corpus and corrected selector
parser.

Outputs are written under the PPO run, for example:

```text
comparison_checkpoint_000025_full/summary.json
comparison_checkpoint_000025_full/predictions.jsonl
```

Rerun the identical command to continue an interrupted evaluation. It reuses
completed records. To deliberately rerun from scratch, supply a new `--output`
directory. Changed inputs/settings/code require a new output directory.

### Optional: add a fixed-evidence generator control

```bash
python -u -m evaluation.paired.evaluate \
  --model "$MODEL_8B" \
  --sft-adapter "$SFT_8B" \
  --ppo-adapter "$PPO_ADAPTER" \
  --questions "$TUNING_200" \
  --training-questions "$PPO_POOL" \
  --include-fixed-docs \
  --original-candidates outputs/hotpotqa_sft2000_offload_20261111_123816_427661/tuning_200/merged_candidates.jsonl \
  2>&1 | tee "logs/hotpotqa_8b_full_and_fixed_$(date +%Y%m%d_%H%M%S).log"
```

This also compares both generators with identical original-query top-10 evidence
and no selector. It requires the existing saved candidate file. It creates a
separate `_full_and_fixed` directory and adds inference work; it does not reuse
all work from the full-only directory automatically.

## 10. Inspect logs and results

In a separate terminal:

```bash
nvidia-smi
```

From the repository root:

```bash
ls -lt logs/hotpotqa_8b_*.log
python -m json.tool "$PPO_RUN/summary.json"
```

A forced interruption may leave no final summary;
`$PPO_RUN/retrieval/update_*/retrieval.log`. Retrieval uses CPU workers; GPU idle
time during a corpus scan is expected.

Read the original checkpoint-25 comparison, if present:

```bash
python -m json.tool \
  outputs/hotpotqa_local_mappo_20261113_111509_409177/comparison_checkpoint_000025_full/summary.json
```

## 11. Previously reported reference results

Your checkpoint-25 comparison on 200 tuning questions reported:

| Variant | EM (%) | F1 (%) |
| --- | ---: | ---: |
| 8B SFT full pipeline | 41.5 | 49.8278 |
| 8B PPO checkpoint 25 full pipeline | 42.5 | 50.8504 |

PPO-minus-SFT: +1.0 EM percentage point (paired 95% interval -2.5 to +4.5),
and +1.0226 F1 points (interval approximately -2.1203 to +4.1715).
These intervals include zero: this run did not establish a clear improvement.
They are historical user-reported results, not newly rerun measurements.

Training-batch reward/F1 is not held-out performance. This comparison uses the
200-question tuning subset, not the complete 7,405-question evaluation split.
Repeated checkpoint selection on tuning data needs a separate final evaluation.
Keep 1B and 8B experiments/results clearly labeled.
