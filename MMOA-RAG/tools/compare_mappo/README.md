# Paired SFT versus PPO checkpoint evaluation

Run this AFTER the 25-batch training command finishes. Do not run both processes
on the laptop GPU at the same time.

This is an independent package. Extract it into `MMOA-RAG/tools/`, creating
`tools/compare_mappo/`. Do not put it inside `tools/local_mappo/`: modifying that
training directory changes its resume fingerprint.

```bash
cd ~/Downloads/IR2/MMOA-RAG
conda activate mmoa-rag
python tools/compare_mappo/test_metrics.py
mkdir -p logs
set -o pipefail
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u tools/compare_mappo/evaluate.py \
  --ppo-adapter outputs/hotpotqa_local_mappo_20261113_111509_409177/checkpoint_000025/adapter \
  2>&1 | tee "logs/sft_vs_ppo25_$(date +%Y%m%d_%H%M%S).log"
```

The defaults match your existing 8B base model, 2,000-question SFT adapter,
200-question tuning sample, prompt templates, Contriever model cache, sharded
FAISS index and SQLite passage database. This script does not train or modify
model weights, source data, previous evaluation results or training scripts.
It needs no new packages in the existing environment.

## Controlled comparison

Both variants receive the same 200 held-out tuning questions and use:
- The same 4-bit base model and tokenizer;
- The same SFT system/user prompts;
- Greedy decoding; rewriter limit 256, selector limit 512, generator limit 128;
- At most FOUR rewritten queries, processed by the current local PPO trainer's
  rule (5–8 lines -> first four; >8 or no usable lines -> original question);
- The same full Wikipedia index and per-query document quotas;
- Ten candidate slots, retaining duplicates;
- The corrected standalone selector-list parser;
- Question-only generation when no valid selection is parsed;
- The same answer extraction, standard HotpotQA EM/F1 and paired bootstrap.

This reruns SFT rather than treating an old score as the baseline. Earlier
SFT evaluation allowed five queries and used different query-line cleanup.
Therefore compare the freshly produced SFT and PPO results, not a new PPO score
against the previous 41.5% EM number. All role calls within a variant use its
same adapter; the comparison changes the checkpoint, not role wiring.

The comparison is checkpoint_000025 versus the starting SFT adapter. It is not
an evaluation of the full paper's MAPPO configuration. Bootstrap intervals
reflect uncertainty across these questions, not across training seeds.

## Stages and recovery

1. Generate and atomically save SFT and PPO rewrites (400 responses).
2. Retrieve all unique subqueries, batching queries across both models in a
   CPU-only subprocess. Results are cached by exact query within the comparison.
3. Generate and save selections, then answers for each checkpoint/question.
4. Compute metrics, diagnostics and paired-bootstrap intervals automatically.

Output defaults to:
`outputs/hotpotqa_local_mappo_20261113_111509_409177/comparison_checkpoint_000025_full/`

Key files:
- `identity.json`: checkpoint hashes and fixed evaluation protocol;
- `rewrites/`, `selections/`, `predictions/`: atomic per-question results;
- `retrieval/update_000001/retrieval.log`: detailed retrieval progress;
- `predictions.jsonl`: all final records;
- `summary.json`: metrics and PPO-minus-SFT paired differences.

Rerun the SAME command to continue after an interruption. Completed rewrites,
selections and predictions are reused. A partial per-record temporary file is
ignored. Changing model files, scripts, question inputs, or options requires a
new `--output` directory. No prompt is silently truncated; excessive model
context or GPU memory use stops with an explicit error.

Only completed PPO checkpoints are accepted. Their adapter checksum is checked,
and the starting-SFT weight hash must match the PPO run's recorded initialization.
Question IDs/references must match the tuning split and must not overlap the
specified SFT training question pool. No reference answer is supplied in any
model prompt or retrieval request.

## Optional generator-only control

To also compare the generators with identical ORIGINAL-query passages, use:

```bash
python -u tools/compare_mappo/evaluate.py \
  --ppo-adapter outputs/hotpotqa_local_mappo_20261113_111509_409177/checkpoint_000025/adapter \
  --include-fixed-docs
```

This uses the saved original-query evidence from the previous tuning comparison,
bypasses selection for the control, and adds 400 answer generations. It creates
a separate `_full_and_fixed` output directory and computes both PPO-minus-SFT
and full-pipeline-minus-fixed-evidence differences. It does not automatically
reuse the other output directory; choose this option from the start if desired.

## Validation

- Python compilation: passed.
- Five CPU metric tests: passed (pair matching, gain direction, ties, bootstrap
  intervals on known outcomes, complete/missing records, and fixed-doc controls).
- Prompt and retrieval helpers are copied from the supplied working packages.
- Full 8B GPU inference and complete-corpus execution were NOT run here.

The original training/evaluation split remains intact. The official validation
export (`data/hotpotqa/eval.json`) remains unused for this tuning comparison.
