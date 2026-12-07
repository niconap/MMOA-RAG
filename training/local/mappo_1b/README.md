# Local multi-role PPO adaptation for MMOA-RAG

This package connects your trained shared SFT adapter to real query rewriting,
full-corpus retrieval, document selection, answer generation, answer-based
rewards, and PPO updates. It is a **laptop adaptation**, not an exact reproduction
of the paper's MAPPO experiment. The default run is a three-update integration
run, not evidence of a performance improvement.

## Install and run

Run from the Git repository root after setting up the [local Python environment](../../../README.md#local-python-environment).

```bash
conda activate mmoa-rag-1b
python training/local/mappo_8b/test_local.py
mkdir -p logs
set -o pipefail
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u training/local/mappo_8b/train.py --updates 3 2>&1 \
  | tee "logs/local_mappo_$(date +%Y%m%d_%H%M%S).log"
```

No dependency upgrades are requested. Uses your installed torch 2.7.1+cu128,
transformers 4.44.2, peft 0.12.0, accelerate 0.34.2, bitsandbytes 0.48.1,
numpy and faiss-cpu. `regex` is already a transformers dependency.
All model loading is offline. Your Contriever model must remain in its existing
Hugging Face cache, or supply `--retriever-model /path/to/local/contriever` on
first launch. Local base model, SFT adapter, index and dataset paths default to
those in the shared conversation. Override paths with `--help` if needed.

Default: 4 training questions per rollout batch, 3 completed batches (12 unique
questions), 2 PPO optimizer epochs per batch (up to 6 optimizer steps), 64
new tokens per role, and 2,304 total tokens reserved as a context budget.
Prompts are never truncated. Longer contexts stop with an error rather than
silently removing passages. A capped response is a terminal bounded-horizon
text action, without an invented EOS; caps are counted in every update report.
Review caps before longer training. The memory probe only exercised responses
of 8–24 tokens; it did not prove the upper token budget will fit.

The full Wikipedia index is scanned for new queries; expect retrieval to take
minutes per batch and to dominate this initial run. CPU-only retrieval has no
measured throughput guarantee. Progress goes to the terminal, with detailed
retrieval logs under each run's `retrieval/update_*/retrieval.log`.
The exact-query cache is scoped to the run and its fixed corpus configuration.
Repeated rewritten queries can reuse results. It does not select passages
using gold answers.

## What gets trained

One frozen NF4 Llama backbone supports two LoRA adapters:
- `default`: trainable policy initialized from your successful SFT adapter;
- `reference`: frozen copy of that SAME SFT adapter, not the unadapted base.

A new shared scalar value head is initialized to zero. Actor and value head
are optimized together. Parameters of the reference adapter are explicitly
frozen again after each PEFT adapter switch. Reference tensor hashes are checked
after every completed rollout batch. The original SFT files are read-only
inputs and checked at the end.

For each training question:
1. Sample rewrites from the current policy.
2. Search all 21,015,324 passages using your original Contriever helper in a
   CPU-only subprocess, returning 10 passages per subquery.
3. Merge with the authors' quotas for 1–4 queries, retaining duplicate slots.
4. Sample document selections and parse explicit selection lists.
5. Sample an answer using only the selected passages (or question-only if
   no valid selection was parsed).
6. Compute gold-answer F1 and the role-specific penalties described below.
7. Score response actions under the old policy and frozen SFT reference.
8. Apply token-level KL shaping, GAE, advantage normalization, and clipped
   policy/value losses. Take two optimizer steps on this fixed rollout batch,
   unless the approximate-KL guard stops an epoch.

The sampled responses are fresh policy actions; SFT target strings are not
used as actions. Gold answers enter only the reward/metric computation.
The training question pool is the existing 2,000-question SFT training pool,
shuffled once with seed 42. IDs, questions and answers must match `train.json`.
Both `tuning.json` and `eval.json` are read ONLY to reject held-out overlap.
No tuning/evaluation examples are optimized, and the pool is not cycled.

## Reward audit and fidelity boundaries

`vendor/author_rewards.py` contains unmodified extracted reward methods from
MMOA-RAG commit `6d78f7499f36862848e768713e0d64f02d241527`; the original
normalization modules are included. Their behavior is retained:
- All roles receive the author's normalized answer token F1.
- Rewriter penalty: -0.5 if processed subqueries exceed four OR their combined
  character count exceeds 300. The count condition is effectively inactive
  after query-count capping, as in the released code.
- Selector penalty: -1 for malformed/out-of-range/repeated document-ID output;
  an empty output receives zero formatting penalty in the authors' function.
- Generator penalty: -1 when the star-stripped answer exceeds 30 words.
- The selector answer-in-document reward calculated by the public trainer is
  only logged there, not used in its PPO update; it is not added here.

Log `author_f1_reward` separately from standard HotpotQA `em`/`f1`. The author's
punctuation/Unicode/answer-prefix normalization differs from the evaluation
metric. Training F1 is diagnostic, not a held-out evaluation result.

Explicit adaptations/differences:
- Uses your SFT/evaluation system+user prompts, rather than switching to the
  released trainer's extra assistant acknowledgement turns.
- Uses your corrected selector parser; unlike the released RL trainer it does
  not impose a hard token whitelist during selection.
- Removes blank rewritten-query lines; an empty response falls back to the
  original question. Otherwise, 5–8 lines become the first four and >8 falls
  back to the original question, matching the public loop. SFT evaluation
  previously allowed five subqueries; this RL adaptation allows four.
- Samples at temperature 1 with no top-p filtering so rollout and scored action
  probabilities have the same support/distribution. The released YAML uses
  top_p=0.9. All EOS/EOT actions are included in policy loss.
- Quantized backbone, q/v LoRA rank 8, shared value head, CPU saved-activation
  offload, response-only checkpointed logit chunks, sequence microbatch 1.
- Four questions per rollout batch, two full-batch optimizer epochs,
  lr=1e-5, no weight decay or learning-rate schedule, gradient norm cap 1.
- gamma=1, lambda=.95, token-pooled advantage normalization, per-sequence mean
  losses averaged over all roles; clip ranges=.2, value coefficient=.1,
  entropy coefficient=0. No reward scaling/whitening.
- Fixed reference-KL coefficient .05, rather than the released adaptive
  controller. An approximate old-policy KL > .05 cancels that epoch's update.
- No claim that this is the paper's exact centralized-critic implementation.
  It is shared-policy, shared-value-head, multi-role PPO based on the released
  loop, adapted to the available hardware. There is no separate global-state
  critic or inter-role GAE chain in this implementation.

## Checkpoints and recovery

Outputs go to `outputs/hotpotqa_local_mappo_TIMESTAMP/`:
- `config.json`, `identity.json`: hyperparameters, dependencies, source/data
  hashes and model/corpus metadata;
- `checkpoint_000000/`: initial policy and fresh optimizer/value head;
- `checkpoint_000001/`, etc.: completed rollout batches;
- `checkpoint_*/adapter/`: standard PEFT adapter usable with your base model;
- `checkpoint_*/training_state.pt`: value head, optimizer, Python/NumPy/Torch
  RNG states, completed batch and question cursor;
- `updates/update_*.json`: rewards, metrics, intermediate outputs and passages;
- `pending_rollout.pt`: old-policy response tensors, frozen reference scores,
  advantages, returns and post-rollout RNG for an uncommitted batch;
- `summary.json`: final status and exact latest adapter path.

Checkpoint files have SHA256 integrity checks and are committed by an atomic
directory rename. Incomplete `.tmp` directories are not considered checkpoints.
The most recent COMPLETE checkpoint is used even if the latest-pointer file
was not written before interruption. Only files produced by this package are
loaded as PyTorch training-state pickles.

If interrupted AFTER saving a pending rollout but BEFORE committing its update,
resume restores the previous policy/optimizer and replays that pending rollout.
If interrupted before the rollout was saved, resume regenerates the batch from
the last committed RNG state; cached retrieval results may be reused. CUDA
kernel nondeterminism can prevent bit-identical results, but question position,
old-policy state and optimizer recovery are preserved.

Resume from the SAME repository directory:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u training/local/mappo_8b/train.py \
  --resume outputs/hotpotqa_local_mappo_TIMESTAMP --updates 3
```

Replace the directory with the printed run directory. `--updates` is the TOTAL
target, not the number of extra updates. For example, after batch 2, target 3
runs one more batch. On resume all other settings are read from the saved
configuration; do not pass overrides. Changing code/data/dependencies refuses
resume to avoid mixing incompatible experiments. If a memory limit requires
new hyperparameters, start a separate run and preserve the existing checkpoints.

Do not launch a large run until the real three-update integration run succeeds
and its cap counts, memory, rewards, reference checks, and checkpoints have been
reviewed. We have not yet measured learning benefit or long-run GPU/RAM stability.
