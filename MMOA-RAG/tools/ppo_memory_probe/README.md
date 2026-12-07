# PPO memory probe for the local MMOA-RAG setup

This is a disposable hardware test, not a reproduction of MAPPO training.
It reuses the memory approach in the uploaded `train_sft2000_offload.py`:
NF4, BF16, LoRA q/v adapters, gradient checkpointing, CPU saved-activation
offloading, batch size one, and response-only vocabulary projection.

## Run from the MMOA-RAG repository root

No dependency upgrade is required in the existing `mmoa-rag` environment.

```bash
conda activate mmoa-rag
python ppo_memory_probe.py --self-test
mkdir -p logs
set -o pipefail
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u ppo_memory_probe.py 2>&1 \
  | tee "logs/ppo_memory_probe_$(date +%Y%m%d_%H%M%S).log"
```

The default paths point to the successful November 11 SFT adapter and the
2,000-question training dataset. Run `python ppo_memory_probe.py --help`
for overrides. The base and adapter are loaded locally. No retrieval server,
network model download, or reward model is required.

## What it exercises

1. CPU tests check action-token alignment, chunked log-probabilities and their
   gradients, terminal GAE, and clipped policy/value losses.
2. Select the longest *prompt* for each role from nonempty SFT training rows.
   These are three independent prompts, not a joint RAG trajectory.
3. Load the existing trained adapter with trainable LoRA weights and attach a
   temporary zero-initialized scalar value head.
4. Allocate Adam optimizer moments before the longest backward pass using an
   LR-zero step, then reset the optimizer step counters.
5. Sample each response at temperature 1 without probability filtering,
   including EOS in the action sequence, up to 64 new tokens.
6. Capture old-policy log-probabilities and values before any learning update.
   For this initial update the frozen SFT reference equals the old policy, so
   the sampled KL reward is zero. This shortcut cannot be reused for later
   updates: a full trainer needs a persistent frozen SFT reference.
7. Apply a **synthetic +1 terminal reward**, GAE (gamma=1, lambda=.95),
   pooled advantage normalization, PPO policy/value clipping (.2), value-loss
   coefficient .1, and one accumulated optimizer update over the three roles.
8. Require nonzero finite actor/value gradients and a changed in-memory actor.
   Verify the original adapter files have the same SHA256 hashes afterward.

Response vocabulary projections use checkpointed chunks of 16 tokens rather
than retaining all response logits. The temporary value head is FP32.
The probe does not calculate entropy (coefficient zero).

## Output and interpretation

`outputs/ppo_memory_probe_TIMESTAMP/report.json` records token lengths,
rollout and backward GPU peaks, losses, gradients, and success/failure details.
Only this report is saved. The in-memory updated actor and value head are
DISCARDED; there is no trained checkpoint to evaluate.

A PASS establishes that this particular initial PPO-style update fits at the
reported prompt/response lengths. It does NOT establish feasibility of longer
responses, multiple PPO epochs, frozen-reference switching, a concurrent
retriever, joint RAG rollouts, reward correctness, or long-run memory stability.
A generation cap hit is acceptable for this synthetic resource test and is
reported. Its terminal reward is artificial, including when the cap is hit;
this is not a recommended treatment of truncated episodes in the real trainer.

Do not report synthetic losses or rewards as research results. Preserve the
existing SFT evaluation and checkpoint as the baseline.

## Remaining adaptation work

The public trainer needs a local retrieval bridge, correct HotpotQA gold-answer
lookup (fail on missing gold), audited per-role rewards, and consistent prompts
and query-merging rules. It also needs a persistent frozen SFT reference,
reference/old-policy distinction after the first update, and full optimizer,
value-head, RNG, rollout, and sampler checkpoint recovery. Test an end-to-end
rollout and multiple updates before launching any long experiment.

References for the components (the custom probe is not the stock TRL trainer):
- https://huggingface.co/docs/trl/v0.9.6/ppo_trainer
- https://docs.pytorch.org/docs/2.7/autograd.html
