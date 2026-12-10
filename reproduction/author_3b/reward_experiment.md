# AmbigQA PPO reward ablation

Compare the existing shared token-F1 reward with token F2. Both award partial
credit based on overlap with the normalized reference. F2 weights recall more
heavily, so it rewards covering more of the gold answer while still penalizing
extra tokens. For example, with `red blue` as the reference, both `red` and
`red blue green yellow` receive an F1 of about 0.67. Their F2 scores are about
0.56 and 0.83, respectively.

Both arms keep the same role-specific penalties, PPO settings, and adaptive KL
schedule. The previous exact-match mode remains available as
`MMOA_SHARED_REWARD=em` for existing experiments.
[MMOA-RAG reward formulation](https://arxiv.org/html/2501.15228v1#S4.SS2)

Use the same merged 3B SFT model, registered AmbigQA PPO split, prepared gold
answers, and retrieval assets for both arms. Set up the author environment and
dataset registry using the [author reproduction runbook](README.md) first.
Use the same snapshots and software versions in both jobs.

## Train both arms

Run from the repository root on Snellius. Pass the prepared data directory as
`--data-root` and use the same job arguments when continuing a paused arm.
The commands below start fresh PPO arms from the same SFT weights and use the
registered 74-update configuration with seed 42. Arguments after the script
name reach the launcher even when Slurm is invoked with `--export=NONE`.

```bash
mkdir -p logs/{ppo,eval}

sbatch reproduction/author_3b/jobs/ambigqa_ppo_resume_full.sbatch \
  --data-root "$PWD/outputs/prepared_data" --reward f1 \
  --output-dir outputs/author_mmoa/ambigqa/ppo_reward_f1

sbatch reproduction/author_3b/jobs/ambigqa_ppo_resume_full.sbatch \
  --data-root "$PWD/outputs/prepared_data" --reward f2 \
  --output-dir outputs/author_mmoa/ambigqa/ppo_reward_f2
```

For a one-update smoke run, add `--stop-after-step 1` and use a separate
output directory, such as `ppo_reward_f2_smoke`. Omit that option for full training.
The launcher can continue a complete checkpoint in the same arm. The trainer
checks the reward mode on resume.

## Evaluate at the same PPO step

Once both arms have complete checkpoints at step 74, run the same greedy
full-pipeline evaluator on the AmbigQA evaluation split:

```bash
sbatch --export=NONE reproduction/author_3b/jobs/ambigqa_authors_eval.sbatch \
  --adapter outputs/author_mmoa/ambigqa/ppo_reward_f1/checkpoint-74 \
  --output-dir reports/ambigqa_reward_f1

sbatch --export=NONE reproduction/author_3b/jobs/ambigqa_authors_eval.sbatch \
  --adapter outputs/author_mmoa/ambigqa/ppo_reward_f2/checkpoint-74 \
  --output-dir reports/ambigqa_reward_f2
```

Compare held-out EM and F1 in each directory's `metrics.json`. The per-question
predictions are in `ppo_1_ablation_qr_s.jsonl`. AmbigQA scoring follows this
repository's existing comma-joined NQ reference convention. Training reward
means use different scoring rules in the two arms, so use the common evaluator
for the comparison.

## Evidence gain

Set `MMOA_SHARED_REWARD=evidence_gain` to add an evidence bonus to token F1.
The frozen merged Llama SFT weights serve as the scorer by disabling
the trainable LoRA adapter during scoring. It computes the mean natural-log
probability of the gold answer tokens with and without the selected passages.
Both prompts use the same question, instruction, and answer tokens.

For a log-probability gain of `g`, the shared reward is
`F1 + 0.2 * (1 - exp(-max(g, 0)))`. The shared reward is between 0 and 1.2 before role penalties.
Empty evidence or a missing gold answer earns no bonus. The scorer truncates
evidence at its 4,096-token budget and caches question-only scores per worker.
The role penalties and the PPO settings are the same as in the F1 arm. The
trainer logs the mean bonus separately as `evidence_bonus`.

### Offline replay

Replay the saved author-aligned AmbigQA selections before running PPO. This
job compares selected passages with another question's passages and with a
synthetic passage that mentions the gold answer without giving any explanation.
AmbigQA has no supporting-passage labels in this replay. A large bonus for
answer mentions is evidence of a shortcut in this reward.

```bash
export VENV=/absolute/path/to/the/snellius/venv
sbatch evaluation/components/replay_evidence_gain.sbatch
```

The job reads `outputs/ambigqa_components_checkpoint74/block_0000.json` by
default. It writes one JSON report under `reports/`. Its model and passage
database paths come from the saved run's `identity.json`.

### PPO smoke test

Once the author training prerequisites are available, start the evidence-gain
arm from the same merged SFT model as the F1 arm:

```bash
sbatch --export=NONE --time=01:00:00 \
  reproduction/author_3b/jobs/ambigqa_ppo_resume_full.sbatch \
  --data-root "$PWD/outputs/prepared_data" \
  --reward evidence_gain \
  --output-dir outputs/author_mmoa/ambigqa/ppo_evidence_gain_smoke \
  --stop-after-step 1
```

For the full run, omit `--stop-after-step` and use a fresh output
directory. Evaluate the final PPO adapter using the same held-out F1 and EM
protocol as the other arms.
