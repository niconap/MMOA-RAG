# Validation

- Python source compilation: PASS.
- Eight CPU tests: PASS (see CPU_TEST_RESULTS.txt).
- Verified response log-probability and gradient equivalence, causal token
  alignment, GAE and clipped losses, frozen-reference preservation after actor
  updates, checkpoint save/load, optimizer continuation equivalence, RNG and
  pending-rollout persistence, incomplete-checkpoint exclusion, held-out overlap
  rejection, corrected selector parsing, query quotas/duplicates, author reward
  rules, and a connected rollout with mocked generation/retrieval.
- The tiny-model test uses an actual randomly initialized Llama and PEFT adapters;
  it does not download pretrained model weights.

Local test environment: Python 3.12.14, torch 2.15.0+cpu,
numpy 1.26.4, transformers 4.44.2,
peft 0.12.0, accelerate 0.34.2.

NOT run here: CUDA/NF4 integration, full-corpus retrieval, the user's 8B model,
actual long-run GPU/RAM behavior, real-world power-loss recovery, or performance
evaluation of a trained checkpoint. Repeat CPU tests in the existing laptop
environment before starting the three-update integration run.
