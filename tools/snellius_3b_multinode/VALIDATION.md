# Validation and limits

Validated locally using Python 3.12, torch 2.7.1+cpu, transformers 4.44.2,
peft 0.12.0, accelerate 0.34.2, numpy 1.26.4 and faiss-cpu 1.8.0.post1.

PASS:
- Python compile checks for the package and bash syntax checks for all launch/setup scripts.
- Uneven two-worker gradient contributions, including a parameter unused by one worker,
  summed through the production reducer with a mocked collective, match the serial
  global-average gradient. This tests scaling, not networking.
- Production PPO update on a tiny random CPU Llama/real LoRA adapter, using a mocked
  single-worker process group: policy changes and frozen reference remains identical.
- Production checkpoint save/restore on that tiny model: policy/value parameter digest,
  optimizer loading, phase/cursor state, Python/NumPy/PyTorch RNG restoration and signature rejection.
- Actual small FAISS IVF-PQ index, original-vector mmap and SQLite retrieval:
  original-vector reranking agrees with brute-force scoring when all candidates are searched;
  IDs map to correct passage text; repeated query requests use the cache.

NOT validated here:
- A real two-process Gloo test was attempted, but this execution environment denied the
  network device operation (`Operation not permitted`). The included `test_distributed.py`
  is ready to run on a CPU allocation on Snellius; it was NOT marked passed here.
- No A100 or two-node NCCL environment is available here. No GPU memory fit, runtime,
  throughput, actual HotpotQA training result or eight-hour completion claim is made.
- Full-size 21-million-vector conversion/data access must run against your files.

The eight-GPU job requires two different hosts and four local GPU ranks per host,
runs a cross-node NCCL sum, checks trainable-parameter hashes after optimizer steps,
and saves/reloads its first actual SFT checkpoint. A failed check raises an error;
Slurm's kill-on-bad-exit stops peer launchers. The latest completed checkpoint is retained.

The implementation is experimental. It is a shared-policy PPO adaptation and not an
exact implementation or empirical validation of the paper's MAPPO algorithm.
