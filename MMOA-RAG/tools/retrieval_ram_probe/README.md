# Retrieval RAM diagnostic

Extract this folder into `whole/tools/` on Snellius. Run from `whole`:

```bash
mkdir -p logs
sbatch tools/retrieval_ram_probe/probe.sbatch
```

The job requests one Rome CPU node, 16 CPUs, 128 GiB RAM, and up to one hour.
No GPU is requested. The walltime is an upper bound, not a runtime estimate.
It reads the existing config and vector file, loads the float32 vectors into an
owned RAM array once, checks 16 sampled rows against disk, then retrieves eight
questions twice with the result cache cleared each time. Both rounds must return
identical passages and scores. Timings distinguish encoding, IVF-PQ search,
candidate-vector lookup, reranking scores, and SQLite lookup. Small tracing
overhead is included. It does not prove equality to a complete disk-mode run.

Replace JOB_ID with the submitted job ID:

```bash
tail -f logs/retrieval-ram-JOB_ID.out
cat logs/retrieval-ram-JOB_ID.err
cat reports/retrieval_ram_JOB_ID/report.json
```

A stack dump every 120 seconds is diagnostic, not itself an exception. A Slurm
kill can leave the report in RUNNING state; inspect the job state and logs too.
The initial sequential vector load may take time and is reported separately.
RAM is freed when the job ends; future training allocations must load it again.
The SQLite database remains on shared scratch so its remaining cost is visible.

No training code, config, model, index, database, vector file, or checkpoint is
modified. Keep this folder separate from tools/snellius_3b_multinode: the original
trainer fingerprints every Python source under its own directory.

## Resume after the diagnostic

Keep outputs/snellius_3b_29507227 intact. Its SFT adapter is confirmed saved.
The trainer's restore function requires the original code/config/data signature,
world size, and checkpoint checksums. Do not bypass this check or rewrite the
checkpoint signature blindly. Once RAM retrieval is validated, integrate the
storage-only change with a narrowly validated migration or compatible launcher,
and test resuming the saved baseline phase before a full GPU allocation.
Do not resubmit the unchanged trainer: this diagnostic does not fix its retrieval.

## Validation

Python compilation and shell syntax checks passed locally. The full 60 GiB
vector load and Snellius retrieval must be validated by this CPU job.
