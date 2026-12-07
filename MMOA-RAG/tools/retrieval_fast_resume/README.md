# Resume with vectors and passages in CPU RAM

Install as whole/tools/retrieval_fast_resume, outside the original trainer folder.
Original code, config and checkpoints remain unchanged. A runtime wrapper loads
vectors into RAM and snapshots the original SQLite database into a query-only
in-memory SQLite connection on rank 0 only. Source files are read-only.
The same SQL queries, embeddings, candidate count, nprobe and ranking are used.
Runtime wrapper hashes are recorded separately from the original trainer identity.

From whole on Snellius:

```bash
module load 2023 Python/3.11.3-GCCcore-12.3.0
/scratch-shared/scur0937/mmoa-rag-py311/bin/python tools/retrieval_fast_resume/check_resume.py outputs/snellius_3b_ram_29548277
mkdir -p logs
sbatch tools/retrieval_fast_resume/probe.sbatch
```

The CPU probe requests 192 GiB, 16 CPUs and a one-hour maximum. It checks a
conservative memory budget before loading; if that fails, report the message.
It compares sampled SQLite rows with the source and processes four DIFFERENT
batches of eight queries. The initial vector/SQLite copies are timed separately.
Logs: logs/retrieval-fast-check-JOB_ID.out and .err. Wait for PASS and examine
NEW-QUERY BATCH and RETRIEVAL STAGES timings before submitting GPU training.
A simple synthetic test passed for SQLite equality, read-only enforcement and
unchanged source bytes. Python/shell syntax passed. Full-scale new-query speed
and distributed GPU resume must be validated on Snellius.

After the probe passes and resume compatibility check passes:

```bash
sbatch tools/retrieval_fast_resume/resume_8h.sbatch
```

Defaults to the CANCELLED PPO run outputs/snellius_3b_ram_29548277, NOT the
original SFT-only run. It copies that run to outputs/snellius_3b_fast_JOB_ID,
then restores its latest complete checkpoint. In-flight uncommitted work may be
repeated; committed PPO progress is retained. Source run remains intact. Uses
one node/four A100 GPUs, 480 GiB RAM and eight hours maximum. GPU logs are
logs/mmoa-3b-fast-JOB_ID.out/.err. Only one job should write each run directory.
To choose another completed source run, export SOURCE_RUN to its absolute path.

The original resume fingerprint and checkpoint checksum checks are not disabled.
Do not edit original code/config or change world size when continuing these
checkpoints. This package changes storage and logging only, not PPO batches,
optimization, rewards or training data. It does not promise 24-hour completion.
All RAM copies are recreated per allocation and freed on job exit.

Adding a second node to the current implementation does not distribute the
rank-0 CPU retrieval service. More GPUs do not resolve central storage waits.
The existing checkpoint expects four workers; eight-worker continuation would
need a deliberately implemented migration rather than a Slurm-only edit.
