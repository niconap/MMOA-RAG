# Resume 3B training with RAM vectors

Extract as `whole/tools/retrieval_ram_resume/`, separately from the original
trainer folder. Do not edit the original trainer, retrieval.py, config, or saved
identity/checkpoint signatures.

From whole on the login node:

```bash
module load 2023 Python/3.11.3-GCCcore-12.3.0
/scratch-shared/scur0937/mmoa-rag-py311/bin/python tools/retrieval_ram_resume/check_resume.py
mkdir -p logs
# Only after the check passes:
sbatch tools/retrieval_ram_resume/resume_8h.sbatch
```

Uses one node, four A100s, 32 CPUs and 480 GiB host RAM (matching the prior GPU
job's reported allocation), for eight hours maximum. It copies the original run
outputs/snellius_3b_29507227 into outputs/snellius_3b_ram_JOB_ID before resuming.
The original run is preserved. It requires a completed-SFT checkpoint in baseline
or PPO phase; no fresh SFT is started. The original trainer restores policy,
reference, optimizer, value head and RNG state and retains all its original
fingerprint/checksum checks. This runtime storage change is recorded separately
in ram_override_JOB_ID.json, including wrapper and original retrieval hashes.
The old signature does not cover this wrapper; provenance explicitly records it.

The wrapper changes only retrieval's vector np.load request from memory mapping
to an owned read-only CPU RAM array, and adds retrieval start/completion logging.
No vectors are re-embedded, quantized, normalized, or reordered. Search parameters
and document lookup are unchanged. Only rank 0 constructs the retrieval service,
so there is one 60 GiB vector allocation, not one per GPU. It is loaded anew on
each job. SQLite remains on shared storage; unfamiliar passages can still have
cold I/O delays. The 0.52-second repeat probe is not a forecast for unseen queries.

Monitoring:

```bash
tail -f logs/mmoa-3b-ram-JOB_ID.out
cat logs/mmoa-3b-ram-JOB_ID.err
```

Expected: RESUME state, topology, RAM vectors ready, RETRIEVAL START/DONE, baseline
evaluation and then PPO updates. If any identity check fails, stop and inspect
rather than deleting or replacing signatures. Later continuation can specify
SOURCE_RUN as the completed branch directory when submitting the same job script.
Each submission branches into another unique job directory.

Validation: Python compilation and bash syntax passed; a small synthetic test
confirmed exact vector equality, read-only owned RAM, unaffected global NumPy
loading, and retrieval wrapper forwarding. The full-corpus RAM diagnostic passed
on the user's CPU job. This wrapper's actual distributed GPU resume has not yet
been run here. Ten-hour full-dataset completion is not established.
