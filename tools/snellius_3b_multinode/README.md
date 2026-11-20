# Snellius: 3B HotpotQA, eight A100s across two nodes, eight-hour job

This package starts a NEW Llama-3.2-3B-Instruct experiment. It does not need your old 1B/8B adapters or outputs. It uses the already prepared HotpotQA SFT examples and the existing IVF-PQ index.

**No job has been submitted for you.** Run the commands below from your laptop and Snellius account. The actual two-node GPU path must pass the job's startup checks on Snellius.

## What the job does

1. Verifies that eight workers occupy two distinct hosts, four GPU workers per host, and runs a cross-node NCCL SUM check.
2. Trains a fresh 3B LoRA adapter for one epoch on the existing 2,000-question SFT preparation (approximately 5,731 nonempty role examples). It is not full-dataset SFT.
3. Saves and reloads a real distributed checkpoint after the first SFT update, checking policy/value equality and restoring optimizer/RNG state.
4. Freezes a copy of the finished SFT adapter as the PPO reference; evaluates the SFT full pipeline on 200 held-out tuning questions.
5. Runs PPO over a deterministic shuffled HotpotQA training pool, for at most one pass and only as far as the time budget permits. All three roles share one adapter. Contriever and the index remain fixed.
6. Reserves 45 minutes for final full-pipeline evaluation and reporting. If insufficient time remains, the summary explicitly marks incomplete evaluation. Slurm enforces the eight-hour hard limit regardless.

One global PPO update has 32 questions (normally four per GPU), each producing rewriter, selector and generator trajectories. Two PPO epochs follow each rollout. SFT global batch is 64 examples. Computation uses a frozen BF16 backbone and FP32 LoRA/value parameters, **not laptop NF4 quantization**; this uses more memory but avoids quantization overhead on A100s. The GPU microbatch is one sequence; this first implementation prioritizes correctness, not maximum utilization.

This remains our shared-policy multi-role PPO adaptation. It does not implement the paper's exact MAPPO algorithm or guarantee its results.

## 1. Extract on your laptop

Save `snellius_3b_multinode.zip` to `~/Downloads`:

```bash
cd ~/Downloads/IR2/MMOA-RAG
unzip -n ~/Downloads/snellius_3b_multinode.zip -d tools/
```

Do not extract this package over the earlier `local_mappo` scripts. It has a separate directory.

## 2. Transfer the required code and data

Run on your laptop. Enter your actual Snellius login name when prompted:

```bash
cd ~/Downloads/IR2/MMOA-RAG
python tools/snellius_3b_multinode/check_transfer.py
read -r -p 'Snellius username: ' SNELLIUS_USER
ssh "${SNELLIUS_USER}@snellius.surf.nl" 'mkdir -p "/scratch-shared/$USER/MMOA-RAG"'
rsync -rtv --partial --info=progress2 \
  --files-from=tools/snellius_3b_multinode/transfer_files.txt \
  ./ "${SNELLIUS_USER}@snellius.surf.nl:/scratch-shared/${SNELLIUS_USER}/MMOA-RAG/"
```

The explicit list transfers prepared HotpotQA data, SQLite, IVF-PQ and original FAISS shards. It excludes your old `outputs/`, base models, archives and embedding tar. Existing files with matching sizes/timestamps are skipped. The original flat shards are needed ONCE to create the directly addressable vector store. The source embeddings are not recomputed.

If you already use a different shared project directory, replace `/scratch-shared/.../MMOA-RAG` consistently. Both nodes must see the same absolute project path.

## 3. Set up Python and download the new model on Snellius

```bash
ssh YOUR_SNELLIUS_USERNAME@snellius.surf.nl
cd "/scratch-shared/$USER/MMOA-RAG"
mkdir -p logs
bash tools/snellius_3b_multinode/setup_env.sh
source .venv-snellius/bin/activate
```

The setup uses conda if available; otherwise it creates a venv using Python 3.10–3.12. If your default Python is older, use `module spider Python`, load an available Python 3.10–3.12 module and rerun. Do not copy the laptop's conda environment to Snellius. Installation requires internet access and enough disk quota. The CUDA 12.6 PyTorch wheel must be supported by the compute-node driver.

If your Hugging Face token is not already configured:

```bash
huggingface-cli login
```

Your account needs access to `meta-llama/Llama-3.2-3B-Instruct`; accept its license on Hugging Face if access is denied. Then download the model and Contriever before the offline GPU job:

```bash
python tools/snellius_3b_multinode/download_models.py
```

## 4. Prepare the original-vector store on a CPU node

The new store is approximately **60.1 GiB extra disk space**, alongside your existing shards. Each row is the original float32 vector for a passage ID. It avoids scanning/reopening all 224 shards each update. It changes vector access, not the reranking method or vector precision.

```bash
cd "/scratch-shared/$USER/MMOA-RAG"
source .venv-snellius/bin/activate
mkdir -p logs
read -r -p 'Snellius project/account code: ' SNELLIUS_ACCOUNT
sbatch --account="$SNELLIUS_ACCOUNT" tools/snellius_3b_multinode/prepare_vectors.sbatch
squeue -u "$USER"
```

Wait for the CPU job to finish successfully. Check its log for `READY` and `PASS prepared data`. This preprocessing job is separate from the eight-hour GPU allocation and has its own CPU credit cost. It requests 16 CPU cores for up to two hours, not eight GPUs. If the store already exists and is complete, skip the conversion and run the CPU preflight in an appropriate CPU allocation. An interrupted conversion deliberately refuses overwrite; inspect and rename its incomplete output before retrying.

## 5. Submit the eight-hour, two-node job

Only after preprocessing succeeds:

```bash
cd "/scratch-shared/$USER/MMOA-RAG"
source .venv-snellius/bin/activate
mkdir -p logs
read -r -p 'Snellius project/account code: ' SNELLIUS_ACCOUNT
sbatch --account="$SNELLIUS_ACCOUNT" tools/snellius_3b_multinode/train_8h.sbatch
squeue -u "$USER"
```

`sbatch` returns a job ID. For example, replace `JOB_ID` below with that actual number:

```bash
tail -f logs/mmoa-3b-JOB_ID.out
```

The allocation is two A100 nodes, four GPUs each, and eight hours. At 128 SBU/A100-hour this is a maximum **8,192 SBUs for the GPU job**, plus preprocessing or other separate jobs. Completion of all HotpotQA questions is not guaranteed within this limit.

The launcher uses one Slurm task/torchrun launcher per node. Each starts four GPU workers. It does not start eight launchers with four children each. The node rank is evaluated inside the per-node wrapper. NCCL network interfaces/InfiniBand are left to the cluster defaults rather than disabled or hardcoded.

## Outputs, checkpoint and resume

Each new job creates `outputs/snellius_3b_JOB_ID/`, including:

- `topology.json`: eight rank/host/GPU assignments.
- `identity.json`: configuration, code/data hashes, model/index file sizes/timestamps, package versions.
- `data_summary.json`: actual retained training count and fixed tuning IDs.
- `resume_check.json`: result of the first SFT checkpoint reload check.
- `sft_adapter/`: new 3B SFT baseline adapter.
- `checkpoint_XXXXXX/adapter/`: trained policy adapter; base model still required.
- `checkpoint_XXXXXX/training.pt`: optimizer, value head, policy/reference tensors, phase/cursors and every rank's RNG state.
- `latest.json`: latest completed checkpoint.
- `updates/`: per-update training metrics and rollouts.
- `sft_predictions.json`, `ppo_step_XXXXXX_predictions.json`: full-pipeline tuning predictions.
- `summary.json`: progress, completed evaluation and paired PPO-versus-SFT EM/F1 intervals.

Checkpoints commit atomically and retain the latest TWO complete checkpoints. The separate SFT adapter is retained. A crash during a rollout restarts from the previous completed update; it does not silently count the unfinished rollout as trained. The package does not save pending rollouts.

To extend/resume the same run in another eight-hour allocation (which costs additional credits):

```bash
cd "/scratch-shared/$USER/MMOA-RAG"
export RUN_DIR="$PWD/outputs/snellius_3b_ORIGINAL_JOB_ID"
export RESUME_RUN=1
read -r -p 'Snellius project/account code: ' SNELLIUS_ACCOUNT
sbatch --account="$SNELLIUS_ACCOUNT" tools/snellius_3b_multinode/train_8h.sbatch
```

Replace `ORIGINAL_JOB_ID`. Same world size, configuration, code and input files are required. A new PPO-step-specific evaluation file prevents stale predictions when extending a run. Unset `RUN_DIR` and `RESUME_RUN` before starting a separate new experiment.

Scratch is temporary, not a durable backup. Copy valuable outputs home or back to your laptop promptly. From your laptop:

```bash
rsync -rtv --partial \
  "YOUR_SNELLIUS_USERNAME@snellius.surf.nl:/scratch-shared/YOUR_SNELLIUS_USERNAME/MMOA-RAG/outputs/snellius_3b_JOB_ID/" \
  ./outputs/snellius_3b_JOB_ID/
```

## Distributed implementation and limitations

This uses explicit synchronous data parallelism rather than wrapping the model in `DistributedDataParallel`. Every worker accumulates local loss divided by the GLOBAL number of examples/trajectories; one NCCL SUM reduction combines gradients before identical optimizer steps. There is no second division by world size. This tolerates different token lengths, numbers of subqueries and uneven last batches without mismatched backward-hook collectives. Policy AND value-head gradients are synchronized; advantage statistics are computed over all workers. Parameter hashes are checked after updates.

For this first version, **one CPU retrieval coordinator on global rank 0 serves all eight workers**, batching their query requests and broadcasting only retrieved top-10 documents. It memory-maps original vectors and loads one IVF-PQ index/Contriever encoder. This intentionally avoids eight duplicate full-corpus searches. It is a potential throughput bottleneck and is not a fully distributed retrieval service. Retrieval time is recorded so that subsequent optimization can be based on measurements.

The PPO reference is a frozen SFT adapter sharing the frozen base; policy/reference switching explicitly restores trainability. Rollout sampling uses the unmodified policy distribution (no temperature/top-p mismatch), includes EOS in the action log probabilities, uses GAE and PPO clipping from the earlier adaptation, and retains the existing author-derived reward penalties. Capped responses are terminal in this adaptation and are recorded. Evaluation is greedy with response limits 256/512/128 for rewrite/select/generate. Training limit is 64 tokens per role. No context is silently truncated; a too-long prompt aborts with an actionable error and preserves the previous checkpoint.

Eight GPUs enable the requested communication test; they do not guarantee eightfold speedup. The shared retriever, variable sequence lengths, CPU coordination and one-sequence GPU microbatches can limit scaling. The eight-hour run is the first actual throughput benchmark for this implementation.

## Sources

- SURF accounting: https://servicedesk.surf.nl/wiki/plugins/viewsource/viewpagesrc.action?pageId=174457578
- SURF partitions: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660209/Snellius+partitions
- SURF shared scratch: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/85295828/Snellius+filesystems
- PyTorch distributed collectives: https://docs.pytorch.org/docs/stable/distributed.html
- PyTorch torchrun: https://docs.pytorch.org/docs/stable/elastic/run
- PyTorch pinned CUDA wheels: https://pytorch.org/get-started/previous-versions/
- Model: https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct

See `VALIDATION.md` for exactly which tests were run and which require Snellius.

Optional CPU distributed check, on an allocated CPU node with this environment:

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  tools/snellius_3b_multinode/test_distributed.py
```

This checks Gloo communication and real tiny-model PPO/checkpoint behavior. The training job separately checks NCCL across the two actual GPU nodes.
