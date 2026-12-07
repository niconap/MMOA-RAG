# MMOA-RAG

MMOA-RAG trains and evaluates a query rewriter, retriever, document selector, and answer generator. The repository includes our local 1B and 8B HotpotQA runs, 3B Snellius runs for HotpotQA, AmbigQA, and 2WikiMultihopQA, and an author-aligned 3B run based on [the MMOA-RAG paper](https://arxiv.org/abs/2501.15228). The local and Snellius trainers under `training/` use a shared-policy PPO adaptation. The author-aligned LLaMA-Factory workflow has its own configs and runbook.

## Set up the checkout

Run every command and submit Slurm jobs from the directory containing this README and `.git`.

```bash
cd "$(git rev-parse --show-toplevel)"
mkdir -p models outputs reports logs/{preparation,sft,ppo,eval}
```

The tracked `data` symlink points at the original Snellius dataset store. Elsewhere, point it at your own copy of the prepared data or replace it with a local directory. Some existing Snellius checkouts also symlink `models`, `outputs`, `reports`, `logs`, and the virtual environment. Check where those links point before starting a run. Dataset files, model weights, FAISS shards, and run directories are stored outside Git.

| Asset | Expected location |
|---|---|
| Train, tuning, and held-out evaluation splits | `data/{hotpotqa,ambigqa,2wikimultihopqa}/{train,tuning,eval}.json` |
| HotpotQA prompt templates and 2,000-question SFT preparation | `data/hotpotqa/pilot/` and `data/hotpotqa/sft_2000/` |
| Exact Contriever index and passage lookup | `data/wikipedia/contriever_shards/` and `data/wikipedia/passages.sqlite` |
| Approximate FAISS index and original vectors for 3B reranking | `data/wikipedia/contriever_ivfpq/` and `data/wikipedia/rerank_vectors/` |
| Base models and tokenizers | `models/Llama-3.2-1B-Instruct`, `models/Llama-3.2-3B-Instruct`, and `models/Meta-Llama-3-8B-Instruct` |
| Contriever encoder | `models/contriever` for cluster jobs, or cached `facebook/contriever` for local runs |

The indexes and SQLite database must use the same passage IDs. If you have the
original Contriever embeddings and passage TSV, these commands recreate the
sharded index and passage lookup in their standard locations. Run them in the
local or Snellius environment below, using a fresh data directory.

```bash
python -m evaluation.paired.vendor.contriever_local prepare
python -m evaluation.paired.vendor.contriever_local build-db
python -m retrieval.indexing.contriever_ivfpq --threads 16 --seed 42 build \
  --output data/wikipedia/contriever_ivfpq --nlist 4096 --pq-bytes 64 --sample-size 200000
```

The [HotpotQA 3B runbook](training/snellius/hotpotqa_3b/README.md#3-prepare-the-original-vector-store-on-a-cpu-node)
covers building the original-vector store from the exact shards. For the
standalone flat index builder, run `python -m retrieval.indexing.build_contriever_index --help`.

### Local Python environment

Use Python 3.11 and a PyTorch 2.7.1 CUDA build supported by your GPU and driver. The local MAPPO run used PyTorch 2.7.1+cu128 and bitsandbytes 0.48.1. Install PyTorch from its matching wheel index, then the remaining packages:

```bash
conda create -n mmoa-rag python=3.11 pip
conda activate mmoa-rag
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r training/snellius/hotpotqa_3b/requirements.txt bitsandbytes==0.48.1
python -m pip check
```

The 1B runbook uses a separate environment. Create it with `conda create -n mmoa-rag-1b --clone mmoa-rag` or activate the same dependency set in your existing 1B environment. Download the gated Llama models with an authorized Hugging Face account and place them at the paths above before offline runs.

### Snellius Python environment

On Snellius, load the same Python module the jobs use and set `VENV` to an absolute path on shared storage. You can point it at the existing `mmoa-rag-py311` environment if you have access. For a fresh environment:

```bash
module load 2023 Python/3.11.3-GCCcore-12.3.0
export VENV="$PWD/.venv-snellius"
bash training/snellius/hotpotqa_3b/setup_env.sh
"$VENV/bin/python" -m pip install pyarrow==17.0.0
"$VENV/bin/python" training/snellius/hotpotqa_3b/download_models.py
```

Submit jobs with your Slurm account and a suitable partition. The job files specify the original Snellius partitions and resource requests. Supply `VENV` when submitting if your environment lives outside the default. The [author-aligned workflow](reproduction/author_3b/README.md) uses a separate LLaMA-Factory environment.

## Reproduce the runs

| Workflow | Start here |
|---|---|
| HotpotQA local 1B SFT, PPO, and paired evaluation | [1B runbook](docs/local_1b.md) |
| HotpotQA local 8B SFT, PPO, and paired evaluation | [8B runbook](docs/local_8b.md) |
| HotpotQA 3B on Snellius | [Vector prep and four-A100 training](training/snellius/hotpotqa_3b/README.md) |
| Independent AmbigQA and 2WikiMultihopQA 3B SFT and PPO | [Dataset prep, 2Wiki teacher job, and training](training/snellius/dataset_specific_3b/README.md) |
| Author-aligned 3B SFT, merge, PPO, and evaluation | [LLaMA-Factory reproduction](reproduction/author_3b/README.md) |
| Paired rewriter, selector, and generator evaluation | [Component evaluation runbook](evaluation/components/README.md) |
| Local fixed-question SFT-versus-PPO comparison | [Paired evaluation runbook](evaluation/paired/README.md) |

The A100 benchmark launcher is `benchmarks/benchmark_mappo_a100.slurm`. Pass `--help` to `benchmarks/benchmark_mappo_a100.py` for its model, corpus, and rollout options.

For a quick CPU check, run the following in the applicable Python environment. Each trainer's tests run in its own process because the trainers have their own modules named `core`, `engine`, and `retrieval`.

```bash
python -m evaluation.paired.test_metrics
python training/local/mappo_1b/test_local.py
python training/local/mappo_8b/test_local.py
python training/snellius/dataset_specific_3b/test_preparation.py
python training/snellius/hotpotqa_3b/test_local.py
```

### Repeat the evaluations from saved runs

The repository includes launchers for two distinct AmbigQA evaluations. The first compares full pipelines from the dataset-specific training run on all 2,002 questions. The second swaps each role independently using the author-aligned checkpoint. Replace the run IDs if your artifacts use different directories.

```bash
SOURCE_RUN=outputs/ambigqa_3b_specific_29597603 CHECKPOINT=checkpoint_000388 \
  sbatch evaluation/ambigqa/evaluate.sbatch

PRIOR_RUN=outputs/hotpotqa_rewriter_29861980/identity.json
"$VENV/bin/python" -m evaluation.components.experiment_ambigqa_components \
  --prior-run "$PRIOR_RUN" --validate-only
sbatch evaluation/components/experiment_ambigqa_components.sbatch \
  --prior-run "$PRIOR_RUN" --smoke --output outputs/ambigqa_components_smoke
```

The component analysis uses the author AmbigQA merged SFT model and PPO `checkpoint-74` recorded in the prior rewriter run's identity. It checks the raw validation annotations at `data/raw/ambigqa/validation.parquet`. The smoke job reproduces the saved 32-question comparison. For all 2,002 questions, omit `--smoke`, use a fresh output directory, and request a longer Slurm allocation, for example `sbatch --time=04:00:00`. Both AmbigQA workflows score the existing comma-joined NQ references using EM and token F1.

### Resume an earlier run

Start fresh runs and evaluations in new output directories. Older checkpoint and partial evaluation fingerprints include absolute source paths. To resume those jobs in place, use the original checkout at the path recorded in `identity.json`, with its original environment, data, and worker count. Full historical evaluations can read completed checkpoints from the new layout when their recorded files and checksums are available. Keep Git history available for evaluation provenance checks on moved source.

## Repository layout

- `training/` contains local and Snellius training code, configurations, tests, and launchers.
- `evaluation/` contains component, paired, and full-split AmbigQA evaluation.
- `retrieval/` contains indexing, dataset retrieval preparation, and diagnostics.
- `reproduction/author_3b/` contains the author-aligned jobs, configs, and setup helpers.
- `benchmarks/` and `experiments/` contain the A100 benchmark and historical pilot code and outputs.
- `LLaMA-Factory/` contains the active custom PPO trainer and its framework. `external/` contains the external query-rewriting project.
