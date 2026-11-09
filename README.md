# MMOA-RAG

This repository contains the code for MMOA-RAG, a system for multi-modules optimization involving Query Rewriter, Retriever, Selector and Generator. The code is organized into several components that facilitate the deployment, training, and evaluation of the RAG system.

Paper: [Improving Retrieval-Augmented Generation through Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2501.15228)

## Table of Contents

- [Computational Resource Requirements](#computational-resource-requirements)
- [Deploying the Retrieval Model](#deploying-the-retrieval-model)
- [Getting the SFT and MAPPO Training Data](#getting-the-sft-and-mappo-training-data)
- [Warm Start for RAG System](#warm-start-for-rag-system)
- [Multi-Agent Optimization for RAG System](#multi-agent-optimization-for-rag-system)
- [Evaluation](#evaluation)
- [Others](#others)

## Computational Resource Requirements

We used two servers, each equipped with 8 A800 GPUs (each with 80GB of memory), for training MMOA-RAG. One server was dedicated to deploying the retrieval model, while the other was used for training MARL.

Why is a separate machine needed to deploy the retrieval model? During the MARL training process, updates to the Query Rewriter are involved, and it is necessary to obtain Top-k documents in real-time during Rollout. This requires high real-time performance from the retrieval model. Therefore, we deployed the retrieval model on a separate machine using Faiss and leveraged GPU acceleration to ensure fast retrieval results.

## Deploying the Retrieval Model

The retrieval models are deployed using a specialized machine due to the multi-modules optimization that involves the training of the Query Rewriter.

The retrieval scripts use `facebook/contriever`. They download it from Hugging Face on first use, so make sure the machine running the index job can access Hugging Face or has the model in its Transformers cache. Set `CONTRIEVER_MODEL` to use a local model directory instead.

The passage corpus and index are large files and are not included in this repository. Store them under `data/`:

```text
MMOA-RAG/
├── data/
│   ├── psgs_w100.tsv
│   └── wikipedia.contriever
└── ...
```

Download the Wikipedia passage corpus from the AmbigQA/DPR data release and decompress it:

```bash
cd "$HOME/MMOA-RAG"
mkdir -p data
wget -c https://nlp.cs.washington.edu/ambigqa/data/psgs_w100_20200201.tsv.gz \
  -O data/psgs_w100_20200201.tsv.gz
gzip -t data/psgs_w100_20200201.tsv.gz
gunzip data/psgs_w100_20200201.tsv.gz
mv data/psgs_w100_20200201.tsv data/psgs_w100.tsv
```

The TSV is only the passage collection; the FAISS index must be built separately. First, install the project dependencies and activate the environment you will use for indexing:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Snellius, submit the test job first. It indexes 10,000 passages and writes `data/wikipedia.test.contriever` without replacing the full index:

```bash
cd "$HOME/MMOA-RAG"
sbatch scripts/test_contriever_index.slurm
```

After the test completes successfully, submit the full index job from the repository root:

```bash
cd "$HOME/MMOA-RAG"
sbatch scripts/build_contriever_index.slurm
```

The full job uses one A100 GPU, 8 CPUs, 120 GiB RAM, and up to 48 hours. It writes `data/wikipedia.contriever`; allow ample free disk space for the index (the generated index can be tens of gigabytes). The Slurm scripts use `SLURM_SUBMIT_DIR`, so submit them while your current directory is the repository root. Monitor and check the job with:

```bash
squeue --me
tail -f contriever-index-<job-id>.out
sacct -j <job-id> --format=JobID,State,ExitCode,NodeList -P
```

The index uses inner-product search and the same mean-pooling implementation as the retrieval scripts. Build it with the same model used for queries; do not substitute another embedding model. You can also build locally with `build_contriever_index.py`; pass `--device cpu` to use CPU instead of GPU, though indexing the full collection will take substantially longer.

Once the full job completes, verify the expected file exists:

```bash
test -s data/wikipedia.contriever && ls -lh data/wikipedia.contriever
```

To deploy the retrieval model, execute the following:

1. Ensure the code in `./flask_server.py` is properly configured.
2. Start the retrieval model API by running in one server:
   ```bash
   bash run_server.sh
   ```

## Getting the SFT and MAPPO Training Data
To generate the training data for SFT and MAPPO processes, follow these steps:

Run the following script to obtain the SFT training data:
   ```bash
   python qr_s_g_sft_data_alpaca.py
   ```

Run the following script to get the MAPPO training data for each dataset:
   ```bash
   python get_ppo_data_alpaca.py
   ```

**We developed the code of MAPPO to joint optimizing multiple modules in RAG system based on [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory), and the core code can be seen at:**
   ```bash
   ./LLaMA-Factory/src/llamafactory/train/ppo/trainer_qr_s_g.py
   ```

## Warm Start for RAG System
To warm start multiple modules in the RAG system using SFT, execute:
   ```bash
   bash LLaMA-Factory/run_sft.sh
   ```

## Multi-Agent Optimization for RAG System
To perform joint learning of the multiple modules in the RAG system using MAPPO, run the following command in another server:
   ```bash
   bash LLaMA-Factory/run_mappo.sh
   ```

## Evaluation
Evaluate the performance of the RAG system by executing:
   ```bash
   CUDA_VISIBLE_DEVICES=0 python evaluate_qr_s_g.py
   ```

## Others
Create necessary directories: 
1. `./data` for storing data sets. For example, `./data/ambigqa` is used to save the AmbigQA dataset.

2. `./models` for saving checkpoints of the retrieval model and LLMs.
