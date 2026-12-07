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

### Paired rewriter and document-selector experiments

Run both Slurm launchers from the repository root. The following example evaluates a
completed 2WikiMultihopQA checkpoint, then runs the selector on the same dataset.
Replace `<rewriter_job_id>` with the submitted job ID and start the selector after
the rewriter finishes.

```bash
DATASET=2wikimultihopqa \
PPO_ADAPTER=outputs/2wikimultihopqa_3b_specific_29597609/checkpoint_000424 \
sbatch scripts/experiment_rewriter.sbatch

DATASET=2wikimultihopqa \
sbatch scripts/experiment_selector.sbatch outputs/2wikimultihopqa_rewriter_<rewriter_job_id>
```

- `DATASET=hotpotqa` and `DATASET=2wikimultihopqa` default to their repository
  evaluation splits and supporting-fact annotations. The 2Wiki preset reads
  Parquet with PyArrow. For another dataset, set `QUESTIONS` to the evaluation
  JSON and `ANNOTATIONS` to JSON or Parquet with gold supporting-page labels.
- Evaluation JSON is a list of rows with a question ID and `question`.
  Annotation rows must match those IDs and question texts. Use `gold_pages`
  for a list of page titles or `supporting_facts` for title and sentence-index
  pairs. For example, `{"id":"q1","question":"Who directed the film?","gold_pages":["Example film"]}`.
  AmbigQA answer annotations require a separate gold-page file for this metric.
- For a native training run, set `PPO_ADAPTER` to a completed checkpoint or its
  `adapter/` directory. For an exported adapter, also set `MERGED_SFT_MODEL`
  to its merged SFT base and `TRAINING_QUESTIONS` to the original training
  split JSON. Set `PILOT` to override the prompt directory.
- The rewriter launcher also accepts `DB`, `INDEX_DIR`, `IVFPQ_DIR`,
  `RETRIEVER_MODEL`, and `NPROBE`. Set `IVFPQ_DIR=` to use exact retrieval.
  Passage IDs in the index must match the passage database.
- The selector inherits the dataset and checkpoint from the completed rewriter
  run. Set `PPO_ADAPTER` to evaluate another checkpoint against the same fixed
  candidates. `CANDIDATE_VARIANT=sft` is the default; use `ppo` to give both
  selectors the PPO rewriter's candidates.
- Both runs save resolved inputs, fingerprints, and dependency versions in
  `identity.json`, alongside `per_question.json` and `summary.json`. Use
  `OUTPUT` to choose a directory. Slurm progress logs are
  `logs/rewriter-<job_id>.out` and `logs/selector-<job_id>.out`; selector results
  default to `outputs/selector_<job_id>/`.

### Paired answer-generator experiment

Start with a completed rewriter run. By default, both generator checkpoints see
the same question and the same ten passages from the SFT rewriter. Gold answers
are used for scoring. To test with filtered evidence, set `SELECTOR_RUN` to a
completed selector run from the same rewriter run. Set `SELECTOR_VARIANT=sft`
(the default) or `ppo` to choose whose selection both generators receive. Set
`CANDIDATE_VARIANT` to match the selector run if it used PPO-rewriter candidates.
An empty selection gives both generators the question alone.

```bash
sbatch scripts/experiment_generator.sbatch outputs/hotpotqa_rewriter_29660221
```

The generator inherits the checkpoint and dataset from the rewriter run. Use the
same checkpoint override variables as the selector to compare different weights.
The evaluation JSON needs a reference `answer` string or an `answers` list of
acceptable strings. The report gives normalized exact match and token F1 for
each checkpoint, with paired differences and 95% bootstrap confidence intervals.
Set `MAX_NEW_TOKENS` to override the shared 128-token decoding budget.

Results and the resolved run configuration are saved in
`outputs/generator_<job_id>/`. Follow progress in `logs/generator-<job_id>.out`.

## Others
Create necessary directories: 
1. `./data` for storing data sets. For example, `./data/ambigqa` is used to save the AmbigQA dataset.

2. `./models` for saving checkpoints of the retrieval model and LLMs.

