# RQ4: Short-form and Long-form Question Answering

This directory contains the experimental pipeline developed
to investigate the performance of MMOA-RAG on datasets
with different answer lengths.

## Experiments

- Cross-dataset evaluation of AmbigQA-trained SFT and PPO
  checkpoints on ASQA and TriviaQA.
- Dataset-specific SFT and PPO training on ASQA.
- Evaluation of ASQA-trained checkpoints on ASQA.
- Generator prompt and maximum generation length ablations.
- Offline analysis of the generator length penalty.

## Evaluation datasets

- ASQA: 948 development questions.
- TriviaQA: 9,955 questions after overlap filtering
  and deduplication.

## Evaluation pipeline

The pipeline includes the Query Rewriter, Contriever
Retriever, Selector and Generator.

The retrieval configuration uses:

- Top-k: 10 documents.
- IVF-PQ nprobe: 1024.
- Exact reranking candidates: 2000.

Generation uses greedy decoding and the original
author-aligned prompts in the baseline configuration.

## Required resources

The following resources must be available locally:

- Llama-3.2-3B-Instruct checkpoints.
- Contriever model.
- Wikipedia IVF-PQ index.
- Exact reranking vectors.
- Wikipedia passage database.
- Formatted evaluation datasets.

Resource paths can be configured through
MMOA_RETRIEVAL_CONFIG.

Model checkpoints can be configured through
MMOA_SFT_PATH and MMOA_PPO_PATH.

## Running evaluation

Run the following commands from the repository root.
Replace the example paths with your local paths.

    export VENV=/absolute/path/to/evaluation/environment
    export MMOA_RETRIEVAL_CONFIG=/absolute/path/to/retrieval_config.json
    export MMOA_TRAINING_DATASET=ambigqa
    export MMOA_SFT_PATH=/absolute/path/to/sft_merged
    export MMOA_PPO_PATH=/absolute/path/to/checkpoint-74

    sbatch evaluation/cross_dataset/aligned_experiment_single_node.sbatch \
        /absolute/path/to/asqa_formatted.json \
        baseline \
        /absolute/path/to/results

For ASQA-trained models, set MMOA_TRAINING_DATASET=asqa
and use the corresponding merged SFT model and PPO
checkpoint-33.

Use a separate output directory for each experiment.

## ASQA training

Training configurations are located in:

    reproduction/author_3b/configs/asqa/

Training jobs are located in:

    reproduction/author_3b/jobs/

ASQA contains 4,353 training examples. Four examples
were excluded because their question keys collide
after removing spaces, leaving 4,349 examples.

The filtering procedure is implemented in:

    reproduction/author_3b/scripts/filter_asqa.py

The ASQA retrieval preparation script is located in:

    retrieval/preparation/prepare_asqa_retrieval_ram.py

The SFT dataset additionally includes 37,088
query-rewriting examples originating from HotpotQA.

## Results and statistical analysis

The evaluation scripts compute answer-level metrics,
generation statistics, pipeline diagnostics and paired
bootstrap confidence intervals.

The analysis uses 10,000 bootstrap repetitions
with random seed 42.

## Reproducibility status

The experiments were developed and executed on Snellius.
The scripts have subsequently been reorganized into
this repository structure.

Full end-to-end execution of the reorganized repository
has not yet been verified.

Model weights, retrieval resources and generated
training datasets are not included in Git.

Additional preprocessing documentation, notebooks
and final experimental results will be added later.
