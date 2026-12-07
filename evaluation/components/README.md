# Component evaluation

### Paired rewriter and document-selector experiments

Run both Slurm launchers from the repository root. The following example evaluates a
completed 2WikiMultihopQA checkpoint, then runs the selector on the same dataset.
Set `REWRITER_JOB_ID` to the submitted job ID and start the selector after the rewriter finishes.

```bash
DATASET=2wikimultihopqa \
PPO_ADAPTER=outputs/2wikimultihopqa_3b_specific_29597609/checkpoint_000424 \
sbatch evaluation/components/experiment_rewriter.sbatch

REWRITER_JOB_ID=12345678  # Replace with the completed rewriter job ID.
DATASET=2wikimultihopqa \
sbatch evaluation/components/experiment_selector.sbatch "outputs/2wikimultihopqa_rewriter_${REWRITER_JOB_ID}"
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
sbatch evaluation/components/experiment_generator.sbatch outputs/hotpotqa_rewriter_29660221
```

The generator inherits the checkpoint and dataset from the rewriter run. Use the
same checkpoint override variables as the selector to compare different weights.
The evaluation JSON needs a reference `answer` string or an `answers` list of
acceptable strings. The report gives normalized exact match and token F1 for
each checkpoint, with paired differences and 95% bootstrap confidence intervals.
Set `MAX_NEW_TOKENS` to override the shared 128-token decoding budget.

Results and the resolved run configuration are saved in
`outputs/generator_<job_id>/`. Follow progress in `logs/generator-<job_id>.out`.

