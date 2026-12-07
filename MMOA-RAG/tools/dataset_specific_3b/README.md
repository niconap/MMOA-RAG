# Separate dataset-specific 3B SFT and PPO on Snellius

This package creates independent AmbigQA and 2WikiMultihopQA experiments. Each starts from `models/Llama-3.2-3B-Instruct`, trains a fresh LoRA policy on its own SFT examples, freezes that SFT policy as its reference, then runs PPO on its own clean training pool. It does not load HotpotQA adapter weights or overwrite the HotpotQA code/run.

The distributed trainer is a fork of the existing shared-policy multi-role PPO adaptation, NOT exact paper MAPPO. Four A100 workers run on one node. Rank 0 holds the original float32 vectors and read-only SQLite snapshot in CPU RAM. IVF-PQ remains nprobe=1024, candidates=2000 by the existing config; check generated configs if yours differ. Prompt text is extracted from the existing HotpotQA pilot for consistency; its examples are not used as training examples in these runs.

## Data and supervision

- AmbigQA: existing 9,536 train / 500 tuning / 2,002 evaluation rows; choose 2,000 eligible train questions matched to the external AmbigQA rewrite pairs.
- 2Wiki: existing 166,454 train / 1,000 tuning / 12,576 evaluation rows; labelled dev is the evaluation split, NOT the answer-less test split. Choose 2,000 questions with structurally valid synthetic rewrites from up to 2,500 deterministic train candidates.
- Training is deduplicated and filtered against tuning and evaluation by ID and normalized question before selecting SFT questions; counts can decrease.
- AmbigQA keeps your existing comma-joined `nq_answer` policy. Its EM/token-F1 and rewards are an adaptation, NOT the official ambiguity-aware benchmark. Original annotation files are untouched.
- For 2Wiki, a frozen, unadapted base 3B model generates rewrites from QUESTION ONLY. It never sees the reference answer, context, evidences, or supporting facts. No teacher API or HotpotQA adapter is used. These are synthetic labels, not released author annotations or guaranteed correct decompositions. Inspect the saved teacher outputs for semantic quality.
- Selector labels use the same author lexical-match helper as the previous HotpotQA preparation, with the question used for yes/no answers. These are weak labels, not gold relevance judgments.
- Generator targets are the dataset's existing answer strings.
- SFT produces three role examples per retained question. Empty selector targets are excluded during training. Questions whose nonempty role examples exceed 4096 tokens are dropped as a complete group and reported, never silently truncated.
- Full-pool PPO follows one SFT epoch on ~2,000 questions. This is not full-dataset SFT.

## Install

Copy the zip to `/gpfs/home1/scur0937/whole`, then:

```bash
cd /gpfs/home1/scur0937/whole
unzip -n dataset_specific_3b.zip -d tools/
mkdir -p logs
module load 2023 Python/3.11.3-GCCcore-12.3.0
/scratch-shared/scur0937/mmoa-rag-py311/bin/python tools/dataset_specific_3b/test_preparation.py
```

No pip upgrade is needed. The prepared JSON files are used directly, not Parquet. Do not edit or re-extract Python files in this package once a run starts: the trainer fingerprints its code for resume safety.

Prerequisites reused from your current project:
- `tools/snellius_3b_multinode/config.json` with valid model/index/database paths;
- `data/hotpotqa/pilot/{sft_train.json,sft_audit.json,questions.json}` for prompt templates only;
- `qr_s_g_sft_data_alpaca.py` in the project root, containing the three author labeling helper functions;
- existing dataset train/tuning/eval JSON and AmbigQA rewrite pairs;
- the prepared vector store, IVF-PQ index and passages database.

## 1. Seed both preparations (CPU, no model loaded)

```bash
/scratch-shared/scur0937/mmoa-rag-py311/bin/python \
  tools/dataset_specific_3b/prepare.py seed --dataset ambigqa
/scratch-shared/scur0937/mmoa-rag-py311/bin/python \
  tools/dataset_specific_3b/prepare.py seed --dataset 2wikimultihopqa
```

Run seed ONCE. It refuses to overwrite an existing configuration/preparation. Outputs are the two dataset configs under `tools/dataset_specific_3b/` and new directories `data/<dataset>/sft_dataset_specific_2000/`.

## 2. Prepare AmbigQA retrieval and SFT data

```bash
sbatch --export=ALL,DATASET=ambigqa tools/dataset_specific_3b/prepare.sbatch
```

This CPU job uses the rome partition, 16 CPUs and 128G RAM. Watch `logs/sft-data-JOBID.out` and `.err`. Completion prints a preparation report and `"PASS": true` with SFT/PPO counts. RAM initialization occurs once per process, and already completed merged retrieval records can be reused if the job is interrupted; malformed partial records fail explicitly rather than being silently ignored.

## 3. Generate 2Wiki rewrites, then retrieve and prepare SFT

```bash
sbatch tools/dataset_specific_3b/teacher.sbatch
```

This uses one A100 for up to two hours. Wait for success. Invalid JSON and capped generations are excluded; the stage fails if there are fewer than 2,000 accepted targets. Existing completed outputs are reused when rerunning the same job script. A structural PASS is not a semantic-quality guarantee.

Inspect a sample of generated rewrites:

```bash
/scratch-shared/scur0937/mmoa-rag-py311/bin/python - <<'PY'
import json
from itertools import islice
from pathlib import Path
p = Path('data/2wikimultihopqa/sft_dataset_specific_2000/teacher_outputs.jsonl')
with p.open() as f:
    accepted = (r for r in map(json.loads, f) if r['accepted'])
    for r in islice(accepted, 20):
        print('\nQUESTION:', r['question'])
        print('QUERIES:', r['subqueries'])
PY
```

Then:

```bash
sbatch --export=ALL,DATASET=2wikimultihopqa tools/dataset_specific_3b/prepare.sbatch
```

Do not launch training until this dataset's preparation and validation pass. Preparation reports include provenance and file hashes. Keep the teacher outputs for audit.

## 4. Launch each independent SFT→PPO run

Use after its CPU preparation passes, not before. The scripts request one node with four A100s, 32 CPUs, 480G RAM and 24 hours. Your allocation must permit this duration. These are two independent jobs: submitting both may consume eight GPUs if they run concurrently. They do NOT communicate with each other.

```bash
sbatch --export=ALL,DATASET=ambigqa,SOURCE_RUN= \
  tools/dataset_specific_3b/train_24h.sbatch
sbatch --export=ALL,DATASET=2wikimultihopqa,SOURCE_RUN= \
  tools/dataset_specific_3b/train_24h.sbatch
```

Each fresh run first trains its own SFT adapter, measures the SFT baseline on 200 held-out tuning questions, then starts PPO and saves distributed checkpoints. Final evaluation also uses those tuning questions for paired comparison. The full evaluation split is excluded from training but is not scored by this script; reserve it for a separate final evaluation.

Runs are saved under `outputs/ambigqa_3b_specific_JOBID` and `outputs/2wikimultihopqa_3b_specific_JOBID`.

## 5. Resume an unfinished run

Use ONLY a source run created by this package for the SAME dataset. Replace `JOBID` with its actual job number. Wait for the previous job to stop and finish checkpoint writing. Do not submit concurrent continuations from the same source unless intentionally branching an experiment.

```bash
sbatch \
  --export=ALL,DATASET=2wikimultihopqa,SOURCE_RUN=/gpfs/home1/scur0937/whole/outputs/2wikimultihopqa_3b_specific_JOBID \
  tools/dataset_specific_3b/train_24h.sbatch
```

The script copies the source run to a new output directory and restores the latest committed checkpoint, optimizer, reference, RNG state and cursors. It can resume incomplete SFT, baseline evaluation or PPO. It does not resume HotpotQA or change dataset identity. Resume mismatches fail. Preserve the original source run.

Both the Slurm limit and internal deadline are 24 hours. Training reserves 45 minutes for evaluation and checkpoint margin, and stops early if it finishes one pass. Changing only `sbatch --time` does not change the internal deadline.

## Runtime expectations

At the measured HotpotQA 29.37 s / 32 questions, one PPO pass alone extrapolates to ~2.4 hours for AmbigQA and ~42.4 hours for 2Wiki before deduplication. These are not dataset-specific measurements: sequence lengths, rewriting and hardware contention can change them. SFT, initialization and evaluation add time. A 24h job should not be advertised as sufficient for full 2Wiki; resume it. Do not equate completion with improved held-out accuracy.

## Validation performed here

Python compilation, shell syntax and CPU tests for split leakage/deduplication, teacher-output parsing and a synthetic end-to-end preparation are checked locally. Actual dataset files, local 3B weights and Snellius GPU execution are unavailable in this workspace. The jobs therefore validate real data/token alignment/context sizes before training. No Snellius jobs have been submitted by this package author.
