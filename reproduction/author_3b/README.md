# Author-aligned 3B training

This workflow uses the custom PPO trainer shipped in `LLaMA-Factory/src/llamafactory/train/ppo/trainer_qr_s_g.py`, Llama-3.2-3B-Instruct, and IVF-PQ retrieval with vector reranking. Run all commands from the Git root. The full-job YAML files under `reproduction/author_3b/configs/` preserve the training presets for each dataset.

For the shared reward comparison, see the [AmbigQA F1 versus F2 experiment](reward_experiment.md).

## Environment and inputs

On Snellius, install the in-tree LLaMA-Factory into its own environment. The full jobs default to `.venv-mmoa`. You can override the path with `AUTHOR_VENV`.

```bash
module load 2023 Python/3.11.3-GCCcore-12.3.0
export AUTHOR_VENV="$PWD/.venv-mmoa"
python3 -m venv "$AUTHOR_VENV"
source "$AUTHOR_VENV/bin/activate"
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu126
python -m pip install -c configs/constraints.txt -e ./LLaMA-Factory \
  faiss-cpu==1.8.0.post1 pyarrow==17.0.0 fschat scikit-learn
python -m pip check
mkdir -p logs/{preparation,sft,ppo,eval}
```

Set `MMOA_DATA_ROOT` to the directory containing prepared author data, or use the default `data/prepared`. In addition to the base model and retrieval assets in the [root README](../../README.md), data preparation uses `hotpotqa/rewrite_pairs_clean.json` and `hotpotqa/rewritten_top_k_docs.jsonl` under that directory. Use the original snapshots to repeat the run. The job files expect the Wikipedia vector and passage paths in `training/snellius/hotpotqa_3b/config.json`.

## Prepare and register data

The following example uses HotpotQA. Wait for each job to succeed before submitting the following stage.

```bash
export MMOA_DATA_ROOT="$PWD/data/prepared"
mkdir -p "$MMOA_DATA_ROOT"
sbatch retrieval/preparation/retrieve_hotpotqa_ram.sbatch
# After retrieval has produced hotpotqa/train_top_k_docs.jsonl:
sbatch reproduction/author_3b/jobs/prepare_hotpotqa_training.sbatch
```

After preparation, register the resulting Alpaca-format data for the checked-in full-job configs. Change `dataset` for another dataset.

```bash
dataset=hotpotqa
prepared="$MMOA_DATA_ROOT/$dataset"
python reproduction/author_3b/scripts/configure.py --register-only \
  --dataset "$dataset" --base-model models/Llama-3.2-3B-Instruct \
  --sft-json "$prepared/${dataset}_train_sft_qr_selector_generator_data.json" \
  --ppo-json "$prepared/${dataset}_train_ppo_selector_generator_data.json" \
  --answers-jsonl "$prepared/train_top_k_docs.jsonl"
```

## Train and evaluate

Use the row for your dataset. Paths are relative to the repository root. Start the next job only after the previous job's outputs are complete.

| Stage | HotpotQA | AmbigQA | 2WikiMultihopQA |
|---|---|---|---|
| RAM retrieval under `retrieval/preparation/` | `retrieve_hotpotqa_ram.sbatch` | `retrieve_ambigqa_ram.sbatch` | `retrieve_2wiki_ram.sbatch` |
| Training data under `reproduction/author_3b/jobs/` | `prepare_hotpotqa_training.sbatch` | `ambigqa_prepare.sbatch` | `2wiki_prepare.sbatch` |
| SFT under `reproduction/author_3b/jobs/` | `sft_full.sbatch` | `ambigqa_sft_full.sbatch` | `2wiki_sft_full.sbatch` |
| Merge under `reproduction/author_3b/jobs/` | `merge_sft.sbatch` | `ambigqa_merge.sbatch` | `2wiki_merge.sbatch` |
| PPO under `reproduction/author_3b/jobs/` | `ppo_resume_full.sbatch` | `ambigqa_ppo_resume_full.sbatch` | `2wiki_ppo_resume_full.sbatch` |

```bash
sbatch reproduction/author_3b/jobs/sft_full.sbatch
# After SFT completes:
sbatch reproduction/author_3b/jobs/merge_sft.sbatch
# After the merged model is ready:
sbatch reproduction/author_3b/jobs/ppo_resume_full.sbatch
```

The PPO launcher starts and probes a CPU retriever, then starts PPO from the merged SFT model or continues the latest complete PPO checkpoint. Outputs are under `outputs/author_mmoa/<dataset>/`. The bundled HotpotQA and AmbigQA evaluation jobs are `hotpotqa_evaluate.sbatch` and `ambigqa_authors_eval.sbatch` in the same jobs directory. Review their checkpoint paths before submission.

`scripts/install.py` is for installing the author trainer into a separate compatible LLaMA-Factory checkout. This checkout already includes the active trainer. The legacy PPO launcher generator under `ppo_resume/` expects the original coordinated job templates, which are external to this checkout. Use the checked-in full PPO launchers above for the three datasets.
