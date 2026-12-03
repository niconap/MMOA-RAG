# run the retrieval after you get the contriever

# gets the train_top_k_docs.jsonl

```bash
sbatch scripts/retrieve_2wiki_ram.sbatch
```

# 

<!-- ```bash
sbatch --export=ALL,MMOA_MODE=subquestions \
  scripts/retrieve_2wiki_ram.sbatch
``` -->

```bash
sbatch scripts/2wiki_prepare.sbatch

python scripts/create_dataset_sft.py 2wikimultihopqa
```



# sft training
```bash
sbatch scripts/ambigqa_sft_full.sbatch
```


# merge models

```bash
mkdir -p author_configs/2wikimultihopqa

python - <<'PY'
from pathlib import Path
import yaml

src = Path("author_configs/hotpotqa/merge.yaml")
dst = Path("author_configs/2wikimultihopqa/merge.yaml")

cfg = yaml.safe_load(src.read_text())

cfg["adapter_name_or_path"] = str(
    Path.cwd() / "outputs/author_mmoa/2wikimultihopqa/sft_full"
)

cfg["export_dir"] = str(
    Path.cwd() / "outputs/author_mmoa/2wikimultihopqa/sft_merged"
)

dst.write_text(yaml.safe_dump(cfg, sort_keys=False))

print(dst.read_text())
PY
```


```bash
sbatch scripts/ambigqa_merge.sbatch

sbatch scripts/2wiki_ppo_resume_full.sbatch
```



htopotqa resume ppo running now
2wiki_sft running
ambigqa need to mergeIR2.2026,ai!