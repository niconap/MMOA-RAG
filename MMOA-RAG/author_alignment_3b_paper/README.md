# MMOA-RAG 3B / fast Contriever / paper-priority overlay

This overlay is adapted to the user's `myversion(1).zip` and upgrades the previous
`mmoa_author_alignment.zip` overlay. It **does not** contain models, the 21M-passages
Wikipedia index, or the full author training datasets. The bundled code does **not**
replace the original MMOA-RAG architecture: the authors' three-agent PPO trainer
in `LLaMA-Factory/` remains the training entry point.

## Decision policy

1. **Backbone:** explicitly use `Llama-3.2-3B-Instruct`, a user-directed change from
   the paper's 8B backbone. Do **not** reuse 8B adapters or checkpoints.
2. **Retriever:** reuse the existing user's `tools/snellius_3b_multinode/retrieval.py`
   (CPU Contriever, IVF-PQ nearest-candidate search with original-vector exact rerank).
   This approximates original exact Contriever top-10; benchmarked ~92.5% top-10
   overlap at `nprobe=1024, candidates=2000` on a small fixed query set.
3. **Hyperparameters:** paper Table 6 wins when it specifies a value, otherwise use
   the authors' released trainer/YAML, otherwise inherited TRL 0.9.6 defaults.
4. **Original PPO trainer:** no new PPO optimization code was invented. Only patch
   paper's beta interval, pin already matching TRL defaults explicitly, and preserve
   minimal portability adjustments (gold file path + retrieval endpoint).

## Paper Table 6 configuration and exact implementation mapping

| Item | Paper | This package |
|---|---:|---|
| beta minimum / maximum | 0.06 / 0.20 | `kl_ctl.value` clamped after each PPO step (source formerly floor 0.05). TRL initial beta defaults to 0.20. |
| PPO gamma / lambda | 1.0 / 0.95 | Explicit `PPOConfig(gamma=1.0, lam=0.95)` (matches original TRL defaults) |
| PPO clip | 0.2 | `cliprange=0.2` (matches TRL default) |
| Alpha, value loss weight | 0.1 | `vf_coef=0.1` (matches TRL default) |
| maximum PPO LR | 2e-5 | PPO YAML `learning_rate: 2e-5` with `cosine` scheduler |
| buffer size | 128 | **128 global question examples per PPO update** = world size × local microbatch × accumulation × `ppo_buffer_size` |
| top-p | 0.9 | `top_p: 0.9` |
| PPO epochs | not specified | 2, source trainer overrides |
| LoRA | not specified | rank=8 alpha=16, `lora_target: all`, source example |
| SFT LR | not specified | 1e-4 from released example, NOT paper Table 6's PPO LR |

**Do not set `ppo_buffer_size: 128`:** it is a *multiplier* of the TRL
per-process batch and would create a much larger rollout buffer. The paper's
"buffer_size 128" does not define exactly whether it counts full QA episodes,
individual agent trajectories, or another unit, so we map it to **128 global
question/rollout examples**, an explicit interpretation, not a proven identical
implementation. With 4 training GPUs `2 × 16 × 1 × 4 = 128`. With 8 GPUs
`2 × 8 × 1 × 8 = 128`. With 1 GPU, the accumulation length becomes 64 and
may be impractical; there is no claim 1 GPU PPO will fit in memory.

## Install into your existing MMOA-RAG repo

Copy/unzip archive **at the project root**, where `LLaMA-Factory/` and `tools/`
exist. Do not unzip into `LLaMA-Factory/`.

```bash
cd /scratch-shared/$USER/MMOA-RAG # use your actual path
unzip /path/to/mmoa_3b_paper_priority.zip -d .
python author_alignment_3b_paper/scripts/install.py --project-root .
```

The installer retains a `.before_paper_3b_alignment` backup of the trainer.
If already installed and rerunning, it is idempotent on identical files.

### Generate configurations

First prepare the author's Alpaca-format SFT/PPO data. The earlier alignment
package contains the portable originals of `qr_s_g_sft_data_alpaca.py` and
`get_ppo_data_alpaca.py`. See previous overlay README for data preparation and
requirements. These scripts are INCLUDED again in this package. **Use proper
training split and author supervision; the previous 2,000-example SFT is a
separate resource-constrained dataset modification.**

```bash
python author_alignment_3b_paper/scripts/configure.py \
  --project-root . \
  --dataset hotpotqa \
  --world-size 4 \
  --per-device-batch 2 \
  --base-model "$PWD/models/Llama-3.2-3B-Instruct" \
  --sft-json "$PWD/data/hotpotqa/hotpotqa_train_sft_qr_selector_generator_data.json" \
  --ppo-json "$PWD/data/hotpotqa/hotpotqa_train_ppo_selector_generator_data.json" \
  --answers-jsonl "$PWD/data/hotpotqa/train_top_k_docs.jsonl"
```

The generated output path remains `author_configs/hotpotqa/{sft,merge,ppo}.yaml`.
For eight **total** training GPUs, change `--world-size 8` (do not use GPU
count *per node*). Configure is CPU-only. Save `manifest.json` with the run.

**Note:** `sft.yaml` uses the same microbatch and accumulation as PPO only for
simplicity; the paper does not specify SFT global batch size. If maintaining
the exact authors' SFT example matters, use original SFT config instead, but
be mindful of 3B memory. The PPO value head and SFT merge are kept as before.

### CPU-only preflight

```bash
python author_alignment_3b_paper/scripts/preflight.py \
  --project-root . --dataset hotpotqa --check-tokenizer
```

This requires your **local Llama-3.2-3B-Instruct** model (expected 28 layers,
hidden size 3072), training data and LLaMA-Factory installation. It verifies
that the author selector's **restricted allowed tokens are real vocabulary
tokens for the 3B tokenizer**. If `Document` is absent, STOP and report that;
we must adapt constrained decoding without changing its semantics, not assume
8B and 3B token vocabularies are identical. It also verifies paper batch
arithmetic and KL floor/ceiling patch installation.

### CPU retrieval bridge (run on compute node; not a login node)

```bash
python author_alignment_3b_paper/scripts/serve_existing_retriever.py \
  --project-root . \
  --config tools/snellius_3b_multinode/config.json \
  --host 0.0.0.0 --port 8000 \
  --audit-log outputs/retrieval_audit.jsonl

python author_alignment_3b_paper/scripts/probe_retriever.py \
  --url http://127.0.0.1:8000/search
```

`--audit-log` is optional. Create the parent directory first when using it.
The user retriever loads Contriever, FAISS index and memory-mapped float32
reranking vectors ONCE and caches repeated queries. Do not start one copy of
this service for every training GPU. Use a separate CPU compute allocation if
possible, and set `MMOA_RETRIEVER_URL_TEMPLATE` in the training job to the
reachable service node address (or `127.0.0.1` only when on the same node).

**Potential bottleneck:** the bridge serializes access to one retriever to
protect SQLite and the cache. It should be much faster than repeated 224-shard
exact scans on the same hardware, but it can be bottlenecked by many GPUs;
benchmark HTTP throughput before a full run. The previous fixed-prompt QA
comparison found no statistically reliable quality difference on 200 HotpotQA
questions; this does not establish end-to-end equivalence.

### Training commands (once data, env and retrieval are ready)

For one node with 4 training GPUs:

```bash
export NPROC_PER_NODE=4 NNODES=1 FORCE_TORCHRUN=1
llamafactory-cli train author_configs/hotpotqa/sft.yaml
llamafactory-cli export author_configs/hotpotqa/merge.yaml
source author_configs/hotpotqa/runtime.env
export MMOA_RETRIEVER_URL_TEMPLATE='http://RETRIEVER_HOST:8000/search'
llamafactory-cli train author_configs/hotpotqa/ppo.yaml
```

**Do not** blindly use a 4-GPU torchrun command across a 2-node Slurm job.
Use your proper distributed launcher with consistent total world size and
an accessible retrieval endpoint. Also, the original PPO trainer's resume
implementation rejects optimizer-state checkpoint resumption: no guaranteed
full resume across cancelled jobs.

## Before using credits

1. Use `--check-tokenizer` on the *actual* 3B model.
2. Run retriever probe; confirm 10 valid docs and check speeds in audit log.
3. Run very small SFT+PPO GPU smoke test. No GPU test was possible here.
4. Confirm the PPO runtime `world_size` equals manifest's `expected_world_size`.
5. Compare quality on identical held-out split and retain fixed prediction pairs.

## Reproducibility limits

This is **not exact paper replication** because backbone is 3B (not paper 8B),
retriever is approximate, original training inputs may differ, and exact value
of the paper's `buffer_size` is not fully identified from authors' public code.
It is a deliberate paper-priority, resource-constrained adaptation.

Paper: https://papers.neurips.cc/paper_files/paper/2025/file/af88968c84990a352cedf922b635b140-Paper-Conference.pdf
TRL pin: https://github.com/huggingface/trl/releases/tag/v0.9.6
Authors: https://github.com/chenyiqun/MMOA-RAG
