# Llama-3.2-1B HotpotQA SFT

A separate 1B experiment using the same 2,000-question training set as the 8B
baseline: 5,731 nonempty examples across rewriting, selection and generation.
It initializes a NEW shared LoRA adapter on the 1B pretrained instruction model.
It never loads or overwrites an 8B adapter.

## Run

Extract into the repository's `tools/` directory, producing `tools/hotpotqa_1b/`.
Run commands from `~/Downloads/IR2/MMOA-RAG`.

Optionally isolate the experiment by cloning the working environment once:

```bash
conda create -n mmoa-rag-1b --clone mmoa-rag -y
conda activate mmoa-rag-1b
```

No package upgrades are required by this script. If the named environment already
exists, just activate it. Keep the 8B environment and checkpoint files intact.

Download only the Transformers model/tokenizer files (not original-format .pth
weights). Existing Hugging Face authentication is reused:

```bash
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python - <<'PY'
from huggingface_hub import snapshot_download
path = snapshot_download(
    repo_id='meta-llama/Llama-3.2-1B-Instruct',
    local_dir='models/Llama-3.2-1B-Instruct',
    allow_patterns=['*.json', '*.safetensors', 'tokenizer.model'],
)
print('Model downloaded to:', path)
PY
```

If access is denied, obtain model access on
https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct
using the Hugging Face account whose token is saved locally, then retry. Access
to a different Llama repository does not automatically establish access to this
one. Do not put tokens in scripts or logs.

Train:

```bash
mkdir -p logs
set -o pipefail
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u tools/hotpotqa_1b/train_hotpotqa_1b.py 2>&1 \
  | tee "logs/hotpotqa_1b_sft2000_$(date +%Y%m%d_%H%M%S).log"
```

The script loads models locally, retokenizes with the 1B tokenizer/chat template,
checks every sequence length, and exercises the longest example for each role
with forward/backward/optimizer allocations before training.

## Settings

- Same raw training data and role prompts as your 8B 2,000-question run.
- 1 epoch, seed 42, sequence microbatch 1, gradient accumulation 8.
- Shared q_proj/v_proj LoRA, rank 8, alpha 16, dropout 0, learning rate 1e-4.
- NF4 double quantization with BF16 computation, FP32 RMS norms.
- Gradient checkpointing and answer-token-only cross-entropy.
- No CPU activation offloading by default, avoiding those transfers on the
  smaller model. Fit is checked on the laptop; it is not guaranteed here.
- Max total sequence length 3,072 as a guard, not a padding/truncation target.
  All actual tokens are retained. No examples are removed to meet a token limit.
- The same 269 empty-selector examples remain excluded, as in the 8B SFT run.

If the longest-example preflight fails specifically with CUDA OOM, retry with:

```bash
SFT_CPU_OFFLOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u tools/hotpotqa_1b/train_hotpotqa_1b.py
```

This starts a new run; it does not resume a partial run. Do not enable offloading
merely because of a warning or an unrelated error.

Outputs:
`outputs/hotpotqa_llama32_1b_sft2000_TIMESTAMP/final_adapter`
The final adapter requires `models/Llama-3.2-1B-Instruct` to load.
Intermediate adapters are saved every 100 optimizer steps. Like the original
uploaded SFT script, these are NOT full optimizer/RNG resume checkpoints.

After this finishes, benchmark a separate 1B PPO run with a larger rollout
batch, keeping the 8B PPO package and its resume fingerprint unchanged. Simply
changing the model path while retaining the 8B adapter is invalid.

## Validation and scope

The script was generated from the supplied successful `train_sft2000_offload.py`
using checked, targeted replacements. Syntax compilation passed. The 1B model
was NOT downloaded or GPU-tested in this workspace. The longest-example
preflight on the laptop is the first actual 1B memory test.

This establishes a matched-data 1B baseline before expanding data volume.
It does not yet use all 37,088 available rewriting pairs or all 89,447 training
questions. Evaluation and tuning splits remain untouched by training.
