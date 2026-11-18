#!/usr/bin/env python3
"""Fresh 1B three-role SFT from the existing 2,000-question dataset.
No 8B adapters are loaded. Run from the MMOA-RAG repository root.
Default: no CPU activation offload; set SFT_CPU_OFFLOAD=1 if required.
Intermediate snapshots are adapters, not resumable optimizer checkpoints.
"""
import json
import os
import hashlib
from contextlib import nullcontext
import random
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

SEED = 42
ACCUMULATION = 8
LEARNING_RATE = 1e-4
MODEL_PATH = "models/Llama-3.2-1B-Instruct"
CPU_OFFLOAD = os.environ.get("SFT_CPU_OFFLOAD", "0") == "1"
MAX_TOKENS = 3072

random.seed(SEED)
torch.manual_seed(SEED)

root = Path("data/hotpotqa/sft_2000")
output = Path("outputs") / (
    "hotpotqa_llama32_1b_sft2000_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)
output.mkdir(parents=True, exist_ok=False)
print("Output directory:", output, flush=True)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH, local_files_only=True
)
rows = json.loads((root / "sft_train.json").read_text())
audit = json.loads((root / "sft_audit.json").read_text())
assert len(rows) == len(audit)

samples = []
for index, (row, info) in enumerate(zip(rows, audit)):
    assert info["row_index"] == index
    if not row["output"].strip():
        continue

    messages = [
        {"role": "system", "content": row["system"]},
        {
            "role": "user",
            "content": row["instruction"] + "\n\n" + row["input"],
        },
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True
    )
    full = tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": row["output"]}],
        tokenize=True, add_generation_prompt=False,
    )
    assert full[:len(prompt)] == prompt
    assert len(full) <= MAX_TOKENS, f"Example {index} exceeds {MAX_TOKENS} tokens; no truncation performed"

    samples.append({
        "ids": full,
        "labels": [-100] * len(prompt) + full[len(prompt):],
        "role": info["role"],
        "pilot_id": info["pilot_id"],
    })

assert len(samples) == 5731
print("Training examples:", len(samples), flush=True)
print("Longest sequence:", max(len(s["ids"]) for s in samples), flush=True)
print("CPU activation offload:", CPU_OFFLOAD, flush=True)
if not torch.cuda.is_available():
    raise RuntimeError("This training script requires the laptop CUDA GPU")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    local_files_only=True,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    ),
    torch_dtype=torch.bfloat16,
    device_map={"": 0},
    low_cpu_mem_usage=True,
    attn_implementation="sdpa",
)
model.config.use_cache = False

for parameter in model.parameters():
    parameter.requires_grad_(False)
for module in model.modules():
    if module.__class__.__name__ == "LlamaRMSNorm":
        module.to(dtype=torch.float32)

model = get_peft_model(
    model,
    LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    ),
)
model.enable_input_require_grads()
model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={"use_reentrant": False}
)
model.train()
model.print_trainable_parameters()

trainable = [p for p in model.parameters() if p.requires_grad]

def compute_loss(sample):
    ids = torch.tensor([sample["ids"]], dtype=torch.long, device="cuda")
    labels = torch.tensor(sample["labels"], dtype=torch.long, device="cuda")

    base = model.get_base_model()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with (torch.autograd.graph.save_on_cpu(pin_memory=False) if CPU_OFFLOAD else nullcontext()):
            hidden = base.model(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                use_cache=False,
                return_dict=True,
            ).last_hidden_state

        positions = torch.where(labels != -100)[0]
        assert positions.numel() and positions.min().item() > 0
        logits = base.lm_head(hidden[0, positions - 1, :]).float()
        loss = F.cross_entropy(logits, labels[positions])

    if not torch.isfinite(loss).item():
        raise RuntimeError("Non-finite loss")
    return loss

# Preflight: exercise forward, backward, and optimizer allocations.
# A zero learning rate keeps model weights unchanged.
print("\nTesting longest examples...", flush=True)
probe_optimizer = torch.optim.AdamW(
    trainable, lr=0.0, foreach=False
)

for role in ("rewriter", "selector", "generator"):
    sample = max(
        (s for s in samples if s["role"] == role),
        key=lambda s: len(s["ids"]),
    )
    probe_optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    loss = compute_loss(sample)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        trainable, 1.0, error_if_nonfinite=True
    )
    probe_optimizer.step()
    torch.cuda.synchronize()

    print(
        f"PASS longest {role}: tokens={len(sample['ids'])}, "
        f"peak={torch.cuda.max_memory_allocated()/2**30:.2f} GiB",
        flush=True,
    )
    del loss

probe_optimizer.zero_grad(set_to_none=True)
del probe_optimizer
torch.cuda.empty_cache()

# Fresh optimizer: the preflight does not contribute training updates.
optimizer = torch.optim.AdamW(
    trainable, lr=LEARNING_RATE, foreach=False
)
random.shuffle(samples)

config = {
    "base_model": MODEL_PATH,
    "seed": SEED,
    "epochs": 1,
    "examples": len(samples),
    "max_tokens": MAX_TOKENS,
    "activation_offload": "backbone_saved_tensors_cpu" if CPU_OFFLOAD else "none",
    "training_data_sha256": hashlib.sha256((root / "sft_train.json").read_bytes()).hexdigest(),
    "truncation": False,
    "gradient_accumulation": ACCUMULATION,
    "learning_rate": LEARNING_RATE,
    "lora_rank": 8,
    "lora_alpha": 16,
    "target_modules": ["q_proj", "v_proj"],
    "loss": "Mean answer-token CE per example; mean across accumulated examples",
    "excluded_empty_selector_targets": 269,
}
(output / "run_config.json").write_text(json.dumps(config, indent=2))
(output / "training_order.json").write_text(json.dumps([
    {"pilot_id": s["pilot_id"], "role": s["role"]}
    for s in samples
], indent=2))

total_steps = (len(samples) + ACCUMULATION - 1) // ACCUMULATION
start = time.perf_counter()
print(f"\nStarting one epoch: {total_steps} optimizer steps.", flush=True)

with (output / "training_log.jsonl").open("w") as log:
    for step, offset in enumerate(
        range(0, len(samples), ACCUMULATION), start=1
    ):
        group = samples[offset:offset + ACCUMULATION]
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        group_loss = 0.0

        for sample in group:
            loss = compute_loss(sample)
            group_loss += loss.detach().item()
            (loss / len(group)).backward()
            del loss

        grad_norm = torch.nn.utils.clip_grad_norm_(
            trainable, 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()

        record = {
            "step": step,
            "examples_processed": offset + len(group),
            "loss": group_loss / len(group),
            "grad_norm": float(grad_norm),
            "peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30,
            "elapsed_seconds": time.perf_counter() - start,
        }
        log.write(json.dumps(record) + "\n")
        log.flush()
        print(
            f"step {step}/{total_steps} | "
            f"examples {record['examples_processed']}/{len(samples)} | "
            f"loss {record['loss']:.4f} | "
            f"peak {record['peak_allocated_gib']:.2f} GiB | "
            f"elapsed {record['elapsed_seconds']/60:.1f} min",
            flush=True,
        )

        # Intermediate adapter snapshots, not full resume checkpoints.
        if step % 100 == 0:
            model.save_pretrained(
                output / f"adapter_step_{step}",
                safe_serialization=True,
            )

        torch.cuda.empty_cache()

final = output / "final_adapter"
model.save_pretrained(final, safe_serialization=True)
tokenizer.save_pretrained(final)

print("\nFINISHED. Adapter saved to:", final, flush=True)
print("The base model is still required to load this adapter.", flush=True)