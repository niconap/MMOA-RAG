import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

import os

TRAINING_DATASET = os.environ.get(
    "MMOA_TRAINING_DATASET", "ambigqa"
)

ROOT = Path(__file__).resolve().parents[2]

CHECKPOINTS = {
    "ambigqa": "checkpoint-74",
    "asqa": "checkpoint-33",
}

if TRAINING_DATASET not in CHECKPOINTS:
    raise ValueError(f"Unknown training dataset: {TRAINING_DATASET}")

BASE = ROOT / "outputs" / "author_mmoa" / TRAINING_DATASET

SFT_PATH = Path(os.environ.get(
    "MMOA_SFT_PATH", str(BASE / "sft_merged")
)).expanduser().resolve()

PPO_PATH = Path(os.environ.get(
    "MMOA_PPO_PATH",
    str(BASE / "ppo_full_resumable" / CHECKPOINTS[TRAINING_DATASET])
)).expanduser().resolve()


def load_models():

    tokenizer = AutoTokenizer.from_pretrained(
        SFT_PATH,
        local_files_only=True
    )

    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        SFT_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True
    )

    model = PeftModel.from_pretrained(
        model,
        PPO_PATH,
        is_trainable=False,
        local_files_only=True
    )

    model.eval()

    return model, tokenizer
