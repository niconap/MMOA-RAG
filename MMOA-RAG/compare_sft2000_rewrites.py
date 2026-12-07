import json
import random
import unicodedata
from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE = "models/Meta-Llama-3-8B-Instruct"
ADAPTER = Path(
    "outputs/hotpotqa_sft2000_offload_20261111_123816_427661/final_adapter"
)
OUT = ADAPTER.parent / "tuning_200"
OUT.mkdir(exist_ok=True)

def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())

train = json.loads(Path("data/hotpotqa/train.json").read_text())
tuning = json.loads(Path("data/hotpotqa/tuning.json").read_text())

train_questions = {normalize(r["question"]) for r in train}
eligible = []
seen = set()
for row in tuning:
    key = normalize(row["question"])
    if key not in train_questions and key not in seen:
        eligible.append(row)
        seen.add(key)

assert len(eligible) >= 20
# Exclude the questions already used to debug the pilot.
previous_path = Path(
    "outputs/hotpotqa_pilot_20261110_215729_320760/"
    "tuning_comparison/rewrites_256.jsonl"
)
with previous_path.open(encoding="utf-8") as f:
    previous = [json.loads(line) for line in f if line.strip()]

previous_ids = {str(r["id"]) for r in previous}
previous_questions = {normalize(r["question"]) for r in previous}

eligible = [
    r for r in eligible
    if str(r["id"]) not in previous_ids
    and normalize(r["question"]) not in previous_questions
]
assert len(eligible) >= 200
questions = random.Random(43).sample(eligible, 200)
assert len({str(r["id"]) for r in questions}) == 200

question_file = OUT / "questions.json"
if question_file.exists():
    assert json.loads(question_file.read_text()) == questions
else:
    question_file.write_text(
        json.dumps(questions, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
print("Fresh held-out questions:", len(questions), flush=True)

# Reuse the exact rewriting prompt used during SFT.
sft = json.loads(Path("data/hotpotqa/pilot/sft_train.json").read_text())
audit = json.loads(Path("data/hotpotqa/pilot/sft_audit.json").read_text())
pilot = json.loads(Path("data/hotpotqa/pilot/questions.json").read_text())
pilot_by_id = {r["pilot_id"]: r for r in pilot}

info = next(r for r in audit if r["role"] == "rewriter")
template = sft[info["row_index"]]
original_question = pilot_by_id[info["pilot_id"]]["question"]
assert original_question in template["input"]

tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
base = AutoModelForCausalLM.from_pretrained(
    BASE,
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
model = PeftModel.from_pretrained(
    base, str(ADAPTER), is_trainable=False, local_files_only=True
)
model.eval()
model.config.use_cache = True

stop_ids = list({
    tokenizer.eos_token_id,
    tokenizer.convert_tokens_to_ids("<|eot_id|>"),
})
assert all(isinstance(x, int) and x >= 0 for x in stop_ids)

output = OUT / "rewrites_256.jsonl"
expected = {str(r["id"]): r["question"] for r in questions}
completed = set()

if output.exists():
    with output.open(encoding="utf-8") as existing:
        for line in existing:
            if not line.strip():
                continue
            record = json.loads(line)
            key = str(record["id"])
            assert key in expected and key not in completed
            assert record["question"] == expected[key]
            assert set(record["rewrites"]) == {"base", "sft"}
            completed.add(key)

print(f"Already completed: {len(completed)}/200", flush=True)

with output.open("a", encoding="utf-8") as f:
    for i, row in enumerate(questions, 1):
        if str(row["id"]) in completed:
            continue
        user_input = template["input"].replace(
            original_question, row["question"]
        )
        messages = [
            {"role": "system", "content": template["system"]},
            {
                "role": "user",
                "content": template["instruction"] + "\n\n" + user_input,
            },
        ]
        ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to("cuda")

        result = {
            "id": row["id"],
            "question": row["question"],
            # Stored for later evaluation; never included in this prompt.
            "answer": row["answer"],
            "rewrites": {},
            "hit_token_limit": {},
        }

        for name in ("base", "sft"):
            context = model.disable_adapter() if name == "base" else nullcontext()

            with context, torch.inference_mode():
                generated = model.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    max_new_tokens=256,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    eos_token_id=stop_ids,
                    pad_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )

            continuation = generated[0, ids.shape[1]:].tolist()
            result["rewrites"][name] = tokenizer.decode(
                continuation, skip_special_tokens=True
            ).strip()
            result["hit_token_limit"][name] = (
                len(continuation) >= 256
                and continuation[-1] not in stop_ids
            )
            del generated

        f.write(json.dumps(result, ensure_ascii=False) + "\n")
        f.flush()
        print(f"Completed {i}/200", flush=True)

        if i <= 3:
            print("QUESTION:", result["question"])
            print("BASE:", result["rewrites"]["base"])
            print("SFT:", result["rewrites"]["sft"])
            print()

        del ids
        torch.cuda.empty_cache()

print("Saved:", output)