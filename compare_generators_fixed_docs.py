import gc
import hashlib
import json
import re
import string
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

RUN = Path("outputs/hotpotqa_sft2000_offload_20261111_123816_427661")
ROOT = RUN / "tuning_200"
MODEL = Path("models/Meta-Llama-3-8B-Instruct")
ADAPTER = RUN / "final_adapter"
INPUT = ROOT / "merged_candidates.jsonl"
OUTPUT = ROOT / "fixed_docs_generator_predictions.jsonl"
SUMMARY = ROOT / "fixed_docs_generator_summary.json"
MAX_NEW_TOKENS = 128

# Reuse the generator's training instruction and system message.
training = json.loads(
    Path("data/hotpotqa/pilot/sft_train.json").read_text()
)
template = next(
    row for row in training
    if "corresponding Documents" in row["instruction"]
)

candidates = [
    json.loads(line)
    for line in INPUT.read_text().splitlines()
    if line.strip()
]
questions = [row for row in candidates if row["variant"] == "original"]

assert len(questions) == 200
assert len({str(row["id"]) for row in questions}) == 200
assert all(len(row["top_k_docs"]) == 10 for row in questions)
assert all(
    doc["content"].strip()
    for row in questions
    for doc in row["top_k_docs"]
)

signature = hashlib.sha256(
    INPUT.read_bytes()
    + Path(__file__).read_bytes()
    + json.dumps(template, sort_keys=True).encode()
    + (ADAPTER / "adapter_config.json").read_bytes()
).hexdigest()


def normalize(text):
    text = text.lower()
    text = "".join(c for c in text if c not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def score(prediction, reference):
    pred = normalize(prediction)
    gold = normalize(reference)
    em = float(pred == gold)

    if (
        pred in {"yes", "no", "noanswer"}
        or gold in {"yes", "no", "noanswer"}
    ) and pred != gold:
        return em, 0.0

    pred_tokens = pred.split()
    gold_tokens = gold.split()
    overlap = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if not overlap:
        return em, 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return em, 2 * precision * recall / (precision + recall)


def extract_answer(text):
    spans = re.findall(r"\*\*(.*?)\*\*", text, flags=re.DOTALL)
    return spans[0].strip() if len(spans) == 1 else text.strip()


def make_input(row):
    question = row["question"]
    text = f"Question is: {question}\n\n"
    for index, doc in enumerate(row["top_k_docs"]):
        text += f"Document{index}: {doc['content']}\n\n"
    text += (
        f"Now, answer the Question: {question}, "
        "based on the above Documents"
    )
    return text


expected = {
    (str(row["id"]), variant)
    for row in questions
    for variant in ("base", "sft")
}
done = {}
if OUTPUT.exists():
    for line in OUTPUT.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (str(row["id"]), row["variant"])
        assert row["signature"] == signature, (
            "Configuration changed. Use a new output filename."
        )
        assert key in expected and key not in done
        done[key] = row

print(f"Questions: {len(questions)}", flush=True)
print("Evidence: identical 10 original-query passages per question", flush=True)
print("Selector: bypassed", flush=True)
print(f"Completed predictions: {len(done)}/400", flush=True)

if len(done) < len(expected):
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, local_files_only=True
    )
    base = AutoModelForCausalLM.from_pretrained(
        MODEL,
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
        base, ADAPTER, is_trainable=False
    )
    model.eval()

    stop_ids = {tokenizer.eos_token_id}
    if "<|eot_id|>" in tokenizer.get_vocab():
        stop_ids.add(tokenizer.convert_tokens_to_ids("<|eot_id|>"))
    stop_ids.discard(None)

    @torch.inference_mode()
    def generate(user_input):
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

        prompt_tokens = ids.shape[1]
        core = model.get_base_model()
        assert (
            prompt_tokens + MAX_NEW_TOKENS
            <= core.config.max_position_embeddings
        ), "Context exceeds model limit; nothing was truncated."

        past = None
        total_length = prompt_tokens
        generated = []
        stopped = False

        # Compute vocabulary logits only for the final token to save VRAM.
        for _ in range(MAX_NEW_TOKENS):
            state = core.model(
                input_ids=ids,
                attention_mask=torch.ones(
                    (1, total_length), dtype=torch.long, device="cuda"
                ),
                past_key_values=past,
                use_cache=True,
                return_dict=True,
            )
            logits = core.lm_head(state.last_hidden_state[:, -1, :])
            token = logits.argmax(dim=-1).item()
            past = state.past_key_values
            del state, logits

            if token in stop_ids:
                stopped = True
                break

            generated.append(token)
            ids = torch.tensor([[token]], device="cuda", dtype=torch.long)
            total_length += 1

        text = tokenizer.decode(
            generated, skip_special_tokens=True
        ).strip()
        del past, ids
        return text, not stopped, prompt_tokens

    with OUTPUT.open("a", encoding="utf-8") as output:
        for row in questions:
            user_input = make_input(row)
            for variant in ("base", "sft"):
                key = (str(row["id"]), variant)
                if key in done:
                    continue

                context = (
                    model.disable_adapter()
                    if variant == "base"
                    else nullcontext()
                )
                with context:
                    raw, hit_limit, prompt_tokens = generate(user_input)

                prediction = extract_answer(raw)
                em, f1 = score(prediction, row["answer"])
                result = {
                    "signature": signature,
                    "id": row["id"],
                    "variant": variant,
                    "question": row["question"],
                    "reference": row["answer"],
                    "document_ids": [
                        doc["doc_id"] for doc in row["top_k_docs"]
                    ],
                    "prompt_tokens": prompt_tokens,
                    "raw_answer": raw,
                    "prediction": prediction,
                    "em": em,
                    "f1": f1,
                    "generator_hit_token_limit": hit_limit,
                }
                output.write(json.dumps(result, ensure_ascii=False) + "\n")
                output.flush()
                done[key] = result

                print(
                    f"{len(done)}/400 | {variant} | "
                    f"EM={em:.0f} F1={f1:.3f} | "
                    f"tokens={prompt_tokens} | answer={prediction!r}",
                    flush=True,
                )
                gc.collect()
                torch.cuda.empty_cache()

assert set(done) == expected
ids = sorted(str(row["id"]) for row in questions)
for qid in ids:
    assert done[(qid, "base")]["document_ids"] == done[(qid, "sft")]["document_ids"]
    assert done[(qid, "base")]["prompt_tokens"] == done[(qid, "sft")]["prompt_tokens"]

report = {"setup": "Same original-query top-10 passages; no selector"}
for variant in ("base", "sft"):
    records = [done[(qid, variant)] for qid in ids]
    report[variant] = {
        "questions": len(records),
        "EM_percent": 100 * float(np.mean([r["em"] for r in records])),
        "F1_percent": 100 * float(np.mean([r["f1"] for r in records])),
        "empty_outputs": sum(not r["prediction"].strip() for r in records),
        "generator_token_limit_hits": sum(
            r["generator_hit_token_limit"] for r in records
        ),
    }

rng = np.random.default_rng(42)
resamples = rng.integers(0, len(ids), size=(10000, len(ids)))
report["sft_vs_base"] = {}
for metric in ("em", "f1"):
    differences = np.array([
        done[(qid, "sft")][metric] - done[(qid, "base")][metric]
        for qid in ids
    ])
    interval = np.percentile(
        differences[resamples].mean(axis=1) * 100, [2.5, 97.5]
    )
    report["sft_vs_base"][metric] = {
        "gain_percentage_points": float(differences.mean() * 100),
        "paired_bootstrap_95_percent_interval": interval.tolist(),
        "questions_improved": int((differences > 0).sum()),
        "questions_worsened": int((differences < 0).sum()),
        "questions_tied": int((differences == 0).sum()),
    }

SUMMARY.write_text(json.dumps(report, indent=2) + "\n")
print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nPredictions:", OUTPUT)
print("Summary:", SUMMARY)
