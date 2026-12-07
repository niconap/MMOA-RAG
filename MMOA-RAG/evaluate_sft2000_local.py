import hashlib
import json
import re
import string
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from selector_parsing import parse_selection

BASE = "models/Meta-Llama-3-8B-Instruct"
RUN = Path("outputs/hotpotqa_sft2000_offload_20261111_123816_427661")
ROOT = RUN / "tuning_200"
ADAPTER = RUN / "final_adapter"
INPUT = ROOT / "merged_candidates.jsonl"
OUTPUT = ROOT / "pipeline_predictions_corrected.jsonl"

# Detect changes before resuming an existing evaluation.
signature = hashlib.sha256(
    INPUT.read_bytes() + Path(__file__).read_bytes() + Path("selector_parsing.py").read_bytes()
).hexdigest()

with INPUT.open(encoding="utf-8") as f:
    candidates = [json.loads(line) for line in f if line.strip()]

expected = {(str(r["id"]), r["variant"]) for r in candidates}
assert len(candidates) == len(expected) == 600
evaluation_questions = json.loads((ROOT / "questions.json").read_text())
assert len(evaluation_questions) == 200
assert expected == {
    (str(q["id"]), variant)
    for q in evaluation_questions
    for variant in ("original", "base", "sft")
}

results = []
done = set()
if OUTPUT.exists():
    with OUTPUT.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            assert record["signature"] == signature, (
                "Script or input changed. Preserve the existing output "
                "under another name before starting a new evaluation."
            )
            key = (str(record["id"]), record["variant"])
            assert key in expected and key not in done
            results.append(record)
            done.add(key)

print(f"Already completed: {len(done)}/600", flush=True)

# Reuse instruction/system text from the actual training examples.
sft = json.loads(Path("data/hotpotqa/pilot/sft_train.json").read_text())
audit = json.loads(Path("data/hotpotqa/pilot/sft_audit.json").read_text())

selector_template = next(
    sft[a["row_index"]] for a in audit if a["role"] == "selector"
)
generator_templates = [
    sft[a["row_index"]] for a in audit if a["role"] == "generator"
]
generator_with_docs = next(
    r for r in generator_templates
    if "corresponding Documents" in r["instruction"]
)
generator_without_docs = next(
    r for r in generator_templates
    if r["instruction"].startswith("Given the Question,")
)

def normalize(text):
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())

def score(prediction, reference):
    p, g = normalize(prediction), normalize(reference)
    em = float(p == g)
    special = {"yes", "no", "noanswer"}
    if p != g and (p in special or g in special):
        return em, 0.0
    pt, gt = p.split(), g.split()
    overlap = sum((Counter(pt) & Counter(gt)).values())
    if overlap == 0:
        return em, 0.0
    precision, recall = overlap / len(pt), overlap / len(gt)
    return em, 2 * precision * recall / (precision + recall)

def extract_answer(raw):
    # Apply the same parsing to every configuration.
    # Accept one **answer** span; otherwise score the full response.
    spans = re.findall(r"\*\*(.+?)\*\*", raw, flags=re.S)
    return spans[0].strip() if len(spans) == 1 else raw.strip()

if len(done) < 600:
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

    stop_ids = {
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|eot_id|>"),
    }
    assert all(isinstance(i, int) and i >= 0 for i in stop_ids)

    @torch.inference_mode()
    def generate(template, user_input, limit=128):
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

        prompt_length = ids.shape[1]
        assert prompt_length + limit <= model.config.max_position_embeddings

        core = model.get_base_model()
        past = None
        generated = []
        total_length = prompt_length
        stopped = False

        for _ in range(limit):
            state = core.model(
                input_ids=ids,
                attention_mask=torch.ones(
                    (1, total_length), dtype=torch.long, device="cuda"
                ),
                past_key_values=past,
                use_cache=True,
                return_dict=True,
            )
            # Score only the latest position, including during prefill.
            logits = core.lm_head(state.last_hidden_state[:, -1, :])
            token = logits.argmax(dim=-1).item()
            past = state.past_key_values
            del state, logits

            if token in stop_ids:
                stopped = True
                break

            generated.append(token)
            ids = torch.tensor([[token]], dtype=torch.long, device="cuda")
            total_length += 1

        text = tokenizer.decode(generated, skip_special_tokens=True).strip()
        del past, ids
        return text, not stopped, prompt_length

    with OUTPUT.open("a", encoding="utf-8") as f:
        for item in candidates:
            key = (str(item["id"]), item["variant"])
            if key in done:
                continue

            question = item["question"]
            docs = item["top_k_docs"]
            assert len(docs) == 10

            document_text = "".join(
                f"Document{i}: {doc['content']}\n\n"
                for i, doc in enumerate(docs)
            )
            selector_input = (
                f"Question is: {question}\n\n{document_text}"
                "Now, output the ID of the candidate Documents "
                "(0,1,2,...,9) which are helpful in answering the "
                f"Question: {question}, for example, in the following "
                "format: Document0,Document4,Document6,Document7."
            )

            context = (
                nullcontext()
                if item["variant"] == "sft"
                else model.disable_adapter()
            )

            with context:
                selection, selector_capped, selector_tokens = generate(
                    selector_template, selector_input, limit=512
                )

                selected, parse_status = parse_selection(
                    selection, document_count=len(docs)
                )
                invalid_ids = (
                    [
                        int(x) for x in re.findall(
                            r"\bDocument\s*(\d+)\b", selection, flags=re.I
                        )
                        if not 0 <= int(x) < len(docs)
                    ]
                    if parse_status == "invalid_document_id"
                    else []
                )
                strict_format = bool(re.fullmatch(
                    r"Document\d+(?:\s*,\s*Document\d+)*",
                    selection.strip(), flags=re.I,
                ))

                # No valid IDs means question-only generation.
                # No reference-answer-based passage selection is used.
                selected_text = "".join(
                    f"Document{j}: {docs[i]['content']}\n\n"
                    for j, i in enumerate(selected)
                )
                if selected:
                    template = generator_with_docs
                    ending = (
                        f"Now, answer the Question: {question}, "
                        "based on the above Documents"
                    )
                else:
                    template = generator_without_docs
                    ending = f"Now, answer the Question: {question}."

                generator_input = (
                    f"Question is: {question}\n\n{selected_text}{ending}"
                )
                raw_answer, generator_capped, generator_tokens = generate(
                    template, generator_input
                )

            prediction = extract_answer(raw_answer)
            em, f1 = score(prediction, item["answer"])

            record = {
                "signature": signature,
                "id": item["id"],
                "variant": item["variant"],
                "question": question,
                "reference": item["answer"],
                "selector_output": selection,
                "selected_indices": selected,
                "selector_strict_format": strict_format,
                "selector_parse_status": parse_status,
                "selector_invalid_ids": invalid_ids,
                "selector_hit_token_limit": selector_capped,
                "generator_hit_token_limit": generator_capped,
                "selector_prompt_tokens": selector_tokens,
                "generator_prompt_tokens": generator_tokens,
                "raw_answer": raw_answer,
                "prediction": prediction,
                "em": em,
                "f1": f1,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            results.append(record)
            done.add(key)

            print(
                f"{len(done)}/600 | {item['variant']} | "
                f"selected={len(selected)} | EM={em:.0f} | F1={f1:.3f}",
                flush=True,
            )
            torch.cuda.empty_cache()

assert done == expected

summary = {}
for variant in ("original", "base", "sft"):
    group = [r for r in results if r["variant"] == variant]
    assert len(group) == 200
    summary[variant] = {
        "questions": len(group),
        "EM_percent": 100 * sum(r["em"] for r in group) / len(group),
        "F1_percent": 100 * sum(r["f1"] for r in group) / len(group),
        "mean_selected_slots": sum(
            len(r["selected_indices"]) for r in group
        ) / len(group),
        "no_valid_selection": sum(not r["selected_indices"] for r in group),
        "selector_parse_status_counts": dict(Counter(
            r["selector_parse_status"] for r in group
        )),
        "non_strict_selector_format": sum(
            not r["selector_strict_format"] for r in group
        ),
        "selector_invalid_id_outputs": sum(
            bool(r["selector_invalid_ids"]) for r in group
        ),
        "selector_token_limit_hits": sum(
            r["selector_hit_token_limit"] for r in group
        ),
        "generator_token_limit_hits": sum(
            r["generator_hit_token_limit"] for r in group
        ),
    }

(ROOT / "pipeline_metrics_corrected.json").write_text(
    json.dumps(summary, indent=2) + "\n",
    encoding="utf-8",
)
print("\nFINAL SUMMARY")
print(json.dumps(summary, indent=2))
print("\nPredictions:", OUTPUT)