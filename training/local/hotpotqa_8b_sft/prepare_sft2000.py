import ast
import json
import random
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path("data/hotpotqa/sft_2000")
PILOT = Path("data/hotpotqa/pilot")
rng = random.Random(42)

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

questions = load(ROOT / "questions.json")
requests = load(ROOT / "rewritten_queries.json")

with (ROOT / "rewritten_top_k_docs.jsonl").open(encoding="utf-8") as f:
    results = [json.loads(line) for line in f if line.strip()]

assert len(questions) == 2000
assert len(results) == len(requests)

by_id = {r["id"]: r for r in results}
assert len(by_id) == len(results)
assert set(by_id) == {r["id"] for r in requests}

metadata = load(ROOT / "rewritten_top_k_docs.jsonl.metadata.json")
assert metadata["full_discovered_corpus"]

# Load only the labeling functions, not the original script's execution.
source = Path("reproduction/author_3b/qr_s_g_sft_data_alpaca.py")
tree = ast.parse(source.read_text(encoding="utf-8"))
required = {
    "remove_punctuation", "clean_and_split", "calculate_match_ratio"
}
definitions = [
    n for n in tree.body
    if isinstance(n, ast.FunctionDef) and n.name in required
]
assert {n.name for n in definitions} == required
namespace = {}
exec(compile(
    ast.fix_missing_locations(ast.Module(body=definitions, type_ignores=[])),
    str(source), "exec"
), namespace)
match_ratio = namespace["calculate_match_ratio"]

# Reuse the actual pilot prompt text.
pilot_rows = load(PILOT / "sft_train.json")
pilot_audit = load(PILOT / "sft_audit.json")
pilot_questions = {
    r["pilot_id"]: r for r in load(PILOT / "questions.json")
}

def first_role(role):
    info = next(a for a in pilot_audit if a["role"] == role)
    return pilot_rows[info["row_index"]], info

qr_template, qr_info = first_role("rewriter")
old_question = pilot_questions[qr_info["pilot_id"]]["question"]
assert old_question in qr_template["input"]
selector_template, _ = first_role("selector")

generator_rows = [
    pilot_rows[a["row_index"]]
    for a in pilot_audit if a["role"] == "generator"
]
gen_docs = next(
    r for r in generator_rows
    if "corresponding Documents" in r["instruction"]
)
gen_no_docs = next(
    r for r in generator_rows
    if r["instruction"].startswith("Given the Question,")
)

quotas = {
    1: [10], 2: [5, 5], 3: [4, 3, 3],
    4: [3, 3, 2, 2], 5: [2, 2, 2, 2, 2],
}

examples, audit, merged = [], [], []
selected_counts = []

def add(template, user_input, target, role, question):
    examples.append({
        "instruction": template["instruction"],
        "input": user_input,
        "output": target,
        "system": template["system"],
        "history": [],
    })
    audit.append({
        "row_index": len(examples) - 1,
        "pilot_id": question["pilot_id"],
        "original_id": question["original_id"],
        "role": role,
    })

for q in questions:
    index = q["pilot_id"]
    question, answer = q["question"], q["answer"]
    used = q["used_subqueries"]
    assert used == q["subqueries"][:5]
    assert isinstance(answer, str) and answer.strip()

    docs = []
    for j, (query, quota) in enumerate(zip(used, quotas[len(used)])):
        result = by_id[f"sft2000_{index}_subquery_{j}"]
        assert result["question"] == query
        assert result["original_question"] == question
        assert len(result["top_k_docs"]) >= quota
        docs.extend(dict(d) for d in result["top_k_docs"][:quota])

    assert len(docs) == 10
    assert all(d["content"].strip() for d in docs)
    merged.append({**q, "top_k_docs": docs})

    add(
        qr_template,
        qr_template["input"].replace(old_question, question),
        "\n".join(q["subqueries"]),
        "rewriter", q,
    )

    docs = list(docs)
    rng.shuffle(docs)
    label_text = question if answer in ("yes", "no") else answer
    selected = [
        i for i, d in enumerate(docs)
        if match_ratio(label_text, d["content"], index) > 0
    ]
    selected_counts.append(len(selected))

    documents = "".join(
        f"Document{i}: {d['content']}\n\n" for i, d in enumerate(docs)
    )
    selector_input = (
        f"Question is: {question}\n\n{documents}"
        "Now, output the ID of the candidate Documents (0,1,2,...,9) "
        f"which are helpful in answering the Question: {question}, "
        "for example, in the following format: "
        "Document0,Document4,Document6,Document7."
    )
    add(
        selector_template, selector_input,
        ",".join(f"Document{i}" for i in selected),
        "selector", q,
    )

    selected_text = "".join(
        f"Document{j}: {docs[i]['content']}\n\n"
        for j, i in enumerate(selected)
    )
    if selected:
        template = gen_docs
        ending = (
            f"Now, answer the Question: {question}, "
            "based on the above Documents"
        )
    else:
        template = gen_no_docs
        ending = f"Now, answer the Question: {question}."

    add(
        template,
        f"Question is: {question}\n\n{selected_text}{ending}",
        f"**{answer}**", "generator", q,
    )

assert len(examples) == 6000

# Check full lengths. Nothing is truncated.
tokenizer = AutoTokenizer.from_pretrained(
    "models/Meta-Llama-3-8B-Instruct", local_files_only=True
)
lengths = []
counts = Counter()
for row, info in zip(examples, audit):
    if not row["output"].strip():
        continue
    messages = [
        {"role": "system", "content": row["system"]},
        {
            "role": "user",
            "content": row["instruction"] + "\n\n" + row["input"],
        },
        {"role": "assistant", "content": row["output"]},
    ]
    ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False
    )
    lengths.append({**info, "tokens": len(ids)})
    counts[info["role"]] += 1

report = {
    "original_questions": len(questions),
    "sft_examples_including_empty": len(examples),
    "nonempty_training_examples": len(lengths),
    "training_examples_by_role": dict(counts),
    "empty_selector_targets_excluded": selected_counts.count(0),
    "mean_selected_documents": sum(selected_counts) / len(selected_counts),
    "max_tokens": max(r["tokens"] for r in lengths),
    "examples_over_2048": sum(r["tokens"] > 2048 for r in lengths),
}

for filename, content in (
    ("sft_train.json", examples),
    ("sft_audit.json", audit),
    ("sft_token_lengths.json", lengths),
    ("sft_report.json", report),
):
    (ROOT / filename).write_text(
        json.dumps(content, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

with (ROOT / "merged_top_k_docs.jsonl").open("w", encoding="utf-8") as f:
    for row in merged:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print(json.dumps(report, indent=2))
if report["examples_over_2048"]:
    print("\nSTOP: some examples exceed the current training limit.")
else:
    print("\nPASS: all nonempty examples fit within 2048 tokens.")