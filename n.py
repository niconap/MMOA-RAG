cd ~/Downloads/IR2/MMOA-RAG
conda activate mmoa-rag

cat > prepare_tuning200_retrieval.py <<'PY'
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(
    "outputs/hotpotqa_sft2000_offload_20261111_123816_427661/tuning_200"
)

with (ROOT / "rewrites_256.jsonl").open(encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]

questions = json.loads((ROOT / "questions.json").read_text())
assert len(rows) == len(questions) == 200
assert len({str(r["id"]) for r in rows}) == 200
assert {str(r["id"]) for r in rows} == {str(r["id"]) for r in questions}

quotas = {
    1: [10], 2: [5, 5], 3: [4, 3, 3],
    4: [3, 3, 2, 2], 5: [2, 2, 2, 2, 2],
}

def parse_queries(text):
    queries, removed, seen = [], [], set()

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue

        line = re.sub(
            r"^\s*(?:[-*•]+|\d+[.)])\s*", "", line
        ).strip()
        plain = line.strip("*# ").strip()

        if (
            plain.lower().startswith(("here are ", "here is "))
            and plain.endswith(":")
        ) or plain.lower() in {
            "sub-questions:", "subquestions:",
            "rewritten sub-questions:", "rewritten queries:",
        }:
            removed.append(raw)
            continue

        if not plain:
            continue

        key = " ".join(plain.casefold().split())
        if key not in seen:
            seen.add(key)
            queries.append(plain)

    return queries, removed

requests, manifest = [], []
counts = {v: Counter() for v in ("original", "base", "sft")}

for row in rows:
    for variant in ("original", "base", "sft"):
        if variant == "original":
            parsed, removed = [row["question"]], []
        else:
            assert not row["hit_token_limit"][variant]
            parsed, removed = parse_queries(row["rewrites"][variant])

        assert parsed, f"No usable queries: {row['id']} / {variant}"
        used = parsed[:5]
        query_ids = []

        for index, query in enumerate(used):
            query_id = f"{row['id']}:{variant}:{index}"
            query_ids.append(query_id)
            requests.append({
                "id": query_id,
                "original_id": row["id"],
                "variant": variant,
                "subquery_index": index,
                "question": query,
                "original_question": row["question"],
                "answer": row["answer"],
            })

        manifest.append({
            "original_id": row["id"],
            "question": row["question"],
            "answer": row["answer"],
            "variant": variant,
            "queries": used,
            "query_ids": query_ids,
            "document_quotas": quotas[len(used)],
            "removed_headings": removed,
            "queries_beyond_limit": parsed[5:],
        })
        counts[variant][len(used)] += 1

assert len(manifest) == 600
assert len({r["id"] for r in requests}) == len(requests)

for filename, content in (
    ("retrieval_queries.json", requests),
    ("retrieval_manifest.json", manifest),
):
    (ROOT / filename).write_text(
        json.dumps(content, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

# Save every parsed query for inspection.
with (ROOT / "parsed_queries.txt").open("w", encoding="utf-8") as f:
    for item in manifest:
        f.write(f"\n{item['variant'].upper()} | {item['question']}\n")
        for query in item["queries"]:
            f.write(f"  - {query}\n")

print("Total retrieval queries:", len(requests))
for variant, distribution in counts.items():
    print(variant, dict(sorted(distribution.items())))

print("\nFirst two questions:")
for item in manifest[:6]:
    print(f"\n{item['variant'].upper()}: {item['question']}")
    for query in item["queries"]:
        print(" -", query)

print("\nSaved all parsed queries to:", ROOT / "parsed_queries.txt")
PY

python prepare_tuning200_retrieval.py