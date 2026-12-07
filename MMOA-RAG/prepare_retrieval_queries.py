import json
import re
from collections import Counter
from pathlib import Path

root = Path(
    "outputs/hotpotqa_pilot_20261110_215729_320760/"
    "tuning_comparison"
)
with (root / "rewrites_256.jsonl").open(encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]

assert len(rows) == 20
assert len({str(row["id"]) for row in rows}) == 20

quotas = {
    1: [10],
    2: [5, 5],
    3: [4, 3, 3],
    4: [3, 3, 2, 2],
    5: [2, 2, 2, 2, 2],
}

def parse_queries(text):
    queries, removed = [], []
    seen = set()

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue

        line = re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s*", "", line).strip()
        plain = line.strip("*# ").strip()

        # Remove standalone introductory headings.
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

requests = []
manifest = []
counts = {name: Counter() for name in ("original", "base", "sft")}

for row in rows:
    for variant in ("original", "base", "sft"):
        if variant == "original":
            parsed, removed = [row["question"]], []
        else:
            assert not row["hit_token_limit"][variant]
            parsed, removed = parse_queries(row["rewrites"][variant])

        if not parsed:
            raise ValueError(f"No queries after parsing: {row['id']} / {variant}")

        used = parsed[:5]
        allocation = quotas[len(used)]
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
                # Stored for later scoring; not part of the retrieval query.
                "answer": row["answer"],
            })

        manifest.append({
            "original_id": row["id"],
            "question": row["question"],
            "answer": row["answer"],
            "variant": variant,
            "queries": used,
            "query_ids": query_ids,
            "document_quotas": allocation,
            "removed_headings": removed,
            "queries_beyond_limit": parsed[5:],
        })
        counts[variant][len(used)] += 1

assert len({r["id"] for r in requests}) == len(requests)

for filename, data in (
    ("retrieval_queries.json", requests),
    ("retrieval_manifest.json", manifest),
):
    path = root / filename
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("Saved:", path)

print("\nTotal retrieval queries:", len(requests))
for variant, distribution in counts.items():
    print(variant, "subquery-count distribution:", dict(sorted(distribution.items())))

print("\nParsed examples for the first two questions:")
for item in manifest[:6]:
    print(f"\n{item['variant'].upper()}: {item['question']}")
    for query in item["queries"]:
        print(" -", query)