import json
from collections import Counter, defaultdict
from pathlib import Path

root = Path(
    "outputs/hotpotqa_pilot_20261110_215729_320760/"
    "tuning_comparison"
)

manifest = json.loads(
    (root / "retrieval_manifest.json").read_text(encoding="utf-8")
)
requests = json.loads(
    (root / "retrieval_queries.json").read_text(encoding="utf-8")
)
with (root / "retrieved_subqueries.jsonl").open(encoding="utf-8") as f:
    results = [json.loads(line) for line in f if line.strip()]

assert len(manifest) == 60
assert len(results) == len(requests) == 144

by_id = {}
for result in results:
    assert result["id"] not in by_id, "Duplicate retrieval ID"
    by_id[result["id"]] = result

assert set(by_id) == {request["id"] for request in requests}

metadata_path = root / "retrieved_subqueries.jsonl.metadata.json"
metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
assert metadata["full_discovered_corpus"], "Incomplete retrieval index"

merged = []
counts = Counter()
duplicate_slots = Counter()
question_ids = defaultdict(set)

for item in manifest:
    docs = []
    assert len(item["query_ids"]) == len(item["queries"])
    assert len(item["queries"]) == len(item["document_quotas"])
    assert sum(item["document_quotas"]) == 10

    for query_id, query, quota in zip(
        item["query_ids"],
        item["queries"],
        item["document_quotas"],
    ):
        result = by_id[query_id]
        assert result["question"] == query
        assert result["original_id"] == item["original_id"]
        assert result["variant"] == item["variant"]
        assert len(result["top_k_docs"]) >= quota

        for document in result["top_k_docs"][:quota]:
            assert document["content"].strip()
            docs.append({
                **document,
                "retrieved_for": query,
                "source_query_id": query_id,
            })

    assert len(docs) == 10

    variant = item["variant"]
    counts[variant] += 1
    question_ids[variant].add(str(item["original_id"]))
    duplicate_slots[variant] += (
        10 - len({str(doc["doc_id"]) for doc in docs})
    )

    merged.append({
        "id": item["original_id"],
        "question": item["question"],
        "answer": item["answer"],
        "variant": variant,
        "queries": item["queries"],
        "top_k_docs": docs,
    })

assert dict(counts) == {"original": 20, "base": 20, "sft": 20}
assert question_ids["original"] == question_ids["base"] == question_ids["sft"]
assert len(question_ids["original"]) == 20

output = root / "merged_candidates.jsonl"
with output.open("w", encoding="utf-8") as f:
    for row in merged:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

report = {
    "candidate_sets": len(merged),
    "sets_per_variant": dict(counts),
    "passage_slots_per_set": 10,
    "duplicate_slots_per_variant": dict(duplicate_slots),
    "indexed_passages": metadata["indexed_passages"],
    "merge_policy": "Per-query quotas; retain duplicate passages",
}
(root / "candidate_report.json").write_text(
    json.dumps(report, indent=2) + "\n",
    encoding="utf-8",
)

print("Saved:", output)
print(json.dumps(report, indent=2))