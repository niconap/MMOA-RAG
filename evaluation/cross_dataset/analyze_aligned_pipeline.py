import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def summarize(rows):
    n = len(rows)

    return {
        "n_questions": n,
        "mean_queries": mean(
            len(r["queries"]) for r in rows
        ),
        "mean_unique_candidates": mean(
            len(set(r["candidate_doc_ids"])) for r in rows
        ),
        "mean_selected_documents": mean(
            len(r["selected_doc_ids"]) for r in rows
        ),
        "mean_unique_selected_documents": mean(
            len(set(r["selected_doc_ids"])) for r in rows
        ),
        "empty_selection_rate": mean(
            not r["selected_doc_ids"] for r in rows
        ),
        "selector_parse_status_counts": json.dumps(
            dict(Counter(
                str(r["selector_parse_status"]) for r in rows
            )),
            sort_keys=True
        ),
        "nonempty_selection_rate": mean(
            r["selector_parse_status"] == "nonempty_selection"
            for r in rows
        ),
        "selector_token_limit_rate": mean(
            r["selector_token_limit_hit"] for r in rows
        ),
        "mean_answer_words": mean(
            r["answer_words"] for r in rows
        ),
        "mean_generated_tokens": mean(
            r["generated_tokens"] for r in rows
        ),
        "above_30_words_rate": mean(
            r["answer_words"] > 30 for r in rows
        ),
        "generator_token_limit_rate": mean(
            r["token_limit_hit"] for r in rows
        ),
        "reference_em": mean(
            r["em"] for r in rows
        ),
        "reference_f1": mean(
            r["f1"] for r in rows
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with args.input.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    if not rows:
        raise ValueError("No predictions found")

    groups = defaultdict(list)
    seen = set()

    for row in rows:
        key = (
            row["dataset"],
            row["model"],
            row["configuration"]
        )

        identity = (*key, str(row["id"]))

        if identity in seen:
            raise ValueError(f"Duplicate prediction: {identity}")

        seen.add(identity)

        if row["retrieval"] is not True:
            raise ValueError("Expected retrieval-enabled predictions")

        groups[key].append(row)

    paired = defaultdict(dict)

    for (dataset, model, config), records in groups.items():
        paired[(dataset, config)][model] = {
            str(r["id"]) for r in records
        }

    for key, models in paired.items():
        if set(models) != {"sft", "ppo"}:
            raise ValueError(f"Missing model: {key}")

        if models["sft"] != models["ppo"]:
            raise ValueError(f"Unpaired predictions: {key}")

    results = []

    for (dataset, model, config), records in sorted(groups.items()):
        result = {
            "dataset": dataset,
            "model": model,
            "configuration": config,
            **summarize(records),
        }

        results.append(result)

        print(json.dumps(result, indent=2))

    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(results[0])
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
