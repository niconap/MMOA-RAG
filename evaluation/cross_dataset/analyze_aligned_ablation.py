import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from statistical_analysis import paired_bootstrap


CONTRASTS = {
    "B-A": "Token limit effect, original prompt",
    "C-A": "Prompt effect, 100 tokens",
    "D-B": "Prompt effect, 256 tokens",
    "D-C": "Token limit effect, modified prompt",
    "D-A": "Combined effect",
    "interaction": "Prompt-token interaction"
}


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with args.input.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError("Empty input file")

    metadata = {
        "dataset", "model", "configuration", "id"
    }

    metrics = [
        key for key in rows[0]
        if key not in metadata
    ]

    groups = defaultdict(dict)

    for row in rows:

        key = (
            row["dataset"],
            row["model"],
            row["configuration"]
        )

        qid = row["id"]

        if qid in groups[key]:
            raise ValueError(f"Duplicate ID: {key}, {qid}")

        groups[key][qid] = row

    conditions = sorted({
        (row["dataset"], row["model"])
        for row in rows
    })

    results = []

    for dataset, model in conditions:

        configs = {
            c: groups[(dataset, model, c)]
            for c in ["A", "B", "C", "D"]
        }

        ids = sorted(configs["A"])

        if not ids:
            raise ValueError("Missing baseline configuration")

        for c in configs:
            if set(configs[c]) != set(ids):
                raise ValueError(
                    f"Unmatched question IDs: {dataset}, {model}, {c}"
                )

        for metric in metrics:

            values = {
                c: np.array([
                    float(configs[c][qid][metric])
                    for qid in ids
                ])
                for c in configs
            }

            A = values["A"]
            B = values["B"]
            C = values["C"]
            D = values["D"]

            comparisons = {
                "B-A": (A, B),
                "C-A": (A, C),
                "D-B": (B, D),
                "D-C": (C, D),
                "D-A": (A, D),
                "interaction": (B-A, D-C)
            }

            for name, (reference, treatment) in comparisons.items():

                result = paired_bootstrap(
                    reference, treatment
                )

                results.append({
                    "dataset": dataset,
                    "model": model,
                    "metric": metric,
                    "contrast": name,
                    "description": CONTRASTS[name],
                    "n_questions": len(ids),
                    "reference_mean": result["sft_mean"],
                    "treatment_mean": result["ppo_mean"],
                    "difference": result["difference"],
                    "ci_lower": result["ci_lower"],
                    "ci_upper": result["ci_upper"],
                    "ci_excludes_zero": result["ci_excludes_zero"]
                })

    args.output.parent.mkdir(
        parents=True, exist_ok=True
    )

    with args.output.open(
        "x", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(results[0])
        )

        writer.writeheader()
        writer.writerows(results)

    print("Ablation comparisons:", len(results))
    print("Results saved:", args.output)


if __name__ == "__main__":
    main()
