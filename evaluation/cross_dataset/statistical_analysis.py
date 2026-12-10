import argparse
import csv
import numpy as np

from pathlib import Path
from collections import defaultdict


def paired_bootstrap(sft, ppo, n_bootstrap=10000, seed=42):

    sft = np.asarray(sft, dtype=float)
    ppo = np.asarray(ppo, dtype=float)

    if sft.shape != ppo.shape or sft.size == 0:
        raise ValueError("Invalid paired samples")

    if not np.isfinite(sft).all() or not np.isfinite(ppo).all():
        raise ValueError("Non-finite metric values")

    differences = ppo - sft
    rng = np.random.default_rng(seed)

    n = len(differences)
    bootstrap_means = np.empty(n_bootstrap)

    for i in range(n_bootstrap):
        indices = rng.integers(0, n, size=n)
        bootstrap_means[i] = differences[indices].mean()

    lower, upper = np.percentile(
        bootstrap_means, [2.5, 97.5]
    )

    return {
        "sft_mean": float(sft.mean()),
        "ppo_mean": float(ppo.mean()),
        "difference": float(differences.mean()),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "ci_excludes_zero": bool(lower > 0 or upper < 0)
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
            row["configuration"],
            row["model"]
        )

        qid = row["id"]

        if qid in groups[key]:
            raise ValueError(f"Duplicate ID: {key}, {qid}")

        groups[key][qid] = row

    conditions = sorted({
        (row["dataset"], row["configuration"])
        for row in rows
    })

    results = []

    for dataset, config in conditions:

        sft = groups[(dataset, config, "sft")]
        ppo = groups[(dataset, config, "ppo")]

        if not sft or set(sft) != set(ppo):
            raise ValueError("Unmatched question IDs")

        ids = sorted(sft)

        for metric in metrics:

            sft_values = [
                float(sft[qid][metric]) for qid in ids
            ]

            ppo_values = [
                float(ppo[qid][metric]) for qid in ids
            ]

            result = paired_bootstrap(
                sft_values, ppo_values
            )

            results.append({
                "dataset": dataset,
                "configuration": config,
                "metric": metric,
                "n_questions": len(ids),
                **result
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

    print("Bootstrap comparisons:", len(results))
    print("Results saved:", args.output)


if __name__ == "__main__":
    main()
