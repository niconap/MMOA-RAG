import argparse
import csv
import json
import re
import string
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean


def normalize(text):
    text = ''.join(
        c for c in text.lower()
        if c not in string.punctuation
    )
    text = re.sub(r'\b(a|an|the)\b', ' ', text)
    return ' '.join(text.split())


def extract_prediction(text):
    spans = re.findall(r'\*\*(.*?)\*\*', text, re.S)
    return spans[0].strip() if len(spans) == 1 else text.strip()


def exact_match(prediction, gold):
    return float(normalize(prediction) == normalize(gold))


def token_f1(prediction, gold):
    p = normalize(prediction)
    g = normalize(gold)

    special = {'yes', 'no', 'noanswer'}

    if p != g and (p in special or g in special):
        return 0.0

    pt, gt = p.split(), g.split()
    common = sum((Counter(pt) & Counter(gt)).values())

    return 2 * common / (len(pt) + len(gt)) if common else 0.0


def rouge_l(prediction, gold):
    p = normalize(prediction).split()
    g = normalize(gold).split()

    if not p or not g:
        return 0.0

    dp = [0] * (len(g) + 1)

    for word in p:
        previous = 0

        for j in range(1, len(g) + 1):
            old = dp[j]

            if word == g[j - 1]:
                dp[j] = previous + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])

            previous = old

    return 2 * dp[-1] / (len(p) + len(g))


def best_score(metric, prediction, references):
    return max(metric(prediction, g) for g in references)



def triviaqa_normalize(text):
    exclude = set(string.punctuation + "‘’´`")

    text = text.replace("_", " ").lower()

    text = "".join(
        " " if c in exclude else c
        for c in text
    )

    text = re.sub(r"\b(a|an|the)\b", " ", text)

    return " ".join(text.split())


def triviaqa_em(prediction, gold):
    return float(
        triviaqa_normalize(prediction)
        == triviaqa_normalize(gold)
    )


def triviaqa_f1(prediction, gold):
    p = triviaqa_normalize(prediction).split()
    g = triviaqa_normalize(gold).split()

    common = sum((Counter(p) & Counter(g)).values())

    if common == 0:
        return 0.0

    return 2 * common / (len(p) + len(g))


def answer_containment(prediction, gold):
    p = Counter(triviaqa_normalize(prediction).split())
    g = Counter(triviaqa_normalize(gold).split())

    return float(
        bool(g) and all(p[w] >= n for w, n in g.items())
    )


def evaluate(row):
    raw = row["output"]
    pred = extract_prediction(raw)
    refs = row["gold_answers"]
    words = row["answer_words"]

    f1 = best_score(token_f1, pred, refs)
    full_f1 = best_score(token_f1, raw, refs)

    metrics = {
        "em": best_score(exact_match, pred, refs),
        "f1": f1,
        "full_f1": full_f1,
        "rouge_l": best_score(rouge_l, raw, refs),
        "answer_words": words,
        "generated_tokens": row["generated_tokens"],
        "above_30_words": float(words > 30),
        "token_limit_hit": float(row["token_limit_hit"]),
        "reward_penalty_1": f1 - float(words > 30),
        "reward_penalty_05": f1 - 0.5 * float(words > 30),
        "reward_no_penalty": f1,
        "reward_threshold_100": f1 - float(words > 100),
    }

    if row["dataset"].lower().startswith("triviaqa"):
        metrics.update({
            "triviaqa_em": best_score(
                triviaqa_em, raw, refs
            ),
            "triviaqa_f1": best_score(
                triviaqa_f1, raw, refs
            ),
            "answer_containment": best_score(
                answer_containment, raw, refs
            ),
        })

    metrics.update({
        "reference_acc": row["acc"],
        "reference_em": row["em"],
        "reference_f1": row["f1"],
        "reference_precision": row["precision"],
        "reference_recall": row["recall"],
    })

    return metrics


def validate_predictions(rows, expected_ids, expected_configs):
    groups = defaultdict(dict)

    for row in rows:
        key = (
            row["dataset"],
            row["model"],
            row["configuration"]
        )

        qid = str(row["id"])

        if qid in groups[key]:
            raise ValueError(f"Duplicate prediction: {key}, {qid}")

        groups[key][qid] = row

    datasets = {row["dataset"] for row in rows}

    for dataset in datasets:
        for config in expected_configs:

            sft = groups.get((dataset, "sft", config), {})
            ppo = groups.get((dataset, "ppo", config), {})

            if set(sft) != expected_ids:
                raise ValueError(f"Incomplete SFT results: {config}")

            if set(ppo) != expected_ids:
                raise ValueError(f"Incomplete PPO results: {config}")

            for qid in expected_ids:
                if sft[qid]["question"] != ppo[qid]["question"]:
                    raise ValueError(f"Question mismatch: {qid}")

                if sft[qid]["gold_answers"] != ppo[qid]["gold_answers"]:
                    raise ValueError(f"Reference mismatch: {qid}")

            print(
                f"Validation passed: {dataset}, "
                f"{config}, {len(expected_ids)} paired questions"
            )

    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--dataset-file", type=Path, required=True
    )
    parser.add_argument(
        "--configs", nargs="+", default=["baseline"]
    )
    args = parser.parse_args()

    with args.input.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    if not rows:
        raise ValueError("No experiment results found.")

    expected_rows = json.loads(
        args.dataset_file.read_text(encoding="utf-8")
    )

    expected = {
        str(r["id"]): r for r in expected_rows
    }

    expected_ids = set(expected)

    if not expected_ids or len(expected) != len(expected_rows):
        raise ValueError("Invalid evaluation dataset")

    dataset_names = {r["dataset"] for r in rows}

    allowed_names = {
        args.dataset_file.stem,
        re.sub(r"_\d+$", "", args.dataset_file.stem)
    }

    if len(dataset_names) != 1 or not dataset_names.issubset(allowed_names):
        raise ValueError("Dataset name mismatch")

    if {r["configuration"] for r in rows} != set(args.configs):
        raise ValueError("Unexpected configurations")

    if {r["model"] for r in rows} != {"sft", "ppo"}:
        raise ValueError("Unexpected model variants")

    validate_predictions(
        rows, expected_ids, args.configs
    )

    for row in rows:
        original = expected[str(row["id"])]

        if row["question"] != original["question"]:
            raise ValueError("Original question mismatch")

        if row["gold_answers"] != original["answers"]:
            raise ValueError("Original references mismatch")

    print("All predictions match the evaluation dataset.")

    groups = defaultdict(list)
    individual_scores = []

    for row in rows:
        key = (
            row["dataset"],
            row["model"],
            row["configuration"]
        )

        metrics = evaluate(row)

        groups[key].append(metrics)

        individual_scores.append({
            "dataset": row["dataset"],
            "model": row["model"],
            "configuration": row["configuration"],
            "id": str(row["id"]),
            **metrics
        })

    summary = []

    for key, values in sorted(groups.items()):
        record = {
            "dataset": key[0],
            "model": key[1],
            "configuration": key[2],
            "n_questions": len(values)
        }

        for metric in values[0]:
            record[metric] = round(
                mean(v[metric] for v in values), 6
            )

        summary.append(record)

        print(
            key,
            "N =", record["n_questions"],
            "F1 =", record["f1"],
            "Full F1 =", record["full_f1"],
            "Words =", record["answer_words"]
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(summary[0])
        )
        writer.writeheader()
        writer.writerows(summary)

    individual_path = args.output.with_name(
        args.output.stem + "_individual.csv"
    )

    with individual_path.open(
        "x", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(individual_scores[0])
        )
        writer.writeheader()
        writer.writerows(individual_scores)

    print("Individual scores saved:", individual_path)
    print("Evaluation completed.")
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
