import argparse
import json
from pathlib import Path
from collections import Counter

parser = argparse.ArgumentParser()
parser.add_argument("--input", type=Path, required=True)
parser.add_argument("--output-dir", type=Path, required=True)
args = parser.parse_args()

data = json.loads(args.input.read_text())

def question_key(row):
    return row["question"].replace(" ", "")

counts = Counter(question_key(row) for row in data)

filtered = [
    row for row in data
    if counts[question_key(row)] == 1
]

excluded = [
    row for row in data
    if counts[question_key(row)] > 1
]

args.output_dir.mkdir(parents=True, exist_ok=True)

for name, rows in [
    ("train_filtered.json", filtered),
    ("train_excluded_collisions.json", excluded)
]:
    (args.output_dir / name).write_text(
        json.dumps(rows, ensure_ascii=False, indent=2)
    )

with (args.output_dir / "train_answers.jsonl").open("w") as f:
    for row in filtered:
        f.write(json.dumps({
            "question": row["question"],
            "answer": row["answer"]
        }, ensure_ascii=False) + "\n")

print("Original records:", len(data))
print("Retained records:", len(filtered))
print("Excluded records:", len(excluded))

assert len({question_key(r) for r in filtered}) == len(filtered)
