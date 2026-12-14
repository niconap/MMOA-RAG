"""Probe the frozen SFT evidence reward on saved AmbigQA selections."""

import argparse
from contextlib import closing
from functools import cache
import hashlib
import json
from pathlib import Path
import sqlite3
from statistics import mean

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from evidence_gain import EvidenceGain


def replay(source, output, limit):
    block_bytes = source.read_bytes()
    block = json.loads(block_bytes)
    identity = json.loads(source.with_name("identity.json").read_text())
    if block["signature"] != identity["signature"]:
        raise ValueError("Saved answers do not match the run identity.")

    config = identity["config"]
    rows = block["records"][:limit]
    if len(rows) < 2:
        raise ValueError("At least two questions are required for shuffled evidence.")
    selected = [row["conditions"]["baseline"]["selector"]["selected_doc_ids"] for row in rows]
    model = AutoModelForCausalLM.from_pretrained(
        config["model"], torch_dtype=torch.bfloat16, local_files_only=True,
    ).to("cuda").eval()
    tokenizer = AutoTokenizer.from_pretrained(config["model"], local_files_only=True)
    scorer = EvidenceGain(tokenizer)
    results = []
    with closing(sqlite3.connect(Path(config["db"]).as_uri() + "?mode=ro", uri=True)) as db:
        @cache
        def passage(doc_id):
            row = db.execute("SELECT title, text FROM passages WHERE id = ?", (str(doc_id),)).fetchone()
            if row is None:
                raise ValueError(f"Unknown passage ID: {doc_id}")
            return "\n".join(row)

        for index, row in enumerate(rows):
            # For the control, use another question's selected passages.
            shuffled_ids = selected[(index + 1) % len(rows)]
            controls = {
                "selected": [passage(doc_id) for doc_id in selected[index]],
                "shuffled": [passage(doc_id) for doc_id in shuffled_ids],
                "answer_mention": [f"The phrase {row['reference']} appears in this passage."],
            }
            scores = {}
            for name, documents in controls.items():
                gain, bonus = scorer.measure(model, row["question"], documents, row["reference"])
                scores[name] = {"log_probability_gain": gain, "bonus": bonus}
            results.append({
                "id": row["id"], "selected_count": len(selected[index]),
                "shuffled_count": len(shuffled_ids), "scores": scores,
            })
            print(f"Scored {index + 1}/{len(rows)} questions", flush=True)

    # Report paired comparisons only where both retrieval arms supplied passages.
    pairs = [row for row in results if row["selected_count"] and row["shuffled_count"]]
    summary = {
        name: {
            "mean_log_probability_gain": mean(row["scores"][name]["log_probability_gain"] for row in pairs),
            "mean_bonus": mean(row["scores"][name]["bonus"] for row in pairs),
            "positive_bonus": sum(row["scores"][name]["bonus"] > 0 for row in pairs),
        }
        for name in controls
    } if pairs else {}
    selected_wins = {
        name: sum(
            row["scores"]["selected"]["bonus"] > row["scores"][name]["bonus"] + 1e-6
            for row in pairs
        )
        for name in ("shuffled", "answer_mention")
    }
    report = {
        "input_sha256": hashlib.sha256(block_bytes).hexdigest(),
        "source": str(source), "scorer": config["model"], "questions": len(rows),
        "nonempty_pairs": len(pairs), "selected_bonus_wins": selected_wins,
        "summary": summary, "per_question": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    print(json.dumps({key: value for key, value in report.items() if key != "per_question"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("outputs/ambigqa_components_checkpoint74/block_0000.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=32)
    args = parser.parse_args()
    if args.limit < 2:
        parser.error("--limit must be at least 2")
    if args.output.exists():
        parser.error("--output already exists")
    replay(args.source, args.output, args.limit)
