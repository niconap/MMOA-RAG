import argparse
import hashlib
import json
from pathlib import Path
from contextlib import nullcontext

from aligned_models import load_models, TRAINING_DATASET, SFT_PATH, PPO_PATH
from aligned_pipeline_batched import prepare_questions_batch, generate_answers_batch
from retrieval_config import RETRIEVAL_CONFIG


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--retriever-url")
    parser.add_argument(
        "--mode",
        choices=["baseline", "ablation"],
        required=True
    )
    parser.add_argument(
        "--validate-only",
        action="store_true"
    )

    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.resume and args.mode != "baseline":
        parser.error("Resume currently supports baseline only")

    data = json.loads(args.dataset.read_text())

    assert data, "Empty dataset"
    assert len({str(q["id"]) for q in data}) == len(data)

    for item in data:
        assert isinstance(item["question"], str)
        assert item["question"].strip()
        assert isinstance(item["answers"], list)
        assert item["answers"]
        assert all(
            isinstance(a, str) and a.strip()
            for a in item["answers"]
        )

    configurations = (
        ["A", "B", "C", "D"]
        if args.mode == "ablation"
        else ["A"]
    )

    expected = len(data) * 2 * len(configurations)

    print("Dataset:", args.dataset.stem)
    print("Questions:", len(data))
    print("Configurations:", configurations)
    print("Models: SFT and PPO")
    print("Expected predictions:", expected)

    if args.validate_only:
        print("Validation completed. No inference performed.")
        return

    if not args.retriever_url:
        parser.error("--retriever-url is required for inference")

    args.output.mkdir(parents=True, exist_ok=args.resume)

    identity = {
        "dataset": str(args.dataset.resolve()),
        "dataset_sha256": hashlib.sha256(
            args.dataset.read_bytes()
        ).hexdigest(),
        "mode": args.mode,
        "configurations": configurations,
        "models": ["sft", "ppo"],
        "training_dataset": TRAINING_DATASET,
        "sft_checkpoint": str(SFT_PATH.resolve()),
        "ppo_checkpoint": str(PPO_PATH.resolve()),
        "rewriter_tokens": 100,
        "selector_tokens": 29,
        "generator_tokens": {
            "A": 100, "B": 256,
            "C": 100, "D": 256
        },
        "retrieval_config": RETRIEVAL_CONFIG,
        "decoding": "greedy",
        "rewriter_batch_size": 16,
        "selector_batch_size": 4,
        "generator_batch_size": 4,
        "expected_predictions": expected,
    }

    identity_path = args.output / "identity.json"

    if args.resume:
        if not identity_path.exists():
            raise RuntimeError("Missing experiment identity")

        previous = json.loads(identity_path.read_text())

        if previous != identity:
            raise RuntimeError("Experiment identity mismatch")
    else:
        identity_path.write_text(json.dumps(identity, indent=2))

    predictions_path = args.output / "predictions.jsonl"
    completed = set()

    if args.resume and predictions_path.exists():
        with predictions_path.open("rb+") as f:
            content = f.read()
            if content and not content.endswith(b"\n"):
                backup = predictions_path.with_name(
                    "predictions_before_recovery.jsonl"
                )
                with backup.open("xb") as saved:
                    saved.write(content)
                last_newline = content.rfind(b"\n")
                f.truncate(last_newline + 1)
                print("Incomplete final line removed; backup saved.")

        with predictions_path.open() as previous:
            for line in previous:
                record = json.loads(line)
                key = (
                    record["model"],
                    str(record["id"]),
                    record["configuration"]
                )
                if key in completed:
                    raise RuntimeError("Duplicate prediction")
                completed.add(key)

    print("Existing predictions:", len(completed))

    model, tokenizer = load_models()

    with predictions_path.open("a" if args.resume else "x") as handle:

        for variant in ["sft", "ppo"]:

            context = (
                model.disable_adapter()
                if variant == "sft"
                else nullcontext()
            )

            with context:

                for start in range(0, len(data), 16):

                    batch = data[start:start + 16]

                    if args.resume:
                        batch = [
                            item for item in batch
                            if (variant, str(item["id"]), "baseline")
                            not in completed
                        ]

                    if not batch:
                        continue
                    questions = [item["question"] for item in batch]
                    references = [item["answers"] for item in batch]

                    prepared_batch = prepare_questions_batch(
                        model, tokenizer, questions,
                        args.retriever_url
                    )

                    assert len(prepared_batch) == len(batch)

                    for configuration in configurations:

                        results = generate_answers_batch(
                            model, tokenizer, questions,
                            prepared_batch, references,
                            configuration, batch_size=4
                        )

                        assert len(results) == len(batch)

                        for item, prepared, result in zip(
                            batch, prepared_batch, results
                        ):
                            record = {
                                "dataset": args.dataset.stem,
                                "id": str(item["id"]),
                                "question": item["question"],
                                "gold_answers": item["answers"],
                                "model": variant,
                                "retrieval": True,
                                **prepared,
                                **result,
                            }

                            if args.mode == "baseline":
                                record["configuration"] = "baseline"

                            handle.write(json.dumps(record) + "\n")
                            handle.flush()

                    print(
                        variant,
                        min(start + 16, len(data)),
                        "/", len(data),
                        "completed",
                        flush=True
                    )

    print("Experiment completed successfully.")


if __name__ == "__main__":
    main()
