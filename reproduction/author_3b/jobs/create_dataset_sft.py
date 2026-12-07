#!/usr/bin/env python3

import argparse
import copy
import json
import os
from pathlib import Path

import yaml


DATASETS = {
    "ambigqa": "ambigqa",
    "2wikimultihopqa": "2wiki",
}

PROJECT = Path.cwd()

SOURCE_CONFIG = PROJECT / "reproduction/author_3b/configs/hotpotqa/sft_full.yaml"
SOURCE_JOB = PROJECT / "reproduction/author_3b/jobs/sft_full.sbatch"

DATA_ROOT = Path(os.environ.get("MMOA_DATA_ROOT", "data/prepared")).resolve()


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(
            f"Expected exactly one occurrence of {old!r}; "
            f"found {text.count(old)}"
        )
    return text.replace(old, new)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS)
    args = parser.parse_args()

    dataset = args.dataset
    short_name = DATASETS[dataset]

    # Dataset-specific prepared SFT data
    sft_file = (
        DATA_ROOT
        / dataset
        / f"{dataset}_train_sft_qr_selector_generator_data.json"
    )

    if not sft_file.is_file() or sft_file.stat().st_size == 0:
        raise FileNotFoundError(
            f"Prepared SFT dataset missing: {sft_file}"
        )

    # Read successful HotpotQA configuration
    config = yaml.safe_load(SOURCE_CONFIG.read_text())

    original_dataset = config.get("dataset")

    if (
        not isinstance(original_dataset, str)
        or not original_dataset.strip()
        or "," in original_dataset
    ):
        raise RuntimeError(
            "Expected one registered HotpotQA SFT dataset. "
            f"Found: {original_dataset!r}"
        )

    # Find the actual LLaMA-Factory dataset registry
    registry_dir = Path(config["dataset_dir"])
    if not registry_dir.is_absolute():
        registry_dir = PROJECT / registry_dir

    registry_path = registry_dir / "dataset_info.json"

    registry = json.loads(registry_path.read_text())

    if original_dataset not in registry:
        raise KeyError(
            f"Original dataset {original_dataset!r} "
            f"not found in {registry_path}"
        )

    original_entry = registry[original_dataset]

    if "file_name" not in original_entry:
        raise RuntimeError(
            "Original dataset registration has no file_name. "
            "Inspect it before adapting."
        )

    # Keep the original data format and column mappings
    new_dataset_name = f"mmoa_{dataset}_sft"

    new_entry = copy.deepcopy(original_entry)
    new_entry["file_name"] = str(sft_file)

    if new_dataset_name in registry:
        if registry[new_dataset_name] != new_entry:
            raise RuntimeError(
                f"Conflicting existing registration: {new_dataset_name}"
            )
    else:
        registry[new_dataset_name] = new_entry

    # Clone all original training hyperparameters
    config["dataset"] = new_dataset_name

    config["output_dir"] = str(
        PROJECT / "outputs/author_mmoa" / dataset / "sft_full"
    )

    # Check that no other dataset-specific HotpotQA paths remain
    remaining = [
        (key, value)
        for key, value in config.items()
        if isinstance(value, str)
        and "hotpotqa" in value.lower()
    ]

    if remaining:
        raise RuntimeError(
            f"Unmodified HotpotQA references in YAML: {remaining}"
        )

    # Guard against accidentally inheriting a fixed training length
    if config.get("max_steps", -1) not in (-1, None):
        raise RuntimeError(
            "Source YAML specifies max_steps. "
            "Check the intended training length manually."
        )

    output_config = (
        PROJECT / "reproduction/author_3b/configs" / dataset / "sft_full.yaml"
    )

    output_job = (
        PROJECT / "reproduction/author_3b/jobs" / f"{short_name}_sft_full.sbatch"
    )

    if output_config.exists() or output_job.exists():
        raise FileExistsError(
            f"Refusing to overwrite {output_config} or {output_job}"
        )

    # Modify only dataset-specific Slurm identifiers
    job_text = SOURCE_JOB.read_text()

    job_text = replace_once(
        job_text,
        "--job-name=mmoa_sft_full",
        f"--job-name={short_name}_sft",
    )

    job_text = replace_once(
        job_text,
        "logs/sft/sft_full_%j.out",
        f"logs/sft/{short_name}_sft_%j.out",
    )

    job_text = replace_once(
        job_text,
        "logs/sft/sft_full_%j.err",
        f"logs/sft/{short_name}_sft_%j.err",
    )

    job_text = replace_once(
        job_text,
        "reproduction/author_3b/configs/hotpotqa/sft_full.yaml",
        f"reproduction/author_3b/configs/{dataset}/sft_full.yaml",
    )

    # Write files
    output_config.parent.mkdir(parents=True, exist_ok=True)
    (PROJECT / "logs/sft").mkdir(parents=True, exist_ok=True)

    registry_path.write_text(
        json.dumps(registry, indent=2, ensure_ascii=False) + "\n"
    )

    output_config.write_text(
        yaml.safe_dump(config, sort_keys=False)
    )

    output_job.write_text(job_text)

    print("\n=== DATASET SFT CONFIGURATION CREATED ===")
    print("Dataset:", dataset)
    print("SFT file:", sft_file)
    print("Registered name:", new_dataset_name)
    print("Registry:", registry_path)
    print("Configuration:", output_config)
    print("Slurm script:", output_job)
    print("Model output:", config["output_dir"])
    print("Training epochs:", config.get("num_train_epochs"))
    print("Learning rate:", config.get("learning_rate"))
    print("GPUs: 4 (inherited from Slurm script)")


if __name__ == "__main__":
    main()
