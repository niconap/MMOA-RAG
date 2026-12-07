"""Run the repository's single-A100 HotpotQA PPO wall-time benchmark."""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

TRAINER = Path("training/local/mappo_8b/train.py")
SBU_PER_GPU_HOUR = 128  # SURF Snellius A100 accounting weight.
STOP_SIGNALS = (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check inputs on the login node without using a GPU")
    parser.add_argument("--model", default="models/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--adapter", default="outputs/hotpotqa_sft2000_offload_20261111_123816_427661/final_adapter")
    parser.add_argument("--questions", default="data/hotpotqa/sft_2000/questions.json")
    parser.add_argument("--train-split", default="data/hotpotqa/train.json")
    parser.add_argument("--tuning-split", default="data/hotpotqa/tuning.json")
    parser.add_argument("--eval-split", default="data/hotpotqa/eval.json")
    parser.add_argument("--pilot", default="data/hotpotqa/pilot")
    parser.add_argument("--index-dir", default="data/wikipedia/contriever_shards")
    parser.add_argument("--db", default="data/wikipedia/passages.sqlite")
    parser.add_argument("--retriever-model", default="facebook/contriever")
    parser.add_argument("--questions-per-update", type=int, default=4)
    parser.add_argument("--max-context", type=int, default=2304)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--threads", type=int, default=int(os.getenv("SLURM_CPUS_PER_TASK", "18")))
    args = parser.parse_args()
    if min(args.questions_per_update, args.max_context, args.max_new_tokens, args.threads) < 1:
        parser.error("Batch size, token limits and threads must be positive.")
    if args.threads > int(os.getenv("SLURM_CPUS_PER_TASK", str(args.threads))):
        parser.error("--threads exceeds the CPUs allocated by Slurm.")
    return args


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def preflight(args):
    model, adapter, pilot, index = map(Path, (args.model, args.adapter, args.pilot, args.index_dir))
    required = [
        TRAINER, TRAINER.with_name("core.py"), TRAINER.with_name("engine.py"),
        TRAINER.with_name("persistence.py"), TRAINER.with_name("retrieval.py"),
        *(TRAINER.parent / "vendor" / name for name in (
            "author_rewards.py", "contriever_local.py", "normalize_answers.py",
            "normalize_text.py", "selector_parsing.py",
        )),
        model / "config.json", adapter / "adapter_config.json", index / "manifest.json",
        Path(args.questions), Path(args.train_split), Path(args.tuning_split),
        Path(args.eval_split), Path(args.db),
        *(pilot / name for name in ("questions.json", "sft_train.json", "sft_audit.json")),
    ]
    shard_map = model / "model.safetensors.index.json"
    if shard_map.is_file():
        required.extend(model / name for name in sorted(set(load(shard_map)["weight_map"].values())))
    else:
        required.append(model / "model.safetensors")
    adapter_weights = adapter / "adapter_model.safetensors"
    required.append(adapter_weights if adapter_weights.is_file() else adapter / "adapter_model.bin")
    manifest_path = index / "manifest.json"
    if manifest_path.is_file():
        manifest = load(manifest_path)
        if not manifest["complete"] or sum(s["rows"] for s in manifest["sources"].values()) != 21015324:
            raise ValueError(f"Incomplete full-corpus Contriever index: {manifest_path}")
        required.extend(index / shard[key] for source in manifest["sources"].values()
                        for shard in source["shards"] for key in ("index", "ids"))
    missing = [str(path) for path in required if not path.is_file() or path.stat().st_size == 0]
    if missing:
        examples = "\n  ".join(missing[:20])
        raise ValueError(f"{len(missing)} required files missing or empty. Finish the transfer first.\n  {examples}")

    # Use the same data validation and import the same dependencies as the real trainer.
    sys.path.insert(0, str(TRAINER.parent.resolve()))
    from train import AutoConfig, AutoTokenizer, Prompts, torch, training_questions
    import faiss  # noqa: F401  (the trainer's retrieval subprocess needs this)

    AutoConfig.from_pretrained(args.retriever_model, local_files_only=True)
    AutoTokenizer.from_pretrained(args.retriever_model, local_files_only=True)
    AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    Prompts(args.pilot)
    pool = training_questions(args.questions, args.train_split, [args.tuning_split, args.eval_split], seed=42)
    if len(pool) < args.questions_per_update:
        raise ValueError("The training pool is smaller than one PPO rollout batch.")
    if not args.check:
        if torch.cuda.device_count() != 1 or "A100" not in torch.cuda.get_device_name(0):
            raise ValueError("Expected exactly one CUDA-visible NVIDIA A100.")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    full_size = len({str(row["id"]) for row in load(args.train_split)})
    return len(pool), full_size


def read_run_path(reader):
    while True:
        position = reader.tell()
        line = reader.readline()
        if not line.endswith("\n"):
            reader.seek(position)
            return None
        if line.startswith("Run directory: "):
            return Path(line[len("Run directory: "):].strip())


def committed_progress(run):
    """Only count metrics whose matching checkpoint has been atomically committed."""
    if run is None:
        return 0, 0, None
    checkpoints = [path for path in run.glob("checkpoint_*")
                   if re.fullmatch(r"checkpoint_\d{6}", path.name) and (path / "complete.json").is_file()]
    if not checkpoints:
        return 0, 0, None
    checkpoint = max(checkpoints)
    marker = checkpoint / "complete.json"
    step = int(checkpoint.name.rsplit("_", 1)[1])
    if load(marker)["step"] != step:
        raise ValueError(f"Checkpoint step mismatch: {checkpoint}")
    if step == 0:
        return 0, 0, checkpoint
    metrics = load(run / "updates" / f"update_{step:06d}.json")["metrics"]
    if metrics["step"] != step:
        raise ValueError(f"Update metrics step mismatch: {checkpoint}")
    return step, metrics["questions_seen"], checkpoint


def write_report(folder, run, args, pool_size, full_size, started, status, optimized_batches, exit_code=None):
    step, questions, checkpoint = committed_progress(run)
    if questions != step * args.questions_per_update or questions > pool_size:
        raise ValueError("Committed checkpoint and question count disagree.")
    for batch in range(len(optimized_batches) + 1, step + 1):
        metrics = load(run / "updates" / f"update_{batch:06d}.json")["metrics"]
        optimized_batches.append(any("skipped" not in epoch for epoch in metrics["epochs"]))
    elapsed = time.time() - started
    # Include initialization, retrieval, training and checkpoint writes through the last commit.
    seconds_to_commit = max(0, (checkpoint / "complete.json").stat().st_mtime - started) if questions else 0
    rate = questions * 3600 / seconds_to_commit if seconds_to_commit else None
    report = {
        "status": status,
        "trainer_exit_code": exit_code,
        "run_directory": str(run) if run else None,
        "latest_checkpoint": str(checkpoint) if checkpoint else None,
        "completed_ppo_updates": step,
        "unique_questions_in_committed_batches": questions,
        "unique_questions_with_optimizer_step": sum(optimized_batches) * args.questions_per_update,
        "questions_per_update": args.questions_per_update,
        "ppo_pool_questions": pool_size,
        "ppo_pool_percent_covered": 100 * questions / pool_size,
        "ppo_pool_questions_left": pool_size - questions,
        "ppo_pool_tail_outside_full_batches": pool_size % args.questions_per_update,
        "full_training_split_questions": full_size,
        "full_training_split_percent_covered": 100 * questions / full_size,
        "seconds_through_last_committed_update": seconds_to_commit,
        "benchmark_elapsed_seconds_at_report": elapsed,
        "benchmark_sbu_at_report_estimate": elapsed * SBU_PER_GPU_HOUR / 3600,
        "questions_per_gpu_hour_through_last_commit": rate,
        "sbu_per_a100_gpu_hour": SBU_PER_GPU_HOUR,
        "projected_ppo_pool_one_pass_gpu_hours": pool_size / rate if rate else None,
        "projected_ppo_pool_one_pass_sbu": SBU_PER_GPU_HOUR * pool_size / rate if rate else None,
        "projected_full_split_one_pass_gpu_hours": full_size / rate if rate else None,
        "projected_full_split_one_pass_sbu": SBU_PER_GPU_HOUR * full_size / rate if rate else None,
    }
    path = folder / "coverage.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return report


def benchmark(args, sizes, started, stop):
    job_id = os.environ["SLURM_JOB_ID"]
    folder = Path("outputs", f"mappo_a100_benchmark_{job_id}").resolve()
    folder.mkdir(parents=True, exist_ok=False)
    print(f"Coverage report: {folder / 'coverage.json'}")
    print(f"Trainer log: {folder / 'trainer.log'}")
    target = sizes[0] // args.questions_per_update
    cmd = [sys.executable, "-u", str(TRAINER), "--updates", str(target)]
    for key, value in vars(args).items():
        if key != "check":
            cmd.extend(["--" + key.replace("_", "-"), str(value)])

    run, last_step = None, 0
    optimized_batches = []
    write_report(folder, run, args, *sizes, started, "running", optimized_batches)
    log_path = folder / "trainer.log"
    with log_path.open("w", encoding="utf-8") as log, log_path.open(encoding="utf-8") as reader:
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        interrupt_sent = None
        hard_stop_sent = False
        try:
            while True:
                if run is None:
                    run = read_run_path(reader)
                code = process.poll()
                if code is not None:
                    if run is None:
                        run = read_run_path(reader)
                    break
                if stop["signal"] is not None and interrupt_sent is None:
                    interrupt_sent = time.monotonic()
                    send_to_group(process, signal.SIGINT)
                elif interrupt_sent is not None and not hard_stop_sent and time.monotonic() - interrupt_sent >= 45:
                    send_to_group(process, signal.SIGKILL)
                    hard_stop_sent = True
                step, _, _ = committed_progress(run)
                if step != last_step:
                    write_report(folder, run, args, *sizes, started, "running", optimized_batches)
                    last_step = step
                time.sleep(2)
        finally:
            # Also stop retrieval subprocesses if reporting fails or training is interrupted.
            send_to_group(process, signal.SIGKILL)
            process.wait()

    if code == 0:
        status = "target_reached"
    elif stop["signal"] == signal.SIGUSR1 and code in (-signal.SIGINT, -signal.SIGKILL, 130):
        status = "walltime_cutoff"
    elif stop["signal"] is not None:
        status = "interrupted"
    else:
        status = "trainer_failed"
    report = write_report(folder, run, args, *sizes, started, status, optimized_batches, code)
    print(json.dumps(report, indent=2))
    return 0 if status in ("target_reached", "walltime_cutoff") else 1


def send_to_group(process, sig):
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        pass


def main():
    started = time.time()
    args = arguments()
    stop = {"signal": None}

    def request_stop(signum, _frame):
        if stop["signal"] is None:
            stop["signal"] = signum

    if not args.check:
        if "SLURM_JOB_ID" not in os.environ:
            raise ValueError("Submit the .slurm script with sbatch, or pass --check on the login node.")
        for sig in STOP_SIGNALS:
            signal.signal(sig, request_stop)
    sizes = preflight(args)
    print(f"Validated PPO pool: {sizes[0]:,} questions. Full training split: {sizes[1]:,} questions.")
    if args.check:
        return 0
    if stop["signal"] is not None:
        raise ValueError("Allocation ended during preflight, before PPO training started.")
    return benchmark(args, sizes, started, stop)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, ImportError, KeyError) as exc:
        sys.exit(f"Benchmark error: {exc}")
