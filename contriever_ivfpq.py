#!/usr/bin/env python3
"""Build and compare a CPU IVF-PQ index using the existing Contriever shards."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import faiss
import numpy as np

from tools.compare_mappo.vendor.contriever_local import (
    encode_questions, positive, search_vectors, write_json,
)

FLAT_DIR = "data/wikipedia/contriever_shards"
MODEL = "facebook/contriever"
CORPUS_SIZE = 21_015_324
DIMENSION = 768


def read_manifest(directory):
    payload = (directory / "manifest.json").read_bytes()
    manifest = json.loads(payload)
    shards = [shard for name in sorted(manifest["sources"])
              for shard in manifest["sources"][name]["shards"]]
    source_rows = sum(source["rows"] for source in manifest["sources"].values())
    if (not manifest["complete"] or manifest["model"] != MODEL or manifest["normalized"]
            or manifest["metric"] != "inner_product" or source_rows != CORPUS_SIZE
            or sum(shard["rows"] for shard in shards) != source_rows):
        raise ValueError("Expected the complete unnormalized Contriever Wikipedia index.")
    return manifest, shards, hashlib.sha256(payload).hexdigest()


def flat_shard(directory, shard):
    index = faiss.read_index(str(directory / shard["index"]))
    if (not isinstance(index, faiss.IndexFlat) or index.ntotal != shard["rows"]
            or index.d != DIMENSION or index.metric_type != faiss.METRIC_INNER_PRODUCT):
        raise ValueError(f"Invalid exact index shard: {shard['index']}")
    return index


def training_sample(directory, shards, count, seed):
    sample = np.empty((count, DIMENSION), dtype=np.float32)
    rng = np.random.default_rng(seed)
    selected = np.sort(rng.choice(CORPUS_SIZE, size=count, replace=False))
    offset = 0
    for shard in shards:
        end = offset + shard["rows"]
        first, last = selected.searchsorted([offset, end])
        if first != last:
            flat = flat_shard(directory, shard)
            vectors = faiss.rev_swig_ptr(flat.get_xb(), flat.ntotal * DIMENSION)
            sample[first:last] = vectors.reshape(-1, DIMENSION)[selected[first:last] - offset]
            del vectors, flat
        offset = end
    return sample


def build(args):
    _, shards, manifest_hash = read_manifest(args.flat_dir)
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    if DIMENSION % args.pq_bytes or not max(args.nlist, 256) <= args.sample_size <= CORPUS_SIZE:
        raise ValueError("PQ bytes must divide 768, and sample size must cover all centroids.")
    missing = [args.flat_dir / shard[key] for shard in shards for key in ("index", "ids")
               if not (args.flat_dir / shard[key]).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} shard files missing, starting with {missing[0]}")

    started = time.perf_counter()
    print(f"Sampling {args.sample_size:,} existing vectors across {len(shards)} shards.")
    sample = training_sample(args.flat_dir, shards, args.sample_size, args.seed)
    quantizer = faiss.IndexFlatIP(DIMENSION)
    index = faiss.IndexIVFPQ(quantizer, DIMENSION, args.nlist, args.pq_bytes, 8,
                           faiss.METRIC_INNER_PRODUCT)
    index.cp.seed = args.seed
    index.pq.cp.seed = args.seed
    print(f"Training IVF{args.nlist},PQ{args.pq_bytes}x8 on CPU.")
    index.train(sample)
    del sample

    # The DPR passage database uses canonical decimal IDs 1 through CORPUS_SIZE.
    seen = np.zeros(CORPUS_SIZE + 1, dtype=bool)
    for number, shard in enumerate(shards, 1):
        flat = flat_shard(args.flat_dir, shard)
        raw_ids = json.loads((args.flat_dir / shard["ids"]).read_text())
        ids = np.asarray(raw_ids, dtype=np.int64)
        if (len(ids) != flat.ntotal or ids.min() < 1 or ids.max() > CORPUS_SIZE
                or ids.astype(str).tolist() != raw_ids
                or np.unique(ids).size != len(ids) or seen[ids].any()):
            raise ValueError(f"Invalid or duplicate passage IDs in {shard['ids']}")
        seen[ids] = True
        for start in range(0, flat.ntotal, 20_000):
            stop = min(start + 20_000, flat.ntotal)
            index.add_with_ids(flat.reconstruct_n(start, stop - start), ids[start:stop])
        del flat
        if number == 1 or number % 10 == 0 or number == len(shards):
            print(f"Encoded {number}/{len(shards)} shards. {index.ntotal:,} passages.")
    if index.ntotal != CORPUS_SIZE or not seen[1:].all():
        raise ValueError("IVF-PQ index did not receive the complete passage set.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ivfpq-", dir=args.output.parent) as temporary:
        staged = Path(temporary) / "completed"
        staged.mkdir()
        index_file = staged / "index.faiss"
        faiss.write_index(index, str(index_file))
        metadata = {
            "source_manifest_sha256": manifest_hash,
            "passages": index.ntotal,
            "dimensions": index.d,
            "metric": "inner_product",
            "nlist": index.nlist,
            "pq_bytes": args.pq_bytes,
            "sample_size": args.sample_size,
            "seed": args.seed,
            "index_bytes": index_file.stat().st_size,
            "build_seconds": time.perf_counter() - started,
        }
        write_json(staged / "metadata.json", metadata)
        staged.rename(args.output)
    print(f"Saved {args.output} ({metadata['index_bytes'] / 2**30:.2f} GiB).")


def load_ivfpq(directory, manifest_hash):
    metadata = json.loads((directory / "metadata.json").read_text())
    index_file = directory / "index.faiss"
    if (metadata["source_manifest_sha256"] != manifest_hash
            or index_file.stat().st_size != metadata["index_bytes"]):
        raise ValueError("IVF-PQ index and exact-index manifest do not match.")
    index = faiss.read_index(str(index_file))
    if (not isinstance(index, faiss.IndexIVFPQ) or not index.is_trained
            or index.ntotal != CORPUS_SIZE or index.d != DIMENSION
            or index.metric_type != faiss.METRIC_INNER_PRODUCT or index.nlist != metadata["nlist"]
            or index.code_size != metadata["pq_bytes"]):
        raise ValueError("Invalid IVF-PQ index.")
    return index, metadata


def search_ivfpq(index, queries, k, nprobe):
    if nprobe > index.nlist:
        raise ValueError(f"nprobe {nprobe} exceeds the {index.nlist} IVF lists.")
    index.nprobe = nprobe
    _, ids = index.search(queries, k)
    if (ids < 1).any():
        raise ValueError(f"IVF-PQ returned fewer than {k} results. Increase nprobe.")
    return ids.astype(str)


def compare(args):
    manifest, _, manifest_hash = read_manifest(args.flat_dir)
    rows = json.loads(args.queries.read_text())
    if not isinstance(rows, list) or not rows or any(
        not isinstance(row, dict) or not isinstance(row.get("question"), str)
        or not row["question"].strip() for row in rows
    ):
        raise ValueError("Expected a JSON array of records with nonempty question strings.")
    unique = list(dict.fromkeys(row["question"] for row in rows))
    rng = np.random.default_rng(args.seed)
    selected = rng.choice(len(unique), size=min(args.limit, len(unique)), replace=False)
    examples = [{"question": unique[i]} for i in selected]
    if args.output.exists():
        raise FileExistsError(f"Choose a new report path: {args.output}")

    started = time.perf_counter()
    index, metadata = load_ivfpq(args.ivfpq_dir, manifest_hash)
    ivfpq_load_seconds = time.perf_counter() - started
    if max(args.nprobe) > index.nlist or args.top_k > index.ntotal:
        raise ValueError("nprobe must fit the IVF lists, and top-k must fit the corpus.")

    started = time.perf_counter()
    queries = encode_questions(examples, args.model, "cpu", args.batch_size)
    encoding_seconds = time.perf_counter() - started
    batches = [queries[i:i + args.batch_size] for i in range(0, len(queries), args.batch_size)]
    exact_ids, exact_times = [], []
    for batch in batches:
        started = time.perf_counter()
        _, ids = search_vectors(batch, args.flat_dir, manifest, args.top_k)
        exact_times.append(time.perf_counter() - started)
        exact_ids.extend(ids.tolist())

    results = []
    for probe in args.nprobe:
        approximate_ids, search_times = [], []
        for batch in batches:
            started = time.perf_counter()
            approximate_ids.extend(search_ivfpq(index, batch, args.top_k, probe).tolist())
            search_times.append(time.perf_counter() - started)
        overlap = [len(set(a) & set(b)) / args.top_k for a, b in zip(exact_ids, approximate_ids)]
        results.append({
            "nprobe": probe,
            "mean_exact_top_k_overlap": float(np.mean(overlap)),
            "exact_top_1_in_approximate_top_k": float(np.mean([
                exact[0] in approx for exact, approx in zip(exact_ids, approximate_ids)
            ])),
            "search_batch_seconds": search_times,
            "median_search_batch_seconds": float(np.median(search_times)),
            "approximate_passage_ids": approximate_ids,
        })
    report = {
        "query_file": str(args.queries.resolve()),
        "queries": [row["question"] for row in examples],
        "top_k": args.top_k,
        "batch_sizes": [len(batch) for batch in batches],
        "threads": args.threads,
        "query_encoding_seconds": encoding_seconds,
        "exact_search_batch_seconds_including_shard_load": exact_times,
        "exact_median_search_batch_seconds": float(np.median(exact_times)),
        "exact_passage_ids": exact_ids,
        "ivfpq_load_seconds": ivfpq_load_seconds,
        "ivfpq_index_bytes": metadata["index_bytes"],
        "results": results,
    }
    write_json(args.output, report)
    for result in results:
        print(f"nprobe={result['nprobe']}: "
              f"{result['mean_exact_top_k_overlap']:.1%} exact top-{args.top_k} overlap, "
              f"{result['median_search_batch_seconds']:.3f}s median batch search")
    print(f"Exact search median: {report['exact_median_search_batch_seconds']:.3f}s per batch")
    print(f"Report: {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flat-dir", type=Path, default=Path(FLAT_DIR))
    parser.add_argument("--threads", type=positive, default=int(os.getenv("SLURM_CPUS_PER_TASK", "4")))
    parser.add_argument("--seed", type=int, default=42)
    subparsers = parser.add_subparsers(dest="command", required=True)
    builder = subparsers.add_parser("build")
    builder.add_argument("--output", type=Path, required=True)
    builder.add_argument("--nlist", type=positive, default=4096)
    builder.add_argument("--pq-bytes", type=positive, default=64)
    builder.add_argument("--sample-size", type=positive, default=200_000)
    builder.set_defaults(func=build)
    comparison = subparsers.add_parser("compare")
    comparison.add_argument("--ivfpq-dir", type=Path, required=True)
    comparison.add_argument("--queries", type=Path, required=True)
    comparison.add_argument("--output", type=Path, required=True)
    comparison.add_argument("--model", default=MODEL)
    comparison.add_argument("--limit", type=positive, default=32)
    comparison.add_argument("--top-k", type=positive, default=10)
    comparison.add_argument("--batch-size", type=positive, default=8)
    comparison.add_argument("--nprobe", type=positive, nargs="+", default=[16, 32, 64, 128])
    comparison.set_defaults(func=compare)
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(args.threads))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    faiss.omp_set_num_threads(args.threads)
    args.func(args)


if __name__ == "__main__":
    main()
