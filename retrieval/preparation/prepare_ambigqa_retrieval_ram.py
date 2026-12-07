#!/usr/bin/env python3
"""Resumable, direct (non-HTTP) retrieval with the existing MMOA-RAG RAM retriever.

Only copies of author preparation inputs are written. Neither the retrieval algorithm
nor model weights are modified. Run on a CPU compute node with >=128 GiB allocated.

Examples:
  python prepare_full_retrieval_ram.py --mode original --max-new 16
  python prepare_full_retrieval_ram.py --mode original
  python prepare_full_retrieval_ram.py --mode subquestions --max-new 16
  python prepare_full_retrieval_ram.py --mode subquestions
"""
import argparse
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

STOP = False

def handle_signal(signum, frame):
    global STOP
    STOP = True
    print(f"[signal] {signum}: finishing current batch then stopping", flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def gather_sources(mode, source):
    records = json.loads(source.read_text(encoding='utf-8'))
    if not isinstance(records, list):
        raise ValueError(f'{source} must contain a JSON list')
    if mode == 'original':
        out = []
        for i, item in enumerate(records):
            q = item.get('question')
            a = item.get('answer')
            if not isinstance(q, str) or not q.strip() or not isinstance(a, str):
                raise ValueError(f'Invalid question/answer row {i}')
            row = {'question': q, 'answer': a}
            if 'id' in item:
                row['id'] = item['id']
            out.append(row)
        return out

    out, seen = [], set()
    for i, item in enumerate(records):
        if not isinstance(item.get('source'), str) or not isinstance(item.get('target'), str):
            raise ValueError(f'Invalid rewrite pair at row {i}')
        subqueries = [s.strip() for s in item['target'].split(';')][:5]
        if not subqueries or any(not s for s in subqueries):
            raise ValueError(f'Empty subquery at rewrite row {i}')
        for subq in subqueries:
            if subq not in seen:
                seen.add(subq)
                out.append({'question': subq})
    return out


def inspect_existing(output, expected):
    if not output.exists():
        return 0
    size = output.stat().st_size
    if size:
        with output.open('rb') as f:
            f.seek(-1, 2)
            if f.read(1) != b'\n':
                raise ValueError(f'Incomplete final line in {output}; recover it before restarting')
    done = 0
    with output.open('r', encoding='utf-8') as f:
        for n, line in enumerate(f, start=1):
            if n > len(expected):
                raise ValueError('Output has more records than current input')
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f'Corrupt JSONL row {n}: {e}') from e
            if row.get('question') != expected[n - 1]['question']:
                raise ValueError(f'Input/output question order mismatch at row {n}')
            if 'answer' in expected[n-1] and row.get('answer') != expected[n-1]['answer']:
                raise ValueError(f'Input/output answer mismatch at row {n}')
            docs = row.get('top_k_docs')
            if not isinstance(docs, list) or len(docs) != 10:
                raise ValueError(f'Invalid docs count at row {n}')
            if any(not isinstance(d, dict) or not isinstance(d.get('doc_id'), str)
                   or not isinstance(d.get('content'), str) for d in docs):
                raise ValueError(f'Invalid document schema at row {n}')
            done = n
    return done


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', type=Path, default=Path.cwd())
    p.add_argument('--mode', choices=['original','subquestions'], required=True)
    p.add_argument('--dataset', choices=['hotpotqa', '2wikimultihopqa', 'ambigqa'], default='ambigqa')
    p.add_argument('--config', default='training/snellius/hotpotqa_3b/config.json')
    p.add_argument('--output-root', type=Path,
                   default=Path(os.environ.get('MMOA_DATA_ROOT', 'data/prepared')))
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--max-new', type=int, default=0, help='Process only N new rows, 0=all')
    p.add_argument('--dry-run', action='store_true', help='Inspect and validate without loading the RAM retriever')
    args = p.parse_args()
    root = args.project_root.resolve()
    if args.batch_size < 1 or args.batch_size > 8:
        p.error('Use batch size 1..8 (the RAM retriever internally batches by 8)')
    if args.max_new < 0:
        p.error('--max-new must be nonnegative')
    source = (root / 'data' / args.dataset / 'train.json') if args.mode == 'original' else (args.output_root / args.dataset / 'rewrite_pairs_clean.json')
    if not source.is_file():
        raise FileNotFoundError(source)
    rows = gather_sources(args.mode, source)
    out_dir = args.output_root.resolve() / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / ('train_top_k_docs.jsonl' if args.mode == 'original' else 'rewritten_top_k_docs.jsonl')
    metadata_path = output.with_suffix(output.suffix + '.source.json')
    config_path = (root / args.config).resolve()
    config = json.loads(config_path.read_text())
    if args.mode == 'original' and config.get('train') != f'data/{args.dataset}/train.json':
        print('[warning] config train differs from selected dataset path', flush=True)
    for field in ('retriever_model','ivfpq','vectors','db'):
        value = Path(config[field])
        config[field] = str((root / value).resolve() if not value.is_absolute() else value.resolve())
    signature = {'mode': args.mode, 'dataset': args.dataset, 'source': str(source.resolve()),
                 'source_sha256': sha256_file(source), 'total_rows': len(rows),
                 'retriever_model': config['retriever_model'], 'nprobe': config['nprobe'],
                 'candidates': config['candidates'], 'ivfpq': config['ivfpq'],
                 'vectors': config['vectors'], 'db': config['db'], 'top_k': 10}
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text())
        if previous != signature:
            raise ValueError('Existing output metadata does not match current source/retriever settings; DO NOT append')
    elif output.exists() and output.stat().st_size:
        raise ValueError(f'Refusing to append to {output} without matching metadata: {metadata_path}')
    else:
        metadata_path.write_text(json.dumps(signature, indent=2) + '\n')
    done = inspect_existing(output, rows)
    print(f'[prepare] mode={args.mode} total={len(rows)} already_done={done} remaining={len(rows)-done}', flush=True)
    print(f'[prepare] output={output}', flush=True)
    print(f'[prepare] config nprobe={config["nprobe"]} candidates={config["candidates"]} top_k=10', flush=True)
    if args.dry_run or done >= len(rows):
        print('[prepare] dry run / already complete; no model loaded', flush=True)
        return
    sys.path.insert(0, str(root / 'training/snellius/hotpotqa_3b'))
    from retrieval import Retriever
    import faiss
    faiss.omp_set_num_threads(int(os.environ.get('MMOA_FAISS_THREADS', config['retrieval_threads'])))
    print('[prepare] loading RAM retriever (expects ~80 GiB RSS)', flush=True)
    t0 = time.perf_counter()
    retriever = Retriever(config)
    print(f'[prepare] retriever initialized in {time.perf_counter()-t0:.2f}s', flush=True)
    processed = 0
    with output.open('a', encoding='utf-8', buffering=1024*1024) as f:
        for start in range(done, len(rows), args.batch_size):
            if STOP or (args.max_new and processed >= args.max_new):
                break
            batch = rows[start : min(start + args.batch_size, len(rows))]
            if args.max_new:
                batch = batch[:args.max_new - processed]
            questions = [r['question'] for r in batch]
            ts = time.perf_counter()
            retrieval = retriever.search(questions)
            for record in batch:
                docs = retrieval['docs'][record['question']]
                if len(docs) != 10 or len(set(d['doc_id'] for d in docs)) != 10:
                    raise ValueError(f'Invalid/duplicated top 10: {record["question"]!r}')
                row = {**record, 'top_k_docs': docs}
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()
            processed += len(batch)
            if processed % 512 < len(batch):
                os.fsync(f.fileno())
            if processed <= 16 or processed % 512 < len(batch):
                print(f'[prepare] {start+len(batch):,}/{len(rows):,}; '
                      f'batch={time.perf_counter()-ts:.2f}s; '
                      f'new_queries={retrieval["new_queries"]}', flush=True)
        os.fsync(f.fileno())
    print(f'[prepare] done in this run={processed:,}; total_done={done+processed:,}/{len(rows):,}',flush=True)
    print(f'[prepare] output={output}',flush=True)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)
    main()
