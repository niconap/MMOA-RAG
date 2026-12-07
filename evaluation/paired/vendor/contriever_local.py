#!/usr/bin/env python3
"""Exact, CPU-sharded Contriever retrieval using official precomputed embeddings.

Python 3.10+. Dependencies: numpy<2, faiss-cpu==1.8.0.post1, torch,
transformers==4.44.2. No embedding normalization or corpus subsampling.
Only load trusted official Contriever pickle files. A source pickle must fit
in RAM in its entirety; output subshards bound the additional FAISS memory.
This is an offline preprocessing helper, not an MMOA-RAG rollout server.
"""
import argparse
import csv
import gc
import json
import os
import pickle
import sqlite3
from pathlib import Path

import faiss
import numpy as np


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def pid(value):
    return value.decode('utf-8') if isinstance(value, bytes) else str(value)


def signature(path):
    stat = path.stat()
    return {'name': path.name, 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def prepare(args):
    sources = sorted(Path(args.embeddings).glob('passages_*'))
    sources = [p for p in sources if p.is_file()]
    if not sources:
        raise ValueError('No passages_* embedding files found.')
    out = Path(args.index_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / 'manifest.json'
    inventory = [signature(p) for p in sources]
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['source_inventory'] != inventory:
            raise ValueError('Source inventory changed. Use a new index directory.')
        if manifest['rows_per_shard'] != args.rows_per_shard:
            raise ValueError('Keep --rows-per-shard unchanged when resuming.')
    else:
        manifest = {'format': 1, 'model': 'facebook/contriever',
                    'metric': 'inner_product', 'normalized': False,
                    'rows_per_shard': args.rows_per_shard,
                    'source_inventory': inventory, 'sources': {}, 'complete': False}
    selected = sources[:args.source_limit] if args.source_limit else sources
    for source in selected:
        existing = manifest['sources'].get(source.name)
        if existing and all((out / s['index']).exists() and
                            (out / s['ids']).exists() for s in existing['shards']):
            print(f'Skipping completed {source.name}', flush=True)
            continue
        print(f'Loading {source.name} ({source.stat().st_size / 2**30:.2f} GiB on disk). '
              'This source file must fit in RAM.', flush=True)
        # Official archive format: (passage_ids, embedding_array).
        with source.open('rb') as f:
            ids, vectors = pickle.load(f)
        if not isinstance(vectors, np.ndarray) or vectors.ndim != 2:
            raise ValueError(f'Unexpected vector format in {source}')
        if len(ids) != len(vectors) or vectors.shape[1] != 768:
            raise ValueError(f'Unexpected count/dimension in {source}: {vectors.shape}')
        shards = []
        for part, start in enumerate(range(0, len(ids), args.rows_per_shard)):
            stop = min(start + args.rows_per_shard, len(ids))
            block = np.ascontiguousarray(vectors[start:stop], dtype=np.float32)
            if not np.isfinite(block).all():
                raise ValueError(f'Non-finite embeddings: {source}, row {start}')
            index = faiss.IndexFlatIP(block.shape[1])
            index.add(block)
            stem = f'{source.name}_{part:03d}'
            index_name, ids_name = stem + '.faiss', stem + '.ids.json'
            temporary = out / (index_name + '.tmp')
            faiss.write_index(index, str(temporary))
            temporary.replace(out / index_name)
            write_json(out / ids_name, [pid(x) for x in ids[start:stop]])
            shards.append({'index': index_name, 'ids': ids_name, 'rows': stop - start})
            print(f'  Saved {index_name}: {stop-start:,} vectors', flush=True)
            del index, block
        manifest['sources'][source.name] = {'rows': len(ids), 'shards': shards}
        manifest['complete'] = len(manifest['sources']) == len(sources)
        write_json(manifest_path, manifest)
        del vectors, ids
        gc.collect()
    print(f"Completed source files: {len(manifest['sources'])}/{len(sources)}", flush=True)
    print('Full discovered corpus ready:', manifest['complete'])


def build_db(args):
    source = Path(args.passages)
    destination = Path(args.db)
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_sig = signature(source)
    if destination.exists():
        with sqlite3.connect(str(destination)) as con:
            saved = json.loads(con.execute('SELECT value FROM metadata').fetchone()[0])
        if saved['source'] != source_sig:
            raise ValueError('TSV changed. Choose a new database filename.')
        print('Reusing completed passage database:', destination)
        return
    temp = destination.with_name(destination.name + '.building')
    if temp.exists():
        # Only our incomplete temporary database; original TSV is untouched.
        temp.unlink()
    con = sqlite3.connect(str(temp))
    try:
        con.execute('PRAGMA cache_size=-32768')
        con.execute('CREATE TABLE passages (id TEXT PRIMARY KEY, title TEXT, text TEXT) WITHOUT ROWID')
        con.execute('CREATE TABLE metadata (value TEXT)')
        batch, count = [], 0
        with source.open(encoding='utf-8', newline='') as f:
            reader = csv.DictReader(f, delimiter='\t')
            if not {'id', 'title', 'text'}.issubset(reader.fieldnames or []):
                raise ValueError('TSV must contain id, title, text columns.')
            for row in reader:
                batch.append((row['id'], row['title'], row['text']))
                if len(batch) == 10000:
                    con.executemany('INSERT INTO passages VALUES (?,?,?)', batch)
                    con.commit()
                    count += len(batch)
                    batch.clear()
                    if count % 500000 == 0:
                        print(f'Passage database: {count:,} rows', flush=True)
            if batch:
                con.executemany('INSERT INTO passages VALUES (?,?,?)', batch)
                count += len(batch)
        con.execute('INSERT INTO metadata VALUES (?)',
                    (json.dumps({'source': source_sig, 'rows': count}),))
        con.commit()
    finally:
        con.close()
    temp.replace(destination)
    print(f'Saved {count:,} passages to {destination}')


def encode_questions(rows, model_name, device, batch_size):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    result = np.empty((len(rows), 768), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            tokens = tokenizer([r['question'] for r in batch], padding=True,
                               truncation=True, max_length=512, return_tensors='pt')
            tokens = {k: v.to(device) for k, v in tokens.items()}
            hidden = model(**tokens).last_hidden_state
            mask = tokens['attention_mask']
            hidden = hidden.masked_fill(~mask[..., None].bool(), 0.)
            vectors = hidden.sum(1) / mask.sum(1)[:, None]
            result[start:start+len(batch)] = vectors.float().cpu().numpy()
            if start % (batch_size * 100) == 0:
                print(f'Encoded questions: {start+len(batch):,}/{len(rows):,}', flush=True)
    del model
    gc.collect()
    if device.startswith('cuda'):
        torch.cuda.empty_cache()
    return result


def search_vectors(queries, index_dir, manifest, k, query_batch=64):
    """Merge shard top-k into global top-k; returned strings are TSV passage IDs."""
    scores = np.full((len(queries), k), -np.inf, dtype=np.float32)
    best_ids = np.full((len(queries), k), '', dtype=object)
    shards = [s for name in sorted(manifest['sources'])
              for s in manifest['sources'][name]['shards']]
    for number, shard in enumerate(shards, 1):
        print(f'Searching shard {number}/{len(shards)}: {shard["index"]}', flush=True)
        index = faiss.read_index(str(Path(index_dir) / shard['index']))
        ids = np.array(json.loads((Path(index_dir) / shard['ids']).read_text()), dtype=object)
        if index.ntotal != len(ids) or index.d != queries.shape[1]:
            raise ValueError('Index/ID mapping or query dimension mismatch.')
        local_k = min(k, index.ntotal)
        if not local_k:
            continue
        for start in range(0, len(queries), query_batch):
            stop = min(start + query_batch, len(queries))
            new_scores, positions = index.search(np.ascontiguousarray(queries[start:stop]), local_k)
            candidate_scores = np.concatenate([scores[start:stop], new_scores], axis=1)
            candidate_ids = np.concatenate([best_ids[start:stop], ids[positions]], axis=1)
            order = np.argsort(-candidate_scores, axis=1, kind='stable')[:, :k]
            scores[start:stop] = np.take_along_axis(candidate_scores, order, axis=1)
            best_ids[start:stop] = np.take_along_axis(candidate_ids, order, axis=1)
        del index, ids
        gc.collect()
    return scores, best_ids


def retrieve(args):
    manifest = json.loads((Path(args.index_dir) / 'manifest.json').read_text())
    if not manifest['complete'] and not args.allow_partial:
        raise ValueError('Index incomplete. Finish prepare; use --allow-partial only for debugging.')
    if not Path(args.db).exists():
        raise ValueError('Passage database missing. Run build-db first.')
    rows = json.loads(Path(args.questions).read_text())
    if not isinstance(rows, list):
        raise ValueError('Questions must be a JSON array.')
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError('No questions.')
    for row in rows:
        if not isinstance(row.get('question'), str) or not row['question'].strip():
            raise ValueError('Invalid question.')
        if 'answer' not in row and not isinstance(row.get('answers'), list):
            raise ValueError('Each row needs answer or answers.')
    faiss.omp_set_num_threads(args.threads)
    queries = encode_questions(rows, args.model, args.device, args.batch_size)
    scores, ids = search_vectors(queries, args.index_dir, manifest, args.top_k, args.query_batch)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + '.tmp')
    con = sqlite3.connect(Path(args.db).resolve().as_uri() + '?mode=ro', uri=True)
    try:
        with temporary.open('w', encoding='utf-8') as f:
            for i, row in enumerate(rows):
                docs = []
                for passage_id, score in zip(ids[i], scores[i]):
                    if not passage_id:
                        raise ValueError('Corpus has fewer passages than top-k.')
                    match = con.execute('SELECT title,text FROM passages WHERE id=?', (passage_id,)).fetchone()
                    if match is None:
                        raise ValueError(f'Embedding passage ID {passage_id} not in TSV database.')
                    docs.append({'doc_id': passage_id, 'content': match[0] + '\n' + match[1],
                                 'score': float(score)})
                record = dict(row)
                if 'answer' not in record:
                    if len(record['answers']) != 1:
                        raise ValueError('Multiple answers: specify an explicit answer policy first.')
                    record['answer'] = record['answers'][0]
                record['top_k_docs'] = docs
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
    finally:
        con.close()
    temporary.replace(output)
    write_json(str(output) + '.metadata.json', {
        'questions': str(Path(args.questions).resolve()), 'question_count': len(rows),
        'model': args.model, 'top_k': args.top_k, 'full_discovered_corpus': manifest['complete'],
        'source_files': sorted(manifest['sources']),
        'indexed_passages': sum(s['rows'] for s in manifest['sources'].values()),
        'metric': 'inner_product', 'normalized': False,
    })
    print(f'Saved {len(rows):,} retrieval records to {output}', flush=True)


def positive(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError('Must be positive.')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare', help='Convert official embedding pickles to small FAISS indexes')
    p.add_argument('--embeddings', default='data/wikipedia/embeddings/wikipedia_embeddings')
    p.add_argument('--index-dir', default='data/wikipedia/contriever_shards')
    p.add_argument('--rows-per-shard', type=positive, default=100000)
    p.add_argument('--source-limit', type=positive, help='Debug only: process the first N source files')
    p.set_defaults(func=prepare)
    p = sub.add_parser('build-db', help='Create on-disk passage lookup database from TSV')
    p.add_argument('--passages', default='data/wikipedia/psgs_w100.tsv')
    p.add_argument('--db', default='data/wikipedia/passages.sqlite')
    p.set_defaults(func=build_db)
    p = sub.add_parser('retrieve', help='Embed questions, search every index shard, output JSONL')
    p.add_argument('--index-dir', default='data/wikipedia/contriever_shards')
    p.add_argument('--db', default='data/wikipedia/passages.sqlite')
    p.add_argument('--questions', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--model', default='facebook/contriever')
    p.add_argument('--device', default='cuda')
    p.add_argument('--batch-size', type=positive, default=8)
    p.add_argument('--query-batch', type=positive, default=64)
    p.add_argument('--threads', type=positive, default=4)
    p.add_argument('--top-k', type=positive, default=10)
    p.add_argument('--limit', type=positive)
    p.add_argument('--allow-partial', action='store_true')
    p.set_defaults(func=retrieve)
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
