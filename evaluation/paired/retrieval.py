"""CPU-only retrieval subprocess plus an exact-query cache scoped to this run."""
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

from .core import atomic_json, load


class Retriever:
    def __init__(self, run, index, db, model, threads):
        self.run, self.index, self.db = Path(run), Path(index), Path(db)
        self.model, self.threads = model, threads
        manifest = load(self.index / 'manifest.json')
        self.expected_rows = sum(s['rows'] for s in manifest['sources'].values())
        if not manifest['complete'] or self.expected_rows != 21015324:
            raise ValueError('This run requires your complete 21,015,324-passage index.')
        self.connection = sqlite3.connect(self.run / 'retrieval_cache.sqlite')
        self.connection.execute('CREATE TABLE IF NOT EXISTS cache (query TEXT PRIMARY KEY, docs TEXT NOT NULL)')
        self.connection.commit()

    def search(self, queries, step):
        found, missing = {}, []
        for query in dict.fromkeys(queries):
            cached = self.connection.execute('SELECT docs FROM cache WHERE query=?', (query,)).fetchone()
            if cached:
                found[query] = json.loads(cached[0])
            else:
                missing.append(query)
        if not missing:
            print('Retrieval: all queries served from this run’s cache.', flush=True)
            return found
        folder = self.run / 'retrieval' / f'update_{step:06d}'
        folder.mkdir(parents=True, exist_ok=True)
        input_path, output_path = folder / 'queries.json', folder / 'results.jsonl'
        # Empty placeholder satisfies the existing helper schema; no gold answers
        # are supplied to retrieval or used to rank/filter passages.
        atomic_json(input_path, [{'id': i, 'question': q, 'answer': ''} for i, q in enumerate(missing)])
        cmd = [sys.executable, '-u', str(Path(__file__).parent / 'vendor/contriever_local.py'),
               'retrieve', '--questions', str(input_path), '--output', str(output_path),
               '--index-dir', str(self.index), '--db', str(self.db), '--model', self.model,
               '--device', 'cpu', '--threads', str(self.threads), '--batch-size', '8',
               '--query-batch', '64', '--top-k', '10']
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   OMP_NUM_THREADS=str(self.threads), MKL_NUM_THREADS=str(self.threads),
                   TOKENIZERS_PARALLELISM='false')
        log = folder / 'retrieval.log'
        print(f'Retrieving {len(missing)} new queries across the full corpus on CPU. Log: {log}', flush=True)
        with log.open('w') as f:
            result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        if result.returncode:
            raise RuntimeError(f'Retrieval failed; see {log}')
        meta = load(str(output_path) + '.metadata.json')
        if not meta['full_discovered_corpus'] or meta['indexed_passages'] != self.expected_rows:
            raise ValueError('Incomplete retrieval results')
        rows = [json.loads(line) for line in output_path.read_text().splitlines() if line.strip()]
        if len(rows) != len(missing) or {r['question'] for r in rows} != set(missing):
            raise ValueError('Retrieval query/result mismatch')
        for row in rows:
            docs = row['top_k_docs']
            if len(docs) != 10 or any(not d['content'].strip() for d in docs):
                raise ValueError('Malformed retrieved passages')
            found[row['question']] = docs
            self.connection.execute('INSERT OR REPLACE INTO cache VALUES (?,?)',
                                    (row['question'], json.dumps(docs)))
        self.connection.commit()
        print('Retrieval complete.', flush=True)
        return found
