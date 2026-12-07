"""CPU-only diagnostic: change vector storage in memory, not training files."""
import argparse
import faulthandler
import json
import linecache
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--config', default='training/snellius/hotpotqa_3b/config.json')
p.add_argument('--questions', type=int, default=8)
p.add_argument('--output', required=True)
a = p.parse_args()
if a.questions < 1:
    p.error('--questions must be positive')
config_path = Path(a.config).resolve()
sys.path.insert(0, str(config_path.parent))
from retrieval import Retriever

config = json.loads(config_path.read_text())
vector_path = (Path(config['vectors']) / 'vectors.npy').resolve()
output = Path(a.output)
output.mkdir(parents=True, exist_ok=False)
report = {'status': 'RUNNING', 'config': config, 'rounds': [],
          'purpose': 'CPU retrieval diagnostic; no training or checkpoint modification'}
def save():
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')

faulthandler.enable()
faulthandler.dump_traceback_later(120, repeat=True)
original_load = np.load
loaded = []
def ram_load(file, *args, **kwargs):
    if isinstance(file, (str, Path)) and Path(file).resolve() == vector_path:
        if args:
            raise ValueError('Unexpected positional np.load options')
        kwargs['mmap_mode'] = None
        kwargs['allow_pickle'] = False
        start = time.perf_counter()
        print('START sequential vector load into CPU RAM', flush=True)
        array = original_load(file, **kwargs)
        if isinstance(array, np.memmap) or not array.flags.owndata:
            raise RuntimeError('Expected an owned in-memory array')
        array.flags.writeable = False
        loaded.append(array)
        report['vector_load_seconds'] = time.perf_counter() - start
        report['vector_gib'] = array.nbytes / 2**30
        print(f"RAM vectors ready: {report['vector_gib']:.2f} GiB in "
              f"{report['vector_load_seconds']:.2f}s", flush=True)
        save()
        return array
    return original_load(file, *args, **kwargs)

# Attribute time between lines in Retriever.search, including native calls.
source_file = str(config_path.parent / 'retrieval.py')
labels = [('tokens = self.tokenizer', 'tokenization'),
          ('hidden = self.encoder', 'encoding'),
          ('_, candidates = self.index.search', 'ivfpq_search'),
          ('original = np.asarray', 'candidate_vector_lookup'),
          ('scores = original @ query', 'rerank_scores'),
          ('row = self.db.execute', 'sqlite_lookup')]
timings = defaultdict(float)
previous = {}
def trace(frame, event, arg):
    if frame.f_code.co_filename != source_file or frame.f_code.co_name != 'search':
        return None
    if event in ('line', 'return', 'exception'):
        now = time.perf_counter()
        prior = previous.pop(id(frame), None)
        if prior:
            label, then = prior
            timings[label] += now - then
        if event == 'line':
            source = linecache.getline(source_file, frame.f_lineno).strip()
            label = next((label for prefix, label in labels if source.startswith(prefix)), 'other')
            previous[id(frame)] = (label, now)
    return trace

try:
    start = time.perf_counter()
    print('Initializing retrieval service...', flush=True)
    np.load = ram_load
    try:
        service = Retriever(config)
    finally:
        np.load = original_load
    report['initialization_seconds'] = time.perf_counter() - start
    assert len(loaded) == 1 and service.vectors is loaded[0]
    # Check selected rows against the unchanged on-disk file; never modify it.
    disk = original_load(vector_path, mmap_mode='r', allow_pickle=False)
    indices = np.unique(np.linspace(0, len(disk)-1, 16, dtype=np.int64))
    assert np.array_equal(service.vectors[indices], disk[indices])
    del disk
    report['sampled_vector_equality'] = True
    rows = json.loads(Path(config['tuning']).read_text())
    questions = [r['question'] for r in rows[:a.questions]]
    if len(questions) != a.questions:
        raise ValueError('Not enough tuning questions')
    previous_docs = None
    for round_number in (1, 2):
        service.cache.clear()  # Force actual retrieval on both rounds.
        timings.clear()
        previous.clear()
        print(f'START retrieval round {round_number}: {len(questions)} questions', flush=True)
        sys.settrace(trace)
        try:
            result = service.search(questions)
        finally:
            sys.settrace(None)
        for q in questions:
            docs = result['docs'][q]
            assert len(docs) == 10 and len({d['doc_id'] for d in docs}) == 10
            assert all(np.isfinite(d['score']) for d in docs)
        if previous_docs is not None:
            assert result['docs'] == previous_docs, 'Retrieval changed between rounds'
        previous_docs = result['docs']
        entry = {'round': round_number, 'search_seconds': result['seconds'],
                 'new_queries': result['new_queries'], 'stage_seconds': dict(timings)}
        report['rounds'].append(entry)
        print(json.dumps(entry, indent=2), flush=True)
        save()
    report['status'] = 'PASS'
    report['repeat_results_identical'] = True
    print('PASS: RAM retrieval, sampled vector equality, and repeat consistency', flush=True)
except BaseException as exc:
    report['status'] = 'FAILED'
    report['error'] = f'{type(exc).__name__}: {exc}'
    raise
finally:
    np.load = original_load
    sys.settrace(None)
    faulthandler.cancel_dump_traceback_later()
    save()
    print('Report:', output / 'report.json', flush=True)
