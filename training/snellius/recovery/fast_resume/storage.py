"""Read-only in-memory SQLite snapshot and stage timing; source is untouched."""
import json
import linecache
import os
from pathlib import Path
import sys
import time
from collections import defaultdict


def install_db_ram(module, config):
    original_sqlite = module.sqlite3
    source_path = Path(config['db']).resolve()
    db_bytes = source_path.stat().st_size
    vector_bytes = (Path(config['vectors'])/'vectors.npy').stat().st_size
    budget = float(os.environ.get('RETRIEVAL_MEMORY_BUDGET_GIB', '400')) * 2**30
    # Conservative allowance for the SQLite memory DB and temporary/page buffers.
    estimated = vector_bytes + 2*db_bytes + 16*2**30
    if estimated > budget:
        raise RuntimeError(f'Estimated retrieval RAM {estimated/2**30:.1f} GiB exceeds '
                           f'budget {budget/2**30:.1f} GiB; do not bypass without checking allocation.')
    class SQLiteRAM:
        def __getattr__(self, name):
            return getattr(original_sqlite, name)
        def connect(self, database, *args, **kwargs):
            expected = source_path.as_uri() + '?mode=ro'
            if str(database) != expected:
                return original_sqlite.connect(database, *args, **kwargs)
            start = time.perf_counter()
            print(f'START SQLite RAM snapshot: {db_bytes/2**30:.2f} GiB source', flush=True)
            src = original_sqlite.connect(database, *args, **kwargs)
            dst = original_sqlite.connect(':memory:')
            last = [time.perf_counter()]
            def progress(status, remaining, total):
                now = time.perf_counter()
                if now-last[0] >= 15 or remaining == 0:
                    print(f'SQLite copy pages: {total-remaining}/{total}; '
                          f'{now-start:.1f}s', flush=True)
                    last[0] = now
            try:
                src.backup(dst, pages=16384, progress=progress, sleep=0.05)
                dst.execute('PRAGMA query_only=ON')
            except BaseException:
                dst.close()
                raise
            finally:
                src.close()
            print(f'SQLite RAM ready in {time.perf_counter()-start:.2f}s', flush=True)
            return dst
    module.sqlite3 = SQLiteRAM()


def install_stage_timer(module):
    original = module.Retriever.search
    filename = str(Path(module.__file__).resolve())
    markers = [('tokens = self.tokenizer', 'tokenization'),
               ('hidden = self.encoder', 'encoding'),
               ('_, candidates = self.index.search', 'ivfpq'),
               ('original = np.asarray', 'vector_lookup'),
               ('scores = original @ query', 'rerank'),
               ('row = self.db.execute', 'sqlite')]
    def search(self, requests):
        times = defaultdict(float)
        pending = {}
        def trace(frame, event, arg):
            if frame.f_code.co_filename != filename or frame.f_code.co_name != 'search':
                return None
            if event in ('line', 'return', 'exception'):
                now = time.perf_counter()
                previous = pending.pop(id(frame), None)
                if previous:
                    label, then = previous
                    times[label] += now-then
                if event == 'line':
                    line = linecache.getline(filename, frame.f_lineno).strip()
                    label = next((label for prefix,label in markers if line.startswith(prefix)), 'other')
                    pending[id(frame)] = (label,now)
            return trace
        old_trace = sys.gettrace()
        sys.settrace(trace)
        try:
            result = original(self, requests)
        finally:
            sys.settrace(old_trace)
        result['stage_seconds'] = dict(times)
        print('RETRIEVAL STAGES: '+json.dumps(dict(times)), flush=True)
        return result
    module.Retriever.search = search
