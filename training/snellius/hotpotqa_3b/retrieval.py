"""One CPU retrieval service on global rank 0; all workers share its results.
Original float32 vectors and the read-only passage store can reside in RAM or on disk.
"""
import sqlite3
import time
from pathlib import Path
import numpy as np
import torch
from core import load


class Retriever:
    def __init__(self, config, *, in_memory=True):
        import faiss
        from transformers import AutoModel, AutoTokenizer
        faiss.omp_set_num_threads(config['retrieval_threads'])
        torch.set_num_threads(config['retrieval_threads'])
        self.meta = load(Path(config['ivfpq']) / 'metadata.json')
        vm = load(Path(config['vectors']) / 'metadata.json')
        if (not vm['complete'] or vm['source_manifest_sha256'] != self.meta['source_manifest_sha256']
            or vm['row_mapping'] != 'passage_id_minus_one' or vm['metric'] != 'inner_product'
            or vm['model'] != 'facebook/contriever'):
            raise ValueError('IVF-PQ and original vectors do not match')
        vector_path = Path(config['vectors']) / 'vectors.npy'
        if vector_path.stat().st_size != vm['vector_file_bytes']:
            raise ValueError('Vector file size mismatch')
        if in_memory:
            print('Loading original vectors into CPU RAM', flush=True)
        self.vectors = np.load(vector_path, mmap_mode=None if in_memory else 'r', allow_pickle=False)
        self.vectors.flags.writeable = False
        if self.vectors.shape != (vm['rows'], vm['dimension']) or self.vectors.dtype != np.float32:
            raise ValueError('Invalid original vectors')
        index_path = Path(config['ivfpq']) / 'index.faiss'
        if index_path.stat().st_size != self.meta['index_bytes']:
            raise ValueError('IVF-PQ file size mismatch')
        self.index = faiss.read_index(str(index_path))
        if (not isinstance(self.index, faiss.IndexIVFPQ) or not self.index.is_trained
            or self.index.ntotal != vm['rows'] or self.index.d != vm['dimension']
            or self.index.metric_type != faiss.METRIC_INNER_PRODUCT):
            raise ValueError('Invalid IVF-PQ index')
        self.index.nprobe = config['nprobe']
        self.candidates = config['candidates']
        if not 1 <= self.index.nprobe <= self.index.nlist or not 10 <= self.candidates <= self.index.ntotal:
            raise ValueError('Invalid nprobe/candidates')
        self.tokenizer = AutoTokenizer.from_pretrained(config['retriever_model'], local_files_only=True)
        self.encoder = AutoModel.from_pretrained(config['retriever_model'], local_files_only=True).cpu().eval()
        self.encoder.requires_grad_(False)
        self.db = sqlite3.connect(Path(config['db']).resolve().as_uri() + '?mode=ro', uri=True)
        if in_memory:
            source = self.db
            self.db = sqlite3.connect(':memory:', check_same_thread=False)
            print('Copying passage database into CPU RAM', flush=True)
            try:
                source.backup(self.db, pages=16384)
            finally:
                source.close()
        self.db.execute('PRAGMA query_only=ON')
        self.cache = {}

    def search(self, requests):
        start = time.perf_counter()
        texts = list(dict.fromkeys(requests))
        new = [t for t in texts if t not in self.cache]
        for offset in range(0, len(new), 8):
            batch = new[offset:offset+8]
            tokens = self.tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors='pt')
            with torch.inference_mode():
                hidden = self.encoder(**tokens).last_hidden_state
                hidden = hidden.masked_fill(~tokens['attention_mask'][..., None].bool(), 0.)
                vectors = (hidden.sum(1) / tokens['attention_mask'].sum(1)[:, None]).numpy().astype('float32')
            _, candidates = self.index.search(np.ascontiguousarray(vectors), self.candidates)
            for text, query, ids in zip(batch, vectors, candidates):
                if np.any(ids < 1) or np.any(ids > len(self.vectors)) or len(np.unique(ids)) != len(ids):
                    raise ValueError('Invalid or insufficient IVF-PQ candidates')
                original = np.asarray(self.vectors[ids-1])
                scores = original @ query
                top = np.argsort(-scores, kind='stable')[:10]
                docs = []
                for pos in top:
                    pid = str(int(ids[pos]))
                    row = self.db.execute('SELECT title,text FROM passages WHERE id=?', (pid,)).fetchone()
                    if row is None:
                        raise ValueError(f'Missing SQLite passage {pid}')
                    docs.append({'doc_id': pid, 'score': float(scores[pos]), 'content': (row[0] or '') + '\n' + row[1]})
                self.cache[text] = docs
        result = {t: self.cache[t] for t in texts}
        if len(self.cache) > 20000:
            self.cache.clear()  # Bounded, optional optimization; no learned state.
        return {'docs': result, 'new_queries': len(new), 'unique_queries': len(texts),
                'seconds': time.perf_counter()-start}
