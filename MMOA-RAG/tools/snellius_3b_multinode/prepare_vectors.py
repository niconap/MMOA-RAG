"""One-time CPU conversion: original FAISS vectors -> mmap rows keyed by passage ID.
Creates ~60.1 GiB for the full 21,015,324 x 768 float32 corpus. No re-embedding.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from core import load, sha, atomic_json


def main():
    import faiss
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--flat-dir', type=Path, default=Path('data/wikipedia/contriever_shards'))
    p.add_argument('--ivfpq-dir', type=Path, default=Path('data/wikipedia/contriever_ivfpq'))
    p.add_argument('--output', type=Path, default=Path('data/wikipedia/rerank_vectors'))
    args = p.parse_args()
    manifest = load(args.flat_dir / 'manifest.json')
    meta = load(args.ivfpq_dir / 'metadata.json')
    fingerprint = sha(args.flat_dir / 'manifest.json')
    if not manifest['complete'] or manifest['normalized'] or manifest['metric'] != 'inner_product':
        raise ValueError('Requires complete unnormalized inner-product source corpus')
    if fingerprint != meta['source_manifest_sha256']:
        raise ValueError('IVF-PQ/source manifest mismatch')
    shards = [s for name in sorted(manifest['sources']) for s in manifest['sources'][name]['shards']]
    count = sum(s['rows'] for s in shards)
    if count != 21015324 or meta['passages'] != count:
        raise ValueError('Expected complete Wikipedia corpus')
    if args.output.exists():
        raise FileExistsError('Output exists; preserve completed store or choose a new --output')
    args.output.mkdir(parents=True)
    first = faiss.read_index(str(args.flat_dir / shards[0]['index']))
    dim = first.d
    del first
    array = np.lib.format.open_memmap(args.output / 'vectors.npy', mode='w+', dtype='float32', shape=(count, dim))
    seen = np.zeros(count, dtype=bool)
    for number, shard in enumerate(shards, 1):
        index = faiss.read_index(str(args.flat_dir / shard['index']))
        ids = np.asarray(load(args.flat_dir / shard['ids']), dtype=np.int64)
        if (len(ids) != index.ntotal or len(ids) != shard['rows'] or index.d != dim
            or index.metric_type != faiss.METRIC_INNER_PRODUCT or not hasattr(index, 'get_xb')
            or np.any(ids < 1) or np.any(ids > count) or len(np.unique(ids)) != len(ids)
            or seen[ids-1].any()):
            raise ValueError('Invalid original-vector shard/ID mapping')
        for start in range(0, len(ids), 8192):
            end = min(start+8192, len(ids))
            array[ids[start:end]-1] = index.reconstruct_n(start, end-start)
        array.flush()
        seen[ids-1] = True
        # Byte-exact spot check from the first/middle/last row of every shard.
        for i in {0, len(ids)//2, len(ids)-1}:
            if not np.array_equal(array[ids[i]-1], index.reconstruct(i)):
                raise RuntimeError('Original-vector mapping check failed')
        del index
        print(f'Copied {number}/{len(shards)} shards', flush=True)
    if not seen.all():
        raise ValueError('Missing IDs in vector store')
    array.flush()
    del array
    atomic_json(args.output / 'metadata.json', {'complete': True, 'rows': count, 'dimension': dim,
        'dtype': 'float32', 'row_mapping': 'passage_id_minus_one',
        'source_manifest_sha256': fingerprint, 'metric': 'inner_product', 'model': manifest['model'],
        'vector_file_bytes': (args.output / 'vectors.npy').stat().st_size})
    print('READY:', args.output, flush=True)


if __name__ == '__main__':
    main()
