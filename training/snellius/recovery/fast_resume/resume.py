"""Resume original trainer with an audited RAM-only vector storage override."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import time
import numpy as np
from storage import install_db_ram, install_stage_timer


def install_ram_storage(module):
    real_np = module.np
    class RAMNumpy:
        def __getattr__(self, key):
            return getattr(real_np, key)
        def load(self, file, *args, **kwargs):
            # Only this retrieval module's vector mmap request is intercepted.
            if kwargs.get('mmap_mode') != 'r' or Path(file).name != 'vectors.npy':
                return real_np.load(file, *args, **kwargs)
            start = time.perf_counter()
            print('START loading original float32 vectors into CPU RAM', flush=True)
            kwargs = dict(kwargs, mmap_mode=None, allow_pickle=False)
            array = real_np.load(file, *args, **kwargs)
            if isinstance(array, real_np.memmap) or not array.flags.owndata:
                raise RuntimeError('Expected an owned RAM array')
            array.flags.writeable = False
            print(f'RAM vectors ready: {array.nbytes/2**30:.2f} GiB; '
                  f'load_seconds={time.perf_counter()-start:.2f}', flush=True)
            return array
    module.np = RAMNumpy()
    original = module.Retriever.search
    def timed_search(self, requests):
        print(f'RETRIEVAL START: {len(requests)} query requests', flush=True)
        result = original(self, requests)
        print(f"RETRIEVAL DONE: {result['new_queries']} new queries; "
              f"{result['seconds']:.3f} seconds", flush=True)
        return result
    module.Retriever.search = timed_search


def main():
    if '--resume' not in sys.argv:
        raise SystemExit('This launcher requires --resume; it never starts fresh SFT.')
    root = Path('training/snellius/hotpotqa_3b').resolve()
    sys.path.insert(0, str(root))
    import retrieval
    config_path = Path(sys.argv[sys.argv.index("--config")+1])
    config = json.loads(config_path.read_text())
    install_ram_storage(retrieval)
    install_db_ram(retrieval, config)
    install_stage_timer(retrieval)
    if int(os.environ.get('RANK', '0')) == 0:
        target = Path(sys.argv[sys.argv.index('--output')+1])
        latest = json.loads((target/'latest.json').read_text())
        state = latest['state']
        if state['phase'] not in ('baseline', 'ppo'):
            raise RuntimeError(f'Expected completed SFT; checkpoint phase is {state["phase"]}')
        provenance = {
            'change': 'Original vectors and read-only SQLite snapshot in CPU RAM; original search algorithm unchanged',
            'wrapper_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'original_retrieval_sha256': hashlib.sha256((root/'retrieval.py').read_bytes()).hexdigest(),
            'storage_sha256': hashlib.sha256(Path(__file__).with_name('storage.py').read_bytes()).hexdigest(),
            'source_run': os.environ.get('SOURCE_RUN'),
            'checkpoint': latest['checkpoint'], 'state': state,
            'signature_policy': 'Original trainer checks code/config/data/versions/world size and checkpoint checksums unchanged. Runtime RAM override is recorded separately here.',
            'time_unix': time.time(),
        }
        (target / f'fast_storage_override_{os.environ.get("SLURM_JOB_ID", "manual")}.json').write_text(json.dumps(provenance, indent=2)+'\n')
        print('RESUME:', json.dumps(state), flush=True)
    runpy.run_path(str(root/'train.py'), run_name='__main__')

if __name__ == '__main__':
    main()
