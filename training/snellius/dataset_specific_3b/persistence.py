"""Atomic completed-update checkpoints and a reusable pre-update rollout."""
import copy
import json
import random
import re
import shutil
from pathlib import Path
import numpy as np
import torch
from core import atomic_json, sha


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return value


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def save_torch(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    torch.save(cpu_tree(data), temporary)
    temporary.replace(path)


def latest_checkpoint(run):
    complete = [p for p in Path(run).glob('checkpoint_*') if re.fullmatch(r'checkpoint_\d{6}', p.name) and p.is_dir() and (p / 'complete.json').is_file()]
    return max(complete, key=lambda p: int(p.name.split('_')[-1])) if complete else None


def read_state(checkpoint):
    marker = json.loads((checkpoint / 'complete.json').read_text())
    for rel, expected in marker['files'].items():
        if sha(checkpoint / rel) != expected:
            raise ValueError(f'Checkpoint integrity mismatch: {rel}')
    # Only our own local training checkpoints; includes Python/NumPy RNG states.
    return torch.load(checkpoint / 'training_state.pt', map_location='cpu', weights_only=False)


def save_checkpoint(run, engine, optimizer, step, cursor, signature, metrics):
    run = Path(run)
    final = run / f'checkpoint_{step:06d}'
    if final.exists():
        raise FileExistsError(final)
    temporary = run / (final.name + '.tmp')
    if temporary.exists():
        shutil.rmtree(temporary)  # Only this package's incomplete staging directory.
    temporary.mkdir()
    engine.activate('default')
    engine.model.save_pretrained(temporary / 'adapter', selected_adapters=['default'], safe_serialization=True)
    state = {'step': step, 'cursor': cursor, 'signature': signature,
             'value_head': engine.value.state_dict(), 'optimizer': optimizer.state_dict(),
             'rng': rng_state(), 'reference_hash': engine.reference_hash, 'metrics': metrics}
    save_torch(temporary / 'training_state.pt', state)
    checksums = {p.relative_to(temporary).as_posix(): sha(p)
                 for p in temporary.rglob('*') if p.is_file()}
    atomic_json(temporary / 'complete.json', {'step': step, 'files': checksums})
    temporary.rename(final)
    atomic_json(run / 'latest.json', {'checkpoint': final.name, 'step': step})
    return final
