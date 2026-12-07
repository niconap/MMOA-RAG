"""Shared-filesystem checkpoints; root-only atomic writes and all-rank RNG state."""
from pathlib import Path
import random
import re
import shutil
import numpy as np
import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from core import atomic_json, load, sha
from distributed import gather, root_call, assert_synced
from persistence import cpu_tree


def rng():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'])


def latest(run):
    paths = sorted(p for p in Path(run).glob('checkpoint_*') if re.fullmatch(r'checkpoint_\d{6}', p.name) and (p / 'complete.json').is_file())
    return paths[-1] if paths else None


def save(run, engine, optimizer, state, signature, group):
    synchronized_hash = assert_synced(engine.parameters, group)
    rngs = gather(rng(), group)
    state['serial'] += 1
    def write():
        final = Path(run) / f"checkpoint_{state['serial']:06d}"
        if final.exists():
            raise FileExistsError(final)
        temp = final.with_name(final.name + '.tmp')
        if temp.exists():
            shutil.rmtree(temp)
        temp.mkdir()
        engine.activate('default')
        engine.model.save_pretrained(temp / 'adapter', selected_adapters=['default'], safe_serialization=True)
        payload = {'state': state, 'signature': signature, 'rngs': rngs,
                   'policy': get_peft_model_state_dict(engine.model, adapter_name='default'),
                   'reference': get_peft_model_state_dict(engine.model, adapter_name='reference'),
                   'reference_hash': engine.reference_hash, 'value': engine.value.state_dict(),
                   'optimizer': optimizer.state_dict(), 'synchronized_hash': synchronized_hash}
        torch.save(cpu_tree(payload), temp / 'training.pt')
        atomic_json(temp / 'complete.json', {'files': {p.relative_to(temp).as_posix(): sha(p)
                     for p in temp.rglob('*') if p.is_file()}})
        temp.rename(final)
        atomic_json(Path(run) / 'latest.json', {'checkpoint': final.name, 'state': state})
        # Keep latest two complete checkpoints; fixed SFT adapter/evaluation remain separate.
        old = sorted(p for p in Path(run).glob('checkpoint_*') if re.fullmatch(r'checkpoint_\d{6}', p.name) and (p / 'complete.json').is_file())
        for p in old[:-2]:
            shutil.rmtree(p)
        return str(final)
    return Path(root_call(write, group))


def restore(path, engine, optimizer, signature, rank, world):
    path = Path(path)
    for rel, checksum in load(path / 'complete.json')['files'].items():
        if sha(path / rel) != checksum:
            raise RuntimeError('Checkpoint hash mismatch: ' + rel)
    # Load only this package's own trusted checkpoints, not arbitrary downloaded pickle files.
    payload = torch.load(path / 'training.pt', map_location='cpu', weights_only=False)
    if payload['signature'] != signature or len(payload['rngs']) != world:
        raise ValueError('Resume requires same configuration, code, data and world size')
    set_peft_model_state_dict(engine.model, payload['policy'], adapter_name='default')
    set_peft_model_state_dict(engine.model, payload['reference'], adapter_name='reference')
    engine.activate('default')
    engine.value.load_state_dict(payload['value'])
    optimizer.load_state_dict(payload['optimizer'])
    if engine.reference_digest() != payload['reference_hash']:
        raise ValueError('Restored reference differs')
    engine.reference_hash = payload['reference_hash']
    restore_rng(payload['rngs'][rank])
    return payload['state'], payload['synchronized_hash']
