"""Read-only precheck of the original trainer's resume identity."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

root=Path('training/snellius/hotpotqa_3b').resolve()
sys.path.insert(0,str(root))
from train import identity
from core import load, sha
from checkpoints import latest
from distributed import topology

run=Path(sys.argv[1] if len(sys.argv)>1 else 'outputs/snellius_3b_29507227').resolve()
if topology.__defaults__ != (4,1):
    raise SystemExit('Expected original trainer topology defaults (4, 1); do not submit.')
config=load(root/'config.json')
with patch('torch.distributed.get_world_size', return_value=4):
    signature, payload=identity(config)
saved=load(run/'identity.json')
if saved['signature'] != signature:
    differences=[key for key in payload if saved.get(key)!=payload[key]]
    raise SystemExit('Resume fingerprint mismatch in: '+', '.join(differences)+'. Do not bypass this check.')
checkpoint=latest(run)
if checkpoint is None:
    raise SystemExit('No complete checkpoint')
for rel, expected in load(checkpoint/'complete.json')['files'].items():
    if sha(checkpoint/rel)!=expected:
        raise SystemExit('Checkpoint checksum failed: '+rel)
info=load(run/'latest.json')
if info['checkpoint'] != checkpoint.name or info['state']['phase'] not in ('baseline','ppo'):
    raise SystemExit('Latest checkpoint/state needs inspection')
print('PASS: original resume identity, four-worker topology and checkpoint checksums')
print('Checkpoint:',checkpoint)
print('State:',json.dumps(info['state']))
print('No model loaded. GPU restore and training still need runtime validation.')
