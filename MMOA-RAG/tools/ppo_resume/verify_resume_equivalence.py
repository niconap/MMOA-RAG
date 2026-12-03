#!/usr/bin/env python3
"""Compare independently run 4-step baseline vs interrupted/resumed 2+2 PPO.

Baseline: ppo_verify_cont; split: ppo_verify_split. Neither comparison alone
establishes paper identity; divergence indicates possible resume/dataloader/RNG bug.
"""
from pathlib import Path
import json
from safetensors import safe_open

root=Path('outputs/author_mmoa/hotpotqa')
a=root/'ppo_verify_cont'
b=root/'ppo_verify_split'
for x in (a,b):
    assert (x/'adapter_model.safetensors').is_file(),f'Missing {x}/adapter_model.safetensors'
    assert (x/'value_head.safetensors').is_file(),f'Missing {x}/value_head.safetensors'

for name in ('adapter_model.safetensors','value_head.safetensors'):
    p=a/name;q=b/name
    with safe_open(str(p),framework='pt',device='cpu') as f, safe_open(str(q),framework='pt',device='cpu') as g:
        ks=sorted(f.keys())
        assert ks==sorted(g.keys()),f'{name} tensor keys differ'
        max_diff=0.0
        changed=0
        for k in ks:
            x=f.get_tensor(k).float(); y=g.get_tensor(k).float()
            d=(x-y).abs().max().item()
            max_diff=max(max_diff,d)
            if d>0: changed+=1
        print(name,'tensors',len(ks),'different tensors',changed,'max_abs_diff',max_diff)

def read_logs(folder):
    p=folder/'trainer_log.jsonl'
    assert p.is_file(),f'Missing {p}'
    out=[]
    for line in p.read_text().splitlines():
        z=json.loads(line)
        out.append((int(z['current_steps']), float(z['loss']),float(z['reward']),float(z['learning_rate'])))
    return out
x=read_logs(a); y=read_logs(b)
print('Baseline:',x)
print('Resumed:',y)
assert [r[0] for r in x]==[1,2,3,4],f'Baseline steps not 1–4: {x}'
assert [r[0] for r in y]==[1,2,3,4],f'Resumed steps not 1–4: {y}'
print('PASS: All 4 steps present for both runs.')
print('Compare rewards/loss and weights. For deterministic runs they should match or nearly match.')
