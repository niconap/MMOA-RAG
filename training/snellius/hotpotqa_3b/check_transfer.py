"""Laptop-side check before copying to Snellius; no model/GPU dependencies."""
from pathlib import Path
import json
root=Path.cwd()
paths=[s.strip() for s in Path('training/snellius/hotpotqa_3b/transfer_files.txt').read_text().splitlines() if s.strip()]
missing=[p for p in paths if not (root/p).exists()]
if missing:
    raise SystemExit('Missing transfer inputs:\n'+'\n'.join(missing))
manifest=json.loads(Path('data/wikipedia/contriever_shards/manifest.json').read_text())
if not manifest.get('complete'):
    raise SystemExit('Exact-shard manifest is incomplete')
for source in manifest['sources'].values():
    for shard in source['shards']:
        for key in ('index','ids'):
            if not (Path('data/wikipedia/contriever_shards')/shard[key]).is_file():
                raise SystemExit('Missing shard file: '+shard[key])
print('PASS: required transfer inputs exist. No old checkpoints are required.')
