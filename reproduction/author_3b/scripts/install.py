#!/usr/bin/env python3
"""Safely install original authors PPO trainer with paper beta bounds and runtime portability."""
from pathlib import Path
import argparse
import hashlib
import shutil


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()[:16]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--project-root',type=Path,default=Path('.'))
    p.add_argument('--force',action='store_true',help='Allow updating already modified trainer after backing up')
    a=p.parse_args()
    package=Path(__file__).resolve().parent.parent
    root=a.project_root.resolve()
    files=[
      ('LLaMA-Factory/src/llamafactory/train/ppo/trainer_qr_s_g.py',True),
      ('qr_s_g_sft_data_alpaca.py',False),
      ('get_ppo_data_alpaca.py',False),
      ('normalize_answers.py',False),
      ('normalize_text.py',False),
    ]
    if not (root/'LLaMA-Factory/src/llamafactory/train/ppo/workflow.py').exists():
        raise SystemExit('Project root is missing original LLaMA-Factory PPO workflow')
    for name,required in files:
        target=root/name; source=package/name
        if not target.is_file():
            if required:raise SystemExit('Missing existing authors trainer: '+str(target))
            print('WARN: no original',name,'; copying portable authors script')
        elif sha(target)==sha(source):
            print('UNCHANGED',name);continue
        elif required and not a.force:
            content=target.read_text()
            # Prior package's portable trainer can be upgraded without --force.
            if 'MMOA_ANSWERS_PATH' not in content and '10.215.192.149' not in content:
                raise SystemExit('Unknown custom trainer; inspect changes or use --force')
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            backup=target.with_name(target.name+'.before_paper_3b_alignment')
            if backup.exists():
                if not a.force: raise SystemExit('Paper-3B backup already exists. Refusing to replace; if intentional, --force')
                print('Existing backup retained:', backup)
            else:
                shutil.copy2(target,backup)
                print('Backup:',backup)
        shutil.copy2(source,target)
        print('Installed:',target)
    print('Authors PPO + published paper beta bounds and PPOConfig defaults installed; mathematical core stays TRL.')

if __name__=='__main__':main()
