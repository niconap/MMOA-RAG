#!/usr/bin/env python3
"""Build guarded, repeatable PPO Slurm launchers from previously successful scripts.

Run on login node from MMOA-RAG project root. No GPU resources needed.
"""
from pathlib import Path
import argparse
import re
import yaml

ap = argparse.ArgumentParser()
ap.add_argument('--mode',choices=('full','verify_continuous','verify_split'),required=True)
ap.add_argument('--hours',type=int,default=60)
a=ap.parse_args()
root=Path.cwd()
cfg=Path('reproduction/author_3b/configs/hotpotqa')
if a.mode=='full':
    base_cfg=cfg/'ppo_full_50h.yaml'
    base_job=Path('reproduction/author_3b/jobs/ppo_full_50h_coordinated.sbatch')
    prefix='ppo_resume_full'
    sample_size=89447
    steps=89447//128   # TRL drop_last=True: 698 full batches
    save_steps=50
    output=root/'outputs/author_mmoa/hotpotqa/ppo_full_resumable'
    num_gpus=4
else:
    base_cfg=cfg/'ppo_ddp_smoke.yaml'
    base_job=Path('reproduction/author_3b/jobs/ppo_ddp_smoke_coordinated.sbatch')
    prefix='ppo_verify_cont' if a.mode=='verify_continuous' else 'ppo_verify_split'
    sample_size=16
    steps=4
    save_steps=2
    output=root/'outputs/author_mmoa/hotpotqa'/prefix
    num_gpus=4

assert base_cfg.is_file(),base_cfg
assert base_job.is_file(),base_job
assert not output.exists() or not any(output.iterdir()), f'Output exists and is not empty: {output}'
c=yaml.safe_load(base_cfg.read_text())
assert c['learning_rate']==2e-5 and c['ppo_epochs']==2
assert 'sft_merged' in c['model_name_or_path']
c.update({
 'max_samples':sample_size,
 'max_steps':steps,
 'save_steps':save_steps,
 'overwrite_output_dir':False,
 'ddp_find_unused_parameters':False,
 'report_to':'none',
 'output_dir':str(output),
 'resume_from_checkpoint':None,
})
if a.mode=='full':
 c['per_device_train_batch_size']=2
 c['gradient_accumulation_steps']=16
 c['ppo_buffer_size']=1
else:
 c['per_device_train_batch_size']=1
 c['gradient_accumulation_steps']=1
 c['ppo_buffer_size']=1

new_cfg=cfg/f'{prefix}.yaml'
new_job=Path('reproduction/author_3b/jobs')/f'{prefix}.sbatch'
for p in (new_cfg,new_job):
 assert not p.exists(),f'Refusing to overwrite existing file: {p}'
new_cfg.write_text(yaml.safe_dump(c,sort_keys=False))

text=base_job.read_text()
# Replace all visible job label and log names, not the CPU retriever filename.
text=re.sub(r'(?m)^#SBATCH --job-name=.*$',f'#SBATCH --job-name={prefix[:14]}',text)
text=re.sub(r'(?m)^#SBATCH --time=.*$',f'#SBATCH --time={a.hours:02d}:00:00',text)
text=re.sub(r'(?m)^#SBATCH --output=.*$',f'#SBATCH --output={root}/logs/ppo/{prefix}_%j.out',text)
text=re.sub(r'(?m)^#SBATCH --error=.*$',f'#SBATCH --error={root}/logs/ppo/{prefix}_%j.err',text)
text=re.sub(r'sbatch --parsable(?: --time=\S+)? reproduction/author_3b/jobs/ppo_retriever.sbatch',
            f'sbatch --parsable --time={a.hours:02d}:00:00 reproduction/author_3b/jobs/ppo_retriever.sbatch',text)
# Preserve original jobid file, but disambiguate the resume run files.
text=re.sub(r'ppo_[a-z0-9_]*\$\{SLURM_JOB_ID\}\.retriever_jobid',
            f'{prefix}_${{SLURM_JOB_ID}}.retriever_jobid',text)
# Retarget the launcher's static configuration verification to the new YAML.
assert str(base_cfg) in text, f'Launcher does not reference expected base config: {base_cfg}'
text=text.replace(str(base_cfg),str(new_cfg))
cmd_match=re.search(r'llamafactory-cli train\s*\\?\s*reproduction/author_3b/configs/hotpotqa/[A-Za-z0-9_]+\.yaml',text)
assert cmd_match,'Cannot locate final llamafactory-cli train call in existing launcher.'

before_cmd=f'''export MMOA_RESUMABLE_PPO=1
# The job is paused with a full checkpoint 20 min before its walltime.
# Convert Slurm's job TimeLimit formats (HH:MM:SS or D-HH:MM:SS).
MMOA_LIMIT_SECONDS=$(python - <<'PY_LIMIT'
import os,re,subprocess
s=subprocess.check_output(['scontrol','show','job','-o',os.environ['SLURM_JOB_ID']],text=True)
m=re.search(r'TimeLimit=([^ ]+)',s)
assert m, 'Cannot read Slurm TimeLimit'
t=m.group(1)
days=0
if '-' in t:
  d,t=t.split('-',1); days=int(d)
p=[int(x) for x in t.split(':')]
if len(p)==2:
  h,mi=p; sec=0
else:
  h,mi,sec=p
print(days*86400+h*3600+mi*60+sec)
PY_LIMIT
)
if (( MMOA_LIMIT_SECONDS < 1800 )); then
    echo 'ERROR: Too-short allocation for safety cutoff' >&2
    exit 1
fi
export MMOA_PPO_STOP_EPOCH=$(( $(date +%s) + MMOA_LIMIT_SECONDS - 1200 ))
# Use an immutable per-job copy of YAML; never edit the base configuration.
export MMOA_RESUME_CONFIG="$PWD/logs/ppo/{prefix}_${{SLURM_JOB_ID}}.yaml"
python - <<'PY_RESUME'
from pathlib import Path
import os,yaml
base=Path('{new_cfg}')
cfg=yaml.safe_load(base.read_text())
out=Path(cfg['output_dir'])
ready=[]
if out.exists():
    for p in out.glob('checkpoint-*'):
        if not p.is_dir() or not (p/'_MMOA_RESUME_COMPLETE').is_file():
            continue
        try: step=int(p.name.split('-')[-1])
        except ValueError: continue
        ready.append((step,p))
if ready:
    step,src=max(ready,key=lambda pair:pair[0])
    assert step <= cfg['max_steps'],(step,cfg['max_steps'])
    cfg['resume_from_checkpoint']=str(src.resolve())
    print(f'RESUMING MMOA PPO FROM step {{step}}: {{src}}',flush=True)
else:
    # Do not silently reset a partially written run.
    if out.exists() and any(out.iterdir()):
        raise RuntimeError('Output is not empty but has no complete resume checkpoint')
    cfg['resume_from_checkpoint']=None
    print('STARTING MMOA PPO FROM SFT BASELINE',flush=True)
Path(os.environ['MMOA_RESUME_CONFIG']).write_text(yaml.safe_dump(cfg,sort_keys=False))
PY_RESUME

'''
text=text[:cmd_match.start()]+before_cmd+'llamafactory-cli train "$MMOA_RESUME_CONFIG"'+text[cmd_match.end():]
text=text.replace('PPO SMOKE TEST PASSED', 'PPO ALLOCATION FINISHED (CHECK COMPLETION STATUS)')
# An early planned pause exits the Python trainer normally. Explicitly report
# whether all steps completed so that a partial allocation is not mistaken
# for a successful full epoch.
text += '''
python - <<'PY_FINAL_STATUS'
import json, os, yaml
from pathlib import Path
c=yaml.safe_load(Path(os.environ['MMOA_RESUME_CONFIG']).read_text())
out=Path(c['output_dir'])
f=out/'trainer_state.json'
assert f.exists(),f'Final trainer_state.json missing: {f}'
state=json.loads(f.read_text())
step=int(state['global_step'])
target=int(c['max_steps'])
print(f'MMOA_PPO_PROGRESS: {step}/{target}',flush=True)
if step >= target:
    print('MMOA_PPO_FULLY_COMPLETED',flush=True)
else:
    print('MMOA_PPO_PAUSED_RESUMABLE -- resubmit same script',flush=True)
PY_FINAL_STATUS
'''
# Static syntax preflight, logic is validated separately by Python.
new_job.write_text(text)
new_job.chmod(0o750)
print('Config:',new_cfg)
print('Job:',new_job)
print('Checkpoint directory:',output)
print('Hours:',a.hours,'Updates:',steps,'Save interval:',save_steps)
print('PASS: resume-ready job/config created (not yet runtime validated)')
