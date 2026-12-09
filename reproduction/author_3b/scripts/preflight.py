#!/usr/bin/env python3
"""CPU-only integrity gate for the portable authors' MMOA-RAG route."""
import argparse
import json
from reproduction.author_3b.normalize_answers import normalize_answer
import re
import sys
from pathlib import Path


def read_json(path):
    with path.open() as f: return json.load(f)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,default=Path('.'))
    p.add_argument('--dataset',choices=['hotpotqa','2wikimultihopqa','ambigqa'],required=True)
    p.add_argument('--check-tokenizer',action='store_true',help='Optional: check authors allowed tokens resolve to valid IDs')
    a=p.parse_args()
    root=a.project_root.resolve(); d=a.dataset
    conf=root/'reproduction/author_3b/configs'/d
    manifest=read_json(conf/'manifest.json')
    sf=Path(manifest['sft_input']); pf=Path(manifest['ppo_input']); af=Path(manifest['answers_jsonl']); base=Path(manifest['model'])
    files=[sf,pf,af,base/'config.json',conf/'sft.yaml',conf/'merge.yaml',conf/'ppo.yaml']
    missing=[str(x) for x in files if not x.is_file()]
    if missing: raise ValueError('Missing required files:\n  '+'\n  '.join(missing))
    if not (root/'LLaMA-Factory/src/llamafactory/train/ppo/trainer_qr_s_g.py').is_file():
        raise ValueError('Missing original authors trainer')
    if 'MMOA_ANSWERS_PATH' not in (root/'LLaMA-Factory/src/llamafactory/train/ppo/trainer_qr_s_g.py').read_text():
        raise ValueError('Portable authors trainer not installed')
    cfg=read_json(base/'config.json')
    if cfg.get('model_type')!='llama' or cfg.get('hidden_size')!=3072 or cfg.get('num_hidden_layers')!=28:
        raise ValueError('Expected Llama-3.2-3B architecture (28 layers, hidden 3072). If your selected 3B variant differs, inspect config instead of bypassing.')
    sft=read_json(sf); ppo=read_json(pf)
    if not isinstance(sft,list) or not isinstance(ppo,list) or not sft or not ppo:
        raise ValueError('SFT and PPO input files must be non-empty JSON arrays')
    for label,rows in [('SFT',sft),('PPO',ppo)]:
        for i,row in enumerate(rows):
            if not isinstance(row,dict) or not all(k in row for k in ('instruction','input','output','system','history')):
                raise ValueError(f'{label} row {i} missing author Alpaca fields')
    answers={}
    with af.open() as f:
        for i,line in enumerate(f):
            if not line.strip(): continue
            obj=json.loads(line)
            if not all(k in obj for k in ('question','answer','top_k_docs')):
                raise ValueError(f'Answer row {i} missing question/answer/top_k_docs')
            key=obj['question'].replace(' ','')
            if key in answers and normalize_answer(answers[key]) != normalize_answer(obj['answer']):
                raise ValueError(f'Conflicting gold answers at row {i}: {key[:80]}')
            answers[key]=obj['answer']
            if len(obj['top_k_docs'])!=10 or any(not isinstance(x,dict) or 'content' not in x for x in obj['top_k_docs']):
                raise ValueError(f'Answer row {i} must contain 10 {{content:...}} docs')
    unanswerable=[]
    for i,row in enumerate(ppo):
        match=re.search(r'Question is: (.*?)\n',row['input'])
        if not match: raise ValueError(f'PPO row {i} does not contain author question marker')
        if match.group(1).replace(' ','') not in answers:
            unanswerable.append((i,match.group(1)))
    if unanswerable: raise ValueError(f'{len(unanswerable)} PPO questions missing gold labels; sample: {unanswerable[:3]}')
    for split in ['tuning.json','eval.json']:
        held=root/'data'/d/split
        if held.exists():
            heldout={''.join(v['question'].casefold().split()) for v in read_json(held)}
            overlap=[q for q in answers if ''.join(q.casefold().split()) in heldout]
            if overlap: raise ValueError(f'LEAKAGE: {len(overlap)} {split} questions appear in training answers')
    if a.check_tokenizer:
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(str(base),local_files_only=True)
        vocab=tok.get_vocab()
        required=['0','1','2','3','4','5','6','7','8','9',',','Document']
        bad=[x for x in required if x not in vocab]
        if bad:raise ValueError(f'Author allowed-token list not valid tokenizer tokens: {bad}')
    from yaml import safe_load
    with (conf/'ppo.yaml').open() as f: po=safe_load(f)
    expected=manifest['expected_world_size'] * po['per_device_train_batch_size'] * po['gradient_accumulation_steps'] * po['ppo_buffer_size']
    if expected != 128:raise ValueError(f'PAPER BUFFER MISMATCH: got {expected}, expected 128 global examples')
    if po['learning_rate'] != 2e-5 or po['lr_scheduler_type']!='cosine' or po['top_p']!=0.9:
        raise ValueError('Paper PPO hyperparameters mismatch')
    tr=(root/'LLaMA-Factory/src/llamafactory/train/ppo/trainer_qr_s_g.py').read_text()
    if 'self.kl_ctl.value = min(0.20, max(0.06, self.kl_ctl.value))' not in tr:
        raise ValueError('Paper beta bounds patch absent from installed trainer')
    print('PASS: CPU gate; correct 3B config, datasets, 128-effective PPO batch, answer coverage, 10 candidate docs, no known holdout leakage.')
    print('SFT examples:',len(sft),'PPO questions:',len(ppo),'gold labels:',len(answers))
    print('IMPORTANT: this does NOT test multi-GPU memory, 3B selector vocabulary, trainer runtime, retriever ranking or exact paper identity.')

if __name__=='__main__':
    try:main()
    except Exception as e: print('PREFLIGHT FAILED:',e,file=sys.stderr);sys.exit(1)
