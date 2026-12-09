"""CPU preflight: input/model/token checks before expensive multi-node allocation."""
import argparse
from pathlib import Path
from transformers import AutoConfig,AutoTokenizer
from core import load
from train import dataset

p=argparse.ArgumentParser()
p.add_argument('--config',default='training/snellius/hotpotqa_3b/config.json')
a=p.parse_args()
c=load(a.config)
for key in ('model','retriever_model','train','tuning','evaluation','sft_questions','sft_data','pilot','ivfpq','db'):
    if not Path(c[key]).exists(): raise FileNotFoundError(c[key])
m=AutoConfig.from_pretrained(c['model'],local_files_only=True)
if m.model_type!='llama' or m.hidden_size!=3072:
    raise ValueError('Expected local Llama-3.2-3B-Instruct config')
t=AutoTokenizer.from_pretrained(c['model'],local_files_only=True)
samples,train,tune,excluded=dataset(c,t)
print('PASS prepared data:',len(samples),'SFT examples;',len(train),'PPO questions;',len(tune),'tuning questions')
print('Longest SFT:',max(len(s['prompt'])+len(s['response']) for s in samples))
print('Excluded training rows:',excluded)
print('Vector store is checked separately at retrieval initialization.')
