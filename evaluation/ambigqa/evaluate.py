#!/usr/bin/env python3
"""Read-only SFT/PPO comparison on the complete AmbigQA evaluation split."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from evaluation.provenance import ROOT, verify_recorded_file

TRAINER = ROOT / 'training/snellius/dataset_specific_3b'
sys.path.insert(0, str(TRAINER))
import torch
import torch.distributed as dist
from safetensors.torch import load_file
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from core import load, sha, atomic_json, canonical, Prompts
from distributed import setup, root_call, topology, assert_synced
from train import make_engine, evaluate, paired
from retrieval import Retriever


def check_inputs(source, checkpoint):
    identity = load(source/'identity.json')
    config = identity['config']
    # Verify original small inputs/code without changing their identity.
    for name, expected in identity['files'].items():
        verify_recorded_file(name, expected)
    for name, expected in identity['large_file_stats'].items():
        st = Path(name).stat()
        if [st.st_size, st.st_mtime_ns] != expected:
            raise ValueError('Large training input changed: '+name)
    complete = load(checkpoint/'complete.json')
    for relative, expected in complete['files'].items():
        if sha(checkpoint/relative) != expected:
            raise ValueError('Checkpoint checksum mismatch: '+relative)
    questions = load(config['evaluation'])
    if len(questions) != 2002:
        raise ValueError(f'Expected all 2002 AmbigQA evaluation rows, got {len(questions)}')
    if len({str(r['id']) for r in questions}) != len(questions):
        raise ValueError('Duplicate evaluation IDs')
    # Match actual training exclusion policy rather than the unfiltered raw pool.
    held = load(config['tuning']) + questions
    heldids = {str(r['id']) for r in held}
    heldtext = {canonical(r['question']) for r in held}
    train = [r for r in load(config['train']) if str(r['id']) not in heldids and canonical(r['question']) not in heldtext]
    train_ids = {str(r['id']) for r in train}
    train_text = {canonical(r['question']) for r in train}
    sft = load(config['sft_questions'])
    for r in questions:
        if not isinstance(r.get('answer'), str) or not r['answer'].strip():
            raise ValueError('Missing evaluation reference')
        if str(r['id']) in train_ids or canonical(r['question']) in train_text:
            raise ValueError('PPO/evaluation overlap')
    eval_ids = {str(r['id']) for r in questions}
    eval_text = {canonical(r['question']) for r in questions}
    for r in sft:
        if str(r.get('original_id',r.get('id'))) in eval_ids or canonical(r['question']) in eval_text:
            raise ValueError('SFT/evaluation overlap')
    for r in load(config['tuning']):
        if str(r['id']) in eval_ids or canonical(r['question']) in eval_text:
            raise ValueError('Tuning/evaluation overlap: investigate before treating this as untouched evaluation')
    return config, [{'id':str(r['id']), 'question':r['question'], 'answer':r['answer']} for r in questions]


def install_adapter(engine, path):
    saved = load_file(str(path/'adapter_model.safetensors'), device='cpu')
    expected = get_peft_model_state_dict(engine.model, adapter_name='default')
    if set(saved) != set(expected):
        raise ValueError('Adapter keys do not match the training architecture')
    if any(saved[k].shape != expected[k].shape for k in saved):
        raise ValueError('Adapter tensor shapes differ')
    set_peft_model_state_dict(engine.model, saved, adapter_name='default')
    actual = get_peft_model_state_dict(engine.model, adapter_name='default')
    if any(not torch.equal(actual[k].cpu(), saved[k].to(actual[k].dtype)) for k in saved):
        raise ValueError('Adapter restore verification failed')
    engine.activate('default')
    engine.model.eval()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run',type=Path,required=True)
    p.add_argument('--checkpoint',default='checkpoint_000388')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--deadline',type=float,required=True)
    a=p.parse_args()
    group=setup(); rank=dist.get_rank()
    topology(group)
    source=a.source_run.resolve(); checkpoint=source/a.checkpoint
    config,questions=root_call(lambda:check_inputs(source,checkpoint),group)
    adapters={'sft':source/'sft_adapter','ppo':checkpoint/'adapter'}
    before=root_call(lambda:{str(p/name):sha(p/name) for p in adapters.values()
        for name in ('adapter_model.safetensors','adapter_config.json')},group)
    output=a.output.resolve()
    root_call(lambda:output.mkdir(parents=True,exist_ok=False),group)
    root_call(lambda:atomic_json(output/'evaluation_manifest.json',{
        'source_run':str(source),'checkpoint':str(checkpoint),'questions':len(questions),
        'evaluation_file':config['evaluation'],'evaluation_sha256':sha(config['evaluation']),
        'adapter_sha256':before,'training_config':config,
        'protocol':'Greedy full pipeline, same prompts/parsers; 256/512/128 generation caps; no training',
        'answer_protocol':'Existing comma-joined nq_answer EM/token-F1; not ambiguity-aware AmbigQA metric',
        'script_sha256':sha(__file__)}),group)
    torch.set_num_threads(2)
    engine=make_engine(config)
    service=None
    def initialize():
        nonlocal service
        service=Retriever(config)
        return True
    root_call(initialize,group)
    prompts=Prompts(config['pilot'])
    reports={}
    for name,path in adapters.items():
        install_adapter(engine,path)
        assert_synced(engine.parameters,group)
        reports[name]=evaluate(engine,prompts,questions,config,service,group,output,name,a.deadline)
        if rank==0: print(name.upper(),json.dumps(reports[name]),flush=True)
        if not reports[name]['complete']: break
    def finish():
        after={p:sha(p) for p in before}
        if before!=after: raise ValueError('Source adapter files changed')
        complete=len(reports)==2 and all(r['complete'] for r in reports.values())
        report={'status':'COMPLETE' if complete else 'INCOMPLETE',
            'questions_requested':len(questions),'variants':reports,'source_adapters_unchanged':True,
            'output_directory':str(output)}
        if complete: report['ppo_minus_sft']=paired(output)
        atomic_json(output/'summary.json',report)
        print('FINAL SUMMARY\n'+json.dumps(report,indent=2),flush=True)
    root_call(finish,group)
    dist.destroy_process_group()

if __name__=='__main__': main()
