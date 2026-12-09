#!/usr/bin/env python3
"""One-node four-GPU shared-policy PPO adaptation: BF16 backbone + LoRA, fixed IVF-PQ.
Explicit NCCL gradient SUM at update boundaries (not the DDP wrapper).
"""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import signal
import time

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import numpy as np
import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer
from core import Prompts, load, atomic_json, sha, canonical, gae, ppo_loss, parse_queries, merge_docs, score
from engine import Engine
from distributed import setup, gather, root_call, reduce_gradients, assert_synced, topology, digest
import checkpoints
from retrieval import Retriever
from vendor.author_rewards import AuthorRewards
from vendor.selector_parsing import parse_selection

STOP = False

def on_signal(signum, frame):
    global STOP
    STOP = True


def stop_before(deadline, group, allowance=0):
    flags = gather(STOP or time.time()+allowance >= deadline, group)
    return any(flags)


def identity(config):
    small = [str(Path(config['sft_data'])/'preparation.json')]
    small += [config[k] for k in ('train', 'tuning', 'evaluation', 'sft_questions')]
    small += [str(Path(config['sft_data']) / n) for n in ('sft_train.json', 'sft_audit.json')]
    small += [str(Path(config['pilot']) / n) for n in ('sft_train.json', 'sft_audit.json', 'questions.json')]
    small += [str(Path(config[k]) / 'metadata.json') for k in ('ivfpq', 'vectors')]
    small += [str(p) for p in Path(__file__).parent.rglob('*.py')]
    big = [Path(config['db']), Path(config['vectors'])/'vectors.npy', Path(config['ivfpq'])/'index.faiss']
    for key in ('model', 'retriever_model'):
        small += [str(p) for p in Path(config[key]).glob('*.json')]
        big += list(Path(config[key]).glob('*.safetensors')) + list(Path(config[key]).glob('*.bin'))
    payload = {'config': config, 'files': {str(p): sha(p) for p in small},
        'large_file_stats': {str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in big},
        'versions': {p: importlib.metadata.version(p) for p in
                     ('torch', 'transformers', 'peft', 'accelerate', 'numpy', 'faiss-cpu')},
        'world_size': dist.get_world_size()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(), payload


def dataset(config, tokenizer):
    tuning, evaluation = load(config['tuning']), load(config['evaluation'])
    heldids = {str(r['id']) for r in tuning+evaluation}
    heldtext = {canonical(r['question']) for r in tuning+evaluation}
    train, seen, ids, excluded = [], set(), set(), Counter()
    for r in load(config['train']):
        key, qid = canonical(r['question']), str(r['id'])
        if qid in heldids or key in heldtext:
            excluded['heldout'] += 1
            continue
        if key in seen or qid in ids:
            excluded['duplicate'] += 1
            continue
        if not isinstance(r.get('answer'), str) or not r['answer'].strip():
            raise ValueError('Training answer must be a nonempty string')
        seen.add(key); ids.add(qid)
        train.append({'id': qid, 'question': r['question'], 'answer': r['answer']})
    train_map = {r['id']: r for r in train}
    for r in load(config['sft_questions']):
        qid = str(r.get('original_id', r.get('id')))
        if qid not in train_map or any(train_map[qid][k] != r[k] for k in ('question', 'answer')):
            raise ValueError('Prepared SFT question not in clean training split: ' + qid)
    rows = load(Path(config['sft_data'])/'sft_train.json')
    audit = load(Path(config['sft_data'])/'sft_audit.json')
    if len(rows) != len(audit):
        raise ValueError('SFT audit/rows mismatch')
    samples = []
    for i, (r, info) in enumerate(zip(rows, audit)):
        if info['row_index'] != i:
            raise ValueError('SFT audit order mismatch')
        if not r['output'].strip():
            continue
        chat = [{'role':'system', 'content':r['system']},
                {'role':'user', 'content':r['instruction']+'\n\n'+r['input']}]
        prompt = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(chat+[{'role':'assistant','content':r['output']}],
                                             tokenize=True, add_generation_prompt=False)
        if full[:len(prompt)] != prompt or len(full) <= len(prompt):
            raise ValueError('SFT response token alignment failed')
        if len(full) > config['max_context']:
            raise ValueError(f'SFT row {i}: context exceeded, no truncation')
        samples.append({'prompt': prompt, 'response': full[len(prompt):], 'role':info['role'], 'row':i})
    random.Random(config['seed']).shuffle(samples)
    random.Random(config['seed']).shuffle(train)
    unique = {}
    for q in tuning:
        if str(q['id']) in ids or canonical(q['question']) in seen:
            raise ValueError('Tuning overlap')
        unique.setdefault(canonical(q['question']), {'id':str(q['id']), 'question':q['question'], 'answer':q['answer']})
    tune = list(unique.values())
    random.Random(config['seed']).shuffle(tune)
    tune = tune[:config['eval_questions']]
    if len(tune) != config['eval_questions']:
        raise ValueError('Insufficient tuning questions')
    return samples, train, tune, dict(excluded)


def make_engine(config):
    torch.manual_seed(config['seed'])
    base = AutoModelForCausalLM.from_pretrained(config['model'], local_files_only=True,
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, attn_implementation='sdpa').to('cuda')
    if base.config.model_type != 'llama' or not 2_500_000_000 < sum(p.numel() for p in base.parameters()) < 4_000_000_000:
        raise ValueError('Expected Llama 3B base model')
    base.config.use_cache = False
    base.requires_grad_(False)
    lora = LoraConfig(r=8, lora_alpha=16, target_modules=['q_proj', 'v_proj'], lora_dropout=0.,
                      bias='none', task_type='CAUSAL_LM')
    model = get_peft_model(base, lora)
    model.add_adapter('reference', lora)
    set_peft_model_state_dict(model, get_peft_model_state_dict(model, adapter_name='default'), adapter_name='reference')
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    tokenizer = AutoTokenizer.from_pretrained(config['model'], local_files_only=True)
    return Engine(model, tokenizer, chunk=config['logit_chunk'], offload=False)


def rollout(engine, prompts, local_questions, config, service, group, evaluation=False):
    records, trajectories, requests = [], [], []
    for q in local_questions:
        qr = engine.generate(prompts.messages('rewriter', q['question']), 'rewriter',
            256 if evaluation else config['max_new_tokens'], config['max_context'], greedy=evaluation)
        queries, raw = parse_queries(qr['text'], q['question'])
        requests.extend(queries)
        records.append(dict(q, qr_trajectory=qr, rewriter_output=qr['text'], used_subqueries=queries, raw_subqueries=raw))
    gathered = gather(requests, group)
    retrieval = root_call(lambda: service.search([q for req in gathered for q in req]), group)
    rules = AuthorRewards()
    for rec in records:
        docs = merge_docs(rec['used_subqueries'], retrieval['docs'])
        sel = engine.generate(prompts.messages('selector', rec['question'], docs), 'selector',
            512 if evaluation else config['max_new_tokens'], config['max_context'], greedy=evaluation)
        selected, parse_status = parse_selection(sel['text'], len(docs))
        gen = engine.generate(prompts.messages('generator', rec['question'], [docs[i] for i in selected]),
            'generator', 128 if evaluation else config['max_new_tokens'], config['max_context'], greedy=evaluation)
        prediction, em, f1 = score(gen['text'], rec['answer'])
        trio = [rec.pop('qr_trajectory'), sel, gen]
        rec.update(top_k_docs=docs, selector_output=sel['text'], selected_indices=selected,
            selector_parse_status=parse_status, raw_answer=gen['text'], prediction=prediction,
            em=em, f1=f1, cap_hits={t['role']:t['cap_hit'] for t in trio})
        if not evaluation:
            reward_answer = gen['text'].replace('*', '')
            reward = float(rules.get_rewards([reward_answer], [rec['answer']], 'f1')[0, 0])
            penalties = {'rewriter':float(rules.get_qr_punish([reward_answer], [rec['used_subqueries']])[0,0]),
                'selector':float(rules.get_selector_duplicate_reward(sel['text'], 10)),
                'generator':float(rules.get_generator_punish([reward_answer])[0,0])}
            rec.update(author_f1_reward=reward, penalties=penalties)
            for t in trio:
                old_lp, values, ref_lp = engine.capture(t)
                rewards = -config['kl_coef'] * (old_lp-ref_lp)
                rewards[-1] += reward + penalties[t['role']]
                adv, ret = gae(values, rewards)
                t.update(old_logp=old_lp, old_values=values, ref_logp=ref_lp, advantages=adv, returns=ret)
                trajectories.append(t)
    retrieval.pop('docs')
    return trajectories, records, retrieval


def ppo_update(engine, optimizer, trajectories, config, group):
    # Global TOKEN-level normalization, then equal weight per trajectory (as laptop implementation).
    combined = torch.cat([t['advantages'].double() for t in trajectories]) if trajectories else torch.empty(0, dtype=torch.double)
    moments = torch.tensor([combined.sum().item(), combined.square().sum().item(), len(combined), len(trajectories)],
                           dtype=torch.float64, device=engine.device)
    dist.all_reduce(moments)
    mean = (moments[0]/moments[2]).item()
    std = max((moments[1]/moments[2] - mean*mean).clamp_min(0).sqrt().item(), 1e-8)
    count = int(moments[3].item())
    engine.activate('default'); engine.model.train(); engine.value.train()
    logs = []
    for epoch in range(config['ppo_epochs']):
        optimizer.zero_grad(set_to_none=True)
        totals = torch.zeros(3, dtype=torch.float64, device=engine.device)
        for t in trajectories:
            lp, value = engine.forward(t)
            pg, vf, kl = ppo_loss(lp, t['old_logp'].to(engine.device), value, t['old_values'].to(engine.device),
                ((t['advantages']-mean)/std).to(engine.device), t['returns'].to(engine.device))
            loss = (pg+.1*vf)/count
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite PPO loss')
            loss.backward()
            totals += torch.stack([pg.detach(), vf.detach(), kl.detach()]).double()/count
        dist.all_reduce(totals)
        if totals[2].item() > .05:
            optimizer.zero_grad(set_to_none=True)
            logs.append({'epoch':epoch+1, 'skipped':'global approximate KL > .05', 'approx_kl':totals[2].item()})
            break
        reduce_gradients(engine.parameters)
        norm = torch.nn.utils.clip_grad_norm_(engine.parameters, 1., error_if_nonfinite=True)
        optimizer.step(); optimizer.zero_grad(set_to_none=True)
        assert_synced(engine.parameters, group)
        logs.append({'epoch':epoch+1,'policy_loss':totals[0].item(), 'value_loss':totals[1].item(),
                     'approx_kl':totals[2].item(), 'gradient_norm':norm.item()})
    return logs


def evaluate(engine, prompts, tuning, config, service, group, run, name, deadline):
    path = run / f'{name}_predictions.json'
    records = root_call(lambda: load(path) if path.exists() else [], group)
    expected = [q['id'] for q in tuning]
    if [r['id'] for r in records] != expected[:len(records)]:
        raise ValueError('Evaluation cache IDs/order mismatch')
    rank, world = dist.get_rank(), dist.get_world_size()
    start = time.perf_counter()
    while len(records) < len(tuning) and not stop_before(deadline, group, 120):
        batch = tuning[len(records):len(records)+world*2]
        _, local, _ = rollout(engine, prompts, batch[rank::world], config, service, group, evaluation=True)
        merged = {r['id']:r for rows in gather(local, group) for r in rows}
        records.extend(merged[q['id']] for q in batch)
        root_call(lambda: atomic_json(path, records), group)
    report = {'questions':len(records), 'requested':len(tuning), 'complete':len(records)==len(tuning),
              'EM_percent':100*np.mean([r['em'] for r in records]) if records else None,
              'F1_percent':100*np.mean([r['f1'] for r in records]) if records else None,
              'seconds_this_invocation':time.perf_counter()-start}
    root_call(lambda: atomic_json(run / f'{name}_summary.json', report), group)
    return report


def paired(run):
    a, b = load(run/'sft_predictions.json'), load(run/'ppo_predictions.json')
    if [r['id'] for r in a] != [r['id'] for r in b] or not a:
        return {'status':'INCOMPLETE: identical completed question sets required'}
    samples = np.random.default_rng(42).integers(0,len(a),size=(10000,len(a)))
    result = {'questions':len(a),'comparison':'PPO minus SFT; same 3B, IVF-PQ and greedy full pipeline'}
    for metric in ('em','f1'):
        d = np.array([y[metric]-x[metric] for x,y in zip(a,b)])
        result[metric] = {'gain_percentage_points':float(d.mean()*100),
            'paired_bootstrap_95_percent_interval':np.percentile(d[samples].mean(1)*100,[2.5,97.5]).tolist()}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--deadline', type=float, required=True, help='Unix epoch: hard job end, set by batch script')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    signal.signal(signal.SIGUSR1, on_signal)
    group = setup()
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.set_num_threads(2)
    config, run = load(args.config), args.output.resolve()
    top = topology(group)
    root_call(lambda: run.mkdir(parents=True, exist_ok=args.resume), group)
    root_call(lambda: atomic_json(run/'topology.json', top), group)
    signature, payload = identity(config)
    if len(set(gather(signature,group))) != 1:
        raise ValueError('Input/config/environment differs between nodes')
    if args.resume:
        if load(run/'identity.json')['signature'] != signature:
            raise ValueError('Resume fingerprint mismatch')
    else:
        root_call(lambda: atomic_json(run/'identity.json',dict(signature=signature,**payload)),group)
    tokenizer = AutoTokenizer.from_pretrained(config['model'],local_files_only=True)
    samples, train, tuning, excluded = dataset(config,tokenizer)
    root_call(lambda: atomic_json(run/'data_summary.json',{'sft_examples':len(samples),'ppo_questions':len(train),
              'training_exclusions':excluded,'tuning_ids':[q['id'] for q in tuning]}),group)
    engine = make_engine(config)
    assert_synced(engine.parameters, group)
    optimizer = torch.optim.AdamW(engine.parameters,lr=config['sft_lr'],weight_decay=0.,foreach=False)
    state = {'phase':'sft','serial':0,'sft_cursor':0,'ppo_cursor':0,'ppo_updates':0,'resume_check_passed':False}
    if args.resume:
        checkpoint = root_call(lambda: str(checkpoints.latest(run)) if checkpoints.latest(run) else None, group)
        if not checkpoint:
            raise ValueError('No complete checkpoint to resume')
        state, expected_hash = checkpoints.restore(checkpoint,engine,optimizer,signature,rank,world)
        if assert_synced(engine.parameters,group) != expected_hash:
            raise ValueError('Restored parameters differ from committed checkpoint')
    else:
        random.seed(config['seed']+rank); np.random.seed(config['seed']+rank); torch.manual_seed(config['seed']+rank)
    if rank == 0:
        print('Topology:',json.dumps(top),flush=True)
        print('Training data:',len(train),'SFT examples:',len(samples),flush=True)
    training_end = args.deadline-config['evaluation_reserve_seconds']
    # SFT: contiguous GLOBAL batches partitioned by rank, equal-example weighting.
    while state['phase']=='sft' and state['sft_cursor'] < len(samples):
        if stop_before(training_end, group, 300):
            checkpoints.save(run,engine,optimizer,state,signature,group)
            root_call(lambda: atomic_json(run/'summary.json',{'status':'SFT incomplete; resume required','state':state}),group)
            dist.destroy_process_group(); return
        batch = samples[state['sft_cursor']:state['sft_cursor']+config['sft_global_batch']]
        local = batch[rank::world]
        engine.activate('default'); engine.model.train()
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((),device='cuda')
        for sample in local:
            lp, _ = engine.forward(sample,values=False)
            loss = -lp.mean()/len(batch)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite SFT loss')
            loss.backward(); total += loss.detach()
        reduce_gradients(engine.parameters)
        norm = torch.nn.utils.clip_grad_norm_(engine.parameters,1.,error_if_nonfinite=True)
        optimizer.step(); optimizer.zero_grad(set_to_none=True)
        dist.all_reduce(total)
        state['sft_cursor'] += len(batch)
        checkpoint = checkpoints.save(run,engine,optimizer,state,signature,group)
        if not state['resume_check_passed']:
            before = digest(engine.parameters)
            state, saved_hash = checkpoints.restore(checkpoint,engine,optimizer,signature,rank,world)
            if assert_synced(engine.parameters,group) != before or before != saved_hash:
                raise RuntimeError('Distributed checkpoint reload check failed')
            state['resume_check_passed'] = True
            root_call(lambda: atomic_json(run/'resume_check.json',{'passed':True,'checkpoint':str(checkpoint)}),group)
        if rank == 0:
            print(f"SFT {state['sft_cursor']}/{len(samples)} loss={total.item():.4f} norm={norm.item():.3f}",flush=True)
    if state['phase']=='sft':
        # Freeze the newly trained 3B SFT policy as PPO's reference.
        set_peft_model_state_dict(engine.model,get_peft_model_state_dict(engine.model,adapter_name='default'),adapter_name='reference')
        engine.activate('default'); engine.reference_hash = engine.reference_digest()
        root_call(lambda: engine.model.save_pretrained(run/'sft_adapter',selected_adapters=['default'],safe_serialization=True),group)
        optimizer = torch.optim.AdamW(engine.parameters,lr=config['ppo_lr'],weight_decay=0.,foreach=False)
        state['phase']='baseline'
        checkpoints.save(run,engine,optimizer,state,signature,group)
    # Only root creates the CPU retrieval service; failures are broadcast.
    service = None
    def initialize_service():
        nonlocal service
        service = Retriever(config)
        return True
    root_call(initialize_service,group)
    prompts = Prompts(config['pilot'])
    if state['phase']=='baseline':
        result = evaluate(engine,prompts,tuning,config,service,group,run,'sft',args.deadline-300)
        if not result['complete']:
            root_call(lambda: atomic_json(run/'summary.json',{'status':'Baseline evaluation incomplete; resume required','state':state}),group)
            dist.destroy_process_group(); return
        state['phase']='ppo'
        checkpoints.save(run,engine,optimizer,state,signature,group)
    last_duration = 600.
    while state['phase']=='ppo' and state['ppo_cursor'] < len(train):
        if stop_before(training_end,group,max(300,last_duration*1.5)):
            break
        start = time.perf_counter()
        batch = train[state['ppo_cursor']:state['ppo_cursor']+config['questions_per_update']]
        assigned = gather([q['id'] for q in batch[rank::world]],group)
        flat = [q for ids in assigned for q in ids]
        if len(flat) != len(set(flat)) or set(flat) != {q['id'] for q in batch}:
            raise RuntimeError('Distributed question partition is not disjoint/complete')
        trajectories, records, retrieval = rollout(engine,prompts,batch[rank::world],config,service,group)
        drift = max((float((t['old_logp']-t['ref_logp']).abs().max()) for t in trajectories),default=0.)
        if state['ppo_updates']==0 and max(gather(drift,group)) > .15:
            raise RuntimeError('Initial policy/reference mismatch')
        epochs = ppo_update(engine,optimizer,trajectories,config,group)
        if engine.reference_digest()!=engine.reference_hash:
            raise RuntimeError('Frozen reference changed')
        rows = [r for chunk in gather(records,group) for r in chunk]
        state['ppo_updates'] += 1; state['ppo_cursor'] += len(batch)
        elapsed = max(gather(time.perf_counter()-start,group))
        metric = {'step':state['ppo_updates'],'questions_seen':state['ppo_cursor'],'batch_questions':len(rows),
            'training_EM_percent':100*float(np.mean([r['em'] for r in rows])),
            'training_F1_percent':100*float(np.mean([r['f1'] for r in rows])),
            'elapsed_seconds_excluding_checkpoint':elapsed,'retrieval':retrieval,'epochs':epochs,
            'reference_unchanged':True,'all_ranks_synchronized':True,
            'assigned_question_ids_by_rank':assigned,
            'max_peak_allocated_gib':max(gather(torch.cuda.max_memory_allocated()/2**30,group))}
        root_call(lambda: atomic_json(run/'updates'/f"update_{state['ppo_updates']:06d}.json",{'metrics':metric,'rollouts':rows}),group)
        checkpoints.save(run,engine,optimizer,state,signature,group)
        last_duration = max(gather(time.perf_counter()-start,group))
        if rank==0:
            print('UPDATE SUMMARY\n'+json.dumps(metric,indent=2),flush=True)
        del trajectories, records, rows
    # Do not mark PPO phase finished: a later allocation can extend the same one-pass run.
    # Evaluation is checkpoint-specific, avoiding stale predictions when resuming training.
    eval_name = f"ppo_step_{state['ppo_updates']:06d}"
    result = evaluate(engine,prompts,tuning,config,service,group,run,eval_name,args.deadline-300)
    def final_report():
        atomic_json(run/'ppo_predictions.json',load(run/f'{eval_name}_predictions.json') if (run/f'{eval_name}_predictions.json').exists() else [])
        summary={'status':'TIME_BUDGET_OR_ONE_PASS_COMPLETE','state':state,'evaluation':result,
            'latest_checkpoint':str(checkpoints.latest(run)),'paired_comparison':paired(run),
            'scope':'Shared-policy multi-role PPO adaptation, not exact MAPPO reproduction'}
        atomic_json(run/'summary.json',summary)
        print('FINAL SUMMARY\n'+json.dumps(summary,indent=2),flush=True)
    root_call(final_report,group)
    dist.destroy_process_group()


if __name__=='__main__':
    main()
