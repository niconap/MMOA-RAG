#!/usr/bin/env python3
"""Laptop shared-policy multi-role PPO adaptation. Default: three real updates.
Not an exact reproduction of the authors' MAPPO configuration. See README.md.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig, BitsAndBytesConfig
from peft import PeftModel

from core import (Prompts, atomic_json, gae, load, merge_docs, parse_queries,
                  ppo_loss, score, sha, training_questions)
from engine import Engine
from persistence import (latest_checkpoint, read_state, restore_rng, rng_state,
                         save_checkpoint, save_torch)
from retrieval import Retriever
from vendor.author_rewards import AuthorRewards
from vendor.selector_parsing import parse_selection


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--updates', type=int, default=3, help='Total completed rollout batches, including resumed batches')
    p.add_argument('--questions-per-update', type=int, default=4)
    p.add_argument('--ppo-epochs', type=int, default=2)
    p.add_argument('--max-new-tokens', type=int, default=64)
    p.add_argument('--max-context', type=int, default=2304)
    p.add_argument('--logit-chunk', type=int, default=16)
    p.add_argument('--learning-rate', type=float, default=1e-5)
    p.add_argument('--kl-coef', type=float, default=.05)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--resume', type=Path, help='Existing run directory; reuse saved configuration automatically')
    p.add_argument('--model', default='models/Meta-Llama-3-8B-Instruct')
    p.add_argument('--adapter', default='outputs/hotpotqa_sft2000_offload_20261111_123816_427661/final_adapter')
    p.add_argument('--questions', default='data/hotpotqa/sft_2000/questions.json')
    p.add_argument('--train-split', default='data/hotpotqa/train.json')
    p.add_argument('--tuning-split', default='data/hotpotqa/tuning.json')
    p.add_argument('--eval-split', default='data/hotpotqa/eval.json')
    p.add_argument('--pilot', default='data/hotpotqa/pilot')
    p.add_argument('--index-dir', default='data/wikipedia/contriever_shards')
    p.add_argument('--db', default='data/wikipedia/passages.sqlite')
    p.add_argument('--retriever-model', default='facebook/contriever')
    args = p.parse_args()
    if args.updates < 1:
        p.error('--updates must be positive')
    return args


def fingerprint(config):
    files = [Path(config[k]) for k in ['questions', 'train_split', 'tuning_split', 'eval_split']]
    files += [Path(config['pilot']) / n for n in ['sft_train.json', 'sft_audit.json', 'questions.json']]
    files += [Path(config['index_dir']) / 'manifest.json', Path(config['model']) / 'config.json']
    files += sorted(Path(config['adapter']).glob('adapter_model.*'))
    files += [Path(config['adapter']) / 'adapter_config.json']
    files += sorted(Path(__file__).parent.rglob('*.py'))
    # Full small-file hashes, and size+mtime for immutable large model/corpus files.
    small = {str(p.resolve()): sha(p) for p in files}
    big = [Path(config['db'])] + sorted(Path(config['model']).glob('*.safetensors'))
    large = {str(p.resolve()): [p.stat().st_size, p.stat().st_mtime_ns] for p in big}
    versions = {name: importlib.metadata.version(name) for name in
                ['torch', 'transformers', 'peft', 'accelerate', 'bitsandbytes', 'numpy', 'faiss-cpu']}
    retriever_config = AutoConfig.from_pretrained(config['retriever_model'], local_files_only=True)
    payload = {'config': config, 'small_files_sha256': small, 'large_files_stat': large, 'versions': versions,
               'retriever_config': retriever_config.to_dict(),
               'retriever_commit': getattr(retriever_config, '_commit_hash', None)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(), payload


def make_engine(config, checkpoint):
    base = AutoModelForCausalLM.from_pretrained(config['model'], local_files_only=True,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16),
        torch_dtype=torch.bfloat16, device_map={'': 0}, low_cpu_mem_usage=True, attn_implementation='sdpa')
    base.config.use_cache = False
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    for module in base.modules():
        if module.__class__.__name__ == 'LlamaRMSNorm':
            module.to(dtype=torch.float32)
    policy_path = checkpoint / 'adapter' if checkpoint else Path(config['adapter'])
    model = PeftModel.from_pretrained(base, policy_path, adapter_name='default', is_trainable=True)
    model.load_adapter(config['adapter'], adapter_name='reference', is_trainable=False)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    tokenizer = AutoTokenizer.from_pretrained(config['model'], local_files_only=True)
    engine = Engine(model, tokenizer, chunk=config['logit_chunk'])
    model.print_trainable_parameters()
    return engine


def collect(engine, prompts, retriever, questions, config, run, step):
    rules = AuthorRewards()
    trajectories, records, query_requests = [], [], []
    for q in questions:
        qr = engine.generate(prompts.messages('rewriter', q['question']), 'rewriter',
                             config['max_new_tokens'], config['max_context'])
        used, raw = parse_queries(qr['text'], q['question'])
        query_requests.extend(used)
        records.append({**q, 'rewriter_output': qr['text'], 'raw_subqueries': raw,
                        'used_subqueries': used, 'qr_trajectory': qr})
        print(f"Rewriter {q['id']}: {len(used)} retrieval queries", flush=True)
    # A CPU subprocess avoids concurrent Contriever VRAM consumption.
    results = retriever.search(query_requests, step)
    for rec in records:
        question = rec['question']
        docs = merge_docs(rec['used_subqueries'], results)
        sel = engine.generate(prompts.messages('selector', question, docs), 'selector',
                              config['max_new_tokens'], config['max_context'])
        selected, parse_status = parse_selection(sel['text'], len(docs))
        gen = engine.generate(prompts.messages('generator', question, [docs[i] for i in selected]),
                              'generator', config['max_new_tokens'], config['max_context'])
        # Author loop strips asterisks before computing reward and length penalty.
        reward_answer = gen['text'].replace('*', '')
        base_reward = float(rules.get_rewards([reward_answer], [rec['answer']], 'f1')[0, 0])
        penalties = {
            'rewriter': float(rules.get_qr_punish([reward_answer], [rec['used_subqueries']])[0, 0]),
            'selector': float(rules.get_selector_duplicate_reward(sel['text'], 10)),
            'generator': float(rules.get_generator_punish([reward_answer])[0, 0]),
        }
        prediction, em, f1 = score(gen['text'], rec['answer'])
        trio = [rec.pop('qr_trajectory'), sel, gen]
        for t in trio:
            t.update({'question_id': rec['id'], 'terminal_reward': base_reward + penalties[t['role']]})
            old_lp, old_value, ref_lp = engine.capture(t)
            # Token-level sampled KL is relative to the FROZEN SFT adapter.
            token_rewards = -config['kl_coef'] * (old_lp - ref_lp)
            token_rewards[-1] += t['terminal_reward']
            advantages, returns = gae(old_value, token_rewards)
            t.update({'old_logp': old_lp, 'old_values': old_value, 'ref_logp': ref_lp,
                      'advantages': advantages, 'returns': returns})
            trajectories.append(t)
        rec.update({'top_k_docs': docs, 'selector_output': sel['text'], 'selected_indices': selected,
                    'selector_parse_status': parse_status, 'raw_answer': gen['text'], 'prediction': prediction,
                    'em': em, 'f1': f1, 'author_f1_reward': base_reward, 'penalties': penalties,
                    'cap_hits': {t['role']: t['cap_hit'] for t in trio},
                    'token_lengths': {t['role']: len(t['prompt']) + len(t['response']) for t in trio}})
        print(f"Rollout {rec['id']}: F1={f1:.3f}, author reward={base_reward:.3f}, selected={len(selected)}, caps={rec['cap_hits']}", flush=True)
        gc.collect(); torch.cuda.empty_cache()
    # First batch: old and reference must both be the starting SFT policy.
    drift = max(float((t['old_logp'] - t['ref_logp']).abs().max()) for t in trajectories)
    if step == 1 and drift > .15:
        raise RuntimeError(f'Initial SFT policy/reference mismatch: {drift}')
    return trajectories, records, drift


def update(engine, optimizer, trajectories, config):
    combined = torch.cat([t['advantages'] for t in trajectories])
    mean, std = combined.mean(), combined.std(unbiased=False).clamp_min(1e-8)
    engine.activate('default')
    engine.model.train()
    engine.value.train()
    logs = []
    for epoch in range(config['ppo_epochs']):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        policy_total = value_total = kl_total = 0.
        # Stable ordering permits pending-batch replay after interruptions.
        for t in trajectories:
            lp, value = engine.forward(t)
            old_lp, old_value = t['old_logp'].cuda(), t['old_values'].cuda()
            advantage = ((t['advantages'] - mean) / std).cuda()
            returns = t['returns'].cuda()
            pg, vf, approx_kl = ppo_loss(lp, old_lp, value, old_value, advantage, returns)
            loss = (pg + .1 * vf) / len(trajectories)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite PPO loss; no checkpoint committed')
            loss.backward()
            policy_total += float(pg.detach()) / len(trajectories)
            value_total += float(vf.detach()) / len(trajectories)
            kl_total += float(approx_kl.detach()) / len(trajectories)
            del lp, value, old_lp, old_value, advantage, returns, pg, vf, approx_kl, loss
            gc.collect(); torch.cuda.empty_cache()
        # Guard against an excessive change relative to the rollout policy.
        # This is a laptop-adaptation safeguard, not the authors' adaptive KL rule.
        if kl_total > .05:
            optimizer.zero_grad(set_to_none=True)
            logs.append({'epoch': epoch + 1, 'skipped': 'rollout-policy approximate KL > .05', 'approx_kl': kl_total})
            break
        norm = torch.nn.utils.clip_grad_norm_(engine.parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        item = {'epoch': epoch + 1, 'policy_loss': policy_total, 'value_loss': value_total,
                'approx_kl': kl_total, 'gradient_norm': float(norm),
                'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30}
        logs.append(item)
        print(f"PPO epoch {epoch + 1}: actor loss={policy_total:.4f}, value loss={value_total:.4f}, peak={item['peak_allocated_gib']:.2f} GiB", flush=True)
    return logs


def main():
    args = arguments()
    target = args.updates
    if args.resume:
        run = args.resume.resolve()
        config = load(run / 'config.json')
        print('Resuming with saved configuration; only --updates changes the target.', flush=True)
    else:
        config = {k: v for k, v in vars(args).items() if k not in {'updates', 'resume'}}
        for k in ['model', 'adapter', 'questions', 'train_split', 'tuning_split', 'eval_split', 'pilot', 'index_dir', 'db']:
            config[k] = str(Path(config[k]).resolve())
        if Path(config['retriever_model']).is_dir():
            config['retriever_model'] = str(Path(config['retriever_model']).resolve())
        if any(config[k] < 1 for k in ['questions_per_update', 'ppo_epochs', 'max_new_tokens', 'max_context', 'logit_chunk', 'threads']):
            raise ValueError('Count parameters must be positive')
        if config['learning_rate'] <= 0 or config['kl_coef'] < 0:
            raise ValueError('Invalid learning rate or KL coefficient')
        run = Path('outputs') / ('hotpotqa_llama32_1b_mappo_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        run = run.resolve()
        run.mkdir(parents=True, exist_ok=False)
        atomic_json(run / 'config.json', config)
    print('Run directory:', run, flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required; use test_local.py for CPU tests')
    signature, identity = fingerprint(config)
    if args.resume:
        if load(run / 'identity.json')['signature'] != signature:
            raise ValueError('Code, data, environment, model or configuration changed; resume refused')
    else:
        atomic_json(run / 'identity.json', {'signature': signature, **identity})
    questions = training_questions(config['questions'], config['train_split'],
                                   [config['tuning_split'], config['eval_split']], config['seed'])
    if target * config['questions_per_update'] > len(questions):
        raise ValueError('Target exceeds one pass over the selected training questions')
    checkpoint = latest_checkpoint(run)
    state = read_state(checkpoint) if checkpoint else None
    if state and state['signature'] != signature:
        raise ValueError('Checkpoint/config signature mismatch')
    step, cursor = (state['step'], state['cursor']) if state else (0, 0)
    if state and cursor != step * config['questions_per_update']:
        raise ValueError('Checkpoint sampler cursor mismatch')
    if step >= target:
        print(f'Already completed {step} updates. Latest adapter: {checkpoint / "adapter"}')
        return
    random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
    torch.cuda.manual_seed_all(config['seed'])
    engine = make_engine(config, checkpoint)
    optimizer = torch.optim.AdamW(engine.parameters, lr=config['learning_rate'], weight_decay=0., foreach=False)
    if state:
        engine.value.load_state_dict(state['value_head'])
        optimizer.load_state_dict(state['optimizer'])
        if engine.reference_hash != state['reference_hash']:
            raise ValueError('Frozen reference differs from checkpoint reference')
        restore_rng(state['rng'])
        del state
    else:
        # Preallocate optimizer moments without modifying the starting policy.
        for group in optimizer.param_groups:
            group['lr'] = 0.
        for p in engine.parameters:
            p.grad = torch.zeros_like(p)
        optimizer.step(); optimizer.zero_grad(set_to_none=True)
        for s in optimizer.state.values():
            s['step'].zero_()
        for group in optimizer.param_groups:
            group['lr'] = config['learning_rate']
        checkpoint = save_checkpoint(run, engine, optimizer, 0, 0, signature, {})
    prompts = Prompts(config['pilot'])
    retriever = Retriever(run, config['index_dir'], config['db'], config['retriever_model'], config['threads'])
    (run / 'updates').mkdir(exist_ok=True)
    pending_path = run / 'pending_rollout.pt'
    try:
        while step < target:
            start = time.perf_counter()
            expected_ids = [q['id'] for q in questions[cursor:cursor + config['questions_per_update']]]
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            if pending_path.exists():
                pending = torch.load(pending_path, map_location='cpu', weights_only=False)
                if pending['base_step'] < step:
                    pending_path.unlink(); pending = None
                elif pending['base_step'] != step or pending['signature'] != signature:
                    raise ValueError('Pending rollout belongs to a different training state')
            else:
                pending = None
            if pending is None:
                trajectories, records, drift = collect(engine, prompts, retriever,
                    questions[cursor:cursor + config['questions_per_update']], config, run, step + 1)
                pending = {'signature': signature, 'base_step': step, 'question_ids': expected_ids,
                           'trajectories': trajectories, 'records': records, 'rng': rng_state(),
                           'policy_reference_max_logprob_difference': drift,
                           'rollout_peak_gib': torch.cuda.max_memory_allocated() / 2**30}
                save_torch(pending_path, pending)
            else:
                print('Reusing saved on-policy rollout from the last completed checkpoint.', flush=True)
            if pending['question_ids'] != expected_ids:
                raise ValueError('Pending rollout sampler IDs mismatch')
            restore_rng(pending['rng'])
            trajectories, records = pending['trajectories'], pending['records']
            before = [p.detach().cpu().clone() for p in engine.actor]
            epochs = update(engine, optimizer, trajectories, config)
            change = sum(float((p.detach().float().cpu() - old.float()).square().sum())
                         for p, old in zip(engine.actor, before)) ** .5
            if engine.reference_digest() != engine.reference_hash:
                raise RuntimeError('Frozen reference adapter was modified')
            step += 1; cursor += len(records)
            metric = {'step': step, 'questions_seen': cursor, 'batch_questions': len(records),
                      'training_EM_percent': float(100 * np.mean([r['em'] for r in records])),
                      'training_F1_percent': float(100 * np.mean([r['f1'] for r in records])),
                      'mean_author_f1_reward': float(np.mean([r['author_f1_reward'] for r in records])),
                      'no_valid_selection': sum(r['selector_parse_status'] != 'ok' for r in records),
                      'cap_hits': {role: sum(r['cap_hits'][role] for r in records) for role in ['rewriter', 'selector', 'generator']},
                      'rollout_peak_gib': pending['rollout_peak_gib'],
                      'policy_reference_max_logprob_difference': pending['policy_reference_max_logprob_difference'],
                      'mean_sampled_reference_kl': float(torch.cat([t['old_logp'] - t['ref_logp'] for t in trajectories]).mean()),
                      'actor_parameter_change_l2': change, 'reference_unchanged': True,
                      'epochs': epochs, 'elapsed_seconds': time.perf_counter() - start}
            atomic_json(run / 'updates' / f'update_{step:06d}.json', {'metrics': metric, 'rollouts': records})
            checkpoint = save_checkpoint(run, engine, optimizer, step, cursor, signature, metric)
            pending_path.unlink()
            print('UPDATE SUMMARY\n' + json.dumps(metric, indent=2), flush=True)
            print('Saved checkpoint:', checkpoint, flush=True)
            del pending, trajectories, records, before
            gc.collect(); torch.cuda.empty_cache()
        original_files = [Path(config['adapter']) / 'adapter_config.json'] + sorted(Path(config['adapter']).glob('adapter_model.*'))
        unchanged = all(sha(p) == identity['small_files_sha256'][str(p.resolve())] for p in original_files)
        if not unchanged:
            raise RuntimeError('Original SFT files changed externally during this run')
        summary = {'status': 'FINISHED', 'completed_updates': step, 'questions_seen': cursor,
                   'latest_adapter': str(checkpoint / 'adapter'), 'run_directory': str(run),
                   'original_sft_files_unchanged': unchanged,
                   'scope': 'Laptop shared-policy multi-role PPO adaptation; not exact paper reproduction'}
        atomic_json(run / 'summary.json', summary)
        print('FINAL SUMMARY\n' + json.dumps(summary, indent=2), flush=True)
    except BaseException as exc:
        atomic_json(run / 'failure.json', {'error': f'{type(exc).__name__}: {exc}',
                    'last_committed_checkpoint': str(latest_checkpoint(run)),
                    'resume_command': f'python training/local/mappo_8b/train.py --resume {run} --updates {target}'})
        print(f'Interrupted/failed. Original SFT is untouched; resume from completed checkpoint in {run}', flush=True)
        raise


if __name__ == '__main__':
    main()
