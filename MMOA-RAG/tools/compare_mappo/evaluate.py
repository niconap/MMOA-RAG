#!/usr/bin/env python3
"""Paired, resumable SFT-versus-PPO evaluation on the fixed 200 tuning questions.
Independent of the training package: do not place this inside tools/local_mappo.
"""
import argparse
import gc
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from core import Prompts, atomic_json, canonical, load, merge_docs, parse_queries, score, sha
from retrieval import Retriever
from metrics import paired, summarize
from vendor.selector_parsing import parse_selection

SFT_RUN = 'outputs/hotpotqa_sft2000_offload_20261111_123816_427661'
RL_RUN = 'outputs/hotpotqa_local_mappo_20261113_111509_409177'






class Generator:
    def __init__(self, config):
        self.tokenizer = AutoTokenizer.from_pretrained(config['model'], local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(config['model'], local_files_only=True,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16),
            torch_dtype=torch.bfloat16, device_map={'': 0}, low_cpu_mem_usage=True,
            attn_implementation='sdpa')
        self.model = PeftModel.from_pretrained(base, config['sft_adapter'], adapter_name='sft', is_trainable=False)
        self.model.load_adapter(config['ppo_adapter'], adapter_name='ppo', is_trainable=False)
        self.model.requires_grad_(False)
        self.model.eval()
        self.core = self.model.get_base_model()
        self.stop = {self.tokenizer.eos_token_id}
        if '<|eot_id|>' in self.tokenizer.get_vocab():
            self.stop.add(self.tokenizer.convert_tokens_to_ids('<|eot_id|>'))
        self.stop.discard(None)

    @torch.inference_mode()
    def generate(self, messages, variant, limit):
        self.model.set_adapter(variant)
        self.model.requires_grad_(False)
        self.model.eval()
        ids = self.tokenizer.apply_chat_template(messages, tokenize=True,
            add_generation_prompt=True, return_tensors='pt').to('cuda')
        prompt_tokens = ids.shape[1]
        if prompt_tokens + limit > self.core.config.max_position_embeddings:
            raise RuntimeError('Prompt plus response budget exceeds context; no truncation performed')
        response, past, total, stopped = [], None, prompt_tokens, False
        for _ in range(limit):
            output = self.core.model(input_ids=ids,
                attention_mask=torch.ones((1, total), device='cuda', dtype=torch.long),
                past_key_values=past, use_cache=True, return_dict=True)
            logits = self.core.lm_head(output.last_hidden_state[:, -1, :].to(self.core.lm_head.weight.dtype))
            token = logits.argmax(dim=-1).item()
            past = output.past_key_values
            del output, logits
            if token in self.stop:
                stopped = True
                break
            response.append(token)
            ids = torch.tensor([[token]], device='cuda', dtype=torch.long)
            total += 1
        del ids, past
        return {'text': self.tokenizer.decode(response, skip_special_tokens=True).strip(),
                'cap_hit': not stopped, 'prompt_tokens': prompt_tokens, 'response_tokens': len(response)}


def cached(path, signature, qid, variant):
    if not path.exists():
        return None
    row = load(path)
    if row.get('signature') != signature or str(row['id']) != str(qid) or row['variant'] != variant:
        raise ValueError(f'Cached record identity mismatch: {path}')
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='models/Meta-Llama-3-8B-Instruct')
    p.add_argument('--sft-adapter', default=SFT_RUN + '/final_adapter')
    p.add_argument('--ppo-adapter', default=RL_RUN + '/checkpoint_000025/adapter')
    p.add_argument('--questions', default=SFT_RUN + '/tuning_200/questions.json')
    p.add_argument('--pilot', default='data/hotpotqa/pilot')
    p.add_argument('--tuning-split', default='data/hotpotqa/tuning.json')
    p.add_argument('--training-questions', default='data/hotpotqa/sft_2000/questions.json')
    p.add_argument('--index-dir', default='data/wikipedia/contriever_shards')
    p.add_argument('--db', default='data/wikipedia/passages.sqlite')
    p.add_argument('--retriever-model', default='facebook/contriever')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--output', type=Path)
    p.add_argument('--include-fixed-docs', action='store_true', help='Also compare both generators with identical original-query top-10 passages')
    p.add_argument('--original-candidates', default=SFT_RUN + '/tuning_200/merged_candidates.jsonl')
    args = p.parse_args()
    if args.threads < 1:
        p.error('--threads must be positive')
    config = vars(args).copy()
    config.pop('output')
    for k in ['model', 'sft_adapter', 'ppo_adapter', 'questions', 'pilot', 'tuning_split',
              'training_questions', 'index_dir', 'db', 'original_candidates']:
        config[k] = str(Path(config[k]).resolve())
    sft_adapter, ppo_adapter = Path(config['sft_adapter']), Path(config['ppo_adapter'])
    for adapter in [sft_adapter, ppo_adapter]:
        if not (adapter / 'adapter_config.json').is_file() or not list(adapter.glob('adapter_model.*')):
            raise FileNotFoundError(f'Adapter not ready: {adapter}. Wait for the training checkpoint to finish.')
    marker = ppo_adapter.parent / 'complete.json'
    if not marker.is_file():
        raise ValueError('PPO adapter must be in a completed local_mappo checkpoint')
    for name, expected in load(marker)['files'].items():
        if name.startswith('adapter/') and sha(ppo_adapter.parent / name) != expected:
            raise ValueError('PPO adapter checkpoint checksum mismatch')
    # Verify evaluation uses the same initial SFT weights as this training run.
    training_identity_path = ppo_adapter.parent.parent / 'identity.json'
    if training_identity_path.is_file():
        training_identity = load(training_identity_path)
        original = Path(training_identity['config']['adapter'])
        for weight in sft_adapter.glob('adapter_model.*'):
            expected = training_identity['small_files_sha256'].get(str((original / weight.name).resolve()))
            if expected is None or sha(weight) != expected:
                raise ValueError('SFT baseline weights differ from this PPO run’s starting adapter')

    questions = load(config['questions'])
    if len(questions) != 200 or len({str(q['id']) for q in questions}) != 200:
        raise ValueError('Expected the fixed 200 distinct tuning questions')
    tuning = {str(q['id']): q for q in load(config['tuning_split'])}
    training = load(config['training_questions'])
    train_ids = {str(q.get('original_id', q.get('id'))) for q in training}
    train_text = {canonical(q['question']) for q in training}
    for q in questions:
        gold = tuning.get(str(q['id']))
        if gold is None or q['question'] != gold['question'] or q['answer'] != gold['answer']:
            raise ValueError(f'Tuning membership/reference mismatch: {q["id"]}')
        if str(q['id']) in train_ids or canonical(q['question']) in train_text:
            raise ValueError('Training/evaluation overlap detected')

    original = {}
    if args.include_fixed_docs:
        for line in Path(config['original_candidates']).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row['variant'] == 'original':
                    if str(row['id']) in original:
                        raise ValueError('Duplicate original-query candidate set')
                    original[str(row['id'])] = row
        for q in questions:
            r = original[str(q['id'])]
            if r['question'] != q['question'] or r['answer'] != q['answer'] or len(r['top_k_docs']) != 10:
                raise ValueError('Original-query evidence mismatch')

    files = [Path(config[k]) for k in ['questions', 'tuning_split', 'training_questions']]
    files += [Path(config['pilot']) / n for n in ['sft_train.json', 'sft_audit.json', 'questions.json']]
    files += [Path(config['index_dir']) / 'manifest.json', Path(config['model']) / 'config.json']
    for adapter in [sft_adapter, ppo_adapter]:
        files += list(adapter.glob('adapter_model.*')) + [adapter / 'adapter_config.json']
    files += sorted(Path(__file__).parent.rglob('*.py'))
    if args.include_fixed_docs:
        files += [Path(config['original_candidates'])]
    file_hashes = {str(path): sha(path) for path in files}
    retrieval_config = AutoConfig.from_pretrained(config['retriever_model'], local_files_only=True)
    identity = {'config': config, 'hashes': file_hashes,
                'retriever_commit': getattr(retrieval_config, '_commit_hash', None),
                'protocol': {'rewriter_tokens': 256, 'selector_tokens': 512, 'generator_tokens': 128,
                             'decoding': 'greedy', 'query_limit': 4, 'retain_duplicate_slots': True,
                             'selector': 'corrected standalone-list parser', 'missing_selection': 'question-only generation'}}
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    output = args.output or (ppo_adapter.parent.parent / (
        'comparison_' + ppo_adapter.parent.name + ('_full_and_fixed' if args.include_fixed_docs else '_full')))
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'identity.json').exists():
        if load(output / 'identity.json')['signature'] != signature:
            raise ValueError('Comparison configuration changed. Use a different --output directory.')
    else:
        atomic_json(output / 'identity.json', {'signature': signature, **identity})
    print('Comparison directory:', output, flush=True)
    print('SFT:', sft_adapter, '\nPPO:', ppo_adapter, flush=True)
    print('Protocol: 200 fixed tuning questions; greedy; four subqueries for BOTH checkpoints.', flush=True)
    prompts = Prompts(config['pilot'])
    generator = None
    def generate(messages, variant, limit):
        nonlocal generator
        if generator is None:
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA is needed for unfinished inference stages')
            generator = Generator(config)
        result = generator.generate(messages, variant, limit)
        gc.collect(); torch.cuda.empty_cache()
        return result

    rewrites = {}
    for i, q in enumerate(questions):
        for variant in ['sft', 'ppo']:
            path = output / 'rewrites' / f'{i:03d}_{variant}.json'
            row = cached(path, signature, q['id'], variant)
            if row is None:
                generated = generate(prompts.messages('rewriter', q['question']), variant, 256)
                queries, raw_queries = parse_queries(generated['text'], q['question'])
                row = {'signature': signature, 'id': q['id'], 'variant': variant,
                       'question': q['question'], 'raw_queries': raw_queries, 'queries': queries, **generated}
                atomic_json(path, row)
                print(f'Rewrite {i+1}/200 {variant}: {len(queries)} queries; capped={generated["cap_hit"]}', flush=True)
            rewrites[(str(q['id']), variant)] = row

    retriever = Retriever(output, config['index_dir'], config['db'], config['retriever_model'], config['threads'])
    queries = [query for r in rewrites.values() for query in r['queries']]
    retrieved = retriever.search(queries, step=1)
    records = []
    modes = ['full', 'fixed_docs'] if args.include_fixed_docs else ['full']
    for i, q in enumerate(questions):
        for variant in ['sft', 'ppo']:
            rewrite = rewrites[(str(q['id']), variant)]
            for mode in modes:
                path = output / 'predictions' / f'{i:03d}_{variant}_{mode}.json'
                result = cached(path, signature, q['id'], variant)
                if result is None:
                    if mode == 'full':
                        docs = merge_docs(rewrite['queries'], retrieved)
                        selection_path = output / 'selections' / f'{i:03d}_{variant}.json'
                        selection = cached(selection_path, signature, q['id'], variant)
                        if selection is None:
                            generated = generate(prompts.messages('selector', q['question'], docs), variant, 512)
                            selected, status = parse_selection(generated['text'], 10)
                            selection = {'signature': signature, 'id': q['id'], 'variant': variant,
                                         'selected': selected, 'status': status, **generated}
                            atomic_json(selection_path, selection)
                        selected = selection['selected']
                    else:
                        docs = original[str(q['id'])]['top_k_docs']
                        selected = list(range(10))
                    answer = generate(prompts.messages('generator', q['question'], [docs[j] for j in selected]), variant, 128)
                    prediction, em, f1 = score(answer['text'], q['answer'])
                    result = {'signature': signature, 'id': q['id'], 'variant': variant, 'mode': mode,
                              'question': q['question'], 'reference': q['answer'],
                              'candidate_doc_ids': [d['doc_id'] for d in docs], 'selected_indices': selected,
                              'raw_answer': answer['text'], 'prediction': prediction, 'em': em, 'f1': f1,
                              'generator_cap_hit': answer['cap_hit'], 'generator_prompt_tokens': answer['prompt_tokens']}
                    if mode == 'full':
                        result.update({'queries': rewrite['queries'], 'rewriter_output': rewrite['text'],
                            'rewriter_cap_hit': rewrite['cap_hit'], 'selector_output': selection['text'],
                            'selector_parse_status': selection['status'], 'selector_cap_hit': selection['cap_hit'],
                            'selector_strict_format': bool(re.fullmatch(r'Document\d+(?:\s*,\s*Document\d+)*', selection['text'].strip(), flags=re.I))})
                    atomic_json(path, result)
                records.append(result)
                print(f'Answers {len(records)}/{200*2*len(modes)} | {variant}/{mode} | EM={result["em"]:.0f} F1={result["f1"]:.3f}', flush=True)
    report = summarize(records, args.include_fixed_docs)
    # Confirm that the evaluated checkpoint weights were not changed concurrently.
    for adapter in [sft_adapter, ppo_adapter]:
        for path in list(adapter.glob('adapter_model.*')) + [adapter / 'adapter_config.json']:
            if sha(path) != file_hashes[str(path)]:
                raise RuntimeError('Adapter changed during evaluation; results cannot be accepted')
    report['output_directory'] = str(output)
    report['ppo_adapter'] = str(ppo_adapter)
    report['sft_adapter'] = str(sft_adapter)
    atomic_json(output / 'summary.json', report)
    temporary = output / 'predictions.jsonl.tmp'
    with temporary.open('w', encoding='utf-8') as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    temporary.replace(output / 'predictions.jsonl')
    print('\nFINAL SUMMARY\n' + json.dumps(report, indent=2), flush=True)
    print('Predictions:', output / 'predictions.jsonl', flush=True)


if __name__ == '__main__':
    main()
