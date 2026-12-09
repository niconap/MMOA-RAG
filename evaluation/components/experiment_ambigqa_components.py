#!/usr/bin/env python3
"""Measure three one-component PPO swaps on the fixed AmbigQA evaluation split."""

import argparse
from collections import Counter
from contextlib import closing, nullcontext
import fcntl
from importlib.metadata import version
from pathlib import Path
import sqlite3
from time import monotonic

from evaluation.provenance import verify_recorded_file

from .experiment_rewriter import (
    CANDIDATE_SLOTS, COMPARISON_CODE, REWRITER_TOKENS, ROOT, VARIANTS,
    load_generator, load_questions, paired_metric, question_id, read_json, sha256, write_json,
)
from .experiment_selector import SELECTOR_TOKENS, digest, file_stat

DATA = ROOT / 'data/ambigqa'
PRIOR_RUN = ROOT / 'outputs/hotpotqa_rewriter_29861980/identity.json'
CONDITIONS = ('baseline', 'rewriter', 'selector', 'generator')
ANSWER_TOKENS = 128
BLOCK_SIZE = 32


def inputs(batch_size, prior_run=PRIOR_RUN):
    import pyarrow.parquet as pq

    source = read_json(prior_run)
    if source.pop('signature') != digest(source):
        raise ValueError('Previous run has an invalid identity signature')
    config = source['config']
    model, ppo = (Path(config[key]) for key in ('model', 'ppo_adapter'))
    if (model.resolve() != (ROOT / 'outputs/author_mmoa/ambigqa/sft_merged').resolve()
            or ppo.resolve() != (model.parent / 'ppo_full_resumable/checkpoint-74').resolve()
            or config['sft_adapter'] is not None or config['precision'] != 'bf16'
            or Path(config['training_questions']).resolve() != (DATA / 'train.json').resolve()):
        raise ValueError('Expected the author AmbigQA merged SFT model and PPO checkpoint-74')

    evaluation = (DATA / 'eval.json').resolve()
    tuning = (DATA / 'tuning.json').resolve()
    raw = (DATA.parent / 'raw/ambigqa/validation.parquet').resolve()
    questions = load_questions(evaluation, config['training_questions'])
    load_questions(evaluation, tuning)
    validation = {}
    for row in pq.read_table(raw, columns=['id', 'question', 'nq_answer']).to_pylist():
        validation[question_id(row)] = (row['question'], ', '.join(row['nq_answer']))
    rows = read_json(evaluation)
    if len(questions) != 2002 or questions.keys() != validation.keys():
        raise ValueError('Expected all 2,002 questions from AmbigQA validation')
    for row in rows:
        if (row['question'], row['answer']) != validation[question_id(row)] or not row['answer'].strip():
            raise ValueError(f'Raw validation question or answer mismatch: {question_id(row)}')

    # Match the models, prompts, and corpus previously used with this checkpoint.
    historical_hashes = {
        path: checksum for path, checksum in source['hashes'].items()
        if path not in (source['questions'], source['annotations'])
        and Path(path).name != 'experiment_rewriter.py'
    }
    for path, checksum in historical_hashes.items():
        verify_recorded_file(path, checksum)
    for path, stat in source['large_files'].items():
        if file_stat(Path(path)) != stat:
            raise ValueError(f'Previously verified large input has changed: {path}')
    db = Path(config['db'])
    with closing(sqlite3.connect(db.as_uri() + '?mode=ro', uri=True)) as connection:
        if not connection.execute('SELECT title, text FROM passages WHERE id = ?', ('1',)).fetchone():
            raise ValueError('Passage database failed its lookup check')

    paths = (evaluation, tuning, raw, prior_run.resolve(), Path(__file__).resolve(),
             ROOT / 'evaluation/components/experiment_rewriter.py', ROOT / 'evaluation/components/experiment_selector.py',
             COMPARISON_CODE / 'vendor/selector_parsing.py',
             COMPARISON_CODE / 'core.py', COMPARISON_CODE / 'evaluate.py',
             ROOT / 'retrieval/indexing/contriever_ivfpq.py')
    identity = {
        'dataset': 'ambigqa',
        'questions': str(evaluation),
        'question_count': len(rows),
        'config': config,
        'hashes': {**historical_hashes, **{str(path): sha256(path) for path in paths}},
        'large_files': source['large_files'],
        'protocol': {
            'conditions': {name: {role: 'ppo' if role == name else 'sft' for role in CONDITIONS[1:]}
                           for name in CONDITIONS},
            'decoding': 'greedy',
            'model_batch_size': batch_size,
            'question_block_size': BLOCK_SIZE,
            'token_limits': dict(rewriter=REWRITER_TOKENS, selector=SELECTOR_TOKENS, generator=ANSWER_TOKENS),
            'retrieval': 'GPU FP32 Contriever mean pooling, CPU IVF-PQ, ten candidate slots',
            'scoring': 'MMOA-RAG comma-joined NQ reference, normalized exact match and token F1',
            'bootstrap': {'samples': 10_000, 'seed': 42},
        },
        'dependencies': {name: version(name) for name in (
            'numpy', 'pyarrow', 'torch', 'transformers', 'peft', 'accelerate', 'faiss-cpu',
        )},
    }
    return rows, {**identity, 'signature': digest(identity)}


def generate_batch(model, prompts, variant, limit):
    import torch

    if len(prompts) == 1:
        return [model.generate(prompts[0], variant, limit)]

    encoded = [model.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
               for messages in prompts]
    width = max(map(len, encoded))
    if width + limit > model.core.config.max_position_embeddings:
        raise ValueError('Prompt plus response budget exceeds context')
    pad = model.tokenizer.eos_token_id
    rows = [[pad] * (width - len(ids)) + ids for ids in encoded]
    masks = [[0] * (width - len(ids)) + [1] * len(ids) for ids in encoded]
    responses = [[] for _ in rows]
    stopped = [False] * len(rows)
    model.model.set_adapter('ppo' if model.merged_sft else variant)
    adapter = model.model.disable_adapter() if model.merged_sft and variant == 'sft' else nullcontext()
    with torch.inference_mode(), adapter:
        ids = torch.tensor(rows, device='cuda')
        mask = torch.tensor(masks, device='cuda')
        past = None
        for _ in range(limit):
            positions = (mask.cumsum(-1) - 1).clamp_min(0)[:, -ids.shape[1]:]
            output = model.core.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                                      past_key_values=past, use_cache=True, return_dict=True)
            states = output.last_hidden_state[:, -1, :].to(model.core.lm_head.weight.dtype)
            next_tokens = model.core.lm_head(states).argmax(-1)
            past = output.past_key_values
            del output
            for index, token in enumerate(next_tokens.tolist()):
                if not stopped[index]:
                    stopped[index] = token in model.stop
                    if not stopped[index]:
                        responses[index].append(token)
            if all(stopped):
                break
            ids = next_tokens[:, None]
            mask = torch.cat((mask, torch.ones_like(ids)), dim=1)
    return [
        {'text': model.tokenizer.decode(tokens, skip_special_tokens=True).strip(),
         'cap_hit': not done, 'prompt_tokens': len(prompt), 'response_tokens': len(tokens)}
        for tokens, done, prompt in zip(responses, stopped, encoded)
    ]


def generate(model, prompts, requests, batch_size, verify):
    unique = {}
    for role, question, docs, variant, limit in requests:
        key = (role, variant, limit)
        unique.setdefault(key, {})[question, docs] = prompts.messages(
            role, question, [{'content': doc} for doc in docs])
    results = {}
    for (role, variant, limit), group in unique.items():
        items = list(group.items())
        for start in range(0, len(items), batch_size):
            batch = items[start:start + batch_size]
            messages = [message for _, message in batch]
            generated = generate_batch(model, messages, variant, limit)
            if verify and start == 0:
                for message, result in zip(messages[:2], generated[:2]):
                    if model.generate(message, variant, limit) != result:
                        raise ValueError(f'Batched decoding differs from scalar decoding for {role}/{variant}')
                print(f'Checked scalar and batched decoding for {role}/{variant}.', flush=True)
            for ((question, docs), _), result in zip(batch, generated):
                results[role, question, docs, variant, limit] = result
    return [results[request] for request in requests]


class Retrieval:
    def __init__(self, config, threads):
        import faiss
        from transformers import AutoModel, AutoTokenizer
        from retrieval.indexing.contriever_ivfpq import load_ivfpq

        faiss.omp_set_num_threads(threads)
        name = config['retriever_model']
        self.tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
        self.model = AutoModel.from_pretrained(name, local_files_only=True).cuda().eval()
        self.index, _ = load_ivfpq(Path(config['ivfpq_dir']), sha256(Path(config['index_dir']) / 'manifest.json'))
        self.nprobe = config['nprobe']
        self.cache = {}

    def search(self, queries):
        import torch
        from retrieval.indexing.contriever_ivfpq import search_ivfpq

        missing = [query for query in dict.fromkeys(queries) if query not in self.cache]
        with torch.inference_mode():
            for start in range(0, len(missing), 32):
                batch = missing[start:start + 32]
                tokens = self.tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors='pt')
                tokens = tokens.to('cuda')
                hidden = self.model(**tokens).last_hidden_state
                mask = tokens['attention_mask']
                vectors = hidden.masked_fill(~mask[..., None].bool(), 0.).sum(1) / mask.sum(1)[:, None]
                ids = search_ivfpq(self.index, vectors.float().cpu().numpy(), CANDIDATE_SLOTS, self.nprobe)
                self.cache.update({query: [{'doc_id': doc_id} for doc_id in row]
                                   for query, row in zip(batch, ids.tolist())})
        return self.cache


def evaluate_block(rows, model, prompts, retrieve, connection, batch_size, verify):
    from evaluation.paired.core import merge_docs, parse_queries, score
    from evaluation.paired.vendor.selector_parsing import parse_selection

    questions = [row['question'] for row in rows]

    def infer(role, contexts, limit):
        requests = [(role, questions[index], docs, variant, limit)
                    for (index, _), (docs, variant) in contexts.items()]
        outputs = generate(model, prompts, requests, batch_size, verify)
        return dict(zip(contexts, outputs, strict=True))

    indexes = range(len(rows))
    rewrites = infer('rewriter', {(index, variant): ((), variant)
                                 for index in indexes for variant in VARIANTS}, REWRITER_TOKENS)
    for (index, _), rewrite in rewrites.items():
        rewrite['queries'] = parse_queries(rewrite['text'], questions[index])[0]
    retrieved = retrieve.search(query for rewrite in rewrites.values() for query in rewrite['queries'])
    for rewrite in rewrites.values():
        rewrite['candidate_doc_ids'] = [doc['doc_id'] for doc in merge_docs(rewrite['queries'], retrieved)]

    passages = {}
    doc_ids = dict.fromkeys(doc_id for rewrite in rewrites.values()
                           for doc_id in rewrite['candidate_doc_ids'])
    for doc_id in doc_ids:
        doc = connection.execute('SELECT title, text FROM passages WHERE id = ?', (doc_id,)).fetchone()
        if not doc or not all(doc):
            raise ValueError(f'Unresolved passage in corpus: {doc_id}')
        passages[doc_id] = '\n'.join(doc)

    candidates = {
        (index, condition): rewrites[index, 'ppo' if condition == 'rewriter' else 'sft']['candidate_doc_ids']
        for index in indexes for condition in CONDITIONS if condition != 'generator'
    }
    selections = infer('selector', {
        key: (tuple(passages[doc_id] for doc_id in ids), 'ppo' if key[1] == 'selector' else 'sft')
        for key, ids in candidates.items()
    }, SELECTOR_TOKENS)
    for key, selection in selections.items():
        indices, status = parse_selection(selection['text'], CANDIDATE_SLOTS)
        selection.update(selected_indices=indices, parse_status=status,
                         selected_doc_ids=[candidates[key][position] for position in indices])
    for index in indexes:
        selections[index, 'generator'] = selections[index, 'baseline']

    answers = infer('generator', {
        (index, condition): (
            tuple(passages[doc_id] for doc_id in selections[index, condition]['selected_doc_ids']),
            'ppo' if condition == 'generator' else 'sft',
        )
        for index in indexes for condition in CONDITIONS
    }, ANSWER_TOKENS)

    records = []
    for index, row in enumerate(rows):
        stages = {}
        for condition in CONDITIONS:
            answer = answers[index, condition]
            prediction, em, f1 = score(answer['text'], row['answer'])
            stages[condition] = {
                'selector': selections[index, condition],
                'answer': {**answer, 'prediction': prediction, 'exact_match': em, 'token_f1': f1},
            }
        records.append({'id': question_id(row), 'question': row['question'], 'reference': row['answer'],
                        'rewrites': {variant: rewrites[index, variant] for variant in VARIANTS},
                        'conditions': stages})
    return records


def summarize(records, count):
    results = {}
    for condition in CONDITIONS[1:]:
        pairs = [{'sft': row['conditions']['baseline']['answer'], 'ppo': row['conditions'][condition]['answer']}
                 for row in records]
        results[condition] = {
            metric + '_percent': paired_metric(pairs, metric, scale=100)
            for metric in ('exact_match', 'token_f1')
        }
    diagnostics = {}
    for condition in CONDITIONS:
        stages = [row['conditions'][condition] for row in records]
        diagnostics[condition] = {
            'selector_parse_status': dict(Counter(stage['selector']['parse_status'] for stage in stages)),
            'selector_token_limit_hits': sum(stage['selector']['cap_hit'] for stage in stages),
            'empty_evidence': sum(not stage['selector']['selected_doc_ids'] for stage in stages),
            'generator_token_limit_hits': sum(stage['answer']['cap_hit'] for stage in stages),
        }
    return {
        'dataset': 'ambigqa', 'scored_questions': len(records), 'split_questions': count,
        'complete': len(records) == count, 'comparisons_against_all_sft': results,
        'questions_with_changed_evidence': {
            condition: sum(row['conditions'][condition]['selector']['selected_doc_ids']
                           != row['conditions']['baseline']['selector']['selected_doc_ids'] for row in records)
            for condition in CONDITIONS[1:]
        },
        'diagnostics': diagnostics,
    }


def run(args, rows, identity):
    import torch
    from evaluation.paired.core import Prompts

    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision('highest')
    config = identity['config']
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    records = []
    started = monotonic()
    with (output / '.lock').open('a') as lock, closing(
        sqlite3.connect(Path(config['db']).as_uri() + '?mode=ro', uri=True)
    ) as connection:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = output / 'identity.json'
        if manifest.exists() and read_json(manifest) != identity:
            raise ValueError('Experiment identity changed. Use a new output directory.')
        write_json(manifest, identity)
        model = None
        target = rows[:BLOCK_SIZE] if args.smoke else rows
        for start in range(0, len(target), BLOCK_SIZE):
            block = target[start:start + BLOCK_SIZE]
            path = output / f'block_{start:04d}.json'
            if path.exists():
                cached = read_json(path)
                block_records = cached['records']
                if cached['signature'] != identity['signature'] or [
                    (row['id'], row['question'], row['reference']) for row in block_records
                ] != [(question_id(row), row['question'], row['answer']) for row in block]:
                    raise ValueError(f'Block identity mismatch: {path}')
            else:
                if model is None:
                    model = load_generator(config)
                    prompts = Prompts(config['pilot'])
                    retrieve = Retrieval(config, args.threads)
                    print('Models, prompts and retrieval index ready.', flush=True)
                block_started = monotonic()
                block_records = evaluate_block(block, model, prompts, retrieve, connection,
                                               args.batch_size, args.smoke)
                write_json(path, {'signature': identity['signature'], 'records': block_records})
                print(f'Generated {len(block_records)} question comparisons in '
                      f'{monotonic() - block_started:.1f} seconds.', flush=True)
            records.extend(block_records)
            print(f'Completed {len(records):,}/{len(target):,} questions in {monotonic() - started:.1f} seconds.',
                  flush=True)
        write_json(output / ('smoke_summary.json' if args.smoke else 'summary.json'), summarize(records, len(rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--prior-run', type=Path, default=PRIOR_RUN, help='Rewriter run identity.json')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--validate-only', action='store_true')
    mode.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1 or (not args.validate_only and args.output is None):
        parser.error('Positive batch size and threads are required, with --output for inference')
    rows, identity = inputs(args.batch_size, args.prior_run)
    print(f'Verified {len(rows):,} AmbigQA validation questions, checkpoint and retrieval inputs.', flush=True)
    if not args.validate_only:
        run(args, rows, identity)


if __name__ == '__main__':
    main()
