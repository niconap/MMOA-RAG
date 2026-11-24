#!/usr/bin/env python3
"""Compare supporting-page retrieval after SFT and joint PPO on HotpotQA."""

import argparse
from contextlib import closing
import fcntl
from functools import cache
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sqlite3
import sys
import unicodedata

VARIANTS = ('sft', 'ppo')
REWRITER_TOKENS = 256
CANDIDATE_SLOTS = 10
COMPARISON_CODE = Path(__file__).resolve().parent / 'compare_mappo'
PROTOCOL = {
    'decoding': 'greedy',
    'rewriter_tokens': REWRITER_TOKENS,
    'query_limit': 4,
    'retain_duplicate_slots': True,
}


def read_json(path):
    with Path(path).open(encoding='utf-8') as source:
        return json.load(source)


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8') as output:
        json.dump(data, output, ensure_ascii=False, indent=2)
        output.write('\n')
    temporary.replace(path)


def sha256(path):
    with Path(path).open('rb') as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def page_key(title):
    return canonical(title.replace('_', ' '))


def question_id(row):
    for key in ('original_id', 'id', '_id'):
        if row.get(key) is not None and str(row[key]).strip():
            return str(row[key])
    raise ValueError('Question row is missing original_id, id, or _id')


def load_questions(path, training_path):
    training = read_json(training_path)
    train_ids = {question_id(row) for row in training}
    train_texts = {canonical(row['question']) for row in training}
    questions = {}
    for row in read_json(path):
        qid = question_id(row)
        text = row['question']
        if qid in questions or not text.strip():
            raise ValueError(f'Duplicate ID or empty question in {path}: {qid}')
        if qid in train_ids or canonical(text) in train_texts:
            raise ValueError(f'Training/evaluation overlap: {qid}')
        questions[qid] = text
    if not questions:
        raise ValueError(f'No questions in {path}')
    return questions


def supporting_pages(path, questions):
    pages = {}
    seen = set()
    for row in read_json(path):
        qid = question_id(row)
        if qid not in questions:
            continue
        if qid in seen or canonical(row['question']) != canonical(questions[qid]):
            raise ValueError(f'Duplicate or mismatched annotation for {qid}')
        seen.add(qid)
        facts = row.get('supporting_facts') or []
        if not isinstance(facts, list) or any(
            not isinstance(fact, list) or len(fact) != 2
            or not isinstance(fact[0], str) or not page_key(fact[0])
            or type(fact[1]) is not int or fact[1] < 0
            for fact in facts
        ):
            raise ValueError(f'Expected [page title, sentence index] annotations for {qid}')
        if facts:
            pages[qid] = {page_key(title) for title, _ in facts}
    return pages


def adapter_files(directory):
    weights = sorted(directory.glob('adapter_model.*'))
    if not weights:
        raise ValueError(f'No adapter weights in {directory}')
    return [directory / 'adapter_config.json', *weights]


def checkpoint_inputs(args):
    ppo = args.ppo_adapter.resolve()
    marker = read_json(ppo.parent / 'complete.json')
    identity_path = ppo.parent.parent / 'identity.json'
    training = read_json(identity_path)
    original = training['config']
    config = {
        'ppo_adapter': str(ppo),
        'sft_adapter': str((args.sft_adapter or Path(original['adapter'])).resolve()),
        'model': str((args.model or Path(original['model'])).resolve()),
        'pilot': str((args.pilot or Path(original['pilot'])).resolve()),
        'index_dir': str((args.index_dir or Path(original['index_dir'])).resolve()),
        'db': str((args.db or Path(original['db'])).resolve()),
        'retriever_model': args.retriever_model or original['retriever_model'],
        'threads': args.threads,
    }
    paths = [
        identity_path, ppo.parent / 'complete.json',
        *(Path(config['pilot']) / name for name in ('questions.json', 'sft_train.json', 'sft_audit.json')),
        Path(config['index_dir']) / 'manifest.json',
        *sorted(Path(config['model']).glob('*.json')),
        *sorted(Path(config['model']).glob('tokenizer.model')),
        *adapter_files(Path(config['sft_adapter'])), *adapter_files(ppo),
        *(COMPARISON_CODE / name for name in (
            'core.py', 'evaluate.py', 'retrieval.py', 'vendor/contriever_local.py'
        )),
    ]
    hashes = {str(path): sha256(path) for path in paths}
    original_hashes = training['small_files_sha256']
    for path in adapter_files(Path(config['sft_adapter'])):
        expected = original_hashes.get(str(Path(original['adapter']) / path.name))
        if hashes[str(path)] != expected:
            raise ValueError(f'SFT adapter differs from PPO initialization: {path}')
    for path in adapter_files(ppo):
        if hashes[str(path)] != marker['files'].get(f'adapter/{path.name}'):
            raise ValueError(f'PPO adapter checksum mismatch: {path}')

    model = Path(config['model'])
    if hashes.get(str(model / 'config.json')) != original_hashes[str(Path(original['model']) / 'config.json')]:
        raise ValueError('Base model configuration differs from the PPO run')
    weights = sorted(model.glob('*.safetensors'))
    expected_weights = {
        path: stat[0] for path, stat in training['large_files_stat'].items() if path != original['db']
    }
    recorded_sizes = {}
    for path in weights:
        recorded_path = str(path.resolve())
        if recorded_path not in expected_weights:
            recorded_path = str(Path(original['model']) / path.name)
        recorded_sizes[recorded_path] = path.stat().st_size
    if not weights or recorded_sizes != expected_weights:
        raise ValueError('Base model weight files differ from those recorded by the PPO run')
    return config, hashes, original['questions'], original_hashes[original['questions']], weights


def read_comparison(directory, signature, questions):
    candidates = {}
    with (directory / 'predictions.jsonl').open(encoding='utf-8') as source:
        for line in source:
            row = json.loads(line)
            qid = str(row['id'])
            if row['mode'] != 'full' or qid not in questions:
                continue
            variant = row['variant']
            key = (qid, variant)
            if (row['signature'] != signature or row['question'] != questions[qid]
                    or variant not in VARIANTS or key in candidates):
                raise ValueError(f'Invalid cached comparison row: {qid}/{variant}')
            candidates[key] = {
                'queries': row['queries'],
                'rewriter_output': row['rewriter_output'],
                'cap_hit': row['rewriter_cap_hit'],
                'candidate_doc_ids': row['candidate_doc_ids'],
            }
    for qid in questions:
        for variant in VARIANTS:
            if (qid, variant) not in candidates:
                raise ValueError(f'Comparison is missing {qid}/{variant}. Use its matching question list.')
    return candidates


def fresh_candidates(output, signature, config, questions):
    # Keep the original evaluator and its previously signed caches intact.
    sys.path.insert(0, str(COMPARISON_CODE))
    from core import Prompts, merge_docs, parse_queries
    from retrieval import Retriever

    rewrites = {}
    model = prompts = None
    for index, (qid, question) in enumerate(questions.items()):
        for variant in VARIANTS:
            path = output / 'rewrites' / f'{index:06d}_{variant}.json'
            if path.exists():
                row = read_json(path)
                if (row['signature'], row['id'], row['variant'], row['question']) != (
                    signature, qid, variant, question
                ):
                    raise ValueError(f'Rewrite cache identity mismatch: {path}')
            else:
                if model is None:
                    from evaluate import Generator, torch

                    if not torch.cuda.is_available():
                        raise RuntimeError('CUDA is required to generate uncached rewrites')
                    model = Generator(config)
                    prompts = Prompts(config['pilot'])
                    path.parent.mkdir(exist_ok=True)
                generated = model.generate(prompts.messages('rewriter', question), variant, REWRITER_TOKENS)
                queries, _ = parse_queries(generated['text'], question)
                row = {
                    'signature': signature, 'id': qid, 'variant': variant, 'question': question,
                    'queries': queries, 'rewriter_output': generated['text'], 'cap_hit': generated['cap_hit'],
                }
                write_json(path, row)
                if index == 0 or (index + 1) % 25 == 0 or index + 1 == len(questions):
                    print(f'Rewrite {index + 1}/{len(questions)} {variant}', flush=True)
            rewrites[qid, variant] = row
    del model

    retriever = Retriever(output, config['index_dir'], config['db'], config['retriever_model'], config['threads'])
    try:
        # Search de-duplicates exact queries across both checkpoints and uses one batch for misses.
        retrieved = retriever.search([query for row in rewrites.values() for query in row['queries']], step=1)
    finally:
        retriever.connection.close()
    for row in rewrites.values():
        row['candidate_doc_ids'] = [doc['doc_id'] for doc in merge_docs(row['queries'], retrieved)]
    return rewrites


def score_candidates(db, gold_pages, candidates):
    records = {}
    with closing(sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True)) as connection:
        @cache
        def title_for(doc_id):
            row = connection.execute('SELECT title FROM passages WHERE id = ?', (doc_id,)).fetchone()
            return page_key(row[0]) if row and row[0] else None

        for qid, gold in gold_pages.items():
            results = {}
            for variant in VARIANTS:
                row = candidates[qid, variant]
                ids = [str(doc_id) for doc_id in row['candidate_doc_ids']]
                if len(ids) != CANDIDATE_SLOTS or not 1 <= len(row['queries']) <= PROTOCOL['query_limit']:
                    raise ValueError(f'Unexpected query or candidate count for {qid}/{variant}')
                titles = [title_for(doc_id) for doc_id in ids]
                matched = gold.intersection(titles)
                unresolved = sorted({doc_id for doc_id, title in zip(ids, titles) if not title})
                results[variant] = {
                    'queries': row['queries'],
                    'rewriter_output': row['rewriter_output'],
                    'rewriter_cap_hit': row['cap_hit'],
                    'candidate_doc_ids': ids,
                    'candidate_page_keys': titles,
                    'unresolved_passage_ids': unresolved,
                    'matched_supporting_pages': sorted(matched),
                    'full_coverage': None if unresolved else matched == gold,
                    'supporting_page_recall': None if unresolved else len(matched) / len(gold),
                    'query_count': len(row['queries']),
                    'duplicate_candidate_slots': len(ids) - len(set(ids)),
                }
            records[qid] = {'gold_supporting_pages': sorted(gold), **results}
    return records


def paired_metric(pairs, metric, scale=1):
    import numpy as np

    sft, ppo = np.array([[pair[variant][metric] for pair in pairs] for variant in VARIANTS], dtype=float)
    deltas = ppo - sft
    values, counts = np.unique(deltas, return_counts=True)
    # Sampling counts of equal deltas is equivalent to resampling paired questions.
    # It avoids an array with one column per question for every bootstrap sample.
    draws = np.random.default_rng(42).multinomial(len(pairs), counts / len(pairs), size=10_000)
    interval = np.percentile(draws @ values / len(pairs) * scale, [2.5, 97.5])
    return {
        'sft': float(sft.mean() * scale),
        'ppo': float(ppo.mean() * scale),
        'ppo_minus_sft': float(deltas.mean() * scale),
        'paired_bootstrap_95_interval': interval.tolist(),
    }


def summarize(questions, records):
    missing = sorted(set(questions) - records.keys())
    unresolved = {
        qid: {variant: record[variant]['unresolved_passage_ids'] for variant in VARIANTS}
        for qid, record in records.items()
        if any(record[variant]['unresolved_passage_ids'] for variant in VARIANTS)
    }
    pairs = [record for qid, record in records.items() if qid not in unresolved]
    summary = {
        'requested_questions': len(questions),
        'scored_pairs': len(pairs),
        'missing_annotation_ids': missing,
        'questions_with_unresolved_passages': unresolved,
    }
    if pairs:
        summary.update(
            full_coverage_percent=paired_metric(pairs, 'full_coverage', scale=100),
            supporting_page_recall_percent=paired_metric(pairs, 'supporting_page_recall', scale=100),
            mean_query_count=paired_metric(pairs, 'query_count'),
            mean_duplicate_candidate_slots=paired_metric(pairs, 'duplicate_candidate_slots'),
            gained_full_coverage=sum(
                pair['ppo']['full_coverage'] and not pair['sft']['full_coverage'] for pair in pairs
            ),
            lost_full_coverage=sum(
                pair['sft']['full_coverage'] and not pair['ppo']['full_coverage'] for pair in pairs
            ),
            rewrite_token_limit_hits={
                variant: sum(record[variant]['rewriter_cap_hit'] for record in records.values())
                for variant in VARIANTS
            },
        )
    return summary


def run(args):
    if args.comparison:
        comparison = args.comparison.resolve()
        source = read_json(comparison / 'identity.json')
        if any(source['protocol'].get(key) != value for key, value in PROTOCOL.items()):
            raise ValueError('Cached comparison used a different rewriter protocol')
        config = source['config']
        training_path = config['training_questions']
        training_hash = source['hashes'][training_path]
        hashes = {
            str(comparison / name): sha256(comparison / name)
            for name in ('identity.json', 'predictions.jsonl')
        }
        weights = []
        dependencies = ('numpy',)
    else:
        config, hashes, training_path, training_hash, weights = checkpoint_inputs(args)
        dependencies = ('numpy', 'torch', 'transformers', 'peft', 'accelerate', 'bitsandbytes', 'faiss-cpu')

    questions_path = args.questions.resolve()
    annotations_path = args.annotations.resolve()
    training_path = (args.training_questions or Path(training_path)).resolve()
    db = (args.db or Path(config['db'])).resolve()
    output = args.output.resolve()
    if args.comparison and output == comparison:
        raise ValueError('Use a separate output directory for the rewriter experiment')
    for path in (questions_path, annotations_path, training_path, Path(__file__).resolve()):
        hashes[str(path)] = sha256(path)
    if hashes[str(training_path)] != training_hash:
        raise ValueError('Training question pool differs from the recorded run')

    questions = load_questions(questions_path, training_path)
    gold = supporting_pages(annotations_path, questions)
    eligible = {qid: text for qid, text in questions.items() if qid in gold}
    identity = {
        'protocol': PROTOCOL,
        'config': config,
        'hashes': hashes,
        'annotations': str(annotations_path),
        'questions': str(questions_path),
        'dependency_versions': {name: version(name) for name in dependencies},
        'large_files': {str(path): [path.stat().st_size, path.stat().st_mtime_ns] for path in [db, *weights]},
        'title_normalization': 'Replace underscores with spaces, Unicode NFKC, casefold, collapse whitespace',
        'bootstrap': {'samples': 10_000, 'seed': 42},
    }
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    identity['signature'] = signature
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity_path = output / 'identity.json'
        if identity_path.exists() and read_json(identity_path) != identity:
            raise ValueError('Experiment inputs changed. Use a new --output directory.')
        write_json(identity_path, identity)
        if args.comparison:
            candidates = read_comparison(comparison, source['signature'], eligible)
        else:
            candidates = fresh_candidates(output, signature, config, eligible) if eligible else {}
        records = score_candidates(db, gold, candidates)
        summary = summarize(questions, records)
        write_json(output / 'per_question.json', records)
        write_json(output / 'summary.json', summary)
    print(f"Scored {summary['scored_pairs']}/{len(questions)} question pairs. Results: {output / 'summary.json'}")
    if not summary['scored_pairs']:
        raise ValueError('No scorable pairs. See summary.json for missing evidence inputs.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--ppo-adapter', type=Path, help='Adapter directory in a completed local PPO checkpoint')
    source.add_argument('--comparison', type=Path, help='Existing paired evaluation directory for CPU-only scoring')
    parser.add_argument('--questions', type=Path, default=Path('data/hotpotqa/eval.json'))
    parser.add_argument('--annotations', type=Path, required=True, help='Original HotpotQA JSON with supporting_facts')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--training-questions', type=Path, help='Override the recorded path to the training pool')
    parser.add_argument('--db', type=Path, help='Override the recorded path to the Wikipedia passage SQLite database')
    parser.add_argument('--model', type=Path, help='Override the recorded base model path')
    parser.add_argument('--sft-adapter', type=Path, help='Override the recorded SFT adapter path')
    parser.add_argument('--pilot', type=Path, help='Override the recorded prompt directory')
    parser.add_argument('--index-dir', type=Path, help='Override the recorded index directory')
    parser.add_argument('--retriever-model', help='Override the recorded Contriever model path or ID')
    parser.add_argument('--threads', type=int, default=4, help='CPU threads for fresh retrieval')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    if args.comparison and any((args.model, args.sft_adapter, args.pilot, args.index_dir, args.retriever_model)):
        parser.error('Model, adapter, prompt, and index overrides require --ppo-adapter')
    try:
        run(args)
    except BlockingIOError:
        parser.exit(1, 'Another process is using this output directory.\n')
    except PackageNotFoundError as error:
        parser.exit(1, f'Missing dependency {error.name}. Use the MMOA-RAG environment.\n')
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
