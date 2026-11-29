#!/usr/bin/env python3
"""Compare SFT and MAPPO document selection on fixed candidate lists."""

import argparse
from collections import Counter
from contextlib import closing
import fcntl
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sqlite3
import sys
from time import monotonic
from types import SimpleNamespace

from experiment_rewriter import (
    CANDIDATE_SLOTS, COMPARISON_CODE, VARIANTS, checkpoint_inputs, load_generator, load_questions,
    merged_sft_inputs, page_key, paired_metric, question_id, read_json, sha256, write_json,
)

SELECTOR_TOKENS = 512


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def file_stat(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def load_inputs(args):
    source = args.rewriter_run.resolve()
    identity_path = source / 'identity.json'
    results_path = source / 'per_question.json'
    identity = read_json(identity_path)
    if identity.pop('signature') != digest(identity):
        raise ValueError(f'Invalid rewriter experiment identity: {identity_path}')

    dataset = identity.get('dataset', 'hotpotqa')
    if args.dataset and args.dataset != dataset:
        raise ValueError(f'Candidate run uses {dataset}, but --dataset requested {args.dataset}')
    config = identity['config']
    questions_path = Path(identity['questions'])
    if sha256(questions_path) != identity['hashes'][str(questions_path)]:
        raise ValueError(f'Evaluation questions have changed: {questions_path}')
    db = Path(config['db'])
    if file_stat(db) != identity['large_files'][str(db)]:
        raise ValueError(f'Passage database has changed: {db}')

    if args.ppo_adapter:
        checkpoint = merged_sft_inputs if args.merged_sft_model else checkpoint_inputs
        model_args = SimpleNamespace(
            merged_sft_model=args.merged_sft_model, ppo_adapter=args.ppo_adapter,
            model=args.model, sft_adapter=args.sft_adapter, training_questions=args.training_questions,
            pilot=args.pilot or (Path(config['pilot']) if args.merged_sft_model else None),
            index_dir=None, db=db, retriever_model=None, threads=None,
        )
        config, hashes, training, training_hash, weights = checkpoint(model_args, for_retrieval=False)
        training = (args.training_questions or Path(training)).resolve()
        if sha256(training) != training_hash:
            raise ValueError('Training question pool differs from the recorded run')
        hashes[str(training)] = training_hash
        questions = load_questions(questions_path, training)
    else:
        questions = {question_id(row): row['question'] for row in read_json(questions_path)}
        model_dirs = {Path(config[key]) for key in ('model', 'pilot', 'sft_adapter', 'ppo_adapter') if config[key]}
        hashes = {}
        for name, expected in identity['hashes'].items():
            path = Path(name)
            if path.parent in model_dirs:
                hashes[name] = sha256(path)
                if hashes[name] != expected:
                    raise ValueError(f'Model, adapter, or prompt file has changed: {path}')
        weights = []
        for name, expected in identity['large_files'].items():
            path = Path(name)
            if path.parent == Path(config['model']):
                if file_stat(path) != expected:
                    raise ValueError(f'Model weight file has changed: {path}')
                weights.append(path)

    if not weights:
        raise ValueError('No model weight files were recorded for this experiment')
    results = read_json(results_path)
    if not results or results.keys() - questions.keys():
        raise ValueError(f'Rewriter results are empty or contain unknown questions: {results_path}')
    inputs = {
        'source_run': str(source),
        'dataset': dataset,
        'questions': str(questions_path),
        'annotations': identity['annotations'],
        'training_questions': str(training) if args.ppo_adapter else identity.get('training_questions'),
        'candidate_variant': args.candidate_variant,
        'requested_questions': len(questions),
        'selector_tokens': SELECTOR_TOKENS,
        'config': {key: config[key] for key in ('model', 'sft_adapter', 'ppo_adapter', 'pilot', 'db')},
        'precision': config.get('precision', 'nf4'),
        'hashes': hashes,
        'large_files': {str(path): file_stat(path) for path in [db, *weights]},
    }
    input_files = (
        identity_path, results_path, Path(__file__).resolve(), Path(__file__).resolve().with_name('experiment_rewriter.py'),
        *(COMPARISON_CODE / name for name in ('core.py', 'evaluate.py', 'vendor/selector_parsing.py')),
    )
    hashes.update({str(path): sha256(path) for path in input_files})
    return inputs, config, questions, results


def evaluate(output, signature, config, questions, results, candidate_variant):
    sys.path.insert(0, str(COMPARISON_CODE))
    from core import Prompts
    from vendor.selector_parsing import parse_selection

    directory = output / 'selections'
    directory.mkdir(exist_ok=True)
    db = Path(config['db'])
    model = prompts = None
    records = {}
    total = len(results)
    started = last_update = monotonic()
    cached = 0
    print(f'Evaluating both selectors on {total:,} fixed {candidate_variant.upper()} candidate lists.', flush=True)
    with closing(sqlite3.connect(db.as_uri() + '?mode=ro', uri=True)) as connection:
        for completed, (qid, row) in enumerate(results.items(), 1):
            path = directory / f'{completed:06d}.json'
            if path.exists():
                record = read_json(path)
                if (record['signature'], record['id']) != (signature, qid):
                    raise ValueError(f'Selection cache identity mismatch: {path}')
                cached += 1
            else:
                ids = row[candidate_variant]['candidate_doc_ids']
                gold = set(row['gold_supporting_pages'])
                if len(ids) != CANDIDATE_SLOTS or not gold:
                    raise ValueError(f'Invalid candidate list or gold pages for {qid}')
                passages = []
                titles = []
                for doc_id in ids:
                    passage = connection.execute('SELECT title, text FROM passages WHERE id = ?', (doc_id,)).fetchone()
                    if not passage or not all(passage):
                        raise ValueError(f'Candidate passage {doc_id} is missing title or text for {qid}')
                    title, text = passage
                    titles.append(page_key(title))
                    passages.append({'content': title + '\n' + text})
                if model is None:
                    print('Loading the selector model and prompt.', flush=True)
                    model = load_generator(config)
                    prompts = Prompts(config['pilot'])
                    print(f'Selector ready. Generating from question {completed:,}/{total:,}.', flush=True)
                messages = prompts.messages('selector', questions[qid], passages)
                record = {
                    'signature': signature, 'id': qid, 'question': questions[qid],
                    'candidate_doc_ids': ids, 'candidate_page_keys': titles,
                    'gold_supporting_pages': sorted(gold),
                    'available_gold_pages': sorted(gold.intersection(titles)),
                }
                for variant in VARIANTS:
                    generated = model.generate(messages, variant, SELECTOR_TOKENS)
                    selected, status = parse_selection(generated['text'], len(ids))
                    matched = gold.intersection(titles[index] for index in selected)
                    record[variant] = {
                        'selector_output': generated['text'], 'parse_status': status,
                        'token_limit_hit': generated['cap_hit'], 'selected_indices': selected,
                        'selected_doc_ids': [ids[index] for index in selected],
                        'selected_slots': len(selected), 'selected_gold_pages': sorted(matched),
                        'gold_pages_selected': len(matched),
                        'gold_page_recall': len(matched) / len(gold),
                    }
                write_json(path, record)
            records[qid] = record
            now = monotonic()
            if completed in (1, total) or completed % 25 == 0 or now - last_update >= 30:
                print(f'Selected {completed:,}/{total:,} question pairs ({completed / total:.1%}). '
                      f'{cached:,} cached. Elapsed {(now - started) / 60:.1f} min.', flush=True)
                last_update = now
    return records


def summarize(records, inputs):
    pairs = list(records.values())
    return {
        'rewriter_run': inputs['source_run'],
        'dataset': inputs['dataset'],
        'candidate_variant': inputs['candidate_variant'],
        'requested_questions': inputs['requested_questions'],
        'scored_questions': len(pairs),
        'gold_pages_available_per_question': sum(len(row['available_gold_pages']) for row in pairs) / len(pairs),
        'questions_with_no_gold_candidates': sum(not row['available_gold_pages'] for row in pairs),
        'mean_gold_pages_selected': paired_metric(pairs, 'gold_pages_selected'),
        'gold_page_recall_percent': paired_metric(pairs, 'gold_page_recall', scale=100),
        'mean_selected_slots': paired_metric(pairs, 'selected_slots'),
        'total_gold_pages_selected': {
            variant: sum(row[variant]['gold_pages_selected'] for row in pairs) for variant in VARIANTS
        },
        'parse_status_counts': {
            variant: dict(Counter(row[variant]['parse_status'] for row in pairs)) for variant in VARIANTS
        },
        'token_limit_hits': {
            variant: sum(row[variant]['token_limit_hit'] for row in pairs) for variant in VARIANTS
        },
    }


def run(args):
    output = args.output.resolve()
    if output == args.rewriter_run.resolve():
        raise ValueError('Use a separate output directory for the selector experiment')
    print(f'Validating selector inputs from {args.rewriter_run}. Output directory is {output}.', flush=True)
    inputs, config, questions, results = load_inputs(args)
    dependencies = ('numpy', 'torch', 'transformers', 'peft', 'accelerate')
    if inputs['precision'] == 'nf4':
        dependencies += ('bitsandbytes',)
    inputs['dependency_versions'] = {name: version(name) for name in dependencies}
    signature = digest(inputs)
    identity = {**inputs, 'signature': signature}
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity_path = output / 'identity.json'
        if identity_path.exists() and read_json(identity_path) != identity:
            raise ValueError('Selector experiment inputs changed. Use a new --output directory.')
        write_json(identity_path, identity)
        records = evaluate(output, signature, config, questions, results, args.candidate_variant)
        print('Computing paired selector metrics and writing results.', flush=True)
        summary = summarize(records, inputs)
        write_json(output / 'per_question.json', records)
        write_json(output / 'summary.json', summary)
    metric = summary['mean_gold_pages_selected']
    print(f"Gold pages per question: SFT {metric['sft']:.3f}, PPO {metric['ppo']:.3f}, "
          f"PPO minus SFT {metric['ppo_minus_sft']:+.3f}. Results saved to {output / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rewriter-run', type=Path, required=True, help='Completed candidate dataset rewriter experiment directory')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dataset', help='Require this dataset in the candidate run (default: inherit)')
    parser.add_argument('--candidate-variant', choices=VARIANTS, default='sft',
                        help='Rewriter candidate list used as input to both selectors (default: sft)')
    parser.add_argument('--merged-sft-model', type=Path, help='Override the source run model with a merged SFT export')
    parser.add_argument('--ppo-adapter', type=Path, help='Override with a PPO adapter or completed checkpoint directory')
    parser.add_argument('--training-questions', type=Path, help='Training questions for overlap checks')
    parser.add_argument('--pilot', type=Path, help='Override the prompt directory for the selected checkpoint')
    parser.add_argument('--model', type=Path, help='Override the native checkpoint base model path')
    parser.add_argument('--sft-adapter', type=Path, help='Override the native checkpoint SFT adapter path')
    args = parser.parse_args()
    overrides = (args.merged_sft_model, args.training_questions, args.pilot, args.model, args.sft_adapter)
    if not args.ppo_adapter and any(overrides):
        parser.error('Model, training, and prompt overrides require --ppo-adapter')
    if args.merged_sft_model:
        if not args.training_questions:
            parser.error('--merged-sft-model requires --training-questions')
        if args.model or args.sft_adapter:
            parser.error('--merged-sft-model cannot be combined with --model or --sft-adapter')
    try:
        run(args)
    except BlockingIOError:
        parser.exit(1, 'Another process is using this output directory.\n')
    except (PackageNotFoundError, ModuleNotFoundError) as error:
        parser.exit(1, f'Missing dependency {error.name}. Use the MMOA-RAG environment.\n')
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
