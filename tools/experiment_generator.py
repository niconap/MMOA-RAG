#!/usr/bin/env python3
"""Compare SFT and MAPPO answer generation with identical evidence."""

import argparse
from contextlib import closing
import fcntl
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sqlite3
import sys
from time import monotonic

from experiment_rewriter import (
    CANDIDATE_SLOTS, COMPARISON_CODE, VARIANTS, load_generator, paired_metric, question_id,
    read_json, sha256, write_json,
)
from experiment_selector import digest, load_inputs as load_candidate_inputs


def evidence_lists(args, inputs, candidates):
    variant = inputs['candidate_variant']
    if not args.selector_run:
        evidence = {qid: row[variant]['candidate_doc_ids'] for qid, row in candidates.items()}
        if any(len(ids) != CANDIDATE_SLOTS for ids in evidence.values()):
            raise ValueError('Rewriter results must contain ten candidate passages per question')
        return evidence

    source = args.selector_run.resolve()
    identity_path = source / 'identity.json'
    results_path = source / 'per_question.json'
    identity = read_json(identity_path)
    signature = identity.pop('signature')
    if signature != digest(identity):
        raise ValueError(f'Invalid selector experiment identity: {identity_path}')
    if Path(identity['source_run']).resolve() != args.rewriter_run.resolve():
        raise ValueError('The selector run used a different rewriter run')
    rewriter_results = str(args.rewriter_run.resolve() / 'per_question.json')
    if identity['hashes'].get(rewriter_results) != inputs['hashes'][rewriter_results]:
        raise ValueError('The rewriter candidate lists have changed since the selector run')
    if identity['candidate_variant'] != variant:
        raise ValueError(f'Selector used {identity["candidate_variant"]} candidates. Set --candidate-variant to match.')

    selections = read_json(results_path)
    if selections.keys() != candidates.keys():
        raise ValueError('Completed selector results must cover all questions in the rewriter run')
    evidence = {}
    for qid, selection in selections.items():
        ids = candidates[qid][variant]['candidate_doc_ids']
        selected = selection[args.selector_variant]
        indices = selected['selected_indices']
        if (selection['id'] != qid or selection['signature'] != signature or selection['candidate_doc_ids'] != ids
                or any(type(index) is not int or not 0 <= index < len(ids) for index in indices)
                or [ids[index] for index in indices] != selected['selected_doc_ids']):
            raise ValueError(f'Selector evidence does not match the candidate list for {qid}')
        evidence[qid] = selected['selected_doc_ids']
    inputs['hashes'].update({str(path): sha256(path) for path in (identity_path, results_path)})
    return evidence


def gold_answers(path, evidence):
    answers = {}
    for row in read_json(path):
        qid = question_id(row)
        if qid not in evidence:
            continue
        references = row.get('answers', row.get('answer'))
        if isinstance(references, str):
            references = [references]
        if (qid in answers or not isinstance(references, list) or not references
                or any(not isinstance(answer, str) or not answer.strip() for answer in references)):
            raise ValueError(f'Expected one or more reference answers for {qid} in {path}')
        answers[qid] = references
    if evidence.keys() - answers.keys():
        raise ValueError(f'Missing reference answers in {path}')
    return answers


def evaluate(output, signature, config, questions, evidence, answers, max_new_tokens):
    sys.path.insert(0, str(COMPARISON_CODE))
    from core import Prompts, score

    directory = output / 'answers'
    directory.mkdir(exist_ok=True)
    db = Path(config['db'])
    model = prompts = None
    records = {}
    total = len(evidence)
    started = last_update = monotonic()
    cached = 0
    print(f'Generating paired answers with fixed evidence for {total:,} questions.', flush=True)
    with closing(sqlite3.connect(db.as_uri() + '?mode=ro', uri=True)) as connection:
        for completed, (qid, ids) in enumerate(evidence.items(), 1):
            path = directory / f'{completed:06d}.json'
            if path.exists():
                record = read_json(path)
                if (record['signature'], record['id']) != (signature, qid):
                    raise ValueError(f'Answer cache identity mismatch: {path}')
                cached += 1
            else:
                passages = []
                for doc_id in ids:
                    passage = connection.execute('SELECT title, text FROM passages WHERE id = ?', (doc_id,)).fetchone()
                    if not passage or not all(passage):
                        raise ValueError(f'Passage {doc_id} is missing title or text for {qid}')
                    title, text = passage
                    passages.append({'content': title + '\n' + text})
                if model is None:
                    print('Loading the answer generator and prompts.', flush=True)
                    model = load_generator(config)
                    prompts = Prompts(config['pilot'])
                    print(f'Generator ready. Starting at question {completed:,}/{total:,}.', flush=True)
                messages = prompts.messages('generator', questions[qid], passages)
                record = {'signature': signature, 'id': qid, 'question': questions[qid],
                          'passage_ids': ids, 'gold_answers': answers[qid]}
                for variant in VARIANTS:
                    generated = model.generate(messages, variant, max_new_tokens)
                    scores = [score(generated['text'], gold) for gold in answers[qid]]
                    record[variant] = {
                        'output': generated['text'], 'prediction': scores[0][0],
                        'exact_match': max(result[1] for result in scores),
                        'token_f1': max(result[2] for result in scores),
                        'token_limit_hit': generated['cap_hit'],
                    }
                write_json(path, record)
            records[qid] = record
            now = monotonic()
            if completed in (1, total) or completed % 25 == 0 or now - last_update >= 30:
                print(f'Generated {completed:,}/{total:,} answer pairs ({completed / total:.1%}). '
                      f'{cached:,} cached. Elapsed {(now - started) / 60:.1f} min.', flush=True)
                last_update = now
    return records


def summarize(records, inputs):
    pairs = list(records.values())
    return {
        'dataset': inputs['dataset'],
        'evidence': inputs['evidence'],
        'scored_questions': len(pairs),
        'questions_without_passages': sum(not row['passage_ids'] for row in pairs),
        'exact_match_percent': paired_metric(pairs, 'exact_match', scale=100),
        'token_f1_percent': paired_metric(pairs, 'token_f1', scale=100),
        'token_limit_hits': {
            variant: sum(row[variant]['token_limit_hit'] for row in pairs) for variant in VARIANTS
        },
    }


def run(args):
    output = args.output.resolve()
    sources = [path.resolve() for path in (args.rewriter_run, args.selector_run) if path]
    if output in sources:
        raise ValueError('Use a separate output directory for the generator experiment')

    print(f'Validating generator inputs from {args.rewriter_run}. Output directory is {output}.', flush=True)
    inputs, config, questions, candidates = load_candidate_inputs(args)
    inputs.pop('selector_tokens')
    evidence = evidence_lists(args, inputs, candidates)
    answers = gold_answers(Path(inputs['questions']), evidence)
    inputs['evidence'] = {'rewriter_run': inputs.pop('source_run'), 'candidate_variant': inputs.pop('candidate_variant')}
    if args.selector_run:
        inputs['evidence'].update(selector_run=str(args.selector_run.resolve()), selector_variant=args.selector_variant)
    inputs['protocol'] = {'decoding': 'greedy', 'max_new_tokens': args.max_new_tokens,
                          'scoring': 'compare_mappo normalized exact match and token F1, best per reference',
                          'bootstrap': {'samples': 10_000, 'seed': 42}}
    inputs['hashes'][str(Path(__file__).resolve())] = sha256(__file__)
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
            raise ValueError('Generator experiment inputs changed. Use a new --output directory.')
        write_json(identity_path, identity)
        records = evaluate(output, signature, config, questions, evidence, answers, args.max_new_tokens)
        print('Computing paired answer metrics and writing results.', flush=True)
        write_json(output / 'per_question.json', records)
        write_json(output / 'summary.json', summarize(records, inputs))
    print(f'Results saved to {output / "summary.json"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rewriter-run', type=Path, required=True, help='Completed rewriter experiment directory')
    parser.add_argument('--selector-run', type=Path, help='Use the passages selected in this completed selector run')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dataset', help='Require this dataset in the rewriter run')
    parser.add_argument('--candidate-variant', choices=VARIANTS, default='sft',
                        help='Use the SFT or PPO rewriter candidate list (default: sft)')
    parser.add_argument('--selector-variant', choices=VARIANTS, help='Selector variant for both prompts (default: sft)')
    parser.add_argument('--max-new-tokens', type=int, default=128)
    parser.add_argument('--merged-sft-model', type=Path, help='Override with a merged SFT model')
    parser.add_argument('--ppo-adapter', type=Path, help='Override with a PPO adapter or completed checkpoint directory')
    parser.add_argument('--training-questions', type=Path, help='Training questions for overlap checks')
    parser.add_argument('--pilot', type=Path, help='Override the prompt directory for the selected checkpoint')
    parser.add_argument('--model', type=Path, help='Override the native checkpoint base model path')
    parser.add_argument('--sft-adapter', type=Path, help='Override the native checkpoint SFT adapter path')
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error('--max-new-tokens must be positive')
    if args.selector_variant and not args.selector_run:
        parser.error('--selector-variant requires --selector-run')
    args.selector_variant = args.selector_variant or 'sft'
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
