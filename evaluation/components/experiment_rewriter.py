#!/usr/bin/env python3
"""Compare supporting-page retrieval after SFT and joint PPO on a labelled QA dataset."""

import argparse
from contextlib import closing
import fcntl
from functools import cache
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sqlite3
from time import monotonic
import unicodedata

VARIANTS = ('sft', 'ppo')
REWRITER_TOKENS = 256
CANDIDATE_SLOTS = 10
DATASET_ANNOTATIONS = {
    'hotpotqa': Path('data/raw/hotpotqa/dev.json'),
    '2wikimultihopqa': Path('data/raw/2wikimultihopqa/dev.parquet'),
}
ANNOTATION_COLUMNS = ('original_id', 'id', '_id', 'question', 'supporting_facts', 'gold_pages')
from evaluation.provenance import ROOT, verify_recorded_file
COMPARISON_CODE = ROOT / 'evaluation/paired'
IVFPQ_CODE = ROOT / 'retrieval/indexing/contriever_ivfpq.py'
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


def annotation_rows(path):
    if path.suffix.lower() != '.parquet':
        yield from read_json(path)
        return

    from pyarrow.parquet import ParquetFile

    annotations = ParquetFile(path)
    columns = [column for column in ANNOTATION_COLUMNS if column in annotations.schema_arrow.names]
    if not {'gold_pages', 'supporting_facts'}.intersection(columns):
        raise ValueError(f'Annotation file needs gold_pages or supporting_facts: {path}')
    for batch in annotations.iter_batches(columns=columns):
        yield from batch.to_pylist()


def supporting_pages(path, questions):
    pages = {}
    seen = set()
    for row in annotation_rows(path):
        qid = question_id(row)
        if qid not in questions:
            continue
        if qid in seen or canonical(row['question']) != canonical(questions[qid]):
            raise ValueError(f'Duplicate or mismatched annotation for {qid}')
        seen.add(qid)
        titles = row.get('gold_pages')
        if titles is not None:
            if not isinstance(titles, list) or any(not isinstance(title, str) or not page_key(title)
                                                   for title in titles):
                raise ValueError(f'Expected gold_pages to be a list of page titles for {qid}')
            if titles:
                pages[qid] = {page_key(title) for title in titles}
            continue
        facts = row.get('supporting_facts') or []
        if isinstance(facts, str):
            facts = json.loads(facts)
        if isinstance(facts, dict):
            titles, indices = facts.get('title'), facts.get('sent_id')
            if not isinstance(titles, list) or not isinstance(indices, list) or len(titles) != len(indices):
                raise ValueError(f'Expected parallel title and sent_id annotations for {qid}')
            facts = [[title, index] for title, index in zip(titles, indices)]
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


def ppo_adapter_path(path):
    path = path.resolve()
    if (path / 'complete.json').is_file():
        return (path / 'adapter').resolve()
    return path


def checkpoint_inputs(args, *, for_retrieval=True):
    ppo = ppo_adapter_path(args.ppo_adapter)
    marker = read_json(ppo.parent / 'complete.json')
    run = ppo.parent.parent
    identity_path = run / 'identity.json'
    training = read_json(identity_path)
    original = training['config']
    if 'small_files_sha256' in training:
        sft = Path(original['adapter'])
        original_hashes = training['small_files_sha256']
        training_questions = original['questions']
        index_dir = original['index_dir']
        large_file_stats = training['large_files_stat']
        precision = 'nf4'
    else:
        # Distributed Snellius training saves its SFT policy inside the run directory.
        sft = run / 'sft_adapter'
        original_hashes = training['files']
        training_questions = original['train']
        index_dir = 'data/wikipedia/contriever_shards'
        large_file_stats = {
            path: stat for path, stat in training['large_file_stats'].items()
            if Path(path).parent == Path(original['model']) and Path(path).suffix == '.safetensors'
        }
        precision = 'bf16'
    config = {
        'ppo_adapter': str(ppo),
        'sft_adapter': str((args.sft_adapter or sft).resolve()),
        'model': str((args.model or Path(original['model'])).resolve()),
        'pilot': str((args.pilot or Path(original['pilot'])).resolve()),
        'index_dir': str((args.index_dir or Path(index_dir)).resolve()),
        'db': str((args.db or Path(original['db'])).resolve()),
        'retriever_model': args.retriever_model or original['retriever_model'],
        'threads': args.threads,
    }
    if precision == 'bf16':
        config['precision'] = precision
    paths = [
        identity_path, ppo.parent / 'complete.json',
        *(Path(config['pilot']) / name for name in ('questions.json', 'sft_train.json', 'sft_audit.json')),
        *sorted(Path(config['model']).glob('*.json')),
        *sorted(Path(config['model']).glob('tokenizer.model')),
        *adapter_files(Path(config['sft_adapter'])), *adapter_files(ppo),
        *(COMPARISON_CODE / name for name in (
            'core.py', 'evaluate.py'
        )),
    ]
    if for_retrieval:
        paths.extend(retrieval_inputs(config))
    hashes = {str(path): sha256(path) for path in paths}
    sft_hashes = (original_hashes if precision == 'nf4' else
                  {str(path): sha256(path) for path in adapter_files(sft)})
    for path in adapter_files(Path(config['sft_adapter'])):
        expected = sft_hashes.get(str(sft / path.name))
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
        path: stat[0] for path, stat in large_file_stats.items() if path != original['db']
    }
    recorded_sizes = {}
    for path in weights:
        recorded_path = str(path.resolve())
        if recorded_path not in expected_weights:
            recorded_path = str(Path(original['model']) / path.name)
        recorded_sizes[recorded_path] = path.stat().st_size
    if not weights or recorded_sizes != expected_weights:
        raise ValueError('Base model weight files differ from those recorded by the PPO run')
    return config, hashes, training_questions, original_hashes[training_questions], weights


def retrieval_inputs(config):
    return [
        Path(config['index_dir']) / 'manifest.json',
        COMPARISON_CODE / 'retrieval.py',
        COMPARISON_CODE / 'vendor/contriever_local.py',
    ]


def merged_sft_inputs(args, *, for_retrieval=True):
    model = args.merged_sft_model.resolve()
    ppo = ppo_adapter_path(args.ppo_adapter)
    training = args.training_questions.resolve()
    pilot = (args.pilot or Path('data/hotpotqa/pilot')).resolve()
    index_dir = (args.index_dir or Path('data/wikipedia/contriever_shards')).resolve()
    db = (args.db or Path('data/wikipedia/passages.sqlite')).resolve()
    config = {
        'model': str(model), 'sft_adapter': None, 'ppo_adapter': str(ppo),
        'training_questions': str(training), 'pilot': str(pilot), 'index_dir': str(index_dir),
        'db': str(db), 'retriever_model': args.retriever_model or 'models/contriever',
        'threads': args.threads, 'precision': 'bf16',
    }
    index = model / 'model.safetensors.index.json'
    weights = sorted({model / name for name in read_json(index)['weight_map'].values()}) if index.is_file() else [
        model / 'model.safetensors'
    ]
    if not weights or any(not path.is_file() for path in weights):
        raise ValueError(f'Merged SFT model is missing safetensors weights: {model}')
    paths = {
        training, model / 'config.json', *model.glob('*.json'), *model.glob('tokenizer.model'),
        *(pilot / name for name in ('questions.json', 'sft_train.json', 'sft_audit.json')),
        *adapter_files(ppo),
        *(COMPARISON_CODE / name for name in (
            'core.py', 'evaluate.py'
        )),
    }
    if for_retrieval:
        paths.update(retrieval_inputs(config))
    hashes = {str(path): sha256(path) for path in sorted(paths)}
    return config, hashes, training, hashes[str(training)], weights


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


def load_generator(config):
    precision = config.get('precision', 'nf4')
    print(f'Loading rewriter dependencies for {precision}.', flush=True)
    from evaluation.paired.evaluate import Generator, torch

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required to generate uncached rewrites')
    if precision != 'bf16':
        print(f'Loading the base model and adapters from {config["model"]}.', flush=True)
        return Generator(config)

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    class BFloat16Generator(Generator):
        def __init__(self):
            print(f'Loading tokenizer and model weights from {config["model"]}.', flush=True)
            self.tokenizer = AutoTokenizer.from_pretrained(config['model'], local_files_only=True)
            base = AutoModelForCausalLM.from_pretrained(
                config['model'], local_files_only=True, torch_dtype=torch.bfloat16,
                device_map={'': 0}, low_cpu_mem_usage=True, attn_implementation='sdpa',
            )
            print(f'Loading adapter weights from {config["ppo_adapter"]}.', flush=True)
            self.merged_sft = config['sft_adapter'] is None
            if self.merged_sft:
                self.model = PeftModel.from_pretrained(base, config['ppo_adapter'], adapter_name='ppo', is_trainable=False)
            else:
                self.model = PeftModel.from_pretrained(base, config['sft_adapter'], adapter_name='sft', is_trainable=False)
                self.model.load_adapter(config['ppo_adapter'], adapter_name='ppo', is_trainable=False)
            self.model.requires_grad_(False)
            self.model.eval()
            self.core = self.model.get_base_model()
            vocab = self.tokenizer.get_vocab()
            self.stop = {self.tokenizer.eos_token_id, vocab.get('<|eot_id|>')} - {None}

        def generate(self, messages, variant, limit):
            if self.merged_sft and variant == 'sft':
                # The shared decoder selects a loaded adapter even when LoRA layers are disabled.
                with self.model.disable_adapter():
                    return super().generate(messages, 'ppo', limit)
            return super().generate(messages, variant, limit)

    return BFloat16Generator()


def saved_rewrite_source(directory, identity):
    source = read_json(directory / 'identity.json')
    signature = source.pop('signature')
    if signature != hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest():
        raise ValueError('Saved rewrite run has an invalid identity signature')
    keys = ('model', 'sft_adapter', 'ppo_adapter', 'pilot')
    if (source.get('dataset') not in (None, identity['dataset'])
            or source['protocol'] != identity['protocol'] or source['questions'] != identity['questions']
            or any(source['config'][key] != identity['config'][key] for key in keys)
            or source['config'].get('precision', 'nf4') != identity['config'].get('precision', 'nf4')):
        raise ValueError('Saved rewrites used different models, prompts, questions, or decoding settings')
    input_dirs = {Path(identity['config'][key]) for key in keys if identity['config'][key] is not None}
    rewrite_code = {COMPARISON_CODE / name for name in ('core.py', 'evaluate.py')}
    for path, checksum in identity['hashes'].items():
        if Path(path) in rewrite_code and path not in source['hashes']:
            legacy_suffix = f'/tools/compare_mappo/{Path(path).name}'
            matches = [name for name in source['hashes'] if name.endswith(legacy_suffix)]
            if len(matches) == 1:
                verify_recorded_file(matches[0], source['hashes'][matches[0]])
                continue
        if Path(path).parent in input_dirs or Path(path) in rewrite_code or path == identity['questions']:
            if source['hashes'].get(path) != checksum:
                raise ValueError(f'Saved rewrites used a different input: {path}')
    for path, stat in identity['large_files'].items():
        if Path(path).parent == Path(identity['config']['model']) and source['large_files'].get(path) != stat:
            raise ValueError(f'Saved rewrites used different model weights: {path}')
    return directory / 'rewrites', signature


def search_ivfpq(config, queries):
    from retrieval.indexing.contriever_ivfpq import encode_questions, load_ivfpq, search_ivfpq as search_index
    import faiss
    import torch

    faiss.omp_set_num_threads(config['threads'])
    torch.set_num_threads(config['threads'])
    queries = list(dict.fromkeys(queries))
    device = config.get('retriever_device', 'cpu')
    print(f'Encoding {len(queries):,} distinct queries for IVF-PQ retrieval on {device}.', flush=True)
    vectors = encode_questions([{'question': query} for query in queries],
                               config['retriever_model'], device, batch_size=32)
    print(f'Finished encoding {len(vectors):,} queries. Loading IVF-PQ index from {config["ivfpq_dir"]}.', flush=True)
    index, _ = load_ivfpq(Path(config['ivfpq_dir']), sha256(Path(config['index_dir']) / 'manifest.json'))
    print(f'Searching {len(queries):,} queries with IVF-PQ (nprobe={config["nprobe"]}).', flush=True)
    retrieved = {}
    for start in range(0, len(queries), 256):
        ids = search_index(index, vectors[start:start + 256], CANDIDATE_SLOTS, config['nprobe'])
        for query, row in zip(queries[start:start + 256], ids):
            retrieved[query] = [{'doc_id': doc_id} for doc_id in row.tolist()]
        completed = min(start + 256, len(queries))
        if start == 0 or completed % 2048 == 0 or completed == len(queries):
            percent = completed * 100 // len(queries)
            print(f'IVF-PQ searched {completed:,}/{len(queries):,} queries ({percent}%).', flush=True)
    return retrieved


def fresh_candidates(output, signature, config, questions, saved_rewrites=None):
    # Keep the original evaluator and its previously signed caches intact.
    from evaluation.paired.core import Prompts, merge_docs, parse_queries
    from evaluation.paired.retrieval import Retriever

    cache_dir, cache_signature = saved_rewrites or (output / 'rewrites', signature)
    rewrites = {}
    model = prompts = None
    total = len(questions)
    started = last_update = monotonic()
    cached = 0
    print(f'Preparing SFT and PPO rewrites for {total:,} questions. Rewrite directory is {cache_dir}.', flush=True)
    for index, (qid, question) in enumerate(questions.items()):
        for variant in VARIANTS:
            path = cache_dir / f'{index:06d}_{variant}.json'
            if path.exists():
                row = read_json(path)
                if (row['signature'], row['id'], row['variant'], row['question']) != (
                    cache_signature, qid, variant, question
                ):
                    raise ValueError(f'Rewrite cache identity mismatch: {path}')
                if saved_rewrites and parse_queries(row['rewriter_output'], question)[0] != row['queries']:
                    raise ValueError(f'Invalid cached queries: {path}')
                cached += 1
            else:
                if saved_rewrites:
                    raise ValueError(f'Missing saved rewrite: {path}')
                if model is None:
                    model = load_generator(config)
                    prompts = Prompts(config['pilot'])
                    path.parent.mkdir(exist_ok=True)
                    print(f'Rewriter ready. Generating from question {index + 1:,}/{total:,}.', flush=True)
                generated = model.generate(prompts.messages('rewriter', question), variant, REWRITER_TOKENS)
                queries, _ = parse_queries(generated['text'], question)
                row = {
                    'signature': signature, 'id': qid, 'variant': variant, 'question': question,
                    'queries': queries, 'rewriter_output': generated['text'], 'cap_hit': generated['cap_hit'],
                }
                write_json(path, row)
            rewrites[qid, variant] = row
        completed = index + 1
        now = monotonic()
        if completed in (1, total) or completed % 25 == 0 or now - last_update >= 30:
            print(f'Rewrites {completed:,}/{total:,} question pairs ({completed / total:.1%}). '
                  f'{len(rewrites) - cached:,} generated, {cached:,} cached. '
                  f'Elapsed {(now - started) / 60:.1f} min.', flush=True)
            last_update = now
    del model

    queries = [query for row in rewrites.values() for query in row['queries']]
    if 'ivfpq_dir' in config:
        retrieved = search_ivfpq(config, queries)
    else:
        print(f'Starting exact retrieval for {len(set(queries)):,} distinct queries.', flush=True)
        retriever = Retriever(output, config['index_dir'], config['db'], config['retriever_model'], config['threads'])
        with closing(retriever.connection):
            retrieved = retriever.search(queries, step=1)
    print(f'Assembling candidate passages for {len(rewrites):,} rewrites.', flush=True)
    for row in rewrites.values():
        row['candidate_doc_ids'] = [doc['doc_id'] for doc in merge_docs(row['queries'], retrieved)]
    return rewrites


def score_candidates(db, gold_pages, candidates):
    records = {}
    total = len(gold_pages)
    print(f'Scoring supporting-page retrieval for {total:,} question pairs.', flush=True)
    with closing(sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True)) as connection:
        @cache
        def title_for(doc_id):
            row = connection.execute('SELECT title FROM passages WHERE id = ?', (doc_id,)).fetchone()
            return page_key(row[0]) if row and row[0] else None

        for completed, (qid, gold) in enumerate(gold_pages.items(), 1):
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
            if completed in (1, total) or completed % 500 == 0:
                print(f'Scoring {completed:,}/{total:,} question pairs ({completed / total:.1%}).', flush=True)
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
    started = monotonic()
    print(f'Validating {args.dataset} experiment inputs. Output directory is {args.output.resolve()}.', flush=True)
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
        inputs = merged_sft_inputs if args.merged_sft_model else checkpoint_inputs
        config, hashes, training_path, training_hash, weights = inputs(args)
        dependencies = ('numpy', 'torch', 'transformers', 'peft', 'accelerate', 'faiss-cpu')
        if config.get('precision', 'nf4') == 'nf4':
            dependencies += ('bitsandbytes',)

    large_inputs = list(weights)
    if not args.comparison:
        retriever = Path(config['retriever_model'])
        if retriever.is_dir():
            retriever = retriever.resolve()
            config['retriever_model'] = str(retriever)
            hashes.update({str(path): sha256(path) for path in sorted(retriever.glob('*.json'))})
            large_inputs.extend(sorted([*retriever.glob('*.safetensors'), *retriever.glob('*.bin')]))
    if args.ivfpq_dir:
        print(f'Verifying IVF-PQ index metadata in {args.ivfpq_dir}.', flush=True)
        index_dir = args.ivfpq_dir.resolve()
        metadata = index_dir / 'metadata.json'
        index = index_dir / 'index.faiss'
        manifest = Path(config['index_dir']) / 'manifest.json'
        meta = read_json(metadata)
        if (meta['source_manifest_sha256'] != hashes[str(manifest)] or meta['passages'] != 21_015_324
                or meta['index_bytes'] != index.stat().st_size or args.nprobe > meta['nlist']):
            raise ValueError('IVF-PQ index does not match the Contriever corpus or probe settings')
        config.update(ivfpq_dir=str(index_dir), nprobe=args.nprobe)
        if args.retriever_device != 'cpu':
            config['retriever_device'] = args.retriever_device
        hashes.update({str(path): sha256(path) for path in (metadata, IVFPQ_CODE)})
        large_inputs.append(index)

    questions_path = args.questions.resolve()
    annotations_path = args.annotations.resolve()
    if annotations_path.suffix.lower() == '.parquet':
        dependencies += ('pyarrow',)
    training_path = (args.training_questions or Path(training_path)).resolve()
    db = (args.db or Path(config['db'])).resolve()
    config['db'] = str(db)
    output = args.output.resolve()
    if args.comparison and output == comparison:
        raise ValueError('Use a separate output directory for the rewriter experiment')
    reuse = args.reuse_rewrites.resolve() if args.reuse_rewrites else None
    if reuse:
        if output == reuse:
            raise ValueError('Use a new output directory when reusing rewrites from another run')
        source_identity = reuse / 'identity.json'
        hashes[str(source_identity)] = sha256(source_identity)
        config['reuse_rewrites'] = str(reuse)
    for path in (questions_path, annotations_path, training_path, Path(__file__).resolve()):
        hashes[str(path)] = sha256(path)
    if hashes[str(training_path)] != training_hash:
        raise ValueError('Training question pool differs from the recorded run')

    print('Checking evaluation questions for training overlap and loading supporting-page annotations.', flush=True)
    questions = load_questions(questions_path, training_path)
    gold = supporting_pages(annotations_path, questions)
    eligible = {qid: text for qid, text in questions.items() if qid in gold}
    print(f'Found supporting-page annotations for {len(eligible):,}/{len(questions):,} evaluation questions.',
          flush=True)
    identity = {
        'dataset': args.dataset,
        'protocol': PROTOCOL,
        'training_questions': str(training_path),
        'config': config,
        'hashes': hashes,
        'annotations': str(annotations_path),
        'questions': str(questions_path),
        'dependency_versions': {name: version(name) for name in dependencies},
        'large_files': {str(path): [path.stat().st_size, path.stat().st_mtime_ns] for path in [db, *large_inputs]},
        'title_normalization': 'Replace underscores with spaces, Unicode NFKC, casefold, collapse whitespace',
        'bootstrap': {'samples': 10_000, 'seed': 42},
    }
    saved_rewrites = saved_rewrite_source(reuse, identity) if reuse else None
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
            print(f'Loading cached comparison predictions from {comparison}.', flush=True)
            candidates = read_comparison(comparison, source['signature'], eligible)
        else:
            candidates = fresh_candidates(output, signature, config, eligible, saved_rewrites) if eligible else {}
        records = score_candidates(db, gold, candidates)
        print('Computing paired metrics and bootstrap confidence intervals.', flush=True)
        summary = {'dataset': args.dataset, **summarize(questions, records)}
        print('Writing per-question results and summary.', flush=True)
        write_json(output / 'per_question.json', records)
        write_json(output / 'summary.json', summary)
    print(f"Scored {summary['scored_pairs']:,}/{len(questions):,} question pairs in "
          f"{(monotonic() - started) / 60:.1f} min. Results saved to {output / 'summary.json'}.", flush=True)
    if not summary['scored_pairs']:
        raise ValueError('No scorable pairs. Check gold annotations and passage IDs in summary.json.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--ppo-adapter', type=Path, help='PPO adapter directory or completed checkpoint directory')
    source.add_argument('--comparison', type=Path, help='Existing paired evaluation directory for CPU-only scoring')
    parser.add_argument('--dataset', default='hotpotqa', help='Dataset name (default: hotpotqa)')
    parser.add_argument('--questions', type=Path, help='Evaluation JSON (default: data/DATASET/eval.json)')
    parser.add_argument('--annotations', type=Path, help='JSON or Parquet with supporting_facts or gold_pages')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--training-questions', type=Path, help='Training questions for overlap checks')
    parser.add_argument('--db', type=Path, help='Override the recorded path to the Wikipedia passage SQLite database')
    parser.add_argument('--model', type=Path, help='Override the recorded base model path')
    parser.add_argument('--merged-sft-model', type=Path, help='Standalone SFT model used as the PPO adapter base')
    parser.add_argument('--sft-adapter', type=Path, help='Override the recorded SFT adapter path')
    parser.add_argument('--pilot', type=Path, help='Override the recorded prompt directory')
    parser.add_argument('--index-dir', type=Path, help='Override the recorded index directory')
    parser.add_argument('--ivfpq-dir', type=Path, help='Use this IVF-PQ index to retrieve the top passages')
    parser.add_argument('--nprobe', type=int, default=128, help='Number of IVF lists to search per query')
    parser.add_argument('--reuse-rewrites', type=Path, help='Read complete rewrites from a previous experiment directory')
    parser.add_argument('--retriever-model', help='Override the recorded Contriever model path or ID')
    parser.add_argument('--retriever-device', choices=('cpu', 'cuda'), default='cpu',
                        help='Device for IVF-PQ query encoding (FAISS search remains on CPU)')
    parser.add_argument('--threads', type=int, default=4, help='CPU threads for fresh retrieval')
    args = parser.parse_args()
    args.questions = args.questions or Path('data') / args.dataset / 'eval.json'
    args.annotations = args.annotations or DATASET_ANNOTATIONS.get(args.dataset)
    if args.annotations is None:
        parser.error(f'--annotations is required for {args.dataset}. Provide gold supporting-page titles.')
    if args.threads < 1:
        parser.error('--threads must be positive')
    if args.retriever_device != 'cpu' and (not args.ivfpq_dir or args.comparison):
        parser.error('--retriever-device cuda requires fresh IVF-PQ retrieval')
    if args.nprobe < 1:
        parser.error('--nprobe must be positive')
    if args.merged_sft_model:
        if not (args.ppo_adapter and args.training_questions):
            parser.error('--merged-sft-model requires --ppo-adapter and --training-questions')
        if args.model or args.sft_adapter:
            parser.error('--merged-sft-model cannot be combined with --model or --sft-adapter')
    if args.comparison and any((args.model, args.sft_adapter, args.pilot, args.index_dir, args.retriever_model,
                                args.ivfpq_dir, args.reuse_rewrites)):
        parser.error('Model, adapter, prompt, and index overrides require --ppo-adapter')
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
