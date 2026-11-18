from collections import Counter
import numpy as np

def paired(first, second, metric, n_bootstrap=10000):
    if set(first) != set(second) or not first:
        raise ValueError('Paired comparison requires identical nonempty question IDs')
    ids = sorted(first)
    delta = np.array([second[q][metric] - first[q][metric] for q in ids], dtype=np.float64)
    samples = np.random.default_rng(42).integers(0, len(ids), size=(n_bootstrap, len(ids)))
    ci = np.percentile(delta[samples].mean(axis=1) * 100, [2.5, 97.5])
    return {'gain_percentage_points': float(delta.mean() * 100), 'paired_bootstrap_95_percent_interval': ci.tolist(), 'questions_improved': int((delta > 1e-12).sum()), 'questions_worsened': int((delta < -1e-12).sum()), 'questions_tied': int((np.abs(delta) <= 1e-12).sum())}

def summarize(records, include_fixed):
    modes = ['full', 'fixed_docs'] if include_fixed else ['full']
    report = {'questions': 200, 'protocol': 'Greedy; four-query rule; same prompts/parsers/settings for SFT and PPO', 'variants': {}, 'ppo_minus_sft': {}}
    groups = {}
    for mode in modes:
        for variant in ['sft', 'ppo']:
            rows = [r for r in records if r['mode'] == mode and r['variant'] == variant]
            by_id = {str(r['id']): r for r in rows}
            if len(rows) != 200 or len(by_id) != 200:
                raise ValueError(f'Incomplete {variant}/{mode}')
            groups[mode, variant] = by_id
            key = f'{variant}_{mode}'
            stats = {'questions': len(rows), 'EM_percent': float(100 * np.mean([r['em'] for r in rows])), 'F1_percent': float(100 * np.mean([r['f1'] for r in rows])), 'empty_answers': sum((not r['prediction'].strip() for r in rows)), 'generator_token_limit_hits': sum((r['generator_cap_hit'] for r in rows))}
            if mode == 'full':
                stats.update({'mean_selected_slots': float(np.mean([len(r['selected_indices']) for r in rows])), 'no_valid_selection': sum((r['selector_parse_status'] != 'ok' for r in rows)), 'selector_parse_status_counts': dict(Counter((r['selector_parse_status'] for r in rows))), 'non_strict_selector_format': sum((not r['selector_strict_format'] for r in rows)), 'selector_token_limit_hits': sum((r['selector_cap_hit'] for r in rows)), 'rewriter_token_limit_hits': sum((r['rewriter_cap_hit'] for r in rows)), 'duplicate_candidate_slots': sum((10 - len(set(r['candidate_doc_ids'])) for r in rows))})
            report['variants'][key] = stats
        report['ppo_minus_sft'][mode] = {metric: paired(groups[mode, 'sft'], groups[mode, 'ppo'], metric) for metric in ['em', 'f1']}
    if include_fixed:
        for variant in ['sft', 'ppo']:
            report[f'{variant}_full_minus_fixed_docs'] = {metric: paired(groups['fixed_docs', variant], groups['full', variant], metric) for metric in ['em', 'f1']}
    return report
