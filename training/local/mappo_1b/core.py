"""Pure data/prompt helpers and PPO math for the laptop adaptation."""
import hashlib
import json
import random
import re
import string
import unicodedata
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def canonical(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def score(text, gold):
    spans = re.findall(r'\*\*(.*?)\*\*', text, re.S)
    prediction = spans[0].strip() if len(spans) == 1 else text.strip()
    def norm(s):
        s = ''.join(c for c in s.lower() if c not in string.punctuation)
        return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())
    p, g = norm(prediction), norm(gold)
    em = float(p == g)
    if p != g and (p in {'yes', 'no', 'noanswer'} or g in {'yes', 'no', 'noanswer'}):
        return prediction, em, 0.0
    pt, gt = p.split(), g.split()
    common = sum((Counter(pt) & Counter(gt)).values())
    return prediction, em, (2 * common / (len(pt) + len(gt)) if common else 0.0)


def parse_queries(text, question):
    # Authors: 5..8 lines -> first four; >8 -> original question.
    # Adaptation: discard blank lines and fall back on an empty response.
    raw = [s.strip() for s in text.split('\n') if s.strip()]
    used = raw[:4] if len(raw) <= 8 else [question]
    return used or [question], raw


def merge_docs(queries, results):
    quotas = {1: [10], 2: [5, 5], 3: [4, 3, 3], 4: [3, 3, 2, 2]}
    if len(queries) not in quotas:
        raise ValueError('Expected 1 to 4 queries')
    docs = []
    for query, count in zip(queries, quotas[len(queries)]):
        docs.extend(results[query][:count])
    if len(docs) != 10:
        raise ValueError('Retrieval did not produce ten candidate slots')
    return docs  # Keep duplicate slots, as in the public trainer.


def training_questions(data, train, heldout_paths, seed):
    train_by_id = {str(r['id']): r for r in load(train)}
    heldout_ids, heldout_questions = set(), set()
    for path in heldout_paths:
        for row in load(path):
            heldout_ids.add(str(row['id']))
            heldout_questions.add(canonical(row['question']))
    selected, ids, texts = [], set(), set()
    for row in load(data):
        qid = str(row.get('original_id', row.get('id')))
        q = canonical(row['question'])
        gold = train_by_id.get(qid)
        if gold is None or gold['question'] != row['question'] or gold['answer'] != row['answer']:
            raise ValueError(f'Training membership/reference mismatch: {qid}')
        if qid in heldout_ids or q in heldout_questions:
            raise ValueError(f'Held-out overlap: {qid}')
        if qid in ids or q in texts:
            raise ValueError(f'Duplicate training question: {qid}')
        if not isinstance(row['answer'], str) or not row['answer'].strip():
            raise ValueError(f'Missing reference: {qid}')
        ids.add(qid); texts.add(q)
        selected.append({'id': qid, 'question': row['question'], 'answer': row['answer']})
    random.Random(seed).shuffle(selected)
    return selected


class Prompts:
    def __init__(self, pilot):
        pilot = Path(pilot)
        rows, audit = load(pilot / 'sft_train.json'), load(pilot / 'sft_audit.json')
        questions = {r['pilot_id']: r for r in load(pilot / 'questions.json')}
        def first(role):
            a = next(x for x in audit if x['role'] == role)
            return rows[a['row_index']], a
        self.qr, a = first('rewriter')
        self.old_question = questions[a['pilot_id']]['question']
        assert self.old_question in self.qr['input']
        self.selector, _ = first('selector')
        generators = [rows[a['row_index']] for a in audit if a['role'] == 'generator']
        self.gen_docs = next(r for r in generators if 'corresponding Documents' in r['instruction'])
        self.gen_empty = next(r for r in generators if r['instruction'].startswith('Given the Question,'))

    def messages(self, role, question, docs=None):
        if role == 'rewriter':
            t = self.qr
            user = t['input'].replace(self.old_question, question)
        else:
            docs = docs or []
            content = ''.join(f"Document{i}: {d['content']}\n\n" for i, d in enumerate(docs))
            if role == 'selector':
                if len(docs) != 10:
                    raise ValueError('Selector needs ten candidate slots')
                t = self.selector
                ending = ('Now, output the ID of the candidate Documents (0,1,2,...,9) '
                          f'which are helpful in answering the Question: {question}, '
                          'for example, in the following format: Document0,Document4,Document6,Document7.')
            elif role == 'generator':
                t = self.gen_docs if docs else self.gen_empty
                ending = (f'Now, answer the Question: {question}, based on the above Documents'
                          if docs else f'Now, answer the Question: {question}.')
            else:
                raise ValueError(role)
            user = f'Question is: {question}\n\n{content}{ending}'
        return [{'role': 'system', 'content': t['system']},
                {'role': 'user', 'content': t['instruction'] + '\n\n' + user}]


def logprobs(head, states, labels, chunk):
    def part(x, y):
        return -F.cross_entropy(head(x).float(), y, reduction='none')
    result = []
    for start in range(0, len(labels), chunk):
        x, y = states[start:start + chunk], labels[start:start + chunk]
        result.append(checkpoint(part, x, y, use_reentrant=False) if torch.is_grad_enabled() else part(x, y))
    return torch.cat(result)


def gae(values, rewards, gamma=1., lam=.95):
    advantage = torch.zeros_like(values)
    carry = values.new_zeros(())
    for i in range(len(values) - 1, -1, -1):
        nxt = values[i + 1] if i + 1 < len(values) else 0.
        carry = rewards[i] + gamma * nxt - values[i] + gamma * lam * carry
        advantage[i] = carry
    return advantage, advantage + values


def ppo_loss(lp, old_lp, value, old_value, advantage, returns):
    ratio = (lp - old_lp).exp()
    policy = torch.maximum(-advantage * ratio, -advantage * ratio.clamp(.8, 1.2)).mean()
    clipped_value = old_value + (value - old_value).clamp(-.2, .2)
    vf = .5 * torch.maximum((value - returns).square(), (clipped_value - returns).square()).mean()
    approximate_kl = ((ratio - 1) - (lp - old_lp)).mean()
    return policy, vf, approximate_kl
