#!/usr/bin/env python3
"""Dataset-specific SFT preparation. All writes are outside the HotpotQA run."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

ROOT = Path(__file__).resolve().parent

def load(p):
    return json.loads(Path(p).read_text())

def save(p, x):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(p)

def canonical(s):
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def clean_train(train, held):
    held_ids = {str(x['id']) for x in held}
    held_q = {canonical(x['question']) for x in held}
    ids, texts, kept, counts = set(), set(), [], Counter()
    for r in train:
        qid, q = str(r['id']), canonical(r['question'])
        if qid in held_ids or q in held_q:
            counts['held_out'] += 1; continue
        if qid in ids or q in texts:
            counts['duplicate'] += 1; continue
        if not q or not isinstance(r.get('answer'), str) or not r['answer'].strip():
            raise ValueError(f'Missing question/answer: {qid}')
        ids.add(qid); texts.add(q); kept.append(r)
    return kept, dict(counts)

def read_context(a):
    config = load(ROOT / f'{a.dataset}.json')
    return config, Path(config['sft_data'])

def seed(a):
    path = ROOT / f'{a.dataset}.json'
    folder = Path('data') / a.dataset
    existing = path.is_file()
    c = load(path) if existing else load('training/snellius/hotpotqa_3b/config.json')
    out = Path(c['sft_data']) if existing else folder / 'sft_dataset_specific_2000'
    if out.exists(): raise SystemExit(f'Refusing to overwrite {out}')
    train_path = Path(c['train']) if existing else folder/'train.json'
    tuning_path = Path(c['tuning']) if existing else folder/'tuning.json'
    eval_path = Path(c['evaluation']) if existing else folder/'eval.json'
    train = load(train_path)
    held = load(tuning_path) + load(eval_path)
    clean, excluded = clean_train(train, held)
    rng = random.Random(42)
    pairs_path = Path('data/query_rewriting/ambigqa_train_pairs.json')
    pairs = {}
    if a.dataset == 'ambigqa':
        for p in load(pairs_path): pairs.setdefault(canonical(p['source']), p['target'])
        pool = [r for r in clean if canonical(r['question']) in pairs]
    else:
        pool = clean[:]
    rng.shuffle(pool)
    # Reserve extra teacher candidates to replace rejected generated rewrites.
    chosen = pool[:a.size if a.dataset == 'ambigqa' else min(len(pool), a.size + 500)]
    if len(chosen) < a.size:
        raise ValueError(f'Only {len(chosen)} eligible questions; requested {a.size}')
    records = []
    for r in chosen:
        x = {'id':str(r['id']), 'original_id':str(r['id']),
             'question':r['question'], 'answer':r['answer']}
        if a.dataset == 'ambigqa':
            queries = list(dict.fromkeys(q.strip() for q in pairs[canonical(r['question'])].split(';') if q.strip()))
            if not queries: continue
            x.update(subqueries=queries[:4], rewrite_source='external_ambigqa_warmup_pairs')
        records.append(x)
    if len(records) < a.size: raise ValueError('Too few valid rewrite pairs')
    c.update(train=str(folder/'train.json'), tuning=str(folder/'tuning.json'),
        evaluation=str(folder/'eval.json'), sft_data=str(out),
        sft_questions=str(out/'questions.json'), seed=42)
    # Prompt text only is reused. No HotpotQA SFT rows are added to training.
    c['pilot'] = 'data/hotpotqa/pilot'
    c['max_context'] = 4096
    c['eval_questions'] = 200
    if not existing:
        save(path, c)
    save(out/'seed_questions.json', records)
    manifest = {'dataset':a.dataset, 'requested_sft_questions':a.size, 'seed':42,
        'clean_ppo_questions':len(clean), 'excluded_training':excluded,
        'selected_candidates':len(records), 'initialization':'fresh base 3B + fresh LoRA',
        'prompt_source_only':c['pilot'],
        'rewrite_policy':'external warmup pairs' if a.dataset=='ambigqa' else 'synthetic question-only base-3B teacher; no HotpotQA adapter',
        'answer_policy':'existing exported answer string; AmbigQA nq_answer comma-joined, NOT ambiguity-aware scoring',
        'input_sha256':{str(p):sha(p) for p in [train_path, tuning_path, eval_path]}}
    if a.dataset=='ambigqa': manifest['input_sha256'][str(pairs_path)] = sha(pairs_path)
    save(out/'seed_manifest.json', manifest)
    print(json.dumps(manifest, indent=2))

def parse_teacher(text):
    text = text.strip()
    if text.startswith('```'):
        text = re.sub(r'^```(?:json)?\s*', '', text)
        text = re.sub(r'\s*```$', '', text)
    try: value = json.loads(text)
    except (ValueError, TypeError): return None
    if not isinstance(value, list) or not 1 <= len(value) <= 4: return None
    if any(not isinstance(q,str) or not q.strip() or '\n' in q or len(q)>500 for q in value): return None
    return list(dict.fromkeys(q.strip() for q in value))

def teacher(a):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    if a.dataset != '2wikimultihopqa': raise ValueError('AmbigQA already has rewrite pairs')
    c, out = read_context(a)
    rows = load(out/'seed_questions.json'); manifest = load(out/'seed_manifest.json')
    target = manifest['requested_sft_questions']
    saved = out/'teacher_outputs.jsonl'
    existing = {}
    if saved.exists():
        for line in saved.read_text().splitlines():
            x = json.loads(line)
            if x['id'] in existing: raise ValueError('Duplicate teacher record')
            existing[x['id']] = x
    tok = AutoTokenizer.from_pretrained(c['model'], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(c['model'], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
    instruction = ('Rewrite the question as one to four concise Wikipedia search queries. '
        'Preserve its entities and constraints. For multi-hop questions, include useful intermediate '
        'searches without guessing unknown facts or answering the question. '
        'Return ONLY a JSON array of strings. No commentary.')
    accepted = sum(x['accepted'] for x in existing.values())
    with saved.open('a', encoding='utf-8') as f:
        for r in rows:
            if accepted >= target: break
            if r['id'] in existing: continue
            # Deliberately never include answer, context, evidences or supporting facts.
            messages=[{'role':'system','content':instruction}, {'role':'user','content':r['question']}]
            inputs=tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                return_tensors='pt').to('cuda')
            with torch.inference_mode():
                generated=model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                    do_sample=False, max_new_tokens=192, pad_token_id=tok.eos_token_id)
            response=generated[0,inputs.shape[1]:]
            raw=tok.decode(response, skip_special_tokens=True)
            queries=parse_teacher(raw)
            capped=len(response)>=192
            good=queries is not None and not capped
            x={'id':r['id'],'question':r['question'], 'raw':raw,'accepted':good,
                'subqueries':queries,'cap_hit':capped,'teacher_model':c['model'],
                'teacher_adapter':None, 'prompt':messages}
            f.write(json.dumps(x,ensure_ascii=False)+'\n'); f.flush()
            accepted += good
            print(f'Teacher accepted {accepted}/{target}: {r["id"]}',flush=True)
    if accepted < target: raise ValueError(f'Only {accepted} valid synthetic targets; inspect teacher_outputs.jsonl')
    print('PASS: structurally valid synthetic rewrites; semantic quality is not guaranteed.')

def matching_function(path):
    tree=ast.parse(Path(path).read_text())
    names={'remove_punctuation','clean_and_split','calculate_match_ratio'}
    defs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if {n.name for n in defs}!=names: raise ValueError('Author matching helpers not found')
    namespace={}
    exec(compile(ast.fix_missing_locations(ast.Module(body=defs,type_ignores=[])),str(path),'exec'),namespace)
    return namespace['calculate_match_ratio']

def build(a):
    from transformers import AutoTokenizer
    from core import Prompts, merge_docs
    from retrieval import Retriever
    c,out=read_context(a)
    if (out/'preparation.json').exists():
        print('Already complete. Use validate; do not overwrite training inputs.'); return
    manifest=load(out/'seed_manifest.json')
    for p,h in manifest['input_sha256'].items():
        if sha(p)!=h: raise ValueError(f'Input changed: {p}')
    rows=load(out/'seed_questions.json')
    if a.dataset=='2wikimultihopqa':
        teacher_rows=[json.loads(s) for s in (out/'teacher_outputs.jsonl').read_text().splitlines()]
        teacher_map={r['id']:r for r in teacher_rows if r['accepted']}
        rows=[dict(r,subqueries=teacher_map[r['id']]['subqueries'],rewrite_source='synthetic_base_3b_question_only')
              for r in rows if r['id'] in teacher_map]
    n=manifest['requested_sft_questions']
    rows=rows[:n]
    if len(rows)!=n: raise ValueError(f'Expected {n} questions, got {len(rows)}')
    matcher=matching_function(a.label_source)
    prompts=Prompts(c['pilot'])
    tok=AutoTokenizer.from_pretrained(c['model'],local_files_only=True)
    # Resume expensive retrieval from saved records, but verify their provenance.
    retrieval_identity={'questions':rows,'nprobe':c['nprobe'],'candidates':c['candidates'],
        'ivfpq_metadata':sha(Path(c['ivfpq'])/'metadata.json'),
        'vectors_metadata':sha(Path(c['vectors'])/'metadata.json'), 'retriever_model':c['retriever_model']}
    retrieval_identity_path=out/'retrieval_identity.json'
    if retrieval_identity_path.exists():
        if load(retrieval_identity_path)!=retrieval_identity: raise ValueError('Retrieval identity changed')
    else: save(retrieval_identity_path,retrieval_identity)
    merged_path=out/'merged_top_k_docs.jsonl'
    completed={}
    if merged_path.exists():
        for line in merged_path.read_text().splitlines():
            x=json.loads(line)
            if x['id'] in completed: raise ValueError('Duplicate merged record')
            completed[x['id']]=x
    service=None
    with merged_path.open('a',encoding='utf-8') as f:
        for start in range(0,len(rows),32):
            batch=[r for r in rows[start:start+32] if r['id'] not in completed]
            if not batch: continue
            if service is None: service=Retriever(c)
            result=service.search([q for r in batch for q in r['subqueries']])
            for r in batch:
                docs=merge_docs(r['subqueries'],result['docs'])
                x=dict(r,top_k_docs=docs)
                f.write(json.dumps(x,ensure_ascii=False)+'\n'); completed[r['id']]=x
            f.flush(); print(f'Retrieved {len(completed)}/{len(rows)} questions',flush=True)
    examples,audit,questions,excluded=[],[],[],[]
    selected_counts=[]; lengths=[]; rng=random.Random(42)
    for r in rows:
        docs=[dict(d) for d in completed[r['id']]['top_k_docs']]
        if len(docs)!=10 or any(not d['content'].strip() for d in docs): raise ValueError('Invalid candidates')
        rng.shuffle(docs)
        label=r['question'] if r['answer'] in ('yes','no') else r['answer']
        selected=[i for i,d in enumerate(docs) if matcher(label,d['content'],len(questions))>0]
        targets={'rewriter':'\n'.join(r['subqueries']),
            'selector':','.join(f'Document{i}' for i in selected), 'generator':f"**{r['answer']}**"}
        role_docs={'rewriter':None,'selector':docs,'generator':[docs[i] for i in selected]}
        triplet=[]
        for role in ('rewriter','selector','generator'):
            messages=prompts.messages(role,r['question'],role_docs[role])
            instruction,user_input=messages[1]['content'].split('\n\n',1)
            row={'system':messages[0]['content'],'instruction':instruction,'input':user_input,
                 'output':targets[role],'history':[]}
            prompt=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True)
            full=tok.apply_chat_template(messages+[{'role':'assistant','content':targets[role]}],
                tokenize=True,add_generation_prompt=False)
            if targets[role] and (full[:len(prompt)]!=prompt or len(full)<=len(prompt)):
                raise ValueError('Tokenizer response alignment failed')
            triplet.append((role,row,len(full)))
        if any(length>c['max_context'] for _,r0,length in triplet if r0['output']):
            excluded.append({'id':r['id'],'reason':'over_context','lengths':{role:l for role,_,l in triplet}})
            continue
        q=dict(r,pilot_id=len(questions)); questions.append(q); selected_counts.append(len(selected))
        for role,row,length in triplet:
            info={'row_index':len(examples),'pilot_id':q['pilot_id'],'original_id':q['id'],'role':role}
            examples.append(row); audit.append(info); lengths.append(dict(info,tokens=length))
    if not questions: raise ValueError('No valid SFT questions')
    save(out/'questions.json',questions); save(out/'sft_train.json',examples)
    save(out/'sft_audit.json',audit); save(out/'sft_token_lengths.json',lengths)
    counts=Counter(a0['role'] for r0,a0 in zip(examples,audit) if r0['output'])
    report=dict(manifest,final_sft_questions=len(questions),examples_including_empty=len(examples),
        nonempty_examples_by_role=dict(counts), empty_selector_targets=sum(x==0 for x in selected_counts),
        excluded_over_context=excluded, selector_label_policy='author lexical-overlap heuristic; question used for yes/no; weak labels',
        label_source=str(a.label_source),label_source_sha256=sha(a.label_source),
        retrieval='IVF-PQ 1024 / 2000 + original float32 reranking; both stores in CPU RAM',
        max_tokens=max(x['tokens'] for x in lengths),
        output_sha256={name:sha(out/name) for name in ('questions.json','sft_train.json','sft_audit.json')})
    if a.dataset=='2wikimultihopqa': report['teacher_outputs_sha256']=sha(out/'teacher_outputs.jsonl')
    save(out/'preparation.json',report)
    print(json.dumps(report,indent=2))

def validate(a):
    from transformers import AutoTokenizer
    from train import dataset
    c,out=read_context(a); report=load(out/'preparation.json')
    for name,h in report['output_sha256'].items():
        if sha(out/name)!=h: raise ValueError(f'Prepared file modified: {name}')
    samples,train,tune,excluded=dataset(c,AutoTokenizer.from_pretrained(c['model'],local_files_only=True))
    print(json.dumps({'PASS':True,'sft_examples':len(samples),'ppo_questions':len(train),
        'tuning_questions':len(tune),'training_exclusions':excluded},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['seed','teacher','build','validate'])
    p.add_argument('--dataset',required=True,choices=['ambigqa','2wikimultihopqa'])
    p.add_argument('--size',type=int,default=2000)
    p.add_argument('--label-source',default='reproduction/author_3b/qr_s_g_sft_data_alpaca.py')
    a=p.parse_args(); globals()[a.stage](a)
