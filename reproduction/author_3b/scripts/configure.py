#!/usr/bin/env python3
"""Prepare source-faithful LLaMA-Factory configs; does not launch GPUs.

Paper Table 6 wins when explicit; otherwise authors' released code/config wins.
We intentionally run a 3B backbone and faster IVF-PQ Contriever retrieval.
"""
import argparse
import json
from pathlib import Path
import yaml


def write_yaml(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as f:
        yaml.safe_dump(data, f, sort_keys=False)


def configure(args):
    root = args.project_root.expanduser().resolve()
    lf = root/'LLaMA-Factory'
    if not lf.is_dir():
        raise SystemExit('Missing project LLaMA-Factory directory: '+str(lf))
    dataset = args.dataset
    world = args.world_size
    micro = args.per_device_batch
    if world < 1 or micro < 1 or 128 % (world * micro):
        raise ValueError(f'Paper buffer is 128 examples globally. world_size({world}) * per_device_batch({micro}) must divide 128.')
    accum = 128 // (world * micro)
    if accum > 128:
        raise ValueError('Accumulation is excessive; inspect proposed GPU layout.')
    base = args.base_model.expanduser().resolve()
    sft_json = args.sft_json.expanduser().resolve()
    ppo_json = args.ppo_json.expanduser().resolve()
    answers_jsonl = args.answers_jsonl.expanduser().resolve()
    output = root/'outputs'/'author_mmoa'/dataset
    sft_out = output/'sft_lora'
    merged_out = output/'sft_merged'
    ppo_out = output/'ppo_lora'
    dataset_info = lf/'data'/'dataset_info.json'
    dataset_info.parent.mkdir(parents=True, exist_ok=True)
    original = json.loads(dataset_info.read_text()) if dataset_info.exists() else {}
    if not isinstance(original,dict):
        raise ValueError('dataset_info.json must contain a JSON object')
    # Exact Alpaca-format column conventions used by the authors' scripts.
    mapping = {'formatting':'alpaca','columns':{'prompt':'instruction','query':'input',
                'response':'output','system':'system','history':'history'}}
    sft_name = f'{dataset}_author_sft_qr_s_g'
    if args.register_only and dataset != 'hotpotqa':
        sft_name = f'mmoa_{dataset}_sft'
    for name, path in ((sft_name, sft_json), (f'{dataset}_author_ppo_qr_s_g', ppo_json)):
        if args.register_only and not path.is_file():
            raise SystemExit(f'Missing prepared training data: {path}')
        original[name] = {'file_name':str(path), **mapping}
    dataset_info.write_text(json.dumps(original,indent=2,ensure_ascii=False)+'\n')
    if args.register_only:
        print('Updated dataset registry:', dataset_info)
        return
    # Paper takes priority for PPO LR/beta/global rollout buffer; code is fallback.
    shared = {'template':'llama3','dataset_dir':str(lf/'data'),
              'cutoff_len':4096,'overwrite_cache':True,
              'preprocessing_num_workers':8}
    method = {'do_train':True,'finetuning_type':'lora','lora_target':'all',
              'lora_rank':8,'lora_alpha':16,'lora_dropout':0.0}
    train = {'per_device_train_batch_size':micro,'gradient_accumulation_steps':accum,
             'num_train_epochs':1.0,'lr_scheduler_type':'cosine',
             'warmup_ratio':0.1,'bf16':True,'ddp_timeout':180000000,
             'seed':42}
    sft = {'model_name_or_path':str(base),'stage':'sft',**method,
           'dataset':f'{dataset}_author_sft_qr_s_g',**shared,
           'output_dir':str(sft_out),'logging_steps':10,'save_steps':636,
           'overwrite_output_dir':False,
           **train,'learning_rate':1.0e-4,'val_size':0.1,
           'per_device_eval_batch_size':4,'eval_strategy':'steps','eval_steps':100000}
    # Merge SFT adapter for PPO. Otherwise reference model would revert to the
    # raw backbone when LoRA is disabled (incorrect PPO reference policy).
    merge = {'model_name_or_path':str(base),'adapter_name_or_path':str(sft_out),
             'template':'llama3','finetuning_type':'lora',
             'export_dir':str(merged_out),'export_size':5,'export_device':'cpu',
             'export_legacy_format':False}
    ppo = {'model_name_or_path':str(merged_out),'stage':'ppo',**method,
           'dataset':f'{dataset}_author_ppo_qr_s_g',**shared,
           'output_dir':str(ppo_out),'logging_steps':1,'save_steps':36,
           'overwrite_output_dir':False,
           **train,'learning_rate':2.0e-5,
           'ppo_epochs':2,'ppo_buffer_size':1,'ppo_target':6.0,
           'ppo_score_norm':False,'ppo_whiten_rewards':False,
           'max_new_tokens':512,'top_k':0,'top_p':0.9,
           # The authors' trainer computes handcrafted reward directly; it
           # never uses reward_model. Using the API option skips loading a
           # nonexistent reward adapter while preserving PPO/rewards.
           'reward_model_type':'api','reward_model':'http://127.0.0.1:9/not-used'}
    config_dir = root/'reproduction/author_3b/configs'/dataset
    paths = {'sft':config_dir/'sft.yaml','merge':config_dir/'merge.yaml',
             'ppo':config_dir/'ppo.yaml'}
    for k,v in [('sft',sft),('merge',merge),('ppo',ppo)]: write_yaml(paths[k],v)
    env = config_dir/'runtime.env'
    env.write_text("export MMOA_ANSWERS_PATH="+json.dumps(str(answers_jsonl))+"\n"+
                   "# Change HOST:PORT to the reachable retrieval service on your compute network\n"+
                   "export MMOA_RETRIEVER_URL_TEMPLATE='http://127.0.0.1:8000/search'\n")
    manifest={'dataset':dataset,'model':str(base),'expected_world_size':world, 'per_device_batch':micro, 'gradient_accumulation_steps':accum, 'ppo_global_rollout_batch':128,'sft_input':str(sft_json),
              'ppo_input':str(ppo_json),'answers_jsonl':str(answers_jsonl),
              'backbone':'Llama-3.2-3B-Instruct', 'retrieval':'IVF-PQ + exact-vector rerank (approximate)',
              'source_trainer':'LLaMA-Factory/src/llamafactory/train/ppo/trainer_qr_s_g.py',
              'algorithm_changed':True,'runtime_changes':['path','HTTP timeout','paper beta min/max','paper PPO config'],
              'source_vs_paper_conflicts':{
                  'lr_ppo':{'source_yaml':1e-5,'paper_table':2e-5,'chosen':2e-5},
                  'rollout_buffer':{'source_ppo_buffer_size':1,'paper_global_examples':128,
                                    'mapping':'per_device_batch*grad_accum*buffer*world'},
                  'KL_beta':{'source_floor':0.05,'paper_min':0.06,'paper_max':0.2,'chosen':'clamp [0.06,0.20]'},
                  'backbone':{'paper':'Llama-3-8B-Instruct','chosen':'Llama-3.2-3B-Instruct'},
                  'retriever':{'paper':'Contriever exact GPU FAISS','chosen':'Contriever IVF-PQ+exact rerank'}}}

    (config_dir/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Wrote', config_dir)
    print('Dataset info:',dataset_info)
    for k,v in paths.items():print(k,':',v)
    print(f'Paper PPO batch = {world} GPUs x {micro} samples/GPU x {accum} accum x 1 buffer = 128 global examples')
    print('Important: source-vs-paper conflicts documented in manifest.json')
    return paths

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,default=Path('.'))
    p.add_argument('--dataset',choices=['hotpotqa','2wikimultihopqa','ambigqa'],required=True)
    p.add_argument('--base-model',type=Path,required=True)
    p.add_argument('--world-size',type=int,default=4,help='Number of total training GPUs (across all nodes); must match launcher')
    p.add_argument('--per-device-batch',type=int,default=2,help='GPU PPO microbatch; lower to 1 if OOM')
    p.add_argument('--sft-json',type=Path,required=True)
    p.add_argument('--ppo-json',type=Path,required=True)
    p.add_argument('--answers-jsonl',type=Path,required=True)
    p.add_argument('--register-only', action='store_true',
                   help='Register data for the checked-in full-run configs without replacing those configs')
    configure(p.parse_args())
