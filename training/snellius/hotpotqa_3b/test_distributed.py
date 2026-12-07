"""Actual 2-process Gloo test: uneven gradient weighting and checkpoint restore.
Run: python -m torch.distributed.run --standalone --nproc-per-node=2 training/snellius/hotpotqa_3b/test_distributed.py
Uses a tiny RANDOM CPU Llama, downloads no weights, writes only a temporary directory.
"""
import os
from pathlib import Path
import random
import shutil
import tempfile
import numpy as np
import torch
import torch.distributed as dist
from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
from transformers import LlamaConfig,LlamaForCausalLM
from distributed import setup,reduce_gradients,assert_synced,gather,root_call,digest
from engine import Engine
from core import gae
from train import ppo_update
import checkpoints


def main():
    group=setup(cpu=True)
    rank,world=dist.get_rank(),dist.get_world_size()
    if world!=2:
        raise ValueError('Run this test with exactly two processes')
    torch.set_num_threads(1)
    # Uneven local work, one unused parameter on rank 1. Compare to serial mean loss.
    p=torch.nn.Parameter(torch.tensor([1.,2.]))
    spare=torch.nn.Parameter(torch.tensor([3.]))
    opt=torch.optim.SGD([p,spare],lr=.1)
    xs=torch.tensor([[1.,0.],[2.,1.],[0.,3.],[1.,2.],[2.,2.]])
    for i in range(rank,5,world):
        loss=(p@xs[i]).square()/5
        if i==0: loss=loss+spare.square().sum()/5
        loss.backward()
    reduce_gradients([p,spare]); opt.step()
    q=torch.nn.Parameter(torch.tensor([1.,2.])); r=torch.nn.Parameter(torch.tensor([3.]))
    serial=torch.optim.SGD([q,r],lr=.1)
    (((xs@q).square().sum()+r.square().sum())/5).backward(); serial.step()
    torch.testing.assert_close(p,q); torch.testing.assert_close(spare,r)
    assert_synced([p,spare],group)
    # No local examples on one rank must still participate with zero gradients.
    opt.zero_grad(set_to_none=True)
    if rank==0: (p.square().sum()/1).backward()
    reduce_gradients([p,spare])
    torch.testing.assert_close(p.grad,2*p.detach())
    torch.testing.assert_close(spare.grad,torch.zeros_like(spare))
    # Real PEFT policy/reference and production checkpoint functions.
    torch.manual_seed(42)
    base=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,
        num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=64))
    lora=LoraConfig(r=2,lora_alpha=4,target_modules=['q_proj','v_proj'],lora_dropout=0.,task_type='CAUSAL_LM')
    model=get_peft_model(base,lora)
    model.add_adapter('reference',lora)
    set_peft_model_state_dict(model,get_peft_model_state_dict(model,adapter_name='default'),adapter_name='reference')
    engine=Engine(model,None,device='cpu',chunk=2,offload=False)
    optimizer=torch.optim.AdamW(engine.parameters,lr=.001,weight_decay=0.)
    for i in range(rank,3,world):
        lp,value=engine.forward({'prompt':[1,2+i],'response':[4,5]})
        (-lp.mean()+.1*value.square().mean()).div(3).backward()
    reduce_gradients(engine.parameters);optimizer.step();optimizer.zero_grad(set_to_none=True)
    # Production PPO implementation with uneven local trajectory counts.
    set_peft_model_state_dict(model,get_peft_model_state_dict(model,adapter_name='default'),adapter_name='reference')
    engine.reference_hash=engine.reference_digest()
    trajectories=[]
    for i in range(rank,3,world):
        trajectory={'prompt':[1,2+i],'response':[4,5,6][:2+i%2]}
        old_lp,values,reference=engine.capture(trajectory)
        rewards=-.05*(old_lp-reference)
        rewards[-1]+=float(i)/2
        advantages,returns=gae(values,rewards)
        trajectory.update(old_logp=old_lp,old_values=values,ref_logp=reference,advantages=advantages,returns=returns)
        trajectories.append(trajectory)
    ppo_before=digest(engine.parameters)
    logs=ppo_update(engine,optimizer,trajectories,{'ppo_epochs':2},group)
    assert len(logs)==2 and digest(engine.parameters)!=ppo_before
    assert engine.reference_digest()==engine.reference_hash
    before=assert_synced(engine.parameters,group)
    ref=engine.reference_digest()
    random.seed(50+rank);np.random.seed(50+rank);torch.manual_seed(50+rank)
    run=Path(root_call(lambda:tempfile.mkdtemp(prefix='mmoa-dist-test-'),group))
    state={'serial':0,'phase':'ppo','cursor':3}
    path=checkpoints.save(run,engine,optimizer,state,'test-signature',group)
    expected_random=(random.random(),np.random.rand(),torch.rand(3))
    for p in engine.parameters:
        p.data.add_(100)
    restored, saved_hash=checkpoints.restore(path,engine,optimizer,'test-signature',rank,world)
    assert restored==state and before==saved_hash==assert_synced(engine.parameters,group)
    assert ref==engine.reference_digest()
    assert random.random()==expected_random[0]
    assert np.random.rand()==expected_random[1]
    torch.testing.assert_close(torch.rand(3),expected_random[2],rtol=0,atol=0)
    # Resume next update and check optimizer momentum state stays identical on ranks.
    for p in engine.parameters: p.grad=torch.ones_like(p)/world
    reduce_gradients(engine.parameters);optimizer.step();optimizer.zero_grad(set_to_none=True)
    assert_synced(engine.parameters,group)
    root_call(lambda:shutil.rmtree(run),group)
    if rank==0:
        print('PASS: 2-process uneven/empty gradient reduction; production PPO update; real LoRA checkpoint + optimizer/RNG restore; continued synchronized update.',flush=True)
    dist.destroy_process_group()


if __name__=='__main__':main()
