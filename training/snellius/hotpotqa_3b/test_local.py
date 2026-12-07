"""Single-process CPU tests. Mocked collectives do NOT validate a network backend."""
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from transformers import LlamaConfig,LlamaForCausalLM
from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
import distributed
import checkpoints
from core import gae
from engine import Engine
from train import ppo_update


class LocalTests(unittest.TestCase):
    def test_weighted_gradient_sum_matches_serial(self):
        params=[];buffers=[]
        xs=torch.tensor([[1.,0.],[2.,1.],[0.,3.],[1.,2.],[2.,2.]])
        for rank in range(2):
            p=torch.nn.Parameter(torch.tensor([1.,2.]));spare=torch.nn.Parameter(torch.tensor([3.]))
            for i in range(rank,5,2):
                loss=(p@xs[i]).square()/5
                if i==0:loss=loss+spare.square().sum()/5
                loss.backward()
            params.append([p,spare])
            buffers.append(torch.cat([(q.grad if q.grad is not None else torch.zeros_like(q)).reshape(-1) for q in (p,spare)]))
        for rank in range(2):
            with patch.object(distributed.dist,'all_reduce',side_effect=lambda t,op: t.add_(buffers[1-rank])):
                distributed.reduce_gradients(params[rank])
        p=torch.nn.Parameter(torch.tensor([1.,2.]));spare=torch.nn.Parameter(torch.tensor([3.]))
        (((xs@p).square().sum()+spare.square().sum())/5).backward()
        for pair in params:
            torch.testing.assert_close(pair[0].grad,p.grad)
            torch.testing.assert_close(pair[1].grad,spare.grad)

    def test_real_lora_ppo_and_checkpoint_without_network(self):
        torch.set_num_threads(1);torch.manual_seed(42)
        model=get_peft_model(LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,
            intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=64)),
            LoraConfig(r=2,lora_alpha=4,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM',lora_dropout=0.))
        model.add_adapter('reference',model.peft_config['default'])
        set_peft_model_state_dict(model,get_peft_model_state_dict(model,adapter_name='default'),adapter_name='reference')
        engine=Engine(model,None,device='cpu',offload=False,chunk=2)
        optimizer=torch.optim.AdamW(engine.parameters,lr=.001,weight_decay=0.)
        trajectories=[]
        for i in range(3):
            t={'prompt':[1,2+i],'response':[4,5,6][:2+i%2]}
            lp,v,ref=engine.capture(t)
            rewards=-.05*(lp-ref);rewards[-1]+=i/2
            adv,ret=gae(v,rewards)
            t.update(old_logp=lp,old_values=v,ref_logp=ref,advantages=adv,returns=ret)
            trajectories.append(t)
        def allgather(out,value,group=None):out[0]=value
        with patch.object(distributed.dist,'get_rank',return_value=0), \
             patch.object(distributed.dist,'get_world_size',return_value=1), \
             patch.object(distributed.dist,'all_reduce',return_value=None), \
             patch.object(distributed.dist,'all_gather_object',side_effect=allgather), \
             patch.object(distributed.dist,'broadcast_object_list',return_value=None):
            before=distributed.digest(engine.parameters)
            logs=ppo_update(engine,optimizer,trajectories,{'ppo_epochs':2},None)
            self.assertEqual(len(logs),2)
            self.assertNotEqual(before,distributed.digest(engine.parameters))
            self.assertEqual(engine.reference_hash,engine.reference_digest())
            saved=distributed.digest(engine.parameters)
            with tempfile.TemporaryDirectory() as directory:
                state={'serial':0,'phase':'ppo','cursor':3}
                path=checkpoints.save(directory,engine,optimizer,state,'sig',None)
                random_expected=(random.random(),np.random.rand(),torch.rand(3))
                for p in engine.parameters:p.data.add_(7.)
                loaded,expected=checkpoints.restore(path,engine,optimizer,'sig',0,1)
                self.assertEqual(loaded,state)
                self.assertEqual(saved,expected)
                self.assertEqual(saved,distributed.digest(engine.parameters))
                self.assertEqual(random.random(),random_expected[0])
                self.assertEqual(np.random.rand(),random_expected[1])
                torch.testing.assert_close(torch.rand(3),random_expected[2],rtol=0,atol=0)
                self.assertTrue(optimizer.state)
                with self.assertRaises(ValueError):
                    checkpoints.restore(path,engine,optimizer,'changed-sig',0,1)


if __name__=='__main__':unittest.main()
