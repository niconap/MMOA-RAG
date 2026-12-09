"""CPU tests: no downloaded weights, datasets, or retrieval corpus required."""
import copy
import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from peft import LoraConfig, get_peft_model, PeftModel

from core import (atomic_json, gae, logprobs, merge_docs, parse_queries, ppo_loss,
                  score, training_questions)
from engine import Engine
from persistence import (latest_checkpoint, read_state, restore_rng, rng_state,
                         save_checkpoint, save_torch)
from vendor.author_rewards import AuthorRewards
from vendor.selector_parsing import parse_selection


def base_model():
    torch.manual_seed(123)
    return LlamaForCausalLM(LlamaConfig(vocab_size=41, hidden_size=16,
        intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=2, max_position_embeddings=128,
        attention_dropout=0., tie_word_embeddings=False))


def make_engine(directory, checkpoint=None):
    model = base_model()
    if checkpoint:
        model = PeftModel.from_pretrained(model, checkpoint / 'adapter', is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=2, lora_alpha=4,
                    target_modules=['q_proj', 'v_proj'], lora_dropout=0., task_type='CAUSAL_LM'))
        # Nonzero LoRA B makes reference preservation test representative of SFT.
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if 'lora_B' in name:
                    parameter.normal_(0, .03)
        model.save_pretrained(directory / 'sft')
    model.load_adapter(directory / 'sft', adapter_name='reference', is_trainable=False)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    return Engine(model, None, device='cpu', chunk=2, offload=False)


class TestNumerics(unittest.TestCase):
    def test_head_chunks_and_gradients(self):
        torch.manual_seed(42)
        head = torch.nn.Linear(8, 17, bias=False).requires_grad_(False)
        states = torch.randn(9, 8, requires_grad=True)
        labels = torch.randint(17, (9,))
        actual = logprobs(head, states, labels, 3)
        expected = head(states).log_softmax(-1).gather(1, labels[:, None]).squeeze(1)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), states)[0],
                                   torch.autograd.grad(expected.sum(), states)[0])

    def test_gae_and_clipping(self):
        adv, returns = gae(torch.zeros(3), torch.tensor([0., 0., 1.]))
        torch.testing.assert_close(adv, torch.tensor([.9025, .95, 1.]))
        torch.testing.assert_close(returns, adv)
        pg, vf, kl = ppo_loss(torch.tensor([1.5, .5]).log(), torch.zeros(2),
            torch.tensor([1., -1.]), torch.zeros(2), torch.tensor([1., -1.]), torch.tensor([1., -1.]))
        torch.testing.assert_close(pg, torch.tensor(-.2))
        torch.testing.assert_close(vf, torch.tensor(.32))
        self.assertGreater(float(kl), 0)

    def test_frozen_reference_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            engine = make_engine(directory)
            optimizer = torch.optim.AdamW(engine.parameters, lr=1e-3, weight_decay=0., foreach=False)
            trajectory = {'prompt': [1, 2, 3, 4], 'response': [5, 6, 7]}
            old_lp, old_v, ref_lp = engine.capture(trajectory)
            torch.testing.assert_close(old_lp, ref_lp)
            # Compare response alignment with the full-model causal logits.
            with torch.no_grad():
                full = engine.core(input_ids=torch.tensor([[1, 2, 3, 4, 5, 6, 7]]), use_cache=False).logits
                expected = full[0, 3:6].log_softmax(-1).gather(1, torch.tensor([[5], [6], [7]])).squeeze(1)
            torch.testing.assert_close(old_lp, expected)
            checkpoint0 = save_checkpoint(directory, engine, optimizer, 0, 0, 'test', {})
            reward = torch.tensor([0., 0., 1.])
            adv, ret = gae(old_v, reward)
            engine.model.train()
            lp, v = engine.forward(trajectory)
            pg, vf, _ = ppo_loss(lp, old_lp, v, old_v, adv, ret)
            (pg + .1 * vf).backward(); optimizer.step(); optimizer.zero_grad(set_to_none=True)
            policy_after, value_after, ref_after = engine.capture(trajectory)
            torch.testing.assert_close(ref_after, ref_lp)
            self.assertGreater(float((policy_after - old_lp).abs().max()), 0)
            self.assertEqual(engine.reference_digest(), engine.reference_hash)
            self.assertFalse(any(p.requires_grad for n, p in engine.model.named_parameters() if '.reference.' in n))
            saved = save_checkpoint(directory, engine, optimizer, 1, 4, 'test', {'ok': True})
            self.assertEqual(latest_checkpoint(directory), saved)
            # An incomplete staging directory must never supersede a checkpoint.
            stage = directory / 'checkpoint_000002.tmp'
            stage.mkdir(); (stage / 'complete.json').write_text('{}')
            self.assertEqual(latest_checkpoint(directory), saved)
            state = read_state(saved)
            resumed = make_engine(directory, saved)
            resumed.value.load_state_dict(state['value_head'])
            opt2 = torch.optim.AdamW(resumed.parameters, lr=1e-3, weight_decay=0., foreach=False)
            opt2.load_state_dict(state['optimizer'])
            lp2, v2, ref2 = resumed.capture(trajectory)
            torch.testing.assert_close(lp2, policy_after)
            torch.testing.assert_close(v2, value_after)
            torch.testing.assert_close(ref2, ref_lp)
            # Verify another optimizer update matches the uninterrupted branch.
            for e, opt in [(engine, optimizer), (resumed, opt2)]:
                e.model.train()
                lp, value = e.forward(trajectory)
                pg, vf, _ = ppo_loss(lp, old_lp, value, old_v, adv, ret)
                (pg + .1 * vf).backward(); opt.step(); opt.zero_grad(set_to_none=True)
            p1, v1, _ = engine.capture(trajectory)
            p2, v2, _ = resumed.capture(trajectory)
            torch.testing.assert_close(p1, p2); torch.testing.assert_close(v1, v2)
            self.assertEqual(engine.reference_digest(), resumed.reference_digest())
            # RNG and pending-rollout persistence.
            rng = rng_state()
            expected_random = (random.random(), float(np.random.rand()), float(torch.rand(())))
            pending = directory / 'pending.pt'
            save_torch(pending, {'base_step': 1, 'trajectory': trajectory, 'old_lp': old_lp, 'rng': rng})
            restored = torch.load(pending, weights_only=False)
            restore_rng(restored['rng'])
            actual_random = (random.random(), float(np.random.rand()), float(torch.rand(())))
            self.assertEqual(expected_random, actual_random)
            torch.testing.assert_close(restored['old_lp'], old_lp)


class TestData(unittest.TestCase):
    def test_no_negative_document_mentions(self):
        selected, status = parse_selection('Document0, Document2\n\nDocument6 is not useful.')
        self.assertEqual((selected, status), ([0, 2], 'ok'))
        self.assertEqual(parse_selection('Document0\n\nversus\nDocument2')[1], 'ambiguous_selection')

    def test_queries_and_duplicate_slots(self):
        self.assertEqual(parse_queries('\n', 'original')[0], ['original'])
        self.assertEqual(len(parse_queries('\n'.join(str(i) for i in range(6)), 'q')[0]), 4)
        self.assertEqual(parse_queries('\n'.join(str(i) for i in range(9)), 'q')[0], ['q'])
        docs = [{'doc_id': str(i)} for i in range(10)]
        merged = merge_docs(['same', 'same'], {'same': docs})
        self.assertEqual(len(merged), 10)
        self.assertEqual([d['doc_id'] for d in merged[:5]], [d['doc_id'] for d in merged[5:]])

    def test_author_penalties_and_standard_metrics(self):
        rules = AuthorRewards()
        self.assertEqual(rules.get_selector_duplicate_reward('Document0,Document0', 10), -1.)
        self.assertEqual(rules.get_selector_duplicate_reward('', 10), 0.)  # author quirk retained
        self.assertEqual(rules.get_selector_duplicate_reward('Document10', 10), -1.)
        self.assertEqual(float(rules.get_generator_punish(['word ' * 31])[0, 0]), -1.)
        self.assertEqual(float(rules.get_qr_punish(['answer'], [['x' * 301]])[0, 0]), -.5)
        self.assertEqual(float(rules.get_rewards(['The answer is: **Sally Ride**'], ['Sally Ride'])[0, 0]), 1.)
        prediction, em, f1 = score('**Sally Ride**', 'Sally Kristen Ride')
        self.assertEqual(em, 0.); self.assertAlmostEqual(f1, .8)
        self.assertEqual(score('yes no', 'yes')[2], 0.)


    def test_connected_rollout_uses_rewards_after_generation(self):
        from train import collect
        class PromptsStub:
            def messages(self, role, question, docs=None):
                return {'role': role, 'question': question, 'docs': docs or []}
        class EngineStub:
            def generate(self, messages, role, limit, context):
                # The reference answer must not be present in the prompt.
                assert 'answer' not in messages
                texts = {'rewriter': 'query one\nquery two',
                         'selector': 'Document0,Document1', 'generator': '**Alice**'}
                return {'role': role, 'prompt': [1, 2], 'response': [3, 4],
                        'text': texts[role], 'cap_hit': False}
            def capture(self, t):
                return torch.tensor([-1., -2.]), torch.zeros(2), torch.tensor([-1., -2.])
        class RetrieverStub:
            def search(self, queries, step):
                assert queries == ['query one', 'query two']
                return {q: [{'doc_id': str(i), 'content': f'passage {i}'} for i in range(10)] for q in queries}
        config = {'max_new_tokens': 64, 'max_context': 2304, 'kl_coef': .05}
        ts, records, drift = collect(EngineStub(), PromptsStub(), RetrieverStub(),
            [{'id': 'train1', 'question': 'Who?', 'answer': 'Alice'}], config, None, 1)
        self.assertEqual(len(ts), 3)
        self.assertEqual(records[0]['selected_indices'], [0, 1])
        self.assertEqual(records[0]['f1'], 1.)
        self.assertEqual(records[0]['author_f1_reward'], 1.)
        self.assertTrue(all(t['terminal_reward'] == 1. for t in ts))
        self.assertTrue(all(torch.isfinite(t['advantages']).all() for t in ts))
        self.assertEqual(drift, 0.)

    def test_training_leakage_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            row = {'id': 'train1', 'question': 'A question?', 'answer': 'A'}
            atomic_json(d / 'train.json', [row]); atomic_json(d / 'data.json', [row])
            atomic_json(d / 'held.json', [])
            self.assertEqual(len(training_questions(d/'data.json', d/'train.json', [d/'held.json'], 42)), 1)
            atomic_json(d / 'held.json', [{'id': 'other', 'question': '  A QUESTION?  ', 'answer': 'A'}])
            with self.assertRaises(ValueError):
                training_questions(d/'data.json', d/'train.json', [d/'held.json'], 42)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
