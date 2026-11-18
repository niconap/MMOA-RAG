#!/usr/bin/env python3
"""One disposable PPO-style resource probe, NOT an MMOA-RAG training script.

Samples one response for the longest training prompt in each role. Uses a
synthetic terminal reward, a temporary value head, and one accumulated update.
No retrieval, real rewards, checkpoint writes, or training-data updates.
"""
import argparse
import gc
import hashlib
import json
import os
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def gae(values, rewards, gamma=1.0, lam=0.95):
    """A terminated trajectory: final next-state value is zero."""
    advantages = torch.zeros_like(values)
    carry = values.new_zeros(())
    for i in range(len(values) - 1, -1, -1):
        next_value = values[i + 1] if i + 1 < len(values) else 0.0
        delta = rewards[i] + gamma * next_value - values[i]
        carry = delta + gamma * lam * carry
        advantages[i] = carry
    return advantages, advantages + values


def clipped_losses(logp, old_logp, values, old_values, advantages, returns):
    ratio = (logp - old_logp).exp()
    policy = torch.maximum(
        -advantages * ratio, -advantages * ratio.clamp(0.8, 1.2)
    ).mean()
    clipped_values = old_values + (values - old_values).clamp(-0.2, 0.2)
    value = 0.5 * torch.maximum(
        (values - returns).square(), (clipped_values - returns).square()
    ).mean()
    return policy, value


def response_logprobs(head, hidden, targets, chunk_size):
    """Checkpoint head chunks to avoid retaining response-by-vocabulary logits."""
    def part(states, labels):
        return -F.cross_entropy(head(states).float(), labels, reduction='none')
    chunks = []
    for offset in range(0, len(targets), chunk_size):
        states = hidden[offset:offset + chunk_size]
        labels = targets[offset:offset + chunk_size]
        if torch.is_grad_enabled():
            lp = checkpoint(part, states, labels, use_reentrant=False)
        else:
            lp = part(states, labels)
        chunks.append(lp)
    return torch.cat(chunks)


def self_test():
    torch.manual_seed(42)
    head = torch.nn.Linear(8, 17, bias=False)
    head.requires_grad_(False)
    x = torch.randn(9, 8, requires_grad=True)
    y = torch.randint(17, (9,))
    actual = response_logprobs(head, x, y, 3)
    expected = head(x).log_softmax(-1).gather(1, y[:, None]).squeeze(1)
    torch.testing.assert_close(actual, expected)
    grad_a = torch.autograd.grad(actual.sum(), x)[0]
    grad_b = torch.autograd.grad(expected.sum(), x)[0]
    torch.testing.assert_close(grad_a, grad_b)
    # The hidden state before the first response token predicts that token.
    ids = torch.arange(9)
    prompt_len = 5
    assert ids[prompt_len - 1:-1].tolist() == [4, 5, 6, 7]
    assert ids[prompt_len:].tolist() == [5, 6, 7, 8]
    adv, ret = gae(torch.zeros(3), torch.tensor([0., 0., 1.]))
    torch.testing.assert_close(adv, torch.tensor([0.9025, 0.95, 1.]))
    torch.testing.assert_close(adv, ret)
    pg, vf = clipped_losses(
        torch.tensor([1.5, 0.5]).log(), torch.zeros(2),
        torch.tensor([1., -1.]), torch.zeros(2),
        torch.tensor([1., -1.]), torch.tensor([1., -1.]),
    )
    torch.testing.assert_close(pg, torch.tensor(-0.2))
    torch.testing.assert_close(vf, torch.tensor(0.32))
    print('PASS CPU tests: token alignment, chunked log-probabilities and gradients, GAE, PPO clipping.')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--model', default='models/Meta-Llama-3-8B-Instruct')
    parser.add_argument('--adapter', default='outputs/hotpotqa_sft2000_offload_20261111_123816_427661/final_adapter')
    parser.add_argument('--data-dir', default='data/hotpotqa/sft_2000')
    parser.add_argument('--max-new-tokens', type=int, default=64)
    parser.add_argument('--logit-chunk', type=int, default=16)
    args = parser.parse_args()
    self_test()
    if args.self_test:
        return
    if args.max_new_tokens < 1 or args.logit_chunk < 1:
        raise ValueError('Token limit and chunk size must be positive.')
    if not torch.cuda.is_available():
        raise RuntimeError('This resource probe requires your CUDA GPU.')
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    adapter = Path(args.adapter)
    weights = sorted(adapter.glob('adapter_model.*'))
    if not weights:
        raise FileNotFoundError(f'No adapter weights in {adapter}')
    hashes = {str(p): digest(p) for p in weights + [adapter / 'adapter_config.json']}
    directory = Path('outputs') / ('ppo_memory_probe_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    directory.mkdir(parents=True, exist_ok=False)
    report = {
        'purpose': 'Disposable PPO resource test; NOT MAPPO training',
        'reward': 'synthetic terminal reward +1; not answer F1',
        'reference': 'initial SFT policy equals old policy for this FIRST update only',
        'limitations': 'No retrieval, joint rollout, actual rewards, reference switching, or resume test',
        'arguments': vars(args), 'status': 'running', 'roles': [],
        'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
        'adapter_sha256_before': hashes,
    }
    report_path = directory / 'report.json'
    def save():
        report_path.write_text(json.dumps(report, indent=2) + '\n')
    save()
    print('Report:', report_path, flush=True)
    print('Synthetic reward; one disposable update; NO checkpoint will be saved.', flush=True)
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        data_dir = Path(args.data_dir)
        rows = json.loads((data_dir / 'sft_train.json').read_text())
        audit = json.loads((data_dir / 'sft_audit.json').read_text())
        if len(rows) != len(audit):
            raise ValueError('SFT rows and audit do not align.')
        longest = {}
        for index, (row, info) in enumerate(zip(rows, audit)):
            if info['row_index'] != index:
                raise ValueError('Audit row-index mismatch.')
            if not row['output'].strip():
                continue
            messages = [
                {'role': 'system', 'content': row['system']},
                {'role': 'user', 'content': row['instruction'] + '\n\n' + row['input']},
            ]
            prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            role = info['role']
            if role not in longest or len(prompt) > len(longest[role]['prompt']):
                longest[role] = {'role': role, 'row_index': index, 'prompt': prompt}
        roles = ['rewriter', 'selector', 'generator']
        assert set(longest) == set(roles)
        for role in roles:
            print(f"Longest {role} prompt: {len(longest[role]['prompt'])} tokens", flush=True)

        base = AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16),
            torch_dtype=torch.bfloat16, device_map={'': 0},
            low_cpu_mem_usage=True, attn_implementation='sdpa',
        )
        base.config.use_cache = False
        for parameter in base.parameters():
            parameter.requires_grad_(False)
        for module in base.modules():
            if module.__class__.__name__ == 'LlamaRMSNorm':
                module.to(dtype=torch.float32)
        model = PeftModel.from_pretrained(base, adapter, is_trainable=True)
        # Retain exactly the trainability of the successful q/v LoRA run.
        for name, parameter in model.named_parameters():
            parameter.requires_grad_('lora_' in name)
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
        core = model.get_base_model()
        value_head = torch.nn.Linear(core.config.hidden_size, 1, device='cuda', dtype=torch.float32)
        torch.nn.init.zeros_(value_head.weight)
        torch.nn.init.zeros_(value_head.bias)
        named_actor = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        assert named_actor and all('lora_' in n for n, _ in named_actor)
        actor = [p for _, p in named_actor]
        parameters = actor + list(value_head.parameters())
        initial_actor = [p.detach().cpu().clone() for p in actor]
        model.print_trainable_parameters()

        # Allocate Adam moments before the longest backward pass. LR=0 means
        # this allocation step changes no parameters; reset step counters below.
        optimizer = torch.optim.AdamW(parameters, lr=0.0, weight_decay=0.0, foreach=False)
        for p in parameters:
            p.grad = torch.zeros_like(p)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        for state in optimizer.state.values():
            state['step'].zero_()
        for group in optimizer.param_groups:
            group['lr'] = 1e-5
        torch.cuda.empty_cache()

        stop_ids = {tokenizer.eos_token_id}
        if '<|eot_id|>' in tokenizer.get_vocab():
            stop_ids.add(tokenizer.convert_tokens_to_ids('<|eot_id|>'))
        stop_ids.discard(None)

        @torch.no_grad()
        def sample_response(prompt):
            model.eval()
            ids = torch.tensor([prompt], device='cuda', dtype=torch.long)
            total = len(prompt)
            if total + args.max_new_tokens > core.config.max_position_embeddings:
                raise ValueError('Context too long; probe never truncates prompts.')
            past, response, stopped = None, [], False
            for _ in range(args.max_new_tokens):
                output = core.model(
                    input_ids=ids,
                    attention_mask=torch.ones((1, total), device='cuda', dtype=torch.long),
                    past_key_values=past, use_cache=True, return_dict=True,
                )
                logits = core.lm_head(output.last_hidden_state[:, -1, :].to(core.lm_head.weight.dtype)).float()
                # Temperature 1, no filtering: same distribution as scored logits.
                token = torch.multinomial(logits.softmax(-1), 1).item()
                response.append(token)  # Include EOS as an action in the loss.
                past = output.past_key_values
                del output, logits
                if token in stop_ids:
                    stopped = True
                    break
                ids = torch.tensor([[token]], device='cuda', dtype=torch.long)
                total += 1
            del past, ids
            return response, not stopped

        def forward(sample):
            ids = torch.tensor([sample['prompt'] + sample['response']], device='cuda', dtype=torch.long)
            start = len(sample['prompt']) - 1
            offload = torch.autograd.graph.save_on_cpu(pin_memory=False) if torch.is_grad_enabled() else nullcontext()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                with offload:
                    hidden = core.model(
                        input_ids=ids, attention_mask=torch.ones_like(ids),
                        use_cache=False, return_dict=True,
                    ).last_hidden_state
                states = hidden[0, start:-1, :]
                targets = ids[0, start + 1:]
                assert len(states) == len(sample['response'])
                logp = response_logprobs(core.lm_head, states, targets, args.logit_chunk)
            # Keep the temporary value head and its regression loss in float32.
            values = value_head(states.float()).squeeze(-1)
            return logp, values

        samples = []
        for role in roles:
            torch.cuda.reset_peak_memory_stats()
            sample = longest[role]
            response, capped = sample_response(sample['prompt'])
            sample['response'] = response
            with torch.no_grad():
                old_logp, old_values = forward(sample)
            sample['old_logp'] = old_logp.cpu()
            sample['old_values'] = old_values.cpu()
            # At the initial update ref == old SFT policy, so sampled KL is zero.
            # These captured vectors stand in for a frozen reference for THIS
            # update only. A real trainer needs a persistent frozen SFT reference.
            reward = torch.zeros_like(sample['old_values'])
            reward[-1] = 1.0
            sample['advantages'], sample['returns'] = gae(sample['old_values'], reward)
            del old_logp, old_values
            samples.append(sample)
            entry = {
                'role': role, 'row_index': sample['row_index'],
                'prompt_tokens': len(sample['prompt']), 'response_tokens': len(response),
                'total_tokens': len(sample['prompt']) + len(response),
                'generation_cap_hit': capped,
                'response_text': tokenizer.decode(response, skip_special_tokens=True),
                'rollout_peak_gib': torch.cuda.max_memory_allocated() / 2**30,
            }
            report['roles'].append(entry)
            save()
            print(f"Sampled {role}: total={entry['total_tokens']}, response={len(response)}, capped={capped}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

        all_advantages = torch.cat([s['advantages'] for s in samples])
        mean = all_advantages.mean()
        std = all_advantages.std(unbiased=False).clamp_min(1e-8)
        model.train()
        value_head.train()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        for sample, entry in zip(samples, report['roles']):
            torch.cuda.reset_peak_memory_stats()
            logp, values = forward(sample)
            old_lp = sample['old_logp'].to('cuda')
            old_v = sample['old_values'].to('cuda')
            advantages = ((sample['advantages'] - mean) / std).to('cuda')
            returns = sample['returns'].to('cuda')
            drift = float((logp.detach() - old_lp).abs().max())
            if drift > 0.15:
                raise RuntimeError(f'Unexpected pre-update log-probability drift: {drift}')
            policy_loss, value_loss = clipped_losses(logp, old_lp, values, old_v, advantages, returns)
            loss = (policy_loss + 0.1 * value_loss) / len(samples)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss')
            loss.backward()
            torch.cuda.synchronize()
            entry.update({
                'policy_loss': float(policy_loss.detach()), 'value_loss': float(value_loss.detach()),
                'pre_update_logprob_max_drift': drift,
                'backward_peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                'backward_peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
            })
            save()
            print(f"PASS backward {sample['role']}: peak={entry['backward_peak_allocated_gib']:.2f} GiB", flush=True)
            del loss, policy_loss, value_loss, logp, values, old_lp, old_v, advantages, returns
            gc.collect()
            torch.cuda.empty_cache()

        def grad_norm(params):
            return sum(float(p.grad.detach().float().square().sum()) for p in params if p.grad is not None) ** 0.5
        report['actor_gradient_norm'] = grad_norm(actor)
        report['value_head_gradient_norm'] = grad_norm(list(value_head.parameters()))
        if not (report['actor_gradient_norm'] > 0 and report['value_head_gradient_norm'] > 0):
            raise RuntimeError('Missing actor or value-head gradients')
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        change = sum(float((p.detach().float().cpu() - old.float()).square().sum()) for p, old in zip(actor, initial_actor)) ** 0.5
        if not change > 0:
            raise RuntimeError('Actor parameters did not change')
        report['actor_parameter_change_l2'] = change
        report['update_seconds'] = time.perf_counter() - started
        report['status'] = 'PASS: one disposable accumulated PPO-style update'
        report['checkpoint_saved'] = False
        report['adapter_files_unchanged'] = all(digest(Path(p)) == h for p, h in hashes.items())
        assert report['adapter_files_unchanged']
        save()
        print('\nFINAL SUMMARY\n' + json.dumps(report, indent=2), flush=True)
        print('Report:', report_path, flush=True)
    except Exception as exc:
        report['status'] = 'FAILED'
        report['error'] = f'{type(exc).__name__}: {exc}'
        report['adapter_files_unchanged'] = all(digest(Path(p)) == h for p, h in hashes.items())
        save()
        print('Failure report:', report_path, flush=True)
        raise


if __name__ == '__main__':
    main()
