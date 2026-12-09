"""Shared quantized backbone, trainable policy adapter, frozen SFT adapter."""
import hashlib
from contextlib import nullcontext

import torch
from peft import get_peft_model_state_dict
from core import logprobs


class Engine:
    def __init__(self, model, tokenizer, device='cuda', chunk=16, offload=True):
        self.model, self.tokenizer = model, tokenizer
        self.device, self.chunk, self.offload = device, chunk, offload
        self.core = model.get_base_model()
        self.value = torch.nn.Linear(self.core.config.hidden_size, 1, device=device, dtype=torch.float32)
        torch.nn.init.zeros_(self.value.weight)
        torch.nn.init.zeros_(self.value.bias)
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.
        self.activate('default')
        self.actor = [p for p in model.parameters() if p.requires_grad]
        if not self.actor:
            raise ValueError('No trainable policy parameters')
        self.parameters = self.actor + list(self.value.parameters())
        self.reference_hash = self.reference_digest()

    def activate(self, name):
        self.model.set_adapter(name)
        # PEFT set_adapter can enable gradients: explicitly enforce trainability.
        for key, parameter in self.model.named_parameters():
            parameter.requires_grad_(name == 'default' and 'lora_' in key and '.default.' in key)

    def reference_digest(self):
        h = hashlib.sha256()
        for key, tensor in sorted(get_peft_model_state_dict(self.model, adapter_name='reference').items()):
            h.update(key.encode())
            h.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    def autocast(self):
        return torch.autocast('cuda', dtype=torch.bfloat16) if self.device == 'cuda' else nullcontext()

    def forward(self, trajectory, values=True):
        prompt, response = trajectory['prompt'], trajectory['response']
        ids = torch.tensor([prompt + response], dtype=torch.long, device=self.device)
        start = len(prompt) - 1
        offload = (torch.autograd.graph.save_on_cpu(pin_memory=False)
                   if self.offload and torch.is_grad_enabled() else nullcontext())
        with self.autocast():
            with offload:
                hidden = self.core.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                    use_cache=False, return_dict=True).last_hidden_state
            states = hidden[0, start:-1, :]
            targets = ids[0, start + 1:]
            if len(states) != len(response) or not response:
                raise ValueError('Response/action alignment error')
            lp = logprobs(self.core.lm_head, states, targets, self.chunk)
        val = self.value(states.float()).squeeze(-1) if values else None
        return lp, val

    @torch.no_grad()
    def capture(self, trajectory):
        self.activate('default')
        self.model.eval()
        old_lp, old_values = self.forward(trajectory)
        old_lp, old_values = old_lp.cpu(), old_values.cpu()
        try:
            self.activate('reference')
            ref_lp, _ = self.forward(trajectory, values=False)
            ref_lp = ref_lp.cpu()
        finally:
            self.activate('default')
        return old_lp, old_values, ref_lp

    @torch.no_grad()
    def generate(self, messages, role, limit, max_context, greedy=False):
        self.activate('default')
        self.model.eval()
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        if len(prompt) + limit > min(max_context, self.core.config.max_position_embeddings):
            raise RuntimeError(f'{role}: {len(prompt)} prompt + {limit} output exceeds context budget; no truncation performed')
        ids = torch.tensor([prompt], device=self.device, dtype=torch.long)
        stop = {self.tokenizer.eos_token_id}
        if '<|eot_id|>' in self.tokenizer.get_vocab():
            stop.add(self.tokenizer.convert_tokens_to_ids('<|eot_id|>'))
        stop.discard(None)
        response, past, total, stopped = [], None, len(prompt), False
        for _ in range(limit):
            with self.autocast():
                output = self.core.model(input_ids=ids,
                    attention_mask=torch.ones((1, total), device=self.device, dtype=torch.long),
                    past_key_values=past, use_cache=True, return_dict=True)
                logits = self.core.lm_head(output.last_hidden_state[:, -1, :].to(self.core.lm_head.weight.dtype)).float()
            # No temperature/top-p transform: these are the scored policy probabilities.
            token = logits.argmax(-1).item() if greedy else torch.multinomial(logits.softmax(-1), 1).item()
            response.append(token)
            past = output.past_key_values
            del output, logits
            if token in stop:
                stopped = True
                break
            ids = torch.tensor([[token]], device=self.device, dtype=torch.long)
            total += 1
        del ids, past
        return {'role': role, 'prompt': prompt, 'response': response,
                'text': self.tokenizer.decode(response, skip_special_tokens=True).strip(),
                'cap_hit': not stopped, 'prompt_tokens': len(prompt), 'response_tokens': len(response)}
