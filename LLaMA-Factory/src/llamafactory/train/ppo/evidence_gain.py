"""A frozen Llama scorer for the evidence-gain PPO reward."""

import math

import torch


class EvidenceGain:
    """Compare mean gold-token log probabilities with and without evidence."""

    def __init__(self, tokenizer, max_tokens=4096):
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.question_only_scores = {}

    def _prompt(self, question, evidence):
        return self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "Answer the question briefly and accurately."},
                {"role": "user", "content": f"Question: {question}\n\nEvidence:\n{evidence}"},
            ],
            tokenize=True,
            add_generation_prompt=True,
        )

    @staticmethod
    @torch.no_grad()
    def _score(model, prompt, answer):
        device = model.get_input_embeddings().weight.device
        input_ids = torch.tensor([prompt + answer], device=device)
        hidden = model.get_decoder()(input_ids=input_ids, use_cache=False).last_hidden_state
        # The token immediately before each answer token predicts that token.
        logits = model.get_output_embeddings()(hidden[0, len(prompt) - 1 : -1]).float()
        log_probabilities = logits.log_softmax(dim=-1)
        score = log_probabilities.gather(1, input_ids[0, -len(answer):, None]).mean().item()
        if not math.isfinite(score):
            raise ValueError("The frozen evidence scorer returned a non-finite log probability.")
        return score

    def measure(self, model, question, passages, gold):
        """Return the raw likelihood gain and a positive bonus capped at 0.2."""
        evidence = "\n\n".join(p.strip() for p in passages if p.strip())
        if not evidence or not gold.strip():
            return 0.0, 0.0

        answer = self.tokenizer.encode(gold.strip(), add_special_tokens=False)
        baseline = self._prompt(question, "")
        budget = self.max_tokens - len(baseline) - len(answer)
        if not answer or budget <= 0:
            return 0.0, 0.0

        prompt = self._prompt(question, evidence)
        if len(prompt) + len(answer) > self.max_tokens:
            # Drop evidence from the end without truncating the question or gold answer.
            tokens = self.tokenizer.encode(evidence, add_special_tokens=False)[:budget]
            while tokens and len(prompt) + len(answer) > self.max_tokens:
                evidence = self.tokenizer.decode(tokens, skip_special_tokens=True)
                prompt = self._prompt(question, evidence)
                overflow = len(prompt) + len(answer) - self.max_tokens
                if overflow > 0:
                    tokens = tokens[: -overflow]
            if not tokens or prompt == baseline:
                return 0.0, 0.0

        key = (question, gold)
        if key not in self.question_only_scores:
            self.question_only_scores[key] = self._score(model, baseline, answer)
        gain = self._score(model, prompt, answer) - self.question_only_scores[key]
        return gain, -0.2 * math.expm1(-max(0.0, gain))
